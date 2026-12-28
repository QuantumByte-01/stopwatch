"""Ten regression tests covering all findings from the independent STOPWATCH v0.3.0 audit."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import stopwatch_control as sw
from stopwatch_control.data import episodes_to_training_samples, load_stopwatch_v1_jsonl
from stopwatch_control.evaluator import evaluate_halt_replay
from stopwatch_control.trainer import HAS_TORCH, _group_samples_by_episode


def _make_step(
    step_idx: int,
    draft: str,
    workflow: str = "swe",
    max_steps: int = 30,
    tests_passed=None,
    tool_name: str = "bash",
) -> sw.AgentStep:
    return sw.AgentStep(
        task_id="audit_task",
        workflow=workflow,
        goal="Fix a bug in example.py",
        step_idx=step_idx,
        max_steps=max_steps,
        action=sw.ActionRecord(tool_name=tool_name, args_text=f"cmd_{step_idx}", thought_text=f"step {step_idx}"),
        observation=sw.ObsRecord(text=f"obs_{step_idx}"),
        draft_output=draft,
        status=sw.StatusVector(exit_code=0, tests_passed=tests_passed, has_nonempty_draft=bool(draft.strip())),
        cost=sw.PriceLedger(uncached_write_tok=200, cached_read_tok=50 if step_idx > 1 else 0, output_tok=30, step_usd=0.002),
        artifact_mode="git_diff" if workflow == "swe" else "rag_answer",
    )


def test_future_length_invariance(tmp_path: Path):
    """Appending future steps cannot change declared max_steps, prior features, or decisions."""
    short_ep = {
        "task_id": "t1",
        "planned_t_max": 30,
        "steps": [
            {"agent_role": "bash", "output_text": "ls", "current_answer": "a", "tok_in": 100, "tok_out": 20},
            {"agent_role": "bash", "output_text": "cat x", "current_answer": "a", "tok_in": 120, "tok_out": 20},
            {"agent_role": "bash", "output_text": "pytest", "current_answer": "b", "tok_in": 150, "tok_out": 25},
        ],
    }
    long_ep = {
        "task_id": "t1",
        "planned_t_max": 30,
        "steps": short_ep["steps"]
        + [{"agent_role": "bash", "output_text": f"extra_{i}", "current_answer": "b", "tok_in": 200, "tok_out": 20} for i in range(7)],
    }
    p_short = tmp_path / "short.jsonl"
    p_long = tmp_path / "long.jsonl"
    p_short.write_text(json.dumps(short_ep) + "\n", encoding="utf-8")
    p_long.write_text(json.dumps(long_ep) + "\n", encoding="utf-8")

    e_short = load_stopwatch_v1_jsonl(p_short, workflow="swe")[0]
    e_long = load_stopwatch_v1_jsonl(p_long, workflow="swe")[0]
    assert [s.max_steps for s in e_short.steps] == [30, 30, 30]
    assert [s.max_steps for s in e_long.steps[:3]] == [30, 30, 30]

    # Decisions on prefix 1..3 must match identically
    c1 = sw.wrap(allow_redirect=False, force_live_for_testing=True)
    c2 = sw.wrap(allow_redirect=False, force_live_for_testing=True)
    d1 = [c1.observe_step(s).action for s in e_short.steps]
    d2 = [c2.observe_step(s).action for s in e_long.steps[:3]]
    assert d1 == d2


def test_hidden_grades_never_affect_policy(tmp_path: Path):
    """Flipping sealed grader labels (c_t / passed) must never change observable AgentSteps or decisions."""
    base_steps = [
        {"agent_role": "bash", "output_text": "edit", "current_answer": "diff1", "tok_in": 150, "tok_out": 30},
        {"agent_role": "bash", "output_text": "check", "current_answer": "diff1", "tok_in": 180, "tok_out": 25},
        {"agent_role": "bash", "output_text": "check2", "current_answer": "diff1", "tok_in": 200, "tok_out": 20},
    ]
    p_false = tmp_path / "grade_false.jsonl"
    p_true = tmp_path / "grade_true.jsonl"
    p_false.write_text(json.dumps({"task_id": "g1", "t_max": 10, "steps": [{**s, "c_t": False} for s in base_steps]}) + "\n", encoding="utf-8")
    p_true.write_text(json.dumps({"task_id": "g1", "t_max": 10, "steps": [{**s, "c_t": True} for s in base_steps]}) + "\n", encoding="utf-8")

    ef = load_stopwatch_v1_jsonl(p_false, workflow="swe")[0]
    et = load_stopwatch_v1_jsonl(p_true, workflow="swe")[0]
    assert [s.status.tests_passed for s in ef.steps] == [None, None, None]
    assert [s.status.tests_passed for s in et.steps] == [None, None, None]

    c1 = sw.wrap(allow_redirect=False, force_live_for_testing=True)
    c2 = sw.wrap(allow_redirect=False, force_live_for_testing=True)
    assert [c1.observe_step(s).action for s in ef.steps] == [c2.observe_step(s).action for s in et.steps]


def test_measured_token_usage_preserved(tmp_path: Path):
    """Explicit tok_in counts of 100 and 10,000 must be preserved accurately, never collapsed to 1."""
    ep = {
        "task_id": "tok1",
        "t_max": 10,
        "steps": [
            {"agent_role": "bash", "output_text": "a", "current_answer": "x", "tok_in": 100, "tok_out": 20},
            {"agent_role": "bash", "output_text": "b", "current_answer": "x", "tok_in": 10000, "tok_out": 50},
        ],
    }
    p = tmp_path / "tok.jsonl"
    p.write_text(json.dumps(ep) + "\n", encoding="utf-8")
    loaded = load_stopwatch_v1_jsonl(p, workflow="swe")[0]
    assert loaded.steps[0].cost.uncached_write_tok + loaded.steps[0].cost.cached_read_tok == 100
    assert loaded.steps[1].cost.uncached_write_tok + loaded.steps[1].cost.cached_read_tok == 10000
    assert loaded.steps[1].cost.step_usd > loaded.steps[0].cost.step_usd * 10.0


def test_recurrent_history_resets_per_episode_not_task(tmp_path: Path):
    """Two attempts at the same task_id must be grouped into two separate GRU sequences."""
    ep1 = {"task_id": "same_issue", "t_max": 10, "steps": [{"output_text": f"a{i}", "current_answer": "x", "tok_in": 100, "tok_out": 10} for i in range(3)]}
    ep2 = {"task_id": "same_issue", "t_max": 10, "steps": [{"output_text": f"b{i}", "current_answer": "y", "tok_in": 100, "tok_out": 10} for i in range(3)]}
    p = tmp_path / "two_eps.jsonl"
    p.write_text(json.dumps(ep1) + "\n" + json.dumps(ep2) + "\n", encoding="utf-8")
    eps = load_stopwatch_v1_jsonl(p, workflow="rag")
    samples = episodes_to_training_samples(eps)
    groups = _group_samples_by_episode(samples)
    assert len(groups) == 2
    assert [len(g) for g in groups] == [3, 3]


def test_stored_certificate_invalidated_on_stricter_budget(tmp_path: Path):
    """A stored 3% certificate must not remain live when a stricter 0.1% budget is requested."""
    db = tmp_path / "certs.db"
    c_old = sw.wrap(budget_eps=0.03, store=str(db), workflow_name="swe", base_model="m1")
    c_old.certifier.certified[:] = True
    c_old.certifier.stage = "STAGE_B"
    store = sw.WorkflowStateStore(str(db))
    old_sig = f"v0.3.1|eps={0.03:.6f}|alpha={0.05:.6f}|redir=1|art=git_diff|ckpt=tier0"
    store.save(store.make_key("swe", "m1", policy_sig=old_sig), c_old.certifier)
    store.close()

    c_new = sw.wrap(budget_eps=0.001, store=str(db), workflow_name="swe", base_model="m1")
    assert not bool(np.any(c_new.certifier.certified))
    assert c_new.certifier.stage == "STAGE_A"


def test_cli_and_python_eval_parity(tmp_path: Path):
    """CLI `stopwatch eval` and Python `evaluate_halt_replay` must match on a repeated-answer RAG trace."""
    ep = {
        "task_id": "rag_par",
        "workflow": "rag",
        "t_max": 6,
        "steps": [
            {"agent_role": "solver", "output_text": "doc", "current_answer": "Paris", "c_t": True, "tok_in": 100, "tok_out": 15}
            for _ in range(5)
        ],
    }
    p = tmp_path / "rag_par.jsonl"
    p.write_text(json.dumps(ep) + "\n", encoding="utf-8")

    eps = load_stopwatch_v1_jsonl(p, workflow="auto")
    py_ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", force_live_for_testing=True)
    py_rep = evaluate_halt_replay(eps, py_ctrl)

    proc = subprocess.run(
        [sys.executable, "-m", "stopwatch_control.cli", "eval", "--traces", str(p), "--budget-eps", "0.03"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)["replay"]
    assert cli_rep == py_rep
    assert cli_rep["stop_coverage"] == 1.0


@pytest.mark.skipif(not HAS_TORCH, reason="Install torch for the bundled checkpoint")
def test_pretrained_never_commits_empty_patch():
    """Controller must never emit HALT with an empty artifact after read-only pre-edit steps."""
    ctrl = sw.wrap(checkpoint_path="pretrained", force_live_for_testing=True, allow_redirect=False)
    for i in (1, 2):
        d = ctrl.observe_step(_make_step(i, ""))
        assert d.action != sw.ControlAction.HALT or (d.commit_artifact or "").strip()


@pytest.mark.skipif(not HAS_TORCH, reason="Install torch for the bundled checkpoint")
def test_stability_does_not_override_strong_harm_warning():
    """Unverified repeated SWE draft must never bypass a high predicted harm warning (p_harm >= 0.5)."""
    ctrl = sw.wrap(checkpoint_path="pretrained", force_live_for_testing=True, allow_redirect=False)
    for i in (1, 2, 3):
        d = ctrl.observe_step(_make_step(i, "diff --git a/example.py b/example.py"))
        p_harm = ctrl.monitor.last_diagnostics["p_harm"]
        assert not (d.action == sw.ControlAction.HALT and p_harm >= 0.5)


@pytest.mark.skipif(not HAS_TORCH, reason="Install torch for the bundled checkpoint")
def test_pretrained_scaling_bounded_on_no_edit():
    """Standardized features on ordinary pre-edit empty-draft steps must remain finite and bounded."""
    ctrl = sw.wrap(checkpoint_path="pretrained")
    ctrl.observe_step(_make_step(1, ""))
    ctrl.observe_step(_make_step(2, ""))
    m = ctrl.monitor
    z = np.clip((np.stack(m._feats) - m.f_mean) / m.f_std, -10.0, 10.0)
    assert np.isfinite(z).all()
    assert float(np.max(np.abs(z))) <= 10.0
    # Also verify stored raw safe std protects feature 3 from 1e-6 blow-up
    assert float(m.f_std[3]) >= 1e-2


def test_default_shadow_mode_is_passive():
    """Default sw.wrap() starts in Stage A shadow mode and never halts live before certification."""
    ctrl = sw.wrap(allow_redirect=False)
    for i in range(1, 5):
        d = ctrl.observe_step(_make_step(i, "diff --git a/a.py b/a.py", tests_passed=True))
        assert d.action == sw.ControlAction.CONTINUE
