"""End-to-end tests for V5 upgrades, OpenAI Agents adapter, evaluator, training, and CLI."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import stopwatch_control as sw
from stopwatch_control.adapters.openai_agents_adapter import StopwatchOpenAIRunHooks
from stopwatch_control.data import TrajectoryEpisode, episodes_to_training_samples
from stopwatch_control.trainer import (
    HAS_TORCH,
    TrainConfig,
    distill_teacher_to_student,
    train_counterfactual_monitor,
)


def test_v5_fixed_bet_concave_allocator_and_outcome_conditioned_harm():
    p_opt, growth = sw.solve_fixed_bet_concave_allocation(
        stratum_weights=[0.5, 0.5],
        stratum_costs=[1.0, 0.2],
        stratum_q=[0.005, 0.02],
        audit_budget_usd=0.20,
        lam=0.15,
        eps=0.025,
        p_min=0.16,
    )
    assert float(np.dot([0.5, 0.5], np.array([1.0, 0.2]) * p_opt)) <= 0.20 + 1e-5
    assert growth > 0.0
    # Outcome-conditioned selective auditing guardrail
    assert sw.outcome_conditioned_harm(True, trusted_exact_grader=True) == 0
    assert sw.outcome_conditioned_harm(False, trusted_exact_grader=True) is None
    assert sw.outcome_conditioned_harm(True, trusted_exact_grader=False) is None


def test_v5_bernoulli_evsi_and_exploration_floor():
    assert sw.bernoulli_evsi_1d(0.5, 0.25, 0.5) > 0.0
    assert sw.bernoulli_evsi_1d(0.5, 0.25, 0.5) < sw.gaussian_evpi_1d(0.5, 0.25, 0.5)
    cands = [
        sw.CheckpointCandidate(f"ep_{i}", 4, 0.3, 0.0, 0.35, 0.25, 0.10, 0.05)
        for i in range(10)
    ]
    picked = sw.select_counterfactual_branches(cands, budget_usd=0.40, lambda_cost=0.05, strategy="evsi_per_dollar", exploration_floor=0.25)
    assert len(picked) == 4


def test_within_task_stratified_auroc():
    # Static difficulty confound: task A all 1s, task B all 0s -> ignored by within-task;
    # task C mixed -> perfect separation => within_task_auroc == 1.0
    res = sw.within_task_stratified_auroc(
        task_ids=["A", "A", "B", "B", "C", "C"],
        y_true=[1, 1, 0, 0, 0, 1],
        y_score=[0.9, 0.8, 0.1, 0.2, 0.3, 0.7],
    )
    assert res["within_task_auroc"] == 1.0
    assert res["n_mixed_tasks"] == 1


def test_openai_agents_adapter_halts_on_stable_draft():
    ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", force_live_for_testing=True)
    hooks = StopwatchOpenAIRunHooks(ctrl, task_id="oai_1", goal="Capital of France?")

    class _Resp:
        def __init__(self, txt: str) -> None:
            self.output_text = txt

    asyncio.run(hooks.on_llm_end(None, None, _Resp("Paris")))
    assert hooks.should_halt is False
    asyncio.run(hooks.on_llm_end(None, None, _Resp("Paris")))
    assert hooks.should_halt is True
    assert hooks.best_commit_artifact == "Paris"


def test_stopwatch_cli_info_and_install_hooks():
    r1 = subprocess.run([sys.executable, "-m", "stopwatch_control.cli", "info"], check=True, capture_output=True, text=True)
    data = json.loads(r1.stdout)
    assert data["package"] == "stopwatch-control"
    r2 = subprocess.run(
        [sys.executable, "-m", "stopwatch_control.cli", "install-hooks", "--target", "claude-code"],
        check=True,
        capture_output=True,
        text=True,
    )
    cfg = json.loads(r2.stdout)
    assert "PostToolUse" in cfg["hooks"]
    assert "Stop" in cfg["hooks"]


def test_cli_hook_persists_session_history_across_calls(tmp_path: Path):
    from stopwatch_control.adapters.cli_hooks import handle_hook_payload

    db = str(tmp_path / "hooks.db")
    base_payload = {
        "session_id": "sess_persist_1",
        "tool_name": "bash",
        "tool_input": {"cmd": "pytest"},
        "tool_response": "48 passed",
        "exit_code": 0,
        "tests_passed": True,
        "patch": "diff --git a/fix.py\n+return utc_now()\n",
        "force_live": True,
    }
    r1 = handle_hook_payload(base_payload, event="PostToolUse", db_path=db)
    assert r1["step_idx"] == 1
    assert r1["continue"] is True

    # Second identical passing call should detect quiescence across process calls and HALT
    r2 = handle_hook_payload(base_payload, event="PostToolUse", db_path=db)
    assert r2["step_idx"] == 2
    assert r2["stopwatch_action"] == "HALT"
    assert r2["continue"] is False


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_full_train_distill_load_and_replay_pipeline(tmp_path: Path):
    eps = []
    for i in range(6):
        steps = [
            sw.AgentStep(
                task_id=f"t{i}",
                workflow="rag",
                goal="Find capital",
                step_idx=t,
                max_steps=4,
                action=sw.ActionRecord("search", f"q{t}"),
                observation=sw.ObsRecord("Paris is capital"),
                draft_output="Paris" if t >= 2 else "Unknown",
                status=sw.StatusVector(has_nonempty_draft=True),
                cost=sw.PriceLedger(uncached_write_tok=100, cached_read_tok=200, output_tok=20, step_usd=0.01),
                artifact_mode="rag_answer",
            )
            for t in range(1, 5)
        ]
        eps.append(TrajectoryEpisode(f"t{i}", "rag", "Find capital", steps, True, [False, True, True, True]))

    samples = episodes_to_training_samples(eps)
    t_pt = tmp_path / "teacher.pt"
    s_pt = tmp_path / "student.pt"
    teacher, tm = train_counterfactual_monitor(samples, TrainConfig(emb_dim=64, hidden_dim=32, num_layers=1, epochs=3), save_path=t_pt)
    assert tm["n_bt_pairs"] > 0
    _, dm = distill_teacher_to_student(teacher, samples, teacher_emb_dim=64, student_emb_dim=32, student_hidden=16, epochs=2, save_path=s_pt)
    assert dm["distill_loss"] >= 0.0

    ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", checkpoint_path=s_pt, force_live_for_testing=True)
    rep = sw.evaluate_halt_replay(eps, ctrl)
    assert rep["n_episodes"] == 6
    assert rep["paired_harm_rate"] == 0.0
    assert rep["step_savings_pct"] > 0.0


def test_pretrained_universal_monitor_and_bayes_index():
    """Verify bundled stopwatch_universal_v1.pt loads cleanly and produces bounded Bayes Cost-to-Harm scores."""
    assert sw.DEFAULT_UNIVERSAL_CHECKPOINT.exists()
    b_hi = sw.bayes_cost_to_harm_score(p_waste=0.9, p_harm=0.01, c_rem_usd=0.20)
    b_lo = sw.bayes_cost_to_harm_score(p_waste=0.1, p_harm=0.80, c_rem_usd=0.01)
    assert b_hi > b_lo > 0.0

    ub = sw.clopper_pearson_ucb(k_err=1, n_cal=100, delta=0.20)
    assert 0.01 < ub < 0.10

    if not HAS_TORCH:
        return

    ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", checkpoint_path="pretrained", force_live_for_testing=True)
    step = sw.AgentStep(
        task_id="u1",
        workflow="rag",
        goal="Compute 5 * 7",
        step_idx=1,
        max_steps=6,
        action=sw.ActionRecord(tool_name="solver", thought_text="5 * 7 = 35"),
        observation=sw.ObsRecord(text="35"),
        draft_output="35",
        status=sw.StatusVector(exit_code=0),
        cost=sw.PriceLedger(uncached_write_tok=120, output_tok=30),
    )
    dec = ctrl.observe_step(step)
    assert dec.action in (sw.ControlAction.CONTINUE, sw.ControlAction.HALT, sw.ControlAction.REDIRECT)
