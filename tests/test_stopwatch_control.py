"""End-to-end test suite for STOPWATCH 2.0 (stopwatch_control)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

import stopwatch_control as sw
from stopwatch_control.adapters.cli_hooks import handle_hook_payload
from stopwatch_control.adapters.langgraph_adapter import HAS_LANGGRAPH, StopwatchLangGraphMiddleware
from stopwatch_control.monitors import CounterfactualMonitorLoss, CounterfactualTemporalMonitor


def test_best_checkpoint_rescues_late_corruption():
    buf = sw.CheckpointRingBuffer(artifact_mode="git_diff")
    buf.record(1, "", verified_pass=False, quality_score=0.0)
    buf.record(2, "diff --git a/fix.py\n+return x + 1\n", verified_pass=True, quality_score=1.0)
    # Step 3 corrupts the patch (tests fail!)
    buf.record(3, "diff --git a/fix.py\n+return x + 2\n", verified_pass=False, quality_score=0.2)
    best = buf.best_checkpoint()
    assert best is not None
    assert best.step_idx == 2
    assert "+return x + 1" in best.artifact_text


def test_spectral_livelock_detects_period2_zombie_agent():
    tracker = sw.SpectralLivelockTracker(max_lag=5)
    e_a = np.array([1.0, 0.0, 0.0, 0.0])
    e_b = np.array([0.0, 1.0, 0.0, 0.0])
    # Period-2 checkerboard oscillation A -> B -> A -> B
    tracker.update(e_a, e_a, e_a)
    tracker.update(e_b, e_b, e_b)
    tracker.update(e_a, e_a, e_a)
    feats = tracker.update(e_b, e_b, e_b)
    assert feats["lag1_sim"] < 0.1
    assert feats["lag2_sim"] > 0.99
    assert feats["obs_novelty"] < 0.05


def test_tier0_monitor_latency_under_5ms_cpu():
    mon = sw.Tier0BehavioralMonitor()
    buf = sw.CheckpointRingBuffer()
    step = sw.AgentStep(
        task_id="lat_test",
        workflow="swe",
        goal="Fix bug",
        step_idx=3,
        max_steps=30,
        action=sw.ActionRecord("bash", "pytest tests/"),
        observation=sw.ObsRecord("1 passed", is_error=False, exit_code=0),
        draft_output="diff --git a/x.py\n+pass\n",
        status=sw.StatusVector(exit_code=0, tests_passed=True, has_nonempty_draft=True),
        cost=sw.PriceLedger(uncached_write_tok=200, cached_read_tok=2000, output_tok=120, step_usd=0.01),
    )
    t0 = time.perf_counter()
    for _ in range(100):
        mon.predict(step, buf)
    avg_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    assert avg_ms < 5.0


def test_memoized_grading_and_evpi_acquisition():
    # 20-step trace with 8 empty steps and 3 unique non-empty diffs -> only 3 grader calls!
    hashes = ["EMPTY"] * 8 + ["H1"] * 4 + ["H2"] * 5 + ["H3"] * 3
    grades, calls = sw.memoized_artifact_grade_sequence(hashes, "EMPTY", lambda idx: 1 if idx >= 12 else 0)
    assert calls == 3
    assert sum(grades) == 8

    cands = [
        # Dominated post-solution checkpoint (should be pruned by zero-model dominance)
        sw.CheckpointCandidate("ep1", 15, u_continue=0.98, u_halt=1.0, pred_redir_mu=0.9, pred_redir_sigma=0.2, pred_redir_cost_usd=0.2, min_redir_cost_usd=0.05),
        # High EVPI / cheap pre-fix checkpoint (should be selected first!)
        sw.CheckpointCandidate("ep2", 5, u_continue=0.50, u_halt=0.0, pred_redir_mu=0.52, pred_redir_sigma=0.30, pred_redir_cost_usd=0.10, min_redir_cost_usd=0.05),
        # Expensive, low-EVPI checkpoint
        sw.CheckpointCandidate("ep3", 2, u_continue=0.10, u_halt=0.0, pred_redir_mu=0.90, pred_redir_sigma=0.05, pred_redir_cost_usd=0.80, min_redir_cost_usd=0.05),
    ]
    picked = sw.select_counterfactual_branches(cands, budget_usd=0.20, lambda_cost=0.05, strategy="evpi_per_dollar")
    assert len(picked) == 1
    assert picked[0].episode_id == "ep2"


def test_sqlite_certifier_persistence_and_epoch_reset(tmp_path: Path):
    db = tmp_path / "sw.db"
    store = sw.WorkflowStateStore(db)
    key = store.make_key("swe", "qwen3-coder", "bash_v1")
    cert = sw.StagedCertifier(eps=0.05, alpha=0.05, n_candidates=2, u_max=1.0)
    for _ in range(130):
        cert.update_cohort([0.0, 0.0])
    assert cert.stage == "STAGE_B"
    store.save(key, cert)

    loaded = store.load(key)
    assert loaded is not None
    assert loaded.stage == "STAGE_B"
    assert bool(loaded.certified[0]) is True

    loaded.reset_for_new_epoch(new_u_max=4.0)
    assert loaded.epoch == 2
    assert bool(loaded.certified[0]) is False
    store.close()


class _FakeSWEAgent:
    def __init__(self, script):
        self.script = list(script)
        self.idx = 0
        self.redirects = []

    def step(self):
        out = self.script[self.idx]
        self.idx = min(self.idx + 1, len(self.script) - 1)
        return out

    def inject_redirect(self, message, overlay_restart, pinned_patch):
        self.redirects.append((message, overlay_restart, pinned_patch))


def test_swe_wrapper_halts_on_quiescent_passing_patch():
    script = [
        {"tool_name": "edit", "args_text": "fix.py", "observation": "edited", "exit_code": 0, "patch": "diff_1"},
        {"tool_name": "bash", "args_text": "pytest", "observation": "passed", "exit_code": 0, "tests_passed": True, "patch": "diff_1"},
        {"tool_name": "bash", "args_text": "pytest -v", "observation": "passed", "exit_code": 0, "tests_passed": True, "patch": "diff_1"},
        {"tool_name": "bash", "args_text": "extra check", "observation": "passed", "exit_code": 0, "tests_passed": True, "patch": "diff_1"},
    ]
    agent = _FakeSWEAgent(script)
    wrapped = sw.wrap(agent, budget_eps=0.03, force_live_for_testing=True)
    res = wrapped.run_episode("swe_1", "Fix issue", max_steps=10)
    assert res["halted_by_stopwatch"] is True
    assert res["steps_executed"] == 2  # halted right at quiescent passing step 2!
    assert res["final_patch"] == "diff_1"


def test_swe_wrapper_enforces_max_one_redirect():
    failing_step = {
        "tool_name": "bash",
        "args_text": "pytest tests/test_auth.py",
        "observation": "AssertionError: token expired",
        "exit_code": 1,
        "tests_passed": False,
        "patch": "",
    }
    agent = _FakeSWEAgent([failing_step] * 8)
    wrapped = sw.wrap(agent, budget_eps=0.03, force_live_for_testing=True)
    res = wrapped.run_episode("swe_loop", "Fix auth", max_steps=8)
    assert len(agent.redirects) == 1
    assert "[STOPWATCH REDIRECT]" in agent.redirects[0][0]
    assert res["steps_executed"] == 8


def test_langgraph_middleware_halts_with_command():
    ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", force_live_for_testing=True)
    mw = StopwatchLangGraphMiddleware(ctrl, task_id="rag_1", goal="Who won?", max_steps=10, workflow="rag")
    # Step 1: initial draft
    r1 = mw.after_model({"messages": [{"role": "assistant", "content": "Paris"}]})
    assert r1 is None
    # Step 2: identical draft -> Exact-Stable HALT!
    r2 = mw.after_model({"messages": [{"role": "assistant", "content": "Paris"}]})
    assert r2 is not None
    if HAS_LANGGRAPH:
        assert getattr(r2, "goto", None) == "__end__"


def test_cli_hook_handler_json_protocol():
    res = handle_hook_payload(
        {
            "session_id": "s1",
            "tool_name": "bash",
            "tool_input": {"cmd": "pytest"},
            "tool_response": "1 passed",
            "step_idx": 1,
            "exit_code": 0,
            "tests_passed": True,
            "patch": "diff_ok",
        },
        event="PostToolUse",
    )
    assert res["continue"] is True
    assert res["stopwatch_action"] == "CONTINUE"


@pytest.mark.skipif(CounterfactualTemporalMonitor is None, reason="torch not installed")
def test_pytorch_counterfactual_monitor_forward_backward():
    import torch

    model = CounterfactualTemporalMonitor(emb_dim=64, scalar_dim=17, hidden_dim=32, num_layers=1)
    loss_fn = CounterfactualMonitorLoss()
    embs = torch.randn(4, 6, 64)
    scals = torch.randn(4, 6, 17)
    preds, h_next = model(embs, scals)
    assert h_next.shape == (1, 4, 32)
    flat_preds = {k: v.reshape(-1, *v.shape[2:]) for k, v in preds.items()}
    y_out = torch.randint(0, 2, (24, 2)).float()
    adv = torch.randn(24)
    costs = torch.rand(24, 2)
    bt_pos = flat_preds["adv_redir"][:6]
    bt_neg = flat_preds["adv_redir"][6:12]
    loss = loss_fn(flat_preds, y_out, adv, costs, bt_pos, bt_neg)
    loss.backward()
    assert float(loss.item()) > 0.0
