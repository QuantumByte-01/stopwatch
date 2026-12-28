"""Tests covering all STOPWATCH v0.4 -> v1.0 stages."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import stopwatch_control as sw
from stopwatch_control.importers import (
    load_termination_lag_jsonl,
    load_termination_lag_parquet_split,
    split_by_issue_id,
)
from stopwatch_control.trainer import HAS_TORCH


def _step(i: int, draft: str, workflow: str = "swe", is_err: bool = False, tests_passed=None) -> sw.AgentStep:
    return sw.AgentStep(
        task_id="n1",
        workflow=workflow,
        goal="Fix bug in parser",
        step_idx=i,
        max_steps=16,
        action=sw.ActionRecord(tool_name="editor", args_text=f"edit_{i}"),
        observation=sw.ObsRecord(text="tests failed" if is_err else "ok", is_error=is_err),
        draft_output=draft,
        status=sw.StatusVector(exit_code=1 if is_err else 0, is_error=is_err, tests_passed=tests_passed, has_nonempty_draft=bool(draft)),
        cost=sw.PriceLedger(uncached_write_tok=200, cached_read_tok=100, output_tok=40, step_usd=0.002),
        artifact_mode="git_diff" if workflow == "swe" else "rag_answer",
    )


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_v04_neural_candidate_memory_and_checkpoint_ranking():
    import torch

    mem = sw.NeuralCandidateMemory(emb_dim=64, scalar_dim=17, d_model=32, nhead=4, num_gru_layers=1)
    he = torch.randn(2, 6, 64)
    hs = torch.randn(2, 6, 17)
    ce = torch.randn(2, 3, 64)
    cs = torch.randn(2, 3, 8)
    cm = torch.tensor([[True, True, True], [True, True, False]])
    cy = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])

    out = mem(he, hs, ce, cs, cand_mask=cm)
    assert out["cand_probs"].shape == (2, 3)
    assert torch.isclose(out["cand_probs"][0].sum(), torch.tensor(1.0), atol=1e-4)
    assert float(out["cand_probs"][1, 2]) < 1e-3

    loss = sw.checkpoint_selector_loss(out["cand_logits"], cy, cm, out["exists_logit"])
    assert torch.isfinite(loss) and float(loss) > 0.0

    # Runtime wrapper + CheckpointRingBuffer neural score integration
    rt = sw.NeuralCheckpointSelectorRuntime(model=mem, emb_dim=64, scalar_dim=17, artifact_mode="git_diff")
    buf = sw.CheckpointRingBuffer(artifact_mode="git_diff")
    for idx, art in ((1, "diff A"), (2, "diff B")):
        s = _step(idx, art)
        buf.record(idx, art, verified_pass=False, quality_score=0.5)
        rt.observe(s)
    b_step, b_art, scores, p_ex = rt.select_best(_step(2, "diff B"), buf)
    assert b_step in (1, 2) and b_art in ("diff A", "diff B")
    assert 0.0 <= p_ex <= 1.0
    assert buf.best_checkpoint(neural_scores={1: 0.99, 2: 0.01}).step_idx == 1


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_v05_masked_abc_targets_and_all_three_forecaster_modes():
    import torch

    st_010 = sw.build_masked_abc_targets(
        cand_probs_t=[0.8, 0.2],
        cand_probs_th_masked_mt=[0.1, 0.9],
        cand_probs_th_full=[0.1, 0.2, 0.7],
        cand_grades_mt=[0, 1],
        cand_grades_full=[0, 1, 0],
        step_idx=3,
        horizon=2,
    )
    assert st_010.label_str == "010"
    assert st_010.delta_rerank == 1 and st_010.delta_expand == -1
    dist = sw.summarize_abc_distribution([st_010])
    assert dist["010"] == 1 and sum(dist.values()) == 1

    z = torch.randn(4, 32)
    ta = torch.randint(0, 2, (4, 3))
    tb = torch.randint(0, 2, (4, 3))
    tc = torch.randint(0, 2, (4, 3))
    vm = torch.ones((4, 3), dtype=torch.bool)
    tcost = torch.rand(4, 3)
    tfz = torch.randn(4, 3, 32)

    for mode in ("direct_ac", "joint_abc", "auxiliary_abc"):
        fc = sw.MultiHorizonComputeForecaster(d_model=32, horizons=(1, 2, 4), mode=mode)
        out = fc(z)
        loss = fc.compute_loss(out, ta, tb, tc, vm, target_cost=tcost, target_future_z=tfz)
        assert torch.isfinite(loss) and float(loss) > 0.0
        vals = fc.predict_compute_values(z, horizon_idx=1)
        assert vals["delta_rerank"].shape == (4,)
        assert vals["delta_expand"].shape == (4,)


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_v06_bipartite_gnn_voi_and_verify_action():
    import torch

    mat = sw.CandidateTestMatrix.empty(["c1", "c2", "c3"], ["t1", "t2", "t3"], test_costs=[0.01, 0.02, 0.50])
    mat.record_outcome(0, 0, True)
    mat.record_outcome(1, 0, True)
    mat.record_outcome(2, 0, False)
    assert mat.unobserved_tests() == [1, 2]

    gnn = sw.CandidateTestBipartiteGNN(in_dim=8, d_model=16, num_layers=2)
    probs = gnn.predict_proba(torch.randn(3, 8), torch.randn(3, 8), torch.tensor(mat.matrix, dtype=torch.float32))
    assert probs.shape == (3, 3) and np.all((probs >= 0.0) & (probs <= 1.0))

    # Construct an informative discriminative test t2 vs uninformative expensive test t3
    disc_probs = np.array([[1.0, 0.95, 0.5], [1.0, 0.05, 0.5], [0.0, 0.5, 0.5]])
    rec = sw.recommend_verify_test(mat, [0.45, 0.45, 0.10], disc_probs, value_per_solve=1.0, min_voi=0.05)
    assert rec is not None and rec[0] == "t2" and rec[1] > 0.10


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_v07_v08_offline_iql_update_and_safety_gates():
    import torch

    iql = sw.OfflineIQLController(state_dim=10, num_actions=len(sw.ACTION_SPACE), hidden_dim=32)
    opt = torch.optim.Adam(iql.parameters(), lr=1e-3)
    s = torch.randn(16, 10)
    a = torch.randint(0, 5, (16,))
    r = torch.randn(16)
    ns = torch.randn(16, 10)
    d = torch.zeros(16)

    losses = iql.iql_losses(s, a, r, ns, d)
    assert torch.isfinite(losses["total"])
    opt.zero_grad()
    losses["total"].backward()
    opt.step()
    iql.soft_update_targets(0.05)

    fqi_loss = iql.fitted_q_iteration_step(s, a, r, ns, d)
    assert torch.isfinite(fqi_loss)

    # Shadow mode ALWAYS returns CONTINUE
    act_sh, _ = iql.select_action(np.zeros(10), certifier_live=False)
    assert act_sh == "CONTINUE"

    # Never selects COMMIT without an eligible artifact
    act_no_art, _ = iql.select_action(np.zeros(10), available_mask=[True, False, True, False, False], has_eligible_artifact=False, certifier_live=True)
    assert act_no_art != "COMMIT"


def test_v09_v10_profiler_demo_cli_and_termination_lag_importer(tmp_path: Path):
    rep = sw.load_demo_report()
    assert rep["executions"] == 3
    assert rep["detected_verification_loops"] == 1
    assert rep["confirmed_late_regressions"] == 1
    assert rep["potential_cost_reduction_pct"] > 0.0

    # Without trusted_grades, correctness-dependent fields MUST be 'unknown'
    ungraded = sw.analyze_traces(sw.DEFAULT_DEMO_TRACES, trusted_grades=False)
    assert ungraded["confirmed_solves"] == "unknown"
    assert ungraded["confirmed_late_regressions"] == "unknown"

    proc = subprocess.run(
        [sys.executable, "-m", "stopwatch_control.cli", "analyze", "--demo"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_rep = json.loads(proc.stdout)
    assert cli_rep["executions"] == 3

    # Test leak-free termination-lag importer + issue-grouped split
    tl_file = tmp_path / "tl.jsonl"
    rows = [
        {"instance_id": f"django__{i}", "model": m, "framework": "openhands", "steps": [{"action": "bash", "resolved": True, "c_t": True}], "patch_grades": {"p1": True}}
        for i in range(5)
        for m in ("qwen3", "laguna")
    ]
    tl_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    eps = load_termination_lag_jsonl(tl_file)
    assert len(eps) == 10
    # Sealed grade fields stripped from observable_steps
    assert "resolved" not in eps[0].observable_steps[0]
    assert "c_t" not in eps[0].observable_steps[0]
    assert eps[0].sealed_patch_grades["p1"] is True

    tr, cal, te = split_by_issue_id(eps, 0.6, 0.2, seed=42)
    tr_ids = {e.issue_id for e in tr}
    cal_ids = {e.issue_id for e in cal}
    te_ids = {e.issue_id for e in te}
    assert tr_ids.isdisjoint(cal_ids) and tr_ids.isdisjoint(te_ids) and cal_ids.isdisjoint(te_ids)


def test_termination_lag_dual_parquet_importer(tmp_path: Path):
    pyarrow = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    p_tbl = pyarrow.table(
        {
            "instance_id": ["sympy__1", "sympy__1"],
            "patch_id": ["p1", "p2"],
            "patch": ["diff --git a/x.py\n+fix", "diff --git a/x.py\n+broken"],
            "resolved": [True, False],
            "dependency_files_removed": [0, 3],
        }
    )
    t_tbl = pyarrow.table(
        {
            "instance_id": ["sympy__1"],
            "model": ["qwen3-coder-30b"],
            "benchmark": ["swe-bench-verified"],
            "framework": ["openhands"],
            "run": ["r0"],
            "first_edit": [2],
            "first_correct": [2],
            "stop": [3],
            "finished": [True],
            "resolved": [False],
            "step_patch_ids": [[None, "p1", "p2"]],
            "final_patch_id": ["p2"],
            "task_prompt": ["Fix bug"],
            "trajectory": [
                json.dumps(
                    [
                        {"step": 1, "message": "read", "tool_calls": [{"tool": "bash"}], "observations": ["ok"]},
                        {"step": 2, "message": "edit", "tool_calls": [{"tool": "file_editor"}], "observations": ["passed"]},
                        {"step": 3, "message": "refactor", "tool_calls": [{"tool": "file_editor"}], "observations": ["failed"]},
                    ]
                )
            ],
            "trajectory_complete": [True],
        }
    )
    p_file = tmp_path / "patches.parquet"
    t_file = tmp_path / "trajectories.parquet"
    pq.write_table(p_tbl, p_file)
    pq.write_table(t_tbl, t_file)

    eps = load_termination_lag_parquet_split(t_file, p_file)
    assert len(eps) == 1
    ep = eps[0]
    assert ep.has_stripped_deps is True
    assert ep.complete_logs is True
    assert ep.sealed_patch_grades == {"p1": True, "p2": False}
    for st in ep.observable_steps:
        assert "resolved" not in st
        assert "first_correct" not in st
        assert "stop" not in st
    assert ep.observable_steps[1]["patch_id"] == "p1"
    assert ep.observable_steps[2]["dependency_files_removed"] == 3
