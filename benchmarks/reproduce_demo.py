"""One-command zero-API-key demonstration of all STOPWATCH v1.0.0 modules.

Exercises:
  1. Offline execution profiler (`stopwatch analyze --demo`)
  2. v0.4 NeuralCandidateMemory + Cross-Attention checkpoint selection
  3. v0.5 Masked future supervision (A, B, C) & Auxiliary ABC forecaster
  4. v0.6 CandidateTestBipartiteGNN + exact Bayesian VOI test selection
  5. v0.7-v0.8 5-action OfflineIQLController (shadow-safe by default)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import stopwatch_control as sw
from stopwatch_control.profiler import load_demo_report


def main() -> None:
    report = load_demo_report()
    print("=== 1. Offline Profiler (bundled demo_traces.jsonl, zero API key) ===")
    print(json.dumps({k: v for k, v in report.items() if k != "episodes"}, indent=2))

    if not sw.candidate_memory.HAS_TORCH:
        print("\nPyTorch not installed — skipping neural module smoke checks.")
        return

    import torch

    # 2. v0.4 Neural Candidate Memory
    mem = sw.NeuralCandidateMemory(emb_dim=64, scalar_dim=17, d_model=32, nhead=4, num_gru_layers=1)
    he = torch.randn(1, 5, 64)
    hs = torch.randn(1, 5, 17)
    ce = torch.randn(1, 3, 64)
    cs = torch.randn(1, 3, 8)
    out = mem(he, hs, ce, cs)
    print(f"\n=== 2. v0.4 NeuralCandidateMemory ===\ncand_probs={[round(x, 3) for x in out['cand_probs'][0].tolist()]} | p_exists={torch.sigmoid(out['exists_logit'][0]).item():.3f}")

    # 3. v0.5 Multi-Horizon Auxiliary ABC Forecaster
    fc = sw.MultiHorizonComputeForecaster(d_model=32, horizons=(1, 2, 4), mode="auxiliary_abc")
    vals = fc.predict_compute_values(out["pooled_state"], horizon_idx=0)
    print(
        f"\n=== 3. v0.5 MultiHorizonComputeForecaster (auxiliary_abc) ===\n"
        f"p_A={vals['p_A'].item():.3f} p_B={vals['p_B'].item():.3f} p_C={vals['p_C'].item():.3f} | "
        f"delta_rerank={vals['delta_rerank'].item():+.3f} delta_expand={vals['delta_expand'].item():+.3f}"
    )

    # 4. v0.6 CandidateTestBipartiteGNN + Bayesian VOI
    mat = sw.CandidateTestMatrix.empty(["patch_A", "patch_B", "patch_C"], ["t1", "t2", "t3"], test_costs=[0.01, 0.02, 0.05])
    mat.record_outcome(0, 0, True)
    mat.record_outcome(1, 0, True)
    mat.record_outcome(2, 0, False)
    gnn = sw.CandidateTestBipartiteGNN(in_dim=8, d_model=16, num_layers=2)
    p_pass = gnn.predict_proba(torch.randn(3, 8), torch.randn(3, 8), torch.tensor(mat.matrix, dtype=torch.float32))
    ranked = sw.compute_test_voi([0.45, 0.45, 0.10], p_pass, mat.test_costs, value_per_solve=1.0)
    print(f"\n=== 4. v0.6 Bipartite GNN VOI ===\ntop_test={mat.test_ids[ranked[0][0]]} voi={ranked[0][1]:+.4f} entropy={ranked[0][2]:.3f}")

    # 5. v0.7-v0.8 Offline IQL 5-Action Policy
    iql = sw.OfflineIQLController(state_dim=10, hidden_dim=32)
    state = np.zeros(10, dtype=np.float32)
    act_shadow, _ = iql.select_action(state, certifier_live=False)
    act_live, _ = iql.select_action(state, available_mask=[True, True, True, False, False], has_eligible_artifact=True, certifier_live=True)
    print(f"\n=== 5. v0.7-v0.8 OfflineIQLController ===\nshadow_action={act_shadow} | simulated_live_action={act_live}")


if __name__ == "__main__":
    main()
