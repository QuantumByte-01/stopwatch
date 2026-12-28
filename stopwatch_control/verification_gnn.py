"""Stage 3 (v0.6): Neural Discriminative Verification Acquisition (Bipartite GNN + VOI).

Models the partial Candidate x Test outcome matrix (+1 pass, -1 fail, 0 unknown) using a
lightweight 2-layer bipartite message-passing GNN and selects the unobserved verification
check v* maximizing exact Bayesian Value of Information:
    VOI(v) = E_{o_v}[max_i P(correct_i | o_v)] - max_i P(correct_i) - C_v
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@dataclass
class CandidateTestMatrix:
    """Tracks partial verification outcomes across candidates (rows) and tests (cols).

    Entry semantics: +1 = observed pass, -1 = observed fail, 0 = unknown/unexecuted.
    """

    candidate_ids: List[str]
    test_ids: List[str]
    test_costs: np.ndarray  # shape (V,) USD cost per test execution
    matrix: np.ndarray      # shape (K, V) values in {-1, 0, +1}

    @classmethod
    def empty(
        cls,
        candidate_ids: Sequence[str],
        test_ids: Sequence[str],
        test_costs: Optional[Sequence[float]] = None,
    ) -> "CandidateTestMatrix":
        k = len(candidate_ids)
        v = len(test_ids)
        costs = (
            np.asarray(test_costs, dtype=np.float32)
            if test_costs is not None
            else np.full((v,), 0.01, dtype=np.float32)
        )
        return cls(
            candidate_ids=list(candidate_ids),
            test_ids=list(test_ids),
            test_costs=costs,
            matrix=np.zeros((k, v), dtype=np.int8),
        )

    def record_outcome(self, cand_idx: int, test_idx: int, passed: bool) -> None:
        self.matrix[cand_idx, test_idx] = 1 if passed else -1

    def unobserved_tests(self) -> List[int]:
        """Indices of tests that still have at least one unknown candidate entry."""
        if self.matrix.size == 0:
            return []
        return [j for j in range(self.matrix.shape[1]) if bool(np.any(self.matrix[:, j] == 0))]


def compute_test_voi(
    cand_probs: Sequence[float],
    test_pass_probs: np.ndarray,   # shape (K, V): P(candidate i passes test j)
    test_costs: Sequence[float],   # shape (V,)
    value_per_solve: float = 1.0,
    unobserved_mask: Optional[Sequence[bool]] = None,
) -> List[Tuple[int, float, float]]:
    """Compute exact Bayesian Value of Information for each candidate verification test.

    Returns list of `(test_idx, voi_score, discriminative_entropy)` sorted descending by `voi_score`.
    """
    p = np.asarray(cand_probs, dtype=np.float64)
    p = np.clip(p, 1e-8, 1.0)
    p = p / p.sum()
    k, v = test_pass_probs.shape
    if k == 0 or v == 0:
        return []
    prior_best = float(np.max(p))
    results: List[Tuple[int, float, float]] = []

    for j in range(v):
        if unobserved_mask is not None and not unobserved_mask[j]:
            continue
        q_pass = np.clip(test_pass_probs[:, j].astype(np.float64), 1e-4, 1.0 - 1e-4)
        q_fail = 1.0 - q_pass
        p_o_pass = float(np.dot(p, q_pass))
        p_o_fail = float(np.dot(p, q_fail))

        post_best_pass = float(np.max((p * q_pass) / max(p_o_pass, 1e-12)))
        post_best_fail = float(np.max((p * q_fail) / max(p_o_fail, 1e-12)))
        exp_post_best = p_o_pass * post_best_pass + p_o_fail * post_best_fail

        info_gain = max(0.0, exp_post_best - prior_best)
        voi = value_per_solve * info_gain - float(test_costs[j])

        # Binary predictive entropy of test outcome (tie-break / diagnostic)
        ent = -(
            p_o_pass * math.log2(max(p_o_pass, 1e-12))
            + p_o_fail * math.log2(max(p_o_fail, 1e-12))
        )
        results.append((j, float(voi), float(ent)))

    results.sort(key=lambda item: (item[1], item[2]), reverse=True)
    return results


def recommend_verify_test(
    matrix: CandidateTestMatrix,
    cand_probs: Sequence[float],
    pass_prob_matrix: np.ndarray,
    value_per_solve: float = 1.0,
    min_voi: float = 0.0,
) -> Optional[Tuple[str, float, float]]:
    """Return (test_id, voi_score, entropy) for best unobserved test iff voi_score > min_voi."""
    unobs = [bool(np.any(matrix.matrix[:, j] == 0)) for j in range(matrix.matrix.shape[1])]
    ranked = compute_test_voi(
        cand_probs=cand_probs,
        test_pass_probs=pass_prob_matrix,
        test_costs=matrix.test_costs,
        value_per_solve=value_per_solve,
        unobserved_mask=unobs,
    )
    if not ranked:
        return None
    best_j, best_voi, best_ent = ranked[0]
    if best_voi <= min_voi:
        return None
    return matrix.test_ids[best_j], best_voi, best_ent


if HAS_TORCH:

    class _BipartiteMPLayer(nn.Module):
        """One Candidate <-> Test message-passing layer with edge-type conditioning."""

        def __init__(self, d_model: int) -> None:
            super().__init__()
            self.msg_c2t_pass = nn.Linear(d_model, d_model)
            self.msg_c2t_fail = nn.Linear(d_model, d_model)
            self.msg_t2c_pass = nn.Linear(d_model, d_model)
            self.msg_t2c_fail = nn.Linear(d_model, d_model)
            self.norm_c = nn.LayerNorm(d_model)
            self.norm_t = nn.LayerNorm(d_model)

        def forward(
            self,
            c_h: torch.Tensor,   # (K, d)
            t_h: torch.Tensor,   # (V, d)
            obs_mat: torch.Tensor,  # (K, V) values in {-1, 0, +1}
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            pass_m = (obs_mat > 0.5).float()
            fail_m = (obs_mat < -0.5).float()

            # Candidate -> Test
            c_deg_t = (pass_m + fail_m).sum(dim=0, keepdim=True).T.clamp(min=1.0)
            m_c2t = (pass_m.T @ self.msg_c2t_pass(c_h) + fail_m.T @ self.msg_c2t_fail(c_h)) / c_deg_t
            t_out = self.norm_t(t_h + F.gelu(m_c2t))

            # Test -> Candidate
            t_deg_c = (pass_m + fail_m).sum(dim=1, keepdim=True).clamp(min=1.0)
            m_t2c = (pass_m @ self.msg_t2c_pass(t_out) + fail_m @ self.msg_t2c_fail(t_out)) / t_deg_c
            c_out = self.norm_c(c_h + F.gelu(m_t2c))
            return c_out, t_out

    class CandidateTestBipartiteGNN(nn.Module):
        """2-layer bipartite GNN predicting missing P(candidate i passes test j)."""

        def __init__(self, in_dim: int = 16, d_model: int = 64, num_layers: int = 2) -> None:
            super().__init__()
            self.cand_in = nn.Linear(in_dim, d_model)
            self.test_in = nn.Linear(in_dim, d_model)
            self.layers = nn.ModuleList([_BipartiteMPLayer(d_model) for _ in range(num_layers)])
            self.edge_head = nn.Sequential(
                nn.Linear(d_model * 3, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )

        def forward(
            self,
            cand_feats: torch.Tensor,  # (K, in_dim)
            test_feats: torch.Tensor,  # (V, in_dim)
            obs_mat: torch.Tensor,     # (K, V) in {-1, 0, +1}
        ) -> torch.Tensor:
            """Return logits matrix (K, V) for P(candidate i passes test j)."""
            c_h = F.gelu(self.cand_in(cand_feats))
            t_h = F.gelu(self.test_in(test_feats))
            for layer in self.layers:
                c_h, t_h = layer(c_h, t_h, obs_mat)
            k, v = c_h.size(0), t_h.size(0)
            c_exp = c_h.unsqueeze(1).expand(k, v, -1)
            t_exp = t_h.unsqueeze(0).expand(k, v, -1)
            pair = torch.cat([c_exp, t_exp, c_exp * t_exp], dim=-1)
            return self.edge_head(pair).squeeze(-1)

        def predict_proba(
            self,
            cand_feats: torch.Tensor,
            test_feats: torch.Tensor,
            obs_mat: torch.Tensor,
        ) -> np.ndarray:
            self.eval()
            with torch.no_grad():
                return torch.sigmoid(self.forward(cand_feats, test_feats, obs_mat)).cpu().numpy()

else:  # pragma: no cover
    CandidateTestBipartiteGNN = None  # type: ignore[assignment]
