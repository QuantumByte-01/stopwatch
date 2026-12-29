"""Stage 2 (v0.5): Masked Future Checkpoint Supervision (A, B, C) & Multi-Horizon Forecaster.

Decomposes future compute value into two orthogonal mechanisms:
    C - A = (B - A) + (C - B)
where:
  - A = R(f_theta(H_t,   M_t))    [select from current memory using current history]
  - B = R(f_theta(H_{t+h}, M_t))  [retrospective rerank: future history, masked current memory]
  - C = R(f_theta(H_{t+h}, M_{t+h})) [future history with expanded candidate memory]

Supports three competing training objectives head-to-head:
  - 'direct_ac':     predict 4-class P(A, C)
  - 'joint_abc':     predict 8-class P(A, B, C)
  - 'auxiliary_abc': factorized P(A, C) * P(B | A, C)
plus optional self-supervised stop-gradient latent forecasting with VICReg variance floor.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@dataclass(frozen=True)
class ABCState:
    """Exact masked future checkpoint supervision record for one (t, h) prefix pair."""

    step_idx: int
    horizon: int
    a: int  # 0 or 1: R(f_theta(H_t, M_t))
    b: int  # 0 or 1: R(f_theta(H_{t+h}, M_t))
    c: int  # 0 or 1: R(f_theta(H_{t+h}, M_{t+h}))

    @property
    def delta_rerank(self) -> int:
        return self.b - self.a

    @property
    def delta_expand(self) -> int:
        return self.c - self.b

    @property
    def class_ac(self) -> int:
        """0:(0,0), 1:(0,1), 2:(1,0), 3:(1,1)."""
        return 2 * self.a + self.c

    @property
    def class_abc(self) -> int:
        """0..7 encoding 4A + 2B + C."""
        return 4 * self.a + 2 * self.b + self.c

    @property
    def label_str(self) -> str:
        return f"{self.a}{self.b}{self.c}"


def build_masked_abc_targets(
    cand_probs_t: Sequence[float],
    cand_probs_th_masked_mt: Sequence[float],
    cand_probs_th_full: Sequence[float],
    cand_grades_mt: Sequence[int],
    cand_grades_full: Sequence[int],
    step_idx: int = 0,
    horizon: int = 1,
) -> ABCState:
    """Construct exact (A, B, C) target from a frozen/out-of-fold selector f_theta.

    Computes A, B, and C independently so empty initial memory M_t expanding to a
    correct candidate in M_{t+h} correctly yields (0, 0, 1) rather than (0, 0, 0).
    """
    a = 0
    if len(cand_probs_t) > 0 and len(cand_grades_mt) > 0:
        idx_a = int(np.argmax(np.asarray(cand_probs_t, dtype=np.float32)))
        a = int(bool(cand_grades_mt[min(idx_a, len(cand_grades_mt) - 1)]))

    b = 0
    if len(cand_probs_th_masked_mt) > 0 and len(cand_grades_mt) > 0:
        idx_b = int(np.argmax(np.asarray(cand_probs_th_masked_mt, dtype=np.float32)))
        b = int(bool(cand_grades_mt[min(idx_b, len(cand_grades_mt) - 1)]))

    c = 0
    if len(cand_probs_th_full) > 0 and len(cand_grades_full) > 0:
        idx_c = int(np.argmax(np.asarray(cand_probs_th_full, dtype=np.float32)))
        c = int(bool(cand_grades_full[min(idx_c, len(cand_grades_full) - 1)]))

    return ABCState(step_idx=step_idx, horizon=horizon, a=a, b=b, c=c)


def summarize_abc_distribution(states: Sequence[ABCState]) -> Dict[str, int]:
    """Count all 8 (A, B, C) states for empirical analysis (e.g. 010 recovery-then-displacement)."""
    counts = {f"{a}{b}{c}": 0 for a in (0, 1) for b in (0, 1) for c in (0, 1)}
    for st in states:
        counts[st.label_str] += 1
    return counts


if HAS_TORCH:

    class MultiHorizonComputeForecaster(nn.Module):
        """Multi-horizon forecaster predicting value of reranking vs. expanding candidate memory."""

        def __init__(
            self,
            d_model: int = 128,
            horizons: Tuple[int, ...] = (1, 2, 4),
            mode: str = "auxiliary_abc",  # "direct_ac" | "joint_abc" | "auxiliary_abc"
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            if mode not in ("direct_ac", "joint_abc", "auxiliary_abc"):
                raise ValueError(f"Unsupported mode: {mode}")
            self.d_model = d_model
            self.horizons = tuple(horizons)
            self.n_horizons = len(self.horizons)
            self.mode = mode

            self.backbone = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            # Heads emit per-horizon predictions stacked as (B, n_horizons, C)
            self.ac_head = nn.Linear(d_model, self.n_horizons * 4)
            self.b_given_ac_head = nn.Linear(d_model, self.n_horizons * 4)
            self.joint_abc_head = nn.Linear(d_model, self.n_horizons * 8)
            self.cost_head = nn.Linear(d_model, self.n_horizons)
            # Self-supervised stop-gradient future latent predictor g_theta(z_t, h)
            self.future_latent_head = nn.Linear(d_model, self.n_horizons * d_model)

        def forward(self, z_t: torch.Tensor) -> Dict[str, torch.Tensor]:
            h = self.backbone(z_t)
            bsz = h.size(0)
            out: Dict[str, torch.Tensor] = {
                "cost_pred": F.softplus(self.cost_head(h)),
                "future_latents": self.future_latent_head(h).view(bsz, self.n_horizons, self.d_model),
            }
            if self.mode == "joint_abc":
                out["joint_logits"] = self.joint_abc_head(h).view(bsz, self.n_horizons, 8)
            else:
                out["ac_logits"] = self.ac_head(h).view(bsz, self.n_horizons, 4)
                if self.mode == "auxiliary_abc":
                    out["b_given_ac_logits"] = self.b_given_ac_head(h).view(bsz, self.n_horizons, 4)
            return out

        def compute_loss(
            self,
            preds: Dict[str, torch.Tensor],
            target_a: torch.Tensor,            # (B, H) long {0, 1}
            target_b: torch.Tensor,            # (B, H) long {0, 1}
            target_c: torch.Tensor,            # (B, H) long {0, 1}
            valid_mask: torch.Tensor,          # (B, H) bool
            target_cost: Optional[torch.Tensor] = None,       # (B, H) float
            target_future_z: Optional[torch.Tensor] = None,   # (B, H, d_model)
            w_b: float = 0.7,
            w_cost: float = 0.25,
            w_future: float = 0.15,
            w_var: float = 0.05,
        ) -> torch.Tensor:
            m = valid_mask.float()
            denom = m.sum().clamp(min=1.0)
            ac_idx = (2 * target_a + target_c).long()
            abc_idx = (4 * target_a + 2 * target_b + target_c).long()

            if self.mode == "joint_abc":
                logits = preds["joint_logits"].permute(0, 2, 1)  # (B, 8, H)
                ce = F.cross_entropy(logits, abc_idx, reduction="none")
                loss = (ce * m).sum() / denom
            else:
                ac_logits = preds["ac_logits"].permute(0, 2, 1)  # (B, 4, H)
                ce_ac = F.cross_entropy(ac_logits, ac_idx, reduction="none")
                loss = (ce_ac * m).sum() / denom
                if self.mode == "auxiliary_abc":
                    # P(B=1 | A, C) selected at the ground-truth (A, C) cell
                    b_logits_all = preds["b_given_ac_logits"]  # (B, H, 4)
                    b_logit_sel = b_logits_all.gather(dim=-1, index=ac_idx.unsqueeze(-1)).squeeze(-1)
                    bce_b = F.binary_cross_entropy_with_logits(b_logit_sel, target_b.float(), reduction="none")
                    loss = loss + w_b * ((bce_b * m).sum() / denom)

            if target_cost is not None and w_cost > 0.0:
                c_loss = F.smooth_l1_loss(preds["cost_pred"], target_cost, reduction="none")
                loss = loss + w_cost * ((c_loss * m).sum() / denom)

            # Self-supervised future latent forecasting (stop-gradient + VICReg std floor)
            if target_future_z is not None and w_future > 0.0:
                pred_fz = preds["future_latents"]
                mse_fz = ((pred_fz - target_future_z.detach()) ** 2).mean(dim=-1)
                loss_fz = (mse_fz * m).sum() / denom
                # Variance floor prevents trivial representation collapse
                std_fz = torch.sqrt(pred_fz.var(dim=0, unbiased=False) + 1e-4)
                loss_var = F.relu(0.5 - std_fz).mean()
                loss = loss + w_future * loss_fz + w_var * loss_var

            return loss

        def predict_compute_values(self, z_t: torch.Tensor, horizon_idx: int = 0) -> Dict[str, torch.Tensor]:
            """Decode interpretable compute-allocation probabilities and marginal values."""
            with torch.no_grad():
                out = self.forward(z_t)
                if self.mode == "joint_abc":
                    p_abc = F.softmax(out["joint_logits"][:, horizon_idx, :], dim=-1)  # (B, 8)
                    # Index 4A + 2B + C
                    p_a = p_abc[:, 4] + p_abc[:, 5] + p_abc[:, 6] + p_abc[:, 7]
                    p_b = p_abc[:, 2] + p_abc[:, 3] + p_abc[:, 6] + p_abc[:, 7]
                    p_c = p_abc[:, 1] + p_abc[:, 3] + p_abc[:, 5] + p_abc[:, 7]
                    p_reg = p_abc[:, 4] + p_abc[:, 6]  # A=1, C=0
                else:
                    p_ac = F.softmax(out["ac_logits"][:, horizon_idx, :], dim=-1)  # (B, 4) -> 00, 01, 10, 11
                    p_a = p_ac[:, 2] + p_ac[:, 3]
                    p_c = p_ac[:, 1] + p_ac[:, 3]
                    p_reg = p_ac[:, 2]  # A=1, C=0
                    if self.mode == "auxiliary_abc":
                        p_b_given_ac = torch.sigmoid(out["b_given_ac_logits"][:, horizon_idx, :])
                        p_b = (p_ac * p_b_given_ac).sum(dim=-1)
                    else:
                        p_b = p_a  # direct_ac does not separately model B
                return {
                    "p_A": p_a,
                    "p_B": p_b,
                    "p_C": p_c,
                    "delta_rerank": p_b - p_a,
                    "delta_expand": p_c - p_b,
                    "p_regression": p_reg,
                    "est_rem_cost_usd": out["cost_pred"][:, horizon_idx],
                }

else:  # pragma: no cover
    MultiHorizonComputeForecaster = None  # type: ignore[assignment]
