"""Stage 4 (v0.7 & v0.8): Counterfactual Action-Value & Offline Sequential RL (IQL / FQI).

Operates over the 5-action compute-allocation space:
    ACTION_SPACE = ("CONTINUE", "VERIFY", "COMMIT", "REDIRECT", "RESTART")
using Implicit Q-Learning (IQL) with expectile value regression and advantage-weighted
policy extraction (AWR) to avoid out-of-distribution action overestimation on offline traces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ACTION_SPACE: Tuple[str, ...] = ("CONTINUE", "VERIFY", "COMMIT", "REDIRECT", "RESTART")
ACTION_TO_IDX: Dict[str, int] = {name: idx for idx, name in enumerate(ACTION_SPACE)}

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@dataclass(frozen=True)
class RLTransitionBatch:
    """Offline transition batch (s, a, r, s', done, avail_mask)."""

    states: np.ndarray        # (N, state_dim)
    actions: np.ndarray       # (N,) int in 0..4
    rewards: np.ndarray       # (N,) float
    next_states: np.ndarray   # (N, state_dim)
    dones: np.ndarray         # (N,) float {0, 1}
    next_masks: Optional[np.ndarray] = None  # (N, 5) bool


def compute_terminal_utility(
    solved: bool,
    total_cost_usd: float,
    harm_occurred: bool,
    lam_cost: float = 0.25,
    beta_harm: float = 1.0,
) -> float:
    """Compute scalar compute-allocation utility R = Y_final - lam*C_total - beta*Z_harm."""
    return float(int(solved) - lam_cost * max(total_cost_usd, 0.0) - beta_harm * int(harm_occurred))


if HAS_TORCH:

    def _expectile_loss(diff: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
        weight = torch.where(diff > 0, tau, 1.0 - tau)
        return (weight * (diff ** 2)).mean()

    class _MLP(nn.Module):
        def __init__(self, in_dim: int, hidden_dim: int, out_dim: int) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, out_dim),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.net(x)

    class OfflineIQLController(nn.Module):
        """Discrete-action Implicit Q-Learning (IQL) controller for 5-action compute allocation."""

        def __init__(
            self,
            state_dim: int,
            num_actions: int = len(ACTION_SPACE),
            hidden_dim: int = 128,
        ) -> None:
            super().__init__()
            self.state_dim = state_dim
            self.num_actions = num_actions
            self.q1 = _MLP(state_dim, hidden_dim, num_actions)
            self.q2 = _MLP(state_dim, hidden_dim, num_actions)
            self.q1_target = _MLP(state_dim, hidden_dim, num_actions)
            self.q2_target = _MLP(state_dim, hidden_dim, num_actions)
            self.q1_target.load_state_dict(self.q1.state_dict())
            self.q2_target.load_state_dict(self.q2.state_dict())
            self.value = _MLP(state_dim, hidden_dim, 1)
            self.policy = _MLP(state_dim, hidden_dim, num_actions)

        def soft_update_targets(self, polyak: float = 0.005) -> None:
            with torch.no_grad():
                for p, tp in zip(self.q1.parameters(), self.q1_target.parameters()):
                    tp.data.mul_(1.0 - polyak).add_(polyak * p.data)
                for p, tp in zip(self.q2.parameters(), self.q2_target.parameters()):
                    tp.data.mul_(1.0 - polyak).add_(polyak * p.data)

        def iql_losses(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            next_states: torch.Tensor,
            dones: torch.Tensor,
            gamma: float = 0.95,
            expectile_tau: float = 0.7,
            beta: float = 3.0,
        ) -> Dict[str, torch.Tensor]:
            # 1. Value update via expectile regression against target min(Q1, Q2)
            with torch.no_grad():
                q1_t = self.q1_target(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                q2_t = self.q2_target(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
                q_min_t = torch.minimum(q1_t, q2_t)
                v_next = self.value(next_states).squeeze(-1)
                td_target = rewards + gamma * (1.0 - dones) * v_next

            v_pred = self.value(states).squeeze(-1)
            loss_v = _expectile_loss(q_min_t - v_pred, tau=expectile_tau)

            # 2. Twin Q-network TD Bellman MSE
            q1_pred = self.q1(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            q2_pred = self.q2(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            loss_q = F.mse_loss(q1_pred, td_target) + F.mse_loss(q2_pred, td_target)

            # 3. Advantage-weighted behavioral cloning (AWR) policy extraction
            with torch.no_grad():
                adv = q_min_t - v_pred
                weights = torch.exp(torch.clamp(beta * adv, max=3.0)).clamp(max=20.0)
            pi_logits = self.policy(states)
            ce = F.cross_entropy(pi_logits, actions, reduction="none")
            loss_pi = (weights * ce).mean()

            return {
                "loss_v": loss_v,
                "loss_q": loss_q,
                "loss_pi": loss_pi,
                "total": loss_v + loss_q + loss_pi,
            }

        def fitted_q_iteration_step(
            self,
            states: torch.Tensor,
            actions: torch.Tensor,
            rewards: torch.Tensor,
            next_states: torch.Tensor,
            dones: torch.Tensor,
            gamma: float = 0.95,
            next_masks: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            """Single Fitted Q-Iteration (FQI) Bellman target MSE loss for comparison."""
            with torch.no_grad():
                qn = torch.minimum(self.q1_target(next_states), self.q2_target(next_states))
                if next_masks is not None:
                    qn = qn.masked_fill(~next_masks, -1e4)
                max_qn = qn.max(dim=-1).values
                td_target = rewards + gamma * (1.0 - dones) * max_qn
            q1_pred = self.q1(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            q2_pred = self.q2(states).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            return F.mse_loss(q1_pred, td_target) + F.mse_loss(q2_pred, td_target)

        def select_action(
            self,
            state: np.ndarray | torch.Tensor,
            available_mask: Optional[Sequence[bool]] = None,
            has_eligible_artifact: bool = True,
            certifier_live: bool = False,
        ) -> Tuple[str, np.ndarray]:
            """Safety-gated action selection over the 5-action space.

            Always returns CONTINUE when `certifier_live=False` (shadow mode).
            Never returns COMMIT when `has_eligible_artifact=False`.
            """
            s_t = (
                state
                if isinstance(state, torch.Tensor)
                else torch.tensor(np.asarray(state, dtype=np.float32))
            )
            if s_t.dim() == 1:
                s_t = s_t.unsqueeze(0)

            mask = np.ones(self.num_actions, dtype=bool)
            if available_mask is not None:
                mask = np.asarray(available_mask, dtype=bool).copy()
            if not has_eligible_artifact and ACTION_TO_IDX["COMMIT"] < self.num_actions:
                mask[ACTION_TO_IDX["COMMIT"]] = False
            mask[ACTION_TO_IDX["CONTINUE"]] = True

            self.eval()
            with torch.no_grad():
                q_vals = torch.minimum(self.q1(s_t), self.q2(s_t))[0].cpu().numpy()
                pi_logits = self.policy(s_t)[0].cpu().numpy()
                scores = 0.5 * q_vals + 0.5 * (pi_logits - pi_logits.mean())

            masked_scores = np.where(mask, scores, -1e9)
            if not certifier_live:
                return "CONTINUE", q_vals
            best_idx = int(np.argmax(masked_scores))
            return ACTION_SPACE[best_idx], q_vals

else:  # pragma: no cover
    OfflineIQLController = None  # type: ignore[assignment]
