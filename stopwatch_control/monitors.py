"""Hardware-honest STOPWATCH 2.0 Monitor Ladder (Tier 0, Tier A-CPU, Tier A-GPU)
and Within-Task Decile-Matched Bradley-Terry Counterfactual Loss.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stopwatch_control.schema import (
    AgentStep,
    CheckpointRingBuffer,
    FailureTemplate,
)


@dataclass(frozen=True)
class MonitorPrediction:
    p_correct_halt: float          # P(current best checkpoint d_{sigma*} is sufficient)
    expected_gain_continue: float  # Expected future quality gain from continuing
    loop_risk: float               # Probability of active semantic/behavioral livelock
    redirect_advantage: float      # Expected Delta_REDIRECT = Q(REDIRECT) - Q(CONTINUE)
    est_rem_cost_usd: float        # Predicted remaining reference continuation cost ($)
    pred_sigma: float              # Epistemic uncertainty of redirect utility
    template: FailureTemplate      # Structured deterministic redirect template
    evidence_steps: Tuple[int, ...] = ()
    structural_halt_ready: bool = False
    cost_to_harm_score: Optional[float] = None
    cost_to_harm_thresh: Optional[float] = None
    verify_voi: float = 0.0
    delta_rerank: float = 0.0
    delta_expand: float = 0.0
    verify_test_id: Optional[str] = None
    neural_checkpoint_scores: Optional[Dict[int, float]] = None


def _token_jaccard(a: str, b: str) -> float:
    sa = set(a.lower().split())
    sb = set(b.lower().split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class SpectralLivelockTracker:
    """Computes domain-invariant geometric invariants & lag-k spectral livelock features."""

    def __init__(self, max_lag: int = 5) -> None:
        self.max_lag = max_lag
        self._obs_embs: List[np.ndarray] = []
        self._draft_embs: List[np.ndarray] = []
        self._ao_embs: List[np.ndarray] = []
        self._prev_delta: float = 1.0

    @staticmethod
    def _cos(u: np.ndarray, v: np.ndarray) -> float:
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu < 1e-12 or nv < 1e-12:
            return 0.0
        return float(np.dot(u, v) / (nu * nv))

    def update(self, obs_emb: np.ndarray, draft_emb: np.ndarray, ao_emb: np.ndarray) -> Dict[str, float]:
        if self._obs_embs:
            obs_novelty = 1.0 - max(self._cos(obs_emb, prev) for prev in self._obs_embs)
            draft_delta = 1.0 - self._cos(draft_emb, self._draft_embs[-1])
        else:
            obs_novelty = 1.0
            draft_delta = 1.0
        draft_accel = draft_delta - self._prev_delta
        self._prev_delta = draft_delta

        lag_sims = []
        for k in range(1, self.max_lag + 1):
            if len(self._ao_embs) >= k:
                lag_sims.append(self._cos(ao_emb, self._ao_embs[-k]))
            else:
                lag_sims.append(0.0)

        self._obs_embs.append(obs_emb)
        self._draft_embs.append(draft_emb)
        self._ao_embs.append(ao_emb)

        # Leading eigenvalue concentration of local 6x6 similarity matrix (Zombie Agent detector)
        win = self._ao_embs[-6:]
        m = len(win)
        if m >= 2:
            mat = np.zeros((m, m), dtype=float)
            for i in range(m):
                for j in range(m):
                    mat[i, j] = self._cos(win[i], win[j])
            eigvals = np.linalg.eigvalsh(mat)
            top_eig_conc = float(max(eigvals[-1], 0.0) / m)
        else:
            top_eig_conc = 0.0

        return {
            "obs_novelty": float(np.clip(obs_novelty, 0.0, 2.0)),
            "draft_delta": float(np.clip(draft_delta, 0.0, 2.0)),
            "draft_accel": float(draft_accel),
            "lag1_sim": lag_sims[0],
            "lag2_sim": lag_sims[1],
            "lag3_sim": lag_sims[2],
            "top_eig_conc": top_eig_conc,
        }


class Tier0BehavioralMonitor:
    """Tier 0 (<0.5 ms CPU): 17 black-box scalars + structural milestones."""

    def __init__(self, quiescence_k: int = 2) -> None:
        self.quiescence_k = quiescence_k
        self._history: List[AgentStep] = []
        self._error_streak = 0
        self._total_errors = 0
        self._monologue_streak = 0
        self._cum_tokens = 0
        self._step1_usd = 0.0

    def reset(self) -> None:
        self._history.clear()
        self._error_streak = 0
        self._total_errors = 0
        self._monologue_streak = 0
        self._cum_tokens = 0
        self._step1_usd = 0.0

    def extract_17_scalars(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> np.ndarray:
        """Return 17 black-box behavioral scalars (zero white-box logprobs)."""
        raw_usd = float(step.cost.step_usd)
        safe_usd = max(raw_usd if math.isfinite(raw_usd) else 0.0, 0.0)
        if step.step_idx == 1 or self._step1_usd <= 0.0:
            self._step1_usd = max(safe_usd, 1e-6)
        uncached_in = max(int(step.cost.uncached_write_tok), 0)
        cached_in = max(int(step.cost.cached_read_tok), 0)
        out_tok_raw = max(int(step.cost.output_tok), 0)
        self._cum_tokens += uncached_in + cached_in + out_tok_raw
        is_err = bool(step.observation.is_error or step.status.is_error or step.status.exit_code != 0)
        if is_err:
            self._error_streak += 1
            self._total_errors += 1
        else:
            self._error_streak = 0

        if not step.action.tool_name or step.action.tool_name == "none":
            self._monologue_streak += 1
        else:
            self._monologue_streak = 0

        prev = self._history[-1] if self._history else None
        prev2 = self._history[-2] if len(self._history) >= 2 else None

        args_txt = step.action.args_text or ""
        obs_txt = step.observation.text or ""
        draft_txt = step.draft_output or ""

        adj_act_ov = _token_jaccard(args_txt, prev.action.args_text or "") if prev else 0.0
        adj_obs_ov = _token_jaccard(obs_txt, prev.observation.text or "") if prev else 0.0
        lag2_match = 1.0 if (prev2 and step.action.tool_name == prev2.action.tool_name and _token_jaccard(args_txt, prev2.action.args_text or "") > 0.85) else 0.0

        recent_tools = [s.action.tool_name for s in (self._history[-4:] + [step])]
        counts = Counter(recent_tools)
        n_r = len(recent_tools)
        tool_ent = -sum((c / n_r) * math.log2(c / n_r) for c in counts.values())

        in_tok = max(uncached_in + cached_in, 1)
        out_tok = max(out_tok_raw, 1)
        cache_hit_frac = cached_in / in_tok

        budget_frac = float(step.step_idx) / float(step.max_steps) if step.max_steps > 0 else 0.0
        feats = np.array(
            [
                float(step.step_idx),
                budget_frac,
                float(self._cum_tokens),
                float(out_tok_raw),
                adj_act_ov,
                adj_obs_ov,
                lag2_match,
                tool_ent,
                float(ckpts.consecutive_identical_streak()),
                float(int(is_err)),
                float(self._error_streak),
                float(self._total_errors) / max(float(step.step_idx), 1.0),
                float(self._monologue_streak),
                float(int(bool(draft_txt.strip()))),
                float(in_tok) / float(out_tok),
                cache_hit_frac,
                safe_usd / self._step1_usd,
            ],
            dtype=float,
        )
        self._history.append(step)
        return feats

    def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
        feats = self.extract_17_scalars(step, ckpts)
        adj_act_ov = float(feats[4])
        adj_obs_ov = float(feats[5])
        lag2_match = float(feats[6])
        err_streak = int(feats[10])
        has_draft = bool(feats[13] > 0.5)

        # Note: extract_17_scalars already appended `step` to self._history
        prev = self._history[-2] if len(self._history) >= 2 else None
        prev2 = self._history[-3] if len(self._history) >= 3 else None
        prev3 = self._history[-4] if len(self._history) >= 4 else None

        cur_args = step.action.args_text or ""
        cur_obs = step.observation.text or ""
        cur_draft = (step.draft_output or "").strip()
        prev_draft = (prev.draft_output or "").strip() if prev else ""
        prev2_draft = (prev2.draft_output or "").strip() if prev2 else ""
        prev3_draft = (prev3.draft_output or "").strip() if prev3 else ""

        lag2_obs_ov = _token_jaccard(cur_obs, prev2.observation.text or "") if prev2 else 0.0
        lag3_match = (
            1.0
            if (prev3 and step.action.tool_name == prev3.action.tool_name and _token_jaccard(cur_args, prev3.action.args_text or "") > 0.85)
            else 0.0
        )
        lag3_obs_ov = _token_jaccard(cur_obs, prev3.observation.text or "") if prev3 else 0.0

        draft_p2_cycle = bool(cur_draft and prev2_draft and cur_draft != prev_draft and cur_draft == prev2_draft)
        draft_p3_cycle = bool(cur_draft and prev3_draft and cur_draft != prev_draft and cur_draft == prev3_draft)
        is_not_verified_pass = step.status.tests_passed is not True

        # Structural Milestone Rules (TestPass-Quiescent with flaky-test guard / Exact-Stable)
        last_h = ckpts.history[-1].artifact_hash if ckpts.history else ""
        if last_h and ckpts.is_artifact_flaky(last_h):
            test_pass_quiescent = bool(
                step.status.tests_passed is True
                and has_draft
                and ckpts.consecutive_verified_pass_streak() >= self.quiescence_k + 1
            )
        else:
            test_pass_quiescent = bool(
                step.status.tests_passed is True
                and has_draft
                and ckpts.consecutive_identical_streak() >= self.quiescence_k
            )
        exact_stable_rag = bool(step.workflow == "rag" and has_draft and ckpts.consecutive_identical_streak() >= self.quiescence_k)
        structural_halt = test_pass_quiescent or exact_stable_rag

        # Heuristic loop / stagnation / period-2 & period-3 zombie cycle risk
        p2_hit = (lag2_match > 0.5 and (adj_obs_ov > 0.70 or lag2_obs_ov > 0.70)) or (draft_p2_cycle and is_not_verified_pass)
        p3_hit = (lag3_match > 0.5 and lag3_obs_ov > 0.70) or (draft_p3_cycle and is_not_verified_pass)
        loop_signal = max(
            0.95 if err_streak >= 3 else 0.0,
            0.90 if p2_hit else 0.0,
            0.90 if p3_hit else 0.0,
            0.85 if (adj_act_ov > 0.85 and adj_obs_ov > 0.85) else 0.0,
            min(0.80, 0.25 * err_streak + 0.35 * adj_obs_ov),
        )

        p_correct = 0.96 if test_pass_quiescent else (0.90 if exact_stable_rag else (0.55 if has_draft else 0.15))
        exp_gain = 0.02 if structural_halt else max(0.05, 0.60 * (1.0 - loop_signal))
        redir_adv = 0.0 if step.status.tests_passed is True else max(0.0, loop_signal - 0.55) * (1.0 - p_correct)
        rem_steps = max(step.max_steps - step.step_idx, 1) if step.max_steps > 0 else 1
        raw_usd = float(step.cost.step_usd)
        safe_usd = max(raw_usd if math.isfinite(raw_usd) else 0.0, 0.01)
        est_rem_usd = rem_steps * max(safe_usd, 0.01)

        if step.workflow == "rag" and adj_obs_ov > 0.75:
            tmpl = FailureTemplate.REDUNDANT_SEARCH
        elif structural_halt:
            tmpl = FailureTemplate.VERIFICATION_LOOP
        else:
            tmpl = FailureTemplate.REPEATED_FAILED_HYPOTHESIS

        ev_steps = tuple(s.step_idx for s in self._history[-3:])
        return MonitorPrediction(
            p_correct_halt=p_correct,
            expected_gain_continue=exp_gain,
            loop_risk=float(np.clip(loop_signal, 0.0, 1.0)),
            redirect_advantage=float(redir_adv),
            est_rem_cost_usd=est_rem_usd,
            pred_sigma=0.15,
            template=tmpl,
            evidence_steps=ev_steps,
            structural_halt_ready=structural_halt,
        )


# ---------------------------------------------------------------------------
# PyTorch Neural Counterfactual Monitor (Tier A-GPU / Tier A-CPU Student)
# ---------------------------------------------------------------------------

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class CounterfactualTemporalMonitor(nn.Module):
        """Temporal GRU / Transformer head over cached step embeddings + behavioral scalars.

        Designed to sit atop either:
          - Tier A-GPU: ModernBERT-base (149M, 768-d)
          - Tier A-CPU: Distilled MiniLM-L6 (22M, 384-d, ONNX INT8 exportable)
        """

        def __init__(
            self,
            emb_dim: int = 384,
            scalar_dim: int = 24,
            hidden_dim: int = 256,
            num_layers: int = 2,
            num_templates: int = 4,
        ) -> None:
            super().__init__()
            self.in_proj = nn.Linear(emb_dim + scalar_dim, hidden_dim)
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=num_layers, batch_first=True)
            self.outcome_head = nn.Linear(hidden_dim, 2)      # logits for Q(HALT), Q(CONTINUE)
            self.joint_outcome_head = nn.Linear(hidden_dim, 4)  # V5 4-cell: (preserved_success, recovery, harm, unresolved_failure)
            self.advantage_head = nn.Linear(hidden_dim, 1)    # Delta_REDIRECT = Q(REDIRECT) - Q(CONTINUE)
            self.cost_head = nn.Linear(hidden_dim, 2)         # log1p(C_continue), log1p(C_redirect)
            self.sigma_head = nn.Linear(hidden_dim, 1)        # softplus epistemic sigma
            self.template_head = nn.Linear(hidden_dim, num_templates)

        def forward(
            self,
            step_embs: torch.Tensor,     # (B, T, emb_dim)
            step_scalars: torch.Tensor,  # (B, T, scalar_dim)
            h_prev: Optional[torch.Tensor] = None,
        ) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
            x = F.gelu(self.in_proj(torch.cat([step_embs, step_scalars], dim=-1)))
            h_seq, h_next = self.gru(x, h_prev)
            joint_logits = self.joint_outcome_head(h_seq)
            joint_probs = F.softmax(joint_logits, dim=-1)
            out = {
                "outcome_logits": self.outcome_head(h_seq),
                "joint_logits": joint_logits,
                "joint_probs": joint_probs,  # [preserved_success, recovery, harm, unresolved_failure]
                "adv_redir": self.advantage_head(h_seq).squeeze(-1),
                "cost_pred": F.softplus(self.cost_head(h_seq)),
                "sigma_pred": F.softplus(self.sigma_head(h_seq)).squeeze(-1) + 1e-3,
                "template_logits": self.template_head(h_seq),
            }
            return out, h_next

    class CounterfactualMonitorLoss(nn.Module):
        """Outcome BCE + Counterfactual Advantage MSE + Within-Task Bradley-Terry Ranking + Huber Cost."""

        def __init__(
            self,
            w_adv: float = 1.0,
            w_rank: float = 0.5,
            w_cost: float = 0.25,
        ) -> None:
            super().__init__()
            self.w_adv = w_adv
            self.w_rank = w_rank
            self.w_cost = w_cost

        def forward(
            self,
            preds: Dict[str, torch.Tensor],
            y_outcomes: torch.Tensor,       # (N, 2) binary labels [Y_halt, Y_continue]
            obs_adv_redir: torch.Tensor,    # (N,) observed Q_redir - Q_continue
            obs_costs: torch.Tensor,        # (N, 2) observed costs
            bt_pos_scores: Optional[torch.Tensor] = None,  # same-task waste/better-action scores
            bt_neg_scores: Optional[torch.Tensor] = None,  # same-task productive/worse-action scores
        ) -> torch.Tensor:
            loss_bce = F.binary_cross_entropy_with_logits(preds["outcome_logits"], y_outcomes)
            loss_adv = F.mse_loss(preds["adv_redir"], obs_adv_redir)
            loss_cost = F.huber_loss(preds["cost_pred"], obs_costs)
            loss = loss_bce + self.w_adv * loss_adv + self.w_cost * loss_cost
            if bt_pos_scores is not None and bt_neg_scores is not None and bt_pos_scores.numel() > 0:
                loss_bt = F.softplus(-(bt_pos_scores - bt_neg_scores)).mean()
                loss = loss + self.w_rank * loss_bt
            return loss

except ImportError:  # pragma: no cover - optional torch dependency
    CounterfactualTemporalMonitor = None  # type: ignore[assignment]
    CounterfactualMonitorLoss = None      # type: ignore[assignment]
