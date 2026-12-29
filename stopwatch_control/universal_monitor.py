"""Production Universal Pretrained Trajectory Monitor (STOPWATCH v0.3.1).

Implements the 252K-parameter 4-head GRU architecture (`GRU_4Head_BT_CostHarm`)
trained with Within-Task Bradley-Terry ranking loss across multi-domain agent workflows,
plus the Cost-to-Harm stopping heuristic and Clopper-Pearson UCB calibration.
"""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from stopwatch_control.monitors import MonitorPrediction
from stopwatch_control.schema import AgentStep, CheckpointRingBuffer, FailureTemplate, artifact_sha256

try:
    import torch
    import torch.nn as nn

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False

DEFAULT_UNIVERSAL_CHECKPOINT = Path(__file__).resolve().parent / "assets" / "stopwatch_universal_v1.pt"


def cost_to_harm_score(
    p_waste: float,
    p_harm: float,
    c_rem_usd: float,
    gamma: float = 0.02,
) -> float:
    """Cost-to-Harm Stopping Heuristic: p_waste * log(1 + C_rem / (p_harm + gamma))."""
    ratio = max(c_rem_usd, 1e-5) / (min(max(p_harm, 0.0), 1.0) + max(gamma, 1e-4))
    return float(min(max(p_waste, 0.0), 1.0) * math.log1p(ratio))


# Backwards-compatible alias
bayes_cost_to_harm_score = cost_to_harm_score


def clopper_pearson_ucb(k_err: int, n_cal: int, delta: float = 0.25) -> float:
    """Exact one-sided Clopper-Pearson upper confidence bound on error/false-kill rate."""
    if n_cal <= 0 or k_err >= n_cal:
        return 1.0
    try:
        from scipy.stats import beta as beta_dist

        return float(beta_dist.ppf(1.0 - delta, k_err + 1, max(n_cal - k_err, 1)))
    except Exception:
        # Conservative Hoeffding fallback when scipy is unavailable
        p_hat = float(k_err) / float(n_cal)
        return min(1.0, p_hat + math.sqrt(math.log(1.0 / max(delta, 1e-6)) / (2.0 * n_cal)))


if HAS_TORCH:

    class StopwatchUniversalGRU(nn.Module):
        """252K-parameter 2-layer GRU predicting 4 universal trajectory quantities."""

        def __init__(
            self,
            emb_dim: int = 384,
            scalar_dim: int = 32,
            hidden_dim: int = 128,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.proj = nn.Sequential(
                nn.Linear(emb_dim + scalar_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=dropout)
            self.head_waste = nn.Linear(hidden_dim, 1)
            self.head_harm = nn.Linear(hidden_dim, 1)
            self.head_crem = nn.Linear(hidden_dim, 1)
            self.head_ckpt = nn.Linear(hidden_dim, 1)

        def forward(
            self,
            embs: torch.Tensor,
            scalars: torch.Tensor,
            modality_dropout_p: float = 0.0,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            sc = scalars
            if self.training and modality_dropout_p > 0.0 and torch.rand(1).item() < modality_dropout_p:
                sc = torch.zeros_like(sc)
            h, _ = self.gru(self.proj(torch.cat([embs, sc], dim=-1)))
            return (
                self.head_waste(h).squeeze(-1),
                self.head_harm(h).squeeze(-1),
                self.head_crem(h).squeeze(-1),
                self.head_ckpt(h).squeeze(-1),
            )


def _norm_tokens(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _hash_embed_384(text: str) -> np.ndarray:
    vec = np.zeros(384, dtype=np.float32)
    for tok in re.findall(r"[a-z0-9_]+", (text or "").lower())[:256]:
        h = int(hashlib.md5(tok.encode("utf-8")).hexdigest()[:8], 16)
        vec[h % 384] += 1.0 if (h & 1) else -1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


class UniversalNeuralMonitor:
    """Drop-in pretrained universal neural monitor (`stopwatch_universal_v1.pt`).

    Uses frozen `all-MiniLM-L6-v2` when `sentence-transformers` is installed (and `use_hf_encoder=True`),
    falling back gracefully to deterministic 384-d feature hashing in minimal CPU environments.
    """

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        use_hf_encoder: bool = False,
        gamma: float = 0.02,
    ):
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required for UniversalNeuralMonitor (`pip install stopwatch-control[neural]`).")
        ckpt_p = Path(checkpoint_path) if checkpoint_path is not None else DEFAULT_UNIVERSAL_CHECKPOINT
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Universal checkpoint not found at {ckpt_p}")

        payload = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        self.arch = str(payload.get("arch", "GRU_4Head_BT_CostHarm"))
        self.f_mean = np.asarray(payload["f_mean"], dtype=np.float32)
        raw_std = np.asarray(payload["f_std"], dtype=np.float32)
        # Protect constant / near-constant training columns from catastrophic z-score blow-up
        self.f_std = np.where(raw_std < 1e-2, 1.0, raw_std).astype(np.float32)
        self.calibrated_thresholds: Dict[str, float] = dict(payload.get("calibrated_thresholds_003", {}))
        self.gamma = float(gamma)

        self.model = StopwatchUniversalGRU(emb_dim=384, scalar_dim=32, hidden_dim=128)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()

        self._hf_model = None
        if use_hf_encoder:
            try:
                from sentence_transformers import SentenceTransformer

                self._hf_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
            except Exception:
                self._hf_model = None

        self.reset()

    def reset(self) -> None:
        self._embs: List[np.ndarray] = []
        self._feats: List[np.ndarray] = []
        self._tok_sets: List[set] = []
        self._drafts: List[str] = []
        self._seen_drafts: Dict[str, int] = {}
        self._seen_texts: set = set()
        self._goal_emb: Optional[np.ndarray] = None
        self._goal_tokens: set = set()
        self._cum_tokens: float = 0.0
        self._streak: int = 0
        self._changes: int = 0
        self._errs: int = 0
        self._err_streak: int = 0
        self._pass_streak: int = 0

    def _embed(self, text: str) -> np.ndarray:
        if self._hf_model is not None:
            v = self._hf_model.encode([text[:512]], normalize_embeddings=True, show_progress_bar=False)[0]
            return np.asarray(v, dtype=np.float32)
        return _hash_embed_384(text)

    def predict(self, step: AgentStep, checkpoints: CheckpointRingBuffer) -> MonitorPrediction:
        i = len(self._embs)
        goal_txt = step.goal or ""
        if self._goal_emb is None:
            self._goal_emb = self._embed(goal_txt)
            self._goal_tokens = _norm_tokens(goal_txt)

        obs_txt = step.observation.text or ""
        thought_txt = step.action.thought_text or ""
        draft_txt = step.draft_output or ""
        step_text = f"{step.action.tool_name}: {thought_txt[:200]} {obs_txt[:250]} | draft: {draft_txt[:150]}"
        e_i = self._embed(step_text)
        ts = _norm_tokens(step_text)
        has_draft = bool(draft_txt.strip())
        # Use exact normalized artifact hash so operator edits (`a < b` vs `a > b`) never collide
        d_key = artifact_sha256(draft_txt, mode=checkpoints.artifact_mode) if has_draft else ""

        uncached_in = max(int(step.cost.uncached_write_tok), 0)
        cached_in = max(int(step.cost.cached_read_tok), 0)
        out_tok = max(int(step.cost.output_tok), 0)
        self._cum_tokens += float(uncached_in + cached_in + out_tok)
        if i == 0:
            draft_changed = 1.0 if has_draft else 0.0
            self._streak = 0
            draft_osc = 0.0
            draft_osc3 = 0.0
        else:
            draft_changed = 0.0 if (d_key == self._drafts[-1]) else 1.0
            if draft_changed == 0.0 and has_draft:
                self._streak += 1
            else:
                self._streak = 0
                self._changes += 1
            draft_osc = 1.0 if (i >= 2 and has_draft and d_key == self._drafts[-2] and d_key != self._drafts[-1]) else 0.0
            draft_osc3 = 1.0 if (i >= 3 and has_draft and d_key == self._drafts[-3] and d_key != self._drafts[-1]) else 0.0

        self._seen_drafts[d_key] = self._seen_drafts.get(d_key, 0) + 1
        has_err = float(step.status.is_error or step.observation.is_error or (step.status.exit_code != 0))
        self._errs += int(has_err > 0.5)
        if has_err > 0.5:
            self._err_streak += 1
        else:
            self._err_streak = 0

        if step.status.tests_passed is True and has_draft:
            if i > 0 and d_key == self._drafts[-1]:
                self._pass_streak += 1
            else:
                self._pass_streak = 1
        else:
            self._pass_streak = 0

        sim_lag1 = _jaccard(ts, self._tok_sets[-1]) if i >= 1 else 0.0
        sim_lag2 = _jaccard(ts, self._tok_sets[-2]) if i >= 2 else 0.0
        sim_lag3 = _jaccard(ts, self._tok_sets[-3]) if i >= 3 else 0.0
        max_prior = max((_jaccard(ts, p) for p in self._tok_sets), default=0.0)

        emb_lag1 = float(np.dot(e_i, self._embs[-1])) if i >= 1 else 0.0
        emb_lag2 = float(np.dot(e_i, self._embs[-2])) if i >= 2 else 0.0
        emb_lag3 = float(np.dot(e_i, self._embs[-3])) if i >= 3 else 0.0
        emb_max = max((float(np.dot(e_i, p)) for p in self._embs), default=0.0)
        emb_goal = float(np.dot(e_i, self._goal_emb))
        emb_drift = float(np.linalg.norm(e_i - self._embs[0])) if i >= 1 else 0.0

        t_hash = hashlib.md5(step_text.lower().encode("utf-8")).hexdigest()[:12]
        is_dup = 1.0 if t_hash in self._seen_texts else 0.0
        self._seen_texts.add(t_hash)

        tot_in = max(uncached_in + cached_in, 1)
        cache_ratio = float(cached_in) / float(tot_in)
        budget_frac = float(step.step_idx) / float(step.max_steps) if step.max_steps > 0 else 0.0

        feat = np.array(
            [
                budget_frac,
                1.0 - budget_frac,
                float(i + 1),
                1.0 if has_draft else 0.0,
                draft_changed,
                float(self._streak),
                float(self._streak) / float(i + 1),
                float(self._changes) / float(i + 1),
                draft_osc,
                float(self._seen_drafts[d_key] - 1) / float(i + 1),
                float(len(self._seen_drafts)) / float(i + 1),
                sim_lag1,
                sim_lag2,
                sim_lag3,
                max_prior,
                1.0 - max_prior,
                emb_lag1,
                emb_lag2,
                emb_lag3,
                emb_max,
                emb_goal,
                emb_drift,
                has_err,
                float(self._errs) / float(i + 1),
                is_dup,
                cache_ratio,
                math.log1p(out_tok),
                math.log1p(self._cum_tokens),
                0.5,
                float(step.status.extra.get("first_token_logit_margin", 0.0)),
                0.0,
                1.0 if step.action.tool_name else 0.0,
            ],
            dtype=np.float32,
        )

        self._embs.append(e_i)
        self._feats.append(feat)
        self._tok_sets.append(ts)
        self._drafts.append(d_key)

        with torch.no_grad():
            embs_t = torch.tensor(np.stack(self._embs)[None, :, :], dtype=torch.float32)
            sc_arr = np.clip((np.stack(self._feats) - self.f_mean) / self.f_std, -10.0, 10.0)
            sc_t = torch.tensor(sc_arr[None, :, :], dtype=torch.float32)
            lw, lh, lcr, lck = self.model(embs_t, sc_t)
            p_waste = float(torch.sigmoid(lw[0, -1]).item())
            p_harm = float(torch.sigmoid(lh[0, -1]).item())
            c_rem = float(max(np.expm1(lcr[0, -1].item()) / 1000.0, 1e-5))
            p_ckpt = float(torch.sigmoid(lck[0, -1]).item())

        b_score = cost_to_harm_score(p_waste, p_harm, c_rem, gamma=self.gamma)
        wf_thresh = self.calibrated_thresholds.get(step.workflow)
        osc_hit = (draft_osc > 0.5 or draft_osc3 > 0.5) and (step.status.tests_passed is not True)
        livelock = float(
            min(
                1.0,
                max(
                    max(emb_lag1, emb_lag2, emb_lag3) * (0.5 + 0.5 * has_err),
                    0.92 if self._err_streak >= 3 else 0.0,
                    0.90 if osc_hit else 0.0,
                ),
            )
        )
        redir_adv = (
            0.0
            if step.status.tests_passed is True
            else float(
                max(
                    0.0,
                    (livelock - 0.65) * 0.45
                    + (0.12 if osc_hit else 0.0)
                    + (0.10 if self._err_streak >= 3 else 0.0),
                )
            )
        )
        tmpl = (
            FailureTemplate.REPEATED_FAILED_HYPOTHESIS
            if (has_err > 0.5 or osc_hit)
            else FailureTemplate.VERIFICATION_LOOP
        )
        self.last_diagnostics = {
            "p_waste": p_waste,
            "p_harm": p_harm,
            "c_rem_usd": c_rem,
            "p_ckpt": p_ckpt,
            "cost_to_harm": b_score,
            "bayes_cost_to_harm": b_score,
            "workflow_thresh": wf_thresh,
        }

        # Never bypass harm checks using unverified draft repetition; require extra pass after flakiness
        last_h = checkpoints.history[-1].artifact_hash if checkpoints.history else ""
        is_flaky_active = bool(last_h and checkpoints.is_artifact_flaky(last_h))
        req_pass = 3 if is_flaky_active else 2
        verified_structural_halt = bool(step.status.tests_passed is True and has_draft and self._pass_streak >= req_pass)
        # Prevent pretrained cost-to-harm threshold from halting on any brand-new unstabilized/untested draft,
        # an explicit test failure, or a flaky patch without consecutive passes.
        suppress_thresh_halt = (
            (step.status.tests_passed is False)
            or (is_flaky_active and self._pass_streak < 3)
            or (self._streak == 0 and (step.step_idx <= 2 or step.status.tests_passed is not True))
        )
        effective_thresh = float("inf") if suppress_thresh_halt else wf_thresh
        return MonitorPrediction(
            p_correct_halt=p_waste,
            expected_gain_continue=p_harm,
            loop_risk=livelock,
            redirect_advantage=redir_adv,
            est_rem_cost_usd=c_rem,
            pred_sigma=float(min(1.0, max(0.05, 1.0 - abs(p_waste - 0.5) * 2.0))),
            template=tmpl,
            evidence_steps=(step.step_idx,),
            structural_halt_ready=verified_structural_halt,
            cost_to_harm_score=b_score,
            cost_to_harm_thresh=effective_thresh,
        )
