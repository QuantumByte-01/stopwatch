"""Stage 1 (v0.4): Neural Candidate Memory & Cross-Attention Historical Checkpoint Selector.

Stores strictly observable candidate slots (never sealed benchmark grades) and updates
candidate representations against execution history H_t via multi-head cross-attention so
new observations/tests can retroactively re-rank earlier solutions.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stopwatch_control.schema import AgentStep, CheckpointRingBuffer, artifact_sha256

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


@dataclass
class CandidateSlot:
    """Strictly observable candidate memory slot (no hidden benchmark grades)."""

    candidate_id: str
    step_idx: int
    artifact_text: str
    artifact_hash: str
    embedding: np.ndarray  # shape (emb_dim,)
    repeat_count: int = 1
    visible_pass: int = 0
    visible_fail: int = 0
    error_count: int = 0
    edit_delta: float = 0.0
    last_seen_step: int = 0
    metadata: Dict[str, float] = field(default_factory=dict)

    def to_feature_vec(self, current_step: int, max_candidates: int = 32) -> np.ndarray:
        """Return 8 bounded observable scalar attributes for neural candidate encoding."""
        age = max(0, current_step - self.step_idx)
        tot_vis = self.visible_pass + self.visible_fail
        pass_rate = float(self.visible_pass) / float(tot_vis) if tot_vis > 0 else 0.5
        return np.array(
            [
                min(float(self.step_idx) / 32.0, 2.0),
                min(float(age) / 32.0, 2.0),
                min(float(self.repeat_count) / 8.0, 2.0),
                float(self.visible_pass > 0),
                float(self.visible_fail > 0),
                pass_rate,
                min(float(self.error_count) / 8.0, 2.0),
                min(max(self.edit_delta, 0.0), 2.0),
            ],
            dtype=np.float32,
        )


def _hash_embed(text: str, dim: int = 384) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in (text or "").lower().split()[:256]:
        h = int(hashlib.md5(tok.encode("utf-8", errors="ignore")).hexdigest()[:8], 16)
        vec[h % dim] += 1.0 if (h & 1) else -1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


if HAS_TORCH:

    class NeuralCandidateMemory(nn.Module):
        """Causal GRU history encoder + cross-attention candidate memory selector.

        Given execution history H_t (B, T, emb_dim + scalar_dim) and candidate slots M_t
        (B, K, emb_dim + 8), updates each candidate representation via:
            M'_t = LayerNorm(M_t + CrossAttn(Q=M_t, K=H_t, V=H_t))
        and outputs:
          - cand_logits: (B, K) per-candidate correctness logits
          - cand_probs:  (B, K) masked softmax selection weights
          - exists_logit: (B,) logit for P(correct candidate already exists in M_t)
          - pooled_state: (B, d_model) latent state z_t for downstream multi-horizon forecasting
        """

        def __init__(
            self,
            emb_dim: int = 384,
            scalar_dim: int = 17,
            cand_scalar_dim: int = 8,
            d_model: int = 128,
            nhead: int = 4,
            num_gru_layers: int = 2,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.emb_dim = emb_dim
            self.scalar_dim = scalar_dim
            self.cand_scalar_dim = cand_scalar_dim
            self.d_model = d_model

            self.cand_proj = nn.Sequential(
                nn.Linear(emb_dim + cand_scalar_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.hist_proj = nn.Sequential(
                nn.Linear(emb_dim + scalar_dim, d_model),
                nn.LayerNorm(d_model),
                nn.GELU(),
            )
            self.hist_gru = nn.GRU(
                d_model,
                d_model,
                num_layers=num_gru_layers,
                batch_first=True,
                dropout=dropout if num_gru_layers > 1 else 0.0,
            )
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=nhead,
                dropout=dropout,
                batch_first=True,
            )
            self.attn_norm = nn.LayerNorm(d_model)
            self.selector_head = nn.Linear(d_model, 1)
            self.exists_head = nn.Linear(d_model * 2, 1)

        def encode_history(
            self,
            hist_embs: torch.Tensor,
            hist_scalars: torch.Tensor,
        ) -> torch.Tensor:
            """Encode observable history sequence into causal latent states H (B, T, d_model)."""
            x = self.hist_proj(torch.cat([hist_embs, hist_scalars], dim=-1))
            h, _ = self.hist_gru(x)
            return h

        def score_candidates(
            self,
            hist_states: torch.Tensor,          # (B, T, d_model)
            cand_embs: torch.Tensor,            # (B, K, emb_dim)
            cand_scalars: torch.Tensor,         # (B, K, cand_scalar_dim)
            hist_key_padding_mask: Optional[torch.Tensor] = None,  # (B, T) True=ignore
            cand_mask: Optional[torch.Tensor] = None,              # (B, K) True=valid
        ) -> Dict[str, torch.Tensor]:
            m_init = self.cand_proj(torch.cat([cand_embs, cand_scalars], dim=-1))
            attn_out, attn_weights = self.cross_attn(
                query=m_init,
                key=hist_states,
                value=hist_states,
                key_padding_mask=hist_key_padding_mask,
                need_weights=True,
            )
            m_upd = self.attn_norm(m_init + attn_out)
            cand_logits = self.selector_head(m_upd).squeeze(-1)  # (B, K)

            if cand_mask is not None:
                masked_logits = cand_logits.masked_fill(~cand_mask, -1e4)
                # Guard rows with zero valid candidates to avoid NaNs
                any_valid = cand_mask.any(dim=-1, keepdim=True)
                cand_probs = torch.where(
                    any_valid,
                    F.softmax(masked_logits, dim=-1),
                    torch.zeros_like(cand_logits),
                )
                w_sum = cand_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
                m_pool = (m_upd * cand_mask.unsqueeze(-1).float()).sum(dim=1) / w_sum
            else:
                cand_probs = F.softmax(cand_logits, dim=-1)
                m_pool = m_upd.mean(dim=1)

            # Summary history vector: last valid history step
            if hist_key_padding_mask is not None:
                valid_len = (~hist_key_padding_mask).long().sum(dim=1).clamp(min=1) - 1
                batch_idx = torch.arange(hist_states.size(0), device=hist_states.device)
                h_last = hist_states[batch_idx, valid_len]
            else:
                h_last = hist_states[:, -1]

            fused_state = torch.cat([h_last, m_pool], dim=-1)
            exists_logit = self.exists_head(fused_state).squeeze(-1)
            # Return d_model latent state z_t = mean(h_last, m_pool) for clean downstream head sizing
            pooled_state = 0.5 * (h_last + m_pool)
            return {
                "cand_logits": cand_logits,
                "cand_probs": cand_probs,
                "exists_logit": exists_logit,
                "pooled_state": pooled_state,
                "updated_memory": m_upd,
                "attn_weights": attn_weights,
            }

        def forward(
            self,
            hist_embs: torch.Tensor,
            hist_scalars: torch.Tensor,
            cand_embs: torch.Tensor,
            cand_scalars: torch.Tensor,
            hist_key_padding_mask: Optional[torch.Tensor] = None,
            cand_mask: Optional[torch.Tensor] = None,
        ) -> Dict[str, torch.Tensor]:
            h = self.encode_history(hist_embs, hist_scalars)
            return self.score_candidates(
                h,
                cand_embs,
                cand_scalars,
                hist_key_padding_mask=hist_key_padding_mask,
                cand_mask=cand_mask,
            )

    def checkpoint_selector_loss(
        cand_logits: torch.Tensor,   # (B, K)
        cand_labels: torch.Tensor,   # (B, K) binary {0, 1}
        cand_mask: torch.Tensor,     # (B, K) bool True=valid
        exists_logit: Optional[torch.Tensor] = None,
        w_rank: float = 0.5,
        w_listwise: float = 0.5,
        w_exists: float = 0.4,
    ) -> torch.Tensor:
        """Masked BCE + within-episode pairwise ranking + listwise CE + exists-in-memory BCE."""
        mask_f = cand_mask.float()
        bce_raw = F.binary_cross_entropy_with_logits(cand_logits, cand_labels, reduction="none")
        loss_bce = (bce_raw * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        loss = loss_bce

        # Within-episode pairwise ranking: positive candidates should outrank negative candidates
        if w_rank > 0.0 and cand_logits.size(1) >= 2:
            diff_y = cand_labels.unsqueeze(2) - cand_labels.unsqueeze(1)  # (B, K, K)
            pair_mask = (
                (diff_y > 0.5)
                & cand_mask.unsqueeze(2)
                & cand_mask.unsqueeze(1)
            ).float()
            if pair_mask.sum() > 0:
                diff_s = cand_logits.unsqueeze(2) - cand_logits.unsqueeze(1)
                loss_rank = (F.softplus(-diff_s) * pair_mask).sum() / pair_mask.sum().clamp(min=1.0)
                loss = loss + w_rank * loss_rank

        # Listwise soft cross-entropy over episodes that contain at least one positive candidate
        if w_listwise > 0.0:
            pos_counts = (cand_labels * mask_f).sum(dim=-1)
            has_pos = pos_counts > 0.5
            if has_pos.any():
                log_p = F.log_softmax(cand_logits[has_pos].masked_fill(~cand_mask[has_pos], -1e4), dim=-1)
                target_dist = (cand_labels[has_pos] * mask_f[has_pos]) / pos_counts[has_pos].unsqueeze(-1).clamp(min=1.0)
                loss_list = -(target_dist * log_p).sum(dim=-1).mean()
                loss = loss + w_listwise * loss_list

        # Existence-in-memory auxiliary loss
        if exists_logit is not None and w_exists > 0.0:
            y_exists = ((cand_labels * mask_f).sum(dim=-1) > 0.5).float()
            loss_exists = F.binary_cross_entropy_with_logits(exists_logit, y_exists)
            loss = loss + w_exists * loss_exists

        return loss

else:  # pragma: no cover
    NeuralCandidateMemory = None  # type: ignore[assignment]
    checkpoint_selector_loss = None  # type: ignore[assignment]


class NeuralCheckpointSelectorRuntime:
    """Incremental runtime wrapper maintaining CandidateSlot memory and neural ranking scores."""

    def __init__(
        self,
        model: Optional[object] = None,
        emb_dim: int = 384,
        scalar_dim: int = 17,
        max_candidates: int = 32,
        artifact_mode: str = "git_diff",
    ) -> None:
        self.emb_dim = emb_dim
        self.scalar_dim = scalar_dim
        self.max_candidates = max_candidates
        self.artifact_mode = artifact_mode
        if model is not None:
            self.model = model
        elif HAS_TORCH:
            self.model = NeuralCandidateMemory(emb_dim=emb_dim, scalar_dim=scalar_dim)
            self.model.eval()
        else:
            self.model = None
        self.reset()

    def reset(self) -> None:
        self.candidates: List[CandidateSlot] = []
        self._by_hash: Dict[str, int] = {}
        self._hist_embs: List[np.ndarray] = []
        self._hist_scalars: List[np.ndarray] = []

    def observe(self, step: AgentStep, step_scalars: Optional[np.ndarray] = None) -> None:
        """Append observable history event and update CandidateSlot memory (non-empty drafts only)."""
        obs_text = f"{step.action.tool_name} {step.observation.text[:256]} {step.draft_output[:256]}"
        e_t = _hash_embed(obs_text, dim=self.emb_dim)
        if step_scalars is not None:
            sc = np.asarray(step_scalars, dtype=np.float32)[: self.scalar_dim]
            if len(sc) < self.scalar_dim:
                sc = np.pad(sc, (0, self.scalar_dim - len(sc)))
        else:
            sc = np.zeros(self.scalar_dim, dtype=np.float32)
            sc[0] = float(step.step_idx)
            sc[1] = float(step.step_idx) / float(step.max_steps) if step.max_steps > 0 else 0.0
            sc[9] = float(step.status.is_error or step.observation.is_error)
            sc[13] = float(bool(step.draft_output.strip()))
        self._hist_embs.append(e_t)
        self._hist_scalars.append(sc)

        art = (step.draft_output or "").strip()
        if not art:
            return
        h = artifact_sha256(step.draft_output, mode=self.artifact_mode)
        vis_pass = int(step.status.tests_passed is True)
        vis_fail = int(step.status.tests_passed is False)
        is_err = int(step.status.is_error or step.observation.is_error or step.status.exit_code != 0)

        if h in self._by_hash:
            slot = self.candidates[self._by_hash[h]]
            slot.repeat_count += 1
            slot.visible_pass += vis_pass
            slot.visible_fail += vis_fail
            slot.error_count += is_err
            slot.last_seen_step = step.step_idx
        else:
            c_emb = _hash_embed(art, dim=self.emb_dim)
            edit_delta = float(1.0 - np.dot(c_emb, self.candidates[-1].embedding)) if self.candidates else 1.0
            slot = CandidateSlot(
                candidate_id=f"cand_{step.step_idx}_{h[:8]}",
                step_idx=step.step_idx,
                artifact_text=step.draft_output,
                artifact_hash=h,
                embedding=c_emb,
                repeat_count=1,
                visible_pass=vis_pass,
                visible_fail=vis_fail,
                error_count=is_err,
                edit_delta=edit_delta,
                last_seen_step=step.step_idx,
            )
            self._by_hash[h] = len(self.candidates)
            self.candidates.append(slot)
            if len(self.candidates) > self.max_candidates:
                dropped = self.candidates.pop(0)
                self._by_hash = {c.artifact_hash: idx for idx, c in enumerate(self.candidates)}
                _ = dropped

    def select_best(
        self,
        step: AgentStep,
        ckpts: CheckpointRingBuffer,
    ) -> Tuple[Optional[int], Optional[str], Dict[int, float], float]:
        """Return (best_step_idx, best_artifact, {step_idx: prob}, p_exists_in_memory)."""
        if not self.candidates or self.model is None or not HAS_TORCH or not self._hist_embs:
            best = ckpts.best_checkpoint()
            if best is None or not best.artifact_text.strip():
                return None, None, {}, 0.0
            return best.step_idx, best.artifact_text, {best.step_idx: 1.0}, 0.5

        h_e = torch.tensor(np.stack(self._hist_embs)[None, :, :], dtype=torch.float32)
        h_s = torch.tensor(np.stack(self._hist_scalars)[None, :, :], dtype=torch.float32)
        c_e = torch.tensor(np.stack([c.embedding for c in self.candidates])[None, :, :], dtype=torch.float32)
        c_s = torch.tensor(
            np.stack([c.to_feature_vec(step.step_idx) for c in self.candidates])[None, :, :],
            dtype=torch.float32,
        )
        c_mask = torch.ones((1, len(self.candidates)), dtype=torch.bool)
        with torch.no_grad():
            out = self.model(h_e, h_s, c_e, c_s, cand_mask=c_mask)
            probs = out["cand_probs"][0].cpu().numpy()
            p_exists = float(torch.sigmoid(out["exists_logit"][0]).item())

        score_map: Dict[int, float] = {}
        for idx, c in enumerate(self.candidates):
            p_val = float(probs[idx])
            score_map[c.step_idx] = p_val
            for snap in ckpts.history:
                if snap.artifact_hash == c.artifact_hash:
                    score_map[snap.step_idx] = p_val
        best = ckpts.best_checkpoint(neural_scores=score_map)
        if best is None or not best.artifact_text.strip():
            return None, None, score_map, p_exists
        return best.step_idx, best.artifact_text, score_map, p_exists
