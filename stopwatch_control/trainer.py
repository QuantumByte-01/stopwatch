"""End-to-end training, teacher-to-student distillation, ONNX export, and runtime NeuralMonitorWrapper."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from stopwatch_control.data import CounterfactualStepSample, build_within_task_bt_pairs, format_step_for_encoder
from stopwatch_control.monitors import (
    CounterfactualMonitorLoss,
    CounterfactualTemporalMonitor,
    MonitorPrediction,
    SpectralLivelockTracker,
    Tier0BehavioralMonitor,
)
from stopwatch_control.schema import AgentStep, CheckpointRingBuffer, FailureTemplate

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # pragma: no cover
    HAS_TORCH = False


class HashStepEncoder:
    """Zero-download deterministic n-gram hashed step encoder for fast offline/CI training & testing.

    Provides the exact same encode(texts) -> np.ndarray(N, dim) interface as ModernBERT / MiniLM.
    """

    def __init__(self, emb_dim: int = 384) -> None:
        self.emb_dim = emb_dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.emb_dim), dtype=np.float32)
        for i, txt in enumerate(texts):
            tokens = txt.lower().split()
            for tok in tokens[:256]:
                h = int(hashlib.blake2b(tok.encode("utf-8"), digest_size=4).hexdigest(), 16)
                idx = h % self.emb_dim
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                out[i, idx] += sign
            norm = float(np.linalg.norm(out[i]))
            if norm > 1e-8:
                out[i] /= norm
        return out


class HFStepEncoder:
    """HuggingFace encoder wrapper for Tier A-GPU (ModernBERT-base) and Tier A-CPU (MiniLM-L6)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu", max_length: int = 256) -> None:
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()
        self.emb_dim = int(self.model.config.hidden_size)

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        import torch

        all_vecs: List[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = list(texts[i : i + batch_size])
                toks = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.model(**toks).last_hidden_state
                mask = toks["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
                pooled = F.normalize(pooled, p=2, dim=-1)
                all_vecs.append(pooled.cpu().numpy().astype(np.float32))
        return np.concatenate(all_vecs, axis=0) if all_vecs else np.zeros((0, self.emb_dim), dtype=np.float32)


@dataclass
class TrainConfig:
    emb_dim: int = 384
    scalar_dim: int = 17
    hidden_dim: int = 128
    num_layers: int = 2
    epochs: int = 8
    lr: float = 2e-3
    seed: int = 42
    encoder_type: str = "hash"  # "hash" | "hf"
    hf_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"


def _group_samples_by_episode(samples: Sequence[CounterfactualStepSample]) -> List[List[int]]:
    """Group strictly by episode_id (falling back to task_id only when episode_id is empty)."""
    by_ep: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        key = s.episode_id if s.episode_id else s.task_id
        by_ep.setdefault(key, []).append(idx)
    return list(by_ep.values())


def train_counterfactual_monitor(
    samples: Sequence[CounterfactualStepSample],
    config: Optional[TrainConfig] = None,
    save_path: Optional[str | Path] = None,
) -> Tuple[CounterfactualTemporalMonitor, Dict[str, float]]:
    """Train CounterfactualTemporalMonitor end-to-end with Within-Task Bradley-Terry Loss."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required to train CounterfactualTemporalMonitor")
    cfg = config or TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    encoder = (
        HFStepEncoder(cfg.hf_model_name)
        if cfg.encoder_type == "hf"
        else HashStepEncoder(cfg.emb_dim)
    )
    texts = [s.text_summary for s in samples]
    embs_np = encoder.encode(texts)
    scals_np = np.stack([s.scalars for s in samples], axis=0).astype(np.float32)
    # Standardize scalars robustly (protect constant/near-constant columns + clip z-scores)
    s_mean = scals_np.mean(axis=0)
    raw_std = scals_np.std(axis=0)
    s_std = np.where(raw_std > 1e-2, raw_std, 1.0)
    scals_norm = np.clip((scals_np - s_mean) / s_std, -10.0, 10.0)

    y_out_np = np.stack([[s.y_halt, s.y_continue] for s in samples], axis=0).astype(np.float32)
    adv_np = np.array([s.obs_adv_redir for s in samples], dtype=np.float32)
    costs_np = np.stack([[s.cost_continue_usd, s.cost_redirect_usd] for s in samples], axis=0).astype(np.float32)

    bt_pairs = build_within_task_bt_pairs(samples)
    ep_groups = _group_samples_by_episode(samples)

    model = CounterfactualTemporalMonitor(
        emb_dim=encoder.emb_dim,
        scalar_dim=cfg.scalar_dim,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
    )
    loss_fn = CounterfactualMonitorLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)

    final_loss = 0.0
    model.train()
    for _ in range(cfg.epochs):
        opt.zero_grad()
        all_logits = torch.zeros((len(samples), 2), dtype=torch.float32)
        all_adv = torch.zeros((len(samples),), dtype=torch.float32)
        all_cost = torch.zeros((len(samples), 2), dtype=torch.float32)

        for idxs in ep_groups:
            e_t = torch.from_numpy(embs_np[idxs]).unsqueeze(0)
            s_t = torch.from_numpy(scals_norm[idxs]).unsqueeze(0)
            preds, _ = model(e_t, s_t)
            idx_t = torch.tensor(idxs, dtype=torch.long)
            all_logits[idx_t] = preds["outcome_logits"].squeeze(0)
            all_adv[idx_t] = preds["adv_redir"].squeeze(0)
            all_cost[idx_t] = preds["cost_pred"].squeeze(0)

        pred_dict = {"outcome_logits": all_logits, "adv_redir": all_adv, "cost_pred": all_cost}
        if bt_pairs:
            # Score = P(halt sufficient) + adv_redir; waste step should outrank productive step
            waste_score = all_logits[:, 0] - all_logits[:, 1]
            pos_idx = torch.tensor([p[0] for p in bt_pairs], dtype=torch.long)
            neg_idx = torch.tensor([p[1] for p in bt_pairs], dtype=torch.long)
            bt_pos = waste_score[pos_idx]
            bt_neg = waste_score[neg_idx]
        else:
            bt_pos, bt_neg = None, None

        loss = loss_fn(
            pred_dict,
            torch.from_numpy(y_out_np),
            torch.from_numpy(adv_np),
            torch.from_numpy(costs_np),
            bt_pos,
            bt_neg,
        )
        loss.backward()
        opt.step()
        final_loss = float(loss.item())

    metrics = {
        "final_loss": round(final_loss, 5),
        "n_samples": len(samples),
        "n_episodes": len(ep_groups),
        "n_bt_pairs": len(bt_pairs),
    }

    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": model.state_dict(),
                "config": asdict(cfg),
                "scalar_mean": s_mean.tolist(),
                "scalar_std": s_std.tolist(),
                "metrics": metrics,
            },
            sp,
        )
    return model, metrics


def distill_teacher_to_student(
    teacher: CounterfactualTemporalMonitor,
    samples: Sequence[CounterfactualStepSample],
    teacher_emb_dim: int = 768,
    student_emb_dim: int = 384,
    student_hidden: int = 128,
    epochs: int = 6,
    save_path: Optional[str | Path] = None,
) -> Tuple[CounterfactualTemporalMonitor, Dict[str, float]]:
    """Distill Tier A-GPU (768-d) teacher predictions into Tier A-CPU (384-d) compact student."""
    if not HAS_TORCH:
        raise RuntimeError("PyTorch is required for distillation")

    teacher.eval()
    t_enc = HashStepEncoder(teacher_emb_dim)
    s_enc = HashStepEncoder(student_emb_dim)
    texts = [s.text_summary for s in samples]
    t_embs = t_enc.encode(texts)
    s_embs = s_enc.encode(texts)
    scals = np.stack([s.scalars for s in samples], axis=0).astype(np.float32)
    s_mean = scals.mean(axis=0)
    raw_std = scals.std(axis=0)
    s_std = np.where(raw_std > 1e-2, raw_std, 1.0)
    scals_n = np.clip((scals - s_mean) / s_std, -10.0, 10.0)

    ep_groups = _group_samples_by_episode(samples)
    student = CounterfactualTemporalMonitor(
        emb_dim=student_emb_dim,
        scalar_dim=scals.shape[1],
        hidden_dim=student_hidden,
        num_layers=1,
    )
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    final_kd = 0.0

    for _ in range(epochs):
        opt.zero_grad()
        total_loss = torch.tensor(0.0)
        for idxs in ep_groups:
            with torch.no_grad():
                t_out, _ = teacher(torch.from_numpy(t_embs[idxs]).unsqueeze(0), torch.from_numpy(scals_n[idxs]).unsqueeze(0))
            s_out, _ = student(torch.from_numpy(s_embs[idxs]).unsqueeze(0), torch.from_numpy(scals_n[idxs]).unsqueeze(0))
            kd_logits = F.mse_loss(s_out["outcome_logits"], t_out["outcome_logits"])
            kd_adv = F.mse_loss(s_out["adv_redir"], t_out["adv_redir"])
            kd_cost = F.mse_loss(s_out["cost_pred"], t_out["cost_pred"])
            total_loss = total_loss + (kd_logits + kd_adv + 0.25 * kd_cost)
        total_loss = total_loss / max(len(ep_groups), 1)
        total_loss.backward()
        opt.step()
        final_kd = float(total_loss.item())

    metrics = {"distill_loss": round(final_kd, 6), "student_emb_dim": student_emb_dim, "student_hidden": student_hidden}
    if save_path is not None:
        sp = Path(save_path)
        sp.parent.mkdir(parents=True, exist_ok=True)
        cfg = TrainConfig(emb_dim=student_emb_dim, hidden_dim=student_hidden, num_layers=1)
        torch.save(
            {
                "state_dict": student.state_dict(),
                "config": asdict(cfg),
                "scalar_mean": s_mean.tolist(),
                "scalar_std": s_std.tolist(),
                "metrics": metrics,
            },
            sp,
        )
    return student, metrics


def export_monitor_onnx(model: CounterfactualTemporalMonitor, emb_dim: int, scalar_dim: int, out_path: str | Path) -> bool:
    """Export trained CounterfactualTemporalMonitor to ONNX if onnx is installed."""
    try:
        import onnx  # noqa: F401
        import torch

        model.eval()
        dummy_e = torch.randn(1, 1, emb_dim)
        dummy_s = torch.randn(1, 1, scalar_dim)
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)

        class _Wrapper(nn.Module):
            def __init__(self, m: CounterfactualTemporalMonitor) -> None:
                super().__init__()
                self.m = m

            def forward(self, e: torch.Tensor, s: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                out, _ = self.m(e, s)
                return out["outcome_logits"], out["adv_redir"], out["cost_pred"]

        torch.onnx.export(
            _Wrapper(model),
            (dummy_e, dummy_s),
            str(p),
            input_names=["step_embs", "step_scalars"],
            output_names=["outcome_logits", "adv_redir", "cost_pred"],
            dynamic_axes={"step_embs": {1: "seq_len"}, "step_scalars": {1: "seq_len"}},
            opset_version=17,
        )
        return True
    except Exception:
        return False


class NeuralMonitorWrapper:
    """Drop-in runtime monitor loading a trained .pt checkpoint into StopwatchController."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        if not HAS_TORCH:
            raise RuntimeError("PyTorch is required to load neural monitor checkpoints")
        ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.emb_dim = int(cfg["emb_dim"])
        self.scalar_dim = int(cfg["scalar_dim"])
        self.model = CounterfactualTemporalMonitor(
            emb_dim=self.emb_dim,
            scalar_dim=self.scalar_dim,
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.s_mean = np.asarray(ckpt["scalar_mean"], dtype=np.float32)
        self.s_std = np.asarray(ckpt["scalar_std"], dtype=np.float32)
        self.encoder = HashStepEncoder(self.emb_dim)
        self.tier0 = Tier0BehavioralMonitor()
        self.livelock = SpectralLivelockTracker()
        self._h_prev: Optional[torch.Tensor] = None

    def reset(self) -> None:
        self.tier0.reset()
        self.livelock = SpectralLivelockTracker()
        self._h_prev = None

    def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
        # Full 17-feature train/serve parity: extract identical vector before updating history
        # Copy Tier0 state counters cleanly via a single extract_17_scalars pass inside predict
        feats_full = self.tier0.extract_17_scalars(step, ckpts).astype(np.float32)
        if self.scalar_dim <= len(feats_full):
            feats = feats_full[: self.scalar_dim]
        else:
            feats = np.zeros(self.scalar_dim, dtype=np.float32)
            feats[: len(feats_full)] = feats_full

        safe_std = np.where(self.s_std > 1e-2, self.s_std, 1.0)
        scals_n = np.clip((feats - self.s_mean) / safe_std, -10.0, 10.0)

        # Compute base Tier0 structural/loop signals from the extracted 17 scalars
        streak = int(feats_full[8])
        adj_act_ov = float(feats_full[4])
        adj_obs_ov = float(feats_full[5])
        lag2_match = float(feats_full[6])
        err_streak = int(feats_full[10])
        has_draft = bool(feats_full[13] > 0.5)
        test_pass_quiescent = bool(step.status.tests_passed is True and has_draft and streak >= self.tier0.quiescence_k)
        exact_stable_rag = bool(step.workflow == "rag" and has_draft and streak >= self.tier0.quiescence_k)
        structural_halt = test_pass_quiescent or exact_stable_rag
        base_loop_risk = float(np.clip(max(
            0.95 if err_streak >= 3 else 0.0,
            0.90 if (lag2_match > 0.5 and adj_obs_ov > 0.70) else 0.0,
            0.85 if (adj_act_ov > 0.85 and adj_obs_ov > 0.85) else 0.0,
            min(0.80, 0.25 * err_streak + 0.35 * adj_obs_ov),
        ), 0.0, 1.0))
        ev_steps = tuple(s.step_idx for s in self.tier0._history[-3:])

        emb = self.encoder.encode([format_step_for_encoder(step)])[0]
        lv = self.livelock.update(emb, emb, emb)

        with torch.no_grad():
            e_t = torch.from_numpy(emb).view(1, 1, -1)
            s_t = torch.from_numpy(scals_n).view(1, 1, -1)
            out, self._h_prev = self.model(e_t, s_t, self._h_prev)
            probs = torch.sigmoid(out["outcome_logits"][0, 0]).numpy()
            adv = float(out["adv_redir"][0, 0].item())
            cost_cont = float(out["cost_pred"][0, 0, 0].item())
            sigma = float(out["sigma_pred"][0, 0].item())
            tmpl_idx = int(torch.argmax(out["template_logits"][0, 0]).item()) % 4

        p_halt = float(probs[0])
        p_cont = float(probs[1])
        exp_gain = max(0.0, p_cont - p_halt)
        loop_risk = max(base_loop_risk, float(lv["lag2_sim"]), float(lv["top_eig_conc"]) if step.step_idx >= 3 else 0.0)
        tmpls = list(FailureTemplate)

        return MonitorPrediction(
            p_correct_halt=max(p_halt, 0.96 if test_pass_quiescent else (0.90 if exact_stable_rag else 0.0)),
            expected_gain_continue=min(exp_gain, 0.02) if structural_halt else exp_gain,
            loop_risk=float(np.clip(loop_risk, 0.0, 1.0)),
            redirect_advantage=max(0.0, adv),
            est_rem_cost_usd=max(cost_cont, 1e-4),
            pred_sigma=sigma,
            template=tmpls[tmpl_idx],
            evidence_steps=ev_steps,
            structural_halt_ready=structural_halt,
        )
