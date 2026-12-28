"""Stratified Within-Task AUROC and Exact Prefix-Measurable Offline Replay Evaluator."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from stopwatch_control.controller import StopwatchController
from stopwatch_control.data import TrajectoryEpisode
from stopwatch_control.schema import ControlAction, stage_a_concordance_check


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> Optional[float]:
    pos = y_score[y_true >= 0.5]
    neg = y_score[y_true < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact Mann-Whitney U with 0.5 for ties
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0))
    return wins / float(len(pos) * len(neg))


def within_task_stratified_auroc(
    task_ids: Sequence[str],
    y_true: Sequence[float],
    y_score: Sequence[float],
) -> Dict[str, Optional[float] | int]:
    """Compute Within-Task Stratified AUROC (deconfounded from static task difficulty ICC)
    alongside pooled AUROC for transparent reporting.
    """
    yt = np.asarray(y_true, dtype=float)
    ys = np.asarray(y_score, dtype=float)
    by_task: Dict[str, List[int]] = {}
    for idx, tid in enumerate(task_ids):
        by_task.setdefault(str(tid), []).append(idx)

    task_aucs: List[float] = []
    for idxs in by_task.values():
        auc = _binary_auroc(yt[idxs], ys[idxs])
        if auc is not None:
            task_aucs.append(auc)

    pooled = _binary_auroc(yt, ys)
    return {
        "within_task_auroc": round(float(np.mean(task_aucs)), 4) if task_aucs else None,
        "n_mixed_tasks": len(task_aucs),
        "pooled_auroc": round(float(pooled), 4) if pooled is not None else None,
    }


def evaluate_halt_replay(
    episodes: Sequence[TrajectoryEpisode],
    controller: StopwatchController,
) -> Dict[str, float | int]:
    """Exact prefix-measurable offline replay for HALT(sigma*) policies.

    Charges own-cache LCP step costs, tracks paired harm (1->0) and rescue (0->1),
    and measures exact Stage-A concordance fraction on halted episodes.
    """
    n = len(episodes)
    if n == 0:
        return {"n_episodes": 0}

    base_hits = 0
    ctrl_hits = 0
    harm_1_to_0 = 0
    rescue_0_to_1 = 0
    halted_count = 0
    concordant_halts = 0
    base_usd = 0.0
    ctrl_usd = 0.0
    base_steps = 0
    ctrl_steps = 0

    for ep in episodes:
        controller.reset_episode(artifact_mode="git_diff" if ep.workflow == "swe" else "rag_answer")
        ep_base_usd = sum(s.cost.step_usd for s in ep.steps)
        base_usd += ep_base_usd
        base_steps += len(ep.steps)
        y_b = int(ep.terminal_success)
        base_hits += y_b

        halted_idx: Optional[int] = None
        commit_idx: int = len(ep.steps) - 1
        ep_ctrl_usd = 0.0

        for idx, step in enumerate(ep.steps):
            ep_ctrl_usd += step.cost.step_usd
            dec = controller.observe_step(step)
            if dec.action == ControlAction.HALT:
                halted_idx = idx
                commit_idx = max(0, min((dec.commit_step_idx or step.step_idx) - 1, idx))
                break

        if halted_idx is not None:
            halted_count += 1
            ctrl_steps += halted_idx + 1
            y_pi = int(ep.step_successes[commit_idx])
            if stage_a_concordance_check(
                ep.steps[commit_idx].draft_output,
                ep.steps[-1].draft_output,
                mode="git_diff" if ep.workflow == "swe" else "rag_answer",
            ) == 0:
                concordant_halts += 1
        else:
            ctrl_steps += len(ep.steps)
            y_pi = y_b

        ctrl_usd += ep_ctrl_usd
        ctrl_hits += y_pi
        if y_b == 1 and y_pi == 0:
            harm_1_to_0 += 1
        elif y_b == 0 and y_pi == 1:
            rescue_0_to_1 += 1

    net_usd_sav = 100.0 * (1.0 - ctrl_usd / max(base_usd, 1e-12))
    step_sav = 100.0 * (1.0 - ctrl_steps / max(base_steps, 1))
    return {
        "n_episodes": n,
        "base_accuracy": round(base_hits / n, 4),
        "controlled_accuracy": round(ctrl_hits / n, 4),
        "paired_harm_rate": round(harm_1_to_0 / n, 4),
        "harm_pairs_1_to_0": harm_1_to_0,
        "rescue_pairs_0_to_1": rescue_0_to_1,
        "stop_coverage": round(halted_count / n, 4),
        "concordant_halt_frac": round(concordant_halts / max(halted_count, 1), 4) if halted_count else 0.0,
        "base_total_usd": round(base_usd, 6),
        "controlled_total_usd": round(ctrl_usd, 6),
        "net_usd_savings_pct": round(net_usd_sav, 2),
        "step_savings_pct": round(step_sav, 2),
    }
