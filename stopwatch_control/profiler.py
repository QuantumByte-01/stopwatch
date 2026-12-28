"""Offline Agent Execution Profiler (`stopwatch analyze`).

Provides immediate, zero-risk value before enabling any autonomous control: analyzes local
JSONL agent trajectories to surface observed spend, repeated tool calls, verification loops,
and estimated avoidable cost—strictly marking correctness-dependent findings 'unknown' when
trusted grades are absent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from stopwatch_control.data import TrajectoryEpisode, load_stopwatch_v1_jsonl
from stopwatch_control.schema import artifact_sha256

DEFAULT_DEMO_TRACES = Path(__file__).resolve().parent / "assets" / "demo_traces.jsonl"


def analyze_traces(
    traces: str | Path | Sequence[TrajectoryEpisode],
    price: str = "default",
    trusted_grades: bool = False,
) -> Dict[str, object]:
    """Profile execution traces and return an honest, structured cost-waste report."""
    if isinstance(traces, (str, Path)):
        episodes = load_stopwatch_v1_jsonl(Path(traces), workflow="auto", price=price)
    else:
        episodes = list(traces)

    total_steps = 0
    total_usd = 0.0
    total_tokens = 0
    repeated_tool_calls = 0
    verification_loops = 0
    est_post_sol_steps = 0
    est_avoidable_usd = 0.0
    confirmed_solves = 0
    confirmed_late_regressions = 0
    per_episode: List[Dict[str, object]] = []

    for ep in episodes:
        n_s = len(ep.steps)
        total_steps += n_s
        ep_usd = sum(s.cost.step_usd for s in ep.steps)
        ep_tok = sum(s.cost.uncached_write_tok + s.cost.cached_read_tok + s.cost.output_tok for s in ep.steps)
        total_usd += ep_usd
        total_tokens += ep_tok

        seen_calls = set()
        ep_repeats = 0
        seen_hashes: Dict[str, int] = {}
        streak = 0
        last_h = ""
        ep_avoid_steps = 0
        ep_avoid_usd = 0.0
        first_stable_idx: Optional[int] = None

        for idx, s in enumerate(ep.steps):
            sig = f"{s.action.tool_name}:{s.action.args_text.strip()[:120]}"
            if sig in seen_calls:
                ep_repeats += 1
            seen_calls.add(sig)

            art = (s.draft_output or "").strip()
            h = artifact_sha256(art, mode=s.artifact_mode) if art else ""
            if h and h == last_h:
                streak += 1
            else:
                streak = 1 if h else 0
            last_h = h
            if h:
                seen_hashes[h] = seen_hashes.get(h, 0) + 1

            # Flag redundant verification/stability steps after 2 identical non-empty artifacts
            if streak >= 3:
                if first_stable_idx is None:
                    first_stable_idx = idx
                ep_avoid_steps += 1
                ep_avoid_usd += s.cost.step_usd

        if first_stable_idx is not None:
            verification_loops += 1

        repeated_tool_calls += ep_repeats
        est_post_sol_steps += ep_avoid_steps
        est_avoidable_usd += ep_avoid_usd

        regressed = False
        if trusted_grades:
            if ep.terminal_success:
                confirmed_solves += 1
            elif any(ep.step_successes):
                confirmed_late_regressions += 1
                regressed = True

        per_episode.append(
            {
                "episode_id": ep.episode_id or ep.task_id,
                "workflow": ep.workflow,
                "steps": n_s,
                "observed_usd": round(ep_usd, 6),
                "repeated_calls": ep_repeats,
                "estimated_avoidable_steps": ep_avoid_steps,
                "estimated_avoidable_usd": round(ep_avoid_usd, 6),
                "confirmed_late_regression": regressed if trusted_grades else "unknown",
            }
        )

    pot_pct = (100.0 * est_avoidable_usd / total_usd) if total_usd > 0 else 0.0
    return {
        "executions": len(episodes),
        "total_steps": total_steps,
        "total_tokens": total_tokens,
        "total_observed_usd": round(total_usd, 6),
        "repeated_tool_calls": repeated_tool_calls,
        "detected_verification_loops": verification_loops,
        "estimated_post_solution_steps": est_post_sol_steps,
        "estimated_avoidable_usd": round(est_avoidable_usd, 6),
        "potential_cost_reduction_pct": round(pot_pct, 2),
        "confirmed_solves": confirmed_solves if trusted_grades else "unknown",
        "confirmed_late_regressions": confirmed_late_regressions if trusted_grades else "unknown",
        "episodes": per_episode,
    }


def load_demo_report() -> Dict[str, object]:
    """Run the zero-API-key bundled demo trace analysis with trusted demo grades."""
    return analyze_traces(DEFAULT_DEMO_TRACES, trusted_grades=True)
