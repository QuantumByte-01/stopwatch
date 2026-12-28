"""Unified trajectory ingestion, AgentStep conversion, and Within-Task BT pair construction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from stopwatch_control.meter import OwnCacheTokenMeter, PriceVector
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    CheckpointRingBuffer,
    ObsRecord,
    PriceLedger,
    StatusVector,
)


@dataclass
class CounterfactualStepSample:
    """Single step supervision record for training CounterfactualTemporalMonitor."""
    task_id: str
    step_idx: int
    max_steps: int
    text_summary: str
    scalars: np.ndarray           # shape (17,)
    y_halt: float                 # 1.0 if committing d_{sigma*} at step t succeeds
    y_continue: float             # 1.0 if reference continuation succeeds
    obs_adv_redir: float          # observed Q(REDIRECT) - Q(CONTINUE) (0.0 if unaudited)
    cost_continue_usd: float      # remaining reference cost from t -> T
    cost_redirect_usd: float      # redirect branch cost
    template_label: int = 0       # 0..3 FailureTemplate index
    is_waste_state: float = 0.0   # 1.0 if post-solution redundant or livelocked
    episode_id: str = ""


@dataclass
class TrajectoryEpisode:
    task_id: str
    workflow: str
    goal: str
    steps: List[AgentStep]
    terminal_success: bool
    step_successes: List[bool]
    episode_id: str = ""


def format_step_for_encoder(step: AgentStep) -> str:
    """Serialize an AgentStep into a compact text block for ModernBERT / MiniLM encoding."""
    return (
        f"[WF:{step.workflow}] [GOAL] {step.goal[:256]} "
        f"[STEP {step.step_idx}/{step.max_steps}] "
        f"[ACT] {step.action.tool_name}: {step.action.args_text[:256]} "
        f"[OBS] {step.observation.text[:384]} "
        f"[DRAFT] {step.draft_output[:256]}"
    )


def load_stopwatch_v1_jsonl(
    path: str | Path,
    workflow: str = "rag",
    price: str | PriceVector = "default",
    max_episodes: Optional[int] = None,
) -> List[TrajectoryEpisode]:
    """Load existing STOPWATCH 1.0 trace JSONL files into normalized TrajectoryEpisodes."""
    p = Path(path)
    episodes: List[TrajectoryEpisode] = []
    if not p.exists():
        return episodes

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line_idx, line in enumerate(f):
            if max_episodes is not None and len(episodes) >= max_episodes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            task_id = str(rec.get("task_id", rec.get("id", f"ep_{line_idx}")))
            ep_id = str(rec.get("episode_id", f"{task_id}::ep_{line_idx}"))
            goal = str(rec.get("question", rec.get("problem", rec.get("goal", ""))))
            raw_steps = rec.get("steps", rec.get("turns", rec.get("rounds", [])))
            if not isinstance(raw_steps, list) or not raw_steps:
                continue

            if workflow == "auto":
                raw_wf = str(rec.get("workflow", rec.get("suite", "rag"))).lower()
                if any(k in raw_wf for k in ("swe", "code", "mbpp")):
                    ep_wf = "swe"
                elif "debate" in raw_wf:
                    ep_wf = "debate"
                else:
                    ep_wf = "rag"
            else:
                ep_wf = workflow

            # Never leak future trajectory length len(raw_steps) into AgentStep.max_steps
            declared_max = (
                rec.get("planned_t_max")
                or rec.get("max_steps")
                or rec.get("t_max")
                or rec.get("budget_steps")
            )
            max_s = int(declared_max) if (declared_max is not None and int(declared_max) > 0) else 0

            meter = OwnCacheTokenMeter(price=price)
            steps: List[AgentStep] = []
            step_succ: List[bool] = []
            for idx, rs in enumerate(raw_steps, start=1):
                if not isinstance(rs, dict):
                    continue
                act_txt = str(rs.get("action", rs.get("query", rs.get("tool", rs.get("agent_role", "step")))))
                obs_txt = str(rs.get("observation", rs.get("output_text", rs.get("output", rs.get("response", "")))))
                draft = str(rs.get("current_answer", rs.get("answer", rs.get("draft", rs.get("extracted_answer", rs.get("code", ""))))))
                tok_out = int(rs.get("tok_out", rs.get("completion_tokens", max(len(draft.split()), 8))))

                # Preserve recorded token counts verbatim when provided; only estimate if absent
                if "tok_in" in rs or "prompt_tokens" in rs:
                    tok_in = max(int(rs.get("tok_in", rs.get("prompt_tokens", 0)) or 0), 0)
                    raw_cached = rs.get("cached_tok_in", rs.get("cached_read_tok", 0)) or 0
                    c_tok = min(max(int(raw_cached), 0), tok_in)
                    u_tok = max(tok_in - c_tok, 0)
                    usd = (
                        u_tok * meter.price.w_write
                        + c_tok * meter.price.c_read
                        + tok_out * meter.price.p_output
                    )
                else:
                    u_tok, c_tok, usd = meter.record_turn(meter.tokenize_approx(goal + obs_txt), tok_out)

                # Sealed benchmark grade stays strictly in step_succ; NEVER leaks into StatusVector
                ok = bool(rs.get("c_t", rs.get("correct", rs.get("is_correct", rs.get("passed", False)))))
                vis_tp = rs.get("visible_tests_passed", rs.get("local_tests_passed"))
                tests_passed = bool(vis_tp) if vis_tp is not None else None
                is_err = bool(rs.get("error", rs.get("is_error", False)))
                steps.append(
                    AgentStep(
                        task_id=task_id,
                        workflow=ep_wf,
                        goal=goal,
                        step_idx=idx,
                        max_steps=max_s,
                        action=ActionRecord(tool_name=str(rs.get("agent_role", rs.get("role", rs.get("tool_name", "agent")))), args_text=act_txt[:512]),
                        observation=ObsRecord(text=obs_txt[:1024], is_error=is_err),
                        draft_output=draft,
                        status=StatusVector(is_error=is_err, tests_passed=tests_passed, has_nonempty_draft=bool(draft.strip())),
                        cost=PriceLedger(uncached_write_tok=u_tok, cached_read_tok=c_tok, output_tok=tok_out, step_usd=usd),
                        artifact_mode="git_diff" if ep_wf == "swe" else "rag_answer",
                    )
                )
                step_succ.append(ok)

            if steps:
                term_ok = bool(rec.get("final_correct", step_succ[-1]))
                episodes.append(
                    TrajectoryEpisode(
                        task_id=task_id,
                        workflow=ep_wf,
                        goal=goal,
                        steps=steps,
                        terminal_success=term_ok,
                        step_successes=step_succ,
                        episode_id=ep_id,
                    )
                )
    return episodes


def episodes_to_training_samples(episodes: Sequence[TrajectoryEpisode]) -> List[CounterfactualStepSample]:
    """Convert TrajectoryEpisodes into dense step-level counterfactual training samples."""
    from stopwatch_control.monitors import Tier0BehavioralMonitor

    samples: List[CounterfactualStepSample] = []
    for ep_idx, ep in enumerate(episodes):
        ep_id = ep.episode_id or f"{ep.task_id}::ep_{ep_idx}"
        mon = Tier0BehavioralMonitor()
        buf = CheckpointRingBuffer(artifact_mode="git_diff" if ep.workflow == "swe" else "rag_answer")
        # Compute remaining reference cost from t -> T
        step_costs = [s.cost.step_usd for s in ep.steps]
        rem_costs = []
        running = 0.0
        for c in reversed(step_costs):
            rem_costs.append(running)
            running += c
        rem_costs.reverse()

        # First-correct step F (TTFCP)
        first_correct_idx = next((i for i, ok in enumerate(ep.step_successes) if ok), None)

        for idx, step in enumerate(ep.steps):
            # Observable feature parity: never feed sealed ep.step_successes into CheckpointRingBuffer
            visible_pass = bool(step.status.tests_passed is True)
            buf.record(
                step_idx=step.step_idx,
                artifact_text=step.draft_output,
                verified_pass=visible_pass,
                quality_score=1.0 if visible_pass else (0.5 if step.draft_output.strip() else 0.0),
            )
            feats = mon.extract_17_scalars(step, buf)
            y_halt = 1.0 if ep.step_successes[idx] else 0.0
            y_cont = 1.0 if ep.terminal_success else 0.0
            is_post_sol = first_correct_idx is not None and idx >= first_correct_idx
            is_waste = 1.0 if (is_post_sol or (not ep.terminal_success and idx >= max(len(ep.steps) // 2, 1))) else 0.0
            # Note: proxy label when no explicit counterfactual fork rollout is present
            obs_adv = 0.35 if (not ep.terminal_success and feats[10] >= 2) else (-0.05 if is_post_sol else 0.0)
            tmpl = 3 if is_post_sol else (1 if ep.workflow == "rag" else 0)
            samples.append(
                CounterfactualStepSample(
                    task_id=ep.task_id,
                    step_idx=step.step_idx,
                    max_steps=step.max_steps,
                    text_summary=format_step_for_encoder(step),
                    scalars=feats,
                    y_halt=y_halt,
                    y_continue=y_cont,
                    obs_adv_redir=obs_adv,
                    cost_continue_usd=float(rem_costs[idx]),
                    cost_redirect_usd=float(max(0.5 * rem_costs[idx], 0.01)),
                    template_label=tmpl,
                    is_waste_state=is_waste,
                    episode_id=ep_id,
                )
            )
    return samples


def build_within_task_bt_pairs(samples: Sequence[CounterfactualStepSample]) -> List[Tuple[int, int]]:
    """Construct Within-Task Bradley-Terry pairs (waste_idx, productive_idx) on the EXACT SAME task_id.

    Cancels static issue difficulty (ICC confound, arXiv:2610.35971) identically.
    """
    by_task: Dict[str, List[int]] = {}
    for idx, s in enumerate(samples):
        by_task.setdefault(s.task_id, []).append(idx)

    pairs: List[Tuple[int, int]] = []
    for idxs in by_task.values():
        waste = [i for i in idxs if samples[i].is_waste_state >= 0.5]
        prod = [i for i in idxs if samples[i].is_waste_state < 0.5]
        for w_i in waste:
            for p_i in prod:
                pairs.append((w_i, p_i))
    return pairs
