"""Pure-Function 3-Action Cache-Safe Controller (CONTINUE, HALT(sigma*), REDIRECT_<=1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from stopwatch_control.certification import StagedCertifier
from stopwatch_control.meter import OwnCacheTokenMeter, PriceVector
from stopwatch_control.monitors import MonitorPrediction, Tier0BehavioralMonitor
from stopwatch_control.schema import (
    AgentStep,
    CheckpointRingBuffer,
    ControlAction,
    ControlDecision,
    TEMPLATE_NUDGES,
)


@dataclass(frozen=True)
class ControllerConfig:
    budget_eps: float = 0.03
    alpha: float = 0.05
    allow_redirect: bool = True
    max_redirects_per_episode: int = 1
    halt_sufficiency_thresh: float = 0.88
    redirect_loop_thresh: float = 0.82
    redirect_adv_thresh: float = 0.08
    min_step_for_halt: int = 2
    stage_b_audit_propensity: float = 0.25
    force_live_for_testing: bool = False  # if False, ships reference b in Stage A pre-certification


class StopwatchController:
    """Single deterministic control loop shared across LangGraph, SWE, and CLI hooks."""

    def __init__(
        self,
        config: Optional[ControllerConfig] = None,
        price: str | PriceVector = "default",
        certifier: Optional[StagedCertifier] = None,
        monitor: Optional[object] = None,
        artifact_mode: str = "git_diff",
        seed: int = 0,
    ) -> None:
        self.config = config or ControllerConfig()
        self.meter = OwnCacheTokenMeter(price=price)
        self.monitor = monitor if monitor is not None else Tier0BehavioralMonitor()
        self.ckpts = CheckpointRingBuffer(artifact_mode=artifact_mode)
        self.certifier = certifier or StagedCertifier(
            eps=self.config.budget_eps,
            alpha=self.config.alpha,
            n_candidates=1,
            u_max=1.0,
        )
        self._rng = np.random.default_rng(seed)
        self._redirects_used = 0

    def reset_episode(self, artifact_mode: Optional[str] = None) -> None:
        self.monitor.reset()
        self.ckpts = CheckpointRingBuffer(artifact_mode=artifact_mode or self.ckpts.artifact_mode)
        self.meter = OwnCacheTokenMeter(price=self.meter.price, block_size=self.meter.block_size)
        self._redirects_used = 0

    def _is_certified_live(self) -> bool:
        if self.config.force_live_for_testing:
            return True
        return bool(np.any(self.certifier.certified)) and not bool(np.any(self.certifier.alarm_tripped))

    def observe_step(
        self,
        step: AgentStep,
        context_util_frac: float = 0.0,
        delta_l_rem: int = 4000,
        l_suffix: int = 4000,
    ) -> ControlDecision:
        """Pure step-boundary evaluation returning CONTINUE, HALT(sigma*), or REDIRECT_<=1."""
        # Record snapshot first so HALT(sigma*) always considers latest verified state
        self.ckpts.record(
            step_idx=step.step_idx,
            artifact_text=step.draft_output,
            verified_pass=bool(step.status.tests_passed is True),
            quality_score=1.0 if step.status.tests_passed is True else (0.5 if step.draft_output.strip() else 0.0),
        )

        pred: MonitorPrediction = self.monitor.predict(step, self.ckpts)
        scores: Dict[str, float] = {
            "p_correct_halt": pred.p_correct_halt,
            "expected_gain_continue": pred.expected_gain_continue,
            "loop_risk": pred.loop_risk,
            "redirect_advantage": pred.redirect_advantage,
            "est_rem_cost_usd": pred.est_rem_cost_usd,
        }

        live_authorized = self._is_certified_live()

        # Priority 1: HALT(sigma_star) — Epistemic Sufficiency / Structural Milestone
        proposes_halt = (
            step.step_idx >= self.config.min_step_for_halt
            and (
                pred.structural_halt_ready
                or (
                    pred.p_correct_halt >= self.config.halt_sufficiency_thresh
                    and pred.expected_gain_continue <= (1.0 - self.config.halt_sufficiency_thresh)
                )
            )
        )
        if proposes_halt:
            best = self.ckpts.best_checkpoint()
            commit_step = best.step_idx if best else step.step_idx
            commit_art = best.artifact_text if best else step.draft_output

            if not live_authorized:
                # Stage A: ship unchanged reference b (p1 = 1.0, zero extra LLM continuation tokens)
                return ControlDecision(
                    action=ControlAction.CONTINUE,
                    step_idx=step.step_idx,
                    commit_step_idx=commit_step,
                    commit_artifact=commit_art,
                    audit_requested=True,
                    audit_propensity=1.0,
                    reason="STAGE_A_SHADOW_HALT_PROPOSAL",
                    scores=scores,
                )

            p1 = self.config.stage_b_audit_propensity
            b1 = int(self._rng.random() < p1)
            return ControlDecision(
                action=ControlAction.HALT,
                step_idx=step.step_idx,
                commit_step_idx=commit_step,
                commit_artifact=commit_art,
                audit_requested=bool(b1 == 1),
                audit_propensity=p1,
                reason="CERTIFIED_SUFFICIENCY_HALT",
                scores=scores,
            )

        # Priority 2: REDIRECT_<=1 — Cache-Safe Livelock Recovery
        proposes_redirect = (
            self.config.allow_redirect
            and self._redirects_used < self.config.max_redirects_per_episode
            and pred.loop_risk >= self.config.redirect_loop_thresh
            and pred.redirect_advantage >= self.config.redirect_adv_thresh
        )
        if proposes_redirect:
            est_rem_turns = max(float(step.max_steps - step.step_idx), 1.0)
            redir_mode = self.meter.choose_redirect_mode(
                delta_l_rem=delta_l_rem,
                l_suffix=l_suffix,
                l_summary=400,
                est_rem_turns=est_rem_turns,
                context_util_frac=context_util_frac,
            )
            msg = TEMPLATE_NUDGES[pred.template].format(steps=list(pred.evidence_steps))

            if not live_authorized:
                return ControlDecision(
                    action=ControlAction.CONTINUE,
                    step_idx=step.step_idx,
                    redirect_mode=redir_mode,
                    redirect_template=pred.template,
                    redirect_message=msg,
                    evidence_steps=pred.evidence_steps,
                    audit_requested=True,
                    audit_propensity=1.0,
                    reason="STAGE_A_SHADOW_REDIRECT_PROPOSAL",
                    scores=scores,
                )

            self._redirects_used += 1
            return ControlDecision(
                action=ControlAction.REDIRECT,
                step_idx=step.step_idx,
                redirect_mode=redir_mode,
                redirect_template=pred.template,
                redirect_message=msg,
                evidence_steps=pred.evidence_steps,
                audit_requested=bool(self._rng.random() < self.config.stage_b_audit_propensity),
                audit_propensity=self.config.stage_b_audit_propensity,
                reason="CERTIFIED_CACHE_SAFE_REDIRECT",
                scores=scores,
            )

        # Priority 3: CONTINUE
        return ControlDecision(
            action=ControlAction.CONTINUE,
            step_idx=step.step_idx,
            reason="PRODUCTIVE_PROGRESS",
            scores=scores,
        )
