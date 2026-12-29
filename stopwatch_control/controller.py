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
    verify_enabled: bool = False
    verify_voi_thresh: float = 0.02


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
            tests_passed=step.status.tests_passed,
        )

        pred: MonitorPrediction = self.monitor.predict(step, self.ckpts)
        scores: Dict[str, float] = {
            "p_correct_halt": pred.p_correct_halt,
            "expected_gain_continue": pred.expected_gain_continue,
            "loop_risk": pred.loop_risk,
            "redirect_advantage": pred.redirect_advantage,
            "est_rem_cost_usd": pred.est_rem_cost_usd,
        }
        if pred.cost_to_harm_score is not None:
            scores["cost_to_harm_score"] = pred.cost_to_harm_score
        if self.config.verify_enabled or pred.verify_voi > 0.0:
            scores["verify_voi"] = float(pred.verify_voi)
            scores["delta_rerank"] = float(pred.delta_rerank)
            scores["delta_expand"] = float(pred.delta_expand)

        live_authorized = self._is_certified_live()

        # Priority 1: HALT(sigma_star) — Epistemic Sufficiency / Verified Structural Milestone
        best = self.ckpts.best_checkpoint(neural_scores=pred.neural_checkpoint_scores)
        commit_step = best.step_idx if best else step.step_idx
        commit_art = best.artifact_text if best else step.draft_output
        has_eligible_artifact = bool((commit_art or "").strip())
        verified_pass_present = bool(
            best is not None
            and best.verified_pass
            and (
                not self.ckpts.is_artifact_flaky(best.artifact_hash)
                or self.ckpts.consecutive_verified_pass_streak() >= 3
            )
        )

        # Same risk & eligibility gate for every route to HALT (no unverified harm bypass,
        # no sufficiency-halt on failing test without verified pass, no flaky premature halt)
        harm_thresh = 1.0 - self.config.halt_sufficiency_thresh
        harm_safe = pred.expected_gain_continue <= harm_thresh
        not_high_harm = verified_pass_present or (pred.expected_gain_continue < 0.50)
        failing_unverified = bool(step.status.tests_passed is False and not verified_pass_present)
        active_flaky_wait = bool(
            best is not None
            and self.ckpts.is_artifact_flaky(best.artifact_hash)
            and self.ckpts.consecutive_verified_pass_streak() < 3
        )

        if pred.cost_to_harm_score is not None and pred.cost_to_harm_thresh is not None:
            score_halt = (
                pred.cost_to_harm_score >= pred.cost_to_harm_thresh
                and pred.expected_gain_continue <= max(0.25, harm_thresh)
            )
        else:
            score_halt = pred.p_correct_halt >= self.config.halt_sufficiency_thresh and harm_safe

        proposes_halt = (
            has_eligible_artifact
            and not_high_harm
            and (not failing_unverified)
            and (not active_flaky_wait)
            and step.step_idx >= self.config.min_step_for_halt
            and (
                score_halt
                or (pred.structural_halt_ready and (verified_pass_present or harm_safe))
            )
        )
        if proposes_halt:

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

        # Priority 2: VERIFY — Discriminative Evidence Acquisition (v0.6)
        if self.config.verify_enabled and self.ckpts.unique_nonempty_hash_count >= 2:
            verify_voi = float(scores.get("verify_voi", 0.0))
            delta_rerank = float(scores.get("delta_rerank", 0.0))
            delta_expand = float(scores.get("delta_expand", 0.0))
            verify_test_id = (pred.verify_test_id or "").strip()
            if verify_test_id and verify_voi >= self.config.verify_voi_thresh and delta_rerank > delta_expand:
                cand_steps = tuple(sorted({s.step_idx for s in self.ckpts.history if s.artifact_text.strip()}))
                if not live_authorized:
                    return ControlDecision(
                        action=ControlAction.CONTINUE,
                        step_idx=step.step_idx,
                        verify_test_id=verify_test_id,
                        verify_candidate_steps=cand_steps,
                        audit_requested=True,
                        audit_propensity=1.0,
                        reason="STAGE_A_SHADOW_VERIFY_PROPOSAL",
                        scores=scores,
                        rerank_value=delta_rerank,
                        expand_value=delta_expand,
                    )
                return ControlDecision(
                    action=ControlAction.VERIFY,
                    step_idx=step.step_idx,
                    verify_test_id=verify_test_id,
                    verify_candidate_steps=cand_steps,
                    audit_requested=bool(self._rng.random() < self.config.stage_b_audit_propensity),
                    audit_propensity=self.config.stage_b_audit_propensity,
                    reason="CERTIFIED_DISCRIMINATIVE_VERIFY",
                    scores=scores,
                    rerank_value=delta_rerank,
                    expand_value=delta_expand,
                )

        # Priority 3: REDIRECT_<=1 — Cache-Safe Livelock Recovery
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
