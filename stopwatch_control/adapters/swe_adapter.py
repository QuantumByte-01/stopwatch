"""Coding / SWE Agent Wrapper (mini-SWE-agent compatible) with non-mutating GIT_INDEX_FILE snapshots."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from stopwatch_control.certification import WorkflowStateStore
from stopwatch_control.controller import StopwatchController
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    ControlAction,
    ControlDecision,
    ObsRecord,
    PriceLedger,
    RedirectMode,
    StatusVector,
    snapshot_git_diff_non_mutating,
)


class SWEAgentWrapper:
    """Wraps a step()-based coding agent with STOPWATCH 2.0 3-action cache-safe control."""

    def __init__(
        self,
        agent: Any,
        controller: StopwatchController,
        repo_dir: Optional[str | Path] = None,
        state_store: Optional[WorkflowStateStore] = None,
        workflow_key: str = "swe_default",
    ) -> None:
        self.agent = agent
        self.controller = controller
        self.repo_dir = Path(repo_dir) if repo_dir else None
        self.state_store = state_store
        self.workflow_key = workflow_key
        self.decisions: List[ControlDecision] = []

    def run_episode(self, task_id: str, goal: str, max_steps: int = 30) -> dict:
        self.controller.reset_episode(artifact_mode="git_diff")
        self.decisions.clear()
        halted = False
        final_patch = ""

        for t in range(1, max_steps + 1):
            step_out = self.agent.step()
            tool_name = str(step_out.get("tool_name", "bash"))
            args_text = str(step_out.get("args_text", ""))
            obs_text = str(step_out.get("observation", ""))
            exit_code = int(step_out.get("exit_code", 0))
            tests_passed = step_out.get("tests_passed", None)
            done_native = bool(step_out.get("done", False))

            if self.repo_dir is not None:
                patch_text = snapshot_git_diff_non_mutating(self.repo_dir)
            else:
                patch_text = str(step_out.get("patch", ""))

            prompt_toks = self.controller.meter.tokenize_approx(str(step_out.get("prompt_text", args_text + obs_text)))
            out_toks = int(step_out.get("output_tokens", max(len(args_text.split()), 1)))
            u_tok, c_tok, usd = self.controller.meter.record_turn(prompt_toks, out_toks)

            step = AgentStep(
                task_id=task_id,
                workflow="swe",
                goal=goal,
                step_idx=t,
                max_steps=max_steps,
                action=ActionRecord(tool_name=tool_name, args_text=args_text),
                observation=ObsRecord(text=obs_text, is_error=(exit_code != 0), exit_code=exit_code),
                draft_output=patch_text,
                status=StatusVector(
                    exit_code=exit_code,
                    is_error=(exit_code != 0),
                    tests_passed=tests_passed,
                    has_nonempty_draft=bool(patch_text.strip()),
                ),
                cost=PriceLedger(
                    uncached_write_tok=u_tok,
                    cached_read_tok=c_tok,
                    output_tok=out_toks,
                    step_usd=usd,
                ),
                artifact_mode="git_diff",
            )
            decision = self.controller.observe_step(step)
            self.decisions.append(decision)
            final_patch = patch_text

            if decision.action == ControlAction.HALT:
                halted = True
                final_patch = decision.commit_artifact or patch_text
                break

            if decision.action == ControlAction.REDIRECT and decision.redirect_message:
                if hasattr(self.agent, "inject_redirect"):
                    self.agent.inject_redirect(
                        message=decision.redirect_message,
                        overlay_restart=(decision.redirect_mode == RedirectMode.CACHED_BASE_OVERLAY),
                        pinned_patch=final_patch,
                    )

            if done_native:
                break

        if self.state_store is not None:
            self.state_store.save(self.workflow_key, self.controller.certifier)

        return {
            "task_id": task_id,
            "halted_by_stopwatch": halted,
            "steps_executed": len(self.decisions),
            "final_patch": final_patch,
            "total_usd": self.controller.meter.total_usd,
            "decisions": self.decisions,
        }
