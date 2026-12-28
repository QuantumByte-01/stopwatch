"""OpenAI Agents SDK (openai-agents-python) RunHooks adapter for STOPWATCH 2.0."""

from __future__ import annotations

from typing import Any, List, Optional

from stopwatch_control.controller import StopwatchController
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    ControlAction,
    ControlDecision,
    ObsRecord,
    PriceLedger,
    StatusVector,
)

try:
    from agents import RunHooks  # type: ignore[import-not-found]
except ImportError:
    RunHooks = object  # type: ignore[misc,assignment]


class StopwatchOpenAIRunHooks(RunHooks):  # type: ignore[misc]
    """Drop-in RunHooks for Runner.run(..., hooks=StopwatchOpenAIRunHooks(ctrl))."""

    def __init__(
        self,
        controller: StopwatchController,
        task_id: str = "oai_task",
        goal: str = "",
        max_steps: int = 25,
        workflow: str = "rag",
    ) -> None:
        self.controller = controller
        self.task_id = task_id
        self.goal = goal
        self.max_steps = max_steps
        self.workflow = workflow
        self._step_idx = 0
        self.decisions: List[ControlDecision] = []
        self.pending_redirect: Optional[str] = None
        self.should_halt: bool = False
        self.best_commit_artifact: Optional[str] = None

    async def on_tool_end(self, context: Any, agent: Any, tool: Any, result: str) -> None:
        self._record_step(
            tool_name=str(getattr(tool, "name", "tool")),
            args_text="",
            obs_text=str(result),
            draft="",
        )

    async def on_llm_end(self, context: Any, agent: Any, response: Any) -> None:
        draft = str(getattr(response, "output_text", response))
        self._record_step(
            tool_name="llm_turn",
            args_text=draft[:256],
            obs_text=draft[:512],
            draft=draft,
        )

    def _record_step(self, tool_name: str, args_text: str, obs_text: str, draft: str) -> ControlDecision:
        self._step_idx += 1
        prompt_toks = self.controller.meter.tokenize_approx(self.goal + obs_text)
        out_toks = max(len(draft.split()), 1)
        u_tok, c_tok, usd = self.controller.meter.record_turn(prompt_toks, out_toks)
        step = AgentStep(
            task_id=self.task_id,
            workflow=self.workflow,
            goal=self.goal,
            step_idx=self._step_idx,
            max_steps=self.max_steps,
            action=ActionRecord(tool_name=tool_name, args_text=args_text),
            observation=ObsRecord(text=obs_text[:1024]),
            draft_output=draft,
            status=StatusVector(has_nonempty_draft=bool(draft.strip())),
            cost=PriceLedger(
                uncached_write_tok=u_tok,
                cached_read_tok=c_tok,
                output_tok=out_toks,
                step_usd=usd,
            ),
            artifact_mode="rag_answer",
        )
        dec = self.controller.observe_step(step)
        self.decisions.append(dec)
        if dec.action == ControlAction.HALT:
            self.should_halt = True
            self.best_commit_artifact = dec.commit_artifact or draft
        elif dec.action == ControlAction.REDIRECT and dec.redirect_message:
            self.pending_redirect = dec.redirect_message
        return dec
