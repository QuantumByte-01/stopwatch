"""LangChain v1.0+ / LangGraph v1.0+ AgentMiddleware adapter for STOPWATCH 2.0.

Uses verified langchain.agents.middleware.AgentMiddleware + langgraph.types.Command
to implement prefix-cache-safe HALT(sigma*) and REDIRECT_<=1 without rewriting agent graphs.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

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
    from langchain.agents.middleware import AgentMiddleware
    from langgraph.graph import END
    from langgraph.types import Command
    HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    AgentMiddleware = object  # type: ignore[misc,assignment]
    END = "__end__"
    Command = None  # type: ignore[assignment]
    HAS_LANGGRAPH = False


class StopwatchLangGraphMiddleware(AgentMiddleware):  # type: ignore[misc]
    """Drop-in AgentMiddleware for langchain.agents.create_agent(..., middleware=[...])."""

    def __init__(
        self,
        controller: StopwatchController,
        task_id: str = "lg_task",
        goal: str = "",
        max_steps: int = 20,
        workflow: str = "rag",
    ) -> None:
        self.controller = controller
        self.task_id = task_id
        self.goal = goal
        self.max_steps = max_steps
        self.workflow = workflow
        self._step_idx = 0
        self.decisions: List[ControlDecision] = []

    def _extract_last_message_text(self, state: Dict[str, Any]) -> str:
        msgs = state.get("messages", [])
        if not msgs:
            return ""
        last = msgs[-1]
        if isinstance(last, dict):
            return str(last.get("content", ""))
        return str(getattr(last, "content", ""))

    def after_model(self, state: Dict[str, Any], runtime: Any = None) -> Optional[Any]:
        """Observe model turn, bill own-cache LCP tokens, and emit HALT / REDIRECT / CONTINUE."""
        self._step_idx += 1
        draft = self._extract_last_message_text(state)
        all_text = " ".join(
            str(m.get("content", "") if isinstance(m, dict) else getattr(m, "content", ""))
            for m in state.get("messages", [])
        )
        prompt_toks = self.controller.meter.tokenize_approx(all_text)
        out_toks = max(len(draft.split()), 1)
        u_tok, c_tok, usd = self.controller.meter.record_turn(prompt_toks, out_toks)

        step = AgentStep(
            task_id=self.task_id,
            workflow=self.workflow,
            goal=self.goal,
            step_idx=self._step_idx,
            max_steps=self.max_steps,
            action=ActionRecord(tool_name="model_turn", args_text=draft[:256]),
            observation=ObsRecord(text=draft[:512], is_error=False),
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
        decision = self.controller.observe_step(step)
        self.decisions.append(decision)

        if decision.action == ControlAction.HALT:
            final_msg = {"role": "assistant", "content": decision.commit_artifact or draft}
            if HAS_LANGGRAPH and Command is not None:
                return Command(goto=END, update={"messages": [final_msg]})
            return {"halt": True, "messages": [final_msg]}

        if decision.action == ControlAction.REDIRECT and decision.redirect_message:
            return {"messages": [{"role": "user", "content": decision.redirect_message}]}

        return None
