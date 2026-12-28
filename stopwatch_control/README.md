# `stopwatch-control` — Drop-In Agentic Control Plugin (V5)

Lightweight, model-agnostic control middleware (`CONTINUE` / `HALT(sigma*)` / `REDIRECT_<=1`) with client-side 16-token prefix-cache billing, active counterfactual learning (`EVSI/Dollar`), and fixed-bet outcome-conditioned risk certification.

## Install

```bash
pip install -e . --no-build-isolation --no-deps
stopwatch info
```

## Quickstart Integrations

### 1. Coding Loops (`mini-SWE-agent` / custom `step()` agents)
```python
import stopwatch_control as sw

wrapped = sw.wrap(
    agent,
    budget_eps=0.03,
    price_vector="claude-sonnet-4.6",
    store="stopwatch.db",
    checkpoint_path="checkpoints/stopwatch_student.pt",  # optional neural monitor
)
result = wrapped.run_episode(task_id="issue_42", goal="Fix token expiry bug", max_steps=30)
```

### 2. LangChain v1.0+ / LangGraph v1.0+
```python
import stopwatch_control as sw
from stopwatch_control.adapters.langgraph_adapter import StopwatchLangGraphMiddleware

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", store="stopwatch.db")
mw = StopwatchLangGraphMiddleware(ctrl, task_id="rag_1", goal="...")
# Pass [mw] into langchain.agents.create_agent(..., middleware=[mw])
```

### 3. OpenAI Agents SDK (`openai-agents-python`)
```python
import stopwatch_control as sw
from stopwatch_control.adapters.openai_agents_adapter import StopwatchOpenAIRunHooks

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer")
hooks = StopwatchOpenAIRunHooks(ctrl, task_id="oai_1", goal="...")
# Pass hooks=hooks to Runner.run(...)
```

### 4. Claude Code & Codex CLI Native Hooks
```bash
stopwatch install-hooks --target claude-code --db stopwatch_hooks.db
stopwatch install-hooks --target codex --db stopwatch_hooks.db
```
