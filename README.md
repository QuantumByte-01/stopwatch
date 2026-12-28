# STOPWATCH

**Risk-controlled supervision plugin for coding and research LLM agents.**

`stopwatch-control` wraps frozen LLM agents (**Claude Code**, **Codex CLI**, **LangGraph v1+**, **OpenAI Agents SDK**, and **mini-SWE-agent**-style loops) to detect post-solution lag and semantic livelocks, execute prefix-cache-safe interventions (`CONTINUE`, best-checkpoint `HALT(σ*)`, and at-most-once `REDIRECT_≤1`), and certify accuracy preservation under a user-defined harm budget $\varepsilon$.

---

## Key Capabilities

- **Prefix-Cache-Safe 3-Action Control Plane:**
  - `CONTINUE` — zero prompt mutation while the agent makes progress.
  - `HALT(σ*)` — commits the highest-value verified intermediate checkpoint (`GIT_INDEX_FILE` non-mutating snapshots in coding; immutable drafts in RAG), preventing late patch self-corruption.
  - `REDIRECT_≤1` — breaks semantic livelocks at most once per episode using a deterministic template nudge (zero LLM-judge calls) gated by the **Prefix-Cache Break-Even Inequality** (`Append-Only Tail Redirect` vs. `Cached-Base [SYS+GOAL] Overlay Soft-Restart`).
- **Client-Side 16-Token Block `OwnCacheTokenMeter`:** Accurate three-stream prompt-cache billing ($\text{Cost} = wU + cC + pO$) immune to self-hosted engines reporting `cached_tokens = 0`.
- **Hardware-Honest Monitor Ladder:**
  - **Tier 0 (`<0.5 ms` CPU):** 17 black-box behavioral scalars + structural milestones (`TestPass-Quiescent`, `Exact-Stable`) + spectral lag-$k$ livelock detection.
  - **Tier A-GPU / Tier A-CPU:** Frozen `ModernBERT-base` / `all-MiniLM-L6-v2` embeddings + lightweight trainable GRU with 4-cell joint outcome heads `(preserved_success, recovery, harm, unresolved_failure)` and Within-Task Bradley-Terry ranking loss (ONNX exportable).
- **V5 Fixed-Bet Selective Auditing & Active Counterfactual Acquisition:**
  - **Outcome-conditioned selective auditing** (when an exact trusted grader confirms $Y^\pi = 1 \implies Z \equiv 0$, concentrating reference continuation audits on failed runs).
  - **Concave fixed-bet allocator** $g(p) = \log(1 + \lambda\varepsilon) + qp\log(1 - a/p)$ + propensity-invariant Lorden/Page e-detector shift alarm.
  - **1-step Bernoulli `EVSI / Dollar`** active acquisition with positive exploration floor.

---

## Installation

```bash
git clone https://github.com/QuantumByte-01/stopwatch.git
cd stopwatch
pip install -e .
stopwatch info
```

Optional extras:
```bash
pip install -e ".[neural]"     # PyTorch + HuggingFace encoder/GRU training & ONNX export
pip install -e ".[langgraph]"  # LangChain v1.0+ / LangGraph v1.0+ AgentMiddleware
pip install -e ".[dev]"        # pytest test suite
```

---

## Quickstart

### 1. Coding Loops (`mini-SWE-agent` / `step()` agents)
```python
import stopwatch_control as sw

wrapped = sw.wrap(
    agent,
    budget_eps=0.03,
    price_vector="claude-sonnet-4.6",
    store="stopwatch.db",
)
result = wrapped.run_episode(task_id="issue_42", goal="Fix token expiry bug", max_steps=30)
```

### 2. LangChain v1.0+ / LangGraph v1.0+
```python
import stopwatch_control as sw
from stopwatch_control.adapters.langgraph_adapter import StopwatchLangGraphMiddleware

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", store="stopwatch.db")
mw = StopwatchLangGraphMiddleware(ctrl, task_id="rag_1", goal="Synthesize citations")
# Pass [mw] into langchain.agents.create_agent(..., middleware=[mw])
```

### 3. OpenAI Agents SDK
```python
import stopwatch_control as sw
from stopwatch_control.adapters.openai_agents_adapter import StopwatchOpenAIRunHooks

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer")
hooks = StopwatchOpenAIRunHooks(ctrl, task_id="oai_1", goal="Multi-hop query")
# Pass hooks=hooks into Runner.run(...)
```

### 4. Claude Code & Codex CLI Native Hooks
```bash
stopwatch install-hooks --target claude-code --db stopwatch_hooks.db
stopwatch install-hooks --target codex --db stopwatch_hooks.db
```

---

## Interactive Architecture & Walkthrough Docs

Open `docs/index.html` and `docs/walkthrough.html` (or serve via `python -m http.server 8792 --directory docs`) to explore the interactive 3D Three.js trajectory topology, clickable 2D architecture blueprint, and step-by-step walkthrough simulator.

## Running Tests

```bash
pytest
```

## License

MIT License — see [LICENSE](LICENSE).
