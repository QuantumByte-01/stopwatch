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
- **Pretrained Universal 4-Head GRU (`stopwatch_universal_v1.pt`, bundled):** 252K-parameter 2-layer GRU (`0.49 ms/step` CPU) trained with Within-Task Bradley-Terry deconfounding across multi-domain workflows, paired with the **Bayes-Optimal Cost-to-Harm Stopping Index** $S^\star(h_t) = \widehat{p}_{\text{waste}} \cdot \log(1 + \widehat{C}_{\text{rem}} / (\widehat{p}_{\text{harm}} + \gamma))$ and **Per-Workflow Clopper-Pearson UCB** calibration.
- **Hardware-Honest Monitor Ladder:**
  - **Tier 0 (`<0.5 ms` CPU):** 17 black-box behavioral scalars + structural milestones (`TestPass-Quiescent`, `Exact-Stable`) + spectral lag-$k$ livelock detection.
  - **Tier A-Pretrained (`0.49 ms` CPU):** Drop-in `checkpoint_path="pretrained"` loading the bundled universal 4-head GRU over frozen `all-MiniLM-L6-v2` (with automatic hash fallback in minimal environments).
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

### 1. Drop-In Pretrained Universal Controller (`mini-SWE-agent` / `step()` agents)
```python
import stopwatch_control as sw

wrapped = sw.wrap(
    agent,
    budget_eps=0.03,
    price_vector="claude-sonnet-4.6",
    checkpoint_path="pretrained",   # uses bundled stopwatch_universal_v1.pt (0.49 ms/step CPU)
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

### 4. Claude Code, Codex CLI Hooks & Offline Train/Eval CLI
```bash
stopwatch install-hooks --target claude-code --db stopwatch_hooks.db
stopwatch install-hooks --target codex --db stopwatch_hooks.db
stopwatch eval --traces my_traces.jsonl --budget-eps 0.03 --checkpoint pretrained
stopwatch train --traces my_traces.jsonl --out custom_monitor.pt --epochs 10
```

---

## Verified Benchmark Highlights (4,895 Real Agent Trajectories + Live Online LLM)

### 12-Method Multi-Domain SOTA Comparison (`2,694` Trajectories, 4 Workflows, $\varepsilon = 0.03$)

| Method | Pareto AURSC (0–5%) | Prefix-Cached USD Save | Token Save | Acc Δ (pp) | False-Kill % | Strictly $\le 3\%$? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`STOPWATCH` Pretrained Universal (`0.49 ms/step`)** | **61.8% (#1)** | **66.83%** | **73.65%** | **-1.81** | **2.54%** | **PASS** |
| `EET_MilestoneConf` (Apr 2026) | 57.9% | 69.88% | 75.68% | -2.90 | 3.62% | PASS |
| `LASE_PeerConf` (ICML/NeurIPS 2026) | 57.6% | 69.78% | 75.50% | -2.90 | 3.62% | PASS |
| `SHP_EmbedDist` (Jun 2026) | 54.1% | 69.64% | 76.03% | -2.72 | 3.62% | PASS |
| `AgentStop_XGB` (ACM CAIS 2026) | 42.7% | 65.25% | 71.35% | -3.62 | 4.35% | **FAIL** |
| `StopLoss_FailOnly` (Oct 2026) | 42.3% | 12.66% | 15.02% | -1.27 | 1.63% | PASS |

### Generalization & Live Closed-Loop Highlights
- **Leave-One-Domain-Out (Zero Human Labels, 33-Run Semantic Shadow Warm-Up):** All 4 unseen domains stayed strictly $\le 1.54\text{pp}$ accuracy loss (`27.5%`–`68.2%` USD saved; `+0.18pp` gain on unseen Debate QA).
- **Live Closed-Loop Online LLM (`Ollama qwen3:0.6b` — unseen model scale):** **75.10% token savings**, **58.91% prefix-cached USD savings**, **67.69% faster wall-clock time**, and **`+6.25pp` higher live accuracy** (`0` false kills).
- **Real GitHub SWE-Agent (`R2E-Gym`, 2,200 traces + 600 unseen long-horizon 15–50 step traces):** `#1` Within-Issue AUROC (`0.7146`) and `#1` matched USD savings at strict 2% false-kill (`8.75%` general / `7.82%` long-horizon 15–50 steps vs. `5.12%` StopLoss / `1.57%` Fixed Cut).
- **Long-Horizon 12-Step Multi-Hop RAG (`hotpotqa_t12`):** **81.68% USD saved**, **89.00% tokens saved**, **`+2.00pp` accuracy gain** (`5.00%` self-corruption rescues).

---

## Interactive Architecture & Walkthrough Docs

Open `docs/index.html` and `docs/walkthrough.html` (or serve via `python -m http.server 8792 --directory docs`) to explore the interactive 3D Three.js trajectory topology, clickable 2D architecture blueprint, and step-by-step walkthrough simulator.

## Running Tests

```bash
pytest
```

## License

MIT License — see [LICENSE](LICENSE).
