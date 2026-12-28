# STOPWATCH

**Risk-controlled supervision plugin for coding and research LLM agents.**

STOPWATCH helps AI agents recognize when they are done. Analyze agent execution traces, detect wasted computation, recover earlier verified artifacts, and reduce unnecessary model calls—defaulting safely to **shadow mode** until certified.

---

## Key Capabilities

- **Prefix-Cache-Safe 3-Action Control Plane:**
  - `CONTINUE` — zero prompt mutation while the agent makes progress.
  - `HALT(σ*)` — commits the highest-value **eligible non-empty** intermediate checkpoint (`GIT_INDEX_FILE` non-mutating snapshots in coding; immutable drafts in RAG), gated identically against predicted harm warnings with no unverified bypass.
  - `REDIRECT_≤1` — breaks semantic livelocks at most once per episode using a deterministic template nudge (zero LLM-judge calls) gated by the **Prefix-Cache Break-Even Inequality** (`Append-Only Tail Redirect` vs. `Cached-Base [SYS+GOAL] Overlay Soft-Restart`).
- **Anti-Leakage & Safety Guarantees (v0.3.1):**
  - Strictly separates **observable execution inputs** from **sealed benchmark grades** (`c_t` / `passed` never enter `StatusVector` or policy decisions).
  - Never uses future trajectory length `len(steps)` as `max_steps` (only pre-declared caps or unknown `0`).
  - Preserves measured `tok_in` / `cached_tok_in` / `tok_out` token usage verbatim.
  - Resets recurrent hidden state strictly per `episode_id`, binds stored certificates to full policy signatures (`v0.3.1`, `eps`, `alpha`, `redirect`, `artifact_mode`, `checkpoint`), protects constant training columns from z-score blow-up, and includes pre-edit empty-draft training coverage.
- **Pretrained Universal 4-Head GRU (`stopwatch_universal_v1.pt`, bundled):** 252K-parameter 2-layer GRU trained with Within-Task Bradley-Terry ranking loss across multi-domain agent workflows, paired with the **Cost-to-Harm Stopping Heuristic** $S(h_t) = \widehat{p}_{\text{waste}} \cdot \log(1 + \widehat{C}_{\text{rem}} / (\widehat{p}_{\text{harm}} + \gamma))$ and **Clopper-Pearson UCB** calibration.
- **Hardware-Honest Monitor Ladder:**
  - **Tier 0 (`<0.5 ms` CPU):** 17 black-box behavioral scalars + structural milestones (`TestPass-Quiescent`, `Exact-Stable`) + spectral lag-$k$ livelock detection.
  - **Tier A-Pretrained (`0.49 ms` CPU):** Drop-in `checkpoint_path="pretrained"` loading the bundled universal 4-head GRU over frozen `all-MiniLM-L6-v2` (with automatic hash fallback in minimal environments).
- **V5 Fixed-Bet Selective Auditing & Active Counterfactual Acquisition:**
  - **Outcome-conditioned selective auditing** (when an exact trusted grader confirms $Y^\pi = 1 \implies Z \equiv 0$, concentrating reference continuation audits on failed runs).
  - **Concave fixed-bet allocator** $g(p) = \log(1 + \lambda\varepsilon) + qp\log(1 - a/p)$ + propensity-invariant Lorden/Page e-detector shift alarm.
  - **1-step Bernoulli `EVSI / Dollar`** active acquisition with positive exploration floor.

---

## Quickstart (Zero API Key)

```bash
git clone https://github.com/QuantumByte-01/stopwatch.git
cd stopwatch
pip install -e ".[neural,dev]"
stopwatch info
stopwatch analyze --demo           # Instant offline trace profiler on 3 bundled demo episodes
python benchmarks/reproduce_demo.py  # Exercises v0.4 -> v1.0 modules end-to-end
```

---

## v1.0 Architecture Stages

| Stage | Module | What It Does |
| :--- | :--- | :--- |
| **v0.3.1** | `controller.py`, `data.py`, `certification.py`, `universal_monitor.py` | Anti-leakage baseline, policy-bound certificates, non-empty artifact gate, Cost-to-Harm stopping heuristic (`stopwatch_universal_v1.pt`). |
| **v0.4** | `candidate_memory.py` | `NeuralCandidateMemory`: causal GRU + cross-attention over observable `CandidateSlot` history for retroactive historical checkpoint selection. |
| **v0.5** | `masked_forecast.py` | `MultiHorizonComputeForecaster`: decomposes future value $C - A = (B - A) + (C - B)$ via `direct_ac`, `joint_abc`, and factorized `auxiliary_abc` + stop-gradient latent forecasting. |
| **v0.6** | `verification_gnn.py` | `CandidateTestBipartiteGNN`: 2-layer Candidate×Test bipartite GNN + exact Bayesian Value of Information (`compute_test_voi`) driving `ControlAction.VERIFY`. |
| **v0.7–v0.8** | `rl_policy.py` | `OfflineIQLController`: 5-action (`CONTINUE`, `VERIFY`, `COMMIT`, `REDIRECT`, `RESTART`) Implicit Q-Learning + AWR policy extraction (shadow-safe by default). |
| **v0.9–v1.0** | `profiler.py`, `importers/termination_lag.py` | Zero-risk offline trace profiler (`stopwatch analyze`) and leak-free `musacim/termination-lag-trajectories` importer with strict issue-grouped splits. |

See [MODEL_CARD.md](MODEL_CARD.md), [CITATION.cff](CITATION.cff), and [CONTRIBUTING.md](CONTRIBUTING.md).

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

## Preliminary Internal Benchmark Results (Pending Public Reproduction)

> **Transparency Note:** The figures below are preliminary internal evaluation results collected in our separate research workspace using local JSONL traces and `R2E-Gym` parquet shards. Because the raw experiment traces, split manifests, and full baseline reproduction scripts are not yet bundled in this public SDK repository, treat these numbers as preliminary pending an independent public reproduction release (planned next on `musacim/termination-lag-trajectories`).
> Note also the distinction between **net accuracy delta** ($\text{rescues} - \text{harms}$) and **paired harm / false-kill rate** (fraction of tasks where native solved and controlled failed).

### Multi-Domain Comparison (`2,694` internal trajectories, 4 workflows, target $\varepsilon = 0.03$)

| Method | Pareto AURSC (0–5%) | Prefix-Cached USD Save | Token Save | Net Acc Δ (pp) | False-Kill % (1→0) | Net Loss $\le 3\%$? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `STOPWATCH` Pretrained GRU (pre-remediation internal) | 61.8% | 66.83% | 73.65% | -1.81 | 2.54% | Yes |
| `EET_MilestoneConf` (adaptation) | 57.9% | 69.88% | 75.68% | -2.90 | 3.62% | Yes (FK > 3%) |
| `LASE_PeerConf` (adaptation) | 57.6% | 69.78% | 75.50% | -2.90 | 3.62% | Yes (FK > 3%) |
| `SHP_EmbedDist` (adaptation) | 54.1% | 69.64% | 76.03% | -2.72 | 3.62% | Yes (FK > 3%) |
| `AgentStop_XGB` (adaptation) | 42.7% | 65.25% | 71.35% | -3.62 | 4.35% | No |
| `StopLoss_FailOnly` (adaptation) | 42.3% | 12.66% | 15.02% | -1.27 | 1.63% | Yes |

### Additional Internal Pilots
- **Live local `Ollama qwen3:0.6b` (16 tasks, Math + Python Code Repair):** `75.10%` token savings, `58.91%` simulated prefix-cached USD savings, `67.69%` wall-clock reduction, `+6.25pp` accuracy delta (`0` false kills on this small pilot).
- **Real GitHub SWE-Agent (`R2E-Gym`, 2,200 + 600 unseen 15–50 step traces):** `0.7146` within-issue AUROC; `8.75%` general / `7.82%` long-horizon matched USD savings at 2% false-kill rate.
- **Note on sample sizes for formal guarantees:** For a single frozen policy on i.i.d. tasks with 0 observed harms, the exact one-sided 95% binomial upper risk bound is $1 - 0.05^{1/n}$ (`8.68%` at $n=33$, `2.98%` at $n=99$). A 33-run shadow warm-up provides heuristic calibration, not a 95%-confidence 3% bound.

---

## Interactive Architecture & Walkthrough Docs

Open `docs/index.html` and `docs/walkthrough.html` (or serve via `python -m http.server 8792 --directory docs`) to explore the interactive 3D Three.js trajectory topology, clickable 2D architecture blueprint, and step-by-step walkthrough simulator.

## Running Tests

Runs all 33 tests (18 core SDK + 10 independent audit regressions + 5 v0.4–v1.0 neural stage tests):
```bash
pytest
```

## License

MIT License — see [LICENSE](LICENSE).
