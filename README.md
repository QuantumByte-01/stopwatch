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

## Verified Official SWE-bench & Live Behavioral Results

> **Transparency Note:** Raw downloaded benchmark corpora (`musacim/termination-lag-trajectories`, `R2E-Gym`) and local research scripts remain outside this clean SDK repository. All figures below use strictly causal features (zero future trajectory length, zero sealed benchmark grades in features), issue-grouped splits, and separate **net accuracy delta** ($\text{rescues} - \text{harms}$) from **paired harm rate** ($1 \to 0$) with exact one-sided 95% Clopper-Pearson upper bounds.

### 1. Official 2,400-Run SWE-bench Study (`musacim/termination-lag-trajectories`, Held-Out Test `n=320`)

Primary in-distribution study across 4 OpenHands splits (`1,600` runs, `800` unique issues, strict `instance_id`-grouped `60/20/20` split). Hybrid neural ablation encodes all `6,437` unique candidate patches with cached `all-MiniLM-L6-v2` (384-d) and step logs with strictly train-only `TfidfVectorizer(6000) + TruncatedSVD(64)`:

| Method | Resolve % | Paired Harm % | UCB95 % | Rescue % | Net Acc Δ (pp) | Step Savings % | Est. USD Savings % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Native` | 41.9% | 0.00% | 0.93% | 0.00% | +0.00 | 0.00% | 0.00% |
| **`LightGBM_Stopping` (causal 20-feat)** | **40.9%** | **1.88%** | **3.67%** | **0.94%** | **-0.94** | **18.71%** | **31.97%** |
| `StopLoss_FailureOnly` | 39.7% | 2.19% | 4.07% | 0.00% | -2.19 | 13.99% | 15.45% |
| `Repeated_Passing_Patch` (*k=1*) | 39.4% | 2.81% | 4.86% | 0.31% | -2.50 | 18.09% | 29.63% |
| `NeuralMemory_MiniLM384_Margin_FullRun` (δ=0.20) | 40.3% | 1.88% | 3.67% | 0.31% | -1.56 | 0.00% | 0.00% |
| `NeuralMemory_MiniLM384_Margin_AtStop` (δ=1.01) | 39.7% | 3.12% | 5.24% | 0.94% | -2.19 | 18.71% | 31.97% |
| `NeuralMemory_MiniLM384_RawArgmax_AtStop` | 37.8% | 4.69% | 7.13% | 0.62% | -4.06 | 18.71% | 31.97% |
| `NeuralMemory_Hash128_RawArgmax_AtStop` | 37.8% | 5.31% | 7.86% | 1.25% | -4.06 | 18.71% | 31.97% |
| `PureNeural_Stopper_MiniLM384` (no LightGBM) | 38.8% | 3.44% | 5.63% | 0.31% | -3.12 | 18.84% | 26.36% |
| *`Hindsight_Oracle`* | *45.3%* | *0.00%* | *0.93%* | *3.44%* | *+3.44* | *21.36%* | *29.35%* |

- **Zero-shot cross-model transfer** (trained strictly on `qwen3coder_verified`): `seedoss_pro300` (SWE-bench Pro) saved **`24.0%` est. USD at `1.00%` paired harm**; uncalibrated `laguna_multilingual` (`8.00%` harm) and `mini-SWE-agent` (`7.20%` harm) confirm target-workflow shadow recalibration (`StagedCertifier`) is required before live deployment.
- **Note on neural vs. tabular:** Margin gating cuts `MiniLM-384` `NeuralCandidateMemory` harm substantially (`4.38% → 1.88%` FullRun; `4.69% → 3.12%` AtStop), while `LightGBM_Stopping` leads end-to-end at `960` training runs.

### 2. Live Closed-Loop Behavioral Study (`Ollama qwen2.5-coder:1.5b`, 36 Episodes)

Executed end-to-end with real Ollama inference (`22.02 tok/s`), isolated Python subprocess test execution, sealed hidden grading tests, and production `StopwatchController` + `CandidateTestBipartiteGNN`:
- **Overall:** Native `9/18 (50.0%)` → STOPWATCH **`11/18 (61.1%)`** (**`+11.11 pp`**, `2` rescues, `0` paired harms), **`39.72%` token savings** (`42,211 → 25,444`), **`31.64%` est. prefix-cached USD savings**, **`33.98%` wall-clock savings**; triggered `10` `HALT`, `8` `REDIRECT`, and `1` `VERIFY` live.

| Suite | Tasks | Native Pass | SW Pass | Harms | Rescues | Halts | Redirects | Verifies | Tok Save % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `A_termination_lag` | 4 | 4 | 4 | 0 | 0 | 4 | 0 | 0 | 84.1% |
| `B_livelock_redirect` | 4 | 1 | 1 | 0 | 0 | 1 | 3 | 0 | 20.9% |
| `C_live_verify_voi` | 4 | 2 | 2 | 0 | 0 | 3 | 1 | 1 | 52.3% |
| `D_self_corruption` | 3 | 0 | 1 | 0 | 1 | 0 | 3 | 0 | -13.6% |
| `E_flaky_timeout` | 3 | 2 | 3 | 0 | 1 | 2 | 1 | 0 | 11.3% |

### 3. Additional Internal Pilots & Sample-Size Note
- **Earlier multi-domain internal traces (`2,694` trajectories, 4 workflows, $\varepsilon = 0.03$, pre-remediation):** `66.83%` est. USD savings, `73.65%` token savings, `-1.81 pp` net delta, `2.54%` false-kill rate.
- **Earlier live `Ollama qwen3:0.6b` pilot (16 tasks):** `75.10%` token savings, `58.91%` est. USD savings, `67.69%` wall-clock reduction, `+6.25 pp` accuracy delta (`0` false kills).
- **Real GitHub SWE-Agent (`R2E-Gym`, 2,200 + 600 unseen 15–50 step traces):** `0.7146` within-issue AUROC; `8.75%` general / `7.82%` long-horizon matched USD savings at 2% false-kill rate.
- **Note on sample sizes for formal guarantees:** For a single frozen policy on i.i.d. tasks with 0 observed harms, the exact one-sided 95% binomial upper risk bound is $1 - 0.05^{1/n}$ (`8.68%` at $n=33$, `2.98%` at $n=99$). A 33-run shadow warm-up provides heuristic calibration, not a 95%-confidence 3% bound.

---

## Interactive Architecture & Walkthrough Docs

Open `docs/index.html` and `docs/walkthrough.html` (or serve via `python -m http.server 8792 --directory docs`) to explore the interactive 3D Three.js trajectory topology, clickable 2D architecture blueprint, and step-by-step walkthrough simulator.

## Running Tests

Runs all 44 tests (18 core SDK + 10 independent audit regressions + 6 v0.4–v1.0 neural stage/importer tests + 10 behavioral stress tests covering flaky tests, period-2/3 zombie oscillations, delayed breakthroughs, late self-corruption recovery, timeouts/malformed outputs, context compaction, end-to-end `VERIFY`, neural checkpoint scoring, and shift-alarm gating):
```bash
pytest
```

## License

MIT License — see [LICENSE](LICENSE).
