// STOPWATCH 2.0 — 2D Architecture Inspector & SDK Code Tabs

const NODE_SPECS = {
  host: {
    badge: "LAYER 1 · HOST RUNTIME",
    title: "Frozen Host Agent",
    desc: "STOPWATCH operates entirely outside the LLM weights. It wraps closed-API agents and open-weight loops without requiring white-box logprobs or internal activations.",
    specs: [
      "<strong>Zero weight access:</strong> Works with Claude 5.x, GPT-6.x, Qwen3-Coder, or custom loops.",
      "<strong>Native hooks:</strong> LangGraph <code>AgentMiddleware</code>, OpenAI Agents <code>RunHooks</code>, Claude Code &amp; Codex CLI hooks.",
      "<strong>Safe default:</strong> Starts in Stage A shadow mode (0% accuracy risk pre-certification).",
    ],
    code: 'wrapped = sw.wrap(agent, budget_eps=0.03, store="stopwatch.db")',
  },
  meter: {
    badge: "LAYER 2 · TELEMETRY & SNAPSHOTS",
    title: "AgentStep Normalizer & OwnCacheTokenMeter",
    desc: "Normalizes heterogeneous tool calls into AgentStep events, computes client-side 16-token block LCP cache hits (immune to vLLM cached_tokens=0), and snapshots artifacts via non-mutating GIT_INDEX_FILE.",
    specs: [
      "<strong>Three-stream billing:</strong> Cost = w·U + c·C + p·O across cached reads (0.05×–0.10×) &amp; writes (1.25×).",
      "<strong>Checkpoint ring buffer:</strong> Ranks verified passing diffs above late unverified edits (prevents 1%–8% self-corruption).",
      "<strong>Stage A hashing:</strong> O(1) SHA-256 concordance auto-labels identical terminal artifacts as Z=0.",
    ],
    code: 'u_tok, c_tok, usd = meter.record_turn(prompt_toks, out_toks)',
  },
  monitor: {
    badge: "LAYER 3 · PERCEPTION LADDER",
    title: "Hardware-Honest Monitor Ladder",
    desc: "Predicts 4-cell joint outcomes (preserved success, recovery, harm, unresolved failure), counterfactual advantage, remaining cost, and uncertainty—trained with Within-Task Bradley-Terry deconfounding.",
    specs: [
      "<strong>Tier 0 (&lt;0.5 ms CPU):</strong> 17 black-box scalars + structural milestones (TestPass-Quiescent, Exact-Stable).",
      "<strong>Tier A-GPU (~6 ms GPU):</strong> ModernBERT-base (149M) + lag-k spectral livelock matrix + 2-layer GRU.",
      "<strong>Tier A-CPU (~20 ms ONNX INT8):</strong> Distilled MiniLM-L6 (22M) meeting ≤50 ms p95 on laptop CPUs.",
    ],
    code: 'ctrl = sw.wrap(agent, checkpoint_path="checkpoints/stopwatch_student.pt")',
  },
  controller: {
    badge: "LAYER 4 · 3-ACTION CONTROL PLANE",
    title: "Prefix-Cache-Safe 3-Action Controller",
    desc: "Pure deterministic function shared across live serving and offline replay. Enforces at-most-once REDIRECT_≤1 and gates prompt mutations via the Prefix-Cache Break-Even Inequality.",
    specs: [
      "<strong>HALT(&sigma;*):</strong> Commits highest-value recorded checkpoint; cuts widest-context tail turns.",
      "<strong>Append-Only Tail Redirect:</strong> Default ~120-tok structured nudge preserving 100% of KV prefix cache.",
      "<strong>Cached-Base Overlay Restart:</strong> Rewinds to cached [SYS+GOAL] + diff axiom only when remaining steps amortize rebuild.",
    ],
    code: 'mode = meter.choose_redirect_mode(delta_l_rem, l_suffix, l_summary, rem_turns)',
  },
  certifier: {
    badge: "LAYER 5 · V5 STATISTICAL ENGINE",
    title: "Fixed-Bet Selective Auditor & e-Detector",
    desc: "Freezes the betting mixture within each epoch, concentrates reference continuation audits on failed controlled outputs (when exact grading is available), and guards against drift with a propensity-invariant Lorden/Page e-detector.",
    specs: [
      "<strong>Outcome-conditioned shortcut:</strong> Exact trusted grader Y_ctrl=1 ⇒ Z=0 with zero reference continuation (9× lower audit variance).",
      "<strong>Concave fixed-bet allocator:</strong> Solves g(p) = log(1+λε) + q·p·log(1-a/p) under strict budget constraints.",
      "<strong>Propensity-invariant alarm:</strong> 0.2% false alarms under aggressive propensity-only shifts (0.25 → 0.60 → 0.20).",
    ],
    code: 'p_opt, growth = sw.solve_fixed_bet_concave_allocation(w, c, q, B, lam, eps)',
  },
};

const SDK_SNIPPETS = {
  swe: `import stopwatch_control as sw

wrapped = sw.wrap(
    agent,
    budget_eps=0.03,
    price_vector="claude-sonnet-4.6",
    store="stopwatch.db",
    checkpoint_path="experiment/results/checkpoints/stopwatch_student.pt",
)
result = wrapped.run_episode(task_id="issue_42", goal="Fix token expiry bug", max_steps=30)`,

  langgraph: `import stopwatch_control as sw
from stopwatch_control.adapters.langgraph_adapter import StopwatchLangGraphMiddleware

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer", store="stopwatch.db")
mw = StopwatchLangGraphMiddleware(ctrl, task_id="rag_1", goal="Synthesize citations")

# Pass directly into LangChain v1.0+ / LangGraph v1.0+ create_agent:
# agent = create_agent(model, tools, middleware=[mw], checkpointer=checkpointer)`,

  openai: `import stopwatch_control as sw
from stopwatch_control.adapters.openai_agents_adapter import StopwatchOpenAIRunHooks

ctrl = sw.wrap(budget_eps=0.03, artifact_mode="rag_answer")
hooks = StopwatchOpenAIRunHooks(ctrl, task_id="oai_1", goal="Multi-hop query")

# Pass directly into OpenAI Agents SDK Runner:
# result = await Runner.run(agent, input=prompt, hooks=hooks)`,

  cli: `# Install editable package and inspect capabilities
pip install -e . --no-build-isolation --no-deps
stopwatch info

# Generate ready-to-paste hook configs for Claude Code or Codex CLI
stopwatch install-hooks --target claude-code --db stopwatch_hooks.db
stopwatch install-hooks --target codex --db stopwatch_hooks.db`,
};

// Wire 2D architecture clicks
const archNodes = document.querySelectorAll(".arch-node");
archNodes.forEach((node) => {
  node.addEventListener("click", () => {
    archNodes.forEach((n) => n.classList.remove("selected"));
    node.classList.add("selected");
    const spec = NODE_SPECS[node.dataset.node];
    if (!spec) return;
    document.getElementById("insp-badge").textContent = spec.badge;
    document.getElementById("insp-title").textContent = spec.title;
    document.getElementById("insp-desc").textContent = spec.desc;
    document.getElementById("insp-specs").innerHTML = spec.specs.map((s) => `<li>${s}</li>`).join("");
    document.getElementById("insp-code").textContent = spec.code;
  });
});

// Wire SDK code tabs
const sdkCodeEl = document.getElementById("sdk-code");
const sdkBtns = document.querySelectorAll("#sdk-tabs .pill-btn");
function setSdkTab(key) {
  sdkBtns.forEach((b) => b.classList.toggle("active", b.dataset.sdk === key));
  if (sdkCodeEl) sdkCodeEl.textContent = SDK_SNIPPETS[key] || "";
}
sdkBtns.forEach((b) => b.addEventListener("click", () => setSdkTab(b.dataset.sdk)));
setSdkTab("swe");

const copyBtn = document.getElementById("copy-code");
if (copyBtn) {
  copyBtn.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(sdkCodeEl.textContent);
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = "Copy snippet"; }, 1400);
    } catch {
      copyBtn.textContent = "Select & Ctrl+C";
    }
  });
}
