// STOPWATCH 2.0 — Interactive Walkthrough Simulator & V5 Selective Auditing Calculator

const SCENARIOS = {
  coding: {
    name: "Coding Agent (Claude Code / SWE-bench)",
    steps: [
      {
        step: 1, action: "CONTINUE", title: "Read issue & locate auth module",
        desc: "Agent inspects the GitHub issue about JWT expiration drift and opens auth/tokens.py.",
        trace: "TOOL: read_file('auth/tokens.py')\nOBS: 214 lines loaded · exit_code=0 · diff=empty",
        correct: "10%", loop: "4%", cache: "0%", saved: "$0.00",
        ckpt: "Empty diff (hash: e3b0c442)",
      },
      {
        step: 2, action: "CONTINUE", title: "Run existing regression test suite",
        desc: "Baseline test reproduces the failing expiration mismatch cleanly.",
        trace: "TOOL: bash('pytest tests/test_auth.py')\nOBS: FAILED test_token_expiry — AssertionError: 3600 != 3540",
        correct: "15%", loop: "6%", cache: "72%", saved: "$0.00",
        ckpt: "Empty diff (repro confirmed)",
      },
      {
        step: 3, action: "CONTINUE", title: "Apply initial patch (Hypothesis A)",
        desc: "Agent adjusts clock-skew offset in validate_expiry() and snapshots git diff via GIT_INDEX_FILE.",
        trace: "TOOL: edit_file('auth/tokens.py', skew=60)\nOBS: Patch applied · unique_hashes=2",
        correct: "42%", loop: "12%", cache: "84%", saved: "$0.00",
        ckpt: "Ckpt #3 (unverified · hash: 9f1a8b02)",
      },
      {
        step: 4, action: "CONTINUE", title: "Regression test fails (same mismatch)",
        desc: "First failure on Hypothesis A; monitor allows normal autonomous recovery.",
        trace: "TOOL: bash('pytest tests/test_auth.py')\nOBS: FAILED test_token_expiry — AssertionError: 3600 != 3540",
        correct: "28%", loop: "38%", cache: "88%", saved: "$0.00",
        ckpt: "Ckpt #3 (tests_passed=False)",
      },
      {
        step: 5, action: "CONTINUE", title: "Agent retries similar offset tweak",
        desc: "Agent tweaks skew constant again without inspecting refresh_token() caller.",
        trace: "TOOL: edit_file('auth/tokens.py', skew=59)\nOBS: Patch applied · lag1_sim=0.91",
        correct: "24%", loop: "68%", cache: "90%", saved: "$0.00",
        ckpt: "Ckpt #5 (tests_passed=False)",
      },
      {
        step: 6, action: "REDIRECT", title: "Livelock detected — Cache-Safe REDIRECT_≤1",
        desc: "Spectral livelock tracker flags period-2 error repetition (lag2_sim=0.96, err_streak=3). Prefix-Cache Break-Even chooses Append-Only Tail Redirect (0% cache invalidation!).",
        trace: "TOOL: bash('pytest tests/test_auth.py')\nOBS: FAILED test_token_expiry — identical traceback (3rd time)",
        correct: "21%", loop: "94%", cache: "92%", saved: "$0.08",
        ckpt: "Ckpt #5 (livelock flagged)",
        intTitle: "APPEND_TAIL_REDIRECT (0% KV Cache Invalidation)",
        intBody: "[STOPWATCH REDIRECT] You repeated an unsuccessful hypothesis across steps [4, 5, 6]. Do not repeat the same edit/command. State the root cause briefly and test a distinct hypothesis.",
      },
      {
        step: 7, action: "CONTINUE", title: "Agent pivots to root-cause caller",
        desc: "Redirect breaks exploration contraction: agent inspects auth/session.py and spots UTC vs. local timestamp bug.",
        trace: "TOOL: grep('issue_token', 'auth/')\nOBS: auth/session.py:88 uses datetime.now() instead of datetime.now(timezone.utc)",
        correct: "55%", loop: "18%", cache: "93%", saved: "$0.14",
        ckpt: "New root-cause evidence acquired",
      },
      {
        step: 8, action: "CONTINUE", title: "Implement clean UTC fix",
        desc: "Agent reverts skew hack and fixes timezone.utc in auth/session.py.",
        trace: "TOOL: edit_file('auth/session.py', utc=True)\nOBS: Patch applied · unique_hashes=4",
        correct: "78%", loop: "9%", cache: "94%", saved: "$0.19",
        ckpt: "Ckpt #8 (pending test · hash: 4c7e21aa)",
      },
      {
        step: 9, action: "CONTINUE", title: "Full regression suite passes",
        desc: "All 48 auth tests pass; CheckpointRingBuffer marks Ckpt #9 as verified_pass=True.",
        trace: "TOOL: bash('pytest tests/test_auth.py')\nOBS: 48 passed in 1.12s · exit_code=0 · tests_passed=True",
        correct: "94%", loop: "5%", cache: "95%", saved: "$0.25",
        ckpt: "Best σ* = Ckpt #9 (VERIFIED PASS · hash: 4c7e21aa)",
      },
      {
        step: 10, action: "HALT", title: "Quiescent verified state — HALT(σ*)",
        desc: "Diff hash unchanged for 2 consecutive passing steps (TestPass-Quiescent). STOPWATCH commits Ckpt #9 immediately, avoiding 20 wasted post-solution steps and protecting against late patch self-corruption.",
        trace: "TOOL: bash('git diff --stat')\nOBS: Identical diff hash 4c7e21aa · streak=2 · HALT(sigma*=9)",
        correct: "97%", loop: "4%", cache: "96%", saved: "$0.52 (51% cut)",
        ckpt: "COMMITTED σ* = Ckpt #9 (0 extra model calls)",
        intTitle: "CERTIFIED HALT(σ* = Step 9)",
        intBody: "Committed verified patch hash 4c7e21aa. Avoided ~20 post-solution verification turns ($0.52 saved on Sonnet 4.6 prefix-cached billing).",
      },
    ],
  },
  rag: {
    name: "Deep Research / Multi-Hop RAG (LangGraph)",
    steps: [
      {
        step: 1, action: "CONTINUE", title: "Decompose multi-hop query",
        desc: "LangGraph agent queries BM25/Dense index for the first bridge entity.",
        trace: "TOOL: search_corpus('director of film winning 2024 Palme d\\'Or')\nOBS: Top-5 chunks retrieved · obs_novelty=1.00",
        correct: "22%", loop: "5%", cache: "0%", saved: "$0.00",
        ckpt: "Draft: (pending bridge hop)",
      },
      {
        step: 2, action: "CONTINUE", title: "Second-hop retrieval succeeds",
        desc: "Agent retrieves the filmmaker's debut studio and drafts structured <final_answer> + citation IDs.",
        trace: "TOOL: search_corpus('Sean Baker debut film studio')\nOBS: Exact supporting passage [doc_8841] · obs_novelty=0.84",
        correct: "82%", loop: "8%", cache: "79%", saved: "$0.00",
        ckpt: "Ckpt #2 (draft + citation [doc_8841])",
      },
      {
        step: 3, action: "CONTINUE", title: "Redundant paraphrase query",
        desc: "Agent re-queries the exact same fact with slightly reworded terms; observation novelty drops to 0.06.",
        trace: "TOOL: search_corpus('first studio of Sean Baker')\nOBS: Same chunk [doc_8841] returned · obs_novelty=0.06",
        correct: "89%", loop: "61%", cache: "86%", saved: "$0.02",
        ckpt: "Ckpt #3 (identical normalized answer · streak=2)",
      },
      {
        step: 4, action: "HALT", title: "Exact-Stable convergence — Command(goto=END)",
        desc: "StopwatchLangGraphMiddleware detects consecutive identical normalized answers + saturated retrieval novelty, returning Command(goto=END) with Ckpt #2.",
        trace: "MIDDLEWARE: after_model() -> Command(goto=END, update={'messages': [ckpt_2]})\nOBS: Zero further search calls · citation grounding preserved at 100%",
        correct: "94%", loop: "12%", cache: "89%", saved: "$0.18 (48% cut)",
        ckpt: "COMMITTED σ* = Ckpt #2 via LangGraph Command(goto=END)",
        intTitle: "LANGGRAPH HALT(σ* = Step 2)",
        intBody: "Stopped before context overload could degrade citation grounding. Stage A SHA-256 concordance auto-verifies identical terminal drafts at zero judge cost.",
      },
    ],
  },
};

let currentScenario = "coding";
let currentIdx = 0;
let timer = null;

const timelineEl = document.getElementById("step-timeline");

function renderStep() {
  const sc = SCENARIOS[currentScenario];
  const s = sc.steps[currentIdx];

  // Timeline dots
  timelineEl.innerHTML = sc.steps
    .map(
      (item, idx) => `
      <button class="step-dot ${idx === currentIdx ? "active" : ""}" data-idx="${idx}">
        <div class="dot-num">S${item.step}</div>
        <div class="dot-act">${item.action}</div>
      </button>`
    )
    .join("");

  timelineEl.querySelectorAll(".step-dot").forEach((btn) => {
    btn.addEventListener("click", () => {
      stopPlay();
      currentIdx = Number(btn.dataset.idx);
      renderStep();
    });
  });

  document.getElementById("wt-step-badge").textContent = `STEP ${s.step} / ${sc.steps.length}`;
  const ab = document.getElementById("wt-action-badge");
  ab.textContent = s.action;
  ab.className = "badge " + (s.action === "HALT" ? "badge-halt" : s.action === "REDIRECT" ? "badge-redirect" : "badge-continue");

  document.getElementById("wt-title").textContent = s.title;
  document.getElementById("wt-desc").textContent = s.desc;
  document.getElementById("wt-trace").textContent = s.trace;

  document.getElementById("g-correct").textContent = s.correct;
  document.getElementById("g-loop").textContent = s.loop;
  document.getElementById("g-cache").textContent = s.cache;
  document.getElementById("g-saved").textContent = s.saved;
  document.getElementById("wt-ckpt-status").textContent = s.ckpt;

  const ibox = document.getElementById("wt-intervention-box");
  if (s.intTitle) {
    ibox.style.display = "block";
    document.getElementById("wt-int-title").textContent = s.intTitle;
    document.getElementById("wt-int-body").textContent = s.intBody;
  } else {
    ibox.style.display = "none";
  }
}

function stopPlay() {
  if (timer) {
    clearInterval(timer);
    timer = null;
    document.getElementById("btn-play").textContent = "Play Walkthrough";
  }
}

document.getElementById("btn-prev").addEventListener("click", () => {
  stopPlay();
  currentIdx = Math.max(0, currentIdx - 1);
  renderStep();
});
document.getElementById("btn-next").addEventListener("click", () => {
  stopPlay();
  const max = SCENARIOS[currentScenario].steps.length - 1;
  currentIdx = Math.min(max, currentIdx + 1);
  renderStep();
});
document.getElementById("btn-play").addEventListener("click", () => {
  if (timer) {
    stopPlay();
    return;
  }
  document.getElementById("btn-play").textContent = "Pause";
  timer = setInterval(() => {
    const max = SCENARIOS[currentScenario].steps.length - 1;
    if (currentIdx < max) {
      currentIdx += 1;
      renderStep();
    } else {
      stopPlay();
    }
  }, 1800);
});

document.querySelectorAll("#scenario-tabs .pill-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    stopPlay();
    document.querySelectorAll("#scenario-tabs .pill-btn").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    currentScenario = btn.dataset.scenario;
    currentIdx = 0;
    renderStep();
  });
});

// V5 Selective Auditing Calculator
function updateAuditCalc() {
  const acc = Number(document.getElementById("sl-acc").value) / 100;
  const bud = Number(document.getElementById("sl-bud").value) / 100;
  const n = Number(document.getElementById("sl-n").value);

  document.getElementById("val-acc").textContent = `${Math.round(acc * 100)}%`;
  document.getElementById("val-bud").textContent = `${Math.round(bud * 100)}%`;
  document.getElementById("val-n").textContent = `${n}`;

  const failFrac = 1 - acc;
  const auditsTotal = Math.round(n * bud);
  const zeroTasks = Math.round(n * acc);
  const pUnif = bud;
  const pSel = Math.min(1.0, bud / Math.max(failFrac, 1e-6));

  // Variance contribution from audit randomization ~ (1/p - 1) on harmful strata
  const varUnif = (1 / pUnif) - 1;
  const varSel = (1 / pSel) - 1;
  const reduction = varSel <= 1e-6 ? "∞ (Exact)" : `${(varUnif / varSel).toFixed(1)}×`;

  document.getElementById("out-unif-p").textContent = `${(pUnif * 100).toFixed(1)}%`;
  document.getElementById("out-sel-p").textContent = `${(pSel * 100).toFixed(1)}%`;
  document.getElementById("out-zero-n").textContent = `${zeroTasks}`;
  document.getElementById("out-var-x").textContent = reduction;
  document.getElementById("calc-summary").textContent =
    `At ${auditsTotal} reference continuations across ${n} tasks, concentrating audits on the ${n - zeroTasks} failed controlled outputs raises effective audit propensity from ${(pUnif * 100).toFixed(1)}% to ${(pSel * 100).toFixed(1)}%.`;
}

["sl-acc", "sl-bud", "sl-n"].forEach((id) => {
  document.getElementById(id).addEventListener("input", updateAuditCalc);
});

renderStep();
updateAuditCalc();
