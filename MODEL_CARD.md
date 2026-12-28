# Model Card — `stopwatch_universal_v1.pt`

## Overview
- **Architecture:** `GRU_4Head_BT_CostHarm_v031` (`252,292` trainable parameters, 2-layer causal GRU, hidden dim `128`).
- **Inputs:** 384-d step embeddings (frozen `all-MiniLM-L6-v2` when available, deterministic hash fallback in minimal CPU installs) + 32 bounded observable behavioral scalars (`std < 1e-2` protected, z-scores clipped to `[-10, 10]`).
- **Outputs:** Four heads predicting `p_waste`, `p_harm`, remaining cost `log1p(C_rem * 1000)`, and step checkpoint score `p_ckpt`.
- **Decision Rule:** Cost-to-Harm Stopping Heuristic `p_waste * log(1 + C_rem / (p_harm + gamma))` gated by non-empty artifact eligibility and no unverified harm bypass.

## Training Data Summary
- Multi-domain local traces across MBPP code repair, HotpotQA multi-hop RAG, HotpotQA debate, and GSM8K debate, plus 450 synthetic read-only pre-edit empty-draft episodes so `has_draft` (`feat[3]`) has healthy variance (`std = 0.270`) and the controller does not halt before code is written.
- **Anti-Leakage:** No future trajectory length `len(steps)` and no sealed benchmark grades in observable features.

## Intended Use & Limitations
- **Intended Use:** Shadow-mode profiling, offline replay evaluation, and certified research prototyping with human-verified risk budgets.
- **Limitations:** Not a replacement for independent test suites or formal safety certification. A 33-run shadow warm-up provides heuristic calibration, not a 95%-confidence 3% bound (with 0 harms, a 95% exact binomial upper bound below 3% requires `n >= 99` independent i.i.d. issues).
- **Public Reproduction Status:** Preliminary internal metrics pending public reproduction on `musacim/termination-lag-trajectories`.
