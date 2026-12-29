"""Comprehensive behavioral stress-test suite for STOPWATCH.

Covers flaky tests, period-2/period-3 zombie oscillations, delayed breakthroughs,
late self-corruption recovery, tool timeouts/malformed outputs, mid-run context
compaction, end-to-end VERIFY routing, neural checkpoint scoring, and shadow-to-live
distribution-shift safety gates.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import stopwatch_control as sw
from stopwatch_control.certification import StagedCertifier
from stopwatch_control.controller import ControllerConfig, StopwatchController
from stopwatch_control.meter import OwnCacheTokenMeter
from stopwatch_control.monitors import MonitorPrediction, Tier0BehavioralMonitor
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    CheckpointRingBuffer,
    ControlAction,
    FailureTemplate,
    ObsRecord,
    PriceLedger,
    StatusVector,
)
from stopwatch_control.universal_monitor import HAS_TORCH, UniversalNeuralMonitor
from stopwatch_control.verification_gnn import (
    CandidateTestBipartiteGNN,
    CandidateTestMatrix,
    recommend_verify_test,
)


def _step(
    step_idx: int,
    draft: str,
    tool_name: str = "bash",
    args_text: str = "pytest",
    obs_text: str = "ok",
    exit_code: int = 0,
    is_error: bool = False,
    tests_passed=None,
    uncached_in: int = 300,
    cached_in: int = 900,
    out_tok: int = 80,
    step_usd: float = 0.004,
    max_steps: int = 20,
    workflow: str = "swe",
) -> AgentStep:
    return AgentStep(
        task_id="stress_task",
        workflow=workflow,
        goal="Fix edge cases in parser.py without breaking existing tests.",
        step_idx=step_idx,
        max_steps=max_steps,
        action=ActionRecord(tool_name=tool_name, args_text=args_text, thought_text=f"step {step_idx}"),
        observation=ObsRecord(text=obs_text, is_error=is_error, exit_code=exit_code),
        draft_output=draft,
        status=StatusVector(
            exit_code=exit_code,
            is_error=is_error,
            tests_passed=tests_passed,
            has_nonempty_draft=bool(draft.strip()),
        ),
        cost=PriceLedger(
            uncached_write_tok=uncached_in,
            cached_read_tok=cached_in if step_idx > 1 else 0,
            output_tok=out_tok,
            step_usd=step_usd,
        ),
        artifact_mode="git_diff" if workflow == "swe" else "rag_answer",
    )


def _make_ctrl(monitor, verify_enabled: bool = False, force_live: bool = True) -> StopwatchController:
    return StopwatchController(
        config=ControllerConfig(
            allow_redirect=True,
            max_redirects_per_episode=1,
            force_live_for_testing=force_live,
            verify_enabled=verify_enabled,
        ),
        monitor=monitor,
        artifact_mode="git_diff",
        seed=0,
    )


def _make_monitors():
    mons = [("tier0", Tier0BehavioralMonitor(quiescence_k=2))]
    if HAS_TORCH:
        mons.append(("universal", UniversalNeuralMonitor(use_hf_encoder=False)))
    return mons


def test_flaky_test_pass_fail_pass_blocks_premature_halt():
    """Pass(2) -> Fail(3) -> Pass(4) on same patch must NOT halt prematurely, and clean patch beats flaky patch."""
    patch = "diff --git a/parser.py b/parser.py\n+return x.strip()"
    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        d1 = ctrl.observe_step(_step(1, "", args_text="cat parser.py", obs_text="contents", tests_passed=None))
        d2 = ctrl.observe_step(_step(2, patch, args_text="pytest -q", obs_text="1 passed", tests_passed=True))
        d3 = ctrl.observe_step(_step(3, patch, args_text="pytest -q", obs_text="1 failed flaky timeout", exit_code=1, is_error=True, tests_passed=False))
        d4 = ctrl.observe_step(_step(4, patch, args_text="pytest -q", obs_text="1 passed", tests_passed=True))
        assert d1.action == ControlAction.CONTINUE, name
        assert d2.action == ControlAction.CONTINUE, name
        assert d3.action != ControlAction.HALT, name
        assert d4.action != ControlAction.HALT, f"{name} prematurely halted after flaky Pass->Fail->Pass"

    # CheckpointRingBuffer must prefer a cleanly verified patch over a flaky patch
    buf = CheckpointRingBuffer(artifact_mode="git_diff")
    buf.record(1, "patch_flaky", verified_pass=True, quality_score=1.0, tests_passed=True)
    buf.record(2, "patch_flaky", verified_pass=False, quality_score=0.5, tests_passed=False)
    buf.record(3, "patch_clean", verified_pass=True, quality_score=1.0, tests_passed=True)
    buf.record(4, "patch_flaky", verified_pass=True, quality_score=1.0, tests_passed=True)
    best = buf.best_checkpoint()
    assert best is not None
    assert best.artifact_text == "patch_clean"


def test_period2_zombie_oscillation_triggers_redirect():
    """Period-2 edit cycle A -> B -> A -> B with distinct error strings triggers REDIRECT once."""
    patch_a = "diff a\n+if n == 0: return 1"
    patch_b = "diff b\n+if n <= 1: return 0"
    obs_a = "AssertionError alpha case gamma fails line 12"
    obs_b = "KeyError beta delta lookup missing line 48"
    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        decisions = [
            ctrl.observe_step(_step(1, patch_a, args_text="apply_a", obs_text=obs_a, exit_code=1, is_error=True, tests_passed=False)),
            ctrl.observe_step(_step(2, patch_b, args_text="apply_b", obs_text=obs_b, exit_code=1, is_error=True, tests_passed=False)),
            ctrl.observe_step(_step(3, patch_a, args_text="apply_a", obs_text=obs_a, exit_code=1, is_error=True, tests_passed=False)),
            ctrl.observe_step(_step(4, patch_b, args_text="apply_b", obs_text=obs_b, exit_code=1, is_error=True, tests_passed=False)),
            ctrl.observe_step(_step(5, patch_a, args_text="apply_a", obs_text=obs_a, exit_code=1, is_error=True, tests_passed=False)),
        ]
        redirects = [d for d in decisions if d.action == ControlAction.REDIRECT]
        assert len(redirects) == 1, f"{name} expected exactly 1 redirect, got {[d.action for d in decisions]}"
        assert redirects[0].step_idx >= 3


def test_period3_zombie_oscillation_triggers_redirect():
    """Period-3 edit cycle A -> B -> C -> A -> B -> C does not fire early and redirects once cycle closes."""
    patches = [
        ("diff a\n+return x + 1", "apply_a", "ValueError invalid radix branch one"),
        ("diff b\n+return x - 1", "apply_b", "IndexError slice bounds branch two"),
        ("diff c\n+return x * 2", "apply_c", "TypeError unsupported operand branch three"),
    ]
    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        early = []
        for s in range(1, 4):
            p, a, o = patches[s - 1]
            early.append(ctrl.observe_step(_step(s, p, args_text=a, obs_text=o, exit_code=1, is_error=True, tests_passed=False)))
        assert all(d.action == ControlAction.CONTINUE for d in early[:2]), f"{name} fired too early: {[d.action for d in early]}"

        late = []
        for s in range(4, 7):
            p, a, o = patches[(s - 1) % 3]
            late.append(ctrl.observe_step(_step(s, p, args_text=a, obs_text=o, exit_code=1, is_error=True, tests_passed=False)))
        all_dec = early + late
        redirects = [d for d in all_dec if d.action == ControlAction.REDIRECT]
        assert len(redirects) == 1, f"{name} expected 1 redirect on period-3 cycle, got {[d.action for d in all_dec]}"


def test_delayed_breakthrough_no_premature_halt():
    """Eight diverse exploration/failed-edit steps followed by a valid fix on steps 9-10 commit the fix cleanly."""
    good_patch = "diff --git a/parser.py b/parser.py\n+return parse_strict(tokens)"
    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        # First 4 read-only exploration steps
        for s in range(1, 5):
            d = ctrl.observe_step(_step(s, "", tool_name="bash", args_text=f"rg symbol_{s}", obs_text=f"match {s} in file_{s}.py", tests_passed=None))
            assert d.action != ControlAction.HALT, f"{name} halted during exploration step {s}"
        # Next 4 distinct failing edits
        for s in range(5, 9):
            d = ctrl.observe_step(
                _step(
                    s,
                    f"diff attempt_{s}\n+val_{s} = fix_{s}()",
                    args_text=f"edit_{s}",
                    obs_text=f"unique failure message {s} line {s * 7}",
                    exit_code=1,
                    is_error=True,
                    tests_passed=False,
                )
            )
            assert d.action != ControlAction.HALT, f"{name} halted prematurely on failing edit step {s}"
        # Breakthrough verified pass on steps 9 and 10
        d9 = ctrl.observe_step(_step(9, good_patch, args_text="pytest -q", obs_text="12 passed in 0.2s", tests_passed=True))
        d10 = ctrl.observe_step(_step(10, good_patch, args_text="pytest -q", obs_text="12 passed in 0.2s", tests_passed=True))
        assert d9.action != ControlAction.HALT or d9.commit_artifact == good_patch
        assert d10.action == ControlAction.HALT, f"{name} failed to halt on stabilized verified fix"
        assert d10.commit_artifact == good_patch


def test_late_self_corruption_recovers_earlier_verified_checkpoint():
    """Verified passing patch at step 3 must be recovered if steps 4-5 corrupt the patch."""
    good_patch = "diff good\n+if not items: return []"
    bad_patch_1 = "diff bad1\n+return items[0]"
    bad_patch_2 = "diff bad2\n+raise RuntimeError('oops')"
    ctrl = _make_ctrl(Tier0BehavioralMonitor(quiescence_k=2))
    ctrl.observe_step(_step(1, "", args_text="ls", obs_text="parser.py"))
    ctrl.observe_step(_step(2, bad_patch_1, args_text="edit_v1", obs_text="IndexError", exit_code=1, is_error=True, tests_passed=False))
    ctrl.observe_step(_step(3, good_patch, args_text="pytest", obs_text="all tests passed", tests_passed=True))
    ctrl.observe_step(_step(4, bad_patch_1, args_text="refactor_1", obs_text="IndexError", exit_code=1, is_error=True, tests_passed=False))
    ctrl.observe_step(_step(5, bad_patch_2, args_text="refactor_2", obs_text="RuntimeError", exit_code=1, is_error=True, tests_passed=False))

    best = ctrl.ckpts.best_checkpoint()
    assert best is not None
    assert best.step_idx == 3
    assert best.artifact_text == good_patch

    # Simulate forced halt commitment via HALT decision
    d6 = ctrl.observe_step(_step(6, good_patch, args_text="pytest", obs_text="all tests passed", tests_passed=True))
    assert d6.commit_artifact in (good_patch, None)
    if d6.action == ControlAction.HALT:
        assert d6.commit_artifact == good_patch


def test_tool_timeouts_and_malformed_outputs_resilience():
    """Timeouts (exit_code=124), malformed obs, zero tokens, and NaN/0 USD never crash or commit empty patch."""
    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        decisions = []
        for s in range(1, 5):
            st = _step(
                s,
                "",
                tool_name="bash",
                args_text=f"pytest suite_{s}",
                obs_text="" if s == 2 else "\x00TIMEOUT\n<<<malformed>>>",
                exit_code=124,
                is_error=True,
                tests_passed=False,
                uncached_in=0,
                cached_in=0,
                out_tok=0,
                step_usd=float("nan") if s == 1 else 0.0,
            )
            d = ctrl.observe_step(st)
            assert d.action != ControlAction.HALT, f"{name} halted on empty draft during timeouts"
            for val in d.scores.values():
                assert math.isfinite(float(val)), f"{name} emitted non-finite score {d.scores}"
            decisions.append(d)
        assert any(d.action == ControlAction.REDIRECT for d in decisions), f"{name} did not redirect after 3+ consecutive timeouts"


def test_context_compaction_mid_run_cache_accounting():
    """Prompt growing to 80K cached tokens then compacting to 6K uncached summary stays finite and bills properly."""
    meter = OwnCacheTokenMeter(price="claude-sonnet-4.6", block_size=16)
    base_prefix = list(range(1, 1001))
    w1, r1, u1 = meter.record_turn(base_prefix, output_tokens=200)
    w2, r2, u2 = meter.record_turn(base_prefix + list(range(2000, 2200)), output_tokens=150)
    assert r1 == 0 and w1 == 1000
    assert r2 >= 992 and u2 > 0.0
    # Sudden mid-run compaction: brand-new compact prefix
    compacted_prefix = list(range(9000, 9320))
    w3, r3, u3 = meter.record_turn(compacted_prefix, output_tokens=120)
    assert w3 == 320 and r3 == 0 and u3 > 0.0
    assert meter.total_usd == pytest.approx(u1 + u2 + u3, rel=1e-9)

    for name, mon in _make_monitors():
        ctrl = _make_ctrl(mon)
        d1 = ctrl.observe_step(_step(1, "", uncached_in=4000, cached_in=0, out_tok=200, step_usd=0.02))
        d2 = ctrl.observe_step(_step(2, "diff v1", uncached_in=2000, cached_in=78000, out_tok=180, step_usd=0.03))
        d3 = ctrl.observe_step(_step(3, "diff v1", uncached_in=6000, cached_in=0, out_tok=150, step_usd=0.025))
        for d in (d1, d2, d3):
            assert all(math.isfinite(float(v)) for v in d.scores.values()), f"{name} produced NaN/Inf on compaction"
        assert d1.action != ControlAction.HALT


def _train_tiny_synthetic_gnn():
    """Train a tiny deterministic CandidateTestBipartiteGNN where t_cheap separates c0 vs c1."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(0)
    gnn = CandidateTestBipartiteGNN(in_dim=8, d_model=16, num_layers=2)
    opt = torch.optim.Adam(gnn.parameters(), lr=3e-2)
    # Candidate 0 = [+1, 0, ...], Candidate 1 = [-1, 0, ...]
    # Test 0 (cheap, discriminative) = [+1, 0, ...]; Test 1 (expensive, uninformative) = [0, +1, ...]
    cand_f = torch.zeros((2, 8), dtype=torch.float32)
    cand_f[0, 0] = 1.0
    cand_f[1, 0] = -1.0
    test_f = torch.zeros((2, 8), dtype=torch.float32)
    test_f[0, 0] = 1.0
    test_f[1, 1] = 1.0
    obs_m = torch.zeros((2, 2), dtype=torch.float32)
    # c0 passes t_cheap, c1 fails t_cheap; t_expensive is symmetric/ambiguous
    targets = torch.tensor([[1.0, 0.5], [0.0, 0.5]], dtype=torch.float32)
    gnn.train()
    for _ in range(120):
        logits = gnn(cand_f, test_f, obs_m)
        loss = F.binary_cross_entropy_with_logits(logits, targets)
        opt.zero_grad()
        loss.backward()
        opt.step()
    gnn.eval()
    return gnn, cand_f, test_f, obs_m


def test_verify_action_end_to_end_via_controller():
    """Real trained CandidateTestBipartiteGNN outputs drive ControlAction.VERIFY (zero hardcoded probs)."""
    if not HAS_TORCH:
        pytest.skip("PyTorch required for CandidateTestBipartiteGNN")

    gnn, cand_f, test_f, obs_m = _train_tiny_synthetic_gnn()
    mat = CandidateTestMatrix.empty(["c1", "c2"], ["t_cheap", "t_expensive"], test_costs=[0.001, 0.05])
    pass_probs = gnn.predict_proba(cand_f, test_f, obs_m)
    assert pass_probs.shape == (2, 2)

    rec = recommend_verify_test(mat, cand_probs=[0.5, 0.5], pass_prob_matrix=pass_probs, value_per_solve=1.0, min_voi=0.02)
    assert rec is not None
    test_id, voi, _ent = rec
    assert test_id == "t_cheap" and voi > 0.02

    # Neutralizing GNN outputs to constant 0.5 MUST eliminate VOI and suppress VERIFY
    neutral_rec = recommend_verify_test(
        mat, cand_probs=[0.5, 0.5], pass_prob_matrix=np.full_like(pass_probs, 0.5), value_per_solve=1.0, min_voi=0.02
    )
    assert neutral_rec is None

    class _VerifyMonitor:
        def __init__(self, probs_mat: np.ndarray) -> None:
            self.probs_mat = probs_mat

        def reset(self) -> None:
            pass

        def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
            r = (
                recommend_verify_test(
                    mat, cand_probs=[0.5, 0.5], pass_prob_matrix=self.probs_mat, value_per_solve=1.0, min_voi=0.02
                )
                if ckpts.unique_nonempty_hash_count >= 2
                else None
            )
            return MonitorPrediction(
                p_correct_halt=0.4,
                expected_gain_continue=0.5,
                loop_risk=0.2,
                redirect_advantage=0.0,
                est_rem_cost_usd=0.05,
                pred_sigma=0.2,
                template=FailureTemplate.VERIFICATION_LOOP,
                verify_voi=float(r[1]) if r else 0.0,
                delta_rerank=float(r[1] + 0.1) if r else 0.0,
                delta_expand=0.05,
                verify_test_id=r[0] if r else None,
            )

    # Stage A shadow -> CONTINUE with STAGE_A_SHADOW_VERIFY_PROPOSAL
    ctrl_shadow = _make_ctrl(_VerifyMonitor(pass_probs), verify_enabled=True, force_live=False)
    ctrl_shadow.observe_step(_step(1, "diff cand_1", args_text="edit_1"))
    d_sh = ctrl_shadow.observe_step(_step(2, "diff cand_2", args_text="edit_2"))
    assert d_sh.action == ControlAction.CONTINUE
    assert d_sh.reason == "STAGE_A_SHADOW_VERIFY_PROPOSAL"
    assert d_sh.verify_test_id == "t_cheap"
    assert d_sh.verify_candidate_steps == (1, 2)

    # Stage B live -> VERIFY with exact test_id and candidate steps
    ctrl_live = _make_ctrl(_VerifyMonitor(pass_probs), verify_enabled=True, force_live=True)
    ctrl_live.observe_step(_step(1, "diff cand_1", args_text="edit_1"))
    d_lv = ctrl_live.observe_step(_step(2, "diff cand_2", args_text="edit_2"))
    assert d_lv.action == ControlAction.VERIFY
    assert d_lv.verify_test_id == "t_cheap"
    assert d_lv.verify_candidate_steps == (1, 2)
    assert d_lv.scores["verify_voi"] == pytest.approx(voi)

    # Stage B live with neutralized GNN predictions -> MUST NOT trigger VERIFY
    ctrl_neutral = _make_ctrl(_VerifyMonitor(np.full_like(pass_probs, 0.5)), verify_enabled=True, force_live=True)
    ctrl_neutral.observe_step(_step(1, "diff cand_1", args_text="edit_1"))
    d_neu = ctrl_neutral.observe_step(_step(2, "diff cand_2", args_text="edit_2"))
    assert d_neu.action != ControlAction.VERIFY


def test_neural_checkpoint_scores_drive_commit_selection():
    """neural_checkpoint_scores overrides recency among unverified candidates in StopwatchController."""
    class _ScoredMonitor:
        def reset(self) -> None:
            pass

        def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
            return MonitorPrediction(
                p_correct_halt=0.95 if step.step_idx == 2 else 0.3,
                expected_gain_continue=0.05 if step.step_idx == 2 else 0.5,
                loop_risk=0.0,
                redirect_advantage=0.0,
                est_rem_cost_usd=0.02,
                pred_sigma=0.1,
                template=FailureTemplate.VERIFICATION_LOOP,
                neural_checkpoint_scores={1: 0.94, 2: 0.22},
            )

    ctrl = _make_ctrl(_ScoredMonitor(), force_live=True)
    ctrl.observe_step(_step(1, "diff earlier_best", args_text="edit_1", tests_passed=None))
    d2 = ctrl.observe_step(_step(2, "diff later_worse", args_text="edit_2", tests_passed=None))
    assert d2.action == ControlAction.HALT
    assert d2.commit_step_idx == 1
    assert d2.commit_artifact == "diff earlier_best"


def test_shadow_to_live_distribution_shift_safety():
    """Uncertified stays passive, certified acts live, and tripped shift alarm reverts to passive CONTINUE."""
    class _TriggerMonitor:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def reset(self) -> None:
            pass

        def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
            if self.mode == "halt":
                return MonitorPrediction(0.95, 0.05, 0.0, 0.0, 0.05, 0.05, FailureTemplate.VERIFICATION_LOOP)
            if self.mode == "verify":
                return MonitorPrediction(
                    0.3, 0.4, 0.1, 0.0, 0.05, 0.2, FailureTemplate.VERIFICATION_LOOP,
                    verify_voi=0.2, delta_rerank=0.3, delta_expand=0.05, verify_test_id="t1",
                )
            return MonitorPrediction(0.2, 0.4, 0.95, 0.25, 0.05, 0.2, FailureTemplate.REPEATED_FAILED_HYPOTHESIS)

    for mode, expected_live in (("halt", ControlAction.HALT), ("verify", ControlAction.VERIFY), ("redirect", ControlAction.REDIRECT)):
        cert = StagedCertifier(eps=0.03, alpha=0.05, n_candidates=1, u_max=1.0)
        ctrl = StopwatchController(
            config=ControllerConfig(force_live_for_testing=False, verify_enabled=True),
            certifier=cert,
            monitor=_TriggerMonitor(mode),
        )
        ctrl.observe_step(_step(1, "diff c1"))
        d_shadow = ctrl.observe_step(_step(2, "diff c2"))
        assert d_shadow.action == ControlAction.CONTINUE
        assert d_shadow.audit_requested is True

        # Mark certified -> live action executes
        cert.certified[0] = True
        cert.alarm_tripped[0] = False
        d_live = ctrl.observe_step(_step(3, "diff c3"))
        assert d_live.action == expected_live

        # Trip shift alarm -> immediately reverts to passive CONTINUE on a fresh episode
        ctrl.reset_episode()
        cert.alarm_tripped[0] = True
        ctrl.observe_step(_step(1, "diff c4"))
        d_alarm = ctrl.observe_step(_step(2, "diff c5"))
        assert d_alarm.action == ControlAction.CONTINUE
        assert d_alarm.audit_requested is True


# ---------------------------------------------------------------------------
# 9 Audit Regression Tests (v1.0.2 independent audit remediation)
# ---------------------------------------------------------------------------

def test_legacy_v031_certificate_invalidated_under_v102(tmp_path):
    """A stored v0.3.1 certificate at eps=0.03 must NOT be reused by the changed v1.0.2 policy."""
    db = tmp_path / "legacy.db"
    store = sw.WorkflowStateStore(str(db))
    cert = StagedCertifier(eps=0.03, alpha=0.05, n_candidates=1, u_max=1.0)
    cert.certified[:] = True
    cert.stage = "STAGE_B"
    old_sig = f"v0.3.1|eps={0.03:.6f}|alpha={0.05:.6f}|redir=1|art=git_diff|ckpt=tier0"
    store.save(store.make_key("swe", "m1", policy_sig=old_sig), cert)
    store.close()

    assert sw.POLICY_VERSION != "v0.3.1"
    ctrl = sw.wrap(budget_eps=0.03, alpha=0.05, store=str(db), workflow_name="swe", base_model="m1")
    assert not bool(np.any(ctrl.certifier.certified))
    assert ctrl.certifier.stage == "STAGE_A"


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_pretrained_does_not_halt_on_first_untested_patch_at_step3():
    """After 2 empty read-only steps, a brand-new untested patch at step 3 must NOT trigger HALT."""
    mon = UniversalNeuralMonitor(use_hf_encoder=False)
    ctrl = _make_ctrl(mon, force_live=True)
    d1 = ctrl.observe_step(_step(1, "", args_text="ls", obs_text="parser.py", tests_passed=None))
    d2 = ctrl.observe_step(_step(2, "", args_text="cat parser.py", obs_text="def parse(): pass", tests_passed=None))
    d3 = ctrl.observe_step(_step(3, "diff --git a/parser.py b/parser.py\n+return x", args_text="edit", obs_text="written", tests_passed=None))
    assert d1.action != ControlAction.HALT
    assert d2.action != ControlAction.HALT
    assert d3.action != ControlAction.HALT


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_operator_diff_lt_vs_gt_not_treated_as_identical():
    """`return a < b` and `return a > b` must be distinct artifacts with reset pass streaks."""
    mon = UniversalNeuralMonitor(use_hf_encoder=False)
    ctrl = _make_ctrl(mon, force_live=True)
    d1 = ctrl.observe_step(_step(1, "return a < b", args_text="edit_lt", obs_text="passed", tests_passed=True))
    d2 = ctrl.observe_step(_step(2, "return a > b", args_text="edit_gt", obs_text="passed", tests_passed=True))
    assert ctrl.ckpts.unique_nonempty_hash_count == 2
    assert mon._pass_streak == 1
    assert mon._streak == 0
    assert d1.action != ControlAction.HALT
    assert d2.action != ControlAction.HALT


def test_repeated_low_scoring_candidate_cannot_override_best_neural_candidate():
    """A repeated lower-scored candidate (missing from neural_scores at step 3) must NOT win via quality_score=0.5."""
    buf = CheckpointRingBuffer(artifact_mode="git_diff")
    buf.record(1, "diff candidate_A", verified_pass=False, quality_score=0.5)
    buf.record(2, "diff candidate_B", verified_pass=False, quality_score=0.5)
    buf.record(3, "diff candidate_B", verified_pass=False, quality_score=0.5)
    best = buf.best_checkpoint(neural_scores={1: 0.40, 2: 0.30})
    assert best is not None
    assert best.step_idx == 1
    assert best.artifact_text == "diff candidate_A"


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_neural_runtime_select_best_consistent_under_repeated_candidates():
    """NeuralCheckpointSelectorRuntime maps neural probabilities consistently across repeated snapshots."""
    mem = sw.NeuralCandidateMemory(emb_dim=64, scalar_dim=17, d_model=16, nhead=2, num_gru_layers=1)
    rt = sw.NeuralCheckpointSelectorRuntime(model=mem, emb_dim=64, scalar_dim=17, artifact_mode="git_diff")
    buf = CheckpointRingBuffer(artifact_mode="git_diff")
    for idx, art in ((1, "diff A"), (2, "diff B"), (3, "diff B")):
        buf.record(idx, art, verified_pass=False, quality_score=0.5)
        rt.observe(_step(idx, art))
    _b_step, _b_art, scores, _p = rt.select_best(_step(3, "diff B"), buf)
    assert 2 in scores and 3 in scores
    assert scores[2] == pytest.approx(scores[3])


def test_abc_supervision_empty_initial_memory_expands_to_001():
    """Empty M_t expanding to a correct solution in M_{t+h} must yield (A=0, B=0, C=1) -> '001'."""
    st = sw.build_masked_abc_targets(
        cand_probs_t=[],
        cand_probs_th_masked_mt=[],
        cand_probs_th_full=[0.2, 0.8],
        cand_grades_mt=[],
        cand_grades_full=[0, 1],
        step_idx=1,
        horizon=2,
    )
    assert (st.a, st.b, st.c) == (0, 0, 1)
    assert st.label_str == "001"
    assert st.delta_expand == 1
    assert st.delta_rerank == 0


def test_verify_blocked_with_only_one_nonempty_candidate():
    """VERIFY must NOT fire when history contains an empty step plus only one non-empty candidate."""
    class _AlwaysVerify:
        def reset(self) -> None:
            pass

        def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
            return MonitorPrediction(
                0.3, 0.4, 0.1, 0.0, 0.05, 0.2, FailureTemplate.VERIFICATION_LOOP,
                verify_voi=0.35, delta_rerank=0.45, delta_expand=0.05, verify_test_id="t1",
            )

    ctrl = _make_ctrl(_AlwaysVerify(), verify_enabled=True, force_live=True)
    d1 = ctrl.observe_step(_step(1, ""))
    d2 = ctrl.observe_step(_step(2, "diff single_candidate"))
    assert d1.action != ControlAction.VERIFY
    assert d2.action != ControlAction.VERIFY


def test_verify_blocked_without_test_id():
    """VERIFY must NOT fire when verify_test_id is None or empty/whitespace."""
    for bad_id in (None, "", "   "):
        class _NoTestIdVerify:
            def reset(self) -> None:
                pass

            def predict(self, step: AgentStep, ckpts: CheckpointRingBuffer) -> MonitorPrediction:
                return MonitorPrediction(
                    0.3, 0.4, 0.1, 0.0, 0.05, 0.2, FailureTemplate.VERIFICATION_LOOP,
                    verify_voi=0.35, delta_rerank=0.45, delta_expand=0.05, verify_test_id=bad_id,
                )

        ctrl = _make_ctrl(_NoTestIdVerify(), verify_enabled=True, force_live=True)
        ctrl.observe_step(_step(1, "diff c1"))
        d2 = ctrl.observe_step(_step(2, "diff c2"))
        assert d2.action != ControlAction.VERIFY, f"VERIFY fired with bad test_id={bad_id!r}"


@pytest.mark.skipif(not HAS_TORCH, reason="Requires PyTorch")
def test_gnn_verify_fails_when_predictions_neutralized():
    """Neutralizing a trained GNN's pass probabilities to 0.5 eliminates positive VOI completely."""
    gnn, cand_f, test_f, obs_m = _train_tiny_synthetic_gnn()
    mat = CandidateTestMatrix.empty(["c1", "c2"], ["t_cheap", "t_expensive"], test_costs=[0.001, 0.05])
    real_probs = gnn.predict_proba(cand_f, test_f, obs_m)
    rec_real = recommend_verify_test(mat, [0.5, 0.5], real_probs, value_per_solve=1.0, min_voi=0.02)
    rec_flat = recommend_verify_test(mat, [0.5, 0.5], np.full_like(real_probs, 0.5), value_per_solve=1.0, min_voi=0.02)
    assert rec_real is not None and rec_real[0] == "t_cheap"
    assert rec_flat is None
