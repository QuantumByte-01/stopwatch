"""STOPWATCH 2.0 (V5) — Risk-Controlled Agentic Control Plugin SDK."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from stopwatch_control.acquisition import (
    CheckpointCandidate,
    bernoulli_evsi_1d,
    evpi_per_dollar_score,
    evsi_per_dollar_score,
    gaussian_evpi_1d,
    is_zero_model_dominated,
    memoized_artifact_grade_sequence,
    select_counterfactual_branches,
)
from stopwatch_control.certification import (
    StagedCertifier,
    WorkflowStateStore,
    compute_split_tree_aipw,
    outcome_conditioned_harm,
    solve_fixed_bet_concave_allocation,
    solve_kelly_caca_allocation,
)
from stopwatch_control.controller import ControllerConfig, StopwatchController
from stopwatch_control.evaluator import evaluate_halt_replay, within_task_stratified_auroc
from stopwatch_control.meter import OwnCacheTokenMeter, PriceVector, resolve_price_vector
from stopwatch_control.monitors import MonitorPrediction, SpectralLivelockTracker, Tier0BehavioralMonitor
from stopwatch_control.candidate_memory import (
    CandidateSlot,
    NeuralCandidateMemory,
    NeuralCheckpointSelectorRuntime,
    checkpoint_selector_loss,
)
from stopwatch_control.masked_forecast import (
    ABCState,
    MultiHorizonComputeForecaster,
    build_masked_abc_targets,
    summarize_abc_distribution,
)
from stopwatch_control.profiler import DEFAULT_DEMO_TRACES, analyze_traces, load_demo_report
from stopwatch_control.rl_policy import (
    ACTION_SPACE,
    OfflineIQLController,
    compute_terminal_utility,
)
from stopwatch_control.verification_gnn import (
    CandidateTestBipartiteGNN,
    CandidateTestMatrix,
    compute_test_voi,
    recommend_verify_test,
)
from stopwatch_control.universal_monitor import (
    DEFAULT_UNIVERSAL_CHECKPOINT,
    UniversalNeuralMonitor,
    bayes_cost_to_harm_score,
    clopper_pearson_ucb,
    cost_to_harm_score,
)
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    CheckpointRingBuffer,
    ControlAction,
    ControlDecision,
    FailureTemplate,
    ObsRecord,
    PriceLedger,
    RedirectMode,
    StateSnapshot,
    StatusVector,
    stage_a_concordance_check,
)


POLICY_VERSION = "v1.0.2"


def wrap(
    agent: Any = None,
    *,
    budget_eps: float = 0.03,
    alpha: float = 0.05,
    allow_redirect: bool = True,
    price_vector: str | PriceVector = "default",
    artifact_mode: str = "git_diff",
    store: str = ":memory:",
    workflow_name: str = "default",
    base_model: str = "default",
    checkpoint_path: Optional[str | Path] = None,
    force_live_for_testing: bool = False,
) -> Any:
    """Polymorphic drop-in entry point: stopwatch.wrap(agent, ...)."""
    state_store = WorkflowStateStore(store)
    ckpt_id = str(checkpoint_path) if checkpoint_path is not None else "tier0"
    policy_sig = (
        f"{POLICY_VERSION}|eps={budget_eps:.6f}|alpha={alpha:.6f}|"
        f"redir={int(allow_redirect)}|art={artifact_mode}|ckpt={ckpt_id}"
    )
    wkey = state_store.make_key(workflow_name, base_model, policy_sig=policy_sig)
    loaded_cert = state_store.load(wkey)
    if (
        loaded_cert is not None
        and abs(loaded_cert.eps - budget_eps) <= 1e-12
        and abs(loaded_cert.alpha - alpha) <= 1e-12
    ):
        cert = loaded_cert
    else:
        cert = StagedCertifier(eps=budget_eps, alpha=alpha, n_candidates=1, u_max=1.0)

    monitor = None
    if checkpoint_path == "pretrained":
        monitor = UniversalNeuralMonitor(DEFAULT_UNIVERSAL_CHECKPOINT)
    elif checkpoint_path is not None:
        from stopwatch_control.trainer import NeuralMonitorWrapper
        monitor = NeuralMonitorWrapper(checkpoint_path)

    ctrl = StopwatchController(
        config=ControllerConfig(
            budget_eps=budget_eps,
            alpha=alpha,
            allow_redirect=allow_redirect,
            force_live_for_testing=force_live_for_testing,
        ),
        price=price_vector,
        certifier=cert,
        monitor=monitor,
        artifact_mode=artifact_mode,
    )
    if agent is None:
        return ctrl

    from stopwatch_control.adapters.swe_adapter import SWEAgentWrapper

    if hasattr(agent, "step") and callable(getattr(agent, "step")):
        return SWEAgentWrapper(agent=agent, controller=ctrl, state_store=state_store, workflow_key=wkey)

    return ctrl


__all__ = [
    "POLICY_VERSION",
    "wrap",
    "AgentStep",
    "ActionRecord",
    "ObsRecord",
    "StateSnapshot",
    "StatusVector",
    "PriceLedger",
    "ControlAction",
    "ControlDecision",
    "RedirectMode",
    "FailureTemplate",
    "CheckpointRingBuffer",
    "OwnCacheTokenMeter",
    "PriceVector",
    "resolve_price_vector",
    "Tier0BehavioralMonitor",
    "SpectralLivelockTracker",
    "MonitorPrediction",
    "UniversalNeuralMonitor",
    "DEFAULT_UNIVERSAL_CHECKPOINT",
    "cost_to_harm_score",
    "bayes_cost_to_harm_score",
    "clopper_pearson_ucb",
    "CandidateSlot",
    "NeuralCandidateMemory",
    "NeuralCheckpointSelectorRuntime",
    "checkpoint_selector_loss",
    "ABCState",
    "MultiHorizonComputeForecaster",
    "build_masked_abc_targets",
    "summarize_abc_distribution",
    "CandidateTestMatrix",
    "CandidateTestBipartiteGNN",
    "compute_test_voi",
    "recommend_verify_test",
    "ACTION_SPACE",
    "OfflineIQLController",
    "compute_terminal_utility",
    "DEFAULT_DEMO_TRACES",
    "analyze_traces",
    "load_demo_report",
    "StagedCertifier",
    "WorkflowStateStore",
    "compute_split_tree_aipw",
    "solve_kelly_caca_allocation",
    "solve_fixed_bet_concave_allocation",
    "outcome_conditioned_harm",
    "ControllerConfig",
    "StopwatchController",
    "CheckpointCandidate",
    "gaussian_evpi_1d",
    "bernoulli_evsi_1d",
    "is_zero_model_dominated",
    "evpi_per_dollar_score",
    "evsi_per_dollar_score",
    "memoized_artifact_grade_sequence",
    "select_counterfactual_branches",
    "stage_a_concordance_check",
    "within_task_stratified_auroc",
    "evaluate_halt_replay",
]
