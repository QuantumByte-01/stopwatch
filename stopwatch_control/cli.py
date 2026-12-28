"""Unified CLI for STOPWATCH 2.0 plugin (info, hook, install-hooks, train, eval)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stopwatch_control.adapters.cli_hooks import handle_hook_payload
from stopwatch_control.adapters.langgraph_adapter import HAS_LANGGRAPH
from stopwatch_control.data import episodes_to_training_samples, load_stopwatch_v1_jsonl
from stopwatch_control.evaluator import evaluate_halt_replay
from stopwatch_control.profiler import DEFAULT_DEMO_TRACES, analyze_traces
from stopwatch_control.trainer import HAS_TORCH, TrainConfig, train_counterfactual_monitor
from stopwatch_control.universal_monitor import DEFAULT_UNIVERSAL_CHECKPOINT


def _cmd_info() -> None:
    print(
        json.dumps(
            {
                "package": "stopwatch-control",
                "version": "1.0.1",
                "spec": "V1.0 (Neural Candidate Memory + Masked ABC + Bipartite Verify GNN + Offline IQL + Profiler)",
                "torch_available": HAS_TORCH,
                "langgraph_available": HAS_LANGGRAPH,
                "pretrained_universal_bundled": DEFAULT_UNIVERSAL_CHECKPOINT.exists(),
                "demo_traces_bundled": DEFAULT_DEMO_TRACES.exists(),
                "actions": ["CONTINUE", "VERIFY", "HALT(sigma*)", "REDIRECT_<=1", "RESTART"],
            },
            indent=2,
        )
    )


def _cmd_analyze(traces: str | None, demo: bool, price: str, trusted_grades: bool) -> None:
    target = DEFAULT_DEMO_TRACES if demo else (Path(traces) if traces else DEFAULT_DEMO_TRACES)
    use_trusted = True if demo else trusted_grades
    report = analyze_traces(target, price=price, trusted_grades=use_trusted)
    print(json.dumps(report, indent=2))


def _cmd_train(traces: str, out: str, epochs: int) -> None:
    eps = load_stopwatch_v1_jsonl(Path(traces), workflow="custom")
    samples = episodes_to_training_samples(eps)
    _, metrics = train_counterfactual_monitor(
        samples,
        config=TrainConfig(emb_dim=384, hidden_dim=96, num_layers=2, epochs=epochs, encoder_type="hash"),
        save_path=Path(out),
    )
    print(json.dumps({"trained_episodes": len(eps), "saved_to": out, "metrics": metrics}, indent=2))


def _cmd_eval(
    traces: str,
    budget_eps: float,
    checkpoint: str | None,
    workflow: str = "auto",
    artifact_mode: str = "auto",
) -> None:
    import stopwatch_control as sw

    eps = load_stopwatch_v1_jsonl(Path(traces), workflow=workflow)
    if artifact_mode == "auto":
        art_mode = "git_diff" if (eps and eps[0].workflow == "swe") else "rag_answer"
    else:
        art_mode = artifact_mode
    ctrl = sw.wrap(
        budget_eps=budget_eps,
        artifact_mode=art_mode,
        checkpoint_path=checkpoint,
        force_live_for_testing=True,
    )
    res = evaluate_halt_replay(eps, ctrl)
    print(
        json.dumps(
            {
                "evaluated_episodes": len(eps),
                "budget_eps": budget_eps,
                "workflow": eps[0].workflow if eps else workflow,
                "artifact_mode": art_mode,
                "mode": "simulated_live_replay",
                "replay": res,
            },
            indent=2,
        )
    )


def _cmd_hook(event: str, db: str) -> None:
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    res = handle_hook_payload(payload, event=event, db_path=db)
    print(json.dumps(res))


def _cmd_install_hooks(target: str, db: str) -> None:
    """Emit ready-to-paste hook config JSON for Claude Code or Codex CLI."""
    cmd = f"stopwatch hook --event PostToolUse --db {db}"
    stop_cmd = f"stopwatch hook --event Stop --db {db}"
    if target == "claude-code":
        cfg = {
            "hooks": {
                "PostToolUse": [{"matcher": "*", "hooks": [{"type": "command", "command": cmd}]}],
                "Stop": [{"matcher": "*", "hooks": [{"type": "command", "command": stop_cmd}]}],
            }
        }
    else:
        cfg = {
            "hooks": {
                "PostToolUse": [{"command": cmd}],
                "Stop": [{"command": stop_cmd}],
            }
        }
    print(json.dumps(cfg, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="stopwatch", description="STOPWATCH 2.0 Agentic Control Plugin CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("info", help="Show installed STOPWATCH plugin capabilities")

    p_hook = sub.add_parser("hook", help="Handle a Claude Code / Codex CLI hook event from stdin")
    p_hook.add_argument("--event", default="PostToolUse")
    p_hook.add_argument("--db", default="stopwatch_hooks.db")

    p_inst = sub.add_parser("install-hooks", help="Print hook JSON snippet for Claude Code or Codex CLI")
    p_inst.add_argument("--target", choices=["claude-code", "codex"], default="claude-code")
    p_inst.add_argument("--db", default="stopwatch_hooks.db")

    p_train = sub.add_parser("train", help="Train a lightweight STOPWATCH monitor on JSONL agent traces")
    p_train.add_argument("--traces", required=True, help="Path to JSONL trace file")
    p_train.add_argument("--out", default="stopwatch_custom.pt", help="Output checkpoint path")
    p_train.add_argument("--epochs", type=int, default=8)

    p_eval = sub.add_parser("eval", help="Run exact prefix-measurable offline replay evaluation on JSONL traces")
    p_eval.add_argument("--traces", required=True, help="Path to JSONL trace file")
    p_eval.add_argument("--budget-eps", type=float, default=0.03)
    p_eval.add_argument("--checkpoint", default=None, help="Path to checkpoint or 'pretrained'")
    p_eval.add_argument("--workflow", default="auto", help="Workflow name ('auto', 'rag', 'swe', 'debate')")
    p_eval.add_argument("--artifact-mode", default="auto", help="Artifact mode ('auto', 'rag_answer', 'git_diff')")

    p_an = sub.add_parser("analyze", help="Offline execution profiler for JSONL agent traces (zero API key)")
    p_an.add_argument("traces", nargs="?", default=None, help="Path to JSONL trace file")
    p_an.add_argument("--demo", action="store_true", help="Run on bundled zero-API-key demo_traces.jsonl")
    p_an.add_argument("--price", default="default", help="Pricing catalog key")
    p_an.add_argument("--trusted-grades", action="store_true", help="Report confirmed regressions/solves from trusted grades")

    args = parser.parse_args()
    if args.cmd == "info":
        _cmd_info()
    elif args.cmd == "hook":
        _cmd_hook(args.event, args.db)
    elif args.cmd == "install-hooks":
        _cmd_install_hooks(args.target, args.db)
    elif args.cmd == "train":
        _cmd_train(args.traces, args.out, args.epochs)
    elif args.cmd == "eval":
        _cmd_eval(args.traces, args.budget_eps, args.checkpoint, args.workflow, args.artifact_mode)
    elif args.cmd == "analyze":
        _cmd_analyze(args.traces, args.demo, args.price, args.trusted_grades)


if __name__ == "__main__":
    main()
