"""Unified CLI for STOPWATCH 2.0 plugin (info, hook, install-hooks, train, eval)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stopwatch_control.adapters.cli_hooks import handle_hook_payload
from stopwatch_control.adapters.langgraph_adapter import HAS_LANGGRAPH
from stopwatch_control.trainer import HAS_TORCH


def _cmd_info() -> None:
    print(
        json.dumps(
            {
                "package": "stopwatch-control",
                "version": "0.2.0",
                "spec": "V5 (Fixed-Bet Selective Auditing + EVSI/Dollar + 4-Cell Joint Monitor)",
                "torch_available": HAS_TORCH,
                "langgraph_available": HAS_LANGGRAPH,
                "actions": ["CONTINUE", "HALT(sigma*)", "REDIRECT_<=1"],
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

    args = parser.parse_args()
    if args.cmd == "info":
        _cmd_info()
    elif args.cmd == "hook":
        _cmd_hook(args.event, args.db)
    elif args.cmd == "install-hooks":
        _cmd_install_hooks(args.target, args.db)


if __name__ == "__main__":
    main()
