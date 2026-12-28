"""Claude Code & Codex CLI native PostToolUse / Stop JSON hook entrypoint.

Persists rolling per-session step history and certifier state in SQLite so multi-step
livelock detection and quiescent HALT(sigma*) work seamlessly across separate CLI hook calls.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from typing import Any, Dict, List

from stopwatch_control.certification import StagedCertifier, WorkflowStateStore
from stopwatch_control.controller import ControllerConfig, StopwatchController
from stopwatch_control.schema import (
    ActionRecord,
    AgentStep,
    ControlAction,
    ObsRecord,
    StatusVector,
)


def _load_session_events(conn: sqlite3.Connection, session_id: str) -> List[Dict[str, Any]]:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS cli_session_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            payload_json TEXT NOT NULL
        )
        """
    )
    rows = conn.execute(
        "SELECT payload_json FROM cli_session_events WHERE session_id = ? ORDER BY id ASC",
        (session_id,),
    ).fetchall()
    return [json.loads(r[0]) for r in rows]


def _append_session_event(conn: sqlite3.Connection, session_id: str, payload: Dict[str, Any]) -> None:
    conn.execute(
        "INSERT INTO cli_session_events (session_id, payload_json) VALUES (?, ?)",
        (session_id, json.dumps(payload, ensure_ascii=False)),
    )
    conn.commit()


def _payload_to_step(payload: Dict[str, Any], event: str, step_idx: int) -> AgentStep:
    session_id = str(payload.get("session_id", "cli_session"))
    tool_name = str(payload.get("tool_name", event))
    tool_input = json.dumps(payload.get("tool_input", {}), ensure_ascii=False)
    tool_output = str(payload.get("tool_response", payload.get("output", "")))
    max_steps = int(payload.get("max_steps", 40))
    exit_code = int(payload.get("exit_code", 0))
    draft = str(payload.get("patch", payload.get("draft", "")))
    return AgentStep(
        task_id=session_id,
        workflow="swe",
        goal=str(payload.get("goal", "")),
        step_idx=step_idx,
        max_steps=max_steps,
        action=ActionRecord(tool_name=tool_name, args_text=tool_input[:512]),
        observation=ObsRecord(text=tool_output[:1024], is_error=(exit_code != 0), exit_code=exit_code),
        draft_output=draft,
        status=StatusVector(
            exit_code=exit_code,
            is_error=(exit_code != 0),
            tests_passed=payload.get("tests_passed", None),
            has_nonempty_draft=bool(draft.strip()),
        ),
    )


def handle_hook_payload(payload: Dict[str, Any], event: str, db_path: str = ":memory:") -> Dict[str, Any]:
    """Process a single Claude Code / Codex CLI hook JSON payload with session persistence."""
    session_id = str(payload.get("session_id", "cli_session"))
    force_live = bool(payload.get("force_live", False))

    store = WorkflowStateStore(db_path)
    wkey = store.make_key("cli_hook", str(payload.get("model", "default")), event)
    cert = store.load(wkey) or StagedCertifier(eps=0.03, alpha=0.05, n_candidates=1, u_max=1.0)
    ctrl = StopwatchController(
        config=ControllerConfig(force_live_for_testing=force_live),
        certifier=cert,
    )

    history = _load_session_events(store._conn, session_id)
    for idx, prev_payload in enumerate(history, start=1):
        ctrl.observe_step(_payload_to_step(prev_payload, event=event, step_idx=idx))

    current_step_idx = int(payload.get("step_idx", len(history) + 1))
    decision = ctrl.observe_step(_payload_to_step(payload, event=event, step_idx=current_step_idx))

    _append_session_event(store._conn, session_id, payload)
    store.save(wkey, ctrl.certifier)
    store.close()

    out: Dict[str, Any] = {
        "stopwatch_action": decision.action.value,
        "step_idx": current_step_idx,
        "reason": decision.reason,
        "audit_requested": decision.audit_requested,
        "audit_propensity": decision.audit_propensity,
    }
    if decision.action == ControlAction.HALT:
        out["continue"] = False
        out["stopReason"] = f"STOPWATCH_CERTIFIED_HALT (commit_step={decision.commit_step_idx})"
    elif decision.action == ControlAction.REDIRECT and decision.redirect_message:
        out["continue"] = True
        out["additionalContext"] = decision.redirect_message
    else:
        out["continue"] = True
    return out


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description="STOPWATCH 2.0 CLI Hook Handler")
    parser.add_argument("--event", default="PostToolUse")
    parser.add_argument("--db", default="stopwatch_hooks.db")
    args = parser.parse_args()
    raw = sys.stdin.read().strip()
    payload = json.loads(raw) if raw else {}
    res = handle_hook_payload(payload, event=args.event, db_path=args.db)
    print(json.dumps(res))


if __name__ == "__main__":  # pragma: no cover
    main()
