"""Leak-free importer for `musacim/termination-lag-trajectories` (2,400 SWE-bench runs).

Strictly separates observable conversation steps from sealed intermediate patch grades,
flags patches where dependency files were stripped before exact-equality checks, and
enforces issue-grouped splitting across ALL models and frameworks.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class TerminationLagEpisode:
    issue_id: str
    run_id: str
    setting: str          # e.g. "qwen3-coder-30b__openhands__swe-bench-verified"
    model: str
    framework: str
    benchmark: str
    observable_steps: List[Dict[str, object]]      # strictly visible actions/obs/diffs
    sealed_patch_grades: Dict[str, Optional[bool]]  # sealed official grades keyed by patch_id
    has_stripped_deps: bool = False
    complete_logs: bool = True
    metadata: Dict[str, object] = field(default_factory=dict)


def load_termination_lag_jsonl(
    path: str | Path,
    max_episodes: Optional[int] = None,
) -> List[TerminationLagEpisode]:
    """Load normalized JSONL records exported from `musacim/termination-lag-trajectories`.

    Never copies sealed patch grades into `observable_steps`.
    """
    p = Path(path)
    out: List[TerminationLagEpisode] = []
    if not p.exists():
        return out

    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if max_episodes is not None and len(out) >= max_episodes:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            issue_id = str(rec.get("instance_id", rec.get("issue_id", f"issue_{idx}")))
            run_id = str(rec.get("run_id", f"{issue_id}::run_{idx}"))
            model = str(rec.get("model", "unknown"))
            framework = str(rec.get("framework", rec.get("scaffold", "unknown")))
            benchmark = str(rec.get("benchmark", "swe-bench"))
            setting = str(rec.get("setting", f"{model}__{framework}__{benchmark}"))

            raw_steps = rec.get("steps", rec.get("messages", [])) or []
            obs_steps: List[Dict[str, object]] = []
            for s_idx, rs in enumerate(raw_steps):
                if not isinstance(rs, dict):
                    continue
                # Strip any sealed grade fields from observable step dictionaries
                clean = {
                    k: v
                    for k, v in rs.items()
                    if k not in ("resolved", "passed", "official_grade", "grade", "c_t", "correct", "is_correct")
                }
                clean.setdefault("step_idx", s_idx + 1)
                obs_steps.append(clean)

            raw_grades = rec.get("patch_grades", rec.get("intermediate_grades", {})) or {}
            sealed_grades: Dict[str, Optional[bool]] = {}
            if isinstance(raw_grades, dict):
                for pid, val in raw_grades.items():
                    sealed_grades[str(pid)] = bool(val) if val is not None else None
            elif isinstance(raw_grades, list):
                for p_idx, val in enumerate(raw_grades):
                    sealed_grades[f"patch_{p_idx}"] = bool(val) if val is not None else None

            out.append(
                TerminationLagEpisode(
                    issue_id=issue_id,
                    run_id=run_id,
                    setting=setting,
                    model=model,
                    framework=framework,
                    benchmark=benchmark,
                    observable_steps=obs_steps,
                    sealed_patch_grades=sealed_grades,
                    has_stripped_deps=bool(rec.get("deps_stripped", rec.get("stripped_dependencies", False))),
                    complete_logs=bool(rec.get("complete_logs", len(obs_steps) > 0)),
                    metadata={"source_line": idx},
                )
            )
    return out


def load_termination_lag_parquet_split(
    trajectories_parquet: str | Path,
    patches_parquet: str | Path,
    max_episodes: Optional[int] = None,
) -> List[TerminationLagEpisode]:
    """Load an official `musacim/termination-lag-trajectories` dual-parquet split.

    Strictly isolates sealed official patch grades (`resolved`, `first_correct`, `stop`)
    from `observable_steps`, flags patches where dependency files were stripped, and
    supports both full-log rows and patch-only rows (when `trajectory` is null/partial).
    """
    import pyarrow.parquet as pq

    p_path = Path(patches_parquet)
    t_path = Path(trajectories_parquet)
    if not t_path.exists() or not p_path.exists():
        raise FileNotFoundError(f"Missing parquet files: {t_path} or {p_path}")

    # Build lookup: (instance_id, patch_id) -> (patch_text, resolved, deps_removed)
    p_cols = ["instance_id", "patch_id", "patch", "resolved", "dependency_files_removed"]
    p_tbl = pq.read_table(p_path, columns=p_cols).to_pydict()
    patch_lookup: Dict[Tuple[str, str], Tuple[str, Optional[bool], int]] = {}
    for i in range(len(p_tbl["instance_id"])):
        iid = str(p_tbl["instance_id"][i])
        pid = str(p_tbl["patch_id"][i])
        ptxt = str(p_tbl["patch"][i] or "")
        res_raw = p_tbl["resolved"][i]
        res_val = bool(res_raw) if res_raw is not None else None
        dep_rm = int(p_tbl["dependency_files_removed"][i] or 0)
        patch_lookup[(iid, pid)] = (ptxt, res_val, dep_rm)

    t_tbl = pq.read_table(t_path).to_pydict()
    n_rows = len(t_tbl["instance_id"])
    limit = min(n_rows, max_episodes) if max_episodes is not None else n_rows
    out: List[TerminationLagEpisode] = []

    for i in range(limit):
        iid = str(t_tbl["instance_id"][i])
        model = str(t_tbl["model"][i]) if "model" in t_tbl else "unknown"
        benchmark = str(t_tbl["benchmark"][i]) if "benchmark" in t_tbl else "swe-bench"
        framework = str(t_tbl["framework"][i]) if "framework" in t_tbl else "unknown"
        run_tag = str(t_tbl["run"][i]) if "run" in t_tbl else f"run_{i}"
        setting = f"{model}__{framework}__{benchmark}"
        run_id = f"{setting}::{iid}::{run_tag}"

        step_patch_ids = list(t_tbl["step_patch_ids"][i] or [])
        final_pid = t_tbl["final_patch_id"][i] if "final_patch_id" in t_tbl else None
        traj_raw = t_tbl["trajectory"][i] if "trajectory" in t_tbl else None
        traj_complete = bool(t_tbl["trajectory_complete"][i]) if "trajectory_complete" in t_tbl else False

        parsed_traj: List[Dict[str, object]] = []
        if isinstance(traj_raw, str) and traj_raw.strip():
            try:
                loaded = json.loads(traj_raw)
                if isinstance(loaded, list):
                    parsed_traj = [x for x in loaded if isinstance(x, dict)]
            except json.JSONDecodeError:
                parsed_traj = []
        elif isinstance(traj_raw, list):
            parsed_traj = [x for x in traj_raw if isinstance(x, dict)]

        # Collect sealed grades for every distinct patch referenced by this run
        sealed_grades: Dict[str, Optional[bool]] = {}
        has_stripped = False
        all_pids = [p for p in step_patch_ids if p is not None]
        if final_pid is not None:
            all_pids.append(final_pid)
        for pid in all_pids:
            pid_s = str(pid)
            if pid_s not in sealed_grades and (iid, pid_s) in patch_lookup:
                _, res_val, dep_rm = patch_lookup[(iid, pid_s)]
                sealed_grades[pid_s] = res_val
                if dep_rm > 0:
                    has_stripped = True

        # Build strictly observable step sequence aligned with step_patch_ids
        n_steps = max(len(step_patch_ids), len(parsed_traj))
        obs_steps: List[Dict[str, object]] = []
        last_seen_pid: Optional[str] = None
        for s_idx in range(n_steps):
            if s_idx < len(step_patch_ids):
                pid_obj = step_patch_ids[s_idx]
                pid_s = str(pid_obj) if pid_obj is not None else None
                last_seen_pid = pid_s
            else:
                # Final submit turn has no new proxy-captured diff: carry forward final_patch_id (or last seen)
                pid_s = str(final_pid) if final_pid is not None else last_seen_pid
            ptxt = ""
            dep_rm = 0
            if pid_s is not None and (iid, pid_s) in patch_lookup:
                ptxt, _, dep_rm = patch_lookup[(iid, pid_s)]

            raw_s = parsed_traj[s_idx] if s_idx < len(parsed_traj) else {}
            obs_steps.append(
                {
                    "step_idx": s_idx + 1,
                    "message": str(raw_s.get("message", "") or ""),
                    "reasoning": str(raw_s.get("reasoning", "") or ""),
                    "tool_calls": raw_s.get("tool_calls", []) or [],
                    "observations": raw_s.get("observations", []) or [],
                    "patch_id": pid_s,
                    "patch_len": len(ptxt),
                    "patch_text": ptxt[:4000],
                    "dependency_files_removed": dep_rm,
                }
            )

        # Sealed episode-level labels stored ONLY inside metadata['sealed_episode']
        sealed_ep = {
            "first_edit": t_tbl["first_edit"][i] if "first_edit" in t_tbl else None,
            "first_correct": t_tbl["first_correct"][i] if "first_correct" in t_tbl else None,
            "stop": t_tbl["stop"][i] if "stop" in t_tbl else n_steps,
            "finished": bool(t_tbl["finished"][i]) if "finished" in t_tbl else False,
            "resolved": bool(t_tbl["resolved"][i]) if "resolved" in t_tbl else False,
            "final_patch_id": str(final_pid) if final_pid is not None else None,
        }

        out.append(
            TerminationLagEpisode(
                issue_id=iid,
                run_id=run_id,
                setting=setting,
                model=model,
                framework=framework,
                benchmark=benchmark,
                observable_steps=obs_steps,
                sealed_patch_grades=sealed_grades,
                has_stripped_deps=has_stripped,
                complete_logs=traj_complete and (len(parsed_traj) >= len(step_patch_ids)),
                metadata={
                    "task_prompt": str(t_tbl["task_prompt"][i] or "")[:2000] if "task_prompt" in t_tbl else "",
                    "sealed_episode": sealed_ep,
                },
            )
        )
    return out


def split_by_issue_id(
    episodes: Sequence[TerminationLagEpisode],
    train_frac: float = 0.60,
    cal_frac: float = 0.20,
    seed: int = 42,
) -> Tuple[List[TerminationLagEpisode], List[TerminationLagEpisode], List[TerminationLagEpisode]]:
    """Strict issue-grouped split: every run for an issue_id lands in the exact same partition."""
    by_issue: Dict[str, List[TerminationLagEpisode]] = defaultdict(list)
    for ep in episodes:
        by_issue[ep.issue_id].append(ep)
    keys = sorted(by_issue.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_tr = int(n * train_frac)
    n_cal = int(n * cal_frac)
    train_eps = [ep for k in keys[:n_tr] for ep in by_issue[k]]
    cal_eps = [ep for k in keys[n_tr : n_tr + n_cal] for ep in by_issue[k]]
    test_eps = [ep for k in keys[n_tr + n_cal :] for ep in by_issue[k]]
    return train_eps, cal_eps, test_eps
