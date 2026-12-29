"""Normalized AgentStep schema, checkpoints, and 3-action control decisions."""

from __future__ import annotations

import hashlib
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


class ControlAction(str, Enum):
    CONTINUE = "CONTINUE"
    VERIFY = "VERIFY"
    HALT = "HALT"
    REDIRECT = "REDIRECT"
    RESTART = "RESTART"


class RedirectMode(str, Enum):
    APPEND_TAIL = "APPEND_TAIL_REDIRECT"
    CACHED_BASE_OVERLAY = "CACHED_BASE_OVERLAY_RESTART"


class FailureTemplate(str, Enum):
    REPEATED_FAILED_HYPOTHESIS = "REPEATED_FAILED_HYPOTHESIS"
    REDUNDANT_SEARCH = "REDUNDANT_SEARCH"
    CONTEXT_OVERLOAD = "CONTEXT_OVERLOAD"
    VERIFICATION_LOOP = "VERIFICATION_LOOP"


TEMPLATE_NUDGES: Dict[FailureTemplate, str] = {
    FailureTemplate.REPEATED_FAILED_HYPOTHESIS: (
        "[STOPWATCH REDIRECT] You repeated an unsuccessful hypothesis across steps {steps}. "
        "Do not repeat the same edit/command. State the root cause briefly and test a distinct hypothesis."
    ),
    FailureTemplate.REDUNDANT_SEARCH: (
        "[STOPWATCH REDIRECT] Recent retrieval steps {steps} returned redundant evidence. "
        "Synthesize what is established, identify the single missing fact, and query a different entity or source."
    ),
    FailureTemplate.CONTEXT_OVERLOAD: (
        "[STOPWATCH REDIRECT] Context is saturated after steps {steps}. "
        "Focus strictly on the pinned verified state and remaining failing check."
    ),
    FailureTemplate.VERIFICATION_LOOP: (
        "[STOPWATCH REDIRECT] Verification has stabilized across steps {steps}. "
        "Finalize and commit the verified artifact without further redundant checks."
    ),
}


@dataclass(frozen=True)
class ActionRecord:
    tool_name: str
    args_text: str = ""
    thought_text: str = ""


@dataclass(frozen=True)
class ObsRecord:
    text: str
    is_error: bool = False
    exit_code: Optional[int] = None


@dataclass(frozen=True)
class StateSnapshot:
    step_idx: int
    artifact_text: str
    artifact_hash: str
    verified_pass: bool = False
    quality_score: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StatusVector:
    exit_code: int = 0
    is_error: bool = False
    tests_passed: Optional[bool] = None
    modified_files: int = 0
    has_nonempty_draft: bool = False
    extra: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PriceLedger:
    uncached_write_tok: int = 0
    cached_read_tok: int = 0
    output_tok: int = 0
    step_usd: float = 0.0
    latency_ms: float = 0.0


@dataclass(frozen=True)
class AgentStep:
    task_id: str
    workflow: str  # "swe" | "rag" | "debate" | custom
    goal: str
    step_idx: int
    max_steps: int
    action: ActionRecord
    observation: ObsRecord
    draft_output: str = ""
    status: StatusVector = field(default_factory=StatusVector)
    cost: PriceLedger = field(default_factory=PriceLedger)
    artifact_mode: str = "git_diff"


@dataclass(frozen=True)
class ControlDecision:
    action: ControlAction
    step_idx: int
    commit_step_idx: Optional[int] = None
    commit_artifact: Optional[str] = None
    redirect_mode: Optional[RedirectMode] = None
    redirect_template: Optional[FailureTemplate] = None
    redirect_message: Optional[str] = None
    evidence_steps: Tuple[int, ...] = ()
    audit_requested: bool = False
    audit_propensity: float = 1.0
    reason: str = ""
    scores: Dict[str, float] = field(default_factory=dict)
    verify_test_id: Optional[str] = None
    verify_candidate_steps: Tuple[int, ...] = ()
    selected_candidate_prob: Optional[float] = None
    rerank_value: Optional[float] = None
    expand_value: Optional[float] = None


def normalize_artifact(text: str, mode: str = "git_diff") -> str:
    """Deterministic artifact normalization for exact one-sided concordance hashing."""
    s = text.replace("\r\n", "\n").strip()
    if mode == "rag_answer":
        s = re.sub(r"\s+", " ", s.lower())
    return s


def artifact_sha256(text: str, mode: str = "git_diff") -> str:
    return hashlib.sha256(normalize_artifact(text, mode=mode).encode("utf-8")).hexdigest()


def stage_a_concordance_check(halt_artifact: str, terminal_artifact: str, mode: str = "git_diff") -> Optional[int]:
    """Exact one-sided concordance identity: identical normalized artifacts => Z_i == 0."""
    if artifact_sha256(halt_artifact, mode=mode) == artifact_sha256(terminal_artifact, mode=mode):
        return 0
    return None


def snapshot_git_diff_non_mutating(repo_dir: str | Path) -> str:
    """Capture unified git diff against HEAD using a temporary GIT_INDEX_FILE (zero repo mutation)."""
    repo = Path(repo_dir)
    with tempfile.NamedTemporaryFile(prefix="stopwatch_idx_", delete=False) as tf:
        tmp_idx = Path(tf.name)
    try:
        tmp_idx.unlink(missing_ok=True)
        env = {"GIT_INDEX_FILE": str(tmp_idx)}
        subprocess.run(
            ["git", "-C", str(repo), "read-tree", "HEAD"],
            env=env,
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "add", "-A"],
            env=env,
            check=True,
            capture_output=True,
        )
        res = subprocess.run(
            ["git", "-C", str(repo), "diff", "--cached", "HEAD"],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )
        return res.stdout
    finally:
        tmp_idx.unlink(missing_ok=True)


class CheckpointRingBuffer:
    """Tracks recorded intermediate artifacts and selects best checkpoint sigma* <= t."""

    def __init__(self, artifact_mode: str = "git_diff", max_size: int = 128) -> None:
        self.artifact_mode = artifact_mode
        self.max_size = max_size
        self._snapshots: List[StateSnapshot] = []
        self._seen_hashes: Dict[str, int] = {}
        self._hash_pass_counts: Dict[str, int] = {}
        self._hash_fail_counts: Dict[str, int] = {}

    def record(
        self,
        step_idx: int,
        artifact_text: str,
        verified_pass: bool = False,
        quality_score: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
        tests_passed: Optional[bool] = None,
    ) -> StateSnapshot:
        h = artifact_sha256(artifact_text, mode=self.artifact_mode)
        snap = StateSnapshot(
            step_idx=step_idx,
            artifact_text=artifact_text,
            artifact_hash=h,
            verified_pass=verified_pass,
            quality_score=quality_score,
            metadata=dict(metadata or {}),
        )
        self._snapshots.append(snap)
        self._seen_hashes[h] = self._seen_hashes.get(h, 0) + 1
        if verified_pass or tests_passed is True:
            self._hash_pass_counts[h] = self._hash_pass_counts.get(h, 0) + 1
        if tests_passed is False:
            self._hash_fail_counts[h] = self._hash_fail_counts.get(h, 0) + 1
        if len(self._snapshots) > self.max_size:
            self._snapshots.pop(0)
        return snap

    def is_artifact_flaky(self, artifact_hash: str) -> bool:
        return (
            self._hash_pass_counts.get(artifact_hash, 0) > 0
            and self._hash_fail_counts.get(artifact_hash, 0) > 0
        )

    def consecutive_verified_pass_streak(self) -> int:
        if not self._snapshots:
            return 0
        last = self._snapshots[-1]
        if not last.artifact_text.strip() or not last.verified_pass:
            return 0
        last_h = last.artifact_hash
        streak = 0
        for s in reversed(self._snapshots):
            if s.artifact_hash == last_h and s.verified_pass:
                streak += 1
            else:
                break
        return streak

    @property
    def unique_hash_count(self) -> int:
        return len(self._seen_hashes)

    @property
    def unique_nonempty_hash_count(self) -> int:
        return len({s.artifact_hash for s in self._snapshots if s.artifact_text.strip()})

    def consecutive_identical_streak(self) -> int:
        if not self._snapshots:
            return 0
        last_h = self._snapshots[-1].artifact_hash
        streak = 0
        for s in reversed(self._snapshots):
            if s.artifact_hash == last_h:
                streak += 1
            else:
                break
        return streak

    def best_checkpoint(self, neural_scores: Optional[Dict[int, float]] = None) -> Optional[StateSnapshot]:
        """Select highest-value snapshot: cleanly verified first, then verified_pass, then neural/quality score, then latest."""
        nonempty = [s for s in self._snapshots if s.artifact_text.strip()]
        pool = nonempty if nonempty else self._snapshots
        if not pool:
            return None
        if neural_scores is not None and len(neural_scores) > 0:
            # Propagate neural scores by artifact hash and never fall back to unscaled quality_score
            hash_scores: Dict[str, float] = {}
            for s in pool:
                if s.step_idx in neural_scores:
                    sc = float(neural_scores[s.step_idx])
                    if s.artifact_hash not in hash_scores or sc > hash_scores[s.artifact_hash]:
                        hash_scores[s.artifact_hash] = sc
            return max(
                pool,
                key=lambda s: (
                    int(s.verified_pass and not self.is_artifact_flaky(s.artifact_hash)),
                    int(s.verified_pass),
                    float(neural_scores[s.step_idx]) if s.step_idx in neural_scores else hash_scores.get(s.artifact_hash, 0.0),
                    s.step_idx,
                ),
            )
        return max(
            pool,
            key=lambda s: (
                int(s.verified_pass and not self.is_artifact_flaky(s.artifact_hash)),
                int(s.verified_pass),
                s.quality_score,
                s.step_idx,
            ),
        )

    @property
    def history(self) -> List[StateSnapshot]:
        return list(self._snapshots)
