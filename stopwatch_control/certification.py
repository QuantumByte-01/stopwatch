"""Stage A Concordance + Stage B Two-Stage Nested Split-Tree Kelly-CACA Certification
and SQLite Workflow State Persistence.
"""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def max_admissible_bet(u_max: float, eps: float, interior_margin: float = 0.98) -> float:
    denom = u_max - eps
    if denom <= 0.0:
        raise ValueError(f"u_max ({u_max}) must exceed eps ({eps})")
    return interior_margin / denom


def compute_split_tree_aipw(
    triggered: bool,
    b1: int,
    p1: float,
    m1: float,
    stage1_action_on_ref: str,  # "NONE" | "HALT" | "REDIRECT"
    z_halt: Optional[int] = None,
    b2: int = 0,
    p2: float = 1.0,
    m2: float = 0.0,
    z_redir: Optional[int] = None,
    deadline_expired_s1: bool = False,
    deadline_expired_s2: bool = False,
) -> float:
    """Two-stage nested Split-Tree AIPW score with conservative deadline imputation."""
    if not triggered:
        return 0.0
    m1_c = float(np.clip(m1, 0.0, 1.0))
    if b1 == 0:
        return m1_c

    if stage1_action_on_ref == "NONE":
        w_val = 0.0
    elif stage1_action_on_ref == "HALT":
        w_val = 1.0 if (deadline_expired_s1 or z_halt is None) else float(z_halt)
    elif stage1_action_on_ref == "REDIRECT":
        m2_c = float(np.clip(m2, 0.0, 1.0))
        if b2 == 0:
            w_val = m2_c
        else:
            z_tilde = 1.0 if (deadline_expired_s2 or z_redir is None) else float(z_redir)
            w_val = m2_c + (z_tilde - m2_c) / p2
    else:
        raise ValueError(f"Unknown stage1_action_on_ref: {stage1_action_on_ref}")

    return m1_c + (w_val - m1_c) / p1


def _expected_log_wealth_stratum(lam: float, eps: float, p: float, mu: float, m: float) -> float:
    psi_0 = m
    psi_10 = m + (0.0 - m) / p
    psi_11 = m + (1.0 - m) / p
    f0 = 1.0 + lam * (eps - psi_0)
    f10 = 1.0 + lam * (eps - psi_10)
    f11 = 1.0 + lam * (eps - psi_11)
    if f0 <= 0.0 or f10 <= 0.0 or f11 <= 0.0:
        return -1e9
    return (
        (1.0 - p) * math.log(f0)
        + p * (1.0 - mu) * math.log(f10)
        + p * mu * math.log(f11)
    )


def solve_kelly_caca_allocation(
    stratum_weights: Sequence[float],
    stratum_costs: Sequence[float],
    stratum_mu: Sequence[float],
    stratum_m: Sequence[float],
    audit_budget_usd: float,
    eps: float,
    stage2_pmin: float = 1.0,
) -> Tuple[float, float, np.ndarray, float]:
    """Pre-cohort Kelly-Optimal Log-Wealth Floor & Propensity Optimizer."""
    w = np.asarray(stratum_weights, dtype=float)
    w = w / w.sum()
    c = np.asarray(stratum_costs, dtype=float)
    mu = np.clip(np.asarray(stratum_mu, dtype=float), 0.0, 1.0)
    m = np.clip(np.asarray(stratum_m, dtype=float), 0.0, 1.0)
    r = mu * (1.0 - m) ** 2 + (1.0 - mu) * (m ** 2) + 1e-4

    max_unif = min(1.0, audit_budget_usd / float(np.dot(w, c)))
    p_floor_grid = np.unique(np.concatenate([np.linspace(0.05, max(0.05, max_unif), 25), np.array([max_unif])]))

    best_growth = -1e18
    best_pmin = max_unif
    best_lam = 0.0
    best_p = np.full_like(c, max_unif)

    for pmin in p_floor_grid:
        if float(np.dot(w, c)) * pmin > audit_budget_usd + 1e-12:
            continue
        raw_ratio = np.sqrt(r / np.maximum(c, 1e-9))
        lo_k, hi_k = 0.0, 1e4
        for _ in range(45):
            mid = 0.5 * (lo_k + hi_k)
            if float(np.dot(w, c * np.clip(mid * raw_ratio, pmin, 1.0))) <= audit_budget_usd:
                lo_k = mid
            else:
                hi_k = mid
        p_vec = np.clip(lo_k * raw_ratio, pmin, 1.0)
        u_max = 1.0 / (pmin * stage2_pmin)
        lam_cap = max_admissible_bet(u_max, eps, interior_margin=0.98)
        for lam in np.linspace(0.05 * lam_cap, lam_cap, 24):
            g = sum(
                w[s] * _expected_log_wealth_stratum(float(lam), eps, float(p_vec[s]), float(mu[s]), float(m[s]))
                for s in range(len(c))
            )
            if g > best_growth:
                best_growth = g
                best_pmin = float(pmin)
                best_lam = float(lam)
                best_p = p_vec.copy()

    return best_pmin, best_lam, best_p, best_growth


def solve_fixed_bet_concave_allocation(
    stratum_weights: Sequence[float],
    stratum_costs: Sequence[float],
    stratum_q: Sequence[float],
    audit_budget_usd: float,
    lam: float,
    eps: float,
    p_min: float = 0.10,
) -> Tuple[np.ndarray, float]:
    """V5 Concave Fixed-Bet Log-Growth Allocator (keeps lambda frozen within epoch!).

    For IPS with fixed bet lam, a = lam / (1 + lam * eps), per-stratum expected log-growth is:
      g_s(p_s) = log(1 + lam * eps) + q_s * p_s * log(1 - a / p_s)
    which is strictly concave in p_s > a since g_s''(p_s) = -q_s * a^2 / (p_s * (p_s - a)^2) <= 0.
    Maximizes sum_s w_s * g_s(p_s) s.t. sum_s w_s * C_s * p_s <= audit_budget_usd, p_s in [p_lo, 1].
    """
    w = np.asarray(stratum_weights, dtype=float)
    w = w / w.sum()
    c = np.asarray(stratum_costs, dtype=float)
    q = np.clip(np.asarray(stratum_q, dtype=float), 1e-6, 1.0)
    a = lam / (1.0 + lam * eps)
    p_lo = max(p_min, a + 1e-4)

    # KKT condition: w_s * q_s * [log(1 - a/p_s) + a / (p_s - a)] = mu_dual * w_s * c_s
    # Note h(p) = log(1 - a/p) + a/(p - a) is strictly decreasing in p > a, mapping (a, inf) -> (inf, 0).
    def _h(p: float) -> float:
        return math.log(max(1.0 - a / p, 1e-12)) + a / max(p - a, 1e-12)

    def _p_for_dual(mu_dual: float) -> np.ndarray:
        out = np.empty_like(c)
        for s in range(len(c)):
            target = (mu_dual * c[s]) / q[s]
            if _h(1.0) >= target:
                out[s] = 1.0
            elif _h(p_lo) <= target:
                out[s] = p_lo
            else:
                lo, hi = p_lo, 1.0
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    if _h(mid) > target:
                        lo = mid
                    else:
                        hi = mid
                out[s] = 0.5 * (lo + hi)
        return out

    if float(np.dot(w, c * p_lo)) >= audit_budget_usd:
        p_opt = np.full_like(c, p_lo)
    elif float(np.dot(w, c)) <= audit_budget_usd:
        p_opt = np.ones_like(c)
    else:
        lo_m, hi_m = 0.0, 1e6
        for _ in range(50):
            mid = 0.5 * (lo_m + hi_m)
            if float(np.dot(w, c * _p_for_dual(mid))) > audit_budget_usd:
                lo_m = mid
            else:
                hi_m = mid
        p_opt = _p_for_dual(0.5 * (lo_m + hi_m))

    growth = float(
        sum(
            w[s] * (math.log(1.0 + lam * eps) + q[s] * p_opt[s] * math.log(max(1.0 - a / p_opt[s], 1e-12)))
            for s in range(len(c))
        )
    )
    return p_opt, growth


def outcome_conditioned_harm(
    controlled_passed: Optional[bool],
    trusted_exact_grader: bool,
) -> Optional[int]:
    """V5 Outcome-Conditioned Selective Auditing Identity.

    ONLY when trusted_exact_grader=True (e.g., hidden test suite / exact deterministic verifier):
      controlled_passed == True => Z_i = 1(Y^b=1, Y^pi=0) == 0 with ZERO reference continuation needed.
    Never activate with noisy proxies (local tests, semantic similarity, or neural confidence).
    """
    if not trusted_exact_grader:
        return None
    if controlled_passed is True:
        return 0
    return None


@dataclass
class StagedCertifier:
    """Manages Stage A (p1=1.0 Concordance) -> Stage B (Fixed-Bet Selective Auditing) epochs.

    V5 Default: n_candidates=1 (preselect one frozen candidate on dev data before confirmation)
    and freeze the betting mixture within each epoch to avoid adaptive-betting counterexamples.
    """

    eps: float = 0.03
    alpha: float = 0.05
    n_candidates: int = 1
    u_max: float = 1.0  # 1.0 in Stage A; 1/(pmin1*pmin2) in Stage B
    epoch: int = 1
    stage: str = "STAGE_A"  # "STAGE_A" | "STAGE_B"
    mixture_fracs: Tuple[float, ...] = (0.40, 0.70, 0.98)
    mixture_weights: Tuple[float, ...] = (0.15, 0.35, 0.50)
    alarm_log_thresh: float = math.log(20.0)
    alarm_drift_margin: float = 0.015

    log_wealth: np.ndarray = field(init=False)
    alarm_stat: np.ndarray = field(init=False)
    certified: np.ndarray = field(init=False)
    alarm_tripped: np.ndarray = field(init=False)
    n_cohorts: int = 0

    def __post_init__(self) -> None:
        self._init_epoch_state()

    def _init_epoch_state(self) -> None:
        self.lam_cap = max_admissible_bet(self.u_max, self.eps, interior_margin=0.98)
        self.lambdas = np.array([f * self.lam_cap for f in self.mixture_fracs], dtype=float)
        self.weights = np.array(self.mixture_weights, dtype=float)
        self.weights = self.weights / self.weights.sum()
        self.alpha_ek = (self.alpha * (2.0 ** (-self.epoch))) / float(self.n_candidates)
        self.log_thresh = math.log(1.0 / self.alpha_ek)
        self.eta_alarm = 0.85 / max(0.25 * (self.u_max - 1.0) + self.eps + self.alarm_drift_margin, 0.20)
        self.log_wealth = np.zeros((self.n_candidates, len(self.lambdas)), dtype=float)
        self.alarm_stat = np.zeros(self.n_candidates, dtype=float)
        self.certified = np.zeros(self.n_candidates, dtype=bool)
        self.alarm_tripped = np.zeros(self.n_candidates, dtype=bool)
        self.n_cohorts = 0

    def update_cohort(self, cohort_psi_means: Sequence[float]) -> Dict[str, np.ndarray]:
        psi = np.asarray(cohort_psi_means, dtype=float)
        self.n_cohorts += 1
        factors = np.maximum(1.0 + (self.eps - psi[:, None]) * self.lambdas[None, :], 1e-12)
        self.log_wealth += np.log(factors)

        max_lw = np.max(self.log_wealth, axis=1, keepdims=True)
        mix_lw = max_lw[:, 0] + np.log(np.sum(self.weights[None, :] * np.exp(self.log_wealth - max_lw), axis=1))
        self.certified |= (mix_lw >= self.log_thresh)

        alarm_fac = np.maximum(1.0 + self.eta_alarm * (psi - (self.eps + self.alarm_drift_margin)), 1e-12)
        self.alarm_stat = np.maximum(0.0, self.alarm_stat + np.log(alarm_fac))
        self.alarm_tripped |= (self.alarm_stat >= self.alarm_log_thresh)

        if bool(np.any(self.certified)) and self.stage == "STAGE_A":
            self.stage = "STAGE_B"

        return {
            "mix_log_wealth": mix_lw,
            "certified": self.certified.copy(),
            "alarm_tripped": self.alarm_tripped.copy(),
            "stage": self.stage,
        }

    def reset_for_new_epoch(self, new_u_max: float) -> None:
        """Withdraw live certificate on shift alarm and restart on fresh tasks with epoch+1."""
        self.epoch += 1
        self.u_max = new_u_max
        self.stage = "STAGE_A" if new_u_max <= 1.0001 else "STAGE_B"
        self._init_epoch_state()

    def to_dict(self) -> Dict[str, object]:
        return {
            "eps": self.eps,
            "alpha": self.alpha,
            "n_candidates": self.n_candidates,
            "u_max": self.u_max,
            "epoch": self.epoch,
            "stage": self.stage,
            "n_cohorts": self.n_cohorts,
            "log_wealth": self.log_wealth.tolist(),
            "alarm_stat": self.alarm_stat.tolist(),
            "certified": self.certified.tolist(),
            "alarm_tripped": self.alarm_tripped.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, object]) -> "StagedCertifier":
        obj = cls(
            eps=float(data["eps"]),
            alpha=float(data["alpha"]),
            n_candidates=int(data["n_candidates"]),
            u_max=float(data["u_max"]),
            epoch=int(data["epoch"]),
            stage=str(data["stage"]),
        )
        obj.n_cohorts = int(data["n_cohorts"])
        obj.log_wealth = np.asarray(data["log_wealth"], dtype=float)
        obj.alarm_stat = np.asarray(data["alarm_stat"], dtype=float)
        obj.certified = np.asarray(data["certified"], dtype=bool)
        obj.alarm_tripped = np.asarray(data["alarm_tripped"], dtype=bool)
        return obj


class WorkflowStateStore:
    """SQLite persistence keyed by hash(framework, base_model, tool_schema)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS certifier_state (
                workflow_key TEXT PRIMARY KEY,
                state_json TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    @staticmethod
    def make_key(framework: str, base_model: str, tool_schema: str = "", policy_sig: str = "") -> str:
        raw = f"{framework}|{base_model}|{tool_schema}|{policy_sig}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def save(self, workflow_key: str, certifier: StagedCertifier) -> None:
        payload = json.dumps(certifier.to_dict())
        self._conn.execute(
            "INSERT OR REPLACE INTO certifier_state (workflow_key, state_json) VALUES (?, ?)",
            (workflow_key, payload),
        )
        self._conn.commit()

    def load(self, workflow_key: str) -> Optional[StagedCertifier]:
        row = self._conn.execute(
            "SELECT state_json FROM certifier_state WHERE workflow_key = ?",
            (workflow_key,),
        ).fetchone()
        if row is None:
            return None
        return StagedCertifier.from_dict(json.loads(row[0]))

    def close(self) -> None:
        self._conn.close()
