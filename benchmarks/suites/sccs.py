"""Self-Controlled Case Series (SCCS) benchmark suite with exact conditional Poisson MLE.

Evaluates two forward-causal SCCS scenarios pinned to ``dgp_version = 3``:

1. ``clean``: Satisfies all standard SCCS assumptions (``true_irr = 2.5``).
2. ``event_deferral``: Adds forward-in-time event->exposure deferral
   (``days = 14, rr = 0.10``), inducing the classic pre-exposure dip diagnostic.

For each scenario, an exact within-person conditional Poisson sufficient-statistic MLE
is fit strictly on OMOP CDM tables (``observation_period``, ``drug_exposure`` +
``concept_ancestor``, ``condition_occurrence``) and benchmarked against
``OracleHandle.true_irr()``.
"""

from __future__ import annotations

import math
import time
from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import norm

import omopsim as osim
from benchmarks._common import (
    PINNED_DGP_VERSION,
    SeedMetric,
    SuiteSummary,
    normalize_seeds,
    summarize_seed_metrics,
)

_Z_95: float = float(norm.ppf(0.975))

__all__ = ["ConditionalSccsResult", "fit_conditional_poisson_sccs", "run_sccs_bench"]


@dataclass(frozen=True, slots=True)
class ConditionalSccsResult:
    """Exact within-person conditional Poisson SCCS estimate."""

    log_irr: float
    se_log_irr: float
    irr: float
    ci_95_low: float
    ci_95_high: float
    n_informative_cases: int
    events_exposed: int
    events_unexposed: int


def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals.sort()
    merged: list[tuple[int, int]] = [intervals[0]]
    for lo, hi in intervals[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1:
            if hi > prev_hi:
                merged[-1] = (prev_lo, hi)
        else:
            merged.append((lo, hi))
    return merged


def _day_in_merged(day: int, starts: list[int], merged: list[tuple[int, int]]) -> bool:
    idx = bisect_right(starts, day) - 1
    return idx >= 0 and day <= merged[idx][1]


def _subtract_intervals(
    base: list[tuple[int, int]],
    remove: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    """Subtract sorted, disjoint inclusive ``remove`` intervals from ``base``."""
    if not base or not remove:
        return list(base)
    out: list[tuple[int, int]] = []
    r_idx = 0
    n_rem = len(remove)
    for lo, hi in base:
        cur = lo
        while r_idx < n_rem and remove[r_idx][1] < cur:
            r_idx += 1
        j = r_idx
        while j < n_rem and remove[j][0] <= hi:
            r_lo, r_hi = remove[j]
            if r_lo > cur:
                out.append((cur, r_lo - 1))
            cur = max(cur, r_hi + 1)
            if cur > hi:
                break
            j += 1
        if cur <= hi:
            out.append((cur, hi))
    return out


def fit_conditional_poisson_sccs(
    con: duckdb.DuckDBPyConnection,
    *,
    exposure_ingredient_id: int,
    outcome_concept_id: int,
    risk_window_days: tuple[int, int],
    exclude_window_days: tuple[int, int] | None = None,
) -> ConditionalSccsResult:
    """Fit the exact within-person conditional Poisson SCCS MLE from CDM tables.

    Conditioned on each case's total observed events ``n_i = y_{i1} + y_{i0}``,
    ``y_{i1} | n_i ~ Binomial(n_i, sigmoid(beta + log(d_{i1} / d_{i0})))`` where
    ``d_{i1}`` and ``d_{i0}`` are exposed and unexposed observed person-days. The
    globally concave score equation ``sum(y_{i1}) = sum(n_i * p_i(beta))`` is solved
    to machine precision via Brent root-finding, and ``SE(beta_hat)`` is obtained from
    the exact observed Fisher information ``sum(n_i * p_i * (1 - p_i))``.

    Args:
        con: DuckDB connection with CDM tables in schema ``main``.
        exposure_ingredient_id: Standard RxNorm ingredient ``concept_id`` matched via
            ``concept_ancestor`` onto ``drug_exposure`` (avoiding 30-day ``drug_era``
            collapse when ``exposure_min_gap_days < 30``).
        outcome_concept_id: Standard SNOMED ``condition_concept_id`` in
            ``condition_occurrence``.
        risk_window_days: Inclusive ``(start_day, end_day)`` relative to each
            ``drug_exposure_start_date``.
        exclude_window_days: Optional window (e.g. primary causal risk window when
            evaluating a pre-exposure diagnostic) subtracted from both the queried
            risk window and the unexposed reference baseline.

    Returns:
        :class:`ConditionalSccsResult` with exact MLE log-IRR, Fisher SE, IRR, and 95% CI.
    """
    rw_start, rw_end = risk_window_days

    outcome_rows = con.execute(
        f"""
        SELECT
            co.person_id::BIGINT AS person_id,
            DATE_DIFF('day', DATE '1970-01-01', co.condition_start_date)::INTEGER AS ev_day
        FROM condition_occurrence co
        WHERE co.condition_concept_id = {outcome_concept_id}
        ORDER BY co.person_id, ev_day
        """
    ).fetchall()

    events_by_pid: dict[int, list[int]] = {}
    for pid_raw, ev_day_raw in outcome_rows:
        events_by_pid.setdefault(int(pid_raw), []).append(int(ev_day_raw))

    if not events_by_pid:
        nan = float("nan")
        return ConditionalSccsResult(
            log_irr=nan,
            se_log_irr=nan,
            irr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            n_informative_cases=0,
            events_exposed=0,
            events_unexposed=0,
        )

    obs_rows = con.execute(
        f"""
        WITH cases AS (
            SELECT DISTINCT person_id
            FROM condition_occurrence
            WHERE condition_concept_id = {outcome_concept_id}
        )
        SELECT
            op.person_id::BIGINT AS person_id,
            DATE_DIFF('day', DATE '1970-01-01', op.observation_period_start_date)::INTEGER
                AS op_start,
            DATE_DIFF('day', DATE '1970-01-01', op.observation_period_end_date)::INTEGER
                AS op_end
        FROM observation_period op
        JOIN cases c ON c.person_id = op.person_id
        ORDER BY op.person_id, op_start
        """
    ).fetchall()

    obs_by_pid: dict[int, list[tuple[int, int]]] = {}
    for pid_raw, lo_raw, hi_raw in obs_rows:
        lo, hi = int(lo_raw), int(hi_raw)
        if hi >= lo:
            obs_by_pid.setdefault(int(pid_raw), []).append((lo, hi))

    exp_rows = con.execute(
        f"""
        WITH cases AS (
            SELECT DISTINCT person_id
            FROM condition_occurrence
            WHERE condition_concept_id = {outcome_concept_id}
        )
        SELECT DISTINCT
            de.person_id::BIGINT AS person_id,
            DATE_DIFF('day', DATE '1970-01-01', de.drug_exposure_start_date)::INTEGER AS exp_day
        FROM drug_exposure de
        JOIN concept_ancestor ca
          ON ca.descendant_concept_id = de.drug_concept_id
         AND ca.ancestor_concept_id = {exposure_ingredient_id}
        JOIN cases c ON c.person_id = de.person_id
        ORDER BY person_id, exp_day
        """
    ).fetchall()

    exp_by_pid: dict[int, list[int]] = {}
    for pid_raw, exp_day_raw in exp_rows:
        exp_by_pid.setdefault(int(pid_raw), []).append(int(exp_day_raw))

    offsets: list[float] = []
    n_totals: list[int] = []
    total_y1 = 0
    total_y0 = 0

    for pid, ev_days in events_by_pid.items():
        raw_obs = obs_by_pid.get(pid)
        if not raw_obs:
            continue
        obs_merged = _merge_intervals(list(raw_obs))
        obs_starts = [iv[0] for iv in obs_merged]
        total_obs_days = sum(hi - lo + 1 for lo, hi in obs_merged)
        if total_obs_days <= 0:
            continue

        clipped_exp: list[tuple[int, int]] = []
        clipped_excl: list[tuple[int, int]] = []
        for exp_day in exp_by_pid.get(pid, ()):
            w_lo = exp_day + rw_start
            w_hi = exp_day + rw_end
            for op_lo, op_hi in obs_merged:
                lo = max(op_lo, w_lo)
                hi = min(op_hi, w_hi)
                if lo <= hi:
                    clipped_exp.append((lo, hi))
            if exclude_window_days is not None:
                e_lo = exp_day + exclude_window_days[0]
                e_hi = exp_day + exclude_window_days[1]
                for op_lo, op_hi in obs_merged:
                    lo = max(op_lo, e_lo)
                    hi = min(op_hi, e_hi)
                    if lo <= hi:
                        clipped_excl.append((lo, hi))

        excl_merged = _merge_intervals(clipped_excl)
        excl_starts = [iv[0] for iv in excl_merged]
        raw_exp_merged = _merge_intervals(clipped_exp)
        exp_merged = (
            _subtract_intervals(raw_exp_merged, excl_merged) if excl_merged else raw_exp_merged
        )
        exp_starts = [iv[0] for iv in exp_merged]
        d1 = sum(hi - lo + 1 for lo, hi in exp_merged)
        d_excl = sum(hi - lo + 1 for lo, hi in excl_merged)
        d0 = total_obs_days - d1 - d_excl
        if d1 <= 0 or d0 <= 0:
            continue

        y1 = 0
        y0 = 0
        for ev_day in ev_days:
            if not _day_in_merged(ev_day, obs_starts, obs_merged):
                continue
            if excl_merged and _day_in_merged(ev_day, excl_starts, excl_merged):
                continue
            if exp_merged and _day_in_merged(ev_day, exp_starts, exp_merged):
                y1 += 1
            else:
                y0 += 1

        n_i = y1 + y0
        if n_i <= 0:
            continue

        offsets.append(math.log(float(d1) / float(d0)))
        n_totals.append(n_i)
        total_y1 += y1
        total_y0 += y0

    n_inf = len(offsets)
    if n_inf == 0:
        nan = float("nan")
        return ConditionalSccsResult(
            log_irr=nan,
            se_log_irr=nan,
            irr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            n_informative_cases=0,
            events_exposed=0,
            events_unexposed=0,
        )

    if total_y1 == 0:
        return ConditionalSccsResult(
            log_irr=float("-inf"),
            se_log_irr=float("nan"),
            irr=0.0,
            ci_95_low=0.0,
            ci_95_high=float("nan"),
            n_informative_cases=n_inf,
            events_exposed=0,
            events_unexposed=total_y0,
        )
    if total_y0 == 0:
        return ConditionalSccsResult(
            log_irr=float("inf"),
            se_log_irr=float("nan"),
            irr=float("inf"),
            ci_95_low=float("nan"),
            ci_95_high=float("inf"),
            n_informative_cases=n_inf,
            events_exposed=total_y1,
            events_unexposed=0,
        )

    off_arr = np.asarray(offsets, dtype=np.float64)
    n_arr = np.asarray(n_totals, dtype=np.float64)
    target_sum = float(total_y1)

    def score(beta: float) -> float:
        return target_sum - float(np.sum(n_arr * expit(beta + off_arr)))

    lo = -1.0
    while score(lo) <= 0.0 and lo > -700.0:
        lo *= 2.0
    hi = 1.0
    while score(hi) >= 0.0 and hi < 700.0:
        hi *= 2.0
    beta_hat = float(brentq(score, lo, hi, xtol=1e-12, rtol=1e-12))
    p_hat = np.asarray(expit(beta_hat + off_arr), dtype=np.float64)
    fisher_info = float(np.sum(n_arr * p_hat * (1.0 - p_hat)))
    se_beta = 1.0 / math.sqrt(fisher_info) if fisher_info > 0.0 else float("nan")
    ci_lo = math.exp(beta_hat - _Z_95 * se_beta) if math.isfinite(se_beta) else float("nan")
    ci_hi = math.exp(beta_hat + _Z_95 * se_beta) if math.isfinite(se_beta) else float("nan")
    return ConditionalSccsResult(
        log_irr=beta_hat,
        se_log_irr=se_beta,
        irr=math.exp(beta_hat),
        ci_95_low=ci_lo,
        ci_95_high=ci_hi,
        n_informative_cases=n_inf,
        events_exposed=total_y1,
        events_unexposed=total_y0,
    )


def _run_scenario(
    *,
    scenario_name: str,
    sccs_cfg: osim.SccsScenarioConfig,
    seed: int,
    n: int,
    metrics: dict[str, float],
    meta: dict[str, Any],
) -> tuple[str, int]:
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2018-01-01", "2023-12-31")),
        clinical=osim.ClinicalModel.general_population(sccs=sccs_cfg),
        site=osim.SiteProfile.preset("linked"),
        dgp_version=PINNED_DGP_VERSION,
        seed=seed,
    )

    with sim.generate(oracle=True) as run:
        assert run.oracle is not None
        dgp_ver = run.oracle.dgp_version()
        fingerprint = run.fingerprint
        truth = run.oracle.true_irr()
        pre_truth = run.oracle.true_irr(risk_window_days=(-14, -1))

        con = run.to_duckdb(":memory:", materialize=False)
        try:
            est = fit_conditional_poisson_sccs(
                con,
                exposure_ingredient_id=truth.exposure_ingredient_concept_id,
                outcome_concept_id=truth.outcome_concept_id,
                risk_window_days=truth.risk_window_days,
            )
            pre_est = fit_conditional_poisson_sccs(
                con,
                exposure_ingredient_id=truth.exposure_ingredient_concept_id,
                outcome_concept_id=truth.outcome_concept_id,
                risk_window_days=(-14, -1),
                exclude_window_days=truth.risk_window_days,
            )
        finally:
            con.close()

    bias = est.log_irr - truth.true_log_irr
    covered = (
        1.0
        if (
            math.isfinite(est.ci_95_low)
            and math.isfinite(est.ci_95_high)
            and est.ci_95_low <= truth.true_irr <= est.ci_95_high
        )
        else (0.0 if math.isfinite(est.log_irr) and math.isfinite(est.se_log_irr) else float("nan"))
    )

    metrics[f"{scenario_name}_true_irr"] = truth.true_irr
    metrics[f"{scenario_name}_est_irr"] = est.irr
    metrics[f"{scenario_name}_log_irr_bias"] = bias
    metrics[f"{scenario_name}_abs_log_irr_error"] = abs(bias)
    metrics[f"{scenario_name}_se_log_irr"] = est.se_log_irr
    metrics[f"{scenario_name}_ci_95_coverage"] = covered
    metrics[f"{scenario_name}_pre_exposure_true_irr"] = pre_truth.true_irr
    metrics[f"{scenario_name}_pre_exposure_est_irr"] = pre_est.irr
    metrics[f"{scenario_name}_n_informative_cases"] = float(est.n_informative_cases)

    meta[f"{scenario_name}_fingerprint"] = fingerprint
    meta[f"{scenario_name}_active_violations"] = list(truth.active_violations)
    meta[f"{scenario_name}_events_exposed"] = est.events_exposed
    meta[f"{scenario_name}_events_unexposed"] = est.events_unexposed
    return fingerprint, dgp_ver


def _run_single_seed(
    seed: int,
    n: int,
    *,
    true_irr: float,
    deferral_days: int,
    deferral_rr: float,
) -> SeedMetric:
    clean_cfg = osim.SccsScenarioConfig.clean(
        true_irr=true_irr,
        exposure_annual_rate=0.60,
        baseline_outcome_annual_rate=0.015,
        risk_window_days=(1, 28),
    )
    defer_cfg = clean_cfg.with_event_deferral(days=deferral_days, rr=deferral_rr)

    metrics: dict[str, float] = {}
    meta: dict[str, Any] = {}

    fp_clean, dgp_ver = _run_scenario(
        scenario_name="clean",
        sccs_cfg=clean_cfg,
        seed=seed,
        n=n,
        metrics=metrics,
        meta=meta,
    )
    _run_scenario(
        scenario_name="event_deferral",
        sccs_cfg=defer_cfg,
        seed=seed,
        n=n,
        metrics=metrics,
        meta=meta,
    )

    return SeedMetric(
        seed=seed,
        n=n,
        fingerprint=fp_clean,
        dgp_version=dgp_ver,
        metrics=metrics,
        metadata=meta,
    )


def run_sccs_bench(
    seeds: Sequence[int] = (1, 2, 3),
    n: int = 4_000,
    *,
    true_irr: float = 2.5,
    deferral_days: int = 14,
    deferral_rr: float = 0.10,
) -> SuiteSummary:
    """Run the Self-Controlled Case Series (SCCS) benchmark suite across repeated seeds.

    Args:
        seeds: Non-empty sequence of deterministic simulation seeds.
        n: Synthetic population size per seed.
        true_irr: Structural cause-specific IRR during ``[1, 28]`` days post-exposure.
        deferral_days: Post-event exposure deferral window in days (default ``14``).
        deferral_rr: Exposure rate multiplier during deferral window (default ``0.10``).

    Returns:
        Aggregated :class:`SuiteSummary` pinned to ``dgp_version = 3``.
    """
    norm_seeds = normalize_seeds(seeds)
    t0 = time.perf_counter()
    per_seed = tuple(
        _run_single_seed(
            s,
            n,
            true_irr=true_irr,
            deferral_days=deferral_days,
            deferral_rr=deferral_rr,
        )
        for s in norm_seeds
    )
    elapsed = time.perf_counter() - t0
    return SuiteSummary(
        suite="sccs",
        description=(
            "Self-Controlled Case Series (linked site): exact within-person conditional "
            "Poisson MLE on clean (true_irr=2.5) vs event_deferral (days=14, rr=0.10) "
            "benchmarked against OracleHandle.true_irr()."
        ),
        dgp_version=PINNED_DGP_VERSION,
        n=n,
        seeds=norm_seeds,
        summary=summarize_seed_metrics(per_seed),
        per_seed=per_seed,
        elapsed_seconds=elapsed,
        config={
            "site": "linked",
            "true_irr": true_irr,
            "risk_window_days": [1, 28],
            "deferral_days": deferral_days,
            "deferral_rr": deferral_rr,
        },
    )
