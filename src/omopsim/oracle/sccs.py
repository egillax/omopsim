"""Forward-causal Self-Controlled Case Series (SCCS) analytical ground-truth queries.

Evaluates exact within-person cause-specific incidence rate ratios (IRR), active
assumption violation diagnostics, and Layer-1 biological case/exposure summaries
strictly from ``oracle_metadata.parquet``, ``oracle_person.parquet``,
``oracle_disease_onset.parquet``, and ``oracle_treatment.parquet``.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pyarrow.parquet as pq

from omopsim._errors import SpecificationError
from omopsim._spec import sql_path as _sql_path
from omopsim.clinical import SccsScenarioConfig
from omopsim.oracle.epi import _parse_spec_calendar

_EPOCH = date(1970, 1, 1)

__all__ = [
    "SccsTruthReport",
    "compute_true_irr",
]


@dataclass(frozen=True, slots=True)
class SccsTruthReport:
    """Exact Layer-1 forward-causal SCCS ground-truth report for a queried risk window."""

    enabled: bool
    exposure_drug_concept_id: int
    exposure_ingredient_concept_id: int
    outcome_concept_id: int
    risk_window_days: tuple[int, int]
    true_irr: float
    true_log_irr: float
    assumptions_satisfied: bool
    active_violations: tuple[str, ...]
    n_cases: int
    n_outcome_events: int
    n_exposures: int
    empirical_biological_irr: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this SCCS truth report to a plain JSON-friendly dictionary."""
        return {
            "enabled": self.enabled,
            "exposure_drug_concept_id": self.exposure_drug_concept_id,
            "exposure_ingredient_concept_id": self.exposure_ingredient_concept_id,
            "outcome_concept_id": self.outcome_concept_id,
            "risk_window_days": [self.risk_window_days[0], self.risk_window_days[1]],
            "true_irr": self.true_irr,
            "true_log_irr": self.true_log_irr,
            "assumptions_satisfied": self.assumptions_satisfied,
            "active_violations": list(self.active_violations),
            "n_cases": self.n_cases,
            "n_outcome_events": self.n_outcome_events,
            "n_exposures": self.n_exposures,
            "empirical_biological_irr": self.empirical_biological_irr,
        }


def _read_sccs_metadata(oracle_dir: Path) -> tuple[str, SccsScenarioConfig]:
    meta_path = oracle_dir / "oracle_metadata.parquet"
    if not meta_path.is_file():
        raise FileNotFoundError(f"oracle_metadata.parquet not found in {oracle_dir}")
    meta = pq.read_table(meta_path, columns=["spec_json"])
    if meta.num_rows == 0:
        raise SpecificationError(f"oracle_metadata.parquet in {oracle_dir} is empty")
    spec_json = str(meta.column("spec_json").to_pylist()[0])
    try:
        payload = json.loads(spec_json)
        raw_sccs = (payload.get("clinical") or {}).get("sccs") or {}
        sccs_cfg = SccsScenarioConfig.from_spec_dict(raw_sccs)
    except SpecificationError:
        raise
    except Exception as exc:
        raise SpecificationError(
            f"Unable to parse clinical.sccs from oracle spec_json: {exc}"
        ) from exc
    return spec_json, sccs_cfg


def _validate_risk_window(
    risk_window_days: tuple[int, int] | None,
    sccs: SccsScenarioConfig,
) -> tuple[tuple[int, int], float]:
    rw_start = sccs.risk_window_start_days
    rw_end = sccs.risk_window_end_days
    if risk_window_days is None:
        return (rw_start, rw_end), float(sccs.true_irr)

    if isinstance(risk_window_days, (str, bytes)) or len(risk_window_days) != 2:
        raise SpecificationError(
            "risk_window_days must be a (start_day, end_day) 2-tuple of integers"
        )
    q_start, q_end = risk_window_days
    if isinstance(q_start, bool) or not isinstance(q_start, int):
        raise SpecificationError(f"risk_window_days[0] must be an integer, got {q_start!r}")
    if isinstance(q_end, bool) or not isinstance(q_end, int):
        raise SpecificationError(f"risk_window_days[1] must be an integer, got {q_end!r}")
    if q_start > q_end:
        raise SpecificationError(
            f"risk_window_days start ({q_start}) must not exceed end ({q_end})"
        )

    # Exact match or sub-interval of the active causal risk window
    if q_start >= rw_start and q_end <= rw_end:
        return (q_start, q_end), float(sccs.true_irr)

    # Strictly disjoint from the active causal risk window (e.g. washout or pre-exposure)
    if q_end < rw_start or q_start > rw_end:
        return (q_start, q_end), 1.0

    # Partial overlap mixes exposed & unexposed hazards (no single constant IRR)
    raise SpecificationError(
        f"Queried risk_window_days=({q_start}, {q_end}) partially overlaps the true SCCS "
        f"risk window ({rw_start}, {rw_end}); a partially overlapping window mixes exposed "
        "and unexposed risk rates and has no single constant IRR"
    )


def _detect_active_violations(sccs: SccsScenarioConfig) -> tuple[str, ...]:
    violations: list[str] = []
    if sccs.event_exposure_deferral_days > 0 and abs(sccs.event_exposure_deferral_rr - 1.0) > 1e-12:
        violations.append("event_exposure_deferral")
    if abs(sccs.post_event_contraindication_rr - 1.0) > 1e-12:
        violations.append("post_event_contraindication")
    if abs(sccs.post_event_mortality_log_hr) > 1e-12 and sccs.post_event_mortality_days > 0:
        violations.append("event_dependent_observation")
    if abs(sccs.seasonality_amp_exposure) > 1e-12 and abs(sccs.seasonality_amp_outcome) > 1e-12:
        violations.append("dual_seasonality")
    return tuple(violations)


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


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 709.0 else 1.0
    ex = math.exp(x) if x > -709.0 else 0.0
    return ex / (1.0 + ex)


def _solve_conditional_poisson_irr(
    informative_cases: list[tuple[int, float]],
    total_y_in: int,
    total_n: int,
) -> float | None:
    """Solve the exact 1D within-person conditional Poisson MLE for ``theta = exp(beta)``.

    Solves the strictly monotone score equation::

        sum_i y_{i,in} = sum_i n_i * sigmoid(beta + log(T_{i,in} / T_{i,out}))

    over informative cases (``T_{i,in} > 0``, ``T_{i,out} > 0``, ``n_i > 0``) via exact
    bisection in ``beta = log(theta)``.
    """
    if not informative_cases or total_n <= 0:
        return None
    if total_y_in <= 0:
        return 0.0
    if total_y_in >= total_n:
        return math.inf

    target = float(total_y_in)

    def g(beta: float) -> float:
        return sum(n_i * _sigmoid(beta + off_i) for n_i, off_i in informative_cases) - target

    lo = -1.0
    while g(lo) > 0.0 and lo > -700.0:
        lo *= 2.0
    hi = 1.0
    while g(hi) < 0.0 and hi < 700.0:
        hi *= 2.0

    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if hi - lo <= 1e-13 * max(1.0, abs(mid)):
            break
        val = g(mid)
        if val == 0.0:
            lo = hi = mid
            break
        if val < 0.0:
            lo = mid
        else:
            hi = mid

    return float(math.exp(0.5 * (lo + hi)))


def compute_true_irr(
    oracle_dir: Path,
    *,
    risk_window_days: tuple[int, int] | None = None,
) -> SccsTruthReport:
    """Compute exact forward-causal SCCS ground-truth IRR and Layer-1 diagnostics.

    Reads ``clinical.sccs`` from ``oracle_metadata.parquet`` and evaluates Layer-1
    case counts, exposures, and within-person empirical biological IRR strictly from
    ``oracle_person.parquet``, ``oracle_disease_onset.parquet``, and
    ``oracle_treatment.parquet``.

    Args:
        oracle_dir: Path to the simulation ``oracle/`` directory.
        risk_window_days: Optional inclusive ``(start_day, end_day)`` relative to each
            exposure start date. Defaults to the configured SCCS risk window
            ``(risk_window_start_days, risk_window_end_days)``. Sub-intervals inside the
            configured risk window return exact ``true_irr``; strictly disjoint windows
            (e.g. ``(60, 90)`` or pre-exposure ``(-14, -1)``) return ``1.0``; partially
            overlapping windows raise :class:`SpecificationError`.

    Returns:
        An :class:`SccsTruthReport` summarizing structural truth, active assumption
        violations, and Layer-1 case/exposure counts.

    Raises:
        FileNotFoundError: If required oracle Parquet files are missing.
        SpecificationError: If SCCS is disabled in the simulation or ``risk_window_days``
            is invalid or partially overlaps the active risk window.
    """
    spec_json, sccs = _read_sccs_metadata(oracle_dir)
    if not sccs.enabled:
        raise SpecificationError(
            "SCCS scenario is disabled in this simulation (clinical.sccs.enabled=False); "
            "configure ClinicalModel.with_sccs(SccsScenarioConfig.clean(...)) to query true_irr()"
        )

    queried_window, true_irr = _validate_risk_window(risk_window_days, sccs)
    q_start, q_end = queried_window
    active_violations = _detect_active_violations(sccs)
    cal_start, cal_end = _parse_spec_calendar(spec_json)
    cal_start_day = (cal_start - _EPOCH).days
    cal_end_day = (cal_end - _EPOCH).days

    person_path = oracle_dir / "oracle_person.parquet"
    onset_path = oracle_dir / "oracle_disease_onset.parquet"
    treatment_path = oracle_dir / "oracle_treatment.parquet"
    for req_path in (person_path, onset_path, treatment_path):
        if not req_path.is_file():
            raise FileNotFoundError(f"{req_path.name} not found in {oracle_dir}")

    p_sql = _sql_path(person_path)
    d_sql = _sql_path(onset_path)
    t_sql = _sql_path(treatment_path)

    con = duckdb.connect(":memory:")
    try:
        exp_count_row = con.execute(
            f"""
            SELECT COUNT(*)::BIGINT
            FROM read_parquet({t_sql})
            WHERE pathway = 'sccs'
              AND ingredient_concept_id = {sccs.exposure_ingredient_concept_id}
            """
        ).fetchone()
        assert exp_count_row is not None
        n_exposures = int(exp_count_row[0])

        outcome_rows = con.execute(
            f"""
            SELECT
                person_id::BIGINT AS person_id,
                DATE_DIFF('day', DATE '1970-01-01', true_onset_date)::INTEGER AS onset_day
            FROM read_parquet({d_sql})
            WHERE pathway = 'sccs'
              AND condition_concept_id = {sccs.outcome_concept_id}
            ORDER BY person_id, onset_day
            """
        ).fetchall()

        n_outcome_events = len(outcome_rows)
        outcomes_by_pid: dict[int, list[int]] = {}
        for pid, onset_day in outcome_rows:
            outcomes_by_pid.setdefault(int(pid), []).append(int(onset_day))
        n_cases = len(outcomes_by_pid)

        empirical_irr: float | None = None
        if n_cases > 0:
            case_bounds = con.execute(
                f"""
                WITH cases AS (
                    SELECT DISTINCT person_id
                    FROM read_parquet({d_sql})
                    WHERE pathway = 'sccs'
                      AND condition_concept_id = {sccs.outcome_concept_id}
                )
                SELECT
                    p.person_id::BIGINT AS person_id,
                    DATE_DIFF('day', DATE '1970-01-01', p.true_birth_date)::INTEGER AS birth_day,
                    CASE
                        WHEN p.true_death_date IS NOT NULL
                        THEN DATE_DIFF('day', DATE '1970-01-01', p.true_death_date)::INTEGER
                        ELSE NULL
                    END AS death_day
                FROM cases c
                JOIN read_parquet({p_sql}) p ON p.person_id = c.person_id
                """
            ).fetchall()

            case_exps_rows = con.execute(
                f"""
                WITH cases AS (
                    SELECT DISTINCT person_id
                    FROM read_parquet({d_sql})
                    WHERE pathway = 'sccs'
                      AND condition_concept_id = {sccs.outcome_concept_id}
                )
                SELECT
                    t.person_id::BIGINT AS person_id,
                    DATE_DIFF('day', DATE '1970-01-01', t.index_date)::INTEGER AS exp_day
                FROM read_parquet({t_sql}) t
                JOIN cases c ON c.person_id = t.person_id
                WHERE t.pathway = 'sccs'
                  AND t.ingredient_concept_id = {sccs.exposure_ingredient_concept_id}
                ORDER BY t.person_id, exp_day
                """
            ).fetchall()

            exps_by_pid: dict[int, list[int]] = {}
            for pid, exp_day in case_exps_rows:
                exps_by_pid.setdefault(int(pid), []).append(int(exp_day))

            rw_start = sccs.risk_window_start_days
            rw_end = sccs.risk_window_end_days
            is_exact_rw = q_start == rw_start and q_end == rw_end
            is_subinterval_rw = q_start >= rw_start and q_end <= rw_end

            informative_cases: list[tuple[int, float]] = []
            total_y_in = 0
            total_n = 0

            for pid_raw, birth_day_raw, death_day_raw in case_bounds:
                pid = int(pid_raw)
                obs_start = max(cal_start_day, int(birth_day_raw))
                obs_end = (
                    min(cal_end_day, int(death_day_raw))
                    if death_day_raw is not None
                    else cal_end_day
                )
                if obs_end < obs_start:
                    continue
                total_days = obs_end - obs_start + 1

                clipped_q: list[tuple[int, int]] = []
                clipped_true: list[tuple[int, int]] = []
                for exp_day in exps_by_pid.get(pid, ()):
                    lo = max(obs_start, exp_day + q_start)
                    hi = min(obs_end, exp_day + q_end)
                    if lo <= hi:
                        clipped_q.append((lo, hi))
                    if not is_exact_rw:
                        t_lo = max(obs_start, exp_day + rw_start)
                        t_hi = min(obs_end, exp_day + rw_end)
                        if t_lo <= t_hi:
                            clipped_true.append((t_lo, t_hi))

                q_merged = _merge_intervals(clipped_q)
                if is_exact_rw:
                    in_merged = q_merged
                    excl_merged: list[tuple[int, int]] = []
                elif is_subinterval_rw:
                    true_merged = _merge_intervals(clipped_true)
                    in_merged = q_merged
                    excl_merged = _subtract_intervals(true_merged, q_merged)
                else:
                    # Strictly disjoint queried window: exclude active causal risk days
                    # from both the queried window and the unexposed reference baseline.
                    excl_merged = _merge_intervals(clipped_true)
                    in_merged = _subtract_intervals(q_merged, excl_merged)

                in_starts = [iv[0] for iv in in_merged]
                excl_starts = [iv[0] for iv in excl_merged]
                t_in = sum(hi - lo + 1 for lo, hi in in_merged)
                t_excl = sum(hi - lo + 1 for lo, hi in excl_merged)
                t_out = total_days - t_in - t_excl
                if t_in <= 0 or t_out <= 0:
                    continue

                y_in = 0
                y_out = 0
                for ev_day in outcomes_by_pid.get(pid, ()):
                    if ev_day < obs_start or ev_day > obs_end:
                        continue
                    if excl_merged and _day_in_merged(ev_day, excl_starts, excl_merged):
                        continue
                    if in_merged and _day_in_merged(ev_day, in_starts, in_merged):
                        y_in += 1
                    else:
                        y_out += 1

                n_i = y_in + y_out
                if n_i <= 0:
                    continue

                informative_cases.append((n_i, math.log(float(t_in) / float(t_out))))
                total_y_in += y_in
                total_n += n_i

            empirical_irr = _solve_conditional_poisson_irr(informative_cases, total_y_in, total_n)
    finally:
        con.close()

    return SccsTruthReport(
        enabled=True,
        exposure_drug_concept_id=sccs.exposure_drug_concept_id,
        exposure_ingredient_concept_id=sccs.exposure_ingredient_concept_id,
        outcome_concept_id=sccs.outcome_concept_id,
        risk_window_days=queried_window,
        true_irr=true_irr,
        true_log_irr=float(math.log(true_irr)),
        assumptions_satisfied=len(active_violations) == 0,
        active_violations=active_violations,
        n_cases=n_cases,
        n_outcome_events=n_outcome_events,
        n_exposures=n_exposures,
        empirical_biological_irr=empirical_irr,
    )
