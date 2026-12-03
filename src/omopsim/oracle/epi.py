"""Epidemiologic ground-truth queries (`true_incidence` and `true_prevalence`).

Evaluates exact Layer-1 biological incidence rates and point prevalence directly
from ``oracle_person.parquet`` and ``oracle_disease_onset.parquet`` via DuckDB SQL.
Results depend exclusively on Layer-1 biological truth (``true_birth_date``,
``true_death_date``, ``gender_concept_id``, ``true_onset_date``) and are strictly
invariant to Layer-2 site observation lenses.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import duckdb
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray
from scipy.stats import chi2, norm

from omopsim._errors import SpecificationError

DAYS_PER_YEAR: float = 365.25
_MAX_INT32: int = 2_147_483_647
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_Z_95: float = float(norm.ppf(0.975))
_POISSON_ZERO_UPPER: float = -math.log(0.025)

Stratum = Literal["sex", "age_group"]
_VALID_STRATA: frozenset[str] = frozenset({"sex", "age_group"})

# Must stay strictly aligned with `rust/src/biology.rs::NEGATIVE_CONTROL_CONDITIONS`
NEGATIVE_CONTROL_IDS: tuple[int, ...] = (
    139099,
    40568467,
    374375,
    81151,
    373478,
    134438,
    257007,
    4002650,
    81878,
    194133,
    260139,
    380094,
    140673,
    436070,
    318800,
    75860,
    376382,
    318736,
    81902,
    379019,
    372328,
    133141,
    139900,
    440358,
    195562,
)

# Must stay strictly aligned with `rust/src/biology.rs::COND_*`
CONDITION_ALIASES: MappingProxyType[str, int] = MappingProxyType(
    {
        # Cardiometabolic / renal
        "htn": 320128,
        "hypertension": 320128,
        "t2dm": 201826,
        "diabetes": 201826,
        "type_2_diabetes": 201826,
        "diabetic_nephropathy": 443731,
        "diab_nephro": 443731,
        "diabetic_retinopathy": 4226121,
        "diab_retino": 4226121,
        "diabetic_neuropathy": 37016354,
        "diab_neuro": 37016354,
        "hyperlipidemia": 432867,
        "hyperlipid": 432867,
        "lipid": 432867,
        "ckd": 46271022,
        "chronic_kidney_disease": 46271022,
        "cad": 317576,
        "coronary_artery_disease": 317576,
        "ami": 312327,
        "mi": 312327,
        "acute_myocardial_infarction": 312327,
        "chf": 316139,
        "heart_failure": 316139,
        "pvd": 321052,
        "peripheral_vascular_disease": 321052,
        # AFib / stroke
        "afib": 313217,
        "atrial_fibrillation": 313217,
        "stroke": 443454,
        "ischemic_stroke": 443454,
        # OA / NSAID / GI bleed
        "oa": 80180,
        "osteoarthritis": 80180,
        "peptic_ulcer": 4027663,
        "ulcer": 4027663,
        "gi_bleed": 192671,
        "gibleed": 192671,
        "gi_hemorrhage": 192671,
        # Mental health
        "depression": 4152280,
        "anxiety": 442077,
        "insomnia": 436962,
        "nausea": 31967,
        # Respiratory / infection
        "copd": 255573,
        "asthma": 317009,
        "influenza": 4266367,
        "flu": 4266367,
        "covid19": 37311061,
        "covid": 37311061,
        "covid_19": 37311061,
        "pneumonia": 255848,
        "sepsis": 132797,
        # Aging / Charlson
        "dementia": 4182210,
        "malignancy": 443392,
        "cancer": 443392,
        "liver": 4212540,
        "liver_disease": 4212540,
        "ra": 80809,
        "rheumatoid_arthritis": 80809,
        # SCCS acute rare outcome (Acute Hepatic Failure)
        "sccs_outcome": 4245975,
        "acute_hepatic_failure": 4245975,
    }
)

_DEATH_ALIASES: frozenset[str] = frozenset({"death", "all_cause_death", "mortality"})


@dataclass(frozen=True, slots=True)
class ResolvedCondition:
    """Normalized target condition for Layer-1 epidemiologic evaluation."""

    concept_id: int | None
    is_death: bool
    label: str


def _sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _parse_strict_iso_date(raw: str, *, field_name: str) -> date:
    if not isinstance(raw, str) or not _ISO_DATE_RE.match(raw):
        raise SpecificationError(
            f"{field_name} must be a strict YYYY-MM-DD date string, got {raw!r}"
        )
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise SpecificationError(f"Invalid {field_name} date {raw!r}: {exc}") from exc
    if not (1900 <= parsed.year <= 2100):
        raise SpecificationError(
            f"{field_name} year must be in 1900..=2100, got {parsed.isoformat()}"
        )
    return parsed


def _parse_spec_calendar(spec_json: str) -> tuple[date, date]:
    try:
        payload = json.loads(spec_json)
        pop = payload["population"]
        start = _parse_strict_iso_date(
            str(pop["calendar_start"]), field_name="population.calendar_start"
        )
        end = _parse_strict_iso_date(str(pop["calendar_end"]), field_name="population.calendar_end")
    except SpecificationError:
        raise
    except Exception as exc:
        raise SpecificationError(
            f"Unable to parse calendar window from oracle spec_json: {exc}"
        ) from exc
    if start > end:
        raise SpecificationError(
            f"Spec calendar_start ({start}) must not follow calendar_end ({end})"
        )
    return start, end


def resolve_condition(
    condition: int | str,
    *,
    nc_concepts: Sequence[int] | None = None,
) -> ResolvedCondition:
    """Resolve an OMOP ``condition_concept_id`` or canonical alias to a target condition.

    Args:
        condition: Positive 32-bit OMOP ``condition_concept_id`` integer, numeric string,
            canonical clinical alias (e.g., ``"ami"``, ``"stroke"``, ``"gi_bleed"``,
            ``"t2dm"``, ``"afib"``, ``"htn"``, ``"ckd"``, ``"chf"``, ``"cad"``,
            ``"copd"``, ``"dementia"``, ``"pneumonia"``, ``"sepsis"``, ``"oa"``,
            ``"depression"``, ``"malignancy"``, ``"sccs_outcome"``), ``"death"``, or
            ``"negative_control:<idx>"``.
        nc_concepts: Optional resolved negative-control concept ID catalogue for the
            simulation (e.g. from ``OracleHandle.negative_control_concepts()``). Falls
            back to the 25 legacy :data:`NEGATIVE_CONTROL_IDS` when ``None``.

    Returns:
        A :class:`ResolvedCondition` holding either the standard OMOP ``concept_id`` or
        ``is_death=True``.

    Raises:
        SpecificationError: If ``condition`` is not a recognized alias or valid positive
            32-bit integer concept ID.
    """
    pool: Sequence[int] = NEGATIVE_CONTROL_IDS if nc_concepts is None else nc_concepts
    if isinstance(condition, bool):
        raise SpecificationError(
            f"condition must be an int concept_id or str alias, got {condition!r}"
        )
    if isinstance(condition, int):
        if not (1 <= condition <= _MAX_INT32):
            raise SpecificationError(
                f"Integer condition_concept_id must be in 1..={_MAX_INT32}, got {condition}"
            )
        return ResolvedCondition(concept_id=condition, is_death=False, label=str(condition))
    if not isinstance(condition, str):
        raise SpecificationError(
            f"condition must be an int concept_id or str alias, got {type(condition).__name__}"
        )

    low = condition.strip().lower()
    if not low:
        raise SpecificationError("condition cannot be empty")
    if low in _DEATH_ALIASES:
        return ResolvedCondition(concept_id=None, is_death=True, label="death")
    if low in CONDITION_ALIASES:
        return ResolvedCondition(concept_id=CONDITION_ALIASES[low], is_death=False, label=low)
    if low.startswith("negative_control:"):
        if len(pool) == 0:
            raise SpecificationError(
                f"No negative_control concepts are configured; cannot resolve {condition!r}"
            )
        rest = low.split(":", 1)[1]
        if not (rest.isascii() and rest.isdigit()):
            raise SpecificationError(
                f"Invalid negative_control index in {condition!r}; expected 0..{len(pool) - 1}"
            )
        idx = int(rest)
        if not (0 <= idx < len(pool)):
            raise SpecificationError(
                f"negative_control index {idx} out of range 0..{len(pool) - 1}"
            )
        return ResolvedCondition(
            concept_id=int(pool[idx]),
            is_death=False,
            label=f"negative_control:{idx}",
        )
    if low.isascii() and low.isdigit():
        cid = int(low)
        if not (1 <= cid <= _MAX_INT32):
            raise SpecificationError(
                f"Numeric condition_concept_id must be in 1..={_MAX_INT32}, got {condition!r}"
            )
        return ResolvedCondition(concept_id=cid, is_death=False, label=str(cid))

    nc_hint = f"'negative_control:<0..{len(pool) - 1}>', " if len(pool) > 0 else ""
    raise SpecificationError(
        f"Unknown condition {condition!r}; expected a positive OMOP condition_concept_id, "
        f"'death', {nc_hint}or a canonical "
        f"condition alias (e.g., 'ami', 'stroke', 'gi_bleed', 't2dm', 'afib', 'htn', "
        f"'sccs_outcome')"
    )


def _validate_age_bounds(min_age: int | None, max_age: int | None) -> None:
    if min_age is not None:
        if isinstance(min_age, bool) or not isinstance(min_age, int) or min_age < 0:
            raise SpecificationError(f"min_age must be a non-negative integer, got {min_age!r}")
    if max_age is not None:
        if isinstance(max_age, bool) or not isinstance(max_age, int) or max_age < 0:
            raise SpecificationError(f"max_age must be a non-negative integer, got {max_age!r}")
    if min_age is not None and max_age is not None and min_age > max_age:
        raise SpecificationError(f"min_age ({min_age}) must not exceed max_age ({max_age})")


def _validate_stratify_by(stratify_by: Sequence[str]) -> tuple[Stratum, ...]:
    if isinstance(stratify_by, (str, bytes)):
        raise SpecificationError(
            f"stratify_by must be a sequence of stratum names (e.g. ('sex',)), got {stratify_by!r}"
        )
    out: list[Stratum] = []
    seen: set[str] = set()
    for item in stratify_by:
        if not isinstance(item, str) or item not in _VALID_STRATA:
            raise SpecificationError(
                f"Invalid stratify_by dimension {item!r}; expected one of {sorted(_VALID_STRATA)}"
            )
        if item in seen:
            raise SpecificationError(f"Duplicate stratify_by dimension {item!r}")
        seen.add(item)
        if item == "sex":
            out.append("sex")
        else:
            out.append("age_group")
    return tuple(out)


def _age_years_sql(ref_date_expr: str) -> str:
    """Return DuckDB SQL computing exact completed calendar age in years at ``ref_date_expr``."""
    return (
        f"(EXTRACT(YEAR FROM {ref_date_expr})::INTEGER "
        f"- EXTRACT(YEAR FROM p.true_birth_date)::INTEGER "
        f"- CASE WHEN (EXTRACT(MONTH FROM {ref_date_expr}) * 100 "
        f"+ EXTRACT(DAY FROM {ref_date_expr})) "
        f"< (EXTRACT(MONTH FROM p.true_birth_date) * 100 "
        f"+ EXTRACT(DAY FROM p.true_birth_date)) "
        f"THEN 1 ELSE 0 END)"
    )


def _age_filter_sql(min_age: int | None, max_age: int | None) -> str:
    clauses: list[str] = []
    if min_age is not None:
        clauses.append(f"age_years >= {min_age}")
    if max_age is not None:
        clauses.append(f"age_years <= {max_age}")
    return " AND ".join(clauses) if clauses else "TRUE"


def _strata_order_sql(strata: tuple[Stratum, ...]) -> str:
    parts: list[str] = []
    for col in strata:
        if col == "age_group":
            parts.append(
                "CASE age_group "
                "WHEN '<40' THEN 0 "
                "WHEN '40-64' THEN 1 "
                "WHEN '65-79' THEN 2 "
                "ELSE 3 END"
            )
        else:
            parts.append(col)
    return ", ".join(parts)


def _build_incidence_intervals(
    cal_start: date,
    cal_end: date,
    *,
    by_year: bool,
) -> list[tuple[date, date]]:
    if not by_year:
        return [(cal_start, cal_end)]
    intervals: list[tuple[date, date]] = []
    for year in range(cal_start.year, cal_end.year + 1):
        w_start = max(cal_start, date(year, 1, 1))
        w_end = min(cal_end, date(year, 12, 31))
        if w_start <= w_end:
            intervals.append((w_start, w_end))
    return intervals


def _default_prevalence_dates(cal_start: date, cal_end: date) -> list[date]:
    full_years = [
        date(year, 1, 1)
        for year in range(cal_start.year, cal_end.year + 1)
        if cal_start <= date(year, 1, 1) and date(year, 12, 31) <= cal_end
    ]
    if full_years:
        return full_years
    in_window_jan1 = [
        date(year, 1, 1)
        for year in range(cal_start.year, cal_end.year + 1)
        if cal_start <= date(year, 1, 1) <= cal_end
    ]
    if in_window_jan1:
        return in_window_jan1
    return [cal_start]


def _poisson_rate_and_ci_per_1000_py(
    events: NDArray[np.int64],
    person_years: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact Poisson (Garwood) incidence rate and 95% CI per 1,000 person-years."""
    n = len(events)
    rate = np.full(n, np.nan, dtype=np.float64)
    ci_lower = np.full(n, np.nan, dtype=np.float64)
    ci_upper = np.full(n, np.nan, dtype=np.float64)

    valid = person_years > 0.0
    if not np.any(valid):
        return rate, ci_lower, ci_upper

    ev_v = events[valid]
    py_v = person_years[valid]
    scale = 1000.0 / py_v
    pos = ev_v > 0

    lower_counts = np.zeros(len(ev_v), dtype=np.float64)
    upper_counts = np.full(len(ev_v), _POISSON_ZERO_UPPER, dtype=np.float64)
    if np.any(pos):
        ev_pos = ev_v[pos].astype(np.float64)
        lower_counts[pos] = 0.5 * np.asarray(chi2.ppf(0.025, 2.0 * ev_pos), dtype=np.float64)
        upper_counts[pos] = 0.5 * np.asarray(
            chi2.ppf(0.975, 2.0 * (ev_pos + 1.0)),
            dtype=np.float64,
        )

    rate[valid] = ev_v.astype(np.float64) * scale
    ci_lower[valid] = lower_counts * scale
    ci_upper[valid] = upper_counts * scale
    return rate, ci_lower, ci_upper


def _wilson_prevalence_and_ci(
    cases: NDArray[np.int64],
    denominator: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact Wilson score point prevalence and 95% confidence interval."""
    n = len(cases)
    prev = np.full(n, np.nan, dtype=np.float64)
    ci_lower = np.full(n, np.nan, dtype=np.float64)
    ci_upper = np.full(n, np.nan, dtype=np.float64)

    valid = denominator > 0
    if not np.any(valid):
        return prev, ci_lower, ci_upper

    k = cases[valid].astype(np.float64)
    d = denominator[valid].astype(np.float64)
    p = k / d

    z2 = _Z_95 * _Z_95
    z2_over_d = z2 / d
    denom = 1.0 + z2_over_d
    center = (p + 0.5 * z2_over_d) / denom
    margin = (_Z_95 * np.sqrt((p * (1.0 - p) + 0.25 * z2_over_d) / d)) / denom

    lo = np.clip(center - margin, 0.0, 1.0)
    hi = np.clip(center + margin, 0.0, 1.0)
    lo = np.where(cases[valid] == 0, 0.0, lo)
    hi = np.where(cases[valid] == denominator[valid], 1.0, hi)

    prev[valid] = p
    ci_lower[valid] = lo
    ci_upper[valid] = hi
    return prev, ci_lower, ci_upper


def compute_true_incidence(
    oracle_dir: Path,
    spec_json: str,
    condition: int | str,
    *,
    calendar: tuple[str, str] | None = None,
    by_year: bool = True,
    stratify_by: Sequence[Stratum] = (),
    min_age: int | None = None,
    max_age: int | None = None,
    washout_days: int = 0,
    first_ever: bool = True,
    nc_concepts: Sequence[int] | None = None,
) -> pa.Table:
    """Compute exact Layer-1 biological incidence rates and 95% Poisson CIs.

    Evaluates incidence strictly from ``oracle_person.parquet`` and
    ``oracle_disease_onset.parquet`` over calendar intervals ``[w_start, w_end]``.
    Completed calendar age in years is evaluated at each interval start ``w_start``.

    Args:
        oracle_dir: Path to the simulation ``oracle/`` directory.
        spec_json: Canonical JSON ``SimulationSpec`` stored in ``oracle_metadata``.
        condition: Standard OMOP ``condition_concept_id`` or canonical alias
            (including ``"death"``, ``"sccs_outcome"``, and ``"negative_control:<idx>"``).
        calendar: Optional inclusive ``(start_date, end_date)`` ISO-8601 window.
            Defaults to the simulation's ``(calendar_start, calendar_end)``.
        by_year: When ``True``, splits ``calendar`` into annual Jan 1 - Dec 31
            intervals clipped to ``calendar``; when ``False``, uses one interval.
        stratify_by: Optional sequence of stratification dimensions from
            ``{"sex", "age_group"}``.
        min_age: Optional inclusive minimum completed age in years at ``w_start``.
        max_age: Optional inclusive maximum completed age in years at ``w_start``.
        washout_days: Non-negative prior lookback exclusion window in days before
            ``w_start`` when ``first_ever=False``.
        first_ever: When ``True`` (default), excludes persons with any true onset
            strictly prior to ``w_start`` (ignored for ``"death"``).
        nc_concepts: Optional resolved negative-control concept ID catalogue.

    Returns:
        PyArrow table with columns
        ``[interval_start, interval_end, *strata, persons_at_risk, person_years,
        events, incidence_rate_per_1000_py, ci_lower_per_1000_py,
        ci_upper_per_1000_py]``.
    """
    resolved = resolve_condition(condition, nc_concepts=nc_concepts)
    strata = _validate_stratify_by(stratify_by)
    _validate_age_bounds(min_age, max_age)

    if not isinstance(by_year, bool):
        raise SpecificationError(f"by_year must be a bool, got {by_year!r}")
    if not isinstance(first_ever, bool):
        raise SpecificationError(f"first_ever must be a bool, got {first_ever!r}")
    if isinstance(washout_days, bool) or not isinstance(washout_days, int) or washout_days < 0:
        raise SpecificationError(
            f"washout_days must be a non-negative integer, got {washout_days!r}"
        )

    if calendar is None:
        cal_start, cal_end = _parse_spec_calendar(spec_json)
    else:
        if isinstance(calendar, (str, bytes)) or len(calendar) != 2:
            raise SpecificationError("calendar must be a (start_date, end_date) 2-tuple")
        cal_start = _parse_strict_iso_date(calendar[0], field_name="calendar[0]")
        cal_end = _parse_strict_iso_date(calendar[1], field_name="calendar[1]")
        if cal_start > cal_end:
            raise SpecificationError(
                f"calendar start ({cal_start}) must not follow calendar end ({cal_end})"
            )

    person_path = oracle_dir / "oracle_person.parquet"
    onset_path = oracle_dir / "oracle_disease_onset.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {oracle_dir}")
    if not resolved.is_death and not onset_path.is_file():
        raise FileNotFoundError(f"oracle_disease_onset.parquet not found in {oracle_dir}")

    intervals = _build_incidence_intervals(cal_start, cal_end, by_year=by_year)
    iv_tbl = pa.table(
        {
            "interval_idx": pa.array(range(len(intervals)), type=pa.int32()),
            "w_start": pa.array([iv[0] for iv in intervals], type=pa.date32()),
            "w_end": pa.array([iv[1] for iv in intervals], type=pa.date32()),
        }
    )

    p_sql = _sql_path(person_path)
    age_sql = _age_years_sql("iv.w_start")
    age_where = _age_filter_sql(min_age, max_age)

    if resolved.is_death:
        base_cte = f"""
        eligible AS (
            SELECT
                iv.interval_idx,
                iv.w_start,
                iv.w_end,
                CASE
                    WHEN p.gender_concept_id = 8532 THEN 'F'
                    WHEN p.gender_concept_id = 8507 THEN 'M'
                    ELSE 'U'
                END AS sex,
                {age_sql} AS age_years,
                LEAST(iv.w_end, COALESCE(p.true_death_date, iv.w_end)) AS eff_end,
                CASE
                    WHEN p.true_death_date IS NOT NULL
                     AND p.true_death_date <= iv.w_end
                    THEN 1 ELSE 0
                END AS is_event
            FROM _intervals iv
            JOIN read_parquet({p_sql}) p
              ON p.true_birth_date <= iv.w_start
             AND (p.true_death_date IS NULL OR p.true_death_date >= iv.w_start)
        )
        """
    else:
        assert resolved.concept_id is not None
        d_sql = _sql_path(onset_path)
        cid = resolved.concept_id
        if first_ever:
            base_cte = f"""
            cond_first AS (
                SELECT
                    person_id,
                    MIN(true_onset_date) AS first_onset_date
                FROM read_parquet({d_sql})
                WHERE condition_concept_id = {cid}
                GROUP BY person_id
            ),
            eligible AS (
                SELECT
                    iv.interval_idx,
                    iv.w_start,
                    iv.w_end,
                    CASE
                        WHEN p.gender_concept_id = 8532 THEN 'F'
                        WHEN p.gender_concept_id = 8507 THEN 'M'
                        ELSE 'U'
                    END AS sex,
                    {age_sql} AS age_years,
                    LEAST(
                        iv.w_end,
                        COALESCE(p.true_death_date, iv.w_end),
                        COALESCE(cf.first_onset_date, iv.w_end)
                    ) AS eff_end,
                    CASE
                        WHEN cf.first_onset_date IS NOT NULL
                         AND cf.first_onset_date <= LEAST(
                             iv.w_end, COALESCE(p.true_death_date, iv.w_end)
                         )
                        THEN 1 ELSE 0
                    END AS is_event
                FROM _intervals iv
                JOIN read_parquet({p_sql}) p
                  ON p.true_birth_date <= iv.w_start
                 AND (p.true_death_date IS NULL OR p.true_death_date >= iv.w_start)
                LEFT JOIN cond_first cf
                  ON cf.person_id = p.person_id
                WHERE cf.first_onset_date IS NULL OR cf.first_onset_date >= iv.w_start
            )
            """
        else:
            base_cte = f"""
            cond_onsets AS (
                SELECT
                    person_id,
                    true_onset_date
                FROM read_parquet({d_sql})
                WHERE condition_concept_id = {cid}
            ),
            person_iv_events AS (
                SELECT
                    iv.interval_idx,
                    co.person_id,
                    MAX(
                        CASE
                            WHEN DATE_DIFF('day', co.true_onset_date, iv.w_start)
                                 BETWEEN 1 AND {washout_days}
                            THEN 1 ELSE 0
                        END
                    ) AS in_washout,
                    MIN(
                        CASE
                            WHEN co.true_onset_date >= iv.w_start
                             AND co.true_onset_date <= iv.w_end
                            THEN co.true_onset_date
                            ELSE NULL
                        END
                    ) AS first_in_window
                FROM _intervals iv
                JOIN cond_onsets co
                  ON co.true_onset_date <= iv.w_end
                GROUP BY iv.interval_idx, co.person_id
            ),
            eligible_raw AS (
                SELECT
                    iv.interval_idx,
                    iv.w_start,
                    iv.w_end,
                    CASE
                        WHEN p.gender_concept_id = 8532 THEN 'F'
                        WHEN p.gender_concept_id = 8507 THEN 'M'
                        ELSE 'U'
                    END AS sex,
                    {age_sql} AS age_years,
                    p.true_death_date,
                    CASE
                        WHEN ev.first_in_window IS NOT NULL
                         AND ev.first_in_window <= COALESCE(p.true_death_date, iv.w_end)
                        THEN ev.first_in_window
                        ELSE NULL
                    END AS valid_onset
                FROM _intervals iv
                JOIN read_parquet({p_sql}) p
                  ON p.true_birth_date <= iv.w_start
                 AND (p.true_death_date IS NULL OR p.true_death_date >= iv.w_start)
                LEFT JOIN person_iv_events ev
                  ON ev.interval_idx = iv.interval_idx
                 AND ev.person_id = p.person_id
                WHERE COALESCE(ev.in_washout, 0) = 0
            ),
            eligible AS (
                SELECT
                    interval_idx,
                    w_start,
                    w_end,
                    sex,
                    age_years,
                    LEAST(
                        w_end,
                        COALESCE(true_death_date, w_end),
                        COALESCE(valid_onset, w_end)
                    ) AS eff_end,
                    CASE WHEN valid_onset IS NOT NULL THEN 1 ELSE 0 END AS is_event
                FROM eligible_raw
            )
            """

    filtered_cte = f"""
    filtered AS (
        SELECT
            interval_idx,
            w_start,
            w_end,
            sex,
            CASE
                WHEN age_years < 40 THEN '<40'
                WHEN age_years < 65 THEN '40-64'
                WHEN age_years < 80 THEN '65-79'
                ELSE '80+'
            END AS age_group,
            GREATEST(0, DATE_DIFF('day', w_start, eff_end) + 1)::BIGINT AS at_risk_days,
            is_event::BIGINT AS is_event
        FROM eligible
        WHERE {age_where}
    )
    """

    if not strata:
        final_sql = f"""
        WITH {base_cte},
        {filtered_cte},
        agg AS (
            SELECT
                interval_idx,
                COUNT(*)::BIGINT AS persons_at_risk,
                SUM(at_risk_days)::BIGINT AS at_risk_days,
                SUM(is_event)::BIGINT AS events
            FROM filtered
            GROUP BY interval_idx
        )
        SELECT
            iv.w_start AS interval_start,
            iv.w_end AS interval_end,
            COALESCE(agg.persons_at_risk, 0)::BIGINT AS persons_at_risk,
            COALESCE(agg.at_risk_days, 0)::BIGINT AS at_risk_days,
            COALESCE(agg.events, 0)::BIGINT AS events
        FROM _intervals iv
        LEFT JOIN agg ON agg.interval_idx = iv.interval_idx
        ORDER BY iv.interval_idx
        """
    else:
        strata_cols = ", ".join(strata)
        order_cols = _strata_order_sql(strata)
        final_sql = f"""
        WITH {base_cte},
        {filtered_cte}
        SELECT
            w_start AS interval_start,
            w_end AS interval_end,
            {strata_cols},
            COUNT(*)::BIGINT AS persons_at_risk,
            SUM(at_risk_days)::BIGINT AS at_risk_days,
            SUM(is_event)::BIGINT AS events
        FROM filtered
        GROUP BY interval_idx, w_start, w_end, {strata_cols}
        ORDER BY interval_idx, {order_cols}
        """

    con = duckdb.connect(":memory:")
    try:
        con.register("_intervals", iv_tbl)
        raw = con.sql(final_sql).to_arrow_table()
    finally:
        con.close()

    at_risk_days = np.asarray(raw["at_risk_days"].to_numpy(), dtype=np.int64)
    persons_at_risk = np.asarray(raw["persons_at_risk"].to_numpy(), dtype=np.int64)
    events = np.asarray(raw["events"].to_numpy(), dtype=np.int64)
    person_years = at_risk_days.astype(np.float64) / DAYS_PER_YEAR
    rate, ci_lo, ci_hi = _poisson_rate_and_ci_per_1000_py(events, person_years)

    cols: dict[str, pa.Array[Any] | pa.ChunkedArray[Any]] = {
        "interval_start": raw["interval_start"].cast(pa.date32()),
        "interval_end": raw["interval_end"].cast(pa.date32()),
    }
    for col in strata:
        cols[col] = raw[col].cast(pa.string())
    cols["persons_at_risk"] = pa.array(persons_at_risk, type=pa.int64())
    cols["person_years"] = pa.array(person_years, type=pa.float64())
    cols["events"] = pa.array(events, type=pa.int64())
    cols["incidence_rate_per_1000_py"] = pa.array(rate, type=pa.float64())
    cols["ci_lower_per_1000_py"] = pa.array(ci_lo, type=pa.float64())
    cols["ci_upper_per_1000_py"] = pa.array(ci_hi, type=pa.float64())
    return pa.table(cols)


def compute_true_prevalence(
    oracle_dir: Path,
    spec_json: str,
    condition: int | str,
    *,
    dates: Sequence[str] | None = None,
    stratify_by: Sequence[Stratum] = (),
    min_age: int | None = None,
    max_age: int | None = None,
    nc_concepts: Sequence[int] | None = None,
) -> pa.Table:
    """Compute exact Layer-1 biological point prevalence and 95% Wilson CIs.

    Evaluates point prevalence strictly from ``oracle_person.parquet`` and
    ``oracle_disease_onset.parquet`` on each date ``d``:

    - Denominator: persons born on or before ``d`` and alive on ``d``
      (``true_death_date IS NULL OR true_death_date > d``) meeting optional age
      bounds at ``d``.
    - Numerator: denominator persons with at least one true onset of ``condition``
      on or before ``d`` (``true_onset_date <= d``).

    Args:
        oracle_dir: Path to the simulation ``oracle/`` directory.
        spec_json: Canonical JSON ``SimulationSpec`` stored in ``oracle_metadata``.
        condition: Standard OMOP ``condition_concept_id`` or canonical alias
            (``"death"`` is rejected as point prevalence is undefined for death).
        dates: Optional sequence of ISO-8601 ``YYYY-MM-DD`` dates. Defaults to
            Jan 1 of each full calendar year in the study window.
        stratify_by: Optional sequence of stratification dimensions from
            ``{"sex", "age_group"}``.
        min_age: Optional inclusive minimum completed age in years at ``index_date``.
        max_age: Optional inclusive maximum completed age in years at ``index_date``.
        nc_concepts: Optional resolved negative-control concept ID catalogue.

    Returns:
        PyArrow table with columns
        ``[index_date, *strata, denominator, cases, prevalence, ci_lower, ci_upper]``.
    """
    resolved = resolve_condition(condition, nc_concepts=nc_concepts)
    if resolved.is_death:
        raise SpecificationError(
            "Point prevalence is undefined for 'death'; use true_incidence('death', ...) instead"
        )
    assert resolved.concept_id is not None

    strata = _validate_stratify_by(stratify_by)
    _validate_age_bounds(min_age, max_age)

    if dates is None:
        cal_start, cal_end = _parse_spec_calendar(spec_json)
        parsed_dates = _default_prevalence_dates(cal_start, cal_end)
    else:
        if isinstance(dates, (str, bytes)):
            raise SpecificationError(f"dates must be a sequence of ISO date strings, got {dates!r}")
        if len(dates) == 0:
            raise SpecificationError("dates must contain at least one ISO date string")
        parsed_dates = [
            _parse_strict_iso_date(raw_d, field_name=f"dates[{idx}]")
            for idx, raw_d in enumerate(dates)
        ]
        if len(set(parsed_dates)) != len(parsed_dates):
            raise SpecificationError("dates cannot contain duplicate dates")

    person_path = oracle_dir / "oracle_person.parquet"
    onset_path = oracle_dir / "oracle_disease_onset.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {oracle_dir}")
    if not onset_path.is_file():
        raise FileNotFoundError(f"oracle_disease_onset.parquet not found in {oracle_dir}")

    dt_tbl = pa.table(
        {
            "date_idx": pa.array(range(len(parsed_dates)), type=pa.int32()),
            "index_date": pa.array(parsed_dates, type=pa.date32()),
        }
    )

    p_sql = _sql_path(person_path)
    d_sql = _sql_path(onset_path)
    cid = resolved.concept_id
    age_sql = _age_years_sql("dt.index_date")
    age_where = _age_filter_sql(min_age, max_age)

    base_cte = f"""
    cond_first AS (
        SELECT
            person_id,
            MIN(true_onset_date) AS first_onset_date
        FROM read_parquet({d_sql})
        WHERE condition_concept_id = {cid}
        GROUP BY person_id
    ),
    eligible AS (
        SELECT
            dt.date_idx,
            dt.index_date,
            CASE
                WHEN p.gender_concept_id = 8532 THEN 'F'
                WHEN p.gender_concept_id = 8507 THEN 'M'
                ELSE 'U'
            END AS sex,
            {age_sql} AS age_years,
            CASE
                WHEN cf.first_onset_date IS NOT NULL
                 AND cf.first_onset_date <= dt.index_date
                THEN 1 ELSE 0
            END AS is_case
        FROM _dates dt
        JOIN read_parquet({p_sql}) p
          ON p.true_birth_date <= dt.index_date
         AND (p.true_death_date IS NULL OR p.true_death_date > dt.index_date)
        LEFT JOIN cond_first cf
          ON cf.person_id = p.person_id
    ),
    filtered AS (
        SELECT
            date_idx,
            index_date,
            sex,
            CASE
                WHEN age_years < 40 THEN '<40'
                WHEN age_years < 65 THEN '40-64'
                WHEN age_years < 80 THEN '65-79'
                ELSE '80+'
            END AS age_group,
            is_case::BIGINT AS is_case
        FROM eligible
        WHERE {age_where}
    )
    """

    if not strata:
        final_sql = f"""
        WITH {base_cte},
        agg AS (
            SELECT
                date_idx,
                COUNT(*)::BIGINT AS denominator,
                SUM(is_case)::BIGINT AS cases
            FROM filtered
            GROUP BY date_idx
        )
        SELECT
            dt.index_date AS index_date,
            COALESCE(agg.denominator, 0)::BIGINT AS denominator,
            COALESCE(agg.cases, 0)::BIGINT AS cases
        FROM _dates dt
        LEFT JOIN agg ON agg.date_idx = dt.date_idx
        ORDER BY dt.date_idx
        """
    else:
        strata_cols = ", ".join(strata)
        order_cols = _strata_order_sql(strata)
        final_sql = f"""
        WITH {base_cte}
        SELECT
            index_date,
            {strata_cols},
            COUNT(*)::BIGINT AS denominator,
            SUM(is_case)::BIGINT AS cases
        FROM filtered
        GROUP BY date_idx, index_date, {strata_cols}
        ORDER BY date_idx, {order_cols}
        """

    con = duckdb.connect(":memory:")
    try:
        con.register("_dates", dt_tbl)
        raw = con.sql(final_sql).to_arrow_table()
    finally:
        con.close()

    denominator = np.asarray(raw["denominator"].to_numpy(), dtype=np.int64)
    cases = np.asarray(raw["cases"].to_numpy(), dtype=np.int64)
    prevalence, ci_lo, ci_hi = _wilson_prevalence_and_ci(cases, denominator)

    cols: dict[str, pa.Array[Any] | pa.ChunkedArray[Any]] = {
        "index_date": raw["index_date"].cast(pa.date32()),
    }
    for col in strata:
        cols[col] = raw[col].cast(pa.string())
    cols["denominator"] = pa.array(denominator, type=pa.int64())
    cols["cases"] = pa.array(cases, type=pa.int64())
    cols["prevalence"] = pa.array(prevalence, type=pa.float64())
    cols["ci_lower"] = pa.array(ci_lo, type=pa.float64())
    cols["ci_upper"] = pa.array(ci_hi, type=pa.float64())
    return pa.table(cols)
