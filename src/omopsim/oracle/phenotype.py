"""Dual-mode phenotype evaluation against Layer-1 biological oracle truth.

Evaluates user-supplied cohorts against exact biological truth from
``oracle_person.parquet`` and ``oracle_disease_onset.parquet`` across three
complementary modes:

- ``"person_prevalent"``: Person-level lifetime/prevalent classification over
  ``[w_start, w_end]`` with exact Wilson 95% CIs for sensitivity, specificity,
  PPV, and NPV, plus bootstrap 95% CI for F1.
- ``"person_incident"``: Person-level incident evaluation restricted to persons
  alive and disease-free at ``w_start`` with explicit ``index_window_days``
  date-tolerance matching (out-of-window entries counted as both FP and FN).
- ``"episode"``: Deterministic greedy 1-to-1 per-person episode matching for
  acute/recurrent phenotypes with person-clustered bootstrap 95% CIs.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Literal

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from scipy.stats import norm

from omopsim._errors import SpecificationError
from omopsim._spec import (
    parse_strict_iso_date as _parse_strict_iso_date,
)
from omopsim._spec import (
    sql_path as _sql_path,
)
from omopsim.oracle.epi import (
    CONDITION_ALIASES,
    NEGATIVE_CONTROL_IDS,
    ResolvedCondition,
    Stratum,
    _age_years_sql,
    _parse_spec_calendar,
    _validate_stratify_by,
    resolve_condition,
)

PhenotypeMode = Literal["person_prevalent", "person_incident", "episode"]

_VALID_MODES: frozenset[str] = frozenset({"person_prevalent", "person_incident", "episode"})
_Z_95: float = float(norm.ppf(0.975))
_AGE_GROUP_ORDER: Mapping[str, int] = {"<40": 0, "40-64": 1, "65-79": 2, "80+": 3}
_SEX_ORDER: Mapping[str, int] = {"F": 0, "M": 1, "U": 2}


def _build_concept_id_to_name() -> dict[int, str]:
    mapping: dict[int, str] = {}
    for alias, cid in CONDITION_ALIASES.items():
        mapping.setdefault(cid, alias)
    for idx, cid in enumerate(NEGATIVE_CONTROL_IDS):
        mapping.setdefault(cid, f"negative_control:{idx}")
    return mapping


_CONCEPT_ID_TO_NAME: dict[int, str] = _build_concept_id_to_name()

__all__ = [
    "ConfidenceInterval",
    "LagSummary",
    "PhenotypeEvaluationReport",
    "PhenotypeMetrics",
    "PhenotypeMode",
    "evaluate_phenotype",
]


@dataclass(frozen=True, slots=True)
class ConfidenceInterval:
    """Closed 95% confidence interval ``[lower, upper]``."""

    lower: float
    upper: float

    def to_dict(self) -> dict[str, float]:
        """Serialize this confidence interval to a plain JSON-friendly dictionary."""
        return {"lower": self.lower, "upper": self.upper}


@dataclass(frozen=True, slots=True)
class LagSummary:
    """Distribution of signed detection lag ``(cohort_start_date - true_onset_date).days``.

    Explicitly reports ``n_pre_onset`` (``lag < 0``) and ``n_day0`` (``lag == 0``) so
    pre-onset matches and exact Day-0 matches are always transparent.
    """

    n_matched: int
    mean: float | None
    p10: float | None
    p25: float | None
    p50: float | None
    p75: float | None
    p90: float | None
    n_pre_onset: int
    n_day0: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this lag summary to a plain JSON-friendly dictionary."""
        return {
            "n_matched": self.n_matched,
            "mean": self.mean,
            "p10": self.p10,
            "p25": self.p25,
            "p50": self.p50,
            "p75": self.p75,
            "p90": self.p90,
            "n_pre_onset": self.n_pre_onset,
            "n_day0": self.n_day0,
        }


@dataclass(frozen=True, slots=True)
class PhenotypeMetrics:
    """Classification, uncertainty, observability, and timing metrics for one evaluation slice."""

    tp: int
    fp: int
    fn: int
    tn: int | None
    sensitivity: float | None
    sensitivity_ci: ConfidenceInterval | None
    specificity: float | None
    specificity_ci: ConfidenceInterval | None
    ppv: float | None
    ppv_ci: ConfidenceInterval | None
    npv: float | None
    npv_ci: ConfidenceInterval | None
    f1: float | None
    f1_ci: ConfidenceInterval | None
    unobserved_true_cases: int
    lag: LagSummary

    def to_dict(self) -> dict[str, Any]:
        """Serialize these metrics to a plain JSON-friendly dictionary."""
        return {
            "tp": self.tp,
            "fp": self.fp,
            "fn": self.fn,
            "tn": self.tn,
            "sensitivity": self.sensitivity,
            "sensitivity_ci": None
            if self.sensitivity_ci is None
            else self.sensitivity_ci.to_dict(),
            "specificity": self.specificity,
            "specificity_ci": None
            if self.specificity_ci is None
            else self.specificity_ci.to_dict(),
            "ppv": self.ppv,
            "ppv_ci": None if self.ppv_ci is None else self.ppv_ci.to_dict(),
            "npv": self.npv,
            "npv_ci": None if self.npv_ci is None else self.npv_ci.to_dict(),
            "f1": self.f1,
            "f1_ci": None if self.f1_ci is None else self.f1_ci.to_dict(),
            "unobserved_true_cases": self.unobserved_true_cases,
            "lag": self.lag.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PhenotypeEvaluationReport:
    """Full phenotype evaluation report across overall and stratified slices."""

    mode: PhenotypeMode
    condition_concept_id: int | None
    condition_name: str
    overall: PhenotypeMetrics
    by_stratum: dict[str, PhenotypeMetrics]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete evaluation report to a plain JSON-friendly dictionary."""
        return {
            "mode": self.mode,
            "condition_concept_id": self.condition_concept_id,
            "condition_name": self.condition_name,
            "overall": self.overall.to_dict(),
            "by_stratum": {key: val.to_dict() for key, val in self.by_stratum.items()},
        }


def _load_nc_concepts(oracle_dir: Path) -> tuple[int, ...]:
    """Load dynamic negative-control concept IDs from ``oracle_metadata.parquet`` if present."""
    meta_path = oracle_dir / "oracle_metadata.parquet"
    if meta_path.is_file():
        schema_names = set(pq.read_schema(meta_path).names)
        if "negative_control_concepts_json" in schema_names:
            meta = pq.read_table(meta_path, columns=["negative_control_concepts_json"])
            if meta.num_rows > 0:
                raw = meta.column("negative_control_concepts_json").to_pylist()[0]
                if isinstance(raw, str) and raw.strip():
                    try:
                        parsed = json.loads(raw)
                    except Exception as exc:
                        raise SpecificationError(
                            f"Invalid negative_control_concepts_json in {oracle_dir}: {exc}"
                        ) from exc
                    if not isinstance(parsed, list):
                        raise SpecificationError(
                            f"negative_control_concepts_json in {oracle_dir} must be a JSON list"
                        )
                    return tuple(int(x) for x in parsed)
    return tuple(NEGATIVE_CONTROL_IDS)


def _canonical_condition_name(
    resolved: ResolvedCondition,
    nc_pool: Sequence[int] = NEGATIVE_CONTROL_IDS,
) -> str:
    if resolved.is_death:
        return "death"
    assert resolved.concept_id is not None
    if resolved.label.startswith("negative_control:"):
        return resolved.label
    if resolved.concept_id in _CONCEPT_ID_TO_NAME:
        return _CONCEPT_ID_TO_NAME[resolved.concept_id]
    try:
        nc_idx = nc_pool.index(resolved.concept_id)
    except ValueError:
        return resolved.label
    return f"negative_control:{nc_idx}"


def _validate_mode(mode: str) -> PhenotypeMode:
    if not isinstance(mode, str) or mode not in _VALID_MODES:
        raise SpecificationError(
            f"Invalid phenotype evaluation mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
        )
    if mode == "person_prevalent":
        return "person_prevalent"
    if mode == "person_incident":
        return "person_incident"
    return "episode"


def _validate_calendar(calendar: tuple[str, str] | None, spec_json: str) -> tuple[date, date]:
    if calendar is None:
        return _parse_spec_calendar(spec_json)
    if isinstance(calendar, (str, bytes)) or len(calendar) != 2:
        raise SpecificationError("calendar must be a (start_date, end_date) 2-tuple")
    w_start = _parse_strict_iso_date(calendar[0], "calendar[0]")
    w_end = _parse_strict_iso_date(calendar[1], "calendar[1]")
    if w_start > w_end:
        raise SpecificationError(
            f"calendar start ({w_start}) must not follow calendar end ({w_end})"
        )
    return w_start, w_end


def _validate_index_window(index_window_days: tuple[int, int]) -> tuple[int, int]:
    if isinstance(index_window_days, (str, bytes)) or len(index_window_days) != 2:
        raise SpecificationError("index_window_days must be a (lo, hi) 2-tuple of integers")
    lo, hi = index_window_days
    if isinstance(lo, bool) or not isinstance(lo, int):
        raise SpecificationError(f"index_window_days[0] must be an integer, got {lo!r}")
    if isinstance(hi, bool) or not isinstance(hi, int):
        raise SpecificationError(f"index_window_days[1] must be an integer, got {hi!r}")
    if lo > hi:
        raise SpecificationError(
            f"index_window_days lower bound ({lo}) must not exceed upper bound ({hi})"
        )
    return lo, hi


def _validate_bootstrap_params(bootstrap_samples: int, seed: int) -> tuple[int, int]:
    if isinstance(bootstrap_samples, bool) or not isinstance(bootstrap_samples, int):
        raise SpecificationError(
            f"bootstrap_samples must be a non-negative integer, got {bootstrap_samples!r}"
        )
    if bootstrap_samples < 0:
        raise SpecificationError(
            f"bootstrap_samples must be a non-negative integer, got {bootstrap_samples}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise SpecificationError(f"seed must be a non-negative integer, got {seed!r}")
    return bootstrap_samples, seed


def _normalize_population(population: pa.Table | Sequence[int] | None) -> pa.Table | None:
    """Normalize an optional population denominator into a deduplicated `(person_id,)` table."""
    if population is None:
        return None
    if isinstance(population, pa.Table):
        names = set(population.column_names)
        try:
            if "person_id" in names:
                pid_col = population["person_id"].cast(pa.int64())
            elif "subject_id" in names:
                pid_col = population["subject_id"].cast(pa.int64())
            else:
                raise SpecificationError(
                    "population table must contain a 'person_id' or 'subject_id' column"
                )
        except SpecificationError:
            raise
        except Exception as exc:
            raise SpecificationError(f"invalid population person_id column: {exc}") from exc
        if pid_col.null_count > 0:
            raise SpecificationError("population person_id column cannot contain null values")
        raw_arr = np.asarray(pid_col.to_numpy(zero_copy_only=False), dtype=np.int64)
        uniq = np.unique(raw_arr)
        return pa.table({"person_id": pa.array(uniq, type=pa.int64())})

    if isinstance(population, (str, bytes, dict)):
        raise SpecificationError(
            "population must be a pyarrow.Table, a sequence of integer person_ids, or None"
        )

    if isinstance(population, np.ndarray):
        if (
            population.ndim != 1
            or population.dtype == np.bool_
            or not np.issubdtype(population.dtype, np.integer)
        ):
            raise SpecificationError(
                "population ndarray must be 1-D with an integer dtype (not bool)"
            )
        uniq = np.unique(population.astype(np.int64, copy=False))
        return pa.table({"person_id": pa.array(uniq, type=pa.int64())})

    if isinstance(population, Sequence):
        pids: list[int] = []
        for idx, item in enumerate(population):
            if isinstance(item, (bool, np.bool_)) or not isinstance(item, (int, np.integer)):
                raise SpecificationError(
                    f"population[{idx}] must be an integer person_id, got {item!r}"
                )
            pids.append(int(item))
        uniq = np.unique(np.asarray(pids, dtype=np.int64))
        return pa.table({"person_id": pa.array(uniq, type=pa.int64())})

    raise SpecificationError(
        f"population must be a pyarrow.Table, Sequence[int], or None; "
        f"got {type(population).__name__}"
    )


def _wilson_proportion_and_ci(k: int, n: int) -> tuple[float | None, ConfidenceInterval | None]:
    """Compute exact proportion ``k / n`` and its 95% Wilson score confidence interval."""
    if n <= 0:
        return None, None
    p = float(k) / float(n)
    d = float(n)
    z2 = _Z_95 * _Z_95
    z2_over_d = z2 / d
    denom = 1.0 + z2_over_d
    center = (p + 0.5 * z2_over_d) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + 0.25 * z2_over_d) / d)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - margin)
    hi = 1.0 if k == n else min(1.0, center + margin)
    return p, ConfidenceInterval(lower=lo, upper=hi)


def _summarize_lags(lags: Sequence[int] | NDArray[np.int64]) -> LagSummary:
    """Summarize signed lags ``(cohort_start_date - true_onset_date).days``."""
    arr = np.asarray(lags, dtype=np.int64)
    n = int(arr.size)
    if n == 0:
        return LagSummary(
            n_matched=0,
            mean=None,
            p10=None,
            p25=None,
            p50=None,
            p75=None,
            p90=None,
            n_pre_onset=0,
            n_day0=0,
        )
    f_arr = arr.astype(np.float64)
    pcts = np.percentile(f_arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    return LagSummary(
        n_matched=n,
        mean=float(np.mean(f_arr)),
        p10=float(pcts[0]),
        p25=float(pcts[1]),
        p50=float(pcts[2]),
        p75=float(pcts[3]),
        p90=float(pcts[4]),
        n_pre_onset=int(np.count_nonzero(arr < 0)),
        n_day0=int(np.count_nonzero(arr == 0)),
    )


def _bootstrap_person_f1_ci(
    n_tp: int,
    n_mismatch: int,
    n_pure_fp: int,
    n_pure_fn: int,
    n_tn: int,
    *,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> ConfidenceInterval | None:
    """Compute percentile 95% bootstrap CI for F1 from mutually exclusive person categories."""
    tp = n_tp
    fp = n_pure_fp + n_mismatch
    fn = n_pure_fn + n_mismatch
    if bootstrap_samples <= 0 or (2 * tp + fp + fn) == 0:
        return None
    counts = np.array([n_tp, n_mismatch, n_pure_fp, n_pure_fn, n_tn], dtype=np.int64)
    total = int(counts.sum())
    if total <= 0:
        return None

    nz_mask = counts > 0
    nz_counts = counts[nz_mask]
    if nz_counts.size == 1:
        draws = np.zeros((bootstrap_samples, 5), dtype=np.int64)
        draws[:, nz_mask] = total
    else:
        probs = nz_counts.astype(np.float64) / float(total)
        probs /= float(probs.sum())
        prefix_sum = float(np.sum(probs[:-1]))
        if prefix_sum >= 1.0:
            probs[:-1] *= 1.0 / prefix_sum
            probs[-1] = 0.0
        else:
            probs[-1] = 1.0 - prefix_sum
        nz_draws = rng.multinomial(total, probs, size=bootstrap_samples)
        draws = np.zeros((bootstrap_samples, 5), dtype=np.int64)
        draws[:, nz_mask] = nz_draws

    tp_b = draws[:, 0].astype(np.float64)
    fp_b = (draws[:, 2] + draws[:, 1]).astype(np.float64)
    fn_b = (draws[:, 3] + draws[:, 1]).astype(np.float64)
    denom_b = 2.0 * tp_b + fp_b + fn_b
    valid = denom_b > 0.0
    if not np.any(valid):
        return None
    f1_b = (2.0 * tp_b[valid]) / denom_b[valid]
    lo, hi = np.percentile(f1_b, [2.5, 97.5])
    return ConfidenceInterval(
        lower=float(np.clip(lo, 0.0, 1.0)),
        upper=float(np.clip(hi, 0.0, 1.0)),
    )


def _build_person_metrics(
    n_tp: int,
    n_mismatch: int,
    n_pure_fp: int,
    n_pure_fn: int,
    n_tn: int,
    unobserved_true_cases: int,
    lags: NDArray[np.int64],
    *,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> PhenotypeMetrics:
    """Assemble ``PhenotypeMetrics`` for person-level modes."""
    tp = n_tp
    fp = n_pure_fp + n_mismatch
    fn = n_pure_fn + n_mismatch
    tn = n_tn

    sens, sens_ci = _wilson_proportion_and_ci(tp, tp + fn)
    spec, spec_ci = _wilson_proportion_and_ci(tn, tn + fp)
    ppv, ppv_ci = _wilson_proportion_and_ci(tp, tp + fp)
    npv, npv_ci = _wilson_proportion_and_ci(tn, tn + fn)

    f1_denom = 2 * tp + fp + fn
    f1 = (2.0 * float(tp) / float(f1_denom)) if f1_denom > 0 else None
    f1_ci = _bootstrap_person_f1_ci(
        n_tp,
        n_mismatch,
        n_pure_fp,
        n_pure_fn,
        n_tn,
        bootstrap_samples=bootstrap_samples,
        rng=rng,
    )

    return PhenotypeMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        sensitivity=sens,
        sensitivity_ci=sens_ci,
        specificity=spec,
        specificity_ci=spec_ci,
        ppv=ppv,
        ppv_ci=ppv_ci,
        npv=npv,
        npv_ci=npv_ci,
        f1=f1,
        f1_ci=f1_ci,
        unobserved_true_cases=unobserved_true_cases,
        lag=_summarize_lags(lags),
    )


def _match_person_episodes(
    true_days: Sequence[int],
    coh_days: Sequence[int],
    lo: int,
    hi: int,
) -> tuple[int, int, int, list[int]]:
    """Deterministic greedy 1-to-1 matching of sorted true vs cohort episode day offsets.

    Prefers smallest ``|t_coh - t_true|`` subject to ``lo <= t_coh - t_true <= hi``,
    breaking ties deterministically by earliest ``t_true`` then earliest ``t_coh``.
    """
    n_true = len(true_days)
    n_coh = len(coh_days)
    if n_true == 0:
        return 0, n_coh, 0, []
    if n_coh == 0:
        return 0, 0, n_true, []

    candidates: list[tuple[int, int, int, int, int]] = []
    for i, t_day in enumerate(true_days):
        left = bisect_left(coh_days, t_day + lo)
        right = bisect_right(coh_days, t_day + hi)
        for j in range(left, right):
            c_day = coh_days[j]
            candidates.append((abs(c_day - t_day), t_day, c_day, i, j))

    candidates.sort()
    used_true: set[int] = set()
    used_coh: set[int] = set()
    lags: list[int] = []
    for _, t_day, c_day, i, j in candidates:
        if i in used_true or j in used_coh:
            continue
        used_true.add(i)
        used_coh.add(j)
        lags.append(c_day - t_day)

    tp = len(lags)
    return tp, n_coh - tp, n_true - tp, lags


def _ci_from_samples(samples: list[float]) -> ConfidenceInterval | None:
    if not samples:
        return None
    lo, hi = np.percentile(np.asarray(samples, dtype=np.float64), [2.5, 97.5])
    return ConfidenceInterval(
        lower=float(np.clip(lo, 0.0, 1.0)),
        upper=float(np.clip(hi, 0.0, 1.0)),
    )


def _build_episode_metrics(
    tp_arr: NDArray[np.int64],
    fp_arr: NDArray[np.int64],
    fn_arr: NDArray[np.int64],
    unobserved_true_cases: int,
    lags: Sequence[int],
    *,
    bootstrap_samples: int,
    rng: np.random.Generator,
) -> PhenotypeMetrics:
    """Assemble ``PhenotypeMetrics`` for episode mode with person-clustered bootstrap CIs."""
    tp = int(tp_arr.sum())
    fp = int(fp_arr.sum())
    fn = int(fn_arr.sum())

    sens = (float(tp) / float(tp + fn)) if (tp + fn) > 0 else None
    ppv = (float(tp) / float(tp + fp)) if (tp + fp) > 0 else None
    f1_denom = 2 * tp + fp + fn
    f1 = (2.0 * float(tp) / float(f1_denom)) if f1_denom > 0 else None

    sens_ci: ConfidenceInterval | None = None
    ppv_ci: ConfidenceInterval | None = None
    f1_ci: ConfidenceInterval | None = None

    n_clusters = int(tp_arr.size)
    if bootstrap_samples > 0 and n_clusters > 0 and (sens is not None or ppv is not None):
        sens_draws: list[float] = []
        ppv_draws: list[float] = []
        f1_draws: list[float] = []
        for _ in range(bootstrap_samples):
            idx = rng.integers(0, n_clusters, size=n_clusters)
            tp_b = int(tp_arr[idx].sum())
            fp_b = int(fp_arr[idx].sum())
            fn_b = int(fn_arr[idx].sum())
            if tp_b + fn_b > 0:
                sens_draws.append(float(tp_b) / float(tp_b + fn_b))
            if tp_b + fp_b > 0:
                ppv_draws.append(float(tp_b) / float(tp_b + fp_b))
            f1_d = 2 * tp_b + fp_b + fn_b
            if f1_d > 0:
                f1_draws.append(2.0 * float(tp_b) / float(f1_d))
        if sens is not None:
            sens_ci = _ci_from_samples(sens_draws)
        if ppv is not None:
            ppv_ci = _ci_from_samples(ppv_draws)
        if f1 is not None:
            f1_ci = _ci_from_samples(f1_draws)

    return PhenotypeMetrics(
        tp=tp,
        fp=fp,
        fn=fn,
        tn=None,
        sensitivity=sens,
        sensitivity_ci=sens_ci,
        specificity=None,
        specificity_ci=None,
        ppv=ppv,
        ppv_ci=ppv_ci,
        npv=None,
        npv_ci=None,
        f1=f1,
        f1_ci=f1_ci,
        unobserved_true_cases=unobserved_true_cases,
        lag=_summarize_lags(lags),
    )


def _stratum_label(strata: tuple[Stratum, ...], sex: str, age_group: str) -> str:
    parts = [f"sex={sex}" if dim == "sex" else f"age_group={age_group}" for dim in strata]
    return "|".join(parts)


def _stratum_order_key(strata: tuple[Stratum, ...], sex: str, age_group: str) -> tuple[int, ...]:
    ranks: list[int] = []
    for dim in strata:
        if dim == "sex":
            ranks.append(_SEX_ORDER.get(sex, 99))
        else:
            ranks.append(_AGE_GROUP_ORDER.get(age_group, 99))
    return tuple(ranks)


def _validate_ids_in_oracle(
    con: duckdb.DuckDBPyConnection,
    p_sql: str,
    table_name: str,
    label: str,
) -> None:
    tbl = con.sql(
        f"""
        SELECT COUNT(DISTINCT t.person_id)::BIGINT AS missing_count
        FROM {table_name} t
        LEFT JOIN read_parquet({p_sql}) p ON p.person_id = t.person_id
        WHERE p.person_id IS NULL
        """
    ).to_arrow_table()
    missing = int(tbl["missing_count"].to_pylist()[0]) if tbl.num_rows > 0 else 0
    if missing > 0:
        raise SpecificationError(
            f"{missing} {label} person_id(s) were not found in oracle_person.parquet"
        )


def _evaluate_person_mode(
    con: duckdb.DuckDBPyConnection,
    *,
    mode: Literal["person_prevalent", "person_incident"],
    base_pop_cte: str,
    resolved: ResolvedCondition,
    d_sql: str | None,
    cdm_death_sql: str | None,
    has_first_obs_col: bool,
    w_start: date,
    w_end: date,
    lo: int,
    hi: int,
    strata: tuple[Stratum, ...],
    bootstrap_samples: int,
    seed: int,
) -> tuple[PhenotypeMetrics, dict[str, PhenotypeMetrics]]:
    ws = w_start.isoformat()
    we = w_end.isoformat()
    first_obs_expr = "d.first_observed_date" if has_first_obs_col else "CAST(NULL AS DATE)"
    death_unobs_select = (
        "CASE WHEN cd.person_id IS NULL THEN 1::TINYINT ELSE 0::TINYINT END"
        if cdm_death_sql is not None
        else "0::TINYINT"
    )
    death_obs_join = (
        f"""
        LEFT JOIN (
            SELECT DISTINCT person_id
            FROM read_parquet({cdm_death_sql})
            WHERE death_date <= DATE '{we}'
        ) cd ON cd.person_id = d.person_id
        """
        if cdm_death_sql is not None
        else ""
    )

    if mode == "person_prevalent":
        denom_cte = f"""
        denom AS (
            SELECT person_id, sex, age_group, true_death_date
            FROM base_pop
            WHERE true_death_date IS NULL OR true_death_date >= DATE '{ws}'
        )
        """
        if resolved.is_death:
            true_cte = f"""
            true_case AS (
                SELECT
                    d.person_id,
                    d.true_death_date AS first_true_date,
                    {death_unobs_select} AS is_unobserved
                FROM denom d
                {death_obs_join}
                WHERE d.true_death_date IS NOT NULL
                  AND d.true_death_date >= DATE '{ws}'
                  AND d.true_death_date <= DATE '{we}'
            )
            """
        else:
            assert d_sql is not None and resolved.concept_id is not None
            cid = resolved.concept_id
            true_cte = f"""
            true_case AS (
                SELECT
                    d.person_id,
                    MIN(d.true_onset_date) AS first_true_date,
                    CASE
                        WHEN MAX(
                            CASE
                                WHEN {first_obs_expr} IS NOT NULL
                                 AND {first_obs_expr} <= DATE '{we}'
                                THEN 1 ELSE 0
                            END
                        ) = 0
                        THEN 1::TINYINT ELSE 0::TINYINT
                    END AS is_unobserved
                FROM read_parquet({d_sql}) d
                JOIN denom el ON el.person_id = d.person_id
                WHERE d.condition_concept_id = {cid}
                  AND d.true_onset_date <= DATE '{we}'
                GROUP BY d.person_id
            )
            """
    else:
        # person_incident: alive at w_start and free of prior onset < w_start
        if resolved.is_death:
            denom_cte = f"""
            denom AS (
                SELECT person_id, sex, age_group, true_death_date
                FROM base_pop
                WHERE true_birth_date <= DATE '{ws}'
                  AND (true_death_date IS NULL OR true_death_date >= DATE '{ws}')
            )
            """
            true_cte = f"""
            true_case AS (
                SELECT
                    d.person_id,
                    d.true_death_date AS first_true_date,
                    {death_unobs_select} AS is_unobserved
                FROM denom d
                {death_obs_join}
                WHERE d.true_death_date IS NOT NULL
                  AND d.true_death_date >= DATE '{ws}'
                  AND d.true_death_date <= DATE '{we}'
            )
            """
        else:
            assert d_sql is not None and resolved.concept_id is not None
            cid = resolved.concept_id
            denom_cte = f"""
            prior_onset AS (
                SELECT DISTINCT person_id
                FROM read_parquet({d_sql})
                WHERE condition_concept_id = {cid}
                  AND true_onset_date < DATE '{ws}'
            ),
            denom AS (
                SELECT p.person_id, p.sex, p.age_group
                FROM base_pop p
                LEFT JOIN prior_onset po ON po.person_id = p.person_id
                WHERE p.true_birth_date <= DATE '{ws}'
                  AND (p.true_death_date IS NULL OR p.true_death_date >= DATE '{ws}')
                  AND po.person_id IS NULL
            )
            """
            true_cte = f"""
            true_inc_raw AS (
                SELECT
                    d.person_id,
                    d.true_onset_date,
                    {first_obs_expr} AS first_obs_date
                FROM read_parquet({d_sql}) d
                WHERE d.condition_concept_id = {cid}
                  AND d.true_onset_date >= DATE '{ws}'
                  AND d.true_onset_date <= DATE '{we}'
            ),
            true_inc_min AS (
                SELECT person_id, MIN(true_onset_date) AS first_true_date
                FROM true_inc_raw
                GROUP BY person_id
            ),
            true_case AS (
                SELECT
                    m.person_id,
                    m.first_true_date,
                    CASE
                        WHEN MAX(
                            CASE
                                WHEN r.first_obs_date IS NOT NULL
                                 AND r.first_obs_date <= DATE '{we}'
                                THEN 1 ELSE 0
                            END
                        ) = 0
                        THEN 1::TINYINT ELSE 0::TINYINT
                    END AS is_unobserved
                FROM true_inc_min m
                JOIN true_inc_raw r
                  ON r.person_id = m.person_id
                 AND r.true_onset_date = m.first_true_date
                GROUP BY m.person_id, m.first_true_date
            )
            """

    sql = f"""
    WITH {base_pop_cte},
    {denom_cte},
    {true_cte},
    coh_win AS (
        SELECT
            person_id,
            MIN(cohort_start_date) AS first_coh_date
        FROM _cohort_in
        WHERE cohort_start_date >= DATE '{ws}'
          AND cohort_start_date <= DATE '{we}'
        GROUP BY person_id
    )
    SELECT
        d.sex,
        d.age_group,
        (t.first_true_date IS NOT NULL) AS has_true,
        (c.first_coh_date IS NOT NULL) AS has_coh,
        COALESCE(t.is_unobserved, 0)::TINYINT AS is_unobserved,
        CASE
            WHEN t.first_true_date IS NOT NULL AND c.first_coh_date IS NOT NULL
            THEN DATE_DIFF('day', t.first_true_date, c.first_coh_date)::BIGINT
            ELSE 0::BIGINT
        END AS lag_days
    FROM denom d
    LEFT JOIN true_case t ON t.person_id = d.person_id
    LEFT JOIN coh_win c ON c.person_id = d.person_id
    """
    tbl = con.sql(sql).to_arrow_table()

    has_true = np.asarray(tbl["has_true"].to_numpy(zero_copy_only=False), dtype=np.bool_)
    has_coh = np.asarray(tbl["has_coh"].to_numpy(zero_copy_only=False), dtype=np.bool_)
    is_unobs = np.asarray(tbl["is_unobserved"].to_numpy(zero_copy_only=False), dtype=np.int8)
    lag_days = np.asarray(tbl["lag_days"].to_numpy(zero_copy_only=False), dtype=np.int64)

    if mode == "person_prevalent":
        tp_mask = has_true & has_coh
        mm_mask = np.zeros(len(has_true), dtype=np.bool_)
    else:
        tp_mask = has_true & has_coh & (lag_days >= lo) & (lag_days <= hi)
        mm_mask = has_true & has_coh & (~tp_mask)

    pfp_mask = (~has_true) & has_coh
    pfn_mask = has_true & (~has_coh)
    tn_mask = (~has_true) & (~has_coh)

    overall_rng = np.random.default_rng(seed)
    overall = _build_person_metrics(
        int(np.count_nonzero(tp_mask)),
        int(np.count_nonzero(mm_mask)),
        int(np.count_nonzero(pfp_mask)),
        int(np.count_nonzero(pfn_mask)),
        int(np.count_nonzero(tn_mask)),
        int(np.sum(is_unobs[has_true])),
        lag_days[tp_mask],
        bootstrap_samples=bootstrap_samples,
        rng=overall_rng,
    )

    by_stratum: dict[str, PhenotypeMetrics] = {}
    if strata and tbl.num_rows > 0:
        sex_vals = tbl["sex"].to_pylist()
        age_vals = tbl["age_group"].to_pylist()
        group_indices: dict[str, list[int]] = {}
        group_order: dict[str, tuple[int, ...]] = {}
        for idx, (sex_v, age_v) in enumerate(zip(sex_vals, age_vals, strict=True)):
            label = _stratum_label(strata, sex_v, age_v)
            if label not in group_indices:
                group_indices[label] = []
                group_order[label] = _stratum_order_key(strata, sex_v, age_v)
            group_indices[label].append(idx)

        ordered_labels = sorted(group_indices, key=lambda lbl: (group_order[lbl], lbl))
        child_seeds = np.random.SeedSequence(seed).spawn(len(ordered_labels))
        for lbl, child_seed in zip(ordered_labels, child_seeds, strict=True):
            idx_arr = np.asarray(group_indices[lbl], dtype=np.intp)
            sub_tp = tp_mask[idx_arr]
            sub_mm = mm_mask[idx_arr]
            sub_pfp = pfp_mask[idx_arr]
            sub_pfn = pfn_mask[idx_arr]
            sub_tn = tn_mask[idx_arr]
            sub_true = has_true[idx_arr]
            sub_unobs = is_unobs[idx_arr]
            sub_lags = lag_days[idx_arr][sub_tp]
            by_stratum[lbl] = _build_person_metrics(
                int(np.count_nonzero(sub_tp)),
                int(np.count_nonzero(sub_mm)),
                int(np.count_nonzero(sub_pfp)),
                int(np.count_nonzero(sub_pfn)),
                int(np.count_nonzero(sub_tn)),
                int(np.sum(sub_unobs[sub_true])),
                sub_lags,
                bootstrap_samples=bootstrap_samples,
                rng=np.random.default_rng(child_seed),
            )

    return overall, by_stratum


def _evaluate_episode_mode(
    con: duckdb.DuckDBPyConnection,
    *,
    base_pop_cte: str,
    resolved: ResolvedCondition,
    d_sql: str | None,
    cdm_death_sql: str | None,
    has_first_obs_col: bool,
    w_start: date,
    w_end: date,
    lo: int,
    hi: int,
    strata: tuple[Stratum, ...],
    bootstrap_samples: int,
    seed: int,
) -> tuple[PhenotypeMetrics, dict[str, PhenotypeMetrics]]:
    ws = w_start.isoformat()
    we = w_end.isoformat()
    first_obs_expr = "d.first_observed_date" if has_first_obs_col else "CAST(NULL AS DATE)"

    if resolved.is_death:
        if cdm_death_sql is not None:
            true_sql = f"""
            WITH {base_pop_cte},
            cdm_deaths AS (
                SELECT DISTINCT person_id
                FROM read_parquet({cdm_death_sql})
                WHERE death_date <= DATE '{we}'
            )
            SELECT
                bp.person_id,
                DATE_DIFF('day', DATE '1970-01-01', bp.true_death_date)::INTEGER AS event_day,
                CASE WHEN cd.person_id IS NULL THEN 1::TINYINT ELSE 0::TINYINT END AS is_unobserved
            FROM base_pop bp
            LEFT JOIN cdm_deaths cd ON cd.person_id = bp.person_id
            WHERE bp.true_death_date IS NOT NULL
              AND bp.true_death_date >= DATE '{ws}'
              AND bp.true_death_date <= DATE '{we}'
            ORDER BY bp.person_id, event_day
            """
        else:
            true_sql = f"""
            WITH {base_pop_cte}
            SELECT
                person_id,
                DATE_DIFF('day', DATE '1970-01-01', true_death_date)::INTEGER AS event_day,
                0::TINYINT AS is_unobserved
            FROM base_pop
            WHERE true_death_date IS NOT NULL
              AND true_death_date >= DATE '{ws}'
              AND true_death_date <= DATE '{we}'
            ORDER BY person_id, event_day
            """
    else:
        assert d_sql is not None and resolved.concept_id is not None
        cid = resolved.concept_id
        true_sql = f"""
        WITH {base_pop_cte}
        SELECT
            d.person_id,
            DATE_DIFF('day', DATE '1970-01-01', d.true_onset_date)::INTEGER AS event_day,
            CASE
                WHEN {first_obs_expr} IS NULL OR {first_obs_expr} > DATE '{we}'
                THEN 1::TINYINT ELSE 0::TINYINT
            END AS is_unobserved
        FROM read_parquet({d_sql}) d
        JOIN base_pop p ON p.person_id = d.person_id
        WHERE d.condition_concept_id = {cid}
          AND d.true_onset_date >= DATE '{ws}'
          AND d.true_onset_date <= DATE '{we}'
        ORDER BY d.person_id, event_day, is_unobserved
        """

    coh_sql = f"""
    WITH {base_pop_cte}
    SELECT
        c.person_id,
        DATE_DIFF('day', DATE '1970-01-01', c.cohort_start_date)::INTEGER AS event_day
    FROM _cohort_in c
    JOIN base_pop p ON p.person_id = c.person_id
    WHERE c.cohort_start_date >= DATE '{ws}'
      AND c.cohort_start_date <= DATE '{we}'
    ORDER BY c.person_id, event_day
    """

    true_tbl = con.sql(true_sql).to_arrow_table()
    coh_tbl = con.sql(coh_sql).to_arrow_table()

    true_by_pid: dict[int, list[int]] = {}
    unobs_by_pid: dict[int, int] = {}
    for pid, day, unobs in zip(
        true_tbl["person_id"].to_pylist(),
        true_tbl["event_day"].to_pylist(),
        true_tbl["is_unobserved"].to_pylist(),
        strict=True,
    ):
        true_by_pid.setdefault(pid, []).append(int(day))
        if unobs:
            unobs_by_pid[pid] = unobs_by_pid.get(pid, 0) + 1

    coh_by_pid: dict[int, list[int]] = {}
    for pid, day in zip(
        coh_tbl["person_id"].to_pylist(),
        coh_tbl["event_day"].to_pylist(),
        strict=True,
    ):
        coh_by_pid.setdefault(pid, []).append(int(day))

    active_pids = sorted(set(true_by_pid) | set(coh_by_pid))
    n_active = len(active_pids)
    tp_arr = np.empty(n_active, dtype=np.int64)
    fp_arr = np.empty(n_active, dtype=np.int64)
    fn_arr = np.empty(n_active, dtype=np.int64)
    lags_by_idx: list[list[int]] = []
    all_lags: list[int] = []

    for idx, pid in enumerate(active_pids):
        tp_i, fp_i, fn_i, lags_i = _match_person_episodes(
            true_by_pid.get(pid, ()),
            coh_by_pid.get(pid, ()),
            lo,
            hi,
        )
        tp_arr[idx] = tp_i
        fp_arr[idx] = fp_i
        fn_arr[idx] = fn_i
        lags_by_idx.append(lags_i)
        all_lags.extend(lags_i)

    overall_rng = np.random.default_rng(seed)
    overall = _build_episode_metrics(
        tp_arr,
        fp_arr,
        fn_arr,
        sum(unobs_by_pid.values()),
        all_lags,
        bootstrap_samples=bootstrap_samples,
        rng=overall_rng,
    )

    by_stratum: dict[str, PhenotypeMetrics] = {}
    if strata:
        pop_demo = con.sql(
            f"WITH {base_pop_cte} SELECT person_id, sex, age_group FROM base_pop"
        ).to_arrow_table()
        pid_to_stratum: dict[int, str] = {}
        stratum_order: dict[str, tuple[int, ...]] = {}
        for pid, sex_v, age_v in zip(
            pop_demo["person_id"].to_pylist(),
            pop_demo["sex"].to_pylist(),
            pop_demo["age_group"].to_pylist(),
            strict=True,
        ):
            lbl = _stratum_label(strata, sex_v, age_v)
            pid_to_stratum[pid] = lbl
            if lbl not in stratum_order:
                stratum_order[lbl] = _stratum_order_key(strata, sex_v, age_v)

        ordered_labels = sorted(stratum_order, key=lambda lbl: (stratum_order[lbl], lbl))
        stratum_active_idxs: dict[str, list[int]] = {lbl: [] for lbl in ordered_labels}
        for idx, pid in enumerate(active_pids):
            stratum_active_idxs[pid_to_stratum[pid]].append(idx)

        child_seeds = np.random.SeedSequence(seed).spawn(len(ordered_labels))
        for lbl, child_seed in zip(ordered_labels, child_seeds, strict=True):
            sub_idxs = stratum_active_idxs[lbl]
            idx_arr = np.asarray(sub_idxs, dtype=np.intp)
            sub_lags: list[int] = []
            sub_unobs = 0
            for idx in sub_idxs:
                sub_lags.extend(lags_by_idx[idx])
                sub_unobs += unobs_by_pid.get(active_pids[idx], 0)
            by_stratum[lbl] = _build_episode_metrics(
                tp_arr[idx_arr],
                fp_arr[idx_arr],
                fn_arr[idx_arr],
                sub_unobs,
                sub_lags,
                bootstrap_samples=bootstrap_samples,
                rng=np.random.default_rng(child_seed),
            )

    return overall, by_stratum


def evaluate_phenotype(
    oracle_dir: Path,
    spec_json: str,
    cohort: pa.Table | dict[str, Any],
    true_condition: int | str,
    *,
    mode: PhenotypeMode = "person_prevalent",
    population: pa.Table | Sequence[int] | None = None,
    calendar: tuple[str, str] | None = None,
    index_window_days: tuple[int, int] = (-30, 90),
    stratify_by: Sequence[Stratum] = (),
    bootstrap_samples: int = 200,
    seed: int = 42,
    nc_concepts: Sequence[int] | None = None,
) -> PhenotypeEvaluationReport:
    """Evaluate a phenotype cohort against exact Layer-1 biological oracle truth.

    Args:
        oracle_dir: Path to the simulation ``oracle/`` directory.
        spec_json: Canonical JSON ``SimulationSpec`` stored in ``oracle_metadata``.
        cohort: Table or dict with ``(person_id | subject_id, cohort_start_date | index_date)``.
        true_condition: Standard OMOP integer ``condition_concept_id`` or canonical
            string alias (e.g., ``"ami"``, ``"stroke"``, ``"gi_bleed"``, ``"t2dm"``,
            ``"afib"``, ``"pneumonia"``, ``"death"``, or ``"negative_control:<idx>"``).
        mode: Evaluation mode: ``"person_prevalent"``, ``"person_incident"``, or
            ``"episode"``.
        population: Optional denominator population as a PyArrow table
            (``person_id`` or ``subject_id`` column) or sequence of integer
            ``person_id``s. Defaults to all persons in ``oracle_person.parquet``.
        calendar: Optional inclusive ``(start_date, end_date)`` ISO-8601 window.
            Defaults to the simulation's ``(calendar_start, calendar_end)``.
        index_window_days: Inclusive ``(lo, hi)`` signed day window
            ``lo <= (cohort_start_date - true_onset_date).days <= hi`` used in
            ``"person_incident"`` and ``"episode"`` modes.
        stratify_by: Optional sequence of stratification dimensions from
            ``{"sex", "age_group"}``, computed at ``calendar`` start date.
        bootstrap_samples: Number of bootstrap resamples for F1 CI (person modes) and
            person-clustered sensitivity/PPV/F1 CIs (episode mode). Set to ``0`` to
            omit bootstrap CIs.
        seed: Non-negative integer seed for ``numpy.random.default_rng``.
        nc_concepts: Optional resolved negative-control concept ID catalogue. When
            ``None``, automatically loads ``negative_control_concepts_json`` from
            ``oracle_metadata.parquet`` (falling back to the 25 legacy IDs).

    Returns:
        A :class:`PhenotypeEvaluationReport` containing overall and stratified metrics.

    Raises:
        SpecificationError: If any argument, condition, cohort, or population is invalid.
        FileNotFoundError: If required oracle Parquet files are missing.
    """
    from omopsim.oracle import _normalize_cohort_table

    nc_pool = _load_nc_concepts(oracle_dir) if nc_concepts is None else tuple(nc_concepts)
    resolved = resolve_condition(true_condition, nc_concepts=nc_pool)
    valid_mode = _validate_mode(mode)
    w_start, w_end = _validate_calendar(calendar, spec_json)
    lo, hi = _validate_index_window(index_window_days)
    strata = _validate_stratify_by(stratify_by)
    n_boot, valid_seed = _validate_bootstrap_params(bootstrap_samples, seed)
    norm_cohort = _normalize_cohort_table(cohort)
    norm_pop = _normalize_population(population)

    person_path = oracle_dir / "oracle_person.parquet"
    onset_path = oracle_dir / "oracle_disease_onset.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {oracle_dir}")
    if not resolved.is_death and not onset_path.is_file():
        raise FileNotFoundError(f"oracle_disease_onset.parquet not found in {oracle_dir}")

    has_first_obs_col = False
    d_sql: str | None = None
    cdm_death_sql: str | None = None
    if resolved.is_death:
        cdm_death_path = oracle_dir.parent / "cdm" / "death.parquet"
        if cdm_death_path.is_file():
            cdm_death_sql = _sql_path(cdm_death_path)
    else:
        d_sql = _sql_path(onset_path)
        has_first_obs_col = "first_observed_date" in set(pq.read_schema(onset_path).names)

    p_sql = _sql_path(person_path)
    age_sql = _age_years_sql(f"DATE '{w_start.isoformat()}'")
    pop_join = "JOIN _pop_in pop ON pop.person_id = p.person_id" if norm_pop is not None else ""
    base_pop_cte = f"""
    base_pop AS (
        SELECT
            p.person_id,
            p.true_birth_date,
            p.true_death_date,
            CASE
                WHEN p.gender_concept_id = 8532 THEN 'F'
                WHEN p.gender_concept_id = 8507 THEN 'M'
                ELSE 'U'
            END AS sex,
            CASE
                WHEN {age_sql} < 40 THEN '<40'
                WHEN {age_sql} < 65 THEN '40-64'
                WHEN {age_sql} < 80 THEN '65-79'
                ELSE '80+'
            END AS age_group
        FROM read_parquet({p_sql}) p
        {pop_join}
    )
    """

    con = duckdb.connect(":memory:")
    try:
        con.register("_cohort_in", norm_cohort)
        _validate_ids_in_oracle(con, p_sql, "_cohort_in", "cohort")
        if norm_pop is not None:
            con.register("_pop_in", norm_pop)
            _validate_ids_in_oracle(con, p_sql, "_pop_in", "population")

        if valid_mode == "episode":
            overall, by_stratum = _evaluate_episode_mode(
                con,
                base_pop_cte=base_pop_cte,
                resolved=resolved,
                d_sql=d_sql,
                cdm_death_sql=cdm_death_sql,
                has_first_obs_col=has_first_obs_col,
                w_start=w_start,
                w_end=w_end,
                lo=lo,
                hi=hi,
                strata=strata,
                bootstrap_samples=n_boot,
                seed=valid_seed,
            )
        else:
            overall, by_stratum = _evaluate_person_mode(
                con,
                mode=valid_mode,
                base_pop_cte=base_pop_cte,
                resolved=resolved,
                d_sql=d_sql,
                cdm_death_sql=cdm_death_sql,
                has_first_obs_col=has_first_obs_col,
                w_start=w_start,
                w_end=w_end,
                lo=lo,
                hi=hi,
                strata=strata,
                bootstrap_samples=n_boot,
                seed=valid_seed,
            )
    finally:
        con.close()

    return PhenotypeEvaluationReport(
        mode=valid_mode,
        condition_concept_id=resolved.concept_id,
        condition_name=_canonical_condition_name(resolved, nc_pool),
        overall=overall,
        by_stratum=by_stratum,
    )
