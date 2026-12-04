"""M2B Dual-mode phenotype evaluation tests (`OracleHandle.evaluate_phenotype`)."""

from __future__ import annotations

import json
import math
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import norm

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.oracle import (
    ConfidenceInterval,
    LagSummary,
    OracleHandle,
    PhenotypeEvaluationReport,
    PhenotypeMetrics,
)

_Z_95 = float(norm.ppf(0.975))


def _wilson_ref(k: int, n: int) -> tuple[float, float, float]:
    """Independent reference exact 95% Wilson score proportion and CI."""
    p = k / n
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / n
    center = (p + 0.5 * z2 / n) / denom
    margin = (_Z_95 * math.sqrt((p * (1.0 - p) + 0.25 * z2 / n) / n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - margin)
    hi = 1.0 if k == n else min(1.0, center + margin)
    return p, lo, hi


def _write_synthetic_oracle(
    root: Path,
    *,
    persons: list[dict[str, Any]],
    onsets: list[dict[str, Any]],
    cal_start: str = "2020-01-01",
    cal_end: str = "2022-12-31",
    coded_events: pa.Table | None = None,
) -> OracleHandle:
    """Create a self-contained hand-audited synthetic `oracle/` Parquet directory."""
    oracle_dir = root / "oracle"
    oracle_dir.mkdir(parents=True, exist_ok=True)

    spec_payload = {
        "population": {
            "n": len(persons),
            "calendar_start": cal_start,
            "calendar_end": cal_end,
        }
    }
    meta_tbl = pa.table(
        {
            "spec_sha256": pa.array(["0" * 64], type=pa.string()),
            "spec_json": pa.array([json.dumps(spec_payload)], type=pa.string()),
            "dgp_version": pa.array([3], type=pa.int32()),
        }
    )
    pq.write_table(meta_tbl, oracle_dir / "oracle_metadata.parquet")

    p_tbl = pa.table(
        {
            "person_id": pa.array([p["person_id"] for p in persons], type=pa.int64()),
            "gender_concept_id": pa.array(
                [p.get("gender_concept_id", 8532) for p in persons], type=pa.int32()
            ),
            "true_birth_date": pa.array(
                [p.get("true_birth_date", date(1970, 1, 1)) for p in persons], type=pa.date32()
            ),
            "true_death_date": pa.array(
                [p.get("true_death_date", None) for p in persons], type=pa.date32()
            ),
        }
    )
    pq.write_table(p_tbl, oracle_dir / "oracle_person.parquet")

    o_tbl = pa.table(
        {
            "person_id": pa.array([o["person_id"] for o in onsets], type=pa.int64()),
            "pathway": pa.array([o.get("pathway", "synthetic") for o in onsets], type=pa.string()),
            "condition_concept_id": pa.array(
                [o["condition_concept_id"] for o in onsets], type=pa.int32()
            ),
            "true_onset_date": pa.array([o["true_onset_date"] for o in onsets], type=pa.date32()),
            "first_observed_date": pa.array(
                [o.get("first_observed_date", o["true_onset_date"]) for o in onsets],
                type=pa.date32(),
            ),
        }
    )
    pq.write_table(o_tbl, oracle_dir / "oracle_disease_onset.parquet")

    if coded_events is not None:
        pq.write_table(coded_events, oracle_dir / "oracle_coded_event.parquet")

    return OracleHandle.open(root)


# ---------------------------------------------------------------------------
# Hand-audited synthetic unit tests across all three modes
# ---------------------------------------------------------------------------


def test_perfect_cohort_all_three_modes(tmp_path: Path) -> None:
    """Perfect cohort yields Sens=1.0, PPV=1.0, F1=1.0, lag=0 in all three modes."""
    persons = [
        {"person_id": pid, "gender_concept_id": 8532 if pid % 2 == 0 else 8507}
        for pid in range(1, 11)
    ]
    onsets = [
        {
            "person_id": 1,
            "condition_concept_id": 312327,
            "true_onset_date": date(2020, 6, 15),
            "first_observed_date": date(2020, 6, 15),
        },
        {
            "person_id": 2,
            "condition_concept_id": 312327,
            "true_onset_date": date(2021, 3, 10),
            "first_observed_date": date(2021, 3, 10),
        },
        {
            "person_id": 3,
            "condition_concept_id": 312327,
            "true_onset_date": date(2022, 1, 20),
            "first_observed_date": date(2022, 1, 20),
        },
        # Unrelated condition must be ignored
        {
            "person_id": 4,
            "condition_concept_id": 201826,
            "true_onset_date": date(2021, 5, 1),
            "first_observed_date": date(2021, 5, 1),
        },
    ]
    oracle = _write_synthetic_oracle(tmp_path, persons=persons, onsets=onsets)

    cohort_dict = {
        "subject_id": [1, 2, 3],
        "index_date": ["2020-06-15", "2021-03-10", "2022-01-20"],
    }

    for mode in ("person_prevalent", "person_incident", "episode"):
        rep_alias = oracle.evaluate_phenotype(cohort_dict, "ami", mode=mode, seed=7)
        rep_int = oracle.evaluate_phenotype(cohort_dict, 312327, mode=mode, seed=7)
        assert rep_alias == rep_int
        assert isinstance(rep_alias, PhenotypeEvaluationReport)
        assert rep_alias.mode == mode
        assert rep_alias.condition_concept_id == 312327
        assert rep_alias.condition_name == "ami"

        m = rep_alias.overall
        assert isinstance(m, PhenotypeMetrics)
        assert m.tp == 3
        assert m.fp == 0
        assert m.fn == 0
        assert m.sensitivity == pytest.approx(1.0)
        assert m.ppv == pytest.approx(1.0)
        assert m.f1 == pytest.approx(1.0)
        assert m.f1_ci == ConfidenceInterval(1.0, 1.0)
        assert m.unobserved_true_cases == 0

        assert m.lag == LagSummary(
            n_matched=3,
            mean=0.0,
            p10=0.0,
            p25=0.0,
            p50=0.0,
            p75=0.0,
            p90=0.0,
            n_pre_onset=0,
            n_day0=3,
        )

        if mode == "episode":
            assert m.tn is None
            assert m.specificity is None
            assert m.specificity_ci is None
            assert m.npv is None
            assert m.npv_ci is None
            assert m.sensitivity_ci == ConfidenceInterval(1.0, 1.0)
            assert m.ppv_ci == ConfidenceInterval(1.0, 1.0)
        else:
            assert m.tn == 7
            assert m.specificity == pytest.approx(1.0)
            assert m.npv == pytest.approx(1.0)
            _, s_lo, s_hi = _wilson_ref(3, 3)
            _, sp_lo, sp_hi = _wilson_ref(7, 7)
            assert m.sensitivity_ci is not None
            assert m.sensitivity_ci.lower == pytest.approx(s_lo, abs=1e-12)
            assert m.sensitivity_ci.upper == pytest.approx(s_hi, abs=1e-12)
            assert m.specificity_ci is not None
            assert m.specificity_ci.lower == pytest.approx(sp_lo, abs=1e-12)
            assert m.specificity_ci.upper == pytest.approx(sp_hi, abs=1e-12)
            assert m.ppv_ci == m.sensitivity_ci
            assert m.npv_ci == m.specificity_ci

        # Verify to_dict() JSON round-trip
        as_dict = rep_alias.to_dict()
        dumped = json.dumps(as_dict)
        loaded = json.loads(dumped)
        assert loaded["mode"] == mode
        assert loaded["condition_concept_id"] == 312327
        assert loaded["overall"]["tp"] == 3
        assert loaded["overall"]["lag"]["n_day0"] == 3


def test_person_prevalent_hand_audited_confusion_lag_and_strata(tmp_path: Path) -> None:
    """Hand-audited person_prevalent test with pre-onset lag, Day-0, unobserved cases, strata."""
    # Window: 2020-01-01 .. 2022-12-31
    # Age evaluated at 2020-01-01:
    # - 1990-01-01 -> 30 (<40)
    # - 1970-01-01 -> 50 (40-64)
    # - 1950-01-01 -> 70 (65-79)
    # - 1935-01-01 -> 85 (80+)
    persons = [
        {"person_id": 1, "gender_concept_id": 8532, "true_birth_date": date(1950, 1, 1)},  # F,65-79
        {"person_id": 2, "gender_concept_id": 8532, "true_birth_date": date(1950, 1, 1)},  # F,65-79
        {"person_id": 3, "gender_concept_id": 8532, "true_birth_date": date(1970, 1, 1)},  # F,40-64
        {"person_id": 4, "gender_concept_id": 8507, "true_birth_date": date(1950, 1, 1)},  # M,65-79
        {"person_id": 5, "gender_concept_id": 8507, "true_birth_date": date(1950, 1, 1)},  # M,65-79
        {"person_id": 6, "gender_concept_id": 8507, "true_birth_date": date(1990, 1, 1)},  # M,<40
        {"person_id": 7, "gender_concept_id": 8532, "true_birth_date": date(1935, 1, 1)},  # F,80+
        {"person_id": 8, "gender_concept_id": 8507, "true_birth_date": date(1970, 1, 1)},  # M,40-64
        {"person_id": 9, "gender_concept_id": 8532, "true_birth_date": date(1970, 1, 1)},  # F,40-64
        {"person_id": 10, "gender_concept_id": 8507, "true_birth_date": date(1990, 1, 1)},  # M,<40
    ]
    # True cases (T2DM = 201826) with onset <= 2022-12-31:
    # - pid 1: baseline prevalent onset 2019-12-22, cohort 2020-01-01 -> TP, lag = +10
    # - pid 2: onset 2020-06-15, cohort 2020-06-05 (pre-onset!) -> TP, lag = -10
    # - pid 3: onset 2021-01-10, cohort 2021-01-10 (Day-0!) -> TP, lag = 0
    # - pid 4: onset 2021-03-01, cohort 2021-02-27 (pre-onset!) -> TP, lag = -2
    # - pid 5: onset 2021-08-01 (unobserved: first_observed_date=None), no cohort -> FN
    # - pid 6: onset 2022-12-31 (on w_end, unobserved), cohort on 2023-01-05 (out of window) -> FN
    # Non-cases (Y=0):
    # - pid 7: onset 2023-01-01 (after w_end -> Y=0!), cohort 2022-05-01 -> FP
    # - pid 8: no onset, cohort 2021-04-01 -> FP
    # - pid 9: no onset, cohort ONLY on 2019-12-31 (before w_start -> C=0!) -> TN
    # - pid 10: no onset, no cohort -> TN
    onsets = [
        {
            "person_id": 1,
            "condition_concept_id": 201826,
            "true_onset_date": date(2019, 12, 22),
            "first_observed_date": date(2020, 1, 1),
        },
        {
            "person_id": 2,
            "condition_concept_id": 201826,
            "true_onset_date": date(2020, 6, 15),
            "first_observed_date": date(2020, 6, 20),
        },
        {
            "person_id": 3,
            "condition_concept_id": 201826,
            "true_onset_date": date(2021, 1, 10),
            "first_observed_date": date(2021, 1, 10),
        },
        {
            "person_id": 4,
            "condition_concept_id": 201826,
            "true_onset_date": date(2021, 3, 1),
            "first_observed_date": date(2021, 3, 5),
        },
        {
            "person_id": 5,
            "condition_concept_id": 201826,
            "true_onset_date": date(2021, 8, 1),
            "first_observed_date": None,
        },
        {
            "person_id": 6,
            "condition_concept_id": 201826,
            "true_onset_date": date(2022, 12, 31),
            "first_observed_date": None,
        },
        {
            "person_id": 7,
            "condition_concept_id": 201826,
            "true_onset_date": date(2023, 1, 1),
            "first_observed_date": date(2023, 1, 1),
        },
    ]
    oracle = _write_synthetic_oracle(tmp_path, persons=persons, onsets=onsets)

    cohort = pa.table(
        {
            "person_id": pa.array([1, 1, 2, 3, 4, 6, 7, 8, 9], type=pa.int64()),
            "cohort_start_date": pa.array(
                [
                    date(2020, 1, 1),
                    date(2020, 9, 9),  # second row for pid 1; earliest (2020-01-01) must be used
                    date(2020, 6, 5),
                    date(2021, 1, 10),
                    date(2021, 2, 27),
                    date(2023, 1, 5),  # outside [2020-01-01, 2022-12-31]
                    date(2022, 5, 1),
                    date(2021, 4, 1),
                    date(2019, 12, 31),  # outside [2020-01-01, 2022-12-31]
                ],
                type=pa.date32(),
            ),
        }
    )

    rep_unstrat = oracle.evaluate_phenotype(cohort, "t2dm", mode="person_prevalent", seed=123)
    rep = oracle.evaluate_phenotype(
        cohort,
        "t2dm",
        mode="person_prevalent",
        stratify_by=("sex", "age_group"),
        seed=123,
    )
    # Adding stratify_by must leave overall metrics bit-for-bit invariant!
    assert rep.overall == rep_unstrat.overall

    m = rep.overall
    assert (m.tp, m.fp, m.fn, m.tn) == (4, 2, 2, 2)
    assert m.unobserved_true_cases == 2

    sens, s_lo, s_hi = _wilson_ref(4, 6)
    spec, sp_lo, sp_hi = _wilson_ref(2, 4)
    ppv, p_lo, p_hi = _wilson_ref(4, 6)
    npv, n_lo, n_hi = _wilson_ref(2, 4)
    assert m.sensitivity == pytest.approx(sens, abs=1e-12)
    assert m.sensitivity_ci == ConfidenceInterval(pytest.approx(s_lo), pytest.approx(s_hi))
    assert m.specificity == pytest.approx(spec, abs=1e-12)
    assert m.specificity_ci == ConfidenceInterval(pytest.approx(sp_lo), pytest.approx(sp_hi))
    assert m.ppv == pytest.approx(ppv, abs=1e-12)
    assert m.ppv_ci == ConfidenceInterval(pytest.approx(p_lo), pytest.approx(p_hi))
    assert m.npv == pytest.approx(npv, abs=1e-12)
    assert m.npv_ci == ConfidenceInterval(pytest.approx(n_lo), pytest.approx(n_hi))
    assert m.f1 == pytest.approx(8 / 12, abs=1e-12)
    assert m.f1_ci is not None
    assert 0.0 <= m.f1_ci.lower <= m.f1 <= m.f1_ci.upper <= 1.0

    # Exact signed lag stats for lags = [-10, -2, 0, +10]
    expected_lags = np.array([-10.0, -2.0, 0.0, 10.0])
    pcts = np.percentile(expected_lags, [10, 25, 50, 75, 90])
    assert m.lag.n_matched == 4
    assert m.lag.n_pre_onset == 2
    assert m.lag.n_day0 == 1
    assert m.lag.mean == pytest.approx(-0.5, abs=1e-12)
    assert m.lag.p10 == pytest.approx(float(pcts[0]), abs=1e-12)
    assert m.lag.p25 == pytest.approx(float(pcts[1]), abs=1e-12)
    assert m.lag.p50 == pytest.approx(float(pcts[2]), abs=1e-12)
    assert m.lag.p75 == pytest.approx(float(pcts[3]), abs=1e-12)
    assert m.lag.p90 == pytest.approx(float(pcts[4]), abs=1e-12)

    # Stratum keys, ordering, and exact conservation
    assert list(rep.by_stratum.keys()) == [
        "sex=F|age_group=40-64",
        "sex=F|age_group=65-79",
        "sex=F|age_group=80+",
        "sex=M|age_group=<40",
        "sex=M|age_group=40-64",
        "sex=M|age_group=65-79",
    ]
    assert sum(v.tp for v in rep.by_stratum.values()) == m.tp
    assert sum(v.fp for v in rep.by_stratum.values()) == m.fp
    assert sum(v.fn for v in rep.by_stratum.values()) == m.fn
    assert sum(v.tn for v in rep.by_stratum.values() if v.tn is not None) == m.tn
    assert sum(v.unobserved_true_cases for v in rep.by_stratum.values()) == m.unobserved_true_cases
    assert rep.by_stratum["sex=F|age_group=65-79"].tp == 2
    assert rep.by_stratum["sex=F|age_group=65-79"].lag.n_pre_onset == 1

    # Population subset deduplication test (pids [1, 1, 5, 10]) across list, tuple, ndarray, Table
    rep_sub = oracle.evaluate_phenotype(
        cohort, "t2dm", mode="person_prevalent", population=[1, 1, 5, 10]
    )
    assert (rep_sub.overall.tp, rep_sub.overall.fp, rep_sub.overall.fn, rep_sub.overall.tn) == (
        1,
        0,
        1,
        1,
    )
    assert rep_sub.overall.unobserved_true_cases == 1
    assert rep_sub == oracle.evaluate_phenotype(
        cohort, "t2dm", mode="person_prevalent", population=(10, 5, 1, 1)
    )
    assert rep_sub == oracle.evaluate_phenotype(
        cohort,
        "t2dm",
        mode="person_prevalent",
        population=np.array([1, 5, 10, 5], dtype=np.int64),
    )
    assert rep_sub == oracle.evaluate_phenotype(
        cohort,
        "t2dm",
        mode="person_prevalent",
        population=pa.table({"subject_id": pa.array([1, 5, 10, 1], type=pa.int64())}),
    )

    # Single-dimension and reversed-order stratification keys
    rep_sex = oracle.evaluate_phenotype(cohort, "t2dm", stratify_by=("sex",))
    assert list(rep_sex.by_stratum.keys()) == ["sex=F", "sex=M"]
    rep_age = oracle.evaluate_phenotype(cohort, "t2dm", stratify_by=("age_group",))
    assert list(rep_age.by_stratum.keys()) == [
        "age_group=<40",
        "age_group=40-64",
        "age_group=65-79",
        "age_group=80+",
    ]
    rep_rev = oracle.evaluate_phenotype(cohort, "t2dm", stratify_by=("age_group", "sex"))
    assert "age_group=65-79|sex=F" in rep_rev.by_stratum
    assert rep_rev.by_stratum["age_group=65-79|sex=F"].tp == 2


def test_person_incident_denominator_window_and_mismatches(tmp_path: Path) -> None:
    """Verify person_incident exclusions, boundary inclusivity, and out-of-window FP+FN."""
    # Evaluation window: 2020-01-01 .. 2022-12-31, index_window_days=(-30, 90)
    persons = [
        # Excluded from denominator: died strictly before w_start
        {"person_id": 1, "true_death_date": date(2019, 12, 31)},
        # Excluded from denominator: prior onset strictly before w_start
        {"person_id": 2},
        # Included: died ON w_start (alive at w_start), no onset, no cohort -> TN
        {"person_id": 3, "true_death_date": date(2020, 1, 1)},
        # Included: onset 2020-06-01, cohort 2020-05-02 (lag = -30, exact lo boundary) -> TP
        {"person_id": 4},
        # Included: onset 2020-06-01, cohort 2020-08-30 (lag = +90, exact hi boundary) -> TP
        {"person_id": 5},
        # Included: onset 2020-06-01, cohort 2020-06-01 (lag = 0, Day-0) -> TP
        {"person_id": 6},
        # Included: onset 2020-06-01, cohort 2020-05-01 (lag = -31 < lo) -> MISMATCH (FP + FN)
        {"person_id": 7},
        # Included: onset 2020-06-01, cohort 2020-08-31 (lag = +91 > hi) -> MISMATCH (FP + FN)
        {"person_id": 8},
        # Included: onset 2020-06-01 (unobserved), no cohort -> pure FN
        {"person_id": 9},
        # Included: no onset, 2 cohort rows in window -> single pure FP
        {"person_id": 10},
        # Included: no onset, no cohort -> TN
        {"person_id": 11},
    ]
    base = date(2020, 6, 1)
    onsets = [
        # pid 2 has prior onset before w_start AND another onset in window -> must be excluded!
        {
            "person_id": 2,
            "condition_concept_id": 443454,
            "true_onset_date": date(2019, 12, 31),
            "first_observed_date": date(2019, 12, 31),
        },
        {
            "person_id": 2,
            "condition_concept_id": 443454,
            "true_onset_date": date(2021, 1, 1),
            "first_observed_date": date(2021, 1, 1),
        },
        {"person_id": 4, "condition_concept_id": 443454, "true_onset_date": base},
        {"person_id": 5, "condition_concept_id": 443454, "true_onset_date": base},
        {"person_id": 6, "condition_concept_id": 443454, "true_onset_date": base},
        {"person_id": 7, "condition_concept_id": 443454, "true_onset_date": base},
        {"person_id": 8, "condition_concept_id": 443454, "true_onset_date": base},
        {
            "person_id": 9,
            "condition_concept_id": 443454,
            "true_onset_date": base,
            "first_observed_date": None,
        },
    ]
    oracle = _write_synthetic_oracle(tmp_path, persons=persons, onsets=onsets)

    cohort = {
        "person_id": [1, 2, 4, 5, 6, 7, 8, 10, 10],
        "cohort_start_date": [
            date(2020, 2, 1),  # pid 1 excluded (dead before w_start)
            date(2021, 1, 1),  # pid 2 excluded (prior onset before w_start)
            base + timedelta(days=-30),  # pid 4 -> lag -30 (TP)
            base + timedelta(days=90),  # pid 5 -> lag +90 (TP)
            base,  # pid 6 -> lag 0 (TP)
            base + timedelta(days=-31),  # pid 7 -> lag -31 (FP + FN)
            base + timedelta(days=91),  # pid 8 -> lag +91 (FP + FN)
            date(2021, 3, 1),  # pid 10 -> pure FP
            date(2021, 9, 1),  # pid 10 duplicate row (ignored after earliest)
        ],
    }

    rep = oracle.evaluate_phenotype(
        cohort,
        "stroke",
        mode="person_incident",
        index_window_days=(-30, 90),
        seed=42,
    )
    m = rep.overall
    # Eligible denominator = 9 persons (pids 3..11)
    # True incident cases = 6 (pids 4,5,6,7,8,9) -> TP=3, FN = 1 pure + 2 mismatch = 3
    # Cohort incident entries = 6 (pids 4,5,6,7,8,10) -> TP=3, FP = 1 pure + 2 mismatch = 3
    # TN = 2 (pids 3, 11)
    assert m.tp == 3
    assert m.fp == 3
    assert m.fn == 3
    assert m.tn == 2
    assert m.tp + m.fn == 6  # exact total true incident cases
    assert m.tp + m.fp == 6  # exact total cohort incident entries
    assert m.unobserved_true_cases == 1
    assert m.sensitivity == pytest.approx(0.5)
    assert m.ppv == pytest.approx(0.5)
    assert m.specificity == pytest.approx(2 / 5)
    assert m.npv == pytest.approx(2 / 5)
    assert m.f1 == pytest.approx(0.5)
    assert m.lag.n_matched == 3
    assert m.lag.n_pre_onset == 1  # pid 4 (-30)
    assert m.lag.n_day0 == 1  # pid 6 (0)
    assert m.lag.mean == pytest.approx(20.0)
    assert m.lag.p50 == pytest.approx(0.0)

    # Tightening index_window_days to (0, 90) turns pid 4 (-30) from TP into mismatch (FP + FN)!
    rep_no_pre = oracle.evaluate_phenotype(
        cohort,
        443454,
        mode="person_incident",
        index_window_days=(0, 90),
        seed=42,
    )
    m2 = rep_no_pre.overall
    assert (m2.tp, m2.fp, m2.fn, m2.tn) == (2, 4, 4, 2)
    assert m2.tp + m2.fn == 6
    assert m2.tp + m2.fp == 6
    assert m2.lag.n_pre_onset == 0
    assert m2.lag.n_day0 == 1


def test_episode_mode_greedy_1to1_matching_and_tie_breaking(tmp_path: Path) -> None:
    """Verify greedy 1-to-1 matching on recurrent GI bleeds, tie-breaking, and cluster bootstrap."""
    persons = [{"person_id": pid} for pid in range(1, 6)]
    t0 = date(2021, 1, 1)
    onsets = [
        # pid 1: 2 true GI bleeds (Day 10, Day 200) + 3 cohort rows (Day 12, Day 199, Day 210)
        # -> TP=2 (lags -1, +2), FP=1 (Day 210), FN=0; NO double counting!
        {
            "person_id": 1,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=10),
            "first_observed_date": t0 + timedelta(days=12),
        },
        {
            "person_id": 1,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=200),
            "first_observed_date": t0 + timedelta(days=200),
        },
        # pid 2: exact |lag| tie -> 1 true episode (Day 10), cohort on Day 5 (-5) and Day 15 (+5)
        # -> must deterministically prefer earliest cohort date (Day 5, lag = -5)
        {
            "person_id": 2,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=10),
            "first_observed_date": t0 + timedelta(days=10),
        },
        # pid 3: closer match beats earlier match!
        # True on Day 0 and Day 10; cohort on Day 9 and Day 100 (window -30..90):
        # (Day 10, Day 9) has |lag|=1 < (Day 0, Day 9) |lag|=9 -> matches (Day 10, Day 9) [lag=-1],
        # leaving Day 0 as FN (since 100 - 0 = 100 > 90) and Day 100 as FP!
        {
            "person_id": 3,
            "condition_concept_id": 192671,
            "true_onset_date": t0,
            "first_observed_date": None,
        },
        {
            "person_id": 3,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=10),
            "first_observed_date": t0 + timedelta(days=10),
        },
        # pid 4: 1 true episode on Day 50, 2 duplicate cohort rows on Day 50 -> TP=1, FP=1, FN=0
        {
            "person_id": 4,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=50),
            "first_observed_date": t0 + timedelta(days=50),
        },
        # pid 6: 2 true episodes (Day 5, Day 15), 1 cohort row on Day 10 -> exact |lag|=5 tie
        # -> must deterministically prefer earliest true date (Day 5, lag = +5)
        {
            "person_id": 6,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=5),
            "first_observed_date": t0 + timedelta(days=5),
        },
        {
            "person_id": 6,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=15),
            "first_observed_date": t0 + timedelta(days=15),
        },
    ]
    persons = [
        {"person_id": 1, "gender_concept_id": 8532},
        {"person_id": 2, "gender_concept_id": 8532},
        {"person_id": 3, "gender_concept_id": 8532},
        {"person_id": 4, "gender_concept_id": 8532},
        {"person_id": 5, "gender_concept_id": 8507},  # Male with zero episodes!
        {"person_id": 6, "gender_concept_id": 8532},
    ]
    oracle = _write_synthetic_oracle(tmp_path, persons=persons, onsets=onsets)

    cohort = {
        "person_id": [1, 1, 1, 2, 2, 3, 3, 4, 4, 6],
        "cohort_start_date": [
            t0 + timedelta(days=12),
            t0 + timedelta(days=199),
            t0 + timedelta(days=210),
            t0 + timedelta(days=5),
            t0 + timedelta(days=15),
            t0 + timedelta(days=9),
            t0 + timedelta(days=100),
            t0 + timedelta(days=50),
            t0 + timedelta(days=50),
            t0 + timedelta(days=10),
        ],
    }

    # First check pid 1 alone (2 true GI bleeds + 3 cohort rows -> exact TP=2, FP=1, FN=0)
    rep_p1 = oracle.evaluate_phenotype(
        cohort,
        "gi_bleed",
        mode="episode",
        population=[1],
        index_window_days=(-30, 90),
        bootstrap_samples=200,
        seed=42,
    )
    m1 = rep_p1.overall
    assert (m1.tp, m1.fp, m1.fn) == (2, 1, 0)
    assert m1.tn is None
    assert m1.specificity is None
    assert m1.npv is None
    assert m1.sensitivity == pytest.approx(1.0)
    assert m1.ppv == pytest.approx(2 / 3)
    assert m1.f1 == pytest.approx(0.8)
    assert m1.sensitivity_ci == ConfidenceInterval(1.0, 1.0)
    assert m1.ppv_ci == ConfidenceInterval(pytest.approx(2 / 3), pytest.approx(2 / 3))
    assert m1.f1_ci == ConfidenceInterval(pytest.approx(0.8), pytest.approx(0.8))
    assert m1.lag.n_matched == 2
    assert m1.lag.n_pre_onset == 1  # lag = -1
    assert m1.lag.n_day0 == 0
    assert m1.lag.mean == pytest.approx(0.5)

    # Check pid 2 tie-breaking (lag = -5)
    rep_p2 = oracle.evaluate_phenotype(cohort, 192671, mode="episode", population=[2])
    assert (rep_p2.overall.tp, rep_p2.overall.fp, rep_p2.overall.fn) == (1, 1, 0)
    assert rep_p2.overall.lag.mean == pytest.approx(-5.0)
    assert rep_p2.overall.lag.n_pre_onset == 1

    # Check pid 3 closer-match precedence (lag = -1, FP=1, FN=1)
    rep_p3 = oracle.evaluate_phenotype(cohort, "gi_bleed", mode="episode", population=[3])
    assert (rep_p3.overall.tp, rep_p3.overall.fp, rep_p3.overall.fn) == (1, 1, 1)
    assert rep_p3.overall.lag.mean == pytest.approx(-1.0)
    assert rep_p3.overall.unobserved_true_cases == 1

    # Check pid 4 duplicate cohort rows (no double counting of single true episode)
    rep_p4 = oracle.evaluate_phenotype(cohort, "gi_bleed", mode="episode", population=[4])
    assert (rep_p4.overall.tp, rep_p4.overall.fp, rep_p4.overall.fn) == (1, 1, 0)
    assert rep_p4.overall.lag.n_day0 == 1

    # Check pid 6 tie-breaking across two true episodes (must pick earliest true date -> lag = +5)
    rep_p6 = oracle.evaluate_phenotype(cohort, "gi_bleed", mode="episode", population=[6])
    assert (rep_p6.overall.tp, rep_p6.overall.fp, rep_p6.overall.fn) == (1, 0, 1)
    assert rep_p6.overall.lag.mean == pytest.approx(5.0)
    assert rep_p6.overall.lag.n_pre_onset == 0

    # Check combined population (pids 1..6, with male pid 5 empty stratum!)
    rep_all = oracle.evaluate_phenotype(
        cohort,
        "gi_bleed",
        mode="episode",
        stratify_by=("sex",),
        bootstrap_samples=400,
        seed=99,
    )
    ma = rep_all.overall
    assert (ma.tp, ma.fp, ma.fn) == (6, 4, 2)
    assert ma.tn is None
    assert ma.sensitivity == pytest.approx(6 / 8)
    assert ma.ppv == pytest.approx(6 / 10)
    assert ma.f1 == pytest.approx(12 / 18)
    assert ma.sensitivity_ci is not None
    assert 0.0 <= ma.sensitivity_ci.lower <= ma.sensitivity <= ma.sensitivity_ci.upper <= 1.0
    assert ma.ppv_ci is not None
    assert 0.0 <= ma.ppv_ci.lower <= ma.ppv <= ma.ppv_ci.upper <= 1.0
    assert ma.f1_ci is not None
    assert 0.0 <= ma.f1_ci.lower <= ma.f1 <= ma.f1_ci.upper <= 1.0
    # Empty male stratum (pid 5) is present with zero counts and None rates
    assert list(rep_all.by_stratum.keys()) == ["sex=F", "sex=M"]
    assert (rep_all.by_stratum["sex=M"].tp, rep_all.by_stratum["sex=M"].fp) == (0, 0)
    assert rep_all.by_stratum["sex=M"].sensitivity is None
    # Reproducibility with same seed
    rep_all_repeat = oracle.evaluate_phenotype(
        cohort,
        "gi_bleed",
        mode="episode",
        stratify_by=("sex",),
        bootstrap_samples=400,
        seed=99,
    )
    assert rep_all == rep_all_repeat


def test_episode_person_clustered_bootstrap_reflects_clustering(tmp_path: Path) -> None:
    """Clustered episodes within fewer persons yield wider bootstrap CIs than independent ones."""
    t0 = date(2020, 1, 1)
    # Scenario A: 100 independent persons, 1 true episode each (50 TP, 50 FN -> sens=0.5)
    persons_ind = [{"person_id": pid} for pid in range(1, 101)]
    onsets_ind = [
        {"person_id": pid, "condition_concept_id": 192671, "true_onset_date": t0}
        for pid in range(1, 101)
    ]
    oracle_ind = _write_synthetic_oracle(tmp_path / "ind", persons=persons_ind, onsets=onsets_ind)
    coh_ind = {"person_id": list(range(1, 51)), "cohort_start_date": [t0] * 50}
    rep_ind = oracle_ind.evaluate_phenotype(
        coh_ind, "gi_bleed", mode="episode", bootstrap_samples=1000, seed=42
    )

    # Scenario B: 10 persons, 10 true episodes each (5 all-TP persons, 5 all-FN persons -> sens=0.5)
    persons_clu = [{"person_id": pid} for pid in range(1, 11)]
    onsets_clu = [
        {
            "person_id": pid,
            "condition_concept_id": 192671,
            "true_onset_date": t0 + timedelta(days=k * 100),
        }
        for pid in range(1, 11)
        for k in range(10)
    ]
    oracle_clu = _write_synthetic_oracle(tmp_path / "clu", persons=persons_clu, onsets=onsets_clu)
    coh_clu = {
        "person_id": [pid for pid in range(1, 6) for _ in range(10)],
        "cohort_start_date": [t0 + timedelta(days=k * 100) for _ in range(5) for k in range(10)],
    }
    rep_clu = oracle_clu.evaluate_phenotype(
        coh_clu, "gi_bleed", mode="episode", bootstrap_samples=1000, seed=42
    )

    assert rep_ind.overall.sensitivity == pytest.approx(0.5)
    assert rep_clu.overall.sensitivity == pytest.approx(0.5)
    assert rep_ind.overall.sensitivity_ci is not None
    assert rep_clu.overall.sensitivity_ci is not None
    width_ind = rep_ind.overall.sensitivity_ci.upper - rep_ind.overall.sensitivity_ci.lower
    width_clu = rep_clu.overall.sensitivity_ci.upper - rep_clu.overall.sensitivity_ci.lower
    # 10 clusters vs 100 independent persons -> clustered CI must be roughly sqrt(10)x wider!
    assert width_clu > width_ind * 2.0


def test_death_condition_and_coded_event_table(tmp_path: Path) -> None:
    """Verify 'death' support across all 3 modes and optional `coded_event_table()`."""
    persons = [
        {"person_id": 1, "true_death_date": date(2019, 6, 1)},  # pre-window death
        {"person_id": 2, "true_death_date": date(2020, 5, 10)},  # in-window death (TP)
        {"person_id": 3, "true_death_date": date(2021, 8, 20)},  # in-window death (FN)
        {"person_id": 4, "true_death_date": None},  # alive, false positive death cohort (FP)
        {"person_id": 5, "true_death_date": None},  # alive (TN)
    ]
    oracle_no_coded = _write_synthetic_oracle(tmp_path / "no_coded", persons=persons, onsets=[])
    assert oracle_no_coded.coded_event_table() is None

    coded_tbl = pa.table(
        {
            "person_id": pa.array([2], type=pa.int64()),
            "condition_concept_id": pa.array([312327], type=pa.int32()),
            "event_date": pa.array([date(2020, 5, 10)], type=pa.date32()),
        }
    )
    oracle = _write_synthetic_oracle(
        tmp_path / "with_coded", persons=persons, onsets=[], coded_events=coded_tbl
    )
    loaded_coded = oracle.coded_event_table()
    assert loaded_coded is not None
    assert loaded_coded.equals(coded_tbl)

    cohort = {
        "person_id": [2, 4],
        "cohort_start_date": [date(2020, 5, 15), date(2021, 1, 1)],
    }

    rep_prev = oracle.evaluate_phenotype(cohort, "death", mode="person_prevalent")
    assert rep_prev.condition_concept_id is None
    assert rep_prev.condition_name == "death"
    # pid 1 died in 2019 (< window_start 2020-01-01) so excluded from the window population;
    # pid 2 is TP, pid 3 is FN, pid 4 is FP, pid 5 is TN
    assert (rep_prev.overall.tp, rep_prev.overall.fp, rep_prev.overall.fn, rep_prev.overall.tn) == (
        1,
        1,
        1,
        1,
    )
    assert rep_prev.overall.unobserved_true_cases == 0
    assert rep_prev.overall.lag.mean == pytest.approx(5.0)

    rep_inc = oracle.evaluate_phenotype(cohort, "mortality", mode="person_incident")
    assert rep_inc.condition_concept_id is None
    assert rep_inc.condition_name == "death"
    # pid 1 excluded (died before 2020-01-01); pid 2 TP, pid 3 FN, pid 4 FP, pid 5 TN
    assert (rep_inc.overall.tp, rep_inc.overall.fp, rep_inc.overall.fn, rep_inc.overall.tn) == (
        1,
        1,
        1,
        1,
    )

    rep_ep = oracle.evaluate_phenotype(cohort, "all_cause_death", mode="episode")
    assert (rep_ep.overall.tp, rep_ep.overall.fp, rep_ep.overall.fn) == (1, 1, 1)
    assert rep_ep.overall.tn is None


def test_validation_errors_and_empty_edge_cases(tmp_path: Path) -> None:
    """Verify loud SpecificationError validation and clean empty-cohort/zero-bootstrap behavior."""
    persons = [{"person_id": 1}, {"person_id": 2}]
    onsets = [{"person_id": 1, "condition_concept_id": 312327, "true_onset_date": date(2021, 1, 1)}]
    oracle = _write_synthetic_oracle(tmp_path, persons=persons, onsets=onsets)
    valid_cohort = {"person_id": [1], "cohort_start_date": ["2021-01-01"]}

    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "not_a_real_condition")
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, 0)
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, True)
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", calendar=("2022-01-01", "2020-01-01"))
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", calendar=("2020/01/01", "2021-01-01"))
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", index_window_days=(10, -5))
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", index_window_days=(True, 10))
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", stratify_by="sex")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", stratify_by=("sex", "sex"))
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", bootstrap_samples=-1)
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", seed=-5)
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", population="1,2")  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", population=[True])
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(valid_cohort, "ami", population=[999])
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype({"person_id": [999], "cohort_start_date": ["2021-01-01"]}, "ami")
    with pytest.raises(SpecificationError):
        oracle.evaluate_phenotype(
            valid_cohort, "ami", population=pa.table({"wrong_col": pa.array([1], type=pa.int64())})
        )

    # Empty cohort + bootstrap_samples=0 handled cleanly
    empty_cohort: dict[str, list[Any]] = {"person_id": [], "cohort_start_date": []}
    rep_empty = oracle.evaluate_phenotype(
        empty_cohort, "ami", mode="person_prevalent", bootstrap_samples=0
    )
    assert (rep_empty.overall.tp, rep_empty.overall.fp, rep_empty.overall.fn) == (0, 0, 1)
    assert rep_empty.overall.tn == 1
    assert rep_empty.overall.sensitivity == pytest.approx(0.0)
    assert rep_empty.overall.sensitivity_ci is not None
    assert rep_empty.overall.ppv is None
    assert rep_empty.overall.ppv_ci is None
    assert rep_empty.overall.f1 == pytest.approx(0.0)
    assert rep_empty.overall.f1_ci is None
    assert rep_empty.overall.lag.n_matched == 0
    assert rep_empty.overall.lag.mean is None

    # Empty population handled cleanly
    rep_zero_pop = oracle.evaluate_phenotype(
        empty_cohort, "ami", mode="episode", population=[], stratify_by=("sex",)
    )
    assert (rep_zero_pop.overall.tp, rep_zero_pop.overall.fp, rep_zero_pop.overall.fn) == (0, 0, 0)
    assert rep_zero_pop.overall.sensitivity is None
    assert rep_zero_pop.by_stratum == {}


# ---------------------------------------------------------------------------
# End-to-end integration test on a real 2,000-patient GP omopsim database
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim_2k_gp_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("m2b_gp_2k")
    sim = osim.Simulation(
        population=osim.Population(n=2_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=202604,
    )
    run = sim.generate(root, oracle=True)
    run.close()
    return root


def _query_cdm_cohort(root: Path, sql: str) -> pa.Table:
    con = duckdb.connect(":memory:")
    try:
        cdm = root / "cdm"
        for name in ("condition_occurrence", "visit_occurrence"):
            p = str((cdm / f"{name}.parquet").resolve()).replace("'", "''")
            con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_parquet('{p}')")
        return con.sql(sql).to_arrow_table()
    finally:
        con.close()


def test_e2e_gp_2k_ami_t2dm_and_gi_bleed_phenotypes(sim_2k_gp_dir: Path) -> None:
    """Evaluate real condition_occurrence cohorts for AMI, T2DM, and GI bleed on 2k GP DB."""
    oracle = OracleHandle.open(sim_2k_gp_dir)

    # 1. AMI (312327): 1-code vs IP/ER-IP-only cohort
    ami_1code = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT person_id, condition_start_date AS cohort_start_date
        FROM condition_occurrence
        WHERE condition_concept_id = 312327
        """,
    )
    ami_ip = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT c.person_id, c.condition_start_date AS cohort_start_date
        FROM condition_occurrence c
        JOIN visit_occurrence v ON v.visit_occurrence_id = c.visit_occurrence_id
        WHERE c.condition_concept_id = 312327
          AND v.visit_concept_id IN (9201, 262)
        """,
    )
    ami_rep_1 = oracle.evaluate_phenotype(
        ami_1code, "ami", mode="person_prevalent", stratify_by=("sex", "age_group")
    )
    ami_rep_ip = oracle.evaluate_phenotype(ami_ip, 312327, mode="person_prevalent")

    assert ami_rep_1.condition_concept_id == 312327
    assert ami_rep_1.condition_name == "ami"
    assert ami_rep_1.overall.tp > 0
    assert ami_rep_1.overall.unobserved_true_cases > 0  # GP misses a subset of true AMIs
    assert ami_rep_1.overall.sensitivity is not None
    assert ami_rep_ip.overall.sensitivity is not None
    assert ami_rep_1.overall.ppv is not None
    assert ami_rep_ip.overall.ppv is not None
    # Restricting to IP-only strictly lowers sensitivity while maintaining >= PPV
    assert 0.0 < ami_rep_ip.overall.sensitivity < ami_rep_1.overall.sensitivity <= 1.0
    assert ami_rep_ip.overall.ppv >= ami_rep_1.overall.ppv
    assert ami_rep_1.overall.lag.mean is not None
    assert ami_rep_1.overall.lag.mean >= 0.0
    assert sum(v.tp for v in ami_rep_1.by_stratum.values()) == ami_rep_1.overall.tp
    assert sum(v.fn for v in ami_rep_1.by_stratum.values()) == ami_rep_1.overall.fn

    # AMI incident mode over a sub-window
    ami_inc = oracle.evaluate_phenotype(
        ami_1code,
        "ami",
        mode="person_incident",
        calendar=("2018-01-01", "2023-12-31"),
        index_window_days=(-30, 90),
    )
    assert ami_inc.overall.tp > 0
    assert ami_inc.overall.sensitivity is not None and ami_inc.overall.sensitivity > 0.0
    assert ami_inc.overall.unobserved_true_cases >= 0

    # 2. T2DM (201826): 1-code vs >=2-code cohort
    t2dm_1code = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT person_id, condition_start_date AS cohort_start_date
        FROM condition_occurrence
        WHERE condition_concept_id = 201826
        """,
    )
    t2dm_2code = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT person_id, MIN(condition_start_date) AS cohort_start_date
        FROM condition_occurrence
        WHERE condition_concept_id = 201826
        GROUP BY person_id
        HAVING COUNT(*) >= 2
        """,
    )
    t2dm_rep_1 = oracle.evaluate_phenotype(t2dm_1code, "t2dm", mode="person_prevalent")
    t2dm_rep_2 = oracle.evaluate_phenotype(t2dm_2code, 201826, mode="person_prevalent")

    assert t2dm_rep_1.overall.tp > 0
    assert t2dm_rep_1.overall.unobserved_true_cases > 0
    assert t2dm_rep_1.overall.sensitivity is not None
    assert t2dm_rep_2.overall.sensitivity is not None
    assert t2dm_rep_1.overall.ppv is not None
    assert t2dm_rep_2.overall.ppv is not None
    assert 0.0 < t2dm_rep_2.overall.sensitivity <= t2dm_rep_1.overall.sensitivity <= 1.0
    assert t2dm_rep_2.overall.ppv >= t2dm_rep_1.overall.ppv

    # 3. GI Bleed (192671): broad (GI bleed OR peptic ulcer) vs 1-code vs IP-only
    # Demonstrates strict Sens/PPV tradeoff + episode-mode matching with person-clustered CIs
    gi_broad = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT person_id, condition_start_date AS cohort_start_date
        FROM condition_occurrence
        WHERE condition_concept_id IN (192671, 4027663)
        """,
    )
    gi_1code = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT person_id, condition_start_date AS cohort_start_date
        FROM condition_occurrence
        WHERE condition_concept_id = 192671
        """,
    )
    gi_ip = _query_cdm_cohort(
        sim_2k_gp_dir,
        """
        SELECT c.person_id, c.condition_start_date AS cohort_start_date
        FROM condition_occurrence c
        JOIN visit_occurrence v ON v.visit_occurrence_id = c.visit_occurrence_id
        WHERE c.condition_concept_id = 192671
          AND v.visit_concept_id IN (9201, 262)
        """,
    )

    gi_rep_broad = oracle.evaluate_phenotype(gi_broad, "gi_bleed", mode="person_prevalent")
    gi_rep_1 = oracle.evaluate_phenotype(gi_1code, "gi_bleed", mode="person_prevalent")
    gi_rep_ip = oracle.evaluate_phenotype(gi_ip, "gi_bleed", mode="person_prevalent")

    assert gi_rep_1.overall.unobserved_true_cases >= 0
    assert gi_rep_broad.overall.sensitivity is not None
    assert gi_rep_1.overall.sensitivity is not None
    assert gi_rep_ip.overall.sensitivity is not None
    assert gi_rep_broad.overall.ppv is not None
    assert gi_rep_1.overall.ppv is not None
    assert gi_rep_ip.overall.ppv is not None

    # Realistic Sens/PPV tradeoff: broad >= 1-code > IP-only on sensitivity,
    # while IP-only >= 1-code > broad on PPV!
    assert gi_rep_broad.overall.sensitivity >= gi_rep_1.overall.sensitivity
    assert gi_rep_1.overall.sensitivity > gi_rep_ip.overall.sensitivity > 0.0
    assert gi_rep_broad.overall.ppv < gi_rep_1.overall.ppv <= gi_rep_ip.overall.ppv

    # Episode-mode evaluation for GI bleed (recurrent acute outcome)
    gi_ep_1 = oracle.evaluate_phenotype(
        gi_1code,
        "gi_bleed",
        mode="episode",
        index_window_days=(-30, 90),
        stratify_by=("sex",),
        bootstrap_samples=200,
        seed=42,
    )
    gi_ep_ip = oracle.evaluate_phenotype(
        gi_ip,
        "gi_bleed",
        mode="episode",
        index_window_days=(-30, 90),
        bootstrap_samples=200,
        seed=42,
    )
    assert gi_ep_1.overall.tn is None
    assert gi_ep_1.overall.specificity is None
    assert gi_ep_1.overall.npv is None
    assert gi_ep_1.overall.tp > gi_ep_ip.overall.tp > 0
    assert gi_ep_1.overall.sensitivity is not None
    assert gi_ep_ip.overall.sensitivity is not None
    assert gi_ep_1.overall.sensitivity > gi_ep_ip.overall.sensitivity
    assert gi_ep_1.overall.sensitivity_ci is not None
    assert gi_ep_1.overall.ppv_ci is not None
    assert gi_ep_1.overall.f1_ci is not None
    assert gi_ep_1.overall.unobserved_true_cases >= 0
    assert sum(v.tp for v in gi_ep_1.by_stratum.values()) == gi_ep_1.overall.tp
    assert sum(v.fp for v in gi_ep_1.by_stratum.values()) == gi_ep_1.overall.fp
    assert sum(v.fn for v in gi_ep_1.by_stratum.values()) == gi_ep_1.overall.fn
