"""M1A Epidemiologic ground-truth oracle tests (`true_incidence` and `true_prevalence`)."""

from __future__ import annotations

import math
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest
from scipy.stats import chi2, norm

import omopsim as osim
from omopsim.oracle import CONDITION_ALIASES, resolve_condition

_DAYS_PER_YEAR = 365.25
_Z_95 = float(norm.ppf(0.975))
_POISSON_ZERO_UPPER = -math.log(0.025)


def _completed_age_years(birth: date, ref: date) -> int:
    return ref.year - birth.year - (1 if (ref.month, ref.day) < (birth.month, birth.day) else 0)


def _age_band(age: int) -> str:
    if age < 40:
        return "<40"
    if age < 65:
        return "40-64"
    if age < 80:
        return "65-79"
    return "80+"


def _numpy_true_incidence(
    person_tbl: pa.Table,
    onset_tbl: pa.Table,
    condition_id: int | None,
    intervals: list[tuple[date, date]],
    *,
    first_ever: bool = True,
    washout_days: int = 0,
    min_age: int | None = None,
    max_age: int | None = None,
    stratify_by: tuple[str, ...] = (),
) -> dict[tuple[Any, ...], tuple[int, float, int, float, float, float]]:
    """Independent reference implementation directly in Python/NumPy."""
    pids = person_tbl["person_id"].to_pylist()
    genders = person_tbl["gender_concept_id"].to_pylist()
    births = person_tbl["true_birth_date"].to_pylist()
    deaths = person_tbl["true_death_date"].to_pylist()

    onsets_by_pid: dict[int, list[date]] = {}
    if condition_id is not None:
        o_pids = onset_tbl["person_id"].to_pylist()
        o_cids = onset_tbl["condition_concept_id"].to_pylist()
        o_dates = onset_tbl["true_onset_date"].to_pylist()
        for pid, cid, dt in zip(o_pids, o_cids, o_dates, strict=True):
            if cid == condition_id:
                onsets_by_pid.setdefault(pid, []).append(dt)
        for lst in onsets_by_pid.values():
            lst.sort()

    # key -> [persons_at_risk, total_days, events]
    acc: dict[tuple[Any, ...], list[int]] = {}
    if not stratify_by:
        for w_start, w_end in intervals:
            acc[(w_start, w_end)] = [0, 0, 0]

    for pid, gender, birth, death in zip(pids, genders, births, deaths, strict=True):
        sex = "F" if gender == 8532 else ("M" if gender == 8507 else "U")
        p_onsets = onsets_by_pid.get(pid, [])
        for w_start, w_end in intervals:
            if birth > w_start:
                continue
            if death is not None and death < w_start:
                continue
            age = _completed_age_years(birth, w_start)
            if min_age is not None and age < min_age:
                continue
            if max_age is not None and age > max_age:
                continue

            if condition_id is None:
                # Death
                is_event = 1 if (death is not None and death <= w_end) else 0
                eff_end = min(w_end, death) if death is not None else w_end
            else:
                if first_ever:
                    if p_onsets and p_onsets[0] < w_start:
                        continue
                    censor_cap = min(w_end, death) if death is not None else w_end
                    first_in = (
                        p_onsets[0] if (p_onsets and w_start <= p_onsets[0] <= censor_cap) else None
                    )
                else:
                    if washout_days > 0 and any(
                        1 <= (w_start - d).days <= washout_days for d in p_onsets
                    ):
                        continue
                    censor_cap = min(w_end, death) if death is not None else w_end
                    in_win = [d for d in p_onsets if w_start <= d <= censor_cap]
                    first_in = in_win[0] if in_win else None
                is_event = 1 if first_in is not None else 0
                eff_end = min(
                    w_end,
                    death if death is not None else w_end,
                    first_in if first_in is not None else w_end,
                )

            days = max(0, (eff_end - w_start).days + 1)
            key_parts: list[Any] = [w_start, w_end]
            for s in stratify_by:
                key_parts.append(sex if s == "sex" else _age_band(age))
            key = tuple(key_parts)
            slot = acc.setdefault(key, [0, 0, 0])
            slot[0] += 1
            slot[1] += days
            slot[2] += is_event

    result: dict[tuple[Any, ...], tuple[int, float, int, float, float, float]] = {}
    for key, (n_risk, total_days, ev) in acc.items():
        py = float(total_days) / _DAYS_PER_YEAR
        if py <= 0.0:
            rate = lo = hi = float("nan")
        else:
            rate = float(ev) / py * 1000.0
            if ev == 0:
                lo = 0.0
                hi = _POISSON_ZERO_UPPER / py * 1000.0
            else:
                lo = 0.5 * float(chi2.ppf(0.025, 2.0 * ev)) / py * 1000.0
                hi = 0.5 * float(chi2.ppf(0.975, 2.0 * (ev + 1.0))) / py * 1000.0
        result[key] = (n_risk, py, ev, rate, lo, hi)
    return result


def _numpy_true_prevalence(
    person_tbl: pa.Table,
    onset_tbl: pa.Table,
    condition_id: int,
    dates: list[date],
    *,
    min_age: int | None = None,
    max_age: int | None = None,
    stratify_by: tuple[str, ...] = (),
) -> dict[tuple[Any, ...], tuple[int, int, float, float, float]]:
    """Independent reference point-prevalence implementation in Python/NumPy."""
    pids = person_tbl["person_id"].to_pylist()
    genders = person_tbl["gender_concept_id"].to_pylist()
    births = person_tbl["true_birth_date"].to_pylist()
    deaths = person_tbl["true_death_date"].to_pylist()

    first_onset: dict[int, date] = {}
    for pid, cid, dt in zip(
        onset_tbl["person_id"].to_pylist(),
        onset_tbl["condition_concept_id"].to_pylist(),
        onset_tbl["true_onset_date"].to_pylist(),
        strict=True,
    ):
        if cid == condition_id:
            prev = first_onset.get(pid)
            if prev is None or dt < prev:
                first_onset[pid] = dt

    acc: dict[tuple[Any, ...], list[int]] = {}
    if not stratify_by:
        for d in dates:
            acc[(d,)] = [0, 0]

    for pid, gender, birth, death in zip(pids, genders, births, deaths, strict=True):
        sex = "F" if gender == 8532 else ("M" if gender == 8507 else "U")
        fo = first_onset.get(pid)
        for d in dates:
            if birth > d:
                continue
            if death is not None and death <= d:
                continue
            age = _completed_age_years(birth, d)
            if min_age is not None and age < min_age:
                continue
            if max_age is not None and age > max_age:
                continue
            is_case = 1 if (fo is not None and fo <= d) else 0
            key_parts: list[Any] = [d]
            for s in stratify_by:
                key_parts.append(sex if s == "sex" else _age_band(age))
            key = tuple(key_parts)
            slot = acc.setdefault(key, [0, 0])
            slot[0] += 1
            slot[1] += is_case

    z2 = _Z_95 * _Z_95
    out: dict[tuple[Any, ...], tuple[int, int, float, float, float]] = {}
    for key, (denom, cases) in acc.items():
        if denom == 0:
            p = lo = hi = float("nan")
        else:
            p = cases / denom
            d_f = float(denom)
            w_denom = 1.0 + z2 / d_f
            center = (p + 0.5 * z2 / d_f) / w_denom
            margin = (_Z_95 * math.sqrt((p * (1.0 - p) + 0.25 * z2 / d_f) / d_f)) / w_denom
            lo = 0.0 if cases == 0 else max(0.0, center - margin)
            hi = 1.0 if cases == denom else min(1.0, center + margin)
        out[key] = (denom, cases, p, lo, hi)
    return out


@pytest.fixture(scope="module")
def sim_15k_oracle(tmp_path_factory: pytest.TempPathFactory) -> osim.OracleHandle:
    root = tmp_path_factory.mktemp("epi_15k")
    sim = osim.Simulation(
        population=osim.Population(n=15_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=202601,
    )
    run = sim.generate(root, oracle=True)
    assert run.oracle is not None
    oracle = run.oracle
    run.close()
    return oracle


@pytest.fixture(scope="module")
def sim_2k_oracle(tmp_path_factory: pytest.TempPathFactory) -> osim.OracleHandle:
    root = tmp_path_factory.mktemp("epi_2k")
    sim = osim.Simulation(
        population=osim.Population(n=2_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=202602,
    )
    run = sim.generate(root, oracle=True)
    assert run.oracle is not None
    oracle = run.oracle
    run.close()
    return oracle


def test_true_incidence_exact_match_numpy_reference(sim_2k_oracle: osim.OracleHandle) -> None:
    """Incidence for ami, stroke, t2dm, death, and 312327 matches independent NumPy to < 1e-10."""
    person_tbl = sim_2k_oracle.person_table()
    onset_tbl = sim_2k_oracle.disease_onset_table()
    annual_intervals = [(date(y, 1, 1), date(y, 12, 31)) for y in range(2016, 2025)]

    expected_cols = [
        "interval_start",
        "interval_end",
        "persons_at_risk",
        "person_years",
        "events",
        "incidence_rate_per_1000_py",
        "ci_lower_per_1000_py",
        "ci_upper_per_1000_py",
    ]

    cases: list[tuple[int | str, int | None]] = [
        ("ami", 312327),
        (312327, 312327),
        ("stroke", 443454),
        ("t2dm", 201826),
        ("death", None),
        ("negative_control:0", 139099),
    ]

    ami_str_tbl: pa.Table | None = None
    ami_int_tbl: pa.Table | None = None

    for cond, cid in cases:
        tbl = sim_2k_oracle.true_incidence(cond, by_year=True)
        assert tbl.column_names == expected_cols
        assert tbl.num_rows == len(annual_intervals)
        if cond == "ami":
            ami_str_tbl = tbl
        elif cond == 312327:
            ami_int_tbl = tbl

        ref = _numpy_true_incidence(person_tbl, onset_tbl, cid, annual_intervals, first_ever=True)
        rows = tbl.to_pylist()
        for row in rows:
            key = (row["interval_start"], row["interval_end"])
            r_n, r_py, r_ev, r_rate, r_lo, r_hi = ref[key]
            assert row["persons_at_risk"] == r_n
            assert row["events"] == r_ev
            assert abs(row["person_years"] - r_py) < 1e-12
            assert abs(row["incidence_rate_per_1000_py"] - r_rate) < 1e-10
            assert abs(row["ci_lower_per_1000_py"] - r_lo) < 1e-10
            assert abs(row["ci_upper_per_1000_py"] - r_hi) < 1e-10

        # Conservation law: by_year=False matches sum of annual PY and events!
        overall = sim_2k_oracle.true_incidence(cond, by_year=False)
        assert overall.num_rows == 1
        ov_row = overall.to_pylist()[0]
        assert ov_row["interval_start"] == date(2016, 1, 1)
        assert ov_row["interval_end"] == date(2024, 12, 31)
        assert ov_row["events"] == sum(r["events"] for r in rows)
        assert abs(ov_row["person_years"] - sum(r["person_years"] for r in rows)) < 1e-10

        ref_ov = _numpy_true_incidence(
            person_tbl, onset_tbl, cid, [(date(2016, 1, 1), date(2024, 12, 31))], first_ever=True
        )[(date(2016, 1, 1), date(2024, 12, 31))]
        assert abs(ov_row["incidence_rate_per_1000_py"] - ref_ov[3]) < 1e-10
        assert abs(ov_row["ci_lower_per_1000_py"] - ref_ov[4]) < 1e-10
        assert abs(ov_row["ci_upper_per_1000_py"] - ref_ov[5]) < 1e-10

    assert ami_str_tbl is not None and ami_int_tbl is not None
    assert ami_str_tbl.equals(ami_int_tbl)


def test_true_incidence_recurrent_washout_clipping_and_zero_events(
    sim_2k_oracle: osim.OracleHandle,
) -> None:
    """Verify first_ever=False + washout_days, clipped calendars, stratification, and 0-event CI."""
    person_tbl = sim_2k_oracle.person_table()
    onset_tbl = sim_2k_oracle.disease_onset_table()

    # 1. Clipped calendar + first_ever=False with washout_days=0 and washout_days=365 on gi_bleed
    clip_cal = ("2017-06-15", "2020-03-10")
    clip_ivs = [
        (date(2017, 6, 15), date(2017, 12, 31)),
        (date(2018, 1, 1), date(2018, 12, 31)),
        (date(2019, 1, 1), date(2019, 12, 31)),
        (date(2020, 1, 1), date(2020, 3, 10)),
    ]
    for washout in (0, 365):
        tbl = sim_2k_oracle.true_incidence(
            "gi_bleed",
            calendar=clip_cal,
            by_year=True,
            stratify_by=("sex", "age_group"),
            min_age=40,
            max_age=79,
            first_ever=False,
            washout_days=washout,
        )
        assert tbl.column_names == [
            "interval_start",
            "interval_end",
            "sex",
            "age_group",
            "persons_at_risk",
            "person_years",
            "events",
            "incidence_rate_per_1000_py",
            "ci_lower_per_1000_py",
            "ci_upper_per_1000_py",
        ]
        # Only 40-64 and 65-79 bands can appear under min_age=40, max_age=79
        assert set(tbl["age_group"].to_pylist()) == {"40-64", "65-79"}

        ref = _numpy_true_incidence(
            person_tbl,
            onset_tbl,
            192671,
            clip_ivs,
            first_ever=False,
            washout_days=washout,
            min_age=40,
            max_age=79,
            stratify_by=("sex", "age_group"),
        )
        assert tbl.num_rows == len(ref)
        for row in tbl.to_pylist():
            key = (row["interval_start"], row["interval_end"], row["sex"], row["age_group"])
            r_n, r_py, r_ev, r_rate, r_lo, r_hi = ref[key]
            assert row["persons_at_risk"] == r_n
            assert row["events"] == r_ev
            assert abs(row["person_years"] - r_py) < 1e-12
            assert abs(row["incidence_rate_per_1000_py"] - r_rate) < 1e-10
            assert abs(row["ci_lower_per_1000_py"] - r_lo) < 1e-10
            assert abs(row["ci_upper_per_1000_py"] - r_hi) < 1e-10

    # 2. Exact zero-event Poisson CI: dementia is age-gated >= 55 so max_age=39 has 0 events
    zero_tbl = sim_2k_oracle.true_incidence("dementia", by_year=False, max_age=39)
    assert zero_tbl.num_rows == 1
    zrow = zero_tbl.to_pylist()[0]
    assert zrow["persons_at_risk"] > 0
    assert zrow["person_years"] > 0.0
    assert zrow["events"] == 0
    assert zrow["incidence_rate_per_1000_py"] == 0.0
    assert zrow["ci_lower_per_1000_py"] == 0.0
    expected_upper = _POISSON_ZERO_UPPER / zrow["person_years"] * 1000.0
    assert abs(zrow["ci_upper_per_1000_py"] - expected_upper) < 1e-12
    assert abs(zrow["ci_upper_per_1000_py"] - 3.6889 / zrow["person_years"] * 1000.0) < (
        1e-4 / zrow["person_years"] * 1000.0
    )


def test_monotonic_age_stratified_mortality_and_ami_incidence(
    sim_15k_oracle: osim.OracleHandle,
) -> None:
    """Mortality and AMI incidence increase strictly monotonically across OHDSI age bands."""
    expected_order = ["<40", "40-64", "65-79", "80+"]

    for cond in ("death", "ami"):
        tbl = sim_15k_oracle.true_incidence(cond, by_year=False, stratify_by=("age_group",))
        assert tbl["age_group"].to_pylist() == expected_order
        rates = tbl["incidence_rate_per_1000_py"].to_numpy()
        ci_lo = tbl["ci_lower_per_1000_py"].to_numpy()
        ci_hi = tbl["ci_upper_per_1000_py"].to_numpy()

        # Strictly monotonic: 80+ > 65-79 > 40-64 > <40
        assert rates[3] > rates[2] > rates[1] > rates[0], (
            f"Expected monotonic age-stratified incidence for {cond}, got {rates.tolist()}"
        )
        # CIs bracket point estimate and stay non-negative
        assert np.all(ci_lo >= 0.0)
        assert np.all(ci_lo <= rates)
        assert np.all(rates <= ci_hi)


def test_true_prevalence_monotonic_chronic_and_exact_numpy(
    sim_15k_oracle: osim.OracleHandle,
    sim_2k_oracle: osim.OracleHandle,
) -> None:
    """Chronic point prevalence grows monotonically over calendar years with exact Wilson CIs."""
    # 1. Monotonic growth across 2016..2024 on 15k cohort for t2dm, afib, htn
    for cond in ("t2dm", "afib", "htn"):
        tbl = sim_15k_oracle.true_prevalence(cond)
        assert tbl.column_names == [
            "index_date",
            "denominator",
            "cases",
            "prevalence",
            "ci_lower",
            "ci_upper",
        ]
        assert tbl["index_date"].to_pylist() == [date(y, 1, 1) for y in range(2016, 2025)]
        prev = tbl["prevalence"].to_numpy()
        ci_lo = tbl["ci_lower"].to_numpy()
        ci_hi = tbl["ci_upper"].to_numpy()

        assert np.all(np.diff(prev) > 0.0), (
            f"Expected strictly increasing prevalence for {cond}, got {prev.tolist()}"
        )
        assert np.all(ci_lo >= 0.0)
        assert np.all(ci_hi <= 1.0)
        assert np.all(ci_lo < prev)
        assert np.all(prev < ci_hi)

    # 2. Exact match against independent NumPy implementation (stratified + age-filtered)
    person_tbl = sim_2k_oracle.person_table()
    onset_tbl = sim_2k_oracle.disease_onset_table()
    custom_dates = ["2016-07-01", "2019-01-01", "2023-06-15"]
    parsed_dates = [date.fromisoformat(d) for d in custom_dates]

    tbl = sim_2k_oracle.true_prevalence(
        "t2dm",
        dates=custom_dates,
        stratify_by=("age_group", "sex"),
        min_age=30,
        max_age=85,
    )
    assert tbl.column_names == [
        "index_date",
        "age_group",
        "sex",
        "denominator",
        "cases",
        "prevalence",
        "ci_lower",
        "ci_upper",
    ]
    ref = _numpy_true_prevalence(
        person_tbl,
        onset_tbl,
        201826,
        parsed_dates,
        min_age=30,
        max_age=85,
        stratify_by=("age_group", "sex"),
    )
    assert tbl.num_rows == len(ref)
    for row in tbl.to_pylist():
        key = (row["index_date"], row["age_group"], row["sex"])
        r_den, r_cases, r_p, r_lo, r_hi = ref[key]
        assert row["denominator"] == r_den
        assert row["cases"] == r_cases
        assert abs(row["prevalence"] - r_p) < 1e-12
        assert abs(row["ci_lower"] - r_lo) < 1e-12
        assert abs(row["ci_upper"] - r_hi) < 1e-12
        assert 0.0 <= row["ci_lower"] <= row["prevalence"] <= row["ci_upper"] <= 1.0


def test_condition_resolution_and_validation_errors(sim_2k_oracle: osim.OracleHandle) -> None:
    """Canonical aliases resolve cleanly and invalid inputs raise SpecificationError."""
    required_aliases = (
        "ami",
        "stroke",
        "gi_bleed",
        "t2dm",
        "afib",
        "htn",
        "ckd",
        "chf",
        "cad",
        "copd",
        "dementia",
        "pneumonia",
        "sepsis",
        "oa",
        "depression",
        "malignancy",
    )
    for alias in required_aliases:
        resolved = resolve_condition(alias)
        assert not resolved.is_death
        assert resolved.concept_id == CONDITION_ALIASES[alias]

    death_res = resolve_condition("death")
    assert death_res.is_death and death_res.concept_id is None

    nc0 = resolve_condition("negative_control:0")
    nc24 = resolve_condition("negative_control:24")
    assert nc0.concept_id == 139099 and nc24.concept_id == 195562

    # Numeric string ID matches integer ID and canonical alias bit-for-bit
    assert sim_2k_oracle.true_incidence("312327", by_year=False).equals(
        sim_2k_oracle.true_incidence(312327, by_year=False)
    )
    assert sim_2k_oracle.true_prevalence("201826").equals(sim_2k_oracle.true_prevalence("t2dm"))

    # Zero-case point prevalence boundary (dementia age-gated >= 55 -> 0 cases under max_age=39)
    zprev = sim_2k_oracle.true_prevalence("dementia", dates=["2020-01-01"], max_age=39)
    assert zprev.num_rows == 1
    zprow = zprev.to_pylist()[0]
    assert zprow["denominator"] > 0
    assert zprow["cases"] == 0
    assert zprow["prevalence"] == 0.0
    assert zprow["ci_lower"] == 0.0
    z2 = _Z_95 * _Z_95
    assert abs(zprow["ci_upper"] - z2 / (zprow["denominator"] + z2)) < 1e-12

    # Empty eligible population (min_age=120): unstratified keeps rows with NaN; stratified is empty
    empty_inc = sim_2k_oracle.true_incidence("ami", by_year=False, min_age=120)
    assert empty_inc.num_rows == 1
    ei = empty_inc.to_pylist()[0]
    assert ei["persons_at_risk"] == 0 and ei["person_years"] == 0.0 and ei["events"] == 0
    assert math.isnan(ei["incidence_rate_per_1000_py"])
    assert math.isnan(ei["ci_lower_per_1000_py"]) and math.isnan(ei["ci_upper_per_1000_py"])

    empty_inc_strat = sim_2k_oracle.true_incidence(
        "ami", by_year=False, stratify_by=("age_group",), min_age=120
    )
    assert empty_inc_strat.num_rows == 0
    assert empty_inc_strat.column_names == [
        "interval_start",
        "interval_end",
        "age_group",
        "persons_at_risk",
        "person_years",
        "events",
        "incidence_rate_per_1000_py",
        "ci_lower_per_1000_py",
        "ci_upper_per_1000_py",
    ]

    empty_prev = sim_2k_oracle.true_prevalence("t2dm", dates=["2020-01-01"], min_age=120)
    assert empty_prev.num_rows == 1
    ep = empty_prev.to_pylist()[0]
    assert ep["denominator"] == 0 and ep["cases"] == 0
    assert math.isnan(ep["prevalence"])
    assert math.isnan(ep["ci_lower"]) and math.isnan(ep["ci_upper"])

    # Invalid conditions
    for bad_cond in (
        "",
        "   ",
        "not_a_real_condition",
        "negative_control:25",
        "negative_control:-1",
        "negative_control:abc",
        0,
        -42,
        2_147_483_648,
        True,
    ):
        with pytest.raises(osim.SpecificationError):
            sim_2k_oracle.true_incidence(bad_cond)  # type: ignore[arg-type]
        with pytest.raises(osim.SpecificationError):
            sim_2k_oracle.true_prevalence(bad_cond)  # type: ignore[arg-type]

    # Death rejected for point prevalence
    for death_alias in ("death", "DEATH", "mortality", "all_cause_death"):
        with pytest.raises(osim.SpecificationError, match="death"):
            sim_2k_oracle.true_prevalence(death_alias)

    # Invalid stratify_by
    for bad_strata in (
        ("race",),
        ("sex", "sex"),
        "sex",
        ("age",),
    ):
        with pytest.raises(osim.SpecificationError):
            sim_2k_oracle.true_incidence("ami", stratify_by=bad_strata)  # type: ignore[arg-type]
        with pytest.raises(osim.SpecificationError):
            sim_2k_oracle.true_prevalence("t2dm", stratify_by=bad_strata)  # type: ignore[arg-type]

    # Invalid age bounds, calendar, washout, dates
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_incidence("ami", min_age=-1)
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_incidence("ami", min_age=70, max_age=50)
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_incidence("ami", washout_days=-1)
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_incidence("ami", calendar=("2022-01-01", "2018-01-01"))
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_prevalence("t2dm", dates=[])
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_prevalence("t2dm", dates="2020-01-01")  # type: ignore[arg-type]
    with pytest.raises(osim.SpecificationError):
        sim_2k_oracle.true_prevalence("t2dm", dates=["2020-01-01", "2020-01-01"])


def test_exact_site_invariance_gp_vs_claims(tmp_path: Path) -> None:
    """gp vs claims runs with identical (population, clinical, seed) give bit-identical results."""
    pop = osim.Population(n=1_500, calendar=("2016-01-01", "2024-12-31"))
    clin = osim.ClinicalModel.general_population(background_cloud_size=0)

    d_gp = tmp_path / "gp"
    d_claims = tmp_path / "claims"
    run_gp = osim.Simulation(
        population=pop, clinical=clin, site=osim.SiteProfile.preset("gp"), seed=909
    ).generate(d_gp, oracle=True)
    run_claims = osim.Simulation(
        population=pop, clinical=clin, site=osim.SiteProfile.preset("claims"), seed=909
    ).generate(d_claims, oracle=True)

    try:
        assert run_gp.oracle is not None and run_claims.oracle is not None
        o_gp = run_gp.oracle
        o_cl = run_claims.oracle

        for cond in ("ami", "stroke", "gi_bleed", "t2dm", "death", 312327, "negative_control:2"):
            assert o_gp.true_incidence(cond, by_year=True).equals(
                o_cl.true_incidence(cond, by_year=True)
            )
            assert o_gp.true_incidence(
                cond, by_year=False, stratify_by=("sex", "age_group")
            ).equals(o_cl.true_incidence(cond, by_year=False, stratify_by=("sex", "age_group")))

        for cond in ("t2dm", "afib", "htn", "ckd", 201826):
            assert o_gp.true_prevalence(cond).equals(o_cl.true_prevalence(cond))
            assert o_gp.true_prevalence(cond, stratify_by=("sex", "age_group")).equals(
                o_cl.true_prevalence(cond, stratify_by=("sex", "age_group"))
            )
    finally:
        run_gp.close()
        run_claims.close()
