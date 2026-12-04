"""M4b-B tests: Python/CLI Oracle parity, legacy DuckDB parity, conditional_hr,
marginal_effect (RMST, non-collapsibility, non-PH), and loud true_hr refusals.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from omopsim import (
    CausalScenarioConfig,
    ClinicalModel,
    CustomTcoPathway,
    MarginalEffectReport,
    NonlinearHazardConfig,
    OracleHandle,
    Population,
    Simulation,
    SiteProfile,
    SpecificationError,
)

_EPOCH = date(1970, 1, 1)
_DAYS_PER_YEAR = 365.25
_ULCER_CONCEPT_ID = 4_027_663
_FEMALE_CONCEPT_ID = 8_532
_RISK_COLS = (
    "true_risk",
    "true_risk_se",
    "true_survival",
    "true_competing_death_risk",
    "true_annual_hazard",
)


def _find_cli() -> Path:
    env = os.environ.get("OMOPSIM_CLI")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    exe_name = "omopsim-cli.exe" if os.name == "nt" else "omopsim-cli"
    repo_bin = Path(__file__).resolve().parents[1] / "rust" / "target" / "release" / exe_name
    if repo_bin.is_file():
        return repo_bin
    on_path = shutil.which(exe_name) or shutil.which("omopsim-cli")
    if on_path:
        return Path(on_path)
    pytest.fail(
        "Standalone `omopsim-cli` binary not found. Build it via "
        "`cargo build --release --bin omopsim-cli` in `rust/` or set OMOPSIM_CLI."
    )


def _run_cli_oracle(
    cli_path: Path,
    oracle_dir: Path,
    cohort_path: Path,
    outcome: str,
    *,
    horizon: float = 365.0,
    intervention: str = "observed",
    peer_intervention: str | None = None,
    out_path: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    cmd = [
        str(cli_path),
        "oracle",
        "--oracle-dir",
        str(oracle_dir),
        "--cohort",
        str(cohort_path),
        "--outcome",
        outcome,
        "--horizon",
        str(horizon),
        "--intervention",
        intervention,
    ]
    if peer_intervention is not None:
        cmd.extend(["--peer-intervention", peer_intervention])
    if out_path is not None:
        cmd.extend(["--out", str(out_path)])
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"omopsim-cli oracle failed ({res.returncode}): {res.stderr}"
    return res


def _parse_csv_oracle(text: str) -> dict[str, Any]:
    reader = csv.DictReader(io.StringIO(text))
    rows = list(reader)
    return {
        "person_id": np.array([int(r["person_id"]) for r in rows], dtype=np.int64),
        "cohort_start_date": [r["cohort_start_date"] for r in rows],
        **{col: np.array([float(r[col]) for r in rows], dtype=np.float64) for col in _RISK_COLS},
    }


def _parse_parquet_oracle(path: Path) -> dict[str, Any]:
    tbl = pq.read_table(path)
    return {
        "person_id": tbl["person_id"].to_numpy().astype(np.int64),
        "cohort_start_date": [d.isoformat() for d in tbl["cohort_start_date"].to_pylist()],
        **{col: tbl[col].to_numpy().astype(np.float64) for col in _RISK_COLS},
    }


def _assert_oracle_parity(
    py_tbl: pa.Table,
    other: dict[str, Any],
    *,
    atol: float = 1e-12,
    label: str = "",
) -> None:
    py_pids = py_tbl["person_id"].to_numpy().astype(np.int64)
    py_dates = [d.isoformat() for d in py_tbl["cohort_start_date"].to_pylist()]
    assert np.array_equal(py_pids, other["person_id"]), f"{label}: person_id mismatch"
    assert py_dates == other["cohort_start_date"], f"{label}: cohort_start_date mismatch"
    for col in _RISK_COLS:
        py_vals = py_tbl[col].to_numpy().astype(np.float64)
        other_vals = other[col]
        max_diff = float(np.max(np.abs(py_vals - other_vals))) if len(py_vals) else 0.0
        assert max_diff < atol, f"{label}: column {col} max_diff={max_diff:.3e} >= {atol:.1e}"


def _alive_cohort(
    oracle: OracleHandle,
    *,
    limit: int = 80,
    index_date: date = date(2019, 1, 1),
    stagger_days: int = 0,
) -> pa.Table:
    persons = oracle.person_table()
    pids_all: list[int] = persons["person_id"].to_pylist()
    deaths_all: list[date | None] = persons["true_death_date"].to_pylist()
    chosen_pids: list[int] = []
    chosen_dates: list[date] = []
    for pid, death_dt in zip(pids_all, deaths_all, strict=True):
        dt = index_date + timedelta(days=(len(chosen_pids) * stagger_days))
        if death_dt is None or death_dt > dt:
            chosen_pids.append(int(pid))
            chosen_dates.append(dt)
            if len(chosen_pids) >= limit:
                break
    assert len(chosen_pids) > 0
    return pa.table(
        {
            "person_id": pa.array(chosen_pids, type=pa.int64()),
            "cohort_start_date": pa.array(chosen_dates, type=pa.date32()),
        }
    )


def test_cli_oracle_row_level_parity_csv_parquet_and_stdout(tmp_path: Path) -> None:
    cli_path = _find_cli()
    demo_tco = CustomTcoPathway.positive_control(
        "demo_tco",
        true_hr=1.65,
        initiation_annual_rate=0.25,
        baseline_outcome_annual_rate=0.04,
    )
    sim = Simulation(
        population=Population(n=300, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=25,
            nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
            custom_tcos=(demo_tco,),
        ),
        site=SiteProfile.preset("gp"),
        seed=101,
    )
    run_dir = tmp_path / "sim_cli_parity"
    run = sim.generate(run_dir, oracle=True)
    oracle = run.oracle
    assert oracle is not None

    persons = oracle.person_table()
    pids_all: list[int] = persons["person_id"].to_pylist()
    deaths_all: list[date | None] = persons["true_death_date"].to_pylist()

    # Build a rich mixed cohort: alive patients with staggered dates, duplicate person_id at two
    # landmark dates, and at least one patient already dead at index when present.
    cohort_pids: list[int] = []
    cohort_dates: list[date] = []
    base = date(2018, 6, 1)
    for idx, pid in enumerate(pids_all[:25]):
        cohort_pids.append(int(pid))
        cohort_dates.append(base + timedelta(days=idx * 23))
    # Repeat first person at a later landmark date
    cohort_pids.append(int(pids_all[0]))
    cohort_dates.append(date(2021, 3, 15))
    # Include a dead-at-index patient if one died before 2022-01-01
    for pid, d_dt in zip(pids_all, deaths_all, strict=True):
        if d_dt is not None and d_dt < date(2022, 1, 1):
            cohort_pids.append(int(pid))
            cohort_dates.append(d_dt + timedelta(days=30))
            break

    cohort_tbl = pa.table(
        {
            "person_id": pa.array(cohort_pids, type=pa.int64()),
            "cohort_start_date": pa.array(cohort_dates, type=pa.date32()),
        }
    )

    cohort_csv = tmp_path / "cohort.csv"
    with cohort_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["person_id", "cohort_start_date"])
        for pid, dt in zip(cohort_pids, cohort_dates, strict=True):
            w.writerow([pid, dt.isoformat()])

    # Use alias column names (subject_id, index_date) in the Parquet input
    cohort_pq = tmp_path / "cohort.parquet"
    pq.write_table(
        pa.table(
            {
                "subject_id": pa.array(cohort_pids, type=pa.int64()),
                "index_date": pa.array(cohort_dates, type=pa.date32()),
            }
        ),
        cohort_pq,
    )

    # Full parity matrix across all core outcomes, negative control, and custom_tco
    cases: list[tuple[str, str, float, str]] = [
        ("gi_bleed", "observed", 365.0, "csv"),
        ("gi_bleed", "observed", 365.0, "parquet"),
        ("gi_bleed", "observed", 365.0, "stdout"),
        ("gi_bleed", "celecoxib", 365.0, "csv"),
        ("gi_bleed", "celecoxib", 365.0, "parquet"),
        ("gi_bleed", "non_selective_nsaid", 365.0, "stdout"),
        ("stroke", "doac", 365.0, "csv"),
        ("stroke", "warfarin", 365.0, "parquet"),
        ("ami", "observed", 365.0, "csv"),
        ("death", "observed", 365.0, "parquet"),
        ("death", "observed", 180.0, "stdout"),
        ("negative_control:0", "observed", 365.0, "csv"),
        ("custom_tco:demo_tco", "observed", 365.0, "csv"),
        ("custom_tco:demo_tco", "target", 365.0, "parquet"),
        ("custom_tco:demo_tco", "comparator", 365.0, "stdout"),
    ]

    for idx, (outcome, intervention, horizon, mode) in enumerate(cases):
        py_res = oracle.predict_risk(
            cohort_tbl,
            outcome,
            horizon_days=horizon,
            intervention=intervention,
        )
        # Alternate between passing oracle/ dir directly and dataset root
        odir = oracle.path if idx % 2 == 0 else run_dir
        if mode == "csv":
            out_csv = tmp_path / f"out_{idx}.csv"
            _run_cli_oracle(
                cli_path,
                odir,
                cohort_csv,
                outcome,
                horizon=horizon,
                intervention=intervention,
                out_path=out_csv,
            )
            cli_data = _parse_csv_oracle(out_csv.read_text(encoding="utf-8"))
        elif mode == "parquet":
            out_pq = tmp_path / f"out_{idx}.parquet"
            _run_cli_oracle(
                cli_path,
                odir,
                cohort_pq,
                outcome,
                horizon=horizon,
                intervention=intervention,
                out_path=out_pq,
            )
            cli_data = _parse_parquet_oracle(out_pq)
        else:
            proc = _run_cli_oracle(
                cli_path,
                odir,
                cohort_csv,
                outcome,
                horizon=horizon,
                intervention=intervention,
                out_path=None,
            )
            cli_data = _parse_csv_oracle(proc.stdout)

        _assert_oracle_parity(
            py_res,
            cli_data,
            atol=1e-12,
            label=f"{outcome}/{intervention}/{horizon}/{mode}",
        )

    # Verify --peer-intervention disambiguates 'none' cleanly
    py_no_ac = oracle.predict_risk(
        cohort_tbl, "stroke", horizon_days=365.0, intervention="no_anticoag"
    )
    proc_peer = _run_cli_oracle(
        cli_path,
        oracle.path,
        cohort_csv,
        "stroke",
        horizon=365.0,
        intervention="none",
        peer_intervention="doac",
    )
    _assert_oracle_parity(
        py_no_ac,
        _parse_csv_oracle(proc_peer.stdout),
        atol=1e-12,
        label="stroke/none_with_peer_doac",
    )


def test_legacy_duckdb_vs_native_parquet_oracle_parity(tmp_path: Path) -> None:
    sim = Simulation(
        population=Population(n=400, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=25),
        site=SiteProfile.preset("gp"),
        dgp_version=2,
        seed=202,
    )
    run = sim.generate(tmp_path / "baseline_dgp", oracle=True)
    oracle = run.oracle
    assert oracle is not None

    # Select patients with rich prior histories (disease onsets & treatments before landmark)
    # plus early/late landmarks and dead-at-index entries.
    persons = oracle.person_table()
    pids_all: list[int] = persons["person_id"].to_pylist()
    deaths_all: list[date | None] = persons["true_death_date"].to_pylist()
    treatments = oracle.treatment_table()
    onsets = oracle.disease_onset_table()

    cohort_pids: list[int] = []
    cohort_dates: list[date] = []
    # Patients actively on treatment at landmark (exercises nsaid_arm, anticoag_arm, on_ppi)
    for pid_t, idx_t, stop_t in zip(
        treatments["person_id"].to_pylist(),
        treatments["index_date"].to_pylist(),
        treatments["stop_date"].to_pylist(),
        strict=True,
    ):
        if stop_t > idx_t + timedelta(days=10):
            cohort_pids.append(int(pid_t))
            cohort_dates.append(idx_t + timedelta(days=5))
            if len(cohort_pids) >= 35:
                break
    # Patients right after acute respiratory / GI onsets (exercises Hawkes & prior_counts)
    for pid_d, cid_d, onset_d in zip(
        onsets["person_id"].to_pylist(),
        onsets["condition_concept_id"].to_pylist(),
        onsets["true_onset_date"].to_pylist(),
        strict=True,
    ):
        if int(cid_d) in {192_671, 4_266_367, 37_311_061, 4_027_663}:
            cohort_pids.append(int(pid_d))
            cohort_dates.append(onset_d + timedelta(days=3))
            if len(cohort_pids) >= 55:
                break
    for idx, pid in enumerate(pids_all[:15]):
        cohort_pids.append(int(pid))
        cohort_dates.append(date(2017, 6, 1) + timedelta(days=idx * 37))
    for pid, d_dt in zip(pids_all, deaths_all, strict=True):
        if d_dt is not None and d_dt < date(2022, 6, 1):
            cohort_pids.append(int(pid))
            cohort_dates.append(d_dt + timedelta(days=14))
            break

    cohort = pa.table(
        {
            "person_id": pa.array(cohort_pids, type=pa.int64()),
            "cohort_start_date": pa.array(cohort_dates, type=pa.date32()),
        }
    )

    _, check_arr = oracle._prepare_cohort_features(cohort, "gi_bleed")
    assert int(np.count_nonzero(check_arr["nsaid_arm"])) > 0
    assert int(np.count_nonzero(check_arr["prior_counts"])) > 0
    assert float(np.max(check_arr["hawkes_trigger_sum"])) > 0.0

    spec_json = oracle.spec_json()
    for outcome, intervention in (
        ("gi_bleed", "observed"),
        ("gi_bleed", "celecoxib"),
        ("gi_bleed", "non_selective_nsaid"),
        ("stroke", "observed"),
        ("stroke", "doac"),
        ("stroke", "warfarin"),
        ("ami", "observed"),
        ("death", "observed"),
        ("negative_control:0", "observed"),
    ):
        native_tbl = oracle.predict_risk(
            cohort, outcome, horizon_days=365.0, intervention=intervention
        )
        _, arr = oracle._prepare_cohort_features(cohort, outcome)
        norm_outcome = oracle._normalize_native_outcome(outcome)
        r_leg, se_leg, s_leg, d_leg, h_leg = oracle._call_native_risk(
            spec_json,
            norm_outcome,
            365.0,
            intervention,
            arr,
        )
        legacy_dict = {
            "person_id": arr["person_ids"],
            "cohort_start_date": [d.isoformat() for d in cohort["cohort_start_date"].to_pylist()],
            "true_risk": r_leg,
            "true_risk_se": se_leg,
            "true_survival": s_leg,
            "true_competing_death_risk": d_leg,
            "true_annual_hazard": h_leg,
        }
        _assert_oracle_parity(
            native_tbl,
            legacy_dict,
            atol=1e-12,
            label=f"legacy_vs_native:{outcome}/{intervention}",
        )


def test_conditional_hr_ph_nonph_hte_custom_tco_and_rejections(tmp_path: Path) -> None:
    # 1. PH without HTE: exact match to true_hr() across multiple at_days
    run_ph = Simulation(
        population=Population(n=150, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        seed=301,
    ).generate(tmp_path / "ph_base", oracle=True)
    orc_ph = run_ph.oracle
    assert orc_ph is not None
    cohort_ph = _alive_cohort(orc_ph, limit=30, index_date=date(2019, 1, 1), stagger_days=10)

    for outcome, t1, t0 in (
        ("gi_bleed", "celecoxib", "non_selective_nsaid"),
        ("stroke", "doac", "warfarin"),
        ("negative_control:0", "celecoxib", "non_selective_nsaid"),
    ):
        expected_hr = orc_ph.true_hr(outcome, t1, t0)
        expected_lhr = math.log(expected_hr)
        for at_days in (1.0, 30.0, 180.0, 365.0):
            chr_tbl = orc_ph.conditional_hr(cohort_ph, outcome, t1, t0, at_days=at_days)
            assert chr_tbl.num_rows == cohort_ph.num_rows
            hrs = chr_tbl["conditional_hr"].to_numpy()
            lhrs = chr_tbl["conditional_log_hr"].to_numpy()
            assert float(np.max(np.abs(hrs - expected_hr))) < 1e-12
            assert float(np.max(np.abs(lhrs - expected_lhr))) < 1e-12
            assert float(np.max(np.abs(chr_tbl["at_days"].to_numpy() - at_days))) == 0.0

    # Rejects outcome='death' and cross-class / observed contrasts
    with pytest.raises(SpecificationError):
        orc_ph.conditional_hr(cohort_ph, "death", "celecoxib", "non_selective_nsaid", at_days=30.0)
    with pytest.raises(SpecificationError):
        orc_ph.conditional_hr(cohort_ph, "gi_bleed", "celecoxib", "warfarin", at_days=30.0)
    with pytest.raises(SpecificationError):
        orc_ph.conditional_hr(cohort_ph, "stroke", "doac", "omeprazole", at_days=30.0)
    with pytest.raises(SpecificationError):
        orc_ph.conditional_hr(cohort_ph, "gi_bleed", "observed", "celecoxib", at_days=30.0)

    # 2. Non-PH piecewise changepoint on oa_nsaid_gibleed
    run_nonph = Simulation(
        population=Population(n=150, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-0.9,
                late_log_hr=0.25,
                changepoint_days=90,
            ),
        ),
        site=SiteProfile.preset("gp"),
        seed=302,
    ).generate(tmp_path / "nonph_oa", oracle=True)
    orc_nonph = run_nonph.oracle
    assert orc_nonph is not None
    cohort_nonph = _alive_cohort(orc_nonph, limit=25, index_date=date(2019, 1, 1))

    early_tbl = orc_nonph.conditional_hr(
        cohort_nonph, "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=30.0
    )
    late_tbl = orc_nonph.conditional_hr(
        cohort_nonph, "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=120.0
    )
    assert float(np.max(np.abs(early_tbl["conditional_hr"].to_numpy() - math.exp(-0.9)))) < 1e-12
    assert float(np.max(np.abs(early_tbl["conditional_log_hr"].to_numpy() - (-0.9)))) < 1e-12
    assert float(np.max(np.abs(late_tbl["conditional_hr"].to_numpy() - math.exp(0.25)))) < 1e-12
    assert float(np.max(np.abs(late_tbl["conditional_log_hr"].to_numpy() - 0.25))) < 1e-12

    # Reversed contrast negates log-HR
    rev_early = orc_nonph.conditional_hr(
        cohort_nonph, "gi_bleed", "non_selective_nsaid", "celecoxib", at_days=30.0
    )
    assert float(np.max(np.abs(rev_early["conditional_hr"].to_numpy() - math.exp(0.9)))) < 1e-12

    # 3. Full HTE analytical formula check across age, sex, u1, and prior peptic ulcer
    hte_cfg = CausalScenarioConfig(
        enabled=True,
        pathway="oa_nsaid_gibleed",
        early_log_hr=-0.55,
        late_log_hr=0.15,
        changepoint_days=90,
        hte_age_slope=0.18,
        hte_female_shift=-0.22,
        hte_u1_slope=0.31,
        hte_ulcer_shift=0.45,
    )
    run_hte = Simulation(
        population=Population(n=600, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=hte_cfg,
        ),
        site=SiteProfile.preset("gp"),
        seed=303,
    ).generate(tmp_path / "hte_oa", oracle=True)
    orc_hte = run_hte.oracle
    assert orc_hte is not None

    p_tbl = orc_hte.person_table()
    d_tbl = orc_hte.disease_onset_table()
    # Map person_id -> earliest ulcer onset date
    ulcer_first: dict[int, date] = {}
    for pid_d, cid_d, onset_d in zip(
        d_tbl["person_id"].to_pylist(),
        d_tbl["condition_concept_id"].to_pylist(),
        d_tbl["true_onset_date"].to_pylist(),
        strict=True,
    ):
        if int(cid_d) == _ULCER_CONCEPT_ID:
            pid_i = int(pid_d)
            if pid_i not in ulcer_first or onset_d < ulcer_first[pid_i]:
                ulcer_first[pid_i] = onset_d

    person_info: dict[int, tuple[date, int, float, date | None]] = {}
    for pid_p, bdt, gen, u1_val, ddt in zip(
        p_tbl["person_id"].to_pylist(),
        p_tbl["true_birth_date"].to_pylist(),
        p_tbl["gender_concept_id"].to_pylist(),
        p_tbl["u1"].to_pylist(),
        p_tbl["true_death_date"].to_pylist(),
        strict=True,
    ):
        person_info[int(pid_p)] = (bdt, int(gen), float(u1_val), ddt)

    # Build alive-at-index cohort guaranteed to contain both prior-ulcer and no-ulcer, both sexes
    idx_dt = date(2021, 6, 1)
    ulcer_pids = [
        pid
        for pid, u_dt in ulcer_first.items()
        if u_dt <= idx_dt and (person_info[pid][3] is None or person_info[pid][3] > idx_dt)
    ][:20]
    non_ulcer_pids = [
        pid
        for pid, info in person_info.items()
        if (pid not in ulcer_first or ulcer_first[pid] > idx_dt)
        and (info[3] is None or info[3] > idx_dt)
    ][:25]
    assert len(ulcer_pids) >= 5, "Expected at least 5 prior-ulcer patients in n=600 cohort"
    selected_pids = ulcer_pids + non_ulcer_pids
    cohort_hte = pa.table(
        {
            "person_id": pa.array(selected_pids, type=pa.int64()),
            "cohort_start_date": pa.array([idx_dt] * len(selected_pids), type=pa.date32()),
        }
    )

    sexes = {person_info[p][1] for p in selected_pids}
    assert _FEMALE_CONCEPT_ID in sexes and len(sexes) == 2

    idx_day = (idx_dt - _EPOCH).days
    for at_days, piece in ((30.0, -0.55), (120.0, 0.15)):
        got = orc_hte.conditional_hr(
            cohort_hte, "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=at_days
        )
        expected_lhrs: list[float] = []
        for pid in selected_pids:
            bdt, gen, u1_val, _ = person_info[pid]
            birth_day = (bdt - _EPOCH).days
            age_at_tx = max((idx_day - birth_day) / _DAYS_PER_YEAR, 18.0)
            is_female = gen == _FEMALE_CONCEPT_ID
            has_ulcer = pid in ulcer_first and ulcer_first[pid] <= idx_dt
            lhr = (
                piece
                + hte_cfg.hte_age_slope * ((age_at_tx - 65.0) / 10.0)
                + (hte_cfg.hte_female_shift if is_female else 0.0)
                + hte_cfg.hte_u1_slope * u1_val
                + (hte_cfg.hte_ulcer_shift if has_ulcer else 0.0)
            )
            expected_lhrs.append(max(-15.0, min(15.0, lhr)))
        exp_lhr_arr = np.array(expected_lhrs, dtype=np.float64)
        exp_hr_arr = np.exp(exp_lhr_arr)
        got_lhr_arr = got["conditional_log_hr"].to_numpy()
        got_hr_arr = got["conditional_hr"].to_numpy()
        assert float(np.std(got_lhr_arr)) > 0.1
        assert float(np.max(np.abs(got_lhr_arr - exp_lhr_arr))) < 1e-12
        assert float(np.max(np.abs(got_hr_arr - exp_hr_arr))) < 1e-12

    # 4. CustomTcoPathway: both PH and Non-PH + HTE
    ph_tco = CustomTcoPathway.positive_control("ph_tco", true_hr=1.8)
    hte_tco = CustomTcoPathway(
        name="hte_nonph_tco",
        target_drug_concept_id=19_073_187,
        target_ingredient_concept_id=1_713_332,
        comparator_drug_concept_id=1_551_170,
        comparator_ingredient_concept_id=1_551_099,
        outcome_concept_id=4_245_975,
        true_log_hr=0.0,
        early_log_hr=0.60,
        late_log_hr=-0.35,
        changepoint_days=60,
        hte_age_slope=0.20,
        hte_female_shift=-0.30,
    )
    run_tco = Simulation(
        population=Population(n=200, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            custom_tcos=(ph_tco, hte_tco),
        ),
        site=SiteProfile.preset("gp"),
        seed=304,
    ).generate(tmp_path / "custom_tco_chr", oracle=True)
    orc_tco = run_tco.oracle
    assert orc_tco is not None
    cohort_tco = _alive_cohort(orc_tco, limit=30, index_date=date(2019, 1, 1))

    # PH custom TCO matches true_hr
    ph_true_hr = orc_tco.true_hr("custom_tco:ph_tco", "target", "comparator")
    assert math.isclose(ph_true_hr, 1.8, rel_tol=1e-12)
    for at_days in (15.0, 120.0):
        got_ph_tco = orc_tco.conditional_hr(
            cohort_tco, "custom_tco:ph_tco", "target", "comparator", at_days=at_days
        )
        assert float(np.max(np.abs(got_ph_tco["conditional_hr"].to_numpy() - 1.8))) < 1e-12

    # Non-PH + HTE custom TCO analytical check
    tco_p_tbl = orc_tco.person_table()
    tco_p_info = {
        int(pid): (bdt, int(gen))
        for pid, bdt, gen in zip(
            tco_p_tbl["person_id"].to_pylist(),
            tco_p_tbl["true_birth_date"].to_pylist(),
            tco_p_tbl["gender_concept_id"].to_pylist(),
            strict=True,
        )
    }
    tco_pids = [int(p) for p in cohort_tco["person_id"].to_pylist()]
    tco_dates = cohort_tco["cohort_start_date"].to_pylist()
    for at_days, piece in ((30.0, 0.60), (90.0, -0.35)):
        got_hte_tco = orc_tco.conditional_hr(
            cohort_tco, "custom_tco:hte_nonph_tco", "target", "comparator", at_days=at_days
        )
        exp_lhrs_tco: list[float] = []
        for pid, dt in zip(tco_pids, tco_dates, strict=True):
            bdt, gen = tco_p_info[pid]
            age_at_tx = max(((dt - _EPOCH).days - (bdt - _EPOCH).days) / _DAYS_PER_YEAR, 18.0)
            lhr = (
                piece
                + 0.20 * ((age_at_tx - 65.0) / 10.0)
                + (-0.30 if gen == _FEMALE_CONCEPT_ID else 0.0)
            )
            exp_lhrs_tco.append(max(-10.0, min(10.0, lhr)))
        exp_arr = np.array(exp_lhrs_tco, dtype=np.float64)
        assert float(np.max(np.abs(got_hte_tco["conditional_log_hr"].to_numpy() - exp_arr))) < 1e-12
        assert (
            float(np.max(np.abs(got_hte_tco["conditional_hr"].to_numpy() - np.exp(exp_arr))))
            < 1e-12
        )

    with pytest.raises(SpecificationError):
        orc_tco.conditional_hr(cohort_tco, "custom_tco:ph_tco", "target", "celecoxib", at_days=30.0)


def test_marginal_effect_estimands_collapsibility_nonph_and_death(tmp_path: Path) -> None:
    # 1. Homogeneous / low-risk PH: MarginalEffectReport identities, sign agreement, tight HR match
    run_low = Simulation(
        population=Population(n=250, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            baseline_hazard_multiplier=0.4,
            unmeasured_confounding=0.0,
        ),
        site=SiteProfile.preset("gp"),
        seed=401,
    ).generate(tmp_path / "marginal_low_ph", oracle=True)
    orc_low = run_low.oracle
    assert orc_low is not None
    cohort_low = _alive_cohort(orc_low, limit=120, index_date=date(2019, 1, 1))

    rep_low = orc_low.marginal_effect(
        cohort_low, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    assert isinstance(rep_low, MarginalEffectReport)
    assert rep_low.outcome == "gi_bleed"
    assert rep_low.treat_1 == "celecoxib"
    assert rep_low.treat_0 == "non_selective_nsaid"
    assert rep_low.horizon_days == 365.0
    assert rep_low.n_alive_at_index == cohort_low.num_rows

    # Algebraic identities
    assert math.isclose(
        rep_low.marginal_rd,
        rep_low.mean_risk_treated - rep_low.mean_risk_comparator,
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert math.isclose(
        rep_low.marginal_rr,
        rep_low.mean_risk_treated / rep_low.mean_risk_comparator,
        rel_tol=1e-14,
        abs_tol=1e-15,
    )
    assert math.isclose(
        rep_low.marginal_log_rr,
        math.log(rep_low.marginal_rr),
        rel_tol=1e-14,
        abs_tol=1e-15,
    )
    assert math.isclose(
        rep_low.rmst_diff,
        rep_low.rmst_treated - rep_low.rmst_comparator,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    assert math.isclose(
        rep_low.pseudo_true_marginal_cox_hr,
        math.exp(rep_low.pseudo_true_marginal_log_hr),
        rel_tol=1e-13,
        abs_tol=1e-15,
    )
    assert 0.0 < rep_low.rmst_comparator < rep_low.rmst_treated <= 365.0

    # Protective drug sign agreement & close match to conditional true_hr in low-risk PH regime
    true_hr_low = orc_low.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
    assert rep_low.marginal_rd < 0.0
    assert rep_low.marginal_rr < 1.0
    assert rep_low.rmst_diff > 0.0
    assert rep_low.pseudo_true_marginal_cox_hr < 1.0
    assert abs(rep_low.pseudo_true_marginal_cox_hr - true_hr_low) < 0.02

    # Marginal mean risks agree closely with alive-cohort counterfactuals() averages
    cf_low = orc_low.counterfactuals(
        cohort_low, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    assert math.isclose(
        rep_low.mean_risk_treated,
        float(np.mean(cf_low["risk_1"].to_numpy())),
        rel_tol=1e-6,
        abs_tol=1e-7,
    )
    assert math.isclose(
        rep_low.mean_risk_comparator,
        float(np.mean(cf_low["risk_0"].to_numpy())),
        rel_tol=1e-6,
        abs_tol=1e-7,
    )

    # 2. Strong baseline hazard / high-risk frailty -> genuine Cox non-collapsibility attenuation
    run_high = Simulation(
        population=Population(
            n=400,
            calendar=("2016-01-01", "2024-12-31"),
            age_dist="elderly_medicare",
        ),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            baseline_hazard_multiplier=12.0,
        ),
        site=SiteProfile.preset("gp"),
        seed=402,
    ).generate(tmp_path / "marginal_high_frailty", oracle=True)
    orc_high = run_high.oracle
    assert orc_high is not None
    cohort_high = _alive_cohort(orc_high, limit=200, index_date=date(2019, 1, 1))

    true_log_hr_high = math.log(orc_high.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid"))
    rep_high = orc_high.marginal_effect(
        cohort_high, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=730.0
    )
    assert rep_high.pseudo_true_marginal_log_hr < 0.0
    assert abs(rep_high.pseudo_true_marginal_log_hr) < abs(true_log_hr_high) - 0.01

    # 3. Non-PH horizon shift: early_log_hr=-1.0, late_log_hr=+0.4 at changepoint=90d
    run_nonph = Simulation(
        population=Population(n=250, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-1.0,
                late_log_hr=0.4,
                changepoint_days=90,
            ),
        ),
        site=SiteProfile.preset("gp"),
        seed=403,
    ).generate(tmp_path / "marginal_nonph", oracle=True)
    orc_nonph = run_nonph.oracle
    assert orc_nonph is not None
    cohort_nonph = _alive_cohort(orc_nonph, limit=120, index_date=date(2019, 1, 1))

    rep_60 = orc_nonph.marginal_effect(
        cohort_nonph, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=60.0
    )
    rep_730 = orc_nonph.marginal_effect(
        cohort_nonph, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=730.0
    )
    assert abs(rep_60.pseudo_true_marginal_log_hr - (-1.0)) < 0.12
    assert (
        -1.0 < rep_60.pseudo_true_marginal_log_hr + 0.3 < rep_730.pseudo_true_marginal_log_hr < 0.4
    )

    # 4. outcome="death" succeeds cleanly with all finite estimands
    rep_death = orc_low.marginal_effect(
        cohort_low, "death", "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    assert rep_death.outcome == "death"
    assert rep_death.n_alive_at_index == cohort_low.num_rows
    for val in (
        rep_death.mean_risk_treated,
        rep_death.mean_risk_comparator,
        rep_death.marginal_rd,
        rep_death.marginal_rr,
        rep_death.rmst_treated,
        rep_death.rmst_comparator,
        rep_death.rmst_diff,
        rep_death.pseudo_true_marginal_cox_hr,
        rep_death.pseudo_true_marginal_log_hr,
    ):
        assert math.isfinite(val)
    assert 0.0 < rep_death.mean_risk_treated < 1.0
    assert rep_death.pseudo_true_marginal_cox_hr > 0.0


def test_true_hr_loud_refusal_under_nonph_and_hte_while_counterfactuals_work(
    tmp_path: Path,
) -> None:
    # 1. oa_nsaid_gibleed: Non-PH and HTE both cause loud true_hr() refusal
    for tag, cfg in (
        (
            "oa_nonph",
            CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                early_log_hr=-0.8,
                late_log_hr=0.2,
                changepoint_days=90,
            ),
        ),
        (
            "oa_hte",
            CausalScenarioConfig(
                enabled=True,
                pathway="oa_nsaid_gibleed",
                hte_age_slope=0.25,
            ),
        ),
    ):
        run = Simulation(
            population=Population(n=120, calendar=("2016-01-01", "2024-12-31")),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0,
                causal_scenario=cfg,
            ),
            site=SiteProfile.preset("gp"),
            seed=501,
        ).generate(tmp_path / tag, oracle=True)
        orc = run.oracle
        assert orc is not None
        cohort = _alive_cohort(orc, limit=20, index_date=date(2019, 1, 1))

        with pytest.raises(SpecificationError):
            orc.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")

        cf = orc.counterfactuals(cohort, "gi_bleed", "celecoxib", "non_selective_nsaid")
        r1 = cf["risk_1"].to_numpy()
        r0 = cf["risk_0"].to_numpy()
        cate = cf["cate"].to_numpy()
        assert np.all(np.isfinite(r1)) and np.all(np.isfinite(r0))
        assert float(np.max(np.abs(cate - (r1 - r0)))) < 1e-15
        assert bool(np.all(np.isnan(cf["true_hr"].to_numpy())))

        with pytest.raises(SpecificationError):
            orc.counterfactuals(cohort, "gi_bleed", "celecoxib", "warfarin")

    # 2. afib_stroke: Non-PH and HTE both cause loud true_hr() refusal
    for tag, cfg in (
        (
            "afib_nonph",
            CausalScenarioConfig(
                enabled=True,
                pathway="afib_stroke",
                early_log_hr=-0.6,
                late_log_hr=0.1,
                changepoint_days=90,
            ),
        ),
        (
            "afib_hte",
            CausalScenarioConfig(
                enabled=True,
                pathway="afib_stroke",
                hte_female_shift=0.35,
            ),
        ),
    ):
        run = Simulation(
            population=Population(n=120, calendar=("2016-01-01", "2024-12-31")),
            clinical=ClinicalModel.general_population(
                background_cloud_size=0,
                causal_scenario=cfg,
            ),
            site=SiteProfile.preset("gp"),
            seed=502,
        ).generate(tmp_path / tag, oracle=True)
        orc = run.oracle
        assert orc is not None
        cohort = _alive_cohort(orc, limit=20, index_date=date(2019, 1, 1))

        with pytest.raises(SpecificationError):
            orc.true_hr("stroke", "doac", "warfarin")

        cf = orc.counterfactuals(cohort, "stroke", "doac", "warfarin")
        r1 = cf["risk_1"].to_numpy()
        r0 = cf["risk_0"].to_numpy()
        cate = cf["cate"].to_numpy()
        assert np.all(np.isfinite(r1)) and np.all(np.isfinite(r0))
        assert float(np.max(np.abs(cate - (r1 - r0)))) < 1e-15
        assert bool(np.all(np.isnan(cf["true_hr"].to_numpy())))

        with pytest.raises(SpecificationError):
            orc.counterfactuals(cohort, "stroke", "doac", "celecoxib")

    # 3. custom_tco: Non-PH and HTE both cause loud true_hr() refusal
    nonph_tco = CustomTcoPathway(
        name="nonph_tco",
        target_drug_concept_id=1_551_170,
        target_ingredient_concept_id=1_551_099,
        comparator_drug_concept_id=19_073_187,
        comparator_ingredient_concept_id=1_713_332,
        outcome_concept_id=4_245_975,
        early_log_hr=0.7,
        late_log_hr=-0.2,
        changepoint_days=60,
    )
    hte_tco = CustomTcoPathway(
        name="hte_tco",
        target_drug_concept_id=1_551_170,
        target_ingredient_concept_id=1_551_099,
        comparator_drug_concept_id=19_073_187,
        comparator_ingredient_concept_id=1_713_332,
        outcome_concept_id=4_245_975,
        true_log_hr=0.3,
        hte_age_slope=0.25,
    )
    run_tco = Simulation(
        population=Population(n=120, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            custom_tcos=(nonph_tco, hte_tco),
        ),
        site=SiteProfile.preset("gp"),
        seed=503,
    ).generate(tmp_path / "custom_tco_refusal", oracle=True)
    orc_tco = run_tco.oracle
    assert orc_tco is not None
    cohort_tco = _alive_cohort(orc_tco, limit=20, index_date=date(2019, 1, 1))

    for tco_name in ("custom_tco:nonph_tco", "custom_tco:hte_tco"):
        with pytest.raises(SpecificationError):
            orc_tco.true_hr(tco_name, "target", "comparator")

        cf = orc_tco.counterfactuals(cohort_tco, tco_name, "target", "comparator")
        r1 = cf["risk_1"].to_numpy()
        r0 = cf["risk_0"].to_numpy()
        cate = cf["cate"].to_numpy()
        assert np.all(np.isfinite(r1)) and np.all(np.isfinite(r0))
        assert float(np.max(np.abs(cate - (r1 - r0)))) < 1e-15
        assert bool(np.all(np.isnan(cf["true_hr"].to_numpy())))

        with pytest.raises(SpecificationError):
            orc_tco.counterfactuals(cohort_tco, tco_name, "target", "non_selective_nsaid")


def test_r_omopsim_evaluate_oracle_risk_matches_python_parity(tmp_path: Path) -> None:
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript not available")
    pkg_check = subprocess.run(
        [
            "Rscript",
            "-e",
            'quit(status = if (requireNamespace("omopsimR", quietly = TRUE)) 0 else 1)',
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if pkg_check.returncode != 0:
        pytest.skip("omopsimR R package is not installed")

    sim = Simulation(
        population=Population(n=200, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=0),
        site=SiteProfile.preset("gp"),
        seed=601,
    )
    run_dir = tmp_path / "r_py_parity"
    run = sim.generate(run_dir, oracle=True)
    oracle = run.oracle
    assert oracle is not None

    cohort = _alive_cohort(oracle, limit=20, index_date=date(2019, 1, 1), stagger_days=14)
    cohort_csv = tmp_path / "r_cohort.csv"
    with cohort_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["person_id", "cohort_start_date"])
        for pid, dt in zip(
            cohort["person_id"].to_pylist(),
            cohort["cohort_start_date"].to_pylist(),
            strict=True,
        ):
            w.writerow([int(pid), dt.isoformat()])

    r_out_csv = tmp_path / "r_out.csv"
    r_summary_json = tmp_path / "r_summary.json"
    r_script_path = tmp_path / "run_parity.R"
    r_script_path.write_text(
        "\n".join(
            [
                f'df <- utils::read.csv("{cohort_csv.as_posix()}", stringsAsFactors = FALSE)',
                "df$cohort_start_date <- as.Date(df$cohort_start_date)",
                "res <- omopsimR::omopsimEvaluateOracleRisk(",
                f'  "{run_dir.as_posix()}", df, outcome = "gi_bleed",',
                '  horizonDays = 365, intervention = "celecoxib", threads = 2L',
                ")",
                'stopifnot(inherits(res$cohort_start_date, "Date"))',
                'res$cohort_start_date <- format(res$cohort_start_date, "%Y-%m-%d")',
                "old <- options(digits = 17); on.exit(options(old))",
                "utils::write.csv(",
                f'  res, "{r_out_csv.as_posix()}", row.names = FALSE, quote = FALSE',
                ")",
                "hr <- omopsimR::omopsimTrueHr(",
                f'  "{run_dir.as_posix()}", outcome = "gi_bleed",',
                '  treat1 = "celecoxib", treat0 = "non_selective_nsaid"',
                ")",
                "me <- omopsimR::omopsimMarginalEffect(",
                f'  "{run_dir.as_posix()}", df, outcome = "gi_bleed",',
                '  treat1 = "celecoxib", treat0 = "non_selective_nsaid",',
                "  horizonDays = 365, threads = 2L",
                ")",
                "jsonlite::write_json(",
                f'  list(true_hr = hr, marginal = me), "{r_summary_json.as_posix()}",',
                "  auto_unbox = TRUE, digits = 17",
                ")",
            ]
        ),
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["Rscript", str(r_script_path)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"Rscript failed: {proc.stderr}"

    py_tbl = oracle.predict_risk(cohort, "gi_bleed", horizon_days=365.0, intervention="celecoxib")
    r_data = _parse_csv_oracle(r_out_csv.read_text(encoding="utf-8"))
    _assert_oracle_parity(py_tbl, r_data, atol=1e-12, label="R_omopsimEvaluateOracleRisk_vs_Python")

    r_summary = json.loads(r_summary_json.read_text(encoding="utf-8"))
    py_hr = oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
    assert abs(float(r_summary["true_hr"]) - py_hr) < 1e-12

    py_me = oracle.marginal_effect(
        cohort, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    r_me = r_summary["marginal"]
    assert r_me["outcome"] == py_me.outcome
    assert r_me["treat_1"] == py_me.treat_1
    assert r_me["treat_0"] == py_me.treat_0
    assert int(r_me["n_alive_at_index"]) == py_me.n_alive_at_index
    assert abs(float(r_me["marginal_rd"]) - py_me.marginal_rd) < 1e-12
    assert abs(float(r_me["marginal_rr"]) - py_me.marginal_rr) < 1e-12
    assert abs(float(r_me["rmst_diff"]) - py_me.rmst_diff) < 1e-12
    r_cox_hr = float(r_me["pseudo_true_marginal_cox_hr"])
    assert abs(r_cox_hr - py_me.pseudo_true_marginal_cox_hr) < 1e-12
