"""Phase 1 gate tests for dgp_version=3 schema, RNG plumbing, and Primitive 5 Oracle endpoints."""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pytest

import omopsim
from omopsim import (
    CausalScenarioConfig,
    ClinicalCalendarShock,
    ClinicalModel,
    MisclassificationProfile,
    NetworkOracleHandle,
    NetworkSimulation,
    NetworkSite,
    NonlinearHazardConfig,
    ObservationWeights,
    Population,
    Simulation,
    SiteProfile,
    SpecificationError,
)


def _find_cli() -> Path:
    env_bin = os.environ.get("OMOPSIM_CLI")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    exe = "omopsim-cli.exe" if os.name == "nt" else "omopsim-cli"
    root = Path(__file__).resolve().parents[1]
    for profile in ("release", "debug"):
        cand = root / "rust" / "target" / profile / exe
        if cand.is_file():
            return cand
    found = shutil.which(exe)
    if found:
        return Path(found)
    pytest.skip("omopsim-cli binary not built")


def _realized_first_event_mask(
    run: omopsim.SimulationRun,
    cohort: pa.Table,
    concept_id: int,
    horizon_days: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute realized `(event_before_death, competing_death)` indicators over `(t0, t0+h]`."""
    con = duckdb.connect(":memory:")
    try:
        con.register("_coh", cohort)
        p_path = str((run.parquet_dir / "oracle" / "oracle_person.parquet").resolve())
        d_path = str((run.parquet_dir / "oracle" / "oracle_disease_onset.parquet").resolve())
        res = con.sql(
            f"""
            WITH idx AS (
                SELECT
                    ROW_NUMBER() OVER () - 1 AS rn,
                    person_id,
                    CAST(cohort_start_date AS DATE) AS t0
                FROM _coh
            ),
            ev AS (
                SELECT
                    i.rn,
                    MIN(d.true_onset_date) AS first_ev
                FROM idx i
                JOIN read_parquet('{d_path}') d
                  ON d.person_id = i.person_id
                 AND d.condition_concept_id = {concept_id}
                 AND d.true_onset_date > i.t0
                 AND d.true_onset_date <= i.t0 + INTERVAL '{horizon_days}' DAY
                GROUP BY i.rn
            )
            SELECT
                i.rn,
                p.true_death_date,
                ev.first_ev,
                i.t0
            FROM idx i
            JOIN read_parquet('{p_path}') p ON p.person_id = i.person_id
            LEFT JOIN ev ON ev.rn = i.rn
            ORDER BY i.rn
            """
        ).fetchall()
    finally:
        con.close()

    n = len(res)
    y_ev = np.zeros(n, dtype=np.float64)
    y_dead = np.zeros(n, dtype=np.float64)
    for idx_i, (_, death_dt, ev_dt, t0_dt) in enumerate(res):
        horizon_end = t0_dt + timedelta(days=horizon_days)
        has_ev = ev_dt is not None
        has_dead = death_dt is not None and death_dt > t0_dt and death_dt <= horizon_end
        if has_ev:
            y_ev[idx_i] = 1.0
        elif has_dead:
            y_dead[idx_i] = 1.0
    return y_ev, y_dead


def test_schema_v3_optional_fields_omitted_when_none_and_validated() -> None:
    """New v3 Option fields must be omitted when None (zero v1/v2 spec hash drift) and validated."""
    sim_v2 = Simulation(population=Population(n=50), dgp_version=2, seed=42)
    spec_v2 = json.loads(sim_v2.to_spec_json())
    assert "background_cluster_strength" not in spec_v2["clinical"]
    assert "prescribing_shift" not in spec_v2["clinical"]
    assert "rule_out_repeat_prob" not in spec_v2["site"]["misclassification"]
    assert "observation_weights" not in spec_v2["site"]
    assert "er_visit_rate_scale" not in spec_v2["site"]
    assert "capture_race_ethnicity" not in spec_v2["site"]

    ow = ObservationWeights(
        ltfu=(0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.15, -0.1, 0.05, 0.0),
        visit=(0.1, 0.2, 0.1, 0.1, 0.1, 0.1, 0.0, 0.4, 0.2, 0.0),
    )
    sim_v3 = Simulation(
        population=Population(n=100, age_dist="us_commercial"),
        clinical=ClinicalModel.general_population(
            background_cluster_strength=1.0,
            prescribing_shift=(0.2, -0.1, 0.3, 0.0),
        ),
        site=SiteProfile.preset("claims").with_misclassification(
            MisclassificationProfile(
                enabled=True,
                rule_out_fp_per_visit_prob=0.04,
                reverse_miscode_prob=0.10,
                rule_out_repeat_prob=0.15,
            )
        ),
        dgp_version=3,
        seed=99,
    )
    site_v3 = SiteProfile.from_spec_dict(
        {
            **sim_v3.site.to_spec_dict(),
            "observation_weights": ow.to_spec_dict(),
            "er_visit_rate_scale": 1.4,
            "capture_race_ethnicity": False,
        }
    )
    sim_v3 = Simulation(
        population=sim_v3.population,
        clinical=sim_v3.clinical,
        site=site_v3,
        dgp_version=3,
        seed=99,
    )
    spec_v3_json = sim_v3.to_spec_json()
    roundtrip = Simulation.from_config(json.loads(spec_v3_json))
    assert roundtrip.to_spec_json() == spec_v3_json
    assert roundtrip.dgp_version == 3
    assert roundtrip.population.age_dist == "us_commercial"
    assert roundtrip.clinical.background_cluster_strength == 1.0
    assert roundtrip.clinical.prescribing_shift == (0.2, -0.1, 0.3, 0.0)
    assert roundtrip.site.misclassification.rule_out_repeat_prob == 0.15
    assert roundtrip.site.observation_weights == ow
    assert roundtrip.site.er_visit_rate_scale == 1.4
    assert roundtrip.site.capture_race_ethnicity is False

    # Validation bounds checks
    with pytest.raises(SpecificationError):
        ObservationWeights(ltfu=(0.0,) * 9)
    with pytest.raises(SpecificationError):
        ObservationWeights(ltfu=(6.0,) + (0.0,) * 9)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(background_cluster_strength=2.5)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(prescribing_shift=(6.0, 0.0, 0.0, 0.0))
    with pytest.raises(SpecificationError):
        MisclassificationProfile(enabled=True, rule_out_repeat_prob=0.95)
    with pytest.raises(SpecificationError):
        SiteProfile.from_spec_dict(
            {**SiteProfile.preset("gp").to_spec_dict(), "er_visit_rate_scale": 6.0}
        )


def test_us_commercial_age_pyramid_strictly_18_to_64(tmp_path: Path) -> None:
    """Population(age_dist='us_commercial') must produce baseline ages strictly in [18, 64]."""
    sim = Simulation(
        population=Population(
            n=2_000, calendar=("2016-01-01", "2020-12-31"), age_dist="us_commercial"
        ),
        dgp_version=3,
        seed=7,
    )
    with sim.generate(tmp_path / "comm") as run:
        assert run.oracle is not None
        tbl = run.oracle.person_table()
        births = tbl["true_birth_date"].to_pylist()
        cal0 = date(2016, 1, 1)
        ages = np.array([(cal0 - b).days / 365.25 for b in births], dtype=np.float64)
        assert float(ages.min()) >= 17.99
        assert float(ages.max()) <= 64.01
        assert 38.0 <= float(np.median(ages)) <= 46.0


def test_oracle_five_new_endpoints_partition_and_mc_calibration(tmp_path: Path) -> None:
    """Exact partition of unity (<1e-9) and large-N MC calibration (<3.5 SE) for CHF, CKD,
    Dementia (including age 54->55 transition), Sepsis (including pending pre-index pneumonia),
    and Nausea (including t0==dep_rec d+3 gap and active SSRI).
    """
    sim = Simulation(
        population=Population(n=8_000, calendar=("2016-01-01", "2023-12-31")),
        clinical=ClinicalModel.general_population(
            nonlinear_hazards=NonlinearHazardConfig(enabled=True),
            calendar_shocks=(
                ClinicalCalendarShock(
                    start_date="2018-01-01",
                    end_date="2019-12-31",
                    pathway="aging_dementia",
                    hazard_multiplier=1.6,
                ),
            ),
        ),
        dgp_version=2,
        seed=202601,
    )
    with sim.generate(tmp_path / "cal") as run:
        assert run.oracle is not None
        oracle = run.oracle
        p_tbl = oracle.person_table()
        d_tbl = oracle.disease_onset_table()
        t_tbl = oracle.treatment_table()

        pids_all = p_tbl["person_id"].to_pylist()
        t0_baseline = pa.table(
            {
                "person_id": pa.array(pids_all, type=pa.int64()),
                "cohort_start_date": pa.array([date(2017, 6, 1)] * len(pids_all), type=pa.date32()),
            }
        )

        # 1. General-cohort 3-year calibration & partition of unity for all 5 new endpoints
        for name, cid, h_days in (
            ("chf", 316139, 1095),
            ("ckd", 46271022, 1095),
            ("dementia", 4182210, 1095),
            ("sepsis", 132797, 1095),
            ("nausea", 31967, 1095),
        ):
            pred = oracle.predict_risk(t0_baseline, name, horizon_days=float(h_days))
            r = pred["true_risk"].to_numpy()
            s = pred["true_survival"].to_numpy()
            d = pred["true_competing_death_risk"].to_numpy()
            haz = pred["true_annual_hazard"].to_numpy()

            # Partition of unity on every alive-at-index row (< 1e-9)
            alive = (r + s + d) > 0.5
            assert alive.sum() > 7_000
            max_pou_err = float(np.max(np.abs((r[alive] + s[alive] + d[alive]) - 1.0)))
            assert max_pou_err < 1e-9, f"{name} partition-of-unity error {max_pou_err}"
            assert np.all(np.isfinite(haz)) and np.all(haz >= 0.0)

            # Concept ID alias resolves identically
            pred_cid = oracle.predict_risk(
                t0_baseline.slice(0, 64), cid, horizon_days=float(h_days)
            )
            np.testing.assert_allclose(
                pred_cid["true_risk"].to_numpy(), r[:64], rtol=0.0, atol=1e-12
            )

            # Realized MC calibration within 3.5 SE
            y_ev, y_dead = _realized_first_event_mask(run, t0_baseline, cid, h_days)
            pred_mean = float(np.mean(r[alive]))
            obs_mean = float(np.mean(y_ev[alive]))
            se = math.sqrt(max(pred_mean * (1.0 - pred_mean), 1e-9) / float(alive.sum()))
            z = abs(obs_mean - pred_mean) / se
            assert pred_mean > 0.001, f"{name} unexpectedly near-zero predicted risk {pred_mean}"
            assert z < 3.5, (
                f"{name} calibration failed: obs={obs_mean:.5f}, pred={pred_mean:.5f}, z={z:.2f}"
            )
            # Competing mortality calibration also checks self-exclusion!
            pred_d = float(np.mean(d[alive]))
            obs_d = float(np.mean(y_dead[alive]))
            se_d = math.sqrt(max(pred_d * (1.0 - pred_d), 1e-9) / float(alive.sum()))
            z_d = abs(obs_d - pred_d) / se_d
            assert z_d < 3.5, (
                f"{name} competing-death calibration failed: obs={obs_d:.5f}, "
                f"pred={pred_d:.5f}, z={z_d:.2f}"
            )

        # 2. Targeted edge case: Dementia age-54 -> age-55 gate (zero risk before 55, >0 across 55)
        births = p_tbl["true_birth_date"].to_pylist()
        deaths = p_tbl["true_death_date"].to_pylist()
        age54_pids: list[int] = []
        age54_dates: list[date] = []
        for pid, bd, dd in zip(pids_all, births, deaths, strict=True):
            t54 = bd + timedelta(days=round(54.25 * 365.25))
            if date(2016, 6, 1) <= t54 <= date(2020, 6, 1) and (dd is None or dd > t54):
                age54_pids.append(int(pid))
                age54_dates.append(t54)
        assert len(age54_pids) >= 50
        coh54 = pa.table(
            {
                "person_id": pa.array(age54_pids, type=pa.int64()),
                "cohort_start_date": pa.array(age54_dates, type=pa.date32()),
            }
        )
        p_before55 = oracle.predict_risk(coh54, "dementia", horizon_days=180.0)
        p_across55 = oracle.predict_risk(coh54, "dementia", horizon_days=1095.0)
        assert float(np.max(p_before55["true_risk"].to_numpy())) == 0.0
        assert float(np.mean(p_across55["true_risk"].to_numpy())) > 1e-4

        # 3. Targeted edge case: Sepsis pending pre-index pneumonia (t0 = p_day, t0 = p_day+2)
        pneum_rows = d_tbl.filter(pa.compute.equal(d_tbl["condition_concept_id"], 255848))
        death_map = {int(p): d for p, d in zip(pids_all, deaths, strict=True)}
        pend_pids: list[int] = []
        pend_dates: list[date] = []
        for pid, pd in zip(
            pneum_rows["person_id"].to_pylist(),
            pneum_rows["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if date(2016, 2, 1) <= pd <= date(2023, 6, 1):
                dd = death_map.get(int(pid))
                if dd is None or dd > pd:
                    pend_pids.append(int(pid))
                    pend_dates.append(pd)
        assert len(pend_pids) >= 200
        coh_pend = pa.table(
            {
                "person_id": pa.array(pend_pids, type=pa.int64()),
                "cohort_start_date": pa.array(pend_dates, type=pa.date32()),
            }
        )
        p_sep5 = oracle.predict_risk(coh_pend, "sepsis", horizon_days=5.0)
        r_sep5 = p_sep5["true_risk"].to_numpy()
        s_sep5 = p_sep5["true_survival"].to_numpy()
        d_sep5 = p_sep5["true_competing_death_risk"].to_numpy()
        assert float(np.max(np.abs((r_sep5 + s_sep5 + d_sep5) - 1.0))) < 1e-12
        y_sep5, _ = _realized_first_event_mask(run, coh_pend, 132797, 5)
        pred_s5 = float(np.mean(r_sep5))
        obs_s5 = float(np.mean(y_sep5))
        se_s5 = math.sqrt(pred_s5 * (1.0 - pred_s5) / len(r_sep5))
        assert pred_s5 > 0.03
        assert abs(obs_s5 - pred_s5) / se_s5 < 3.5, (
            f"pending-pneumonia sepsis calibration failed: obs={obs_s5:.4f}, pred={pred_s5:.4f}"
        )

        # 4. Targeted edge case: Nausea at t0 == dep_rec (3-day gap before SSRI starts!)
        dep_rows = d_tbl.filter(pa.compute.equal(d_tbl["condition_concept_id"], 4152280))
        dep_pids: list[int] = []
        dep_dates: list[date] = []
        for pid, rd in zip(
            dep_rows["person_id"].to_pylist(),
            dep_rows["recognition_date"].to_pylist(),
            strict=True,
        ):
            if date(2016, 2, 1) <= rd <= date(2022, 6, 1):
                dd = death_map.get(int(pid))
                if dd is None or dd > rd:
                    dep_pids.append(int(pid))
                    dep_dates.append(rd)
        assert len(dep_pids) >= 400
        coh_dep = pa.table(
            {
                "person_id": pa.array(dep_pids, type=pa.int64()),
                "cohort_start_date": pa.array(dep_dates, type=pa.date32()),
            }
        )
        # During days t0+1..t0+3, ad_start=t0+3 has NOT started nausea yet (starts at t0+4)!
        p_nau3 = oracle.predict_risk(coh_dep, "nausea", horizon_days=3.0)
        assert float(np.max(p_nau3["true_risk"].to_numpy())) == 0.0
        assert float(np.max(p_nau3["true_annual_hazard"].to_numpy())) == 0.0
        # Over 365 days, SSRI starts at t0+3 and nausea matches Layer 1 within 3.5 SE!
        p_nau365 = oracle.predict_risk(coh_dep, "nausea", horizon_days=365.0)
        r_n = p_nau365["true_risk"].to_numpy()
        s_n = p_nau365["true_survival"].to_numpy()
        d_n = p_nau365["true_competing_death_risk"].to_numpy()
        assert float(np.max(np.abs((r_n + s_n + d_n) - 1.0))) < 1e-9
        y_n, _ = _realized_first_event_mask(run, coh_dep, 31967, 365)
        pred_n = float(np.mean(r_n))
        obs_n = float(np.mean(y_n))
        se_n = math.sqrt(pred_n * (1.0 - pred_n) / len(r_n))
        assert pred_n > 0.05
        assert abs(obs_n - pred_n) / se_n < 3.5, (
            f"dep_rec nausea calibration failed: obs={obs_n:.4f}, pred={pred_n:.4f}"
        )

        # Also check active SSRI cohort (index at ad_start + 10 for active users)
        ad_ings = {739138, 755695, 797617, 743670}
        ssri_pids: list[int] = []
        ssri_dates: list[date] = []
        nausea_by_pid: dict[int, date] = {}
        nau_rows = d_tbl.filter(pa.compute.equal(d_tbl["condition_concept_id"], 31967))
        for pid, od in zip(
            nau_rows["person_id"].to_pylist(),
            nau_rows["true_onset_date"].to_pylist(),
            strict=True,
        ):
            nausea_by_pid[int(pid)] = od
        for pid, ing, s_dt, e_dt in zip(
            t_tbl["person_id"].to_pylist(),
            t_tbl["ingredient_concept_id"].to_pylist(),
            t_tbl["index_date"].to_pylist(),
            t_tbl["stop_date"].to_pylist(),
            strict=True,
        ):
            if int(ing) in ad_ings:
                t_idx = s_dt + timedelta(days=10)
                if date(2016, 1, 1) <= t_idx < e_dt and t_idx <= date(2022, 6, 1):
                    dd = death_map.get(int(pid))
                    prev_n = nausea_by_pid.get(int(pid))
                    if (dd is None or dd > t_idx) and (prev_n is None or prev_n > t_idx):
                        ssri_pids.append(int(pid))
                        ssri_dates.append(t_idx)
        assert len(ssri_pids) >= 300
        coh_ssri = pa.table(
            {
                "person_id": pa.array(ssri_pids, type=pa.int64()),
                "cohort_start_date": pa.array(ssri_dates, type=pa.date32()),
            }
        )
        p_ssri = oracle.predict_risk(coh_ssri, "nausea", horizon_days=365.0)
        r_s = p_ssri["true_risk"].to_numpy()
        y_s, _ = _realized_first_event_mask(run, coh_ssri, 31967, 365)
        pred_ss = float(np.mean(r_s))
        obs_ss = float(np.mean(y_s))
        se_ss = math.sqrt(pred_ss * (1.0 - pred_ss) / len(r_s))
        assert abs(obs_ss - pred_ss) / se_ss < 3.5, (
            f"active-SSRI nausea calibration failed: obs={obs_ss:.4f}, pred={pred_ss:.4f}"
        )


def test_network_oracle_marginal_log_hr_under_hte_and_r_cli_v3_parity(tmp_path: Path) -> None:
    """Verify NetworkOracleHandle(scale='marginal_log_hr') captures case-mix HTE and
    standalone omopsim-cli produces identical spec_sha256 for dgp_version=3."""
    hte_clin = ClinicalModel.general_population(
        causal_scenario=CausalScenarioConfig(
            enabled=True,
            pathway="oa_nsaid_gibleed",
            hte_age_slope=-0.35,
        )
    )
    net = NetworkSimulation(
        sites=(
            NetworkSite(
                site_id="young_comm",
                population=Population(n=400, age_dist="us_commercial"),
                clinical=hte_clin,
                site=SiteProfile.preset("claims"),
            ),
            NetworkSite(
                site_id="elderly_med",
                population=Population(n=400, age_dist="elderly_medicare"),
                clinical=hte_clin,
                site=SiteProfile.preset("claims"),
            ),
        ),
        dgp_version=3,
        seed=77,
    )
    with net.generate(tmp_path / "net_hte") as nrun:
        noracle = NetworkOracleHandle.from_directory(nrun.root_dir)
        cohorts: dict[str, pa.Table] = {}
        for sid in ("young_comm", "elderly_med"):
            pids = noracle[sid].person_table()["person_id"].to_pylist()
            cohorts[sid] = pa.table(
                {
                    "person_id": pa.array(pids, type=pa.int64()),
                    "cohort_start_date": pa.array([date(2017, 1, 1)] * len(pids), type=pa.date32()),
                }
            )
        # Structural log_hr must reject HTE, whereas marginal_log_hr succeeds cleanly!
        with pytest.raises(SpecificationError):
            noracle.network_true_effect(
                outcome="gi_bleed",
                target="celecoxib",
                comparator="non_selective_nsaid",
                cohorts_by_site=cohorts,
                scale="log_hr",
            )
        rep = noracle.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=cohorts,
            scale="marginal_log_hr",
            horizon_days=730.0,
        )
        assert rep.scale == "marginal_log_hr"
        assert rep.n_sites == 2
        by_site = {s.site_id: s for s in rep.per_site}
        # Negative hte_age_slope makes celecoxib MORE protective (more negative log-HR) in elderly!
        assert by_site["elderly_med"].effect < by_site["young_comm"].effect - 0.15
        assert rep.finite_weighted_dispersion > 0.005

    # Standalone omopsim-cli parity with Python Simulation for dgp_version=3
    cli = _find_cli()
    sim_py = Simulation(
        population=Population(n=120, age_dist="us_commercial"),
        site=SiteProfile.preset("claims"),
        dgp_version=3,
        seed=123,
    )
    cfg_path = tmp_path / "v3_study.json"
    cfg_path.write_text(sim_py.to_spec_json(), encoding="utf-8")
    cli_out = tmp_path / "cli_v3"
    proc = subprocess.run(
        [str(cli), "generate", "--config", str(cfg_path), "--out", str(cli_out)],
        capture_output=True,
        text=True,
        check=True,
    )
    meta = json.loads(proc.stdout)
    assert meta["dgp_version"] == 3
    with sim_py.generate(tmp_path / "py_v3") as py_run:
        assert py_run.oracle is not None
        assert meta["spec_sha256"] == py_run.fingerprint
        assert meta["bio_spec_sha256"] == py_run.oracle.bio_spec_sha256()
