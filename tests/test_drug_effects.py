"""Tests for declarative `ClinicalModel.with_effect()` / `DrugOutcomeEffect` causal truth."""

from __future__ import annotations

import math
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import omopsim as osim


def test_drug_outcome_effect_validation_and_toml_json_parity(tmp_path: Path) -> None:
    """Friendly Python/TOML syntax matches canonical JSON and rejects invalid configs."""
    clin = (
        osim.ClinicalModel.general_population(unmeasured_confounding=0.0)
        .with_effect("hydrochlorothiazide", "ami", hr=0.84)
        .with_effect("hctz", "chf", hr=0.83)
        .with_effect("thz", "stroke", hr=0.83)
        .with_effect("hydrochlorothiazide", "hypokalemia", hr=2.80)
        .with_effect("lisinopril", "cough", hr=1.35)
    )
    sim_py = osim.Simulation(
        population=osim.Population(n=200, calendar=("2016-01-01", "2024-12-31")),
        clinical=clin,
        site=osim.SiteProfile.preset("ehr"),
        seed=42,
    )

    # Human-friendly TOML using drug/outcome names and `hr` (not raw concept IDs / log_hr)
    toml_text = """
[population]
n = 200
calendar_start = "2016-01-01"
calendar_end = "2024-12-31"

[clinical]
unmeasured_confounding = 0.0

[[clinical.effects]]
drug = "hydrochlorothiazide"
outcome = "ami"
hr = 0.84

[[clinical.effects]]
drug = "hydrochlorothiazide"
outcome = "chf"
hr = 0.83

[[clinical.effects]]
drug = "hydrochlorothiazide"
outcome = "stroke"
hr = 0.83

[[clinical.effects]]
drug = "hydrochlorothiazide"
outcome = "hypokalemia"
hr = 2.8

[[clinical.effects]]
drug = "lisinopril"
outcome = "cough"
hr = 1.35

[site]
preset = "ehr"

seed = 42
"""
    toml_path = tmp_path / "legend_htn.toml"
    toml_path.write_text(toml_text, encoding="utf-8")
    sim_toml = osim.Simulation.from_config(toml_path)
    assert sim_toml.fingerprint() == sim_py.fingerprint()
    assert sim_toml.bio_spec_sha256() == sim_py.bio_spec_sha256()

    # Roundtrip via to_config (.toml and .json)
    out_json = tmp_path / "legend_out.json"
    out_toml = tmp_path / "legend_out.toml"
    sim_py.to_config(out_json)
    sim_py.to_config(out_toml)
    assert osim.Simulation.from_config(out_json).fingerprint() == sim_py.fingerprint()
    assert osim.Simulation.from_config(out_toml).fingerprint() == sim_py.fingerprint()

    # Replacing an existing (drug, outcome) pair overwrites cleanly without duplicating
    clin_upd = clin.with_effect("hctz", "ami", hr=0.75)
    assert len(clin_upd.effects) == 5
    ami_eff = next(e for e in clin_upd.effects if e.outcome_concept_id == 312_327)
    assert math.isclose(math.exp(ami_eff.log_hr), 0.75, rel_tol=1e-12)

    # Protective HRs are supported on non-core safety outcomes (explicit Layer-1 baseline hazard)
    prot_eff = osim.DrugOutcomeEffect.from_hr("hydrochlorothiazide", "hypokalemia", hr=0.5)
    assert math.isclose(math.exp(prot_eff.log_hr), 0.5, rel_tol=1e-12)

    # Rejects invalid baseline rates, invalid names, and ambiguous hr+log_hr
    with pytest.raises(osim.SpecificationError, match="baseline_annual_rate"):
        osim.DrugOutcomeEffect.from_hr(
            "hydrochlorothiazide", "hypokalemia", hr=2.0, baseline_annual_rate=0.0
        )
    with pytest.raises(osim.SpecificationError, match="Provide exactly one"):
        osim.DrugOutcomeEffect.from_hr("hctz", "ami", hr=0.84, log_hr=-0.17)
    with pytest.raises(osim.SpecificationError, match="Unknown drug"):
        osim.DrugOutcomeEffect.from_hr("not_a_drug", "ami", hr=0.84)
    with pytest.raises(osim.SpecificationError, match="Unknown outcome"):
        osim.DrugOutcomeEffect.from_hr("hctz", "not_an_outcome", hr=1.5)


def test_legend_htn_oracle_calibration_counterfactuals_and_confounding(tmp_path: Path) -> None:
    """LEGEND-HTN effects match Oracle calibration, counterfactuals, and confounding contrast."""
    clin = (
        osim.ClinicalModel.general_population(
            unmeasured_confounding=0.0,
            background_cloud_size=0,
        )
        .with_effect("hydrochlorothiazide", "ami", hr=0.84)
        .with_effect("hydrochlorothiazide", "chf", hr=0.83)
        .with_effect("hydrochlorothiazide", "stroke", hr=0.83)
        .with_effect("hydrochlorothiazide", "hypokalemia", hr=2.80, baseline_annual_rate=0.015)
        .with_effect("lisinopril", "cough", hr=1.50, baseline_annual_rate=0.020)
    )
    sim = osim.Simulation(
        population=osim.Population(n=25_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=clin,
        site=osim.SiteProfile.preset("ehr"),
        seed=2019,
    )
    with sim.generate(tmp_path / "legend_htn", oracle=True) as run:
        oracle = run.oracle
        assert oracle is not None

        # 1. Exact closed-form structural hazard ratios
        assert oracle.true_hr("ami", "hydrochlorothiazide", "lisinopril") == pytest.approx(
            0.84, rel=1e-12
        )
        assert oracle.true_hr("chf", "hctz", "acei") == pytest.approx(0.83, rel=1e-12)
        assert oracle.true_hr("stroke", "thz", "acei") == pytest.approx(0.83, rel=1e-12)
        assert oracle.true_hr("ami", "lisinopril", "losartan") == pytest.approx(1.0, rel=1e-12)
        assert oracle.true_hr("negative_control:0", "hctz", "acei") == pytest.approx(1.0, rel=1e-12)
        assert oracle.true_hr(139_099, "hctz", "acei") == pytest.approx(1.0, rel=1e-12)

        # 2. Extract new-user HCTZ (974166) and Lisinopril (1308216) HTN cohorts (2016..2021)
        t_tbl = pq.read_table(run.parquet_dir / "oracle" / "oracle_treatment.parquet")
        d_tbl = pq.read_table(run.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        p_tbl = pq.read_table(run.parquet_dir / "oracle" / "oracle_person.parquet")

        death_map: dict[int, date | None] = dict(
            zip(
                p_tbl["person_id"].to_pylist(),
                p_tbl["true_death_date"].to_pylist(),
                strict=True,
            )
        )
        ami_map: dict[int, date] = {}
        hypok_map: dict[int, date] = {}
        cough_map: dict[int, date] = {}
        for pid, cid, od in zip(
            d_tbl["person_id"].to_pylist(),
            d_tbl["condition_concept_id"].to_pylist(),
            d_tbl["true_onset_date"].to_pylist(),
            strict=True,
        ):
            if int(cid) == 312_327:
                prev = ami_map.get(int(pid))
                if prev is None or od < prev:
                    ami_map[int(pid)] = od
            elif int(cid) == 437_833:
                prev = hypok_map.get(int(pid))
                if prev is None or od < prev:
                    hypok_map[int(pid)] = od
            elif int(cid) == 254_761:
                prev = cough_map.get(int(pid))
                if prev is None or od < prev:
                    cough_map[int(pid)] = od

        hctz_pids: list[int] = []
        hctz_dates: list[date] = []
        acei_pids: list[int] = []
        acei_dates: list[date] = []
        for pid, ing, s_dt in zip(
            t_tbl["person_id"].to_pylist(),
            t_tbl["ingredient_concept_id"].to_pylist(),
            t_tbl["index_date"].to_pylist(),
            strict=True,
        ):
            if not (date(2016, 1, 2) <= s_dt <= date(2021, 12, 31)):
                continue
            dd = death_map.get(int(pid))
            if dd is not None and dd <= s_dt:
                continue
            prev_ami = ami_map.get(int(pid))
            if prev_ami is not None and prev_ami <= s_dt:
                continue
            if int(ing) == 974_166:
                hctz_pids.append(int(pid))
                hctz_dates.append(s_dt)
            elif int(ing) == 1_308_216:
                acei_pids.append(int(pid))
                acei_dates.append(s_dt)

        assert len(hctz_pids) >= 500
        assert len(acei_pids) >= 900

        # 3. Oracle risk calibration holds within 3.5 SE in BOTH arms under active drug effects!
        for label, pids, dates in (
            ("HCTZ", hctz_pids, hctz_dates),
            ("Lisinopril", acei_pids, acei_dates),
        ):
            coh = pa.table(
                {
                    "person_id": pa.array(pids, type=pa.int64()),
                    "cohort_start_date": pa.array(dates, type=pa.date32()),
                }
            )
            pred_tbl = oracle.predict_risk(coh, "ami", horizon_days=1095.0)
            r_pred = pred_tbl["true_risk"].to_numpy()
            y_obs = np.array(
                [
                    1.0
                    if (
                        (od := ami_map.get(pid)) is not None
                        and dt < od <= dt + timedelta(days=1095)
                    )
                    else 0.0
                    for pid, dt in zip(pids, dates, strict=True)
                ],
                dtype=np.float64,
            )
            p_mean = float(np.mean(r_pred))
            y_mean = float(np.mean(y_obs))
            se = math.sqrt(p_mean * (1.0 - p_mean) / len(r_pred))
            assert abs(y_mean - p_mean) / se < 3.5, (
                f"{label} AMI calibration drift: obs={y_mean:.4f}, pred={p_mean:.4f}, se={se:.4f}"
            )

        # 4. Marginal counterfactual effect on combined HTN cohort matches HR ~ 0.84
        all_coh = pa.table(
            {
                "person_id": pa.array(hctz_pids + acei_pids, type=pa.int64()),
                "cohort_start_date": pa.array(hctz_dates + acei_dates, type=pa.date32()),
            }
        )
        marg = oracle.marginal_effect(
            all_coh,
            outcome="ami",
            treat_1="hydrochlorothiazide",
            treat_0="lisinopril",
            horizon_days=1095.0,
        )
        assert marg.marginal_rd < 0.0
        assert 0.80 < marg.pseudo_true_marginal_cox_hr < 0.88

        # 5. Confounding by indication: unadjusted HCTZ vs Lisinopril AMI risk ratio is
        #    noticeably more extreme than true 0.84 because ACEi receives sicker T2DM/CKD/CAD pts!
        y_hctz = np.mean(
            [
                1.0
                if ((od := ami_map.get(p)) is not None and d < od <= d + timedelta(days=1095))
                else 0.0
                for p, d in zip(hctz_pids, hctz_dates, strict=True)
            ]
        )
        y_acei = np.mean(
            [
                1.0
                if ((od := ami_map.get(p)) is not None and d < od <= d + timedelta(days=1095))
                else 0.0
                for p, d in zip(acei_pids, acei_dates, strict=True)
            ]
        )
        crude_rr = float(y_hctz / y_acei)
        assert crude_rr < 0.75, (
            f"Expected strong confounding by indication (crude RR < 0.75 vs true 0.84), "
            f"got {crude_rr:.3f}"
        )

        # 6. Non-core safety outcomes have explicit Layer-1 baseline hazards + exact Oracle HR
        assert oracle.true_hr("hypokalemia", "hydrochlorothiazide", "lisinopril") == pytest.approx(
            2.80, rel=1e-12
        )
        assert oracle.true_hr("cough", "hydrochlorothiazide", "lisinopril") == pytest.approx(
            1.0 / 1.50, rel=1e-12
        )

        # Strictly incident post-index 3-year safety events + exact Oracle risk calibration
        for outcome_name, omap, expect_ratio in (
            ("hypokalemia", hypok_map, ("hctz_higher", 1.8)),
            ("cough", cough_map, ("acei_higher", 1.15)),
        ):
            arm_rates: dict[str, tuple[int, int]] = {}
            for arm_key, pids, dates in (
                ("hctz", hctz_pids, hctz_dates),
                ("acei", acei_pids, acei_dates),
            ):
                inc_pids: list[int] = []
                inc_dates: list[date] = []
                inc_y: list[float] = []
                for p, dt in zip(pids, dates, strict=True):
                    od = omap.get(p)
                    if od is not None and od <= dt:
                        continue
                    inc_pids.append(p)
                    inc_dates.append(dt)
                    inc_y.append(
                        1.0 if (od is not None and dt < od <= dt + timedelta(days=1095)) else 0.0
                    )
                coh_inc = pa.table(
                    {
                        "person_id": pa.array(inc_pids, type=pa.int64()),
                        "cohort_start_date": pa.array(inc_dates, type=pa.date32()),
                    }
                )
                pred_s = oracle.predict_risk(coh_inc, outcome_name, horizon_days=1095.0)[
                    "true_risk"
                ].to_numpy()
                p_mean = float(np.mean(pred_s))
                y_mean = float(np.mean(inc_y))
                se = math.sqrt(p_mean * (1.0 - p_mean) / len(pred_s))
                assert abs(y_mean - p_mean) / se < 3.5, (
                    f"{arm_key} {outcome_name} calibration drift: "
                    f"obs={y_mean:.4f}, pred={p_mean:.4f}, se={se:.4f}"
                )
                arm_rates[arm_key] = (int(sum(inc_y)), len(inc_pids))

            h_ev, h_n = arm_rates["hctz"]
            a_ev, a_n = arm_rates["acei"]
            direction, min_mult = expect_ratio
            if direction == "hctz_higher":
                assert h_ev >= 25 and a_ev >= 10
                assert (h_ev / h_n) > min_mult * (a_ev / a_n)
            else:
                assert a_ev >= 25 and h_ev >= 10
                assert (a_ev / a_n) > min_mult * (h_ev / h_n)

        # Exact Oracle marginal_effect works directly on non-core safety outcomes!
        hypok_me = oracle.marginal_effect(
            all_coh,
            outcome="hypokalemia",
            treat_1="hydrochlorothiazide",
            treat_0="lisinopril",
            horizon_days=1095.0,
        )
        assert hypok_me.marginal_rd > 0.0
        assert 2.5 < hypok_me.pseudo_true_marginal_cox_hr < 3.1

        cough_me = oracle.marginal_effect(
            all_coh,
            outcome="cough",
            treat_1="hydrochlorothiazide",
            treat_0="lisinopril",
            horizon_days=1095.0,
        )
        assert cough_me.marginal_rd < 0.0
        assert 0.58 < cough_me.pseudo_true_marginal_cox_hr < 0.76

        # Pre-index latent Stage-4j "drug_effect" events must mask Oracle risk to 0.0
        prior_hypok = [
            (p, dt)
            for p, dt in zip(hctz_pids + acei_pids, hctz_dates + acei_dates, strict=True)
            if (od := hypok_map.get(p)) is not None and od <= dt
        ]
        assert len(prior_hypok) >= 10
        prior_coh = pa.table(
            {
                "person_id": pa.array([p for p, _ in prior_hypok], type=pa.int64()),
                "cohort_start_date": pa.array([dt for _, dt in prior_hypok], type=pa.date32()),
            }
        )
        prior_risks = oracle.predict_risk(prior_coh, "hypokalemia", horizon_days=1095.0)[
            "true_risk"
        ].to_numpy()
        assert float(np.max(prior_risks)) == pytest.approx(0.0, abs=1e-12)


def test_drug_effects_isolation_ckd_death_and_tier1_athena_safety_dqd(tmp_path: Path) -> None:
    """Non-core safety effects isolate Layer-1 biology, route by acuity, and stay Oracle-exact."""
    pop = osim.Population(n=3_000, calendar=("2016-01-01", "2024-12-31"))
    site = osim.SiteProfile.preset("ehr")

    # 1. Non-core safety effect leaves core oracle_person (including death dates) bit-for-bit equal
    base_clin = osim.ClinicalModel.general_population(
        unmeasured_confounding=0.0, background_cloud_size=0
    )
    safe_clin = base_clin.with_effect("hydrochlorothiazide", "hypokalemia", hr=3.0)
    r_base = osim.Simulation(pop, base_clin, site, seed=91).generate(tmp_path / "base", oracle=True)
    r_safe = osim.Simulation(pop, safe_clin, site, seed=91).generate(tmp_path / "safe", oracle=True)
    assert pq.read_table(r_base.parquet_dir / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(r_safe.parquet_dir / "oracle" / "oracle_person.parquet")
    )

    # 2. Core CKD + Death effects work cleanly and pass Oracle structural/marginal checks
    renal_clin = base_clin.with_effect("empagliflozin", "ckd", hr=0.65).with_effect(
        "hydrochlorothiazide", "death", hr=0.80
    )
    r_renal = osim.Simulation(pop, renal_clin, site, seed=92).generate(
        tmp_path / "renal", oracle=True
    )
    assert r_renal.oracle is not None
    assert r_renal.oracle.true_hr("ckd", "empagliflozin", "glipizide") == pytest.approx(
        0.65, rel=1e-12
    )
    assert osim.validate_parquet(r_renal.parquet_dir).passed

    coh = pa.table(
        {
            "person_id": pa.array(list(range(1, 201)), type=pa.int64()),
            "cohort_start_date": pa.array([date(2018, 1, 1)] * 200, type=pa.date32()),
        }
    )
    dm = r_renal.oracle.marginal_effect(
        coh, outcome="death", treat_1="hydrochlorothiazide", treat_0="lisinopril", horizon_days=1095
    )
    assert dm.marginal_rd < 0.0
    assert 0.72 < dm.pseudo_true_marginal_cox_hr < 0.88

    # 3. Pneumonia Oracle support + Stage-3 CKD renal channeling under NonlinearHazardConfig
    nl_clin = (
        osim.ClinicalModel.general_population(
            baseline_hazard_multiplier=1.5,
            background_cloud_size=0,
            nonlinear_hazards=osim.NonlinearHazardConfig.default_coupled(),
            drug_utilization=osim.DrugUtilizationConfig.realistic(
                htn_discontinuation_annual_rate=0.35
            ),
        )
        .with_effect("lisinopril", "pneumonia", hr=0.75)
        .with_effect("hydrochlorothiazide", "ami", hr=0.84)
    )
    r_nl = osim.Simulation(
        osim.Population(n=8_000, calendar=("2016-01-01", "2024-12-31")),
        nl_clin,
        site,
        seed=93,
    ).generate(tmp_path / "nl_ckd", oracle=True)
    assert r_nl.oracle is not None
    assert r_nl.oracle.true_hr("pneumonia", "lisinopril", "hydrochlorothiazide") == pytest.approx(
        0.75, rel=1e-12
    )
    # Verify prior CKD genuinely channels HTN initiators toward ACEi over HCTZ under NL hazards
    o_tbl = r_nl.oracle.disease_onset_table()
    ckd_map: dict[int, date] = {}
    for pid, cid, od in zip(
        o_tbl["person_id"].to_pylist(),
        o_tbl["condition_concept_id"].to_pylist(),
        o_tbl["true_onset_date"].to_pylist(),
        strict=True,
    ):
        if int(cid) == 46_271_022:
            ckd_map[int(pid)] = od
    t_tbl = r_nl.oracle.treatment_table()
    ckd_acei = ckd_hctz = nockd_acei = nockd_hctz = htn_stopped = htn_total = 0
    cal_end_d = date(2024, 12, 31)
    for pid, ing, idx_d, stop_d in zip(
        t_tbl["person_id"].to_pylist(),
        t_tbl["ingredient_concept_id"].to_pylist(),
        t_tbl["index_date"].to_pylist(),
        t_tbl["stop_date"].to_pylist(),
        strict=True,
    ):
        ing_i = int(ing)
        if ing_i in (974_166, 1_308_216):
            htn_total += 1
            if stop_d < cal_end_d:
                htn_stopped += 1
            prior_ckd = (ckd_d := ckd_map.get(int(pid))) is not None and ckd_d <= idx_d
            if prior_ckd:
                if ing_i == 1_308_216:
                    ckd_acei += 1
                else:
                    ckd_hctz += 1
            elif ing_i == 1_308_216:
                nockd_acei += 1
            else:
                nockd_hctz += 1
    assert ckd_acei + ckd_hctz >= 50
    # Prior CKD strongly increases ACEi share vs HCTZ (logit delta +1.55)
    assert (ckd_acei / (ckd_acei + ckd_hctz)) > (nockd_acei / (nockd_acei + nockd_hctz)) + 0.15
    # Optional HTN discontinuation genuinely terminates HTN spans before calendar end
    assert htn_stopped / max(htn_total, 1) > 0.30
