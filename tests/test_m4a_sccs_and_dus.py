"""M4a-B tests: Drug Utilization Truth Oracle, Forward-Causal SCCS Oracle,
Dynamic Negative Controls, and Live R SelfControlledCaseSeries / EmpiricalCalibration.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim.clinical import ClinicalModel, DrugUtilizationConfig, SccsScenarioConfig
from omopsim.oracle import (
    DrugUtilizationTruthReport,
    IngredientPersistenceTruth,
    OracleHandle,
    SccsTruthReport,
    SwitchTruthSummary,
    resolve_condition,
)
from omopsim.oracle.epi import NEGATIVE_CONTROL_IDS
from omopsim.population import Population
from omopsim.site import SiteProfile


def _has_r_packages(*packages: str) -> bool:
    if shutil.which("Rscript") is None:
        return False
    checks = " && ".join(f'requireNamespace("{pkg}", quietly = TRUE)' for pkg in packages)
    res = subprocess.run(
        ["Rscript", "-e", f"quit(status = if ({checks}) 0 else 1)"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.returncode == 0


def test_true_drug_utilization_none_vs_realistic(tmp_path: Path) -> None:
    pop = Population(n=2_500, calendar=("2018-01-01", "2023-12-31"))
    site_linked = SiteProfile.preset("linked")

    run_none = osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population().with_drug_utilization(
            DrugUtilizationConfig.none()
        ),
        site=site_linked,
        seed=42,
    ).generate(tmp_path / "dus_none")

    run_real = osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population().with_drug_utilization(
            DrugUtilizationConfig.realistic()
        ),
        site=site_linked,
        seed=42,
    ).generate(tmp_path / "dus_real")

    assert run_none.oracle is not None
    assert run_real.oracle is not None

    rep_none = run_none.oracle.true_drug_utilization()
    rep_real = run_real.oracle.true_drug_utilization()

    assert isinstance(rep_none, DrugUtilizationTruthReport)
    assert isinstance(rep_real, DrugUtilizationTruthReport)
    assert not rep_none.dus_enabled
    assert rep_real.dus_enabled
    assert rep_none.n_titrated_metformin_expected_prob == 0.0
    assert rep_none.n_titrated_statin_expected_prob == 0.0
    assert math.isclose(rep_real.n_titrated_metformin_expected_prob, 0.45, rel_tol=1e-12)
    assert math.isclose(rep_real.n_titrated_statin_expected_prob, 0.30, rel_tol=1e-12)

    # JSON round-trip of `.to_dict()`
    payload = json.loads(json.dumps(rep_real.to_dict()))
    assert payload["dus_enabled"] is True
    assert len(payload["by_ingredient"]) == len(rep_real.by_ingredient)
    assert len(payload["switches"]) == 3

    # Ingredient persistence invariants & filtering
    assert len(rep_real.by_ingredient) > 10
    for row in rep_real.by_ingredient:
        assert isinstance(row, IngredientPersistenceTruth)
        assert row.n_initiators > 0
        assert row.mean_true_duration_days >= 1.0
        assert row.median_true_duration_days >= 1.0
        assert 0.25 <= row.mean_adherence_pdc <= 0.98
        for prop in (
            row.proportion_persistent_90d,
            row.proportion_persistent_180d,
            row.proportion_persistent_365d,
        ):
            if not math.isnan(prop):
                assert 0.0 <= prop <= 1.0

    # Filtered query returns exact subset matching unfiltered rows
    subset_ids = (1_308_216, 1_503_297, 1_310_149)
    rep_sub = run_real.oracle.true_drug_utilization(ingredient_concept_ids=subset_ids)
    assert tuple(r.ingredient_concept_id for r in rep_sub.by_ingredient) == tuple(
        sorted(subset_ids)
    )
    by_id_full = {r.ingredient_concept_id: r for r in rep_real.by_ingredient}
    for row in rep_sub.by_ingredient:
        assert row == by_id_full[row.ingredient_concept_id]

    # Invalid ingredient filter raises SpecificationError
    for bad_filter in ("1308216", [0], [-5], [True]):
        with pytest.raises(osim.SpecificationError):
            run_real.oracle.true_drug_utilization(
                ingredient_concept_ids=bad_filter  # type: ignore[arg-type]
            )

    # Biological switching truth: none vs realistic
    sw_none = {sw.name: sw for sw in rep_none.switches}
    sw_real = {sw.name: sw for sw in rep_real.switches}
    assert set(sw_none) == {"acei_to_arb", "warfarin_to_doac", "t2dm_second_line_addon"}
    assert set(sw_real) == {"acei_to_arb", "warfarin_to_doac", "t2dm_second_line_addon"}
    for sw in rep_real.switches:
        assert isinstance(sw, SwitchTruthSummary)

    # ACEi -> ARB (lisinopril 1308216 -> losartan 1367500)
    assert sw_none["acei_to_arb"].n_switched == 0
    assert sw_none["acei_to_arb"].switch_rate == 0.0
    assert sw_none["acei_to_arb"].median_days_to_switch is None
    assert sw_real["acei_to_arb"].from_ingredient_id == 1_308_216
    assert sw_real["acei_to_arb"].to_ingredient_id == 1_367_500
    assert sw_real["acei_to_arb"].n_eligible == sw_none["acei_to_arb"].n_eligible
    assert sw_real["acei_to_arb"].n_switched > 40
    assert 0.08 <= sw_real["acei_to_arb"].switch_rate <= 0.30
    assert sw_real["acei_to_arb"].median_days_to_switch is not None
    assert 30.0 <= sw_real["acei_to_arb"].median_days_to_switch <= 730.0

    # Warfarin -> DOAC (warfarin 1310149 -> apixaban 43013024)
    assert sw_none["warfarin_to_doac"].n_switched == 0
    assert sw_none["warfarin_to_doac"].switch_rate == 0.0
    assert sw_none["warfarin_to_doac"].median_days_to_switch is None
    assert sw_real["warfarin_to_doac"].from_ingredient_id == 1_310_149
    assert sw_real["warfarin_to_doac"].to_ingredient_id == 43_013_024
    assert sw_real["warfarin_to_doac"].n_eligible == sw_none["warfarin_to_doac"].n_eligible
    assert sw_real["warfarin_to_doac"].n_switched > 5
    assert 0.05 <= sw_real["warfarin_to_doac"].switch_rate <= 0.45
    assert sw_real["warfarin_to_doac"].median_days_to_switch is not None
    assert 45.0 <= sw_real["warfarin_to_doac"].median_days_to_switch <= 900.0

    # T2DM 2nd-line add-on (continuous-time escalation in default dgp_version=3)
    assert sw_real["t2dm_second_line_addon"] == sw_none["t2dm_second_line_addon"]
    assert sw_real["t2dm_second_line_addon"].n_switched > 50
    assert sw_real["t2dm_second_line_addon"].median_days_to_switch is not None
    assert 60.0 <= sw_real["t2dm_second_line_addon"].median_days_to_switch <= 1_200.0

    # Verify exact chronological switch order in oracle_treatment & CDM DUS realism
    con = duckdb.connect(":memory:")
    try:
        t_real = str((tmp_path / "dus_real" / "oracle" / "oracle_treatment.parquet").resolve())
        # Every ACEi->ARB switch has losartan starting strictly after lisinopril stop_date
        acei_bad = con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{t_real}') a
            JOIN read_parquet('{t_real}') b
              ON a.person_id = b.person_id
             AND a.pathway = 'cardiometabolic_renal'
             AND b.pathway = 'cardiometabolic_renal'
             AND a.ingredient_concept_id = 1308216
             AND b.ingredient_concept_id = 1367500
            WHERE b.index_date <= a.stop_date
            """
        ).fetchone()
        assert acei_bad is not None and acei_bad[0] == 0

        # Every Warfarin->DOAC switch uses half-open [index_date, sw) Warfarin -> [sw, stop_date)
        # Apixaban so t0 = sw - 1 has zero future-switch leak and Apixaban starts >= warfarin stop
        warf_bad = con.execute(
            f"""
            SELECT COUNT(*)
            FROM read_parquet('{t_real}') a
            JOIN read_parquet('{t_real}') b
              ON a.person_id = b.person_id
             AND a.pathway = 'afib_stroke'
             AND b.pathway = 'afib_stroke'
             AND a.ingredient_concept_id = 1310149
             AND b.ingredient_concept_id = 43013024
            WHERE b.index_date < a.stop_date
            """
        ).fetchone()
        assert warf_bad is not None and warf_bad[0] == 0

        de_none = str((tmp_path / "dus_none" / "cdm" / "drug_exposure.parquet").resolve())
        de_real = str((tmp_path / "dus_real" / "cdm" / "drug_exposure.parquet").resolve())

        for de_path in (de_none, de_real):
            max_ds = con.execute(
                f"SELECT MAX(days_supply) FROM read_parquet('{de_path}')"
            ).fetchone()
            assert max_ds is not None and max_ds[0] <= 60

        # Titration: quantity == 2 * days_supply on post-titration fills (0 in none, >0 in real)
        for drug_cid in (40_164_929, 19_123_592):  # Metformin, Atorvastatin
            n_tit_none = con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{de_none}') "
                f"WHERE drug_concept_id = {drug_cid} AND quantity = 2.0 * days_supply"
            ).fetchone()
            n_tit_real = con.execute(
                f"SELECT COUNT(*) FROM read_parquet('{de_real}') "
                f"WHERE drug_concept_id = {drug_cid} AND quantity = 2.0 * days_supply"
            ).fetchone()
            assert n_tit_none is not None and n_tit_none[0] == 0
            assert n_tit_real is not None and n_tit_real[0] > 500

        # Stockpiling: overlapping fills with >= 5d overlap (0 in none, thousands in realistic)
        overlap_sql = """
            WITH ordered AS (
                SELECT
                    person_id,
                    drug_concept_id,
                    drug_exposure_start_date,
                    drug_exposure_end_date,
                    LAG(drug_exposure_end_date) OVER (
                        PARTITION BY person_id, drug_concept_id
                        ORDER BY drug_exposure_start_date, drug_exposure_id
                    ) AS prev_end
                FROM read_parquet('{path}')
                WHERE drug_concept_id IN (40164929, 19123592, 19080128)
            )
            SELECT
                SUM(CASE WHEN prev_end IS NOT NULL
                          AND drug_exposure_start_date <= prev_end THEN 1 ELSE 0 END),
                SUM(CASE WHEN prev_end IS NOT NULL
                          AND DATE_DIFF('day', drug_exposure_start_date, prev_end) >= 4
                         THEN 1 ELSE 0 END)
            FROM ordered
        """
        ov_none = con.execute(overlap_sql.format(path=de_none)).fetchone()
        ov_real = con.execute(overlap_sql.format(path=de_real)).fetchone()
        assert ov_none is not None and ov_real is not None
        assert ov_none[1] == 0
        assert ov_real[1] > 1_000
        assert ov_real[0] > ov_none[0]
    finally:
        con.close()

    # Layer-1 invariance: claims site profile produces bit-for-bit identical DUS truth
    run_claims = osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population().with_drug_utilization(
            DrugUtilizationConfig.realistic()
        ),
        site=SiteProfile.preset("claims"),
        seed=42,
    ).generate(tmp_path / "dus_real_claims")
    assert run_claims.oracle is not None
    assert run_claims.oracle.true_drug_utilization() == rep_real


def test_true_irr_windows_and_violations(tmp_path: Path) -> None:
    pop = Population(n=3_000, calendar=("2018-01-01", "2022-12-31"))
    site = SiteProfile.preset("linked")

    # 1. Disabled SCCS raises SpecificationError cleanly
    run_disabled = osim.Simulation(
        population=Population(n=200, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(),
        site=site,
        seed=7,
    ).generate(tmp_path / "sccs_disabled")
    assert run_disabled.oracle is not None
    with pytest.raises(osim.SpecificationError, match="disabled"):
        run_disabled.oracle.true_irr()

    # 2. Clean SCCS scenario (true_irr=3.0, risk_window_days=(1, 28))
    clean_cfg = SccsScenarioConfig.clean(
        true_irr=3.0,
        exposure_annual_rate=0.50,
        baseline_outcome_annual_rate=0.015,
        risk_window_days=(1, 28),
    )
    run_clean = osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population().with_sccs(clean_cfg),
        site=site,
        seed=101,
    ).generate(tmp_path / "sccs_clean")
    assert run_clean.oracle is not None

    rep = run_clean.oracle.true_irr()
    assert isinstance(rep, SccsTruthReport)
    assert rep.enabled is True
    assert rep.exposure_drug_concept_id == 1_551_170
    assert rep.exposure_ingredient_concept_id == 1_551_099
    assert rep.outcome_concept_id == 4_245_975
    assert rep.risk_window_days == (1, 28)
    assert math.isclose(rep.true_irr, 3.0, rel_tol=1e-12)
    assert math.isclose(rep.true_log_irr, math.log(3.0), rel_tol=1e-12)
    assert rep.assumptions_satisfied is True
    assert rep.active_violations == ()
    assert rep.n_cases > 150
    assert rep.n_outcome_events >= rep.n_cases
    assert rep.n_exposures > 3_000
    assert rep.empirical_biological_irr is not None
    assert 2.0 <= rep.empirical_biological_irr <= 4.5

    # JSON round-trip of `.to_dict()`
    rep_dict = json.loads(json.dumps(rep.to_dict()))
    assert rep_dict["true_irr"] == 3.0
    assert rep_dict["risk_window_days"] == [1, 28]
    assert rep_dict["active_violations"] == []

    # Sub-window inside [1, 28] preserves exact true_irr=3.0
    rep_sub = run_clean.oracle.true_irr(risk_window_days=(1, 14))
    assert rep_sub.risk_window_days == (1, 14)
    assert math.isclose(rep_sub.true_irr, 3.0, rel_tol=1e-12)
    assert math.isclose(rep_sub.true_log_irr, math.log(3.0), rel_tol=1e-12)

    # Disjoint washout & pre-exposure windows return exact true_irr=1.0
    for disjoint in ((60, 90), (-14, -1), (0, 0)):
        rep_null = run_clean.oracle.true_irr(risk_window_days=disjoint)
        assert rep_null.risk_window_days == disjoint
        assert rep_null.true_irr == 1.0
        assert rep_null.true_log_irr == 0.0

    # Partially overlapping windows raise SpecificationError
    for partial in ((0, 14), (15, 40), (0, 35), (-5, 5)):
        with pytest.raises(osim.SpecificationError, match="partially overlaps"):
            run_clean.oracle.true_irr(risk_window_days=partial)

    # Invalid window bounds raise SpecificationError
    for bad_win in ((28, 1), (True, 10), (1, False)):
        with pytest.raises(osim.SpecificationError):
            run_clean.oracle.true_irr(risk_window_days=bad_win)  # type: ignore[arg-type]

    # `"sccs_outcome"` alias resolves to 4245975 seamlessly in epi oracle
    rc = resolve_condition("sccs_outcome")
    assert not rc.is_death and rc.concept_id == 4_245_975
    assert run_clean.oracle.true_incidence("sccs_outcome", by_year=False).equals(
        run_clean.oracle.true_incidence(4_245_975, by_year=False)
    )

    # 3. Single-sided seasonality does NOT violate SCCS assumptions; dual seasonality DOES
    run_one_seas = osim.Simulation(
        population=Population(n=300, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(true_irr=2.0, seasonality_amp_exposure=0.5)
        ),
        site=site,
        seed=11,
    ).generate(tmp_path / "sccs_one_seas")
    assert run_one_seas.oracle is not None
    rep_one_seas = run_one_seas.oracle.true_irr()
    assert rep_one_seas.assumptions_satisfied is True
    assert rep_one_seas.active_violations == ()

    run_dual_seas = osim.Simulation(
        population=Population(n=300, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(
                true_irr=2.0,
                seasonality_amp_exposure=0.5,
                seasonality_amp_outcome=0.5,
            )
        ),
        site=site,
        seed=12,
    ).generate(tmp_path / "sccs_dual_seas")
    assert run_dual_seas.oracle is not None
    rep_dual_seas = run_dual_seas.oracle.true_irr()
    assert rep_dual_seas.assumptions_satisfied is False
    assert rep_dual_seas.active_violations == ("dual_seasonality",)

    # 4. Each forward-causal violation toggle reports exact active_violations
    run_def = osim.Simulation(
        population=Population(n=2_500, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(
                true_irr=1.0,
                exposure_annual_rate=0.80,
                baseline_outcome_annual_rate=0.04,
            ).with_event_deferral(days=14, rr=0.05)
        ),
        site=site,
        seed=21,
    ).generate(tmp_path / "sccs_deferral")
    assert run_def.oracle is not None
    rep_def = run_def.oracle.true_irr()
    assert rep_def.assumptions_satisfied is False
    assert rep_def.active_violations == ("event_exposure_deferral",)
    # Pre-exposure window is structurally null (true_irr=1.0) yet empirically shows deferral dip
    rep_def_pre = run_def.oracle.true_irr(risk_window_days=(-14, -1))
    assert rep_def_pre.true_irr == 1.0
    assert rep_def_pre.empirical_biological_irr is not None
    assert rep_def_pre.empirical_biological_irr < 0.35

    run_contra = osim.Simulation(
        population=Population(n=1_000, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(
                true_irr=1.5,
                exposure_annual_rate=0.60,
                baseline_outcome_annual_rate=0.08,
            ).with_contraindication(rr=0.0)
        ),
        site=site,
        seed=22,
    ).generate(tmp_path / "sccs_contra")
    assert run_contra.oracle is not None
    rep_contra = run_contra.oracle.true_irr()
    assert rep_contra.assumptions_satisfied is False
    assert rep_contra.active_violations == ("post_event_contraindication",)
    # Strict contraindication (rr=0.0): zero SCCS exposures strictly after first outcome event
    con = duckdb.connect(":memory:")
    try:
        o_d = str((tmp_path / "sccs_contra" / "oracle" / "oracle_disease_onset.parquet").resolve())
        o_t = str((tmp_path / "sccs_contra" / "oracle" / "oracle_treatment.parquet").resolve())
        after_cnt = con.execute(
            f"""
            WITH first_ev AS (
                SELECT person_id, MIN(true_onset_date) AS first_ev_date
                FROM read_parquet('{o_d}')
                WHERE pathway = 'sccs'
                GROUP BY person_id
            )
            SELECT COUNT(*)
            FROM read_parquet('{o_t}') t
            JOIN first_ev fe ON fe.person_id = t.person_id
            WHERE t.pathway = 'sccs' AND t.index_date > fe.first_ev_date
            """
        ).fetchone()
        assert after_cnt is not None and after_cnt[0] == 0
    finally:
        con.close()

    run_edo = osim.Simulation(
        population=Population(n=500, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(true_irr=2.0).with_event_dependent_observation(
                mortality_log_hr=3.5, days=30
            )
        ),
        site=site,
        seed=23,
    ).generate(tmp_path / "sccs_edo")
    assert run_edo.oracle is not None
    rep_edo = run_edo.oracle.true_irr()
    assert rep_edo.assumptions_satisfied is False
    assert rep_edo.active_violations == ("event_dependent_observation",)

    # Combined violations list all active toggles
    run_multi = osim.Simulation(
        population=Population(n=300, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(
                true_irr=2.0,
                seasonality_amp_exposure=0.4,
                seasonality_amp_outcome=0.4,
            )
            .with_event_deferral(days=14, rr=0.2)
            .with_contraindication(rr=0.1)
            .with_event_dependent_observation(mortality_log_hr=2.5, days=30)
        ),
        site=site,
        seed=24,
    ).generate(tmp_path / "sccs_multi")
    assert run_multi.oracle is not None
    rep_multi = run_multi.oracle.true_irr()
    assert rep_multi.assumptions_satisfied is False
    assert rep_multi.active_violations == (
        "event_exposure_deferral",
        "post_event_contraindication",
        "event_dependent_observation",
        "dual_seasonality",
    )


@pytest.mark.skipif(
    not _has_r_packages("SelfControlledCaseSeries", "DatabaseConnector", "duckdb"),
    reason="R SelfControlledCaseSeries / DatabaseConnector / duckdb not installed",
)
def test_live_r_self_controlled_case_series(tmp_path: Path) -> None:
    out_dir = tmp_path / "sccs_8k"
    sim = osim.Simulation(
        population=Population(n=8_000, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population().with_sccs(
            SccsScenarioConfig.clean(
                true_irr=3.0,
                exposure_annual_rate=0.40,
                baseline_outcome_annual_rate=0.008,
                risk_window_days=(1, 28),
            )
        ),
        site=SiteProfile.preset("linked"),
        seed=42,
    )
    run = sim.generate(out_dir)
    assert run.oracle is not None
    truth = run.oracle.true_irr()
    assert truth.true_irr == 3.0
    assert truth.assumptions_satisfied is True

    db_path = tmp_path / "sccs_cdm.duckdb"
    con = osim.load_parquet_into_duckdb(out_dir, db_path)
    con.close()

    r_script = """
library(DatabaseConnector)
library(SelfControlledCaseSeries)

conn <- createConnectionDetails(dbms = "duckdb", server = "__DB__")
sccsData <- getDbSccsData(
  connectionDetails = conn,
  cdmDatabaseSchema = "main",
  outcomeDatabaseSchema = "main",
  outcomeTable = "condition_occurrence",
  outcomeIds = 4245975,
  exposureDatabaseSchema = "main",
  exposureTable = "drug_era",
  getDbSccsDataArgs = createGetDbSccsDataArgs(exposureIds = 1551099)
)
studyPop <- createStudyPopulation(
  sccsData = sccsData,
  outcomeId = 4245975,
  createStudyPopulationArgs = createCreateStudyPopulationArgs(
    firstOutcomeOnly = FALSE,
    naivePeriod = 0
  )
)
covar <- createEraCovariateSettings(
  label = "Exposure of interest",
  includeEraIds = 1551099,
  start = 1,
  startAnchor = "era start",
  end = 28,
  endAnchor = "era start"
)
intervalData <- createSccsIntervalData(
  studyPopulation = studyPop,
  sccsData = sccsData,
  createSccsIntervalDataArgs = createCreateSccsIntervalDataArgs(
    eraCovariateSettings = covar,
    endOfObservationEraLength = 0
  )
)
model <- fitSccsModel(
  sccsIntervalData = intervalData,
  fitSccsModelArgs = createFitSccsModelArgs(
    prior = Cyclops::createPrior("none")
  )
)
est <- model$estimates
cat(sprintf(
  "SCCS_RESULT:{\\"status\\":\\"%s\\",\\"log_rr\\":%.8f,\\"se_log_rr\\":%.8f,\\"irr\\":%.8f,\\"ci95_lb\\":%.8f,\\"ci95_ub\\":%.8f}\\n",
  model$status,
  est$logRr[1],
  est$seLogRr[1],
  exp(est$logRr[1]),
  exp(est$logLb95[1]),
  exp(est$logUb95[1])
))
""".replace("__DB__", str(db_path).replace("\\", "/"))

    proc = subprocess.run(
        ["Rscript", "-e", r_script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"R SCCS failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    result_line = next(
        (line for line in proc.stdout.splitlines() if line.startswith("SCCS_RESULT:")),
        None,
    )
    assert result_line is not None, f"Missing SCCS_RESULT in stdout:\n{proc.stdout}"
    est = json.loads(result_line.removeprefix("SCCS_RESULT:"))

    assert est["status"] == "OK"
    assert est["log_rr"] > 0.5
    assert 2.0 <= est["irr"] <= 4.5
    assert est["ci95_lb"] <= truth.true_irr <= est["ci95_ub"], (
        f"95% CI [{est['ci95_lb']:.3f}, {est['ci95_ub']:.3f}] did not cover true IRR "
        f"{truth.true_irr:.3f} (point estimate {est['irr']:.3f})"
    )


def test_dynamic_40_negative_controls_and_live_r_empirical_calibration(tmp_path: Path) -> None:
    out_dir = tmp_path / "nc40"
    sim = osim.Simulation(
        population=Population(n=8_000, calendar=("2018-01-01", "2023-12-31")),
        clinical=ClinicalModel.general_population(
            negative_control_count=40,
            negative_control_rate_scale=2.5,
        ),
        site=SiteProfile.preset("linked"),
        seed=42,
    )
    run = sim.generate(out_dir)
    assert run.oracle is not None

    ncs = run.oracle.negative_control_concepts()
    assert len(ncs) == 40
    assert len(set(ncs)) == 40
    assert ncs[:25] == NEGATIVE_CONTROL_IDS
    # Caching returns the exact same tuple instance
    assert run.oracle.negative_control_concepts() is ncs

    # Extended NC index 35 works in true_hr, predict_risk, counterfactuals, epi, and phenotype eval
    cid35 = ncs[35]
    assert run.oracle.true_hr("negative_control:35", "celecoxib", "non_selective_nsaid") == 1.0
    assert run.oracle.true_hr(cid35, "celecoxib", "non_selective_nsaid") == 1.0
    assert run.oracle.true_hr(str(cid35), "celecoxib", "non_selective_nsaid") == 1.0

    small_cohort = {"person_id": [1, 2, 3, 4, 5], "cohort_start_date": ["2019-01-01"] * 5}
    pr_alias = run.oracle.predict_risk(small_cohort, "negative_control:35", horizon_days=365.0)
    pr_cid = run.oracle.predict_risk(small_cohort, cid35, horizon_days=365.0)
    pr_str = run.oracle.predict_risk(small_cohort, str(cid35), horizon_days=365.0)
    assert pr_alias.equals(pr_cid)
    assert pr_alias.equals(pr_str)
    assert np.all(pr_alias["true_risk"].to_numpy() > 0.0)

    cf_alias = run.oracle.counterfactuals(
        small_cohort, "negative_control:35", "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    cf_cid = run.oracle.counterfactuals(
        small_cohort, cid35, "celecoxib", "non_selective_nsaid", horizon_days=365.0
    )
    assert cf_alias.equals(cf_cid)
    assert np.allclose(cf_alias["true_hr"].to_numpy(), 1.0)
    # Structural HR is exact 1.0; tiny (~1e-9) CATE only via competing GI-bleed mortality
    assert np.allclose(cf_alias["cate"].to_numpy(), 0.0, atol=1e-6)

    inc_alias = run.oracle.true_incidence("negative_control:35", by_year=False)
    inc_cid = run.oracle.true_incidence(cid35, by_year=False)
    assert inc_alias.equals(inc_cid)
    assert int(inc_alias["events"].to_pylist()[0]) > 50

    prev_alias = run.oracle.true_prevalence("negative_control:35", dates=["2022-01-01"])
    prev_cid = run.oracle.true_prevalence(cid35, dates=["2022-01-01"])
    assert prev_alias.equals(prev_cid)

    pheno_alias = run.oracle.evaluate_phenotype(
        small_cohort, "negative_control:35", mode="person_prevalent", bootstrap_samples=0
    )
    pheno_cid = run.oracle.evaluate_phenotype(
        small_cohort, cid35, mode="person_prevalent", bootstrap_samples=0
    )
    assert pheno_alias.condition_concept_id == cid35
    assert pheno_alias.condition_name == "negative_control:35"
    assert pheno_cid.condition_name == "negative_control:35"
    assert pheno_alias.overall == pheno_cid.overall

    with pytest.raises(osim.SpecificationError):
        run.oracle.true_incidence("negative_control:40")
    with pytest.raises(osim.SpecificationError):
        run.oracle.true_prevalence("negative_control:40")
    with pytest.raises(osim.SpecificationError):
        run.oracle.evaluate_phenotype(small_cohort, "negative_control:40", bootstrap_samples=0)

    # Pre-M4a fallback: oracle_metadata without negative_control_concepts_json falls back to 25
    legacy_dir = tmp_path / "legacy_oracle"
    legacy_dir.mkdir()
    meta_tbl = pq.read_table(out_dir / "oracle" / "oracle_metadata.parquet")
    legacy_meta = meta_tbl.drop(["negative_control_concepts_json"])
    pq.write_table(legacy_meta, legacy_dir / "oracle_metadata.parquet")
    legacy_handle = OracleHandle.open(legacy_dir)
    assert legacy_handle.negative_control_concepts() == NEGATIVE_CONTROL_IDS

    # Verify all 40 NCs appear in oracle_disease_onset and compute 40 active-comparator log-RRs
    con = osim.load_parquet_into_duckdb(out_dir, ":memory:")
    try:
        nc_list_sql = ", ".join(str(c) for c in ncs)
        orc_counts = dict(
            con.execute(
                f"""
                SELECT condition_concept_id, COUNT(*)
                FROM oracle.oracle_disease_onset
                WHERE condition_concept_id IN ({nc_list_sql})
                GROUP BY condition_concept_id
                """
            ).fetchall()
        )
        assert len(orc_counts) == 40
        assert min(orc_counts.values()) > 50

        # Active comparator: lisinopril (1308216) vs amlodipine (1332418) in CDM drug_era
        con.execute(
            """
            CREATE TEMP TABLE comp AS
            SELECT
                person_id,
                CASE WHEN drug_concept_id = 1308216 THEN 1 ELSE 0 END AS treated,
                MIN(drug_era_start_date) AS idx_date
            FROM main.drug_era
            WHERE drug_concept_id IN (1308216, 1332418)
            GROUP BY person_id, drug_concept_id
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY person_id ORDER BY MIN(drug_era_start_date), drug_concept_id
            ) = 1
            """
        )
        con.execute(
            """
            CREATE TEMP TABLE comp_pt AS
            SELECT
                c.person_id,
                c.treated,
                c.idx_date,
                op.observation_period_end_date AS end_date,
                GREATEST(1, DATE_DIFF('day', c.idx_date, op.observation_period_end_date) + 1)
                    AS pt_days
            FROM comp c
            JOIN main.observation_period op
              ON op.person_id = c.person_id
             AND c.idx_date BETWEEN op.observation_period_start_date
                                AND op.observation_period_end_date
            """
        )
        pt_by_arm = dict(
            con.execute("SELECT treated, SUM(pt_days) FROM comp_pt GROUP BY treated").fetchall()
        )
        assert pt_by_arm[1] > 0 and pt_by_arm[0] > 0

        log_rrs: list[float] = []
        se_log_rrs: list[float] = []
        for cid in ncs:
            ev = dict(
                con.execute(
                    f"""
                    SELECT p.treated, COUNT(DISTINCT p.person_id)
                    FROM comp_pt p
                    JOIN main.condition_occurrence co
                      ON co.person_id = p.person_id
                     AND co.condition_concept_id = {cid}
                     AND co.condition_start_date > p.idx_date
                     AND co.condition_start_date <= p.end_date
                    GROUP BY p.treated
                    """
                ).fetchall()
            )
            e1 = int(ev.get(1, 0))
            e0 = int(ev.get(0, 0))
            if e1 > 0 and e0 > 0:
                rate1 = float(e1) / float(pt_by_arm[1])
                rate0 = float(e0) / float(pt_by_arm[0])
                log_rrs.append(math.log(rate1 / rate0))
                se_log_rrs.append(math.sqrt(1.0 / float(e1) + 1.0 / float(e0)))
    finally:
        con.close()

    assert len(log_rrs) == 40

    if not _has_r_packages("EmpiricalCalibration"):
        pytest.skip("R EmpiricalCalibration not installed")

    r_cal = (
        "library(EmpiricalCalibration)\n"
        f"logRr <- c({', '.join(f'{x:.8f}' for x in log_rrs)})\n"
        f"seLogRr <- c({', '.join(f'{x:.8f}' for x in se_log_rrs)})\n"
        "nullDist <- fitNull(logRr, seLogRr)\n"
        'cat(sprintf("EMPCAL_RESULT:{\\"mean\\":%.8f,\\"sd\\":%.8f}\\n", '
        "nullDist[1], nullDist[2]))\n"
    )
    proc = subprocess.run(
        ["Rscript", "-e", r_cal],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"R EmpiricalCalibration failed:\n{proc.stderr}"

    cal_line = next(
        (line for line in proc.stdout.splitlines() if line.startswith("EMPCAL_RESULT:")),
        None,
    )
    assert cal_line is not None, f"Missing EMPCAL_RESULT in stdout:\n{proc.stdout}"
    cal = json.loads(cal_line.removeprefix("EMPCAL_RESULT:"))
    assert abs(cal["mean"]) < 0.15, f"Unexpected null mean drift: {cal}"
    assert 0.0 <= cal["sd"] < 0.15, f"Unexpected systematic-error SD: {cal}"
