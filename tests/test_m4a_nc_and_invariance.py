"""M4a-C tests: substream invariance, DQD compliance, 50 NCs disjointness, and SCCS stress tests."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.clinical import (
    DEFAULT_SCCS_EXPOSURE_DRUG,
    DEFAULT_SCCS_OUTCOME_CONCEPT,
    ClinicalModel,
    DrugUtilizationConfig,
    SccsScenarioConfig,
)
from omopsim.io import CdmVersion, load_parquet_into_duckdb
from omopsim.population import Population
from omopsim.site import SitePresetName, SiteProfile
from omopsim.validate import validate_parquet


def _sql_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def test_sccs_dgp_v2_substream_invariance(tmp_path: Path) -> None:
    """Enabling clean SCCS (mortality_log_hr=0) leaves all non-SCCS data exact."""
    pop = Population(n=1_000, calendar=("2016-01-01", "2024-12-31"))
    clin_base = ClinicalModel.general_population(background_cloud_size=50)
    clin_sccs = clin_base.with_sccs(SccsScenarioConfig.clean(true_irr=3.0))
    assert clin_sccs.sccs.post_event_mortality_log_hr == 0.0
    site = SiteProfile.preset("gp")

    d_base = tmp_path / "base"
    d_sccs = tmp_path / "sccs"
    osim.Simulation(population=pop, clinical=clin_base, site=site, seed=2026).generate(
        d_base, oracle=True
    ).close()
    osim.Simulation(population=pop, clinical=clin_sccs, site=site, seed=2026).generate(
        d_sccs, oracle=True
    ).close()

    # 1. Exact bit-for-bit oracle_person invariance
    assert pq.read_table(d_base / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(d_sccs / "oracle" / "oracle_person.parquet")
    )

    con = duckdb.connect(":memory:")
    try:
        # 2. Verify SCCS actually populated outcomes & exposures (non-vacuous comparison)
        p_sccs_odo = _sql_path(d_sccs / "oracle" / "oracle_disease_onset.parquet")
        p_sccs_otx = _sql_path(d_sccs / "oracle" / "oracle_treatment.parquet")
        p_sccs_co = _sql_path(d_sccs / "cdm" / "condition_occurrence.parquet")
        p_sccs_de = _sql_path(d_sccs / "cdm" / "drug_exposure.parquet")

        n_sccs_odo = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{p_sccs_odo}') WHERE pathway = 'sccs'"
        ).fetchone()
        n_sccs_otx = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{p_sccs_otx}') WHERE pathway = 'sccs'"
        ).fetchone()
        n_sccs_co = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{p_sccs_co}') "
            f"WHERE condition_concept_id = {DEFAULT_SCCS_OUTCOME_CONCEPT}"
        ).fetchone()
        n_sccs_de = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{p_sccs_de}') "
            f"WHERE drug_concept_id = {DEFAULT_SCCS_EXPOSURE_DRUG}"
        ).fetchone()
        assert n_sccs_odo is not None and n_sccs_odo[0] > 0
        assert n_sccs_otx is not None and n_sccs_otx[0] > 0
        assert n_sccs_co is not None and n_sccs_co[0] > 0
        assert n_sccs_de is not None and n_sccs_de[0] > 0

        # 3. Exact invariance of all non-SCCS oracle_disease_onset & oracle_treatment rows
        for rel in (
            "oracle/oracle_disease_onset.parquet",
            "oracle/oracle_treatment.parquet",
        ):
            p1 = _sql_path(d_base / rel)
            p2 = _sql_path(d_sccs / rel)
            r1 = con.execute(
                f"SELECT * FROM read_parquet('{p1}') WHERE pathway <> 'sccs' ORDER BY ALL"
            ).fetchall()
            r2 = con.execute(
                f"SELECT * FROM read_parquet('{p2}') WHERE pathway <> 'sccs' ORDER BY ALL"
            ).fetchall()
            assert len(r1) > 0
            assert r1 == r2, f"Non-SCCS rows differed in {rel}"

        # 4. Exact invariance of non-SCCS cdm/drug_exposure rows (excluding PK/visit FK)
        de_cols = (
            "person_id, drug_concept_id, drug_exposure_start_date, drug_exposure_start_datetime, "
            "drug_exposure_end_date, drug_exposure_end_datetime, verbatim_end_date, "
            "drug_type_concept_id, stop_reason, refills, quantity, days_supply, sig, "
            "route_concept_id, lot_number, provider_id, drug_source_value, "
            "drug_source_concept_id, route_source_value, dose_unit_source_value"
        )
        p_base_de = _sql_path(d_base / "cdm" / "drug_exposure.parquet")
        de1 = con.execute(
            f"SELECT {de_cols} FROM read_parquet('{p_base_de}') "
            f"WHERE drug_concept_id <> {DEFAULT_SCCS_EXPOSURE_DRUG} ORDER BY ALL"
        ).fetchall()
        de2 = con.execute(
            f"SELECT {de_cols} FROM read_parquet('{p_sccs_de}') "
            f"WHERE drug_concept_id <> {DEFAULT_SCCS_EXPOSURE_DRUG} ORDER BY ALL"
        ).fetchall()
        assert len(de1) > 0
        assert de1 == de2, "Non-SCCS cdm/drug_exposure rows differed under SCCS!"

        # 5. Exact invariance of all non-SCCS primary cdm/condition_occurrence rows
        #    (excluding secondary IP comorbidity carry-forward codes 32908 on new SCCS IP stays)
        co_cols = (
            "person_id, condition_concept_id, condition_start_date, condition_start_datetime, "
            "condition_end_date, condition_end_datetime, condition_type_concept_id, "
            "condition_status_concept_id, stop_reason, provider_id, condition_source_value, "
            "condition_source_concept_id, condition_status_source_value"
        )
        p_base_co = _sql_path(d_base / "cdm" / "condition_occurrence.parquet")
        co1 = con.execute(
            f"SELECT {co_cols} FROM read_parquet('{p_base_co}') "
            f"WHERE condition_concept_id <> {DEFAULT_SCCS_OUTCOME_CONCEPT} "
            "  AND COALESCE(condition_status_concept_id, 0) <> 32908 ORDER BY ALL"
        ).fetchall()
        co2 = con.execute(
            f"SELECT {co_cols} FROM read_parquet('{p_sccs_co}') "
            f"WHERE condition_concept_id <> {DEFAULT_SCCS_OUTCOME_CONCEPT} "
            "  AND COALESCE(condition_status_concept_id, 0) <> 32908 ORDER BY ALL"
        ).fetchall()
        assert len(co1) > 0
        assert co1 == co2, "Non-SCCS cdm/condition_occurrence rows differed under SCCS!"
    finally:
        con.close()


def test_dus_dgp_v2_substream_invariance_and_dqd_days_supply_cap(tmp_path: Path) -> None:
    """DUS preserves oracle_person, passes v5.4/v5.5 DQD, caps days_supply<=60, & emits dynamics."""
    pop = Population(n=1_500, calendar=("2016-01-01", "2024-12-31"))
    clin_none = ClinicalModel.general_population(
        background_cloud_size=50,
        drug_utilization=DrugUtilizationConfig.none(),
    )
    clin_real = ClinicalModel.general_population(
        background_cloud_size=50,
        drug_utilization=DrugUtilizationConfig.realistic(),
    )

    combos: tuple[tuple[SitePresetName, CdmVersion], ...] = (
        ("claims", "5.4"),
        ("claims", "5.5"),
        ("gp", "5.4"),
        ("gp", "5.5"),
    )
    for site_name, cdm_v in combos:
        site = SiteProfile.preset(site_name)
        d_none = tmp_path / f"{site_name}_{cdm_v}_none"
        d_real = tmp_path / f"{site_name}_{cdm_v}_real"

        osim.Simulation(
            population=pop,
            clinical=clin_none,
            site=site,
            cdm_version=cdm_v,
            dgp_version=3,
            seed=42,
        ).generate(d_none, oracle=True).close()
        osim.Simulation(
            population=pop,
            clinical=clin_real,
            site=site,
            cdm_version=cdm_v,
            dgp_version=3,
            seed=42,
        ).generate(d_real, oracle=True).close()

        # 1. Bit-for-bit oracle_person invariance
        assert pq.read_table(d_none / "oracle" / "oracle_person.parquet").equals(
            pq.read_table(d_real / "oracle" / "oracle_person.parquet")
        ), f"oracle_person differed for {site_name} CDM v{cdm_v}"

        # 2. Full DQD structural, FK, and temporal validation passes for both CDM v5.4 & v5.5
        report = validate_parquet(d_real, cdm_version=cdm_v)
        assert report.passed, (
            f"DQD validation failed for {site_name} CDM v{cdm_v}: {report.failed_checks()}"
        )

        # 3. Hard DQD plausibleAfterDeath days_supply <= 60 cap & DUS clinical dynamics
        con_real = load_parquet_into_duckdb(d_real, ":memory:", materialize=False)
        con_none = load_parquet_into_duckdb(d_none, ":memory:", materialize=False)
        try:
            ds_row = con_real.execute(
                """
                SELECT
                    MIN(days_supply),
                    MAX(days_supply),
                    LIST(DISTINCT days_supply ORDER BY days_supply)
                FROM main.drug_exposure
                """
            ).fetchone()
            assert ds_row is not None
            min_ds, max_ds, distinct_ds = int(ds_row[0]), int(ds_row[1]), set(ds_row[2])
            assert min_ds >= 1
            assert max_ds <= 60, f"days_supply exceeded DQD cap 60: max={max_ds}"
            assert {14, 30, 60}.issubset(distinct_ds), (
                f"Expected 14/30/60-day fills in {site_name} v{cdm_v}, got {sorted(distinct_ds)}"
            )

            # Baseline none() emits zero 14-day starter fills on chronic DUS ingredients
            chronic_14_sql = """
                SELECT COUNT(*)
                FROM main.drug_exposure de
                JOIN main.concept_ancestor ca
                  ON de.drug_concept_id = ca.descendant_concept_id
                WHERE ca.ancestor_concept_id IN (1503297, 1308216, 1545958)
                  AND de.days_supply = 14
            """
            none_14 = con_none.execute(chronic_14_sql).fetchone()
            real_14 = con_real.execute(chronic_14_sql).fetchone()
            assert none_14 is not None and int(none_14[0]) == 0
            assert real_14 is not None and int(real_14[0]) > 0

            # Dose titration (quantity == 2 * days_supply) for Metformin & Atorvastatin
            for ing_id, label in ((1_503_297, "Metformin"), (1_545_958, "Atorvastatin")):
                tit_sql = f"""
                    SELECT COUNT(*)
                    FROM main.drug_exposure de
                    JOIN main.concept_ancestor ca
                      ON de.drug_concept_id = ca.descendant_concept_id
                    WHERE ca.ancestor_concept_id = {ing_id}
                      AND de.quantity = 2 * de.days_supply
                """
                tit_real = con_real.execute(tit_sql).fetchone()
                tit_none = con_none.execute(tit_sql).fetchone()
                assert tit_real is not None and int(tit_real[0]) > 0, (
                    f"Missing titrated fills for {label} ({ing_id}) on {site_name} v{cdm_v}"
                )
                assert tit_none is not None and int(tit_none[0]) == 0

            # Overlapping stockpiled refills (next_start <= prev_end and deep stockpile >= 4d early)
            ov_sql = """
                WITH ordered AS (
                    SELECT
                        person_id,
                        drug_concept_id,
                        drug_exposure_start_date,
                        LAG(drug_exposure_end_date) OVER (
                            PARTITION BY person_id, drug_concept_id
                            ORDER BY drug_exposure_start_date, drug_exposure_id
                        ) AS prev_end
                    FROM main.drug_exposure
                )
                SELECT
                    SUM(CASE WHEN prev_end IS NOT NULL
                                  AND drug_exposure_start_date <= prev_end
                             THEN 1 ELSE 0 END) AS any_overlap,
                    SUM(CASE WHEN prev_end IS NOT NULL
                                  AND DATEDIFF('day', drug_exposure_start_date, prev_end) >= 4
                             THEN 1 ELSE 0 END) AS deep_stockpile
                FROM ordered
            """
            ov_real = con_real.execute(ov_sql).fetchone()
            ov_none = con_none.execute(ov_sql).fetchone()
            assert ov_real is not None and ov_none is not None
            assert int(ov_real[0]) > 0, "Expected overlapping stockpiled refills!"
            assert int(ov_real[1]) > 0, "Expected deep (>=4d early) stockpiled refills!"
            assert int(ov_real[1]) > int(ov_none[1])

            # Class switches in drug_exposure (via concept_ancestor):
            # ACEi (1308216) -> ARB (1367500) and Warfarin (1310149) -> DOAC (43013024)
            switch_sql = """
                WITH per_ing AS (
                    SELECT
                        de.person_id,
                        ca.ancestor_concept_id AS ing_id,
                        MIN(de.drug_exposure_start_date) AS first_start
                    FROM main.drug_exposure de
                    JOIN main.concept_ancestor ca
                      ON de.drug_concept_id = ca.descendant_concept_id
                    WHERE ca.ancestor_concept_id IN ({src}, {dst})
                    GROUP BY de.person_id, ca.ancestor_concept_id
                )
                SELECT COUNT(*)
                FROM per_ing a
                JOIN per_ing b
                  ON a.person_id = b.person_id
                 AND a.ing_id = {src}
                 AND b.ing_id = {dst}
                WHERE b.first_start > a.first_start
            """
            acei_arb_real = con_real.execute(
                switch_sql.format(src=1_308_216, dst=1_367_500)
            ).fetchone()
            acei_arb_none = con_none.execute(
                switch_sql.format(src=1_308_216, dst=1_367_500)
            ).fetchone()
            warf_doac_real = con_real.execute(
                switch_sql.format(src=1_310_149, dst=43_013_024)
            ).fetchone()
            warf_doac_none = con_none.execute(
                switch_sql.format(src=1_310_149, dst=43_013_024)
            ).fetchone()
            assert acei_arb_real is not None and acei_arb_none is not None
            assert warf_doac_real is not None and warf_doac_none is not None
            assert int(acei_arb_real[0]) > 0, f"Expected ACEi->ARB switches on {site_name} v{cdm_v}"
            assert int(acei_arb_real[0]) > int(acei_arb_none[0])
            assert int(warf_doac_real[0]) > 0, (
                f"Expected Warfarin->DOAC switches on {site_name} v{cdm_v}"
            )
            assert int(warf_doac_none[0]) == 0
        finally:
            con_real.close()
            con_none.close()


def test_sccs_all_modes_pass_dqd_v54_and_v55(tmp_path: Path) -> None:
    """Combined DUS + all SCCS modes + 50 NCs passes DQD 100% on both CDM v5.4 and v5.5."""
    sccs_all = (
        SccsScenarioConfig.clean(true_irr=2.5)
        .with_event_deferral()
        .with_contraindication()
        .with_event_dependent_observation()
    )
    clinical = ClinicalModel.general_population(
        negative_control_count=50,
        background_cloud_size=200,
        drug_utilization=DrugUtilizationConfig.realistic(),
        sccs=sccs_all,
    )
    pop = Population(n=400, calendar=("2016-01-01", "2024-12-31"))

    site_presets: tuple[SitePresetName, ...] = ("claims", "gp", "ehr", "linked")
    cdm_versions: tuple[CdmVersion, ...] = ("5.4", "5.5")
    for site_name in site_presets:
        for cdm_v in cdm_versions:
            out_dir = tmp_path / f"all_{site_name}_{cdm_v}"
            osim.Simulation(
                population=pop,
                clinical=clinical,
                site=SiteProfile.preset(site_name),
                cdm_version=cdm_v,
                dgp_version=3,
                seed=303,
            ).generate(out_dir, oracle=True).close()

            report = validate_parquet(out_dir, cdm_version=cdm_v)
            assert report.passed, (
                f"Combined M4a DQD failed on {site_name} CDM v{cdm_v}: {report.failed_checks()}"
            )

            con = duckdb.connect(":memory:")
            try:
                p_de = _sql_path(out_dir / "cdm" / "drug_exposure.parquet")
                max_ds = con.execute(
                    f"SELECT MAX(days_supply) FROM read_parquet('{p_de}')"
                ).fetchone()
                assert max_ds is not None and int(max_ds[0]) <= 60
            finally:
                con.close()


def test_sccs_forward_deferral_and_event_dependent_mortality_end_to_end(tmp_path: Path) -> None:
    """End-to-end stress test of SCCS deferral, contraindication, mortality, and seasonality."""
    pop = Population(n=4_000, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("linked")

    # 1. Forward event->exposure deferral: sharp pre-exposure dip in [-14, -1] vs [+1, +14]
    d_def = tmp_path / "sccs_deferral"
    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            negative_control_count=0,
            background_cloud_size=0,
            sccs=SccsScenarioConfig.clean(
                true_irr=1.0,
                exposure_annual_rate=0.70,
                baseline_outcome_annual_rate=0.08,
            ).with_event_deferral(days=14, rr=0.05),
        ),
        site=site,
        dgp_version=3,
        seed=401,
    ).generate(d_def, oracle=True).close()

    rep_def = validate_parquet(d_def)
    assert rep_def.passed, f"Deferral SCCS failed DQD: {rep_def.failed_checks()}"

    con = load_parquet_into_duckdb(d_def, ":memory:", materialize=False)
    try:
        # Every SCCS exposure date must be strictly valid (start<=end, inside obs_period, <=death)
        invalid_exp = con.execute(
            f"""
            SELECT COUNT(*)
            FROM main.drug_exposure de
            LEFT JOIN main.death d ON d.person_id = de.person_id
            WHERE de.drug_concept_id = {DEFAULT_SCCS_EXPOSURE_DRUG}
              AND (
                  de.drug_exposure_start_date > de.drug_exposure_end_date
                  OR de.days_supply IS NULL
                  OR de.days_supply < 1
                  OR de.days_supply > 60
                  OR (d.death_date IS NOT NULL AND de.drug_exposure_start_date > d.death_date)
                  OR NOT EXISTS (
                      SELECT 1 FROM main.observation_period op
                      WHERE op.person_id = de.person_id
                        AND de.drug_exposure_start_date BETWEEN op.observation_period_start_date
                                                             AND op.observation_period_end_date
                  )
              )
            """
        ).fetchone()
        assert invalid_exp is not None and int(invalid_exp[0]) == 0

        orc_def = con.execute(
            """
            SELECT
                SUM(CASE WHEN DATEDIFF('day', t.index_date, o.true_onset_date) BETWEEN -14 AND -1
                         THEN 1 ELSE 0 END) AS pre_14,
                SUM(CASE WHEN DATEDIFF('day', t.index_date, o.true_onset_date) BETWEEN 1 AND 14
                         THEN 1 ELSE 0 END) AS post_14
            FROM oracle.oracle_treatment t
            JOIN oracle.oracle_disease_onset o ON t.person_id = o.person_id
            WHERE t.pathway = 'sccs' AND o.pathway = 'sccs'
            """
        ).fetchone()
        cdm_def = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN DATEDIFF('day', de.drug_exposure_start_date, co.condition_start_date)
                              BETWEEN -14 AND -1 THEN 1 ELSE 0 END) AS pre_14,
                SUM(CASE WHEN DATEDIFF('day', de.drug_exposure_start_date, co.condition_start_date)
                              BETWEEN 1 AND 14 THEN 1 ELSE 0 END) AS post_14
            FROM main.drug_exposure de
            JOIN main.condition_occurrence co ON de.person_id = co.person_id
            WHERE de.drug_concept_id = {DEFAULT_SCCS_EXPOSURE_DRUG}
              AND co.condition_concept_id = {DEFAULT_SCCS_OUTCOME_CONCEPT}
            """
        ).fetchone()
        assert orc_def is not None and cdm_def is not None
        pre_orc, post_orc = int(orc_def[0]), int(orc_def[1])
        pre_cdm, post_cdm = int(cdm_def[0]), int(cdm_def[1])
        assert post_orc >= 40 and post_cdm >= 40
        assert pre_orc < 0.25 * post_orc, (
            f"Expected sharp oracle pre-exposure dip: pre={pre_orc}, post={post_orc}"
        )
        assert pre_cdm < 0.50 * post_cdm, (
            f"Expected sharp CDM pre-exposure dip: pre={pre_cdm}, post={post_cdm}"
        )
    finally:
        con.close()

    # 2. Strict contraindication (rr=0.0): ZERO SCCS exposures strictly after first SCCS outcome
    d_con = tmp_path / "sccs_contra"
    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            negative_control_count=0,
            background_cloud_size=0,
            sccs=SccsScenarioConfig.clean(
                true_irr=1.0,
                exposure_annual_rate=0.60,
                baseline_outcome_annual_rate=0.08,
            ).with_contraindication(rr=0.0),
        ),
        site=site,
        dgp_version=3,
        seed=402,
    ).generate(d_con, oracle=True).close()

    con = load_parquet_into_duckdb(d_con, ":memory:", materialize=False)
    try:
        orc_contra = con.execute(
            """
            WITH first_ev AS (
                SELECT person_id, MIN(true_onset_date) AS first_ev_date
                FROM oracle.oracle_disease_onset
                WHERE pathway = 'sccs'
                GROUP BY person_id
            )
            SELECT
                (SELECT COUNT(*) FROM first_ev) AS n_cases,
                (
                    SELECT COUNT(*)
                    FROM oracle.oracle_treatment t
                    JOIN first_ev f ON t.person_id = f.person_id
                    WHERE t.pathway = 'sccs' AND t.index_date > f.first_ev_date
                ) AS post_exposures
            """
        ).fetchone()
        cdm_contra = con.execute(
            f"""
            WITH first_ev AS (
                SELECT person_id, MIN(condition_start_date) AS first_ev_date
                FROM main.condition_occurrence
                WHERE condition_concept_id = {DEFAULT_SCCS_OUTCOME_CONCEPT}
                GROUP BY person_id
            )
            SELECT
                (SELECT COUNT(*) FROM first_ev) AS n_cases,
                (
                    SELECT COUNT(*)
                    FROM main.drug_exposure de
                    JOIN first_ev f ON de.person_id = f.person_id
                    WHERE de.drug_concept_id = {DEFAULT_SCCS_EXPOSURE_DRUG}
                      AND de.drug_exposure_start_date > f.first_ev_date
                ) AS post_exposures
            """
        ).fetchone()
        assert orc_contra is not None and cdm_contra is not None
        assert int(orc_contra[0]) >= 500 and int(cdm_contra[0]) >= 500
        assert int(orc_contra[1]) == 0, f"Oracle post-event exposures: {orc_contra[1]}"
        assert int(cdm_contra[1]) == 0, f"CDM post-event exposures: {cdm_contra[1]}"
    finally:
        con.close()

    # 3. Event-dependent observation: mortality_log_hr=4.0 vs 0.0 spikes 30-day post-event deaths
    mort_stats: dict[str, tuple[int, int, int, int]] = {}
    for label, log_hr in (("base", 0.0), ("spike", 4.0)):
        d_m = tmp_path / f"sccs_mort_{label}"
        osim.Simulation(
            population=pop,
            clinical=ClinicalModel.general_population(
                negative_control_count=0,
                background_cloud_size=0,
                sccs=SccsScenarioConfig.clean(
                    true_irr=1.5,
                    exposure_annual_rate=0.40,
                    baseline_outcome_annual_rate=0.06,
                ).with_event_dependent_observation(mortality_log_hr=log_hr, days=30),
            ),
            site=site,
            dgp_version=3,
            seed=403,
        ).generate(d_m, oracle=True).close()

        con = load_parquet_into_duckdb(d_m, ":memory:", materialize=False)
        try:
            orc_m = con.execute(
                """
                WITH first_ev AS (
                    SELECT person_id, MIN(true_onset_date) AS ev_date
                    FROM oracle.oracle_disease_onset
                    WHERE pathway = 'sccs'
                    GROUP BY person_id
                )
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN op.true_death_date IS NOT NULL
                                  AND DATEDIFF('day', f.ev_date, op.true_death_date)
                                      BETWEEN 0 AND 30
                             THEN 1 ELSE 0 END)
                FROM first_ev f
                JOIN oracle.oracle_person op ON f.person_id = op.person_id
                """
            ).fetchone()
            cdm_m = con.execute(
                f"""
                WITH first_ev AS (
                    SELECT person_id, MIN(condition_start_date) AS ev_date
                    FROM main.condition_occurrence
                    WHERE condition_concept_id = {DEFAULT_SCCS_OUTCOME_CONCEPT}
                    GROUP BY person_id
                )
                SELECT
                    COUNT(*),
                    SUM(CASE WHEN d.death_date IS NOT NULL
                                  AND DATEDIFF('day', f.ev_date, d.death_date) BETWEEN 0 AND 30
                             THEN 1 ELSE 0 END)
                FROM first_ev f
                LEFT JOIN main.death d ON f.person_id = d.person_id
                """
            ).fetchone()
            assert orc_m is not None and cdm_m is not None
            mort_stats[label] = (int(orc_m[0]), int(orc_m[1]), int(cdm_m[0]), int(cdm_m[1]))
        finally:
            con.close()

    n_o0, d_o0, n_c0, d_c0 = mort_stats["base"]
    n_o1, d_o1, n_c1, d_c1 = mort_stats["spike"]
    assert n_o0 >= 500 and n_o1 >= 500
    r_o0, r_o1 = d_o0 / n_o0, d_o1 / n_o1
    r_c0, r_c1 = d_c0 / n_c0, d_c1 / n_c1
    p_pool = (d_o0 + d_o1) / (n_o0 + n_o1)
    se_pool = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_o0 + 1.0 / n_o1))
    z_mort = (r_o1 - r_o0) / max(se_pool, 1e-9)
    assert r_o1 > 5.0 * max(r_o0, 1e-4) and z_mort > 8.0, (
        f"Expected strong 30d oracle mortality spike: base={d_o0}/{n_o0}, "
        f"spike={d_o1}/{n_o1}, z={z_mort:.2f}"
    )
    assert r_c1 > 5.0 * max(r_c0, 1e-4), (
        f"Expected strong 30d CDM mortality spike: base={d_c0}/{n_c0}, spike={d_c1}/{n_c1}"
    )

    # 4. Dual seasonality: winter (Dec/Jan/Feb) exceeds summer (Jun/Jul/Aug) by > 1.5x for both
    d_seas = tmp_path / "sccs_seasonality"
    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            negative_control_count=0,
            background_cloud_size=0,
            sccs=dataclasses.replace(
                SccsScenarioConfig.clean(
                    true_irr=1.0,
                    exposure_annual_rate=0.50,
                    baseline_outcome_annual_rate=0.05,
                    seasonality_amp_exposure=0.8,
                    seasonality_amp_outcome=0.8,
                ),
                seasonality_peak_day=15.0,
            ),
        ),
        site=site,
        dgp_version=3,
        seed=404,
    ).generate(d_seas, oracle=True).close()

    con = load_parquet_into_duckdb(d_seas, ":memory:", materialize=False)
    try:
        exp_seas = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN MONTH(drug_exposure_start_date) IN (12, 1, 2) THEN 1 ELSE 0 END),
                SUM(CASE WHEN MONTH(drug_exposure_start_date) IN (6, 7, 8) THEN 1 ELSE 0 END)
            FROM main.drug_exposure
            WHERE drug_concept_id = {DEFAULT_SCCS_EXPOSURE_DRUG}
            """
        ).fetchone()
        out_seas = con.execute(
            f"""
            SELECT
                SUM(CASE WHEN MONTH(condition_start_date) IN (12, 1, 2) THEN 1 ELSE 0 END),
                SUM(CASE WHEN MONTH(condition_start_date) IN (6, 7, 8) THEN 1 ELSE 0 END)
            FROM main.condition_occurrence
            WHERE condition_concept_id = {DEFAULT_SCCS_OUTCOME_CONCEPT}
            """
        ).fetchone()
        assert exp_seas is not None and out_seas is not None
        exp_winter, exp_summer = int(exp_seas[0]), int(exp_seas[1])
        out_winter, out_summer = int(out_seas[0]), int(out_seas[1])
        assert exp_summer > 100 and out_summer > 50
        assert exp_winter > 1.5 * exp_summer, (
            f"Expected winter SCCS exposures > 1.5x summer: "
            f"winter={exp_winter}, summer={exp_summer}"
        )
        assert out_winter > 1.5 * out_summer, (
            f"Expected winter SCCS outcomes > 1.5x summer: winter={out_winter}, summer={out_summer}"
        )
    finally:
        con.close()


def test_data_driven_negative_controls_50_tier0_and_custom_concepts(tmp_path: Path) -> None:
    """50 Tier-0 NCs are Standard Conditions disjoint from background_cloud; custom persists."""
    d_nc50 = tmp_path / "nc50"
    osim.Simulation(
        population=Population(n=800, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            negative_control_count=50,
            negative_control_rate_scale=2.0,
            background_cloud_size=1_200,
        ),
        site=SiteProfile.preset("gp"),
        dgp_version=3,
        seed=505,
    ).generate(d_nc50, oracle=True).close()

    meta_tbl = pq.read_table(d_nc50 / "oracle" / "oracle_metadata.parquet")
    nc_ids = json.loads(str(meta_tbl.column("negative_control_concepts_json").to_pylist()[0]))
    assert isinstance(nc_ids, list)
    assert len(nc_ids) == 50
    assert all(isinstance(cid, int) and cid > 0 for cid in nc_ids)
    assert len(set(nc_ids)) == 50

    con = load_parquet_into_duckdb(d_nc50, ":memory:", materialize=False)
    try:
        cid_csv = ", ".join(str(c) for c in nc_ids)
        std_cond_row = con.execute(
            f"""
            SELECT COUNT(*)
            FROM main.concept
            WHERE concept_id IN ({cid_csv})
              AND domain_id = 'Condition'
              AND standard_concept = 'S'
            """
        ).fetchone()
        assert std_cond_row is not None and int(std_cond_row[0]) == 50

        bg_rows = con.execute(
            """
            SELECT DISTINCT condition_concept_id
            FROM oracle.oracle_disease_onset
            WHERE pathway = 'background_cloud'
            """
        ).fetchall()
        bg_ids = {int(r[0]) for r in bg_rows}
        assert len(bg_ids) > 100
        assert set(nc_ids).isdisjoint(bg_ids), (
            f"Negative controls overlapped with background_cloud: {sorted(set(nc_ids) & bg_ids)}"
        )

        nc_emitted = con.execute(
            """
            SELECT COUNT(DISTINCT condition_concept_id)
            FROM oracle.oracle_disease_onset
            WHERE pathway = 'negative_control'
            """
        ).fetchone()
        assert nc_emitted is not None and int(nc_emitted[0]) == 50
    finally:
        con.close()

    rep_nc50 = validate_parquet(d_nc50)
    assert rep_nc50.passed, f"50-NC simulation failed DQD: {rep_nc50.failed_checks()}"

    # Custom negative_control_concepts persists exact ordered list in oracle_metadata.parquet
    custom_cids = (139099, 40568467, 374375)
    d_custom = tmp_path / "nc_custom"
    osim.Simulation(
        population=Population(n=400, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            negative_control_concepts=custom_cids,
            background_cloud_size=200,
        ),
        site=SiteProfile.preset("gp"),
        dgp_version=3,
        seed=506,
    ).generate(d_custom, oracle=True).close()

    custom_meta = pq.read_table(d_custom / "oracle" / "oracle_metadata.parquet")
    persisted = json.loads(str(custom_meta.column("negative_control_concepts_json").to_pylist()[0]))
    assert persisted == [139099, 40568467, 374375]

    con_c = load_parquet_into_duckdb(d_custom, ":memory:", materialize=False)
    try:
        emitted_custom = {
            int(r[0])
            for r in con_c.execute(
                """
                SELECT DISTINCT condition_concept_id
                FROM oracle.oracle_disease_onset
                WHERE pathway = 'negative_control'
                """
            ).fetchall()
        }
        assert len(emitted_custom) > 0
        assert emitted_custom.issubset(set(custom_cids))
    finally:
        con_c.close()

    rep_custom = validate_parquet(d_custom)
    assert rep_custom.passed, f"Custom-NC simulation failed DQD: {rep_custom.failed_checks()}"


def test_m4a_config_validation_and_json_toml_roundtrip(tmp_path: Path) -> None:
    """M4a validation guards reject invalid inputs and JSON/TOML configs round-trip identically."""
    # 1. DrugUtilizationConfig validation guards
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, acei_to_arb_switch_prob=-0.05)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, warfarin_to_doac_switch_prob=1.2)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, metformin_titration_prob=math.nan)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, statin_titration_prob=1.5)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, stockpiling_prob=-0.1)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, gap_noise_scale=0.05)
    with pytest.raises(SpecificationError):
        DrugUtilizationConfig(enabled=True, gap_noise_scale=5.5)

    # 2. SccsScenarioConfig validation guards (including DQD days_supply <= 60 cap)
    with pytest.raises(SpecificationError, match="DQD safe"):
        SccsScenarioConfig(enabled=True, exposure_duration_days=90)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, exposure_duration_days=0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, exposure_duration_days=True)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, true_irr=0.01)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, true_irr=55.0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, exposure_annual_rate=-0.1)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, baseline_outcome_annual_rate=2.5)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, exposure_min_gap_days=400)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, risk_window_start_days=14, risk_window_end_days=7)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, refractory_days=120)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, seasonality_amp_exposure=3.0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, seasonality_amp_outcome=-3.0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, event_exposure_deferral_days=200)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, event_exposure_deferral_rr=6.0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, post_event_contraindication_rr=-0.1)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, post_event_mortality_log_hr=9.0)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, post_event_mortality_days=400)
    with pytest.raises(SpecificationError):
        SccsScenarioConfig(enabled=True, outcome_concept_id=0)

    # 3. Negative-control validation guards
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_count=61)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_count=-1)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_count=True)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_concepts=tuple(range(1, 62)))
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_concepts=(139099, 139099))
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_concepts=(139099, 0))
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_rate_scale=0.05)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(negative_control_rate_scale=11.0)

    # 4. Full M4a JSON + TOML round-trip (DUS + SCCS + 40 NCs + rate scale)
    sccs_cfg = dataclasses.replace(
        SccsScenarioConfig.clean(
            true_irr=2.25,
            exposure_annual_rate=0.45,
            baseline_outcome_annual_rate=0.004,
            risk_window_days=(1, 21),
            seasonality_amp_exposure=0.5,
            seasonality_amp_outcome=0.4,
        )
        .with_event_deferral(days=14, rr=0.10)
        .with_contraindication(rr=0.20)
        .with_event_dependent_observation(mortality_log_hr=2.5, days=30),
        seasonality_peak_day=20.0,
    )
    sim = osim.Simulation(
        population=Population(n=250, calendar=("2017-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            negative_control_count=40,
            negative_control_rate_scale=1.75,
            background_cloud_size=300,
            drug_utilization=DrugUtilizationConfig.realistic(),
            sccs=sccs_cfg,
        ),
        site=SiteProfile.preset("claims"),
        cdm_version="5.5",
        dgp_version=3,
        seed=909,
    )

    json_path = sim.to_config(tmp_path / "m4a_study.json")
    toml_path = sim.to_config(tmp_path / "m4a_study.toml")
    from_json = osim.Simulation.from_config(json_path)
    from_toml = osim.Simulation.from_config(toml_path)

    for reloaded in (from_json, from_toml):
        assert reloaded.fingerprint() == sim.fingerprint()
        assert reloaded.bio_spec_sha256() == sim.bio_spec_sha256()
        assert reloaded.clinical.drug_utilization == sim.clinical.drug_utilization
        assert reloaded.clinical.sccs == sim.clinical.sccs
        assert reloaded.clinical.negative_control_count == 40
        assert reloaded.clinical.negative_control_rate_scale == 1.75
        assert reloaded.clinical.negative_control_concepts is None

    # 5. Also round-trip explicit custom negative_control_concepts through JSON & TOML
    sim_custom = osim.Simulation(
        population=Population(n=100, calendar=("2018-01-01", "2023-12-31")),
        clinical=ClinicalModel.general_population(
            negative_control_concepts=(139099, 40568467, 374375),
            negative_control_rate_scale=2.5,
            background_cloud_size=100,
            drug_utilization=DrugUtilizationConfig.realistic(),
            sccs=SccsScenarioConfig.clean(true_irr=1.8),
        ),
        site=SiteProfile.preset("gp"),
        dgp_version=3,
        seed=910,
    )
    c_json = osim.Simulation.from_config(sim_custom.to_config(tmp_path / "m4a_custom.json"))
    c_toml = osim.Simulation.from_config(sim_custom.to_config(tmp_path / "m4a_custom.toml"))
    for reloaded in (c_json, c_toml):
        assert reloaded.fingerprint() == sim_custom.fingerprint()
        assert reloaded.bio_spec_sha256() == sim_custom.bio_spec_sha256()
        assert reloaded.clinical.negative_control_concepts == (139099, 40568467, 374375)
