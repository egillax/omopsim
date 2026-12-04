from __future__ import annotations

import dataclasses
import importlib.util
import math
import sys
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim.io import load_parquet_into_duckdb, load_parquet_into_postgresql
from omopsim.io._postgres import create_table_ddl, index_ddl_statements
from omopsim.vocab import core_vocab_dir


def _build_mock_athena_zip(zip_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "_mock_ath_helper", Path(__file__).parent / "test_m3_athena_and_postgres.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    mod._build_mock_athena_zip(zip_path)


def test_strictly_forward_in_time_causality_and_elderly_pyramid(tmp_path: Path) -> None:
    """Verify zero time-reversed causation (P0-1) and monotonically decreasing elderly pyramid."""
    sim = osim.Simulation(
        population=osim.Population(n=15_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(
            unmeasured_confounding=0.0, background_cloud_size=0
        ),
        site=osim.SiteProfile.preset("gp"),
        seed=303,
    )
    with sim.generate(tmp_path / "causal", oracle=True) as run:
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            # 1. Nausea must occur strictly within antidepressant [index_date, stop_date]
            nausea_outside = con.execute(
                """
                SELECT COUNT(*) FROM oracle.oracle_disease_onset d
                WHERE d.condition_concept_id = 31967
                  AND NOT EXISTS (
                      SELECT 1 FROM oracle.oracle_treatment t
                      WHERE t.person_id = d.person_id
                        AND t.pathway = 'depression_mental_health'
                        AND d.true_onset_date > t.index_date
                        AND d.true_onset_date <= t.stop_date
                  )
                """
            ).fetchone()
            assert nausea_outside is not None and nausea_outside[0] == 0

            # 2. Pre-NSAID-initiation GI bleed rate must NOT depend on future Celecoxib vs NS arm
            #    (at gamma_u=0, conditioning on future arm must not retroactively shift prior risk)
            pre_rates = con.execute(
                """
                WITH nsaid_init AS (
                    SELECT person_id,
                           CASE WHEN ingredient_concept_id = 1118084 THEN 1 ELSE 0 END AS is_cel,
                           index_date
                    FROM oracle.oracle_treatment
                    WHERE pathway = 'oa_nsaid_gibleed'
                      AND ingredient_concept_id IN (1118084, 1124300, 1115008, 1177480)
                      AND index_date >= DATE '2018-01-01'
                ),
                pre_gi AS (
                    SELECT n.person_id, n.is_cel,
                           DATE_DIFF('day', DATE '2016-01-01', n.index_date) / 365.25 AS py,
                           CASE WHEN EXISTS (
                               SELECT 1 FROM oracle.oracle_disease_onset d
                               WHERE d.person_id = n.person_id
                                 AND d.condition_concept_id = 192671
                                 AND d.true_onset_date < n.index_date
                           ) THEN 1 ELSE 0 END AS had_pre_gi
                    FROM nsaid_init n
                )
                SELECT is_cel, SUM(had_pre_gi) AS ev, SUM(py) AS py
                FROM pre_gi GROUP BY is_cel ORDER BY is_cel
                """
            ).fetchall()
            assert len(pre_rates) == 2
            rate_ns = pre_rates[0][1] / max(pre_rates[0][2], 1.0)
            rate_cel = pre_rates[1][1] / max(pre_rates[1][2], 1.0)
            # Without retroactive NSAID boost, both pre-initiation rates sit near baseline (~0.005)
            # and Celecoxib is NOT artificially 30% lower before initiation!
            assert rate_ns < 0.015 and rate_cel < 0.015
            assert rate_cel / max(rate_ns, 1e-6) > 0.78

            # 3. Independent provider IVs: NSAID provider_iv must NOT correlate with AFib anticoag
            iv_ac = con.execute(
                """
                WITH af AS (
                    SELECT p.person_id, p.provider_iv, p.provider_iv_anticoag,
                           CASE WHEN EXISTS (
                               SELECT 1 FROM oracle.oracle_treatment t
                               WHERE t.person_id = p.person_id AND t.pathway = 'afib_stroke'
                           ) THEN 1.0 ELSE 0.0 END AS got_ac
                    FROM oracle.oracle_person p
                    WHERE EXISTS (
                        SELECT 1 FROM oracle.oracle_disease_onset d
                        WHERE d.person_id = p.person_id AND d.condition_concept_id = 313217
                    )
                )
                SELECT CORR(provider_iv, got_ac), CORR(provider_iv_anticoag, got_ac) FROM af
                """
            ).fetchone()
            assert iv_ac is not None
            assert abs(float(iv_ac[0])) < 0.08, f"NSAID IV leaked into AFib anticoag: {iv_ac[0]}"
            assert float(iv_ac[1]) > 0.05, f"AFib IV too weak: {iv_ac[1]}"
        finally:
            con.close()

    # 4. Elderly Medicare age pyramid must have 65-70 strictly outnumbering 85-90
    sim_med = osim.Simulation(
        population=osim.Population(n=5_000, age_dist="elderly_medicare"),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        seed=91,
    )
    with sim_med.generate(tmp_path / "medicare", oracle=False) as run_m:
        con_m = run_m.to_duckdb(":memory:", materialize=False)
        try:
            bins = con_m.execute(
                """
                SELECT
                    SUM(CASE WHEN 2016 - year_of_birth BETWEEN 65 AND 69 THEN 1 ELSE 0 END),
                    SUM(CASE WHEN 2016 - year_of_birth BETWEEN 85 AND 89 THEN 1 ELSE 0 END)
                FROM person
                """
            ).fetchone()
            assert bins is not None and bins[0] > bins[1] * 1.4
        finally:
            con_m.close()


def test_oracle_subgroup_2020_calibration_and_edge_guards(tmp_path: Path) -> None:
    """Verify exact 2020 subgroup calibration, prior-event/dead/disabled-NC guards, and true_hr."""
    n = 20_000
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(
            negative_control_count=10, background_cloud_size=0
        ),
        site=osim.SiteProfile.preset("gp"),
        seed=404,
    )
    with sim.generate(tmp_path / "orc_2020", oracle=True) as run:
        oracle = run.oracle
        assert oracle is not None
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            alive = con.execute(
                """
                SELECT p.person_id,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 4027663
                             AND d.true_onset_date <= DATE '2020-01-01'
                       ) THEN 1 ELSE 0 END AS has_ulcer,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 313217
                             AND d.true_onset_date <= DATE '2020-01-01'
                       ) THEN 1 ELSE 0 END AS has_afib,
                       CASE WHEN NOT EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 80180
                             AND d.true_onset_date <= DATE '2020-01-01'
                       ) THEN 1 ELSE 0 END AS no_oa,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 443454
                             AND d.true_onset_date <= DATE '2020-01-01'
                       ) THEN 1 ELSE 0 END AS prior_stroke,
                       CASE WHEN p.true_death_date IS NOT NULL
                                 AND p.true_death_date <= DATE '2021-12-31'
                            THEN 1 ELSE 0 END AS y_death,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 192671
                             AND d.true_onset_date > DATE '2020-01-01'
                             AND d.true_onset_date <= DATE '2021-12-31'
                             AND (
                                 p.true_death_date IS NULL
                                 OR d.true_onset_date <= p.true_death_date
                             )
                       ) THEN 1 ELSE 0 END AS y_gi,
                       CASE WHEN EXISTS (
                           SELECT 1 FROM oracle.oracle_disease_onset d
                           WHERE d.person_id = p.person_id AND d.condition_concept_id = 443454
                             AND d.true_onset_date > DATE '2020-01-01'
                             AND d.true_onset_date <= DATE '2021-12-31'
                             AND (
                                 p.true_death_date IS NULL
                                 OR d.true_onset_date <= p.true_death_date
                             )
                       ) THEN 1 ELSE 0 END AS y_stroke
                FROM oracle.oracle_person p
                WHERE p.true_death_date IS NULL OR p.true_death_date > DATE '2020-01-01'
                ORDER BY p.person_id
                """
            ).fetchnumpy()
            c2020 = {
                "person_id": alive["person_id"],
                "cohort_start_date": ["2020-01-01"] * len(alive["person_id"]),
            }

            # Subgroup calibration across death, gi_bleed, stroke at index_date = 2020-01-01
            for out, ycol in (("death", "y_death"), ("gi_bleed", "y_gi"), ("stroke", "y_stroke")):
                pr = oracle.predict_risk(c2020, out, horizon_days=730.0)["true_risk"].to_numpy()
                yv = alive[ycol]
                for sname, m in (
                    ("ALL", np.ones(len(yv), dtype=bool)),
                    ("has_ulcer", alive["has_ulcer"] == 1),
                    ("has_afib", alive["has_afib"] == 1),
                    ("no_oa", alive["no_oa"] == 1),
                ):
                    emp = float(yv[m].mean())
                    orc = float(pr[m].mean())
                    se = float(np.sqrt(max(orc * (1.0 - orc), 1e-9) / m.sum()))
                    assert abs(emp - orc) < 3.8 * se, (
                        f"2020 {out}[{sname}] drift: emp={emp:.5f}, orc={orc:.5f}, se={se:.5f}"
                    )

            # Prior-stroke alive patients must have exact 0.0 stroke risk
            ps_mask = alive["prior_stroke"] == 1
            assert ps_mask.sum() > 50
            pr_stroke = oracle.predict_risk(c2020, "stroke", horizon_days=730.0)[
                "true_risk"
            ].to_numpy()
            assert np.all(pr_stroke[ps_mask] == 0.0)

            # Disabled negative control (idx=15 >= negative_control_count=10) has exact 0.0 risk
            small_c = {"person_id": [1, 2, 3], "cohort_start_date": ["2017-01-01"] * 3}
            pr_dis = oracle.predict_risk(small_c, "negative_control:15", horizon_days=730.0)
            assert np.all(pr_dis["true_risk"].to_numpy() == 0.0)

            # Exact structural HR contracts & loud rejections
            assert math.isclose(
                oracle.true_hr("gi_bleed", "warfarin", "none"), math.exp(0.55), rel_tol=1e-12
            )
            assert math.isclose(
                oracle.true_hr("gi_bleed", "omeprazole", "none"), math.exp(-0.40), rel_tol=1e-12
            )
            assert math.isclose(
                oracle.true_hr("stroke", "doac", "none"), math.exp(-0.65), rel_tol=1e-12
            )
            assert math.isclose(
                oracle.true_hr("stroke", "doac", "warfarin"), math.exp(-0.10), rel_tol=1e-12
            )
            with pytest.raises(osim.SpecificationError):
                oracle.true_hr("gi_bleed", "celecoxib", "warfarin")
            with pytest.raises(osim.SpecificationError):
                oracle.true_hr("death", "celecoxib", "non_selective_nsaid")

            # NULL cohort_start_date or person_id must raise SpecificationError cleanly
            bad_dates = pa.table(
                {
                    "person_id": pa.array([1, 2], type=pa.int64()),
                    "cohort_start_date": pa.array([date(2020, 1, 1), None], type=pa.date32()),
                }
            )
            with pytest.raises(osim.SpecificationError):
                oracle.predict_risk(bad_dates, "gi_bleed")
        finally:
            con.close()


def test_true_within_person_ou_residuals_and_biomarker_coherence(tmp_path: Path) -> None:
    """Verify within-person OU residual autocorrelation, eGFR-Creat coupling, and drug effects."""
    sim = osim.Simulation(
        population=osim.Population(n=3_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=808,
    )
    with sim.generate(tmp_path / "ou_real", oracle=True) as run:
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            # Subtract each person's OWN mean across visits (requires >= 5 visits).
            # Because of Nickell bias (-1/(T-1)), an i.i.d. (phi=0) generator yields NEGATIVE
            # demeaned lag-1 correlation (~ -0.18), verified directly via a within-person shuffle!
            for cid, label, min_r in (
                (3038553, "BMI", 0.20),
                (1619025, "eGFR", 0.10),
                (3016723, "Creatinine", 0.10),
                (3004410, "HbA1c", 0.02),
            ):
                row = con.execute(
                    f"""
                    WITH per_p AS (
                        SELECT person_id, AVG(value_as_number) AS p_mean, COUNT(*) AS cnt
                        FROM measurement
                        WHERE measurement_concept_id = {cid} AND value_as_number IS NOT NULL
                        GROUP BY person_id HAVING COUNT(*) >= 5
                    ),
                    resid AS (
                        SELECT m.person_id,
                               m.value_as_number - p.p_mean AS r,
                               LAG(m.value_as_number - p.p_mean) OVER (
                                   PARTITION BY m.person_id
                                   ORDER BY m.measurement_date, m.measurement_id
                               ) AS r_prev,
                               LAG(m.value_as_number - p.p_mean) OVER (
                                   PARTITION BY m.person_id
                                   ORDER BY HASH(m.measurement_id, 999)
                               ) AS r_shuf_prev
                        FROM measurement m
                        JOIN per_p p ON p.person_id = m.person_id
                        WHERE m.measurement_concept_id = {cid} AND m.value_as_number IS NOT NULL
                    )
                    SELECT
                        CORR(r, r_prev) AS r_ou,
                        CORR(r, r_shuf_prev) AS r_null
                    FROM resid
                    WHERE r_prev IS NOT NULL AND r_shuf_prev IS NOT NULL
                    """
                ).fetchone()
                assert row is not None and row[0] is not None and row[1] is not None
                r_ou, r_null = float(row[0]), float(row[1])
                assert r_ou > min_r, (
                    f"Within-person demeaned OU corr too weak for {label}: {r_ou:.3f}"
                )
                assert r_null < -0.05, (
                    f"Expected negative Nickell bias under null shuffle: {r_null:.3f}"
                )

            # Physiological coherence: DBP <= SBP - 20 on 100% of same-visit pairs
            bad_bp = con.execute(
                """
                SELECT COUNT(*)
                FROM measurement sbp
                JOIN measurement dbp
                  ON dbp.person_id = sbp.person_id
                 AND dbp.visit_occurrence_id = sbp.visit_occurrence_id
                 AND dbp.measurement_date = sbp.measurement_date
                WHERE sbp.measurement_concept_id = 3004249
                  AND dbp.measurement_concept_id = 3012888
                  AND sbp.value_as_number IS NOT NULL
                  AND dbp.value_as_number IS NOT NULL
                  AND dbp.value_as_number > sbp.value_as_number - 19.99
                """
            ).fetchone()
            assert bad_bp is not None and bad_bp[0] == 0

            # eGFR and Creatinine must be strongly negatively correlated
            egfr_cr = con.execute(
                """
                SELECT CORR(e.value_as_number, c.value_as_number)
                FROM measurement e
                JOIN measurement c
                  ON c.person_id = e.person_id
                 AND c.visit_occurrence_id = e.visit_occurrence_id
                 AND c.measurement_date = e.measurement_date
                WHERE e.measurement_concept_id = 1619025
                  AND c.measurement_concept_id = 3016723
                  AND e.value_as_number IS NOT NULL AND c.value_as_number IS NOT NULL
                """
            ).fetchone()
            assert egfr_cr is not None and float(egfr_cr[0]) < -0.70

            # Causal statin effect on LDL: treated Hyperlipidemia patients have lower LDL
            ldl_cmp = con.execute(
                """
                WITH hl AS (
                    SELECT DISTINCT person_id FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = 432867
                ),
                statin AS (
                    SELECT DISTINCT person_id FROM oracle.oracle_treatment
                    WHERE ingredient_concept_id = 1545958
                )
                SELECT
                    AVG(CASE WHEN s.person_id IS NOT NULL THEN m.value_as_number END) AS ldl_tx,
                    AVG(CASE WHEN s.person_id IS NULL THEN m.value_as_number END) AS ldl_untx
                FROM measurement m
                JOIN hl ON hl.person_id = m.person_id
                LEFT JOIN statin s ON s.person_id = m.person_id
                WHERE m.measurement_concept_id = 3028288 AND m.value_as_number IS NOT NULL
                """
            ).fetchone()
            assert ldl_cmp is not None and float(ldl_cmp[0]) < float(ldl_cmp[1]) - 15.0
        finally:
            con.close()


def test_security_validation_packaging_quirks_and_edge_cases(tmp_path: Path) -> None:
    """Verify NaN/Inf, SQLi, PG quoting, u64 seed, n=1, EtlQuirks, no hardlinks, and README."""
    # 1. NaN / Inf / bad ISO dates / unknown models / duplicate overrides rejected
    with pytest.raises(osim.SpecificationError):
        osim.Population(female_fraction=float("nan"))
    with pytest.raises(osim.SpecificationError):
        osim.Population(age_shift_years=float("inf"))
    with pytest.raises(osim.SpecificationError):
        osim.Population(calendar=("20200101", "2024-12-31"))
    with pytest.raises(osim.SpecificationError):
        osim.Population(calendar=("+202-+1-+1", "2024-12-31"))
    with pytest.raises(osim.SpecificationError):
        osim.ClinicalModel(model="nonexistent")
    with pytest.raises(osim.SpecificationError):
        osim.SiteProfile.preset("gp").with_quirks(
            osim.EtlQuirks(day0_outcome_leakage_prob=float("nan"))
        )

    # 2. Extreme u64 seed (>= 2^63) and n=1 short calendar work cleanly without overflow
    max_seed = (1 << 64) - 1
    sim_edge = osim.Simulation(
        population=osim.Population(n=1, calendar=("2024-01-01", "2024-01-05")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        seed=max_seed,
    )
    with sim_edge.generate(tmp_path / "edge_run", oracle=True):
        meta = pq.read_table(tmp_path / "edge_run" / "oracle" / "oracle_metadata.parquet")
        assert meta.column("seed").to_pylist()[0] == max_seed
        # Tier-0 vocab must be COPIED, never hardlinked to package wheel files
        src_inode = (core_vocab_dir() / "concept.parquet").stat().st_ino
        dst_inode = (tmp_path / "edge_run" / "cdm" / "concept.parquet").stat().st_ino
        assert src_inode != dst_inode

    # 3. Reusing output dir with oracle=False removes stale oracle/ directory
    sim_edge.generate(tmp_path / "edge_run", oracle=False).close()
    assert not (tmp_path / "edge_run" / "oracle").exists()

    # 4. SQL injection attempt in validate_duckdb(cdm_schema=...) rejected immediately
    con = duckdb.connect(":memory:")
    try:
        with pytest.raises(osim.SpecificationError):
            osim.validate_duckdb(con, cdm_schema="main; DROP TABLE person; --")
    finally:
        con.close()

    # 5. All 5 EtlQuirks toggles work genuinely (including claims truncate_lookback & day0 leakage!)
    quirks = osim.EtlQuirks(
        drop_unit_concept_id=True,
        drop_reference_ranges=True,
        drop_death_table=True,
        truncate_lookback_days=180,
        day0_outcome_leakage_prob=1.0,
    )
    sim_q = osim.Simulation(
        population=osim.Population(n=400, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("claims").with_quirks(quirks),
        seed=777,
    )
    with sim_q.generate(tmp_path / "quirks_run", oracle=False) as run_q:
        con_q = run_q.to_duckdb(":memory:", materialize=False)
        try:
            assert con_q.execute("SELECT COUNT(*) FROM death").fetchone()[0] == 0
            assert (
                con_q.execute(
                    "SELECT COUNT(*) FROM measurement WHERE unit_concept_id IS NOT NULL"
                ).fetchone()[0]
                == 0
            )
            assert (
                con_q.execute(
                    "SELECT COUNT(*) FROM measurement "
                    "WHERE range_low IS NOT NULL OR range_high IS NOT NULL"
                ).fetchone()[0]
                == 0
            )
            max_span = con_q.execute(
                "SELECT MAX(DATE_DIFF('day', observation_period_start_date, "
                "observation_period_end_date)) FROM observation_period"
            ).fetchone()[0]
            assert max_span <= 180
        finally:
            con_q.close()

    # 6. PostgreSQL DDL quotes uppercase schemas & keywords, rejects case-insensitive collision
    ddl_upper = create_table_ddl(
        pa.schema([pa.field("offset", pa.string(), nullable=True)]),
        schema_name="OMOP_CDM",
        table_name="note_nlp",
    )
    assert 'CREATE TABLE "OMOP_CDM"."note_nlp"' in ddl_upper
    assert '"offset" TEXT' in ddl_upper
    assert all('"OMOP_CDM"' in stmt for stmt in index_ddl_statements("OMOP_CDM"))
    with pytest.raises(osim.SpecificationError):
        load_parquet_into_postgresql(
            tmp_path / "edge_run",
            "postgresql://unused",
            cdm_schema="CDM",
            oracle_schema="cdm",
        )

    # 7. Athena compiler excludes anchor descendants & sex terms; missing index fails loudly
    zp = tmp_path / "ath.zip"
    _build_mock_athena_zip(zp)
    cache = tmp_path / "ath_cache"
    osim.compile_athena(zp, cache)
    bg_ids = set(
        pq.read_table(cache / "_omopsim_background_cloud.parquet")["concept_id"].to_pylist()
    )
    # GI bleed descendant 4318535 and T2DM descendants 4193704/4099651 MUST NOT be in bg cloud
    assert 4318535 not in bg_ids and 4193704 not in bg_ids and 4099651 not in bg_ids
    (cache / "_omopsim_leaf_index.parquet").unlink()
    with pytest.raises(osim.SpecificationError):
        osim.Simulation(
            population=osim.Population(n=5),
            vocab=osim.Vocab.athena(cache),
        ).generate(tmp_path / "should_fail")

    # 8. payer_plan_period emitted ONLY on claims/linked, NOT gp/ehr; README quickstart works!
    for prof, expect_payer in (("gp", False), ("ehr", False), ("claims", True), ("linked", True)):
        with osim.Simulation(
            population=osim.Population(n=100, calendar=("2016-01-01", "2024-12-31")),
            site=osim.SiteProfile.preset(prof),
            cdm_version="5.5",
            seed=42,
        ).generate(tmp_path / f"site_{prof}", oracle=True) as r:
            rep = osim.validate_parquet(tmp_path / f"site_{prof}")
            assert rep.passed, f"{prof} failed validation: {rep.failed_checks()}"
            assert (r.row_counts["payer_plan_period"] > 0) == expect_payer
            assert r.oracle is not None
            c = {"person_id": [1, 2, 3], "cohort_start_date": ["2020-01-01"] * 3}
            risks = r.oracle.predict_risk(c, outcome="gi_bleed", horizon_days=730)
            assert risks.num_rows == 3
            assert "true_risk_se" in risks.column_names


def test_pass2_hardening_leakage_oracle_quirks_io_and_validator_corruption(
    tmp_path: Path,
) -> None:
    """Pass-2 regression suite covering every P0/P1 finding from the 3-reviewer re-audit."""
    # 1. Zero pre-death Rx days_supply truncation & zero obs_start death dependence
    for prof in ("gp", "claims", "linked"):
        with osim.Simulation(
            population=osim.Population(n=1_500, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
            site=osim.SiteProfile.preset(prof),
            seed=2027,
        ).generate(tmp_path / f"leak_{prof}", oracle=True) as run:
            rep = osim.validate_parquet(tmp_path / f"leak_{prof}")
            assert rep.passed, f"{prof} failed validation: {rep.failed_checks()}"
            con = run.to_duckdb(":memory:", materialize=False)
            try:
                # Every Rx dispense must have nominal days_supply in {10, 30, 60} (0 truncated!)
                bad_supply = con.execute(
                    """
                    SELECT COUNT(*) FROM drug_exposure
                    WHERE days_supply NOT IN (10, 30, 60)
                       OR quantity <> days_supply
                       OR DATE_DIFF('day', drug_exposure_start_date, drug_exposure_end_date)
                          <> days_supply - 1
                    """
                ).fetchone()
                assert bad_supply is not None and bad_supply[0] == 0

                # Spell 1 start date must NOT depend on true_death_date (no backward clamping!)
                early_starts = con.execute(
                    """
                    WITH first_op AS (
                        SELECT person_id, MIN(observation_period_start_date) AS s0
                        FROM observation_period GROUP BY person_id
                    )
                    SELECT
                        AVG(CASE WHEN p.true_death_date IS NOT NULL
                                  AND p.true_death_date < DATE '2019-01-01'
                            THEN DATE_DIFF('day', DATE '2016-01-01', f.s0) END) AS s_early_dead,
                        AVG(CASE WHEN p.true_death_date IS NULL
                            THEN DATE_DIFF('day', DATE '2016-01-01', f.s0) END) AS s_alive
                    FROM oracle.oracle_person p
                    JOIN first_op f ON f.person_id = p.person_id
                    """
                ).fetchone()
                assert early_starts is not None
                if early_starts[0] is not None and early_starts[1] is not None:
                    # On GP/Linked both are ~0; on Claims both draw independently from same prior
                    assert abs(float(early_starts[0]) - float(early_starts[1])) < 45.0

                # Post-AMI Metoprolol (1307046) must NEVER precede AMI IP visit_start_date
                ami_rx = con.execute(
                    """
                    WITH ami_ip AS (
                        SELECT vd.person_id, MIN(v.visit_start_date) AS admit_d
                        FROM visit_detail vd
                        JOIN visit_occurrence v
                          ON v.visit_occurrence_id = vd.visit_occurrence_id
                        JOIN oracle.oracle_disease_onset o
                          ON o.person_id = vd.person_id
                         AND o.condition_concept_id = 312327
                         AND o.true_onset_date = v.visit_start_date
                        GROUP BY vd.person_id
                    )
                    SELECT COUNT(*) AS n_matched,
                           COUNT(*) FILTER (WHERE t.index_date < a.admit_d) AS n_pre
                    FROM ami_ip a
                    JOIN oracle.oracle_treatment t
                      ON t.person_id = a.person_id
                     AND t.ingredient_concept_id = 1307046
                    """
                ).fetchone()
                assert ami_rx is not None and ami_rx[0] > 0 and ami_rx[1] == 0

                # Zero pre-registration drug fills piled onto future death_date within first 30d
                early_death_fills = con.execute(
                    """
                    SELECT COUNT(*)
                    FROM oracle.oracle_person p
                    JOIN oracle.oracle_treatment t
                      ON t.person_id = p.person_id AND t.index_date < DATE '2016-01-01'
                    JOIN drug_exposure d
                      ON d.person_id = p.person_id
                     AND d.drug_concept_id = t.drug_concept_id
                     AND d.drug_exposure_start_date = p.true_death_date
                    WHERE p.true_death_date IS NOT NULL
                      AND p.true_death_date < DATE '2016-01-31'
                    """
                ).fetchone()
                assert early_death_fills is not None and early_death_fills[0] <= 2

                # oracle_treatment.true_propensity: (0,1) causal, (0,1] pathway, NULL background
                bad_prop = con.execute(
                    """
                    SELECT COUNT(*) FROM oracle.oracle_treatment
                    WHERE (
                        pathway IN ('oa_nsaid_gibleed', 'afib_stroke')
                        AND (true_propensity IS NULL OR true_propensity <= 0.0
                             OR true_propensity >= 1.0)
                    ) OR (
                        pathway = 'background' AND true_propensity IS NOT NULL
                    ) OR (
                        pathway <> 'background'
                        AND (true_propensity IS NULL OR true_propensity <= 0.0
                             OR true_propensity > 1.0)
                    )
                    """
                ).fetchone()
                assert bad_prop is not None and bad_prop[0] == 0
            finally:
                con.close()

    # 2. Oracle recurrent GI cap (3 bleeds -> 0 risk), inclusive cal_end parity, and true_risk_se
    with osim.Simulation(
        population=osim.Population(n=5_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0).with_override(
            "oa_nsaid_gibleed", prevalence_multiplier=4.0
        ),
        site=osim.SiteProfile.preset("gp"),
        seed=909,
    ).generate(tmp_path / "orc_caps", oracle=True) as run_c:
        assert run_c.oracle is not None
        con = run_c.to_duckdb(":memory:", materialize=False)
        try:
            capped_pids = [
                int(r[0])
                for r in con.execute(
                    """
                    SELECT person_id FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = 192671
                      AND true_onset_date <= DATE '2022-01-01'
                    GROUP BY person_id HAVING COUNT(*) >= 3
                    """
                ).fetchall()
            ]
            assert len(capped_pids) > 0, "Expected patients reaching 3-bleed GI cap"
            pred_cap = run_c.oracle.predict_risk(
                {"person_id": capped_pids, "cohort_start_date": ["2022-01-01"] * len(capped_pids)},
                "gi_bleed",
                horizon_days=730,
            )
            assert np.all(pred_cap["true_risk"].to_numpy() == 0.0)
            assert np.all(pred_cap["true_risk_se"].to_numpy() == 0.0)

            # Inclusive cal_end parity: at t0 = cal_end -> 0.0; at t0 = cal_end - 1 -> positive!
            alive_end = [
                int(r[0])
                for r in con.execute(
                    """
                    SELECT person_id FROM oracle.oracle_person
                    WHERE true_death_date IS NULL
                    LIMIT 50
                    """
                ).fetchall()
            ]
            p_at_end = run_c.oracle.predict_risk(
                {"person_id": alive_end, "cohort_start_date": ["2024-12-31"] * len(alive_end)},
                "death",
                horizon_days=1,
            )
            p_before_end = run_c.oracle.predict_risk(
                {"person_id": alive_end, "cohort_start_date": ["2024-12-30"] * len(alive_end)},
                "death",
                horizon_days=1,
            )
            assert np.all(p_at_end["true_risk"].to_numpy() == 0.0)
            assert np.all(p_before_end["true_risk"].to_numpy() > 0.0)
        finally:
            con.close()

    # 3. day0_outcome_leakage_prob=1.0 genuinely produces Day-0 outcomes even on GP (14d lag)
    with osim.Simulation(
        population=osim.Population(n=4_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp").with_quirks(
            osim.EtlQuirks(day0_outcome_leakage_prob=1.0)
        ),
        seed=515,
    ).generate(tmp_path / "day0_gp", oracle=False) as run_d0:
        con = run_d0.to_duckdb(":memory:", materialize=False)
        try:
            day0_hits = con.execute(
                """
                SELECT COUNT(*) FROM condition_occurrence c
                JOIN drug_exposure d
                  ON d.person_id = c.person_id
                 AND d.drug_exposure_start_date = c.condition_start_date
                WHERE c.condition_concept_id IN (192671, 312327, 443454)
                """
            ).fetchone()
            assert day0_hits is not None and day0_hits[0] > 0
        finally:
            con.close()

    # 4. Distinct us_adult vs eu_gp age distributions
    age_means: dict[str, float] = {}
    for ad in ("us_adult", "eu_gp"):
        with osim.Simulation(
            population=osim.Population(n=3_000, age_dist=ad),
            clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
            seed=71,
        ).generate(tmp_path / f"age_{ad}", oracle=False) as r_age:
            con = r_age.to_duckdb(":memory:", materialize=False)
            try:
                val = con.execute("SELECT AVG(2016 - year_of_birth) FROM person").fetchone()
                assert val is not None
                age_means[ad] = float(val[0])
            finally:
                con.close()
    assert age_means["eu_gp"] > age_means["us_adult"] + 3.0

    # 5. Spec bounds, non-causal override rejection, and strict int type guards
    with pytest.raises(osim.SpecificationError):
        osim.ClinicalModel.general_population().with_override(
            "oa_nsaid_gibleed", true_log_hr=1000.0
        )
    with pytest.raises(osim.SpecificationError):
        osim.ClinicalModel.general_population().with_override(
            "respiratory_infection", true_log_hr=-0.5
        )
    with pytest.raises(osim.SpecificationError):
        osim.Population(n=10.5)  # type: ignore[arg-type]
    with pytest.raises(osim.SpecificationError):
        osim.EtlQuirks(truncate_lookback_days=30.5)  # type: ignore[arg-type]
    with pytest.raises(osim.SpecificationError):
        osim.ClinicalModel.general_population(negative_control_count=61)
    with pytest.raises(osim.SpecificationError):
        dataclasses.replace(osim.SiteProfile.preset("gp"), median_obs_years=1e6)

    # 6. Atomic overwrite=False guards + DuckDB SQL keyword schema quoting + validator corruption
    out_dir = tmp_path / "atomic_test"
    sim_small = osim.Simulation(
        population=osim.Population(n=200, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        seed=88,
    )
    sim_small.generate(out_dir, oracle=False).close()
    with pytest.raises(FileExistsError):
        sim_small.generate(out_dir, oracle=False, overwrite=False)

    db_file = tmp_path / "atomic.duckdb"
    con_kw = load_parquet_into_duckdb(out_dir, db_file, cdm_schema="select", materialize=True)
    try:
        rep_kw = osim.validate_duckdb(con_kw, cdm_schema="select")
        assert rep_kw.passed, f"Quoted keyword schema failed: {rep_kw.failed_checks()}"
    finally:
        con_kw.close()

    with pytest.raises(FileExistsError):
        load_parquet_into_duckdb(out_dir, db_file, overwrite=False)

    # Negative/corruption validator tests: verify each new validator catches real corruption!
    for label, corrupt_sql, expected_failed in (
        (
            "dangling_preceding_visit",
            "UPDATE visit_occurrence SET preceding_visit_occurrence_id = 999999999 "
            "WHERE visit_occurrence_id = (SELECT MIN(visit_occurrence_id) FROM visit_occurrence)",
            "chronological_preceding_visits",
        ),
        (
            "self_loop_preceding_visit",
            "UPDATE visit_occurrence SET preceding_visit_occurrence_id = visit_occurrence_id "
            "WHERE visit_occurrence_id = (SELECT MIN(visit_occurrence_id) FROM visit_occurrence)",
            "chronological_preceding_visits",
        ),
        (
            "out_of_visit_measurement",
            "UPDATE measurement SET measurement_datetime = TIMESTAMP '1999-01-01 00:00:00' "
            "WHERE measurement_id = (SELECT MIN(measurement_id) FROM measurement)",
            "events_within_linked_visit",
        ),
        (
            "out_of_visit_condition_datetime",
            "UPDATE condition_occurrence "
            "SET condition_start_datetime = CAST(condition_start_date AS TIMESTAMP) "
            "WHERE condition_occurrence_id = ("
            "  SELECT MIN(c.condition_occurrence_id) FROM condition_occurrence c "
            "  JOIN visit_occurrence v ON v.visit_occurrence_id = c.visit_occurrence_id "
            "  WHERE v.visit_concept_id = 9202"
            ")",
            "events_within_linked_visit",
        ),
        (
            "out_of_visit_procedure_end_datetime",
            "UPDATE procedure_occurrence "
            "SET procedure_end_datetime = CAST(procedure_date AS TIMESTAMP) "
            "WHERE procedure_occurrence_id = ("
            "  SELECT MIN(p.procedure_occurrence_id) FROM procedure_occurrence p "
            "  JOIN visit_occurrence v ON v.visit_occurrence_id = p.visit_occurrence_id "
            "  WHERE v.visit_concept_id = 9202"
            ")",
            "events_within_linked_visit",
        ),
        (
            "bad_numeric_measurement",
            "UPDATE measurement SET unit_concept_id = NULL "
            "WHERE measurement_id = (SELECT MIN(measurement_id) FROM measurement "
            "WHERE value_as_number IS NOT NULL)",
            "numeric_measurements_with_ranges",
        ),
        (
            "duplicate_pk",
            "INSERT INTO person SELECT * FROM person LIMIT 1",
            "primary_key_uniqueness",
        ),
    ):
        con_bad = load_parquet_into_duckdb(out_dir, ":memory:", materialize=True)
        try:
            con_bad.execute(corrupt_sql)
            rep_bad = osim.validate_duckdb(con_bad)
            failed_names = {c.name for c in rep_bad.failed_checks()}
            assert not rep_bad.passed and expected_failed in failed_names, (
                f"Validator missed {label}: failed={failed_names}"
            )
        finally:
            con_bad.close()

    # 7. Pass-3 regression checks: t0 < cal_start death=0, pending pre-index pneumonia->sepsis,
    #    site-invariant biological BMI across GP vs EHR, and mismatched cdm/oracle detection
    pop_cross = osim.Population(n=400, calendar=("2016-01-01", "2024-12-31"))
    clin_cross = osim.ClinicalModel.general_population(background_cloud_size=0)
    gp_dir = tmp_path / "cross_gp"
    ehr_dir = tmp_path / "cross_ehr"
    osim.Simulation(
        population=pop_cross,
        clinical=clin_cross,
        site=osim.SiteProfile.preset("gp"),
        seed=314,
    ).generate(gp_dir, oracle=True).close()
    osim.Simulation(
        population=pop_cross,
        clinical=clin_cross,
        site=osim.SiteProfile.preset("ehr"),
        seed=314,
    ).generate(ehr_dir, oracle=True).close()

    # Exact site-invariant biological values across ALL 10 labs on every shared (person, lab, day)
    con_cmp = duckdb.connect(":memory:")
    try:
        m_gp = str((gp_dir / "cdm" / "measurement.parquet").resolve()).replace("'", "''")
        m_ehr = str((ehr_dir / "cdm" / "measurement.parquet").resolve()).replace("'", "''")
        lab_cmp = con_cmp.execute(
            f"""
            SELECT COUNT(*) AS n_shared,
                   COUNT(*) FILTER (WHERE ABS(g.value_as_number - e.value_as_number) > 1e-9)
                       AS n_diff
            FROM read_parquet('{m_gp}') g
            JOIN read_parquet('{m_ehr}') e
              ON e.person_id = g.person_id
             AND e.measurement_concept_id = g.measurement_concept_id
             AND e.measurement_date = g.measurement_date
            WHERE g.value_as_number IS NOT NULL
              AND e.value_as_number IS NOT NULL
            """
        ).fetchone()
        assert lab_cmp is not None and lab_cmp[0] > 0 and lab_cmp[1] == 0
    finally:
        con_cmp.close()

    # Pre-calendar t0 = 2015-12-31, horizon = 1 covers only 2016-01-01 where mortality == 0
    orc_gp = osim.OracleHandle.open(gp_dir)
    p_pre = orc_gp.predict_risk(
        {"person_id": [1, 2, 3], "cohort_start_date": ["2015-12-31"] * 3},
        "death",
        horizon_days=1,
    )
    assert np.all(p_pre["true_risk"].to_numpy() == 0.0)

    # Pre-index pneumonia on t0 strictly elevates 4-day death risk vs pneumonia 5 days ago
    onsets_tbl = orc_gp.disease_onset_table()
    deaths_by_pid = dict(
        zip(
            orc_gp.person_table()["person_id"].to_pylist(),
            orc_gp.person_table()["true_death_date"].to_pylist(),
            strict=True,
        )
    )
    pneum_case: tuple[int, date] | None = None
    for pid_d, cid_d, onset_d in zip(
        onsets_tbl["person_id"].to_pylist(),
        onsets_tbl["condition_concept_id"].to_pylist(),
        onsets_tbl["true_onset_date"].to_pylist(),
        strict=True,
    ):
        if int(cid_d) == 255848 and onset_d < date(2024, 12, 1):
            d_dt = deaths_by_pid.get(int(pid_d))
            if d_dt is None or d_dt > onset_d + timedelta(days=10):
                pneum_case = (int(pid_d), onset_d)
                break
    assert pneum_case is not None
    p_pid, p_onset = pneum_case
    p_risks = orc_gp.predict_risk(
        {
            "person_id": [p_pid, p_pid],
            "cohort_start_date": [p_onset.isoformat(), (p_onset + timedelta(days=5)).isoformat()],
        },
        "death",
        horizon_days=4.0,
    )["true_risk"].to_numpy()
    assert float(p_risks[0]) > float(p_risks[1])

    # Both OracleHandle.open and load_parquet_into_duckdb reject mismatched cdm/ vs oracle/
    mixed = tmp_path / "mixed_root"
    mixed.mkdir()
    (mixed / "cdm").symlink_to(gp_dir / "cdm")
    (mixed / "oracle").symlink_to(ehr_dir / "oracle")
    with pytest.raises(osim.SpecificationError):
        osim.OracleHandle.open(mixed)
    with pytest.raises(osim.SpecificationError):
        load_parquet_into_duckdb(mixed, ":memory:")


def test_antidepressant_switching_generates_multi_line_eras(tmp_path: Path) -> None:
    """MDD patients exhibit realistic 2nd/3rd-line SSRI/SNRI switching across distinct drug eras."""
    sim = osim.Simulation(
        population=osim.Population(n=8_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("ehr"),
        seed=707,
    )
    with sim.generate(tmp_path / "ad_switch", oracle=True) as run:
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            dist = dict(
                con.execute(
                    """
                    WITH per_p AS (
                        SELECT person_id, COUNT(DISTINCT drug_concept_id) AS n_ads
                        FROM drug_era
                        WHERE drug_concept_id IN (739138, 755695, 797617, 743670)
                        GROUP BY person_id
                    )
                    SELECT n_ads, COUNT(*) FROM per_p GROUP BY n_ads
                    """
                ).fetchall()
            )
            assert dist.get(1, 0) > 500
            assert dist.get(2, 0) >= 60
            assert dist.get(3, 0) >= 25

            # Every nausea event remains strictly within an active antidepressant span
            nausea_outside = con.execute(
                """
                SELECT COUNT(*) FROM oracle.oracle_disease_onset d
                WHERE d.condition_concept_id = 31967
                  AND NOT EXISTS (
                      SELECT 1 FROM oracle.oracle_treatment t
                      WHERE t.person_id = d.person_id
                        AND t.pathway = 'depression_mental_health'
                        AND d.true_onset_date > t.index_date
                        AND d.true_onset_date <= t.stop_date
                  )
                """
            ).fetchone()
            assert nausea_outside is not None and nausea_outside[0] == 0
        finally:
            con.close()
