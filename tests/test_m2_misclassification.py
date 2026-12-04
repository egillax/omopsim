"""M2A tests: causal phenotype misclassification, recognition lag, and oracle_coded_event."""

from __future__ import annotations

import math
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.clinical import ClinicalModel
from omopsim.io import load_parquet_into_duckdb
from omopsim.population import Population
from omopsim.site import MisclassificationProfile, SiteProfile
from omopsim.validate import validate_parquet


def test_misclassification_profile_validation_and_presets() -> None:
    """MisclassificationProfile validates bounds and provides site-calibrated presets."""
    none_p = MisclassificationProfile.none()
    assert not none_p.enabled
    assert none_p.rule_out_fp_per_visit_prob == 0.0
    assert none_p.reverse_miscode_prob == 0.0
    assert none_p.ascertainment_scale == 1.0

    for preset in ("claims", "ehr", "gp", "linked"):
        mc = MisclassificationProfile.realistic(preset)  # type: ignore[arg-type]
        assert mc.enabled
        assert 0.0 < mc.rule_out_fp_per_visit_prob < 0.2
        assert 0.0 < mc.reverse_miscode_prob < 0.3
        assert 0.5 < mc.ascertainment_scale <= 1.0

    with pytest.raises(SpecificationError):
        MisclassificationProfile(enabled=True, rule_out_fp_per_visit_prob=1.5)
    with pytest.raises(SpecificationError):
        MisclassificationProfile(enabled=True, reverse_miscode_prob=-0.1)
    with pytest.raises(SpecificationError):
        MisclassificationProfile(enabled=True, ascertainment_scale=0.0)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(chronic_recognition_lag_days=-1.0)
    with pytest.raises(SpecificationError):
        ClinicalModel.general_population(chronic_recognition_lag_days=1000.0)


def test_misclassification_layer1_and_unrelated_layer2_bitwise_invariance(tmp_path: Path) -> None:
    """Layer-2 misclassification keeps Layer-1 & unrelated Layer-2 exact."""
    pop = Population(n=350, calendar=("2016-01-01", "2024-12-31"))
    clin = ClinicalModel.general_population(background_cloud_size=200)
    site_clean = SiteProfile.preset("claims")
    site_noisy = site_clean.with_misclassification(
        MisclassificationProfile(
            enabled=True,
            rule_out_fp_per_visit_prob=0.06,
            reverse_miscode_prob=0.18,
            ascertainment_scale=1.0,
        )
    )

    sim_clean = osim.Simulation(population=pop, clinical=clin, site=site_clean, seed=2026)
    sim_noisy = osim.Simulation(population=pop, clinical=clin, site=site_noisy, seed=2026)

    # Pure Layer-2 lens: Layer-1 biology digest is identical, full spec digest differs
    assert sim_clean.bio_spec_sha256() == sim_noisy.bio_spec_sha256()
    assert sim_clean.fingerprint() != sim_noisy.fingerprint()

    d_clean = tmp_path / "clean"
    d_noisy = tmp_path / "noisy"
    sim_clean.generate(d_clean, oracle=True).close()
    sim_noisy.generate(d_noisy, oracle=True).close()

    # Exact bit-for-bit invariance of Layer-1 person/treatment tables and unrelated Layer-2 tables
    for rel in (
        "oracle/oracle_person.parquet",
        "oracle/oracle_treatment.parquet",
        "cdm/person.parquet",
        "cdm/observation_period.parquet",
        "cdm/death.parquet",
        "cdm/drug_era.parquet",
    ):
        t1 = pq.read_table(d_clean / rel)
        t2 = pq.read_table(d_noisy / rel)
        assert t1.equals(t2), f"Table {rel} unexpectedly differed under Layer-2 misclassification!"
    t1_de = pq.read_table(d_clean / "cdm/drug_exposure.parquet").drop(["visit_occurrence_id"])
    t2_de = pq.read_table(d_noisy / "cdm/drug_exposure.parquet").drop(["visit_occurrence_id"])
    assert t1_de.equals(t2_de), (
        "Table cdm/drug_exposure.parquet unexpectedly differed under Layer-2 misclassification!"
    )

    # Pure single-visit rule-out FPs (reverse_miscode=0, repeat=0) also preserve visits/FKs exactly
    site_ro_only = site_clean.with_misclassification(
        MisclassificationProfile(
            enabled=True,
            rule_out_fp_per_visit_prob=0.06,
            reverse_miscode_prob=0.0,
            ascertainment_scale=1.0,
            rule_out_repeat_prob=0.0,
        )
    )
    d_ro = tmp_path / "ro_only"
    osim.Simulation(population=pop, clinical=clin, site=site_ro_only, seed=2026).generate(
        d_ro, oracle=False
    ).close()
    for rel in (
        "cdm/visit_occurrence.parquet",
        "cdm/visit_detail.parquet",
        "cdm/drug_exposure.parquet",
        "cdm/measurement.parquet",
        "cdm/observation.parquet",
        "cdm/procedure_occurrence.parquet",
    ):
        assert pq.read_table(d_clean / rel).equals(pq.read_table(d_ro / rel)), (
            f"Table {rel} unexpectedly differed under pure rule-out FP misclassification!"
        )

    # Biological true onsets in oracle_disease_onset stay identical as first_observed_date changes
    o1 = pq.read_table(
        d_clean / "oracle" / "oracle_disease_onset.parquet",
        columns=["person_id", "pathway", "condition_concept_id", "true_onset_date"],
    )
    o2 = pq.read_table(
        d_noisy / "oracle" / "oracle_disease_onset.parquet",
        columns=["person_id", "pathway", "condition_concept_id", "true_onset_date"],
    )
    assert o1.equals(o2)

    # Condition table actually changed (rule-out FPs added + acute events reverse-miscoded)
    c1 = pq.read_table(d_clean / "cdm" / "condition_occurrence.parquet")
    c2 = pq.read_table(d_noisy / "cdm" / "condition_occurrence.parquet")
    assert c2.num_rows > c1.num_rows


def test_ehr_open_world_observation_period_invariant_under_misclassification(
    tmp_path: Path,
) -> None:
    """Rule-out FPs attach only to existing visits, keeping EHR observation_period invariant."""
    pop = Population(n=300, calendar=("2016-01-01", "2024-12-31"))
    clin = ClinicalModel.general_population(background_cloud_size=100)
    site_base = SiteProfile.preset("ehr")
    site_fp = site_base.with_misclassification(
        MisclassificationProfile(
            enabled=True,
            rule_out_fp_per_visit_prob=0.08,
            reverse_miscode_prob=0.0,
            ascertainment_scale=1.0,
            rule_out_repeat_prob=0.0,
        )
    )
    d1 = tmp_path / "ehr_clean"
    d2 = tmp_path / "ehr_fp"
    osim.Simulation(population=pop, clinical=clin, site=site_base, seed=99).generate(
        d1, oracle=True
    ).close()
    osim.Simulation(population=pop, clinical=clin, site=site_fp, seed=99).generate(
        d2, oracle=True
    ).close()

    assert pq.read_table(d1 / "cdm" / "observation_period.parquet").equals(
        pq.read_table(d2 / "cdm" / "observation_period.parquet")
    )
    assert pq.read_table(d1 / "cdm" / "visit_occurrence.parquet").equals(
        pq.read_table(d2 / "cdm" / "visit_occurrence.parquet")
    )


def test_rule_out_fp_strictly_causal_zero_future_onset_leakage(tmp_path: Path) -> None:
    """Pre-onset rule-out FP rate must not peek at future disease onset."""
    d = tmp_path / "causal_fp"
    osim.Simulation(
        population=Population(n=4_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50, negative_control_count=0
        ),
        site=SiteProfile.preset("claims").with_misclassification(
            MisclassificationProfile(
                enabled=True,
                rule_out_fp_per_visit_prob=0.12,
                reverse_miscode_prob=0.0,
                ascertainment_scale=1.0,
            )
        ),
        dgp_version=3,
        seed=31415,
    ).generate(d, oracle=True).close()

    con = duckdb.connect(":memory:")
    try:
        # Compare pre-2020-01-01 rule-out FP rate for T2DM (201826) among patients who are
        # disease-free before 2020-01-01: those who develop T2DM on/after 2020-01-01 vs never.
        p_oce = str((d / "oracle" / "oracle_coded_event.parquet").resolve()).replace("'", "''")
        p_odo = str((d / "oracle" / "oracle_disease_onset.parquet").resolve()).replace("'", "''")
        p_vis = str((d / "cdm" / "visit_occurrence.parquet").resolve()).replace("'", "''")
        p_per = str((d / "cdm" / "person.parquet").resolve()).replace("'", "''")
        row = con.execute(
            f"""
            WITH t2dm_onset AS (
                SELECT person_id, MIN(true_onset_date) AS onset_date
                FROM read_parquet('{p_odo}')
                WHERE condition_concept_id = 201826
                GROUP BY person_id
            ),
            eligible_persons AS (
                SELECT
                    p.person_id,
                    CASE
                        WHEN o.onset_date IS NULL THEN 'never'
                        ELSE 'future_case'
                    END AS grp
                FROM read_parquet('{p_per}') p
                LEFT JOIN t2dm_onset o ON p.person_id = o.person_id
                WHERE o.onset_date IS NULL OR o.onset_date >= DATE '2020-01-01'
            ),
            pre_visits AS (
                SELECT e.grp, COUNT(*) AS n_visits
                FROM read_parquet('{p_vis}') v
                JOIN eligible_persons e ON v.person_id = e.person_id
                WHERE v.visit_concept_id IN (9202, 9203)
                  AND v.visit_start_date < DATE '2020-01-01'
                GROUP BY e.grp
            ),
            pre_fps AS (
                SELECT e.grp, COUNT(*) AS n_fps
                FROM read_parquet('{p_oce}') c
                JOIN eligible_persons e ON c.person_id = e.person_id
                WHERE c.source_kind = 'rule_out_fp'
                  AND c.target_anchor_concept_id = 201826
                  AND c.condition_start_date < DATE '2020-01-01'
                GROUP BY e.grp
            )
            SELECT
                pv.grp,
                pv.n_visits,
                COALESCE(pf.n_fps, 0) AS n_fps
            FROM pre_visits pv
            LEFT JOIN pre_fps pf ON pv.grp = pf.grp
            ORDER BY pv.grp
            """
        ).fetchall()
    finally:
        con.close()

    stats = {grp: (int(nv), int(nfp)) for grp, nv, nfp in row}
    assert "future_case" in stats and "never" in stats
    nv_fut, nfp_fut = stats["future_case"]
    nv_nev, nfp_nev = stats["never"]
    assert nv_fut > 200 and nv_nev > 1000
    # Future cases MUST receive pre-onset rule-out FPs (zero future-onset protection leak!)
    assert nfp_fut > 0, "Future cases had zero pre-onset rule-out FPs — future leakage!"
    r_fut = nfp_fut / nv_fut
    r_nev = nfp_nev / nv_nev
    se = math.sqrt(r_nev * (1.0 - r_nev) * (1.0 / nv_fut + 1.0 / nv_nev))
    assert abs(r_fut - r_nev) < 4.5 * max(se, 1e-4), (
        f"Pre-onset FP rates diverged: future_case={r_fut:.4f} ({nfp_fut}/{nv_fut}) "
        f"vs never={r_nev:.4f} ({nfp_nev}/{nv_nev})"
    )


def test_oracle_coded_event_linkage_era_honesty_and_db_loaders(tmp_path: Path) -> None:
    """oracle_coded_event maps 1-to-1 to condition_occurrence and obeys era honesty."""
    d = tmp_path / "mc_full"
    osim.Simulation(
        population=Population(n=500, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=100),
        site=SiteProfile.preset("claims").with_misclassification(
            MisclassificationProfile.realistic("claims")
        ),
        dgp_version=3,
        seed=123,
    ).generate(d, oracle=True).close()

    # DQD structural validation passes 100%
    report = validate_parquet(d)
    assert report.passed, f"Validation failed: {report.failed_checks()}"

    co = pq.read_table(d / "cdm" / "condition_occurrence.parquet")
    oce = pq.read_table(d / "oracle" / "oracle_coded_event.parquet")
    assert co.num_rows == oce.num_rows
    assert co.column("condition_occurrence_id").equals(oce.column("condition_occurrence_id"))
    assert co.column("person_id").equals(oce.column("person_id"))
    assert co.column("condition_concept_id").equals(oce.column("condition_concept_id"))
    assert co.column("condition_start_date").equals(oce.column("condition_start_date"))

    kinds = set(oce.column("source_kind").to_pylist())
    assert {"true_positive", "rule_out_fp", "reverse_miscode_fn", "chronic_repeat"}.issubset(kinds)

    # Rule-out FPs NEVER trigger chronic_repeat rows for patients without a true chronic onset
    con = load_parquet_into_duckdb(d, ":memory:")
    try:
        leak_repeats = con.execute(
            """
            SELECT COUNT(*)
            FROM oracle.oracle_coded_event r
            WHERE r.source_kind = 'chronic_repeat'
              AND NOT EXISTS (
                  SELECT 1 FROM oracle.oracle_disease_onset o
                  WHERE o.person_id = r.person_id
                    AND o.condition_concept_id = r.target_anchor_concept_id
              )
            """
        ).fetchone()
        assert leak_repeats is not None and leak_repeats[0] == 0

        # Verify reverse_miscode_fn rows have is_tp = FALSE and non-null matched_onset_date
        bad_rev = con.execute(
            """
            SELECT COUNT(*)
            FROM oracle.oracle_coded_event
            WHERE source_kind = 'reverse_miscode_fn'
              AND (is_tp IS TRUE OR matched_onset_date IS NULL
                   OR condition_concept_id = target_anchor_concept_id)
            """
        ).fetchone()
        assert bad_rev is not None and bad_rev[0] == 0

        # Verify rule_out_fp rows have is_tp = FALSE and NULL matched_onset_date
        bad_fp = con.execute(
            """
            SELECT COUNT(*)
            FROM oracle.oracle_coded_event
            WHERE source_kind = 'rule_out_fp'
              AND (is_tp IS TRUE OR matched_onset_date IS NOT NULL)
            """
        ).fetchone()
        assert bad_fp is not None and bad_fp[0] == 0

        # Verify condition_era merges purely from coded condition_occurrence (including rule_out_fp)
        ce_fp_count = con.execute(
            """
            SELECT COUNT(*)
            FROM main.condition_era ce
            WHERE EXISTS (
                SELECT 1
                FROM oracle.oracle_coded_event oce
                WHERE oce.person_id = ce.person_id
                  AND oce.condition_concept_id = ce.condition_concept_id
                  AND oce.source_kind = 'rule_out_fp'
                  AND oce.condition_start_date BETWEEN ce.condition_era_start_date
                                                   AND ce.condition_era_end_date
            )
            """
        ).fetchone()
        assert ce_fp_count is not None and ce_fp_count[0] > 0
    finally:
        con.close()


def test_chronic_recognition_lag_zero_drugs_before_diagnosis(tmp_path: Path) -> None:
    """Layer-1 chronic_recognition_lag_days delays both diagnosis & drugs (no drug-before-dx)."""
    d_zero = tmp_path / "lag0"
    d_lag = tmp_path / "lag120"

    pop = Population(n=1_000, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("linked")

    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            chronic_recognition_lag_days=0.0, background_cloud_size=0
        ),
        site=site,
        dgp_version=3,
        seed=707,
    ).generate(d_zero, oracle=True).close()

    osim.Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            chronic_recognition_lag_days=120.0, background_cloud_size=0
        ),
        site=site,
        dgp_version=3,
        seed=707,
    ).generate(d_lag, oracle=True).close()

    con = load_parquet_into_duckdb(d_lag, ":memory:")
    try:
        # Incident post-study-start chronic diagnoses must have strictly positive mean lag
        lag_stats = con.execute(
            """
            SELECT
                COUNT(*) AS n_obs,
                AVG(DATEDIFF('day', true_onset_date, first_observed_date)) AS mean_lag,
                MIN(DATEDIFF('day', true_onset_date, first_observed_date)) AS min_lag
            FROM oracle.oracle_disease_onset
            WHERE condition_concept_id IN (320128, 201826, 432867, 317576, 313217, 255573, 4182210)
              AND true_onset_date >= DATE '2016-06-01'
              AND first_observed_date IS NOT NULL
            """
        ).fetchone()
        assert lag_stats is not None
        n_obs, mean_lag, min_lag = lag_stats
        assert n_obs > 100
        assert min_lag >= 0
        assert 50.0 <= float(mean_lag) <= 180.0

        # Zero chronic disease drugs may start BEFORE the disease's observed diagnosis date
        # for incident diseases recognized inside observation!
        pairs = [
            (201826, (1503297, 1560171, 45774751)),  # T2DM -> Metformin / Glipizide / Empagliflozin
            (320128, (1308216, 1332418)),  # HTN -> Lisinopril / Amlodipine
            (432867, (1545958,)),  # Hyperlipidemia -> Atorvastatin
            (313217, (1310149, 43013024, 40241331)),  # AFib -> Warfarin / Apixaban / Rivaroxaban
            (316139, (956874,)),  # CHF -> Furosemide
            (4182210, (715997, 701322)),  # Dementia -> Donepezil / Memantine
        ]
        for cond_id, ingr_ids in pairs:
            ingr_sql = ", ".join(str(x) for x in ingr_ids)
            early_tx = con.execute(
                f"""
                SELECT COUNT(*)
                FROM oracle.oracle_treatment t
                JOIN oracle.oracle_disease_onset o
                  ON t.person_id = o.person_id
                 AND o.condition_concept_id = {cond_id}
                WHERE t.ingredient_concept_id IN ({ingr_sql})
                  AND o.true_onset_date >= DATE '2016-06-01'
                  AND o.first_observed_date IS NOT NULL
                  AND t.index_date < o.first_observed_date
                """
            ).fetchone()
            assert early_tx is not None and early_tx[0] == 0, (
                f"Found {early_tx[0]} treatments starting before diagnosis for cond {cond_id}!"
            )
    finally:
        con.close()


def test_misclassification_and_lag_config_roundtrip(tmp_path: Path) -> None:
    """Shareable study config round-trips misclassification and chronic_recognition_lag_days."""
    sim = osim.Simulation(
        population=Population(n=120, calendar=("2018-01-01", "2022-12-31")),
        clinical=ClinicalModel.general_population(
            chronic_recognition_lag_days=60.0, background_cloud_size=50
        ),
        site=SiteProfile.preset("gp").with_misclassification(
            MisclassificationProfile.realistic("gp")
        ),
        dgp_version=3,
        seed=55,
    )
    cfg = tmp_path / "study_m2.json"
    sim.to_config(cfg)
    reloaded = osim.Simulation.from_config(cfg)
    assert reloaded.fingerprint() == sim.fingerprint()
    assert reloaded.bio_spec_sha256() == sim.bio_spec_sha256()
    assert reloaded.clinical.chronic_recognition_lag_days == 60.0
    assert reloaded.site.misclassification == sim.site.misclassification


def test_tier1_athena_rust_drug_scattering_and_drug_era_rollup(tmp_path: Path) -> None:
    """Rust loads _omopsim_drug_leaf_index.parquet, scatters products, and rolls up drug_era."""
    from omopsim.io import VOCABULARY_TABLES
    from omopsim.vocab import Vocab, compile_athena, core_vocab_dir

    csv_dir = tmp_path / "athena_csv"
    csv_dir.mkdir()
    vdir = core_vocab_dir()
    con = duckdb.connect(":memory:")
    try:
        for tbl in VOCABULARY_TABLES:
            pq_path = str((vdir / f"{tbl}.parquet").resolve()).replace("'", "''")
            out_csv = str((csv_dir / f"{tbl.upper()}.csv").resolve()).replace("'", "''")
            if tbl == "concept":
                con.execute(
                    f"""
                    COPY (
                        SELECT
                            concept_id, concept_name, domain_id, vocabulary_id, concept_class_id,
                            COALESCE(standard_concept, '') AS standard_concept,
                            concept_code,
                            STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                            STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                            COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                        WHERE concept_id < 2000000000
                        UNION ALL
                        SELECT 40190001, 'metformin hydrochloride 1000 MG Oral Tablet',
                               'Drug', 'RxNorm', 'Clinical Drug', 'S', 'MOCK_M1000',
                               '19700101', '20991231', ''
                        UNION ALL
                        SELECT 40190002, 'metformin hydrochloride 850 MG Oral Tablet',
                               'Drug', 'RxNorm', 'Clinical Drug', 'S', 'MOCK_M850',
                               '19700101', '20991231', ''
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "concept_ancestor":
                con.execute(
                    f"""
                    COPY (
                        SELECT ancestor_concept_id, descendant_concept_id,
                               min_levels_of_separation, max_levels_of_separation
                        FROM read_parquet('{pq_path}')
                        WHERE ancestor_concept_id < 2000000000
                          AND descendant_concept_id < 2000000000
                        UNION ALL
                        SELECT 1503297, 40190001, 1, 1
                        UNION ALL
                        SELECT 1503297, 40190002, 1, 1
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "drug_strength":
                con.execute(
                    f"""
                    COPY (
                        SELECT drug_concept_id, ingredient_concept_id, amount_value,
                               amount_unit_concept_id, numerator_value, numerator_unit_concept_id,
                               denominator_value, denominator_unit_concept_id, box_size,
                               STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                               STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                               COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                        UNION ALL
                        SELECT 40190001, 1503297, 1000.0, 8576, NULL, NULL, NULL, NULL, NULL,
                               '19700101', '20991231', ''
                        UNION ALL
                        SELECT 40190002, 1503297, 850.0, 8576, NULL, NULL, NULL, NULL, NULL,
                               '19700101', '20991231', ''
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            elif tbl == "concept_relationship":
                con.execute(
                    f"""
                    COPY (
                        SELECT concept_id_1, concept_id_2, relationship_id,
                               STRFTIME(valid_start_date, '%Y%m%d') AS valid_start_date,
                               STRFTIME(valid_end_date, '%Y%m%d') AS valid_end_date,
                               COALESCE(invalid_reason, '') AS invalid_reason
                        FROM read_parquet('{pq_path}')
                        WHERE concept_id_1 < 2000000000 AND concept_id_2 < 2000000000
                    ) TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
            else:
                con.execute(
                    f"""
                    COPY (SELECT * FROM read_parquet('{pq_path}'))
                    TO '{out_csv}' (DELIMITER '\t', HEADER, QUOTE '')
                    """
                )
    finally:
        con.close()

    compiled = tmp_path / "athena_compiled"
    summary = compile_athena(csv_dir, compiled)
    assert summary.drug_leaf_mappings_count >= 36

    sim_dir = tmp_path / "sim_athena"
    osim.Simulation(
        population=Population(n=600, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(background_cloud_size=50),
        site=SiteProfile.preset("claims").with_misclassification(
            MisclassificationProfile.realistic("claims")
        ),
        vocab=Vocab.athena(compiled),
        dgp_version=3,
        seed=888,
    ).generate(sim_dir, oracle=True).close()

    report = validate_parquet(sim_dir)
    assert report.passed, f"Athena Tier-1 + misclassification DQD failed: {report.failed_checks()}"

    dcon = load_parquet_into_duckdb(sim_dir, ":memory:")
    try:
        # Metformin (ingredient 1503297) must scatter across multiple Clinical Drugs
        met_products = dcon.execute(
            """
            SELECT DISTINCT de.drug_concept_id
            FROM main.drug_exposure de
            JOIN main.concept_ancestor ca
              ON de.drug_concept_id = ca.descendant_concept_id
            WHERE ca.ancestor_concept_id = 1503297
            """
        ).fetchall()
        product_ids = {int(r[0]) for r in met_products}
        assert len(product_ids) >= 2, f"Expected scattered Metformin products, got {product_ids}"
        assert product_ids.issubset({40164929, 40190001, 40190002})

        # All scattered products roll up cleanly into ingredient 1503297 in drug_era
        era_cnt = dcon.execute(
            "SELECT COUNT(*) FROM main.drug_era WHERE drug_concept_id = 1503297"
        ).fetchone()
        assert era_cnt is not None and era_cnt[0] > 0
    finally:
        dcon.close()


def test_evaluate_phenotype_broad_1code_vs_ip_primary_tradeoff(tmp_path: Path) -> None:
    """End-to-end M2A+M2B: IP-primary AMI phenotype achieves far higher PPV than broad 1-code."""
    sim = osim.Simulation(
        population=Population(n=2_500, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50,
            negative_control_count=0,
            chronic_recognition_lag_days=60.0,
        ),
        site=SiteProfile.preset("claims").with_misclassification(
            MisclassificationProfile.realistic("claims")
        ),
        dgp_version=3,
        seed=2027,
    )
    with sim.generate(tmp_path / "m2_e2e", oracle=True) as run:
        coded = run.oracle.coded_event_table()
        assert coded is not None
        assert coded.num_rows > 0

        con = run.to_duckdb(":memory:")
        try:
            broad_tbl = con.sql(
                """
                SELECT person_id AS subject_id, MIN(condition_start_date) AS cohort_start_date
                FROM main.condition_occurrence
                WHERE condition_concept_id = 312327
                GROUP BY person_id
                """
            ).to_arrow_table()
            strict_ip_tbl = con.sql(
                """
                SELECT co.person_id AS subject_id, MIN(co.condition_start_date) AS cohort_start_date
                FROM main.condition_occurrence co
                JOIN main.visit_occurrence v
                  ON co.visit_occurrence_id = v.visit_occurrence_id
                WHERE co.condition_concept_id = 312327
                  AND v.visit_concept_id = 9201
                  AND co.condition_status_concept_id = 32902
                GROUP BY co.person_id
                """
            ).to_arrow_table()
        finally:
            con.close()

        rep_broad = run.oracle.evaluate_phenotype(
            broad_tbl, true_condition="ami", mode="person_incident"
        )
        rep_strict = run.oracle.evaluate_phenotype(
            strict_ip_tbl, true_condition="ami", mode="person_incident"
        )

        # Rule-out FPs contaminate broad 1-code OP/ER AMI heavily, whereas IP-primary filters them!
        assert rep_strict.overall.tp > 20
        assert rep_broad.overall.fp > rep_strict.overall.fp
        assert rep_strict.overall.ppv > rep_broad.overall.ppv + 0.20
        assert rep_strict.overall.ppv > 0.90
        # Reverse miscoding + imperfect ascertainment + claims churn makes true sensitivity < 1.0
        assert 0.10 < rep_strict.overall.sensitivity < 0.98
