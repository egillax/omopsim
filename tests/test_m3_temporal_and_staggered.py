"""M3A tests: latent_shift, staggered entry, ICD-9->10 drift, granularity, and calendar shocks."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import duckdb
import numpy as np
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.clinical import ClinicalCalendarShock, ClinicalModel
from omopsim.io import VOCABULARY_TABLES, load_parquet_into_duckdb
from omopsim.population import Population
from omopsim.site import SiteCalendarShock, SiteProfile
from omopsim.validate import validate_parquet
from omopsim.vocab import Vocab, compile_athena, core_vocab_dir


def test_m3a_spec_validation_guards() -> None:
    """Validate bounds on M3A Population, ClinicalModel, and SiteProfile extensions."""
    with pytest.raises(SpecificationError):
        Population(n=100, latent_shift=(0.0, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(SpecificationError):
        Population(n=100, latent_shift=(6.0, 0.0, 0.0, 0.0, 0.0))
    with pytest.raises(SpecificationError):
        ClinicalCalendarShock("2021-01-01", "2020-01-01", "respiratory_infection", 2.0)
    with pytest.raises(SpecificationError):
        ClinicalCalendarShock("2020-01-01", "2020-12-31", "bogus_pathway", 2.0)
    with pytest.raises(SpecificationError):
        SiteCalendarShock("2021-01-01", "2020-01-01", 0.5, 1.0)
    with pytest.raises(SpecificationError):
        replace(SiteProfile.preset("claims"), staggered_entry_fraction=0.99)
    with pytest.raises(SpecificationError):
        replace(SiteProfile.preset("claims"), coding_granularity=3.0)
    with pytest.raises(SpecificationError):
        replace(SiteProfile.preset("claims"), icd_transition_date="not-a-date")


def test_latent_shift_shifts_comorbidity_burden_and_bio_sha(tmp_path: Path) -> None:
    """Population.latent_shift shifts the 5-factor Gaussian copula and changes bio_spec_sha256."""
    s0 = osim.Simulation(
        population=Population(n=1_200, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0, negative_control_count=0
        ),
        site=SiteProfile.preset("linked"),
        dgp_version=2,
        seed=101,
    )
    s1 = osim.Simulation(
        population=Population(
            n=1_200,
            calendar=("2016-01-01", "2024-12-31"),
            latent_shift=(1.0, 0.8, 0.0, 0.0, 0.9),
        ),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0, negative_control_count=0
        ),
        site=SiteProfile.preset("linked"),
        dgp_version=2,
        seed=101,
    )
    assert s0.bio_spec_sha256() != s1.bio_spec_sha256()

    d0 = tmp_path / "base"
    d1 = tmp_path / "shifted"
    s0.generate(d0, oracle=True).close()
    s1.generate(d1, oracle=True).close()

    p0 = pq.read_table(d0 / "oracle" / "oracle_person.parquet")
    p1 = pq.read_table(d1 / "oracle" / "oracle_person.parquet")
    assert float(np.mean(p1["u1"].to_numpy()) - np.mean(p0["u1"].to_numpy())) == pytest.approx(
        1.0, abs=0.05
    )
    assert float(np.mean(p1["u2"].to_numpy()) - np.mean(p0["u2"].to_numpy())) == pytest.approx(
        0.8, abs=0.05
    )
    assert float(np.mean(p1["u5"].to_numpy()) - np.mean(p0["u5"].to_numpy())) == pytest.approx(
        0.9, abs=0.05
    )
    assert float(np.mean(p1["u3"].to_numpy()) - np.mean(p0["u3"].to_numpy())) == pytest.approx(
        0.0, abs=0.01
    )

    o0 = pq.read_table(d0 / "oracle" / "oracle_disease_onset.parquet")
    o1 = pq.read_table(d1 / "oracle" / "oracle_disease_onset.parquet")
    t2dm0 = sum(1 for c in o0["condition_concept_id"].to_pylist() if c == 201826)
    t2dm1 = sum(1 for c in o1["condition_concept_id"].to_pylist() if c == 201826)
    assert t2dm1 > t2dm0 * 1.4


def test_icd_transition_date_chronic_repeats_switch_cleanly(tmp_path: Path) -> None:
    """Chronic diagnoses first recorded pre-transition cleanly switch ICD-9->ICD-10 on repeats."""
    d = tmp_path / "icd_switch"
    site = replace(
        SiteProfile.preset("gp"),
        icd_transition_date="2015-10-01",
    )
    osim.Simulation(
        population=Population(n=800, calendar=("2013-01-01", "2018-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50, negative_control_count=0
        ),
        site=site,
        dgp_version=2,
        seed=2015,
    ).generate(d, oracle=True).close()

    report = validate_parquet(d)
    assert report.passed, f"ICD transition DQD failed: {report.failed_checks()}"

    con = load_parquet_into_duckdb(d, ":memory:")
    try:
        # Mapped chronic conditions (HTN=320128, T2DM=201826, Hyperlipid=432867) must use ONLY
        # ICD9CM strictly before 2015-10-01 and ONLY ICD10CM on/after 2015-10-01!
        bad_pre = con.execute(
            """
            SELECT COUNT(*)
            FROM main.condition_occurrence co
            JOIN main.concept sc ON co.condition_source_concept_id = sc.concept_id
            WHERE co.condition_concept_id IN (320128, 201826, 432867)
              AND co.condition_start_date < DATE '2015-10-01'
              AND sc.vocabulary_id <> 'ICD9CM'
            """
        ).fetchone()
        assert bad_pre is not None and bad_pre[0] == 0

        bad_post = con.execute(
            """
            SELECT COUNT(*)
            FROM main.condition_occurrence co
            JOIN main.concept sc ON co.condition_source_concept_id = sc.concept_id
            WHERE co.condition_concept_id IN (320128, 201826, 432867)
              AND co.condition_start_date >= DATE '2015-10-01'
              AND sc.vocabulary_id <> 'ICD10CM'
            """
        ).fetchone()
        assert bad_post is not None and bad_post[0] == 0

        # Same patient + chronic condition crossing 2015-10-01 MUST have BOTH ICD9CM & ICD10CM
        crossers = con.execute(
            """
            SELECT COUNT(*) FROM (
                SELECT co.person_id, co.condition_concept_id
                FROM main.condition_occurrence co
                JOIN main.concept sc ON co.condition_source_concept_id = sc.concept_id
                WHERE co.condition_concept_id IN (320128, 201826, 432867)
                GROUP BY co.person_id, co.condition_concept_id
                HAVING SUM(CASE WHEN sc.vocabulary_id = 'ICD9CM' THEN 1 ELSE 0 END) > 0
                   AND SUM(CASE WHEN sc.vocabulary_id = 'ICD10CM' THEN 1 ELSE 0 END) > 0
            )
            """
        ).fetchone()
        assert crossers is not None and crossers[0] > 30
    finally:
        con.close()


def test_coding_granularity_modulates_tier1_leaf_depth(tmp_path: Path) -> None:
    """coding_granularity=0.0 selects only sep=0 anchors while >1.0 favors deeper leaves."""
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
                        SELECT 40290001, 'Type 2 diabetes granular leaf sep1', 'Condition',
                               'SNOMED', 'Disorder', 'S', 'MOCK_T2_L1', '19700101', '20991231', ''
                        UNION ALL
                        SELECT 40290002, 'Type 2 diabetes granular leaf sep2', 'Condition',
                               'SNOMED', 'Disorder', 'S', 'MOCK_T2_L2', '19700101', '20991231', ''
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
                        SELECT 201826, 40290001, 1, 1
                        UNION ALL
                        SELECT 201826, 40290002, 2, 2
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
    compile_athena(csv_dir, compiled)

    d_coarse = tmp_path / "coarse"
    d_fine = tmp_path / "fine"
    pop = Population(n=800, calendar=("2016-01-01", "2024-12-31"))
    clin = ClinicalModel.general_population(background_cloud_size=20, negative_control_count=0)
    osim.Simulation(
        population=pop,
        clinical=clin,
        site=replace(SiteProfile.preset("gp"), coding_granularity=0.0),
        vocab=Vocab.athena(compiled),
        dgp_version=2,
        seed=777,
    ).generate(d_coarse, oracle=True).close()
    osim.Simulation(
        population=pop,
        clinical=clin,
        site=replace(SiteProfile.preset("ehr"), coding_granularity=1.8),
        vocab=Vocab.athena(compiled),
        dgp_version=2,
        seed=777,
    ).generate(d_fine, oracle=True).close()

    c_coarse = pq.read_table(
        d_coarse / "oracle" / "oracle_coded_event.parquet",
        columns=["condition_concept_id", "target_anchor_concept_id"],
    )
    c_fine = pq.read_table(
        d_fine / "oracle" / "oracle_coded_event.parquet",
        columns=["condition_concept_id", "target_anchor_concept_id"],
    )
    coarse_t2 = [
        cid
        for cid, anc in zip(
            c_coarse["condition_concept_id"].to_pylist(),
            c_coarse["target_anchor_concept_id"].to_pylist(),
            strict=True,
        )
        if anc == 201826
    ]
    fine_t2 = [
        cid
        for cid, anc in zip(
            c_fine["condition_concept_id"].to_pylist(),
            c_fine["target_anchor_concept_id"].to_pylist(),
            strict=True,
        )
        if anc == 201826
    ]
    assert len(coarse_t2) > 20 and len(fine_t2) > 20
    assert set(coarse_t2) == {201826}
    assert any(cid in {40290001, 40290002} for cid in fine_t2)


def test_staggered_entry_dqd_and_zero_future_death_leakage(tmp_path: Path) -> None:
    """Staggered observation entry passes DQD 100% with zero future-death leakage."""
    d_base = tmp_path / "no_stagger"
    d_stag = tmp_path / "stagger40"
    pop = Population(n=4_000, calendar=("2016-01-01", "2024-12-31"), age_dist="elderly_medicare")
    clin = ClinicalModel.general_population(background_cloud_size=20, negative_control_count=0)

    s_base = osim.Simulation(
        population=pop,
        clinical=clin,
        site=SiteProfile.preset("claims"),
        dgp_version=2,
        seed=4242,
    )
    s_stag = osim.Simulation(
        population=pop,
        clinical=clin,
        site=replace(SiteProfile.preset("claims"), staggered_entry_fraction=0.40),
        dgp_version=2,
        seed=4242,
    )
    assert s_base.bio_spec_sha256() == s_stag.bio_spec_sha256()

    s_base.generate(d_base, oracle=True).close()
    s_stag.generate(d_stag, oracle=True).close()

    report = validate_parquet(d_stag)
    assert report.passed, f"Staggered entry DQD failed: {report.failed_checks()}"

    # Layer-1 oracle_person stays identical (all 4,000 latent biological patients preserved)
    assert pq.read_table(d_base / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(d_stag / "oracle" / "oracle_person.parquet")
    )

    con = load_parquet_into_duckdb(d_stag, ":memory:")
    try:
        # Staggered fraction of observed entrants starting strictly after 2016-01-01
        row = con.execute(
            """
            WITH first_op AS (
                SELECT person_id, MIN(observation_period_start_date) AS first_start
                FROM main.observation_period
                GROUP BY person_id
            )
            SELECT
                COUNT(*) AS n_obs,
                SUM(CASE WHEN first_start > DATE '2016-01-01' THEN 1 ELSE 0 END) AS n_staggered
            FROM first_op
            """
        ).fetchone()
        assert row is not None
        n_obs, n_stag = int(row[0]), int(row[1])
        assert 0.25 < (n_stag / n_obs) < 0.45

        # Zero future-death leakage: among patients alive & enrolled on 2019-01-01,
        # 2-year mortality must NOT differ between baseline entrants and staggered entrants!
        mort = con.execute(
            """
            WITH first_op AS (
                SELECT
                    op.person_id,
                    MIN(op.observation_period_start_date) AS first_start
                FROM main.observation_period op
                GROUP BY op.person_id
            ),
            at_risk AS (
                SELECT
                    f.person_id,
                    CASE WHEN f.first_start = DATE '2016-01-01' THEN 'baseline' ELSE 'staggered' END
                        AS grp,
                    CASE
                        WHEN o.true_death_date IS NOT NULL
                         AND o.true_death_date > DATE '2019-01-01'
                         AND o.true_death_date <= DATE '2021-01-01'
                        THEN 1 ELSE 0
                    END AS died_2yr
                FROM first_op f
                JOIN oracle.oracle_person o ON f.person_id = o.person_id
                WHERE f.first_start <= DATE '2019-01-01'
                  AND (o.true_death_date IS NULL OR o.true_death_date > DATE '2019-01-01')
            )
            SELECT grp, COUNT(*) AS n, SUM(died_2yr) AS deaths
            FROM at_risk
            GROUP BY grp
            """
        ).fetchall()
    finally:
        con.close()

    m = {g: (int(n), int(d)) for g, n, d in mort}
    assert "baseline" in m and "staggered" in m
    n_b, d_b = m["baseline"]
    n_s, d_s = m["staggered"]
    p_b = d_b / n_b
    p_s = d_s / n_s
    se = math.sqrt(p_b * (1.0 - p_b) * (1.0 / n_b + 1.0 / n_s))
    assert abs(p_b - p_s) < 4.0 * max(se, 1e-4), (
        f"Future mortality leaked into entry date: baseline={p_b:.4f} vs staggered={p_s:.4f}"
    )


def test_calendar_shocks_layer2_visit_drop_and_layer1_hazard_surge(tmp_path: Path) -> None:
    """Layer-2 calendar shock cuts visits without changing Layer-1; Layer-1 shock lifts risk."""
    pop = Population(n=1_200, calendar=("2018-01-01", "2022-12-31"))
    clin_base = ClinicalModel.general_population(background_cloud_size=0, negative_control_count=0)
    site_base = SiteProfile.preset("gp")
    site_lockdown = site_base.with_calendar_shocks(
        SiteCalendarShock(
            "2020-03-01", "2020-12-31", visit_rate_multiplier=0.20, ascertainment_multiplier=0.50
        )
    )

    sim_base = osim.Simulation(
        population=pop, clinical=clin_base, site=site_base, dgp_version=2, seed=2020
    )
    sim_lock = osim.Simulation(
        population=pop, clinical=clin_base, site=site_lockdown, dgp_version=2, seed=2020
    )
    assert sim_base.bio_spec_sha256() == sim_lock.bio_spec_sha256()

    d_base = tmp_path / "base"
    d_lock = tmp_path / "lockdown"
    sim_base.generate(d_base, oracle=True).close()
    sim_lock.generate(d_lock, oracle=True).close()

    assert pq.read_table(d_base / "oracle" / "oracle_person.parquet").equals(
        pq.read_table(d_lock / "oracle" / "oracle_person.parquet")
    )

    def _op_visits_2020(root: Path) -> int:
        c = load_parquet_into_duckdb(root, ":memory:")
        try:
            r = c.execute(
                """
                SELECT COUNT(*) FROM main.visit_occurrence
                WHERE visit_concept_id = 9202
                  AND visit_start_date BETWEEN DATE '2020-03-01' AND DATE '2020-12-31'
                """
            ).fetchone()
            return int(r[0]) if r is not None else 0
        finally:
            c.close()

    v_base = _op_visits_2020(d_base)
    v_lock = _op_visits_2020(d_lock)
    assert v_base > 200
    assert v_lock < v_base * 0.65

    # Layer-1 clinical calendar shock increases AMI hazard during 2020-2021
    clin_surge = ClinicalModel.general_population(
        background_cloud_size=0,
        negative_control_count=0,
        calendar_shocks=(
            ClinicalCalendarShock("2020-01-01", "2021-12-31", "cardiometabolic_renal", 3.5),
        ),
    )
    sim_surge = osim.Simulation(
        population=pop, clinical=clin_surge, site=site_base, dgp_version=2, seed=2020
    )
    assert sim_surge.bio_spec_sha256() != sim_base.bio_spec_sha256()
    d_surge = tmp_path / "surge"
    with (
        sim_surge.generate(d_surge, oracle=True) as run_s,
        sim_base.generate(tmp_path / "base2", oracle=True) as run_b,
    ):
        c_s = run_s.to_duckdb(":memory:")
        c_b = run_b.to_duckdb(":memory:")
        try:
            ami_s = c_s.execute(
                """
                SELECT COUNT(*) FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = 312327
                  AND true_onset_date BETWEEN DATE '2020-01-01' AND DATE '2021-12-31'
                """
            ).fetchone()
            ami_b = c_b.execute(
                """
                SELECT COUNT(*) FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = 312327
                  AND true_onset_date BETWEEN DATE '2020-01-01' AND DATE '2021-12-31'
                """
            ).fetchone()
            assert ami_s is not None and ami_b is not None
            assert int(ami_s[0]) > int(ami_b[0]) * 1.8
        finally:
            c_s.close()
            c_b.close()

        # Verify Oracle true_risk reflects the exact clinical calendar shock!
        coh = {"person_id": list(range(1, 201)), "index_date": ["2020-01-01"] * 200}
        r_s = run_s.oracle.predict_risk(coh, outcome="ami", horizon_days=730)
        r_b = run_b.oracle.predict_risk(coh, outcome="ami", horizon_days=730)
        assert float(np.mean(r_s["true_risk"].to_numpy())) > (
            float(np.mean(r_b["true_risk"].to_numpy())) * 2.2
        )


def test_m3a_config_roundtrip(tmp_path: Path) -> None:
    """Shareable config round-trips latent_shift, staggered entry, ICD date, granularity, shocks."""
    sim = osim.Simulation(
        population=Population(
            n=150,
            calendar=("2014-01-01", "2021-12-31"),
            latent_shift=(0.2, -0.1, 0.0, 0.3, 0.4),
        ),
        clinical=ClinicalModel.general_population(
            background_cloud_size=50,
            calendar_shocks=(
                ClinicalCalendarShock("2020-03-01", "2020-12-31", "respiratory_infection", 2.0),
            ),
        ),
        site=replace(
            SiteProfile.preset("claims"),
            staggered_entry_fraction=0.35,
            icd_transition_date="2015-10-01",
            coding_granularity=0.75,
            calendar_shocks=(SiteCalendarShock("2020-03-15", "2020-06-30", 0.4, 0.8),),
        ),
        dgp_version=2,
        seed=808,
    )
    cfg = tmp_path / "m3a.json"
    sim.to_config(cfg)
    reloaded = osim.Simulation.from_config(cfg)
    assert reloaded.fingerprint() == sim.fingerprint()
    assert reloaded.bio_spec_sha256() == sim.bio_spec_sha256()
    assert reloaded.population.latent_shift == (0.2, -0.1, 0.0, 0.3, 0.4)
    assert reloaded.site.staggered_entry_fraction == 0.35
    assert reloaded.site.icd_transition_date == "2015-10-01"
    assert reloaded.site.coding_granularity == 0.75
    assert len(reloaded.site.calendar_shocks) == 1
    assert len(reloaded.clinical.calendar_shocks) == 1
