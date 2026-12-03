"""M5-A tests for the lean opt-in InpatientModule (MAR 32818, daily IP labs, 30d readmissions)."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

from omopsim import (
    ClinicalModel,
    InpatientConfig,
    Population,
    Simulation,
    SiteProfile,
    SpecificationError,
    validate_parquet,
)


def _total_clinical_rows(cdm_dir: Path) -> int:
    tables = (
        "person",
        "observation_period",
        "visit_occurrence",
        "visit_detail",
        "condition_occurrence",
        "condition_era",
        "drug_exposure",
        "drug_era",
        "measurement",
        "observation",
        "procedure_occurrence",
        "death",
    )
    return sum(pq.read_metadata(cdm_dir / f"{t}.parquet").num_rows for t in tables)


def test_inpatient_disabled_by_default_zero_regression(tmp_path: Path) -> None:
    pop = Population(n=600, age_dist="elderly_medicare")
    clin = ClinicalModel.general_population()
    base_site = SiteProfile.preset("ehr")
    explicit_off = SiteProfile.preset("ehr").with_inpatient(InpatientConfig.disabled())

    r_base = Simulation(pop, clin, base_site, seed=71).generate(tmp_path / "base")
    r_off = Simulation(pop, clin, explicit_off, seed=71).generate(tmp_path / "off")

    assert r_base.fingerprint == r_off.fingerprint
    assert r_base.oracle is not None and r_off.oracle is not None
    assert r_base.oracle.bio_spec_sha256() == r_off.oracle.bio_spec_sha256()
    for tbl in ("visit_occurrence", "visit_detail", "drug_exposure", "measurement"):
        assert pq.read_table(r_base.parquet_dir / "cdm" / f"{tbl}.parquet").equals(
            pq.read_table(r_off.parquet_dir / "cdm" / f"{tbl}.parquet")
        )


def test_inpatient_mar_daily_labs_readmissions_overhead_and_dqd(tmp_path: Path) -> None:
    pop = Population(n=1_500, age_dist="elderly_medicare")
    clin = ClinicalModel.general_population()
    site_base = SiteProfile.preset("ehr")
    site_ip = SiteProfile.preset("ehr").with_inpatient(InpatientConfig.realistic())

    r_base = Simulation(pop, clin, site_base, seed=81).generate(tmp_path / "base")
    r_ip = Simulation(pop, clin, site_ip, seed=81).generate(tmp_path / "ip")
    r_ip_v55 = Simulation(pop, clin, site_ip, seed=81, cdm_version="5.5").generate(
        tmp_path / "ip_v55"
    )

    # Layer-1 biology is 100% invariant (InpatientModule is purely a Layer-2 hospital EHR lens!)
    assert r_base.oracle is not None and r_ip.oracle is not None
    assert r_base.oracle.bio_spec_sha256() == r_ip.oracle.bio_spec_sha256()

    # Lean row overhead (~1.05x-1.30x, never waveform bloat)
    cdm_base = r_base.parquet_dir / "cdm"
    cdm_ip = r_ip.parquet_dir / "cdm"
    rows_base = _total_clinical_rows(cdm_base)
    rows_ip = _total_clinical_rows(cdm_ip)
    overhead = rows_ip / rows_base
    assert 1.01 < overhead < 1.35, f"unexpected inpatient row overhead: {overhead:.3f}x"

    # 100% OHDSI DQD compliance on BOTH CDM v5.4 and CDM v5.5
    dqd_54 = validate_parquet(r_ip.parquet_dir)
    assert dqd_54.passed, [c for c in dqd_54.checks if not c.passed]
    dqd_55 = validate_parquet(r_ip_v55.parquet_dir)
    assert dqd_55.passed, [c for c in dqd_55.checks if not c.passed]

    con = duckdb.connect(":memory:")
    try:
        ip_dir = str(cdm_ip)
        base_dir = str(cdm_base)

        # 1. Inpatient MAR (drug_type_concept_id = 32818) linked to visit_occurrence & visit_detail
        mar_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_mar,
                SUM(CASE WHEN d.days_supply = 1 THEN 1 ELSE 0 END) AS n_ds1,
                SUM(CASE WHEN d.drug_exposure_start_date = d.drug_exposure_end_date
                         THEN 1 ELSE 0 END) AS n_same_day,
                SUM(CASE WHEN d.visit_occurrence_id IS NOT NULL
                          AND d.visit_detail_id IS NOT NULL
                         THEN 1 ELSE 0 END) AS n_linked,
                SUM(CASE WHEN d.drug_exposure_start_date < vd.visit_detail_start_date
                           OR d.drug_exposure_end_date > vd.visit_detail_end_date
                         THEN 1 ELSE 0 END) AS n_outside_vd
            FROM read_parquet('{ip_dir}/drug_exposure.parquet') d
            LEFT JOIN read_parquet('{ip_dir}/visit_detail.parquet') vd
              ON vd.visit_detail_id = d.visit_detail_id
            WHERE d.drug_type_concept_id = 32818
            """
        ).fetchone()
        assert mar_stats is not None
        n_mar, n_ds1, n_same_day, n_linked, n_outside_vd = mar_stats
        assert n_mar > 200
        assert n_ds1 == n_mar
        assert n_same_day == n_mar
        assert n_linked == n_mar
        assert n_outside_vd == 0

        # Baseline EHR without InpatientConfig has zero 32818 MAR rows
        n_mar_base = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{base_dir}/drug_exposure.parquet') "
            f"WHERE drug_type_concept_id = 32818"
        ).fetchone()
        assert n_mar_base is not None and n_mar_base[0] == 0

        # 2. Daily inpatient labs increase inpatient measurement density cleanly
        ip_labs_base = con.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{base_dir}/measurement.parquet') m
            JOIN read_parquet('{base_dir}/visit_occurrence.parquet') v
              ON v.visit_occurrence_id = m.visit_occurrence_id
            WHERE v.visit_concept_id = 9201
            """
        ).fetchone()
        ip_labs_enr = con.execute(
            f"""
            SELECT COUNT(*) FROM read_parquet('{ip_dir}/measurement.parquet') m
            JOIN read_parquet('{ip_dir}/visit_occurrence.parquet') v
              ON v.visit_occurrence_id = m.visit_occurrence_id
            WHERE v.visit_concept_id = 9201
            """
        ).fetchone()
        assert ip_labs_base is not None and ip_labs_enr is not None
        assert ip_labs_enr[0] > ip_labs_base[0] * 2

        # 3. 30-day readmissions occur in 1..=30d after index discharge and scale with multiplier
        readmit_row = con.execute(
            f"""
            WITH ip_v AS (
                SELECT
                    person_id,
                    visit_start_date,
                    visit_end_date,
                    LAG(visit_end_date) OVER (
                        PARTITION BY person_id ORDER BY visit_start_date, visit_end_date
                    ) AS prev_end
                FROM read_parquet('{ip_dir}/visit_occurrence.parquet')
                WHERE visit_concept_id = 9201
            )
            SELECT
                COUNT(*) AS n_ip,
                SUM(CASE WHEN prev_end IS NOT NULL
                          AND DATE_DIFF('day', prev_end, visit_start_date) BETWEEN 1 AND 30
                         THEN 1 ELSE 0 END) AS n_readmit_30d
            FROM ip_v
            """
        ).fetchone()
        assert readmit_row is not None
        n_ip_stays, n_readmit_30d = readmit_row
        assert n_ip_stays > 300
        assert n_readmit_30d >= 30
    finally:
        con.close()


def test_inpatient_readmission_multiplier_monotonic_and_config_roundtrip(tmp_path: Path) -> None:
    pop = Population(n=1_200, age_dist="elderly_medicare")
    clin = ClinicalModel.general_population()

    def count_30d_readmits(mult: float, tag: str) -> int:
        site = SiteProfile.preset("ehr").with_inpatient(
            InpatientConfig(
                enabled=True,
                inpatient_mar_enabled=False,
                daily_ip_labs_enabled=False,
                readmission_30d_enabled=mult > 0.0,
                readmission_30d_rate_multiplier=mult,
            )
        )
        run = Simulation(pop, clin, site, seed=91).generate(tmp_path / tag)
        con = duckdb.connect(":memory:")
        try:
            row = con.execute(
                f"""
                WITH ip_v AS (
                    SELECT
                        person_id,
                        visit_start_date,
                        LAG(visit_end_date) OVER (
                            PARTITION BY person_id ORDER BY visit_start_date, visit_end_date
                        ) AS prev_end
                    FROM read_parquet('{run.parquet_dir / "cdm"}/visit_occurrence.parquet')
                    WHERE visit_concept_id = 9201
                )
                SELECT COALESCE(SUM(
                    CASE WHEN prev_end IS NOT NULL
                          AND DATE_DIFF('day', prev_end, visit_start_date) BETWEEN 1 AND 30
                         THEN 1 ELSE 0 END
                ), 0) FROM ip_v
                """
            ).fetchone()
            assert row is not None
            return int(row[0])
        finally:
            con.close()

    r0 = count_30d_readmits(0.0, "m0")
    r1 = count_30d_readmits(1.0, "m1")
    r2 = count_30d_readmits(2.5, "m25")
    assert r0 < r1 < r2

    # Validation guard
    with pytest.raises(SpecificationError):
        InpatientConfig(enabled=True, readmission_30d_rate_multiplier=-0.1)
    with pytest.raises(SpecificationError):
        InpatientConfig(enabled=True, readmission_30d_rate_multiplier=6.0)

    # JSON & TOML config round-trip
    sim = Simulation(
        pop,
        clin,
        SiteProfile.preset("ehr").with_inpatient(
            InpatientConfig.realistic(readmission_30d_rate_multiplier=1.75)
        ),
        seed=91,
    )
    json_path = tmp_path / "ip.json"
    toml_path = tmp_path / "ip.toml"
    sim.to_config(json_path)
    sim.to_config(toml_path)
    sim_j = Simulation.from_config(json_path)
    sim_t = Simulation.from_config(toml_path)
    assert sim_j.fingerprint() == sim.fingerprint()
    assert sim_t.fingerprint() == sim.fingerprint()
    assert sim_j.site.inpatient.enabled is True
    assert sim_t.site.inpatient.readmission_30d_rate_multiplier == 1.75
