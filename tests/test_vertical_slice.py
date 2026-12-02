from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim.site import SitePresetName


@pytest.mark.parametrize("profile", ["gp", "claims", "ehr", "linked"])
def test_all_site_profiles_pass_omop_v54_validation(
    tmp_path: Path, profile: SitePresetName
) -> None:
    out_dir = tmp_path / f"sim_{profile}"
    sim = osim.Simulation(
        population=osim.Population(n=600, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(),
        site=osim.SiteProfile.preset(profile),
        vocab=osim.Vocab.core(),
        seed=42,
        chunk_size=128,
    )
    run = sim.generate(out_dir, oracle=True, num_threads=2)
    assert run.row_counts["person"] == 600
    assert run.row_counts["observation_period"] >= 600
    assert run.row_counts["visit_occurrence"] > 600
    assert run.row_counts["condition_occurrence"] > 0
    assert run.row_counts["condition_era"] > 0
    assert run.row_counts["drug_exposure"] > 0
    assert run.row_counts["drug_era"] > 0
    assert run.row_counts["measurement"] > 0

    report = osim.validate_parquet(out_dir)
    assert report.passed, f"Validation failed for {profile}: {report.failed_checks()}"

    # Verify DuckDB materialization keeps cdm and oracle cleanly separated
    db_path = tmp_path / f"sim_{profile}.duckdb"
    con = run.to_duckdb(db_path, materialize=True)
    try:
        db_report = osim.validate_duckdb(con)
        assert db_report.passed, f"DuckDB validation failed: {db_report.failed_checks()}"

        main_tables = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        oracle_tables = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'oracle'"
            ).fetchall()
        }
        results_tables = {
            r[0]
            for r in con.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'results'"
            ).fetchall()
        }
        assert "person" in main_tables
        assert "cdm_source" in main_tables
        assert "fact_relationship" in main_tables
        assert "source_to_concept_map" in main_tables
        assert "oracle_person" not in main_tables
        assert {"cohort", "cohort_definition"} <= results_tables
        assert {
            "oracle_person",
            "oracle_disease_onset",
            "oracle_treatment",
            "oracle_metadata",
        } <= oracle_tables
    finally:
        con.close()


def test_bit_for_bit_thread_invariance_and_prefix_stability(tmp_path: Path) -> None:
    sim_large = osim.Simulation(
        population=osim.Population(n=250, calendar=("2016-01-01", "2024-12-31")),
        site=osim.SiteProfile.preset("gp"),
        seed=1337,
        chunk_size=64,
    )
    dir_t1 = tmp_path / "t1"
    dir_t4 = tmp_path / "t4"
    sim_large.generate(dir_t1, oracle=True, num_threads=1)
    sim_large.generate(dir_t4, oracle=True, num_threads=4)

    tables_to_check = (
        "person",
        "observation_period",
        "death",
        "visit_occurrence",
        "condition_occurrence",
        "condition_era",
        "drug_exposure",
        "drug_era",
        "measurement",
    )
    for tbl in tables_to_check:
        t1 = pq.read_table(dir_t1 / "cdm" / f"{tbl}.parquet")
        t4 = pq.read_table(dir_t4 / "cdm" / f"{tbl}.parquet")
        assert t1.equals(t4), f"Thread invariance violated on {tbl}"

    # Prefix stability across chunk boundaries: N=90 (2 chunks) vs N=250 (4 chunks)
    sim_small = osim.Simulation(
        population=osim.Population(n=90, calendar=("2016-01-01", "2024-12-31")),
        site=osim.SiteProfile.preset("gp"),
        seed=1337,
        chunk_size=64,
    )
    dir_small = tmp_path / "small"
    sim_small.generate(dir_small, oracle=True, num_threads=2)

    for tbl in tables_to_check:
        t_small = pq.read_table(dir_small / "cdm" / f"{tbl}.parquet")
        t_large = pq.read_table(dir_t1 / "cdm" / f"{tbl}.parquet")
        # Every table row for person_id <= 90 must match identically including sequential PKs & FKs!
        n_rows = t_small.num_rows
        assert t_large.slice(0, n_rows).equals(t_small), f"Prefix stability violated on {tbl}"


def test_cross_site_lens_shares_identical_latent_biology(tmp_path: Path) -> None:
    pop = osim.Population(n=800, calendar=("2016-01-01", "2024-12-31"))
    clin = osim.ClinicalModel.general_population()

    gp_dir = tmp_path / "gp"
    claims_dir = tmp_path / "claims"
    osim.Simulation(
        population=pop, clinical=clin, site=osim.SiteProfile.preset("gp"), seed=99
    ).generate(gp_dir, oracle=True)
    osim.Simulation(
        population=pop, clinical=clin, site=osim.SiteProfile.preset("claims"), seed=99
    ).generate(claims_dir, oracle=True)

    # Layer-1 oracle_person must be bit-for-bit identical across site profiles!
    gp_oracle = pq.read_table(gp_dir / "oracle" / "oracle_person.parquet")
    claims_oracle = pq.read_table(claims_dir / "oracle" / "oracle_person.parquet")
    assert gp_oracle.equals(claims_oracle)

    # Layer-2 observation lens must produce distinct real-world lab completeness & death capture
    gp_meas = pq.read_table(gp_dir / "cdm" / "measurement.parquet")
    cl_meas = pq.read_table(claims_dir / "cdm" / "measurement.parquet")
    gp_non_null = 1.0 - gp_meas["value_as_number"].null_count / max(gp_meas.num_rows, 1)
    cl_non_null = 1.0 - cl_meas["value_as_number"].null_count / max(cl_meas.num_rows, 1)
    assert gp_non_null > 0.80
    assert cl_non_null < 0.30

    gp_deaths = pq.read_table(gp_dir / "cdm" / "death.parquet").num_rows
    cl_deaths = pq.read_table(claims_dir / "cdm" / "death.parquet").num_rows
    assert gp_deaths > cl_deaths


def test_beats_eunomia_defects_and_cli_roundtrip(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    db_path = tmp_path / "cli_out.duckdb"
    assert (
        cli_main(
            [
                "generate",
                "--profile",
                "gp",
                "--n",
                "1200",
                "--seed",
                "42",
                "--out",
                str(out_dir),
                "--duckdb",
                str(db_path),
            ]
        )
        == 0
    )
    assert cli_main(["validate", str(out_dir)]) == 0

    import duckdb

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        # Realistic adult age spread (unlike Eunomia's 100% aged 30-49)
        age_bands = con.execute(
            """
            SELECT
                SUM(CASE WHEN 2016 - year_of_birth < 30 THEN 1 ELSE 0 END),
                SUM(CASE WHEN 2016 - year_of_birth >= 65 THEN 1 ELSE 0 END)
            FROM person
            """
        ).fetchone()
        assert age_bands is not None
        assert age_bands[0] > 50 and age_bands[1] > 100

        # Non-empty death, care_site, provider, location, OP + IP visits
        for tbl in ("death", "care_site", "provider", "location"):
            cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
            assert cnt is not None and cnt[0] > 0

        visits = {
            r[0]: r[1]
            for r in con.execute(
                "SELECT visit_concept_id, COUNT(*) FROM visit_occurrence GROUP BY 1"
            ).fetchall()
        }
        assert visits.get(9202, 0) > 0  # Outpatient
        assert visits.get(9201, 0) > 0  # Inpatient

        # Celecoxib drug_era (1118084) and GI bleed (192671) both populated
        cel = con.execute(
            "SELECT COUNT(*) FROM drug_era WHERE drug_concept_id = 1118084"
        ).fetchone()
        gib = con.execute(
            "SELECT COUNT(*) FROM condition_occurrence WHERE condition_concept_id = 192671"
        ).fetchone()
        assert cel is not None and cel[0] > 20
        assert gib is not None and gib[0] > 20
    finally:
        con.close()
