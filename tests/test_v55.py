from __future__ import annotations

from pathlib import Path
from typing import cast

import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._cli import main as cli_main
from omopsim._errors import SpecificationError
from omopsim.io import CdmVersion
from omopsim.site import SitePresetName


@pytest.mark.parametrize("profile", ["gp", "claims", "ehr", "linked"])
def test_v55_all_profiles_validate_and_match_official_ddl_columns(
    tmp_path: Path, profile: SitePresetName
) -> None:
    out_dir = tmp_path / f"v55_{profile}"
    sim = osim.Simulation(
        population=osim.Population(n=400, calendar=("2016-01-01", "2024-12-31")),
        site=osim.SiteProfile.preset(profile),
        cdm_version="5.5",
        seed=42,
        chunk_size=128,
    )
    run = sim.generate(out_dir, oracle=True, num_threads=2)

    report = osim.validate_parquet(out_dir, cdm_version="5.5")
    assert report.passed, f"v5.5 Parquet validation failed for {profile}: {report.failed_checks()}"

    # Exact column lists and ordering matching OHDSI CommonDataModel v5.5 DDL
    cdm_dir = out_dir / "cdm"
    assert pq.read_schema(cdm_dir / "cdm_source.parquet").names == [
        "cdm_source_name",
        "cdm_source_abbreviation",
        "cdm_holder",
        "source_description",
        "source_documentation_reference",
        "cdm_etl_reference",
        "source_release_date",
        "cdm_release_identifier",
        "cdm_release_date",
        "cdm_version",
        "cdm_version_concept_id",
        "vocabulary_version",
    ]
    assert pq.read_schema(cdm_dir / "measurement.parquet").names == [
        "measurement_id",
        "person_id",
        "measurement_concept_id",
        "measurement_date",
        "measurement_datetime",
        "measurement_time",
        "measurement_type_concept_id",
        "operator_concept_id",
        "value_as_number",
        "value_as_concept_id",
        "unit_concept_id",
        "range_low",
        "range_high",
        "provider_id",
        "visit_occurrence_id",
        "visit_detail_id",
        "measurement_source_value",
        "measurement_source_concept_id",
        "unit_source_value",
        "unit_source_concept_id",
        "value_source_value",
        "value_as_source_concept_id",
        "measurement_event_id",
        "meas_event_field_concept_id",
    ]
    assert pq.read_schema(cdm_dir / "observation.parquet").names == [
        "observation_id",
        "person_id",
        "observation_concept_id",
        "observation_date",
        "observation_datetime",
        "observation_type_concept_id",
        "value_as_number",
        "value_as_string",
        "value_as_concept_id",
        "value_as_date",
        "qualifier_concept_id",
        "unit_concept_id",
        "provider_id",
        "visit_occurrence_id",
        "visit_detail_id",
        "observation_source_value",
        "observation_source_concept_id",
        "unit_source_value",
        "unit_source_concept_id",
        "qualifier_source_value",
        "value_source_value",
        "value_as_source_concept_id",
        "observation_event_id",
        "obs_event_field_concept_id",
    ]
    assert pq.read_schema(cdm_dir / "specimen.parquet").names == [
        "specimen_id",
        "person_id",
        "specimen_concept_id",
        "specimen_type_concept_id",
        "specimen_date",
        "specimen_datetime",
        "quantity",
        "unit_concept_id",
        "anatomic_site_concept_id",
        "disease_status_concept_id",
        "specimen_source_id",
        "specimen_source_value",
        "unit_source_value",
        "anatomic_site_source_value",
        "disease_status_source_value",
        "visit_occurrence_id",
        "visit_detail_id",
    ]
    assert pq.read_schema(cdm_dir / "pack_content.parquet").names == [
        "pack_concept_id",
        "drug_concept_id",
        "amount",
        "box_size",
    ]
    assert pq.read_schema(cdm_dir / "concept_metadata.parquet").names == [
        "concept_id",
        "concept_category",
        "reuse_status",
    ]
    assert pq.read_schema(cdm_dir / "concept_relationship_metadata.parquet").names == [
        "concept_id_1",
        "concept_id_2",
        "relationship_id",
        "relationship_predicate_id",
        "relationship_group",
        "mapping_source",
        "confidence",
        "mapping_tool",
        "mapper",
        "reviewer",
    ]

    db_path = tmp_path / f"v55_{profile}.duckdb"
    con = run.to_duckdb(db_path, materialize=True)
    try:
        db_report = osim.validate_duckdb(con)
        assert db_report.passed, f"v5.5 DuckDB validation failed: {db_report.failed_checks()}"
        src_row = con.execute(
            "SELECT cdm_version, cdm_version_concept_id, cdm_release_identifier "
            "FROM main.cdm_source"
        ).fetchone()
        assert src_row is not None
        assert src_row[0] == "v5.5"
        assert src_row[1] == 902984
        assert isinstance(src_row[2], str) and src_row[2].startswith("omopsim-")
    finally:
        con.close()


def test_v54_and_v55_produce_identical_clinical_events_for_same_seed(tmp_path: Path) -> None:
    pop = osim.Population(n=250, calendar=("2016-01-01", "2024-12-31"))
    d54 = tmp_path / "v54"
    d55 = tmp_path / "v55"
    osim.Simulation(population=pop, cdm_version="5.4", seed=77).generate(d54, num_threads=2)
    osim.Simulation(population=pop, cdm_version="5.5", seed=77).generate(d55, num_threads=2)

    # v5.4 must NOT contain v5.5-only vocabulary tables
    assert not (d54 / "cdm" / "pack_content.parquet").exists()
    assert (d55 / "cdm" / "pack_content.parquet").exists()

    # Unchanged tables must be bit-for-bit identical across v5.4 and v5.5
    for tbl in (
        "person",
        "observation_period",
        "visit_occurrence",
        "condition_occurrence",
        "drug_exposure",
        "drug_era",
        "death",
    ):
        t54 = pq.read_table(d54 / "cdm" / f"{tbl}.parquet")
        t55 = pq.read_table(d55 / "cdm" / f"{tbl}.parquet")
        assert t54.equals(t55), f"Clinical table {tbl} differed between v5.4 and v5.5"

    # Shared columns on measurement & observation must match identically
    for tbl in ("measurement", "observation"):
        t54 = pq.read_table(d54 / "cdm" / f"{tbl}.parquet")
        t55 = pq.read_table(d55 / "cdm" / f"{tbl}.parquet")
        assert t55.select(t54.column_names).equals(t54)


def test_v55_cli_and_invalid_version_rejected(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_v55"
    assert (
        cli_main(
            [
                "generate",
                "--profile",
                "gp",
                "--n",
                "200",
                "--cdm-version",
                "5.5",
                "--seed",
                "42",
                "--out",
                str(out_dir),
            ]
        )
        == 0
    )
    assert cli_main(["validate", str(out_dir)]) == 0
    assert cli_main(["inspect-spec", "--cdm-version", "5.5"]) == 0

    with pytest.raises(SpecificationError, match="cdm_version"):
        osim.Simulation(cdm_version=cast(CdmVersion, "5.3"))
