"""M1B & M1C tests: DuckDB Achilles scaffolding and curated CIRCE cohorts."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import duckdb
import pytest

import omopsim as osim
from omopsim.cohorts import (
    cohort_manifest,
    cohorts_dir,
    list_cohorts,
    load_cohort_dict,
    load_cohort_json,
)
from omopsim.io import ACHILLES_TABLES, load_parquet_into_duckdb
from omopsim.vocab import core_vocab_dir

_EXPECTED_COHORTS: tuple[str, ...] = (
    "nsaid_new_users",
    "celecoxib_new_users",
    "non_selective_nsaid_new_users",
    "afib_new_diagnosis",
    "t2dm_new_diagnosis",
    "gi_bleed_all",
    "gi_bleed_inpatient",
    "ami_all",
    "ischemic_stroke_all",
    "all_cause_death",
)

_EXPECTED_ACHILLES_COLUMNS: dict[str, list[str]] = {
    "achilles_analysis": [
        "analysis_id",
        "analysis_name",
        "stratum_1_name",
        "stratum_2_name",
        "stratum_3_name",
        "stratum_4_name",
        "stratum_5_name",
        "is_default",
        "category",
    ],
    "achilles_results": [
        "analysis_id",
        "stratum_1",
        "stratum_2",
        "stratum_3",
        "stratum_4",
        "stratum_5",
        "count_value",
    ],
    "achilles_results_dist": [
        "analysis_id",
        "stratum_1",
        "stratum_2",
        "stratum_3",
        "stratum_4",
        "stratum_5",
        "count_value",
        "min_value",
        "max_value",
        "avg_value",
        "stdev_value",
        "median_value",
        "p10_value",
        "p25_value",
        "p75_value",
        "p90_value",
    ],
}


def test_duckdb_achilles_table_scaffolding(tmp_path: Path) -> None:
    """init_achilles_tables creates exact Achilles 1.7.2 lowercase schemas in results_schema."""
    sim = osim.Simulation(
        population=osim.Population(n=50),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        seed=42,
    )
    pq_dir = tmp_path / "pq_ddb"
    with sim.generate(pq_dir, oracle=False) as run:
        # Default False omits Achilles tables
        con_default = run.to_duckdb(":memory:", materialize=False)
        try:
            res_tables = {
                row[0]
                for row in con_default.execute(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'results'"
                ).fetchall()
            }
            assert {"cohort", "cohort_definition"}.issubset(res_tables)
            assert res_tables.isdisjoint(set(ACHILLES_TABLES))
        finally:
            con_default.close()

        # init_achilles_tables=True creates all 3 lowercase Achilles tables on file DB
        ddb_file = tmp_path / "with_achilles.duckdb"
        con_ach = run.to_duckdb(ddb_file, materialize=True, init_achilles_tables=True)
        try:
            for ach_tbl, expected_cols in _EXPECTED_ACHILLES_COLUMNS.items():
                cols = [
                    row[0]
                    for row in con_ach.execute(
                        "SELECT column_name FROM information_schema.columns "
                        "WHERE table_schema = 'results' AND table_name = ? "
                        "ORDER BY ordinal_position",
                        [ach_tbl],
                    ).fetchall()
                ]
                assert cols == expected_cols
        finally:
            con_ach.close()

        # Works when cohort_schema == cdm_schema ("main") too
        con_main = run.to_duckdb(
            ":memory:", cohort_schema="main", init_achilles_tables=True, materialize=False
        )
        try:
            main_tables = {
                row[0]
                for row in con_main.execute(
                    "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
                ).fetchall()
            }
            assert set(ACHILLES_TABLES).issubset(main_tables)
        finally:
            con_main.close()

        # Fails loudly if init_achilles_tables=True with cohort_schema=None
        with pytest.raises(osim.SpecificationError, match="cohort_schema"):
            load_parquet_into_duckdb(
                pq_dir, ":memory:", cohort_schema=None, init_achilles_tables=True
            )


def test_curated_circe_cohorts_schema_and_tier0_vocab_integrity() -> None:
    """All 10 curated ATLAS CIRCE JSON cohorts are valid, clean-room, and exist in Tier-0 vocab."""
    assert list_cohorts() == _EXPECTED_COHORTS
    manifest = cohort_manifest()
    assert len(manifest) == 10
    assert [m.cohort_id for m in manifest] == list(range(1, 11))

    # Top-level package re-exports match submodule
    assert osim.list_cohorts() == _EXPECTED_COHORTS
    assert osim.cohorts_dir() == cohorts_dir()

    # Exact 10 JSON files on disk
    disk_files = sorted(p.name for p in cohorts_dir().glob("*.json"))
    assert disk_files == sorted(m.filename for m in manifest)

    # Load Tier-0 concept table to verify every referenced concept_id
    con = duckdb.connect(":memory:")
    try:
        c_path = str((core_vocab_dir() / "concept.parquet").resolve()).replace("'", "''")
        concept_rows = con.execute(
            f"SELECT concept_id, domain_id, vocabulary_id, standard_concept "
            f"FROM read_parquet('{c_path}')"
        ).fetchall()
    finally:
        con.close()
    concepts_by_id = {int(cid): (str(dom), str(voc), std) for cid, dom, voc, std in concept_rows}

    required_top_keys = {
        "ConceptSets",
        "PrimaryCriteria",
        "QualifiedLimit",
        "ExpressionLimit",
        "InclusionRules",
        "CensoringCriteria",
        "CollapseSettings",
        "CensorWindow",
        "cdmVersionRange",
    }

    for meta in manifest:
        raw = load_cohort_json(meta.name)
        assert load_cohort_json(meta.filename) == raw
        data = load_cohort_dict(meta.name)
        assert required_top_keys.issubset(data.keys())

        # Verify prior observation window
        obs_win = data["PrimaryCriteria"]["ObservationWindow"]
        assert obs_win["PriorDays"] == meta.prior_observation_days

        # Verify all concepts in ConceptSets exist in Tier-0 Vocab.core() as standard concepts
        found_cids: list[int] = []
        for cs in data["ConceptSets"]:
            items = cs["expression"]["items"]
            assert len(items) >= 1
            for item in items:
                assert item.get("includeDescendants") is True
                concept = item["concept"]
                cid = int(concept["CONCEPT_ID"])
                found_cids.append(cid)
                assert cid in concepts_by_id, (
                    f"{meta.name} concept_id {cid} missing from Vocab.core"
                )
                dom, voc, std = concepts_by_id[cid]
                assert std == "S", f"{meta.name} concept_id {cid} is not standard_concept='S'"
                assert concept["DOMAIN_ID"] == dom
                assert concept["VOCABULARY_ID"] == voc
                # Clean-room licensing invariant: never embed raw SNOMED CT numeric codes
                if voc == "SNOMED":
                    assert str(concept["CONCEPT_CODE"]).startswith("CORE_")

        assert tuple(found_cids) == meta.concept_ids

    # Specific semantic spot-checks
    gi_inp = load_cohort_dict("gi_bleed_inpatient")
    assert "AdditionalCriteria" in gi_inp
    assert gi_inp["AdditionalCriteria"]["CriteriaList"][0]["RestrictVisit"] is True
    assert "VisitOccurrence" in gi_inp["AdditionalCriteria"]["CriteriaList"][0]["Criteria"]

    death_def = load_cohort_dict("all_cause_death")
    assert death_def["ConceptSets"] == []
    assert "Death" in death_def["PrimaryCriteria"]["CriteriaList"][0]

    # Invalid/traversal cohort names fail loudly
    for bad in ("", "nonexistent", "../nsaid_new_users", "nsaid_new_users.txt"):
        with pytest.raises(osim.SpecificationError):
            load_cohort_json(bad)


def test_circe_cohorts_compile_and_match_in_ohdsi_r_if_available(tmp_path: Path) -> None:
    """Verify all 10 CIRCE cohorts on DuckDB when OHDSI R packages are installed."""
    if shutil.which("Rscript") is None:
        pytest.skip("Rscript not installed")
    probe = subprocess.run(
        [
            "Rscript",
            "-e",
            'quit(status = if (requireNamespace("CirceR", quietly = TRUE) && '
            'requireNamespace("CohortGenerator", quietly = TRUE) && '
            'requireNamespace("DatabaseConnector", quietly = TRUE)) 0 else 1)',
        ],
        check=False,
        capture_output=True,
    )
    if probe.returncode != 0:
        pytest.skip("OHDSI R packages (CirceR/CohortGenerator/DatabaseConnector) not installed")

    sim = osim.Simulation(
        population=osim.Population(n=800),
        site=osim.SiteProfile.preset("gp"),
        seed=42,
    )
    ddb_path = tmp_path / "gp.duckdb"
    with sim.generate(tmp_path / "r_pq", oracle=False) as run:
        con = run.to_duckdb(ddb_path, materialize=True, init_achilles_tables=True)
        con.close()

    r_code = r"""
suppressPackageStartupMessages({
  library(DatabaseConnector)
  library(CohortGenerator)
  library(CirceR)
})
args <- commandArgs(trailingOnly = TRUE)
db_path <- args[1]
coh_dir <- args[2]
files <- sort(list.files(coh_dir, pattern = "\\.json$", full.names = TRUE))
stopifnot(length(files) == 10L)
df <- data.frame(
  cohortId = seq_along(files),
  cohortName = tools::file_path_sans_ext(basename(files)),
  json = vapply(
    files, function(f) paste(readLines(f, warn = FALSE), collapse = "\n"), character(1)
  ),
  stringsAsFactors = FALSE
)
df$sql <- vapply(
  df$json,
  function(j) CirceR::buildCohortQuery(j, CirceR::createGenerateOptions(generateStats = FALSE)),
  character(1)
)
cd <- createConnectionDetails(dbms = "duckdb", server = db_path)
tn <- CohortGenerator::getCohortTableNames(cohortTable = "cg_test")
CohortGenerator::createCohortTables(cd, cohortDatabaseSchema = "results", cohortTableNames = tn)
CohortGenerator::generateCohortSet(
  cd, cdmDatabaseSchema = "main", cohortDatabaseSchema = "results",
  cohortTableNames = tn, cohortDefinitionSet = df
)
cnt <- CohortGenerator::getCohortCounts(
  cd, cohortDatabaseSchema = "results", cohortTable = tn$cohortTable
)
cnt <- merge(df[, c("cohortId", "cohortName")], cnt, by = "cohortId", all.x = TRUE)
cnt[is.na(cnt)] <- 0
cnt <- cnt[order(cnt$cohortId), ]
stopifnot(all(cnt$cohortSubjects > 0L))
stopifnot(
  cnt$cohortEntries[cnt$cohortName == "gi_bleed_inpatient"]
  < cnt$cohortEntries[cnt$cohortName == "gi_bleed_all"]
)
"""
    proc = subprocess.run(
        ["Rscript", "-e", r_code, str(ddb_path), str(cohorts_dir())],
        cwd=str(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"OHDSI R cohort test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
