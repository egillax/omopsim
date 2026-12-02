"""M1B & M1C tests: SQLite export, Achilles scaffolding, CIRCE cohorts, and fixture CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path

import duckdb
import pyarrow.parquet as pq
import pytest

import omopsim as osim
from omopsim._cli import build_parser
from omopsim._cli import main as cli_main
from omopsim.cohorts import (
    cohort_manifest,
    cohorts_dir,
    list_cohorts,
    load_cohort_dict,
    load_cohort_json,
)
from omopsim.io import (
    ACHILLES_TABLES,
    ALL_CDM_TABLES,
    ALL_CDM_TABLES_V55,
    OPTIONAL_ORACLE_TABLES,
    ORACLE_TABLES,
    load_parquet_into_duckdb,
    load_parquet_into_sqlite,
)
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


@pytest.mark.parametrize("cdm_version", ["5.4", "5.5"])
def test_sqlite_materialization_pure_omop_isolated_oracle_and_indexes(
    tmp_path: Path,
    cdm_version: str,
) -> None:
    """SQLite export emits pure OMOP tables, Eunomia epoch dates, indexes, and isolated oracle."""
    sim = osim.Simulation(
        population=osim.Population(n=150, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=50),
        site=osim.SiteProfile.preset("gp"),
        cdm_version=cdm_version,  # type: ignore[arg-type]
        seed=42,
    )
    pq_dir = tmp_path / f"pq_{cdm_version}"
    sq_path = tmp_path / f"cdm_{cdm_version}.sqlite"
    orc_path = tmp_path / f"cdm_{cdm_version}_oracle.sqlite"

    with sim.generate(pq_dir, oracle=True) as run:
        con = run.to_sqlite(
            sq_path,
            oracle_path=orc_path,
            init_achilles_tables=True,
            create_indexes=True,
            overwrite=False,
        )
        try:
            tables = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            expected_cdm = set(ALL_CDM_TABLES_V55 if cdm_version == "5.5" else ALL_CDM_TABLES)
            assert expected_cdm.issubset(tables)
            assert set(ACHILLES_TABLES).issubset(tables)
            # main CDM SQLite must remain 100% pure OMOP (zero oracle_* tables)
            assert tables.isdisjoint(set(ORACLE_TABLES))

            # Exact Achilles 1.7.2 column layouts
            for ach_tbl, expected_cols in _EXPECTED_ACHILLES_COLUMNS.items():
                cols = [row[1] for row in con.execute(f'PRAGMA table_info("{ach_tbl}")').fetchall()]
                assert cols == expected_cols

            # Core OHDSI indexes materialized
            idx_names = {
                row[0]
                for row in con.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
            for req_idx in (
                "idx_person_id",
                "idx_obs_period_pid",
                "idx_cond_occ_pid",
                "idx_drug_exp_pid",
                "idx_drug_era_pid",
                "idx_meas_pid",
                "idx_visit_pid",
                "idx_concept_id",
                "idx_ca_anc_desc",
            ):
                assert req_idx in idx_names

            # Row counts match Parquet identically
            assert con.execute("SELECT COUNT(*) FROM person").fetchone()[0] == 150
            assert (
                con.execute("SELECT COUNT(*) FROM condition_occurrence").fetchone()[0]
                == run.row_counts["condition_occurrence"]
            )
            assert con.execute("SELECT COUNT(*) FROM cohort").fetchone()[0] == 0
            assert con.execute("SELECT COUNT(*) FROM cohort_definition").fetchone()[0] == 0

            # Eunomia-compatible Unix epoch seconds for DATE (int) and *_datetime (real)
            op_row = con.execute(
                "SELECT observation_period_start_date, typeof(observation_period_start_date) "
                "FROM observation_period ORDER BY observation_period_id LIMIT 1"
            ).fetchone()
            assert op_row is not None and op_row[1] == "integer"
            pq_op = pq.read_table(
                pq_dir / "cdm" / "observation_period.parquet",
                columns=["observation_period_id", "observation_period_start_date"],
            ).to_pylist()
            first_op = min(pq_op, key=lambda r: r["observation_period_id"])
            expected_epoch = (first_op["observation_period_start_date"] - date(1970, 1, 1)).days * (
                86_400
            )
            assert op_row[0] == expected_epoch

            co_row = con.execute(
                "SELECT condition_start_datetime, typeof(condition_start_datetime) "
                "FROM condition_occurrence WHERE condition_start_datetime IS NOT NULL LIMIT 1"
            ).fetchone()
            assert co_row is not None and co_row[1] == "real"
            dt_back = datetime.fromtimestamp(co_row[0], tz=UTC)
            assert 2016 <= dt_back.year <= 2024
        finally:
            con.close()

    # Isolated oracle SQLite file has all 4 oracle_* tables and matching fingerprint
    assert orc_path.is_file()
    con_orc = sqlite3.connect(str(orc_path))
    try:
        orc_tables = {
            row[0]
            for row in con_orc.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert set(ORACLE_TABLES + OPTIONAL_ORACLE_TABLES) == orc_tables
        assert con_orc.execute("SELECT COUNT(*) FROM oracle_person").fetchone()[0] == 150
        meta_sha = con_orc.execute("SELECT spec_sha256 FROM oracle_metadata").fetchone()[0]
        assert meta_sha == sim.fingerprint()
    finally:
        con_orc.close()

    # No stray SQLite temp/journal/WAL files left behind
    strays = [
        p.name
        for p in tmp_path.iterdir()
        if ".tmp.sqlite" in p.name or p.name.endswith(("-wal", "-shm", "-journal"))
    ]
    assert strays == []


def test_sqlite_iso_date_format_memory_uint64_seed_and_guards(tmp_path: Path) -> None:
    """ISO-8601 date mode, :memory:, high u64 seed, and overwrite/collision/mismatch guards."""
    max_u64_seed = (1 << 64) - 1
    sim = osim.Simulation(
        population=osim.Population(n=40, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        seed=max_u64_seed,
    )
    pq_dir = tmp_path / "pq_u64"
    with sim.generate(pq_dir, oracle=True) as run:
        # In-memory ISO-8601 date format without Achilles tables or vocab
        con_mem = run.to_sqlite(
            ":memory:",
            include_vocab=False,
            init_achilles_tables=False,
            create_indexes=False,
            date_format="iso",
        )
        try:
            tables = {
                row[0]
                for row in con_mem.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            assert "person" in tables
            assert "concept" not in tables
            assert "achilles_results" not in tables
            op_val, op_type = con_mem.execute(
                "SELECT observation_period_start_date, typeof(observation_period_start_date) "
                "FROM observation_period LIMIT 1"
            ).fetchone()
            assert op_type == "text" and len(op_val) == 10 and op_val[4] == "-" and op_val[7] == "-"
            co_dt = con_mem.execute(
                "SELECT condition_start_datetime FROM condition_occurrence "
                "WHERE condition_start_datetime IS NOT NULL LIMIT 1"
            ).fetchone()
            assert co_dt is not None and len(co_dt[0]) == 19 and co_dt[0][10] == " "
        finally:
            con_mem.close()

        # Max uint64 seed loads cleanly into oracle SQLite without OverflowError
        cdm_sq = tmp_path / "u64.sqlite"
        orc_sq = tmp_path / "u64_oracle.sqlite"
        con_file = run.to_sqlite(cdm_sq, oracle_path=orc_sq, overwrite=False)
        con_file.close()
        con_o = sqlite3.connect(str(orc_sq))
        try:
            stored_seed = con_o.execute("SELECT seed FROM oracle_metadata").fetchone()[0]
            assert str(stored_seed) == str(max_u64_seed)
        finally:
            con_o.close()

        # overwrite=False guards both CDM and oracle paths
        with pytest.raises(FileExistsError):
            load_parquet_into_sqlite(pq_dir, cdm_sq, overwrite=False)
        with pytest.raises(FileExistsError):
            load_parquet_into_sqlite(
                pq_dir, tmp_path / "new_cdm.sqlite", oracle_path=orc_sq, overwrite=False
            )
        assert not (tmp_path / "new_cdm.sqlite").exists()

        # Distinct path guard & validation guards
        with pytest.raises(osim.SpecificationError, match="distinct"):
            load_parquet_into_sqlite(pq_dir, cdm_sq, oracle_path=cdm_sq, overwrite=True)
        with pytest.raises(osim.SpecificationError, match="oracle_path"):
            load_parquet_into_sqlite(pq_dir, cdm_sq, oracle_path=":memory:", overwrite=True)
        with pytest.raises(osim.SpecificationError, match="date_format"):
            load_parquet_into_sqlite(
                pq_dir,
                ":memory:",
                date_format="invalid",  # type: ignore[arg-type]
            )
        with pytest.raises(IsADirectoryError):
            load_parquet_into_sqlite(pq_dir, tmp_path, overwrite=True)

    # Missing oracle/ dir fails loudly before creating CDM sqlite
    pq_no_orc = tmp_path / "pq_no_oracle"
    sim.generate(pq_no_orc, oracle=False).close()
    should_not_exist = tmp_path / "never_created.sqlite"
    with pytest.raises(FileNotFoundError):
        load_parquet_into_sqlite(
            pq_no_orc, should_not_exist, oracle_path=tmp_path / "missing_orc.sqlite"
        )
    assert not should_not_exist.exists()

    # Mismatched cdm/ and oracle/ spec_sha256 fails loudly before mutating disk
    pq_other = tmp_path / "pq_other_seed"
    osim.Simulation(population=osim.Population(n=40), seed=999).generate(
        pq_other, oracle=True
    ).close()
    shutil.copytree(pq_other / "oracle", pq_no_orc / "oracle")
    with pytest.raises(osim.SpecificationError, match="Mismatched cdm/ and oracle/"):
        load_parquet_into_sqlite(
            pq_no_orc, should_not_exist, oracle_path=tmp_path / "mismatch_orc.sqlite"
        )
    assert not should_not_exist.exists()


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


def test_cli_fixture_build_formats_manifest_and_checksums(tmp_path: Path) -> None:
    """omopsim fixture build emits Parquet, DuckDB/SQLite + Achilles, study.json, cohorts."""
    # Verify all advertised presets are registered in the CLI parser
    parser = build_parser()
    parsed = parser.parse_args(
        ["fixture", "build", "--preset", "claims-50k", "--format", "both", "--out", str(tmp_path)]
    )
    assert parsed.preset == "claims-50k"

    # Build full `both` fixture on a small --n override for fast execution
    out_both = tmp_path / "fx_both"
    rc = cli_main(
        [
            "fixture",
            "build",
            "--preset",
            "gp-10k",
            "--n",
            "120",
            "--format",
            "both",
            "--cdm-version",
            "5.4",
            "--seed",
            "42",
            "--out",
            str(out_both),
        ]
    )
    assert rc == 0

    # Parquet passes full OMOP CDM validator
    rep = osim.validate_parquet(out_both)
    assert rep.passed, f"Fixture Parquet failed validation: {rep.failed_checks()}"

    # study.json round-trips cleanly with exact spec fingerprint
    sim_rt = osim.Simulation.from_config(out_both / "study.json")
    assert sim_rt.population.n == 120
    assert sim_rt.site.name == "gp"

    # All 10 CIRCE cohorts copied
    copied_cohorts = sorted(p.name for p in (out_both / "cohorts").glob("*.json"))
    assert len(copied_cohorts) == 10

    # manifest.json validates EVERY emitted artifact's existence, size, and SHA-256
    manifest = json.loads((out_both / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["preset"] == "gp-10k"
    assert manifest["site"] == "gp"
    assert manifest["n_persons"] == 120
    assert manifest["cdm_version"] == "5.4"
    assert manifest["spec_sha256"] == sim_rt.fingerprint()
    assert manifest["formats"] == ["duckdb", "sqlite"]
    assert manifest["oracle_included"] is True
    assert manifest["achilles_tables_initialized"] is True

    art_paths = {a["path"] for a in manifest["artifacts"]}
    assert "gp-10k.duckdb" in art_paths
    assert "gp-10k.sqlite" in art_paths
    assert "gp-10k_oracle.sqlite" in art_paths
    assert "study.json" in art_paths
    assert "cdm/person.parquet" in art_paths
    assert "oracle/oracle_person.parquet" in art_paths
    assert "cohorts/nsaid_new_users.json" in art_paths

    for art in manifest["artifacts"]:
        fp = out_both / art["path"]
        assert fp.is_file(), f"Missing manifest artifact: {fp}"
        assert fp.stat().st_size == art["size_bytes"]
        assert _sha256_file(fp) == art["sha256"]

    # Verify DuckDB & SQLite both have Achilles tables and pure-OMOP SQLite isolation
    con_ddb = duckdb.connect(str(out_both / "gp-10k.duckdb"), read_only=True)
    try:
        assert con_ddb.execute("SELECT COUNT(*) FROM main.person").fetchone()[0] == 120
        ach_ddb = {
            r[0]
            for r in con_ddb.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'results'"
            ).fetchall()
        }
        assert set(ACHILLES_TABLES).issubset(ach_ddb)
    finally:
        con_ddb.close()

    con_sq = sqlite3.connect(str(out_both / "gp-10k.sqlite"))
    try:
        sq_tables = {
            r[0]
            for r in con_sq.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert set(ACHILLES_TABLES).issubset(sq_tables)
        assert sq_tables.isdisjoint(set(ORACLE_TABLES))
    finally:
        con_sq.close()

    # Single-format + v5.5 + --no-oracle check
    out_sq_v55 = tmp_path / "fx_v55_sq"
    rc2 = cli_main(
        [
            "fixture",
            "build",
            "--preset",
            "claims-10k",
            "--n",
            "60",
            "--format",
            "sqlite",
            "--cdm-version",
            "5.5",
            "--no-oracle",
            "--out",
            str(out_sq_v55),
        ]
    )
    assert rc2 == 0
    m2 = json.loads((out_sq_v55 / "manifest.json").read_text(encoding="utf-8"))
    assert m2["cdm_version"] == "5.5"
    assert m2["formats"] == ["sqlite"]
    assert m2["oracle_included"] is False
    assert (out_sq_v55 / "claims-10k.sqlite").is_file()
    assert not (out_sq_v55 / "claims-10k.duckdb").exists()
    assert not (out_sq_v55 / "claims-10k_oracle.sqlite").exists()


def test_circe_cohorts_compile_and_match_in_ohdsi_r_if_available(tmp_path: Path) -> None:
    """Verify all 10 CIRCE cohorts on DuckDB & SQLite when OHDSI R packages are installed."""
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

    fx_dir = tmp_path / "r_fixture"
    assert (
        cli_main(
            [
                "fixture",
                "build",
                "--preset",
                "gp-10k",
                "--n",
                "800",
                "--format",
                "both",
                "--seed",
                "42",
                "--out",
                str(fx_dir),
            ]
        )
        == 0
    )

    r_code = r"""
suppressPackageStartupMessages({
  library(DatabaseConnector)
  library(CohortGenerator)
  library(CirceR)
})
args <- commandArgs(trailingOnly = TRUE)
fx <- args[1]
files <- sort(list.files(file.path(fx, "cohorts"), pattern = "\\.json$", full.names = TRUE))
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
run_cg <- function(dbms, server, cdm_sch, res_sch) {
  cd <- createConnectionDetails(dbms = dbms, server = server)
  tn <- CohortGenerator::getCohortTableNames(cohortTable = "cg_test")
  CohortGenerator::createCohortTables(cd, cohortDatabaseSchema = res_sch, cohortTableNames = tn)
  CohortGenerator::generateCohortSet(
    cd, cdmDatabaseSchema = cdm_sch, cohortDatabaseSchema = res_sch,
    cohortTableNames = tn, cohortDefinitionSet = df
  )
  cnt <- CohortGenerator::getCohortCounts(
    cd, cohortDatabaseSchema = res_sch, cohortTable = tn$cohortTable
  )
  cnt <- merge(df[, c("cohortId", "cohortName")], cnt, by = "cohortId", all.x = TRUE)
  cnt[is.na(cnt)] <- 0
  cnt[order(cnt$cohortId), ]
}
c_ddb <- run_cg("duckdb", file.path(fx, "gp-10k.duckdb"), "main", "results")
c_sq  <- run_cg("sqlite", file.path(fx, "gp-10k.sqlite"), "main", "main")
stopifnot(identical(as.integer(c_ddb$cohortEntries), as.integer(c_sq$cohortEntries)))
stopifnot(identical(as.integer(c_ddb$cohortSubjects), as.integer(c_sq$cohortSubjects)))
stopifnot(all(c_ddb$cohortSubjects > 0L))
stopifnot(
  c_ddb$cohortEntries[c_ddb$cohortName == "gi_bleed_inpatient"]
  < c_ddb$cohortEntries[c_ddb$cohortName == "gi_bleed_all"]
)
"""
    proc = subprocess.run(
        ["Rscript", "-e", r_code, str(fx_dir)],
        cwd=str(tmp_path),
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, (
        f"OHDSI R cohort test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
