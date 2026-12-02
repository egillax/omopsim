"""OMOP CDM v5.4 schema metadata and Parquet / DuckDB / PostgreSQL sinks."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import duckdb

from omopsim._errors import SpecificationError

OMOP_CDM_VERSION: str = "v5.4"
OMOP_CDM_VERSION_CONCEPT_ID: int = 756265

CLINICAL_TABLES: tuple[str, ...] = (
    "cdm_source",
    "person",
    "observation_period",
    "death",
    "visit_occurrence",
    "visit_detail",
    "condition_occurrence",
    "condition_era",
    "drug_exposure",
    "drug_era",
    "measurement",
    "observation",
    "procedure_occurrence",
    "payer_plan_period",
    "location",
    "care_site",
    "provider",
)

VOCABULARY_TABLES: tuple[str, ...] = (
    "concept",
    "vocabulary",
    "domain",
    "concept_class",
    "concept_relationship",
    "relationship",
    "concept_synonym",
    "concept_ancestor",
    "drug_strength",
)

STUB_TABLES: tuple[str, ...] = (
    "device_exposure",
    "specimen",
    "note",
    "note_nlp",
    "cost",
    "dose_era",
    "episode",
    "episode_event",
    "metadata",
    "cohort",
    "cohort_definition",
)

ALL_CDM_TABLES: tuple[str, ...] = CLINICAL_TABLES + VOCABULARY_TABLES + STUB_TABLES

ORACLE_TABLES: tuple[str, ...] = (
    "oracle_person",
    "oracle_disease_onset",
    "oracle_treatment",
    "oracle_metadata",
)

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise SpecificationError(f"Invalid SQL identifier for {label}: {name!r}")
    return name


def _sql_path_literal(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "''")
    return f"'{escaped}'"


def copy_vocab_to_cdm(vocab_dir: Path, cdm_dir: Path) -> None:
    """Copy all 9 OMOP CDM v5.4 vocabulary Parquet files into ``cdm_dir``."""
    cdm_dir.mkdir(parents=True, exist_ok=True)
    for table in VOCABULARY_TABLES:
        src = vocab_dir / f"{table}.parquet"
        if not src.is_file():
            raise FileNotFoundError(f"Missing required vocabulary Parquet file: {src}")
        shutil.copy2(src, cdm_dir / f"{table}.parquet")


def load_parquet_into_duckdb(
    parquet_root: Path,
    db_path: str | Path = ":memory:",
    *,
    cdm_schema: str = "main",
    oracle_schema: str = "oracle",
    materialize: bool = True,
    overwrite: bool = True,
) -> duckdb.DuckDBPyConnection:
    """Load an ``omopsim`` Parquet directory into a DuckDB database or in-memory connection.

    Args:
        parquet_root: Directory containing ``cdm/`` (and optionally ``oracle/``).
        db_path: Target ``.duckdb`` file path or ``":memory:"``.
        cdm_schema: DuckDB schema for OMOP CDM v5.4 tables (default ``"main"`` for
            zero-argument ``prognos.connect()`` compatibility).
        oracle_schema: Isolated DuckDB schema for ``oracle.*`` tables.
        materialize: If ``True``, materialize DuckDB tables; if ``False``, register
            instant zero-copy views over the Parquet files.
        overwrite: When ``db_path`` is a file and already exists, remove it first.

    Returns:
        Open ``duckdb.DuckDBPyConnection`` pointing at the loaded database.
    """
    cdm_sch = _validate_identifier(cdm_schema, "cdm_schema")
    orc_sch = _validate_identifier(oracle_schema, "oracle_schema")
    if cdm_sch == orc_sch:
        raise SpecificationError(
            "cdm_schema and oracle_schema must be distinct to keep cdm.* pure OMOP v5.4"
        )

    db_target: str
    if str(db_path) == ":memory:":
        db_target = ":memory:"
    else:
        resolved = Path(db_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        if overwrite and resolved.exists():
            resolved.unlink()
            wal = resolved.with_suffix(resolved.suffix + ".wal")
            if wal.exists():
                wal.unlink()
        db_target = str(resolved)

    con = duckdb.connect(db_target)
    if cdm_sch != "main":
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {cdm_sch}")

    kind = "TABLE" if materialize else "VIEW"
    cdm_dir = parquet_root / "cdm"
    for table in ALL_CDM_TABLES:
        pq_file = cdm_dir / f"{table}.parquet"
        if not pq_file.is_file():
            raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")
        con.execute(
            f"CREATE OR REPLACE {kind} {cdm_sch}.{table} AS "
            f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
        )

    oracle_dir = parquet_root / "oracle"
    if oracle_dir.is_dir():
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {orc_sch}")
        for table in ORACLE_TABLES:
            pq_file = oracle_dir / f"{table}.parquet"
            if pq_file.is_file():
                con.execute(
                    f"CREATE OR REPLACE {kind} {orc_sch}.{table} AS "
                    f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
                )

    return con
