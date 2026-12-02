"""OMOP CDM v5.4 / v5.5 schema metadata and Parquet / DuckDB / SQLite / PostgreSQL sinks."""

from __future__ import annotations

import os
import re
import shutil
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from omopsim._errors import SpecificationError
from omopsim.io._postgres import load_parquet_into_postgresql as _load_pg
from omopsim.io._sqlite import SqliteDateFormat
from omopsim.io._sqlite import load_parquet_into_sqlite as _load_sqlite

CdmVersion = Literal["5.4", "5.5"]

OMOP_CDM_VERSION: str = "v5.4"
OMOP_CDM_VERSION_CONCEPT_ID: int = 756265
OMOP_CDM_VERSIONS: dict[str, tuple[str, int]] = {
    "5.4": ("v5.4", 756265),
    "5.5": ("v5.5", 902984),
}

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

V55_EXTRA_VOCABULARY_TABLES: tuple[str, ...] = (
    "pack_content",
    "concept_metadata",
    "concept_relationship_metadata",
)

_V55_EMPTY_VOCAB_SCHEMAS: dict[str, pa.Schema] = {
    "pack_content": pa.schema(
        [
            pa.field("pack_concept_id", pa.int32(), nullable=False),
            pa.field("drug_concept_id", pa.int32(), nullable=False),
            pa.field("amount", pa.int32(), nullable=True),
            pa.field("box_size", pa.int32(), nullable=True),
        ]
    ),
    "concept_metadata": pa.schema(
        [
            pa.field("concept_id", pa.int32(), nullable=False),
            pa.field("concept_category", pa.string(), nullable=True),
            pa.field("reuse_status", pa.string(), nullable=True),
        ]
    ),
    "concept_relationship_metadata": pa.schema(
        [
            pa.field("concept_id_1", pa.int32(), nullable=False),
            pa.field("concept_id_2", pa.int32(), nullable=False),
            pa.field("relationship_id", pa.string(), nullable=False),
            pa.field("relationship_predicate_id", pa.string(), nullable=True),
            pa.field("relationship_group", pa.int32(), nullable=True),
            pa.field("mapping_source", pa.string(), nullable=True),
            pa.field("confidence", pa.float64(), nullable=True),
            pa.field("mapping_tool", pa.string(), nullable=True),
            pa.field("mapper", pa.string(), nullable=True),
            pa.field("reviewer", pa.string(), nullable=True),
        ]
    ),
}

STUB_TABLES: tuple[str, ...] = (
    "device_exposure",
    "specimen",
    "note",
    "note_nlp",
    "cost",
    "dose_era",
    "episode",
    "episode_event",
    "fact_relationship",
    "metadata",
    "source_to_concept_map",
    "cohort",
    "cohort_definition",
)

ALL_CDM_TABLES: tuple[str, ...] = CLINICAL_TABLES + VOCABULARY_TABLES + STUB_TABLES
ALL_CDM_TABLES_V55: tuple[str, ...] = (
    CLINICAL_TABLES + VOCABULARY_TABLES + V55_EXTRA_VOCABULARY_TABLES + STUB_TABLES
)

ORACLE_TABLES: tuple[str, ...] = (
    "oracle_person",
    "oracle_disease_onset",
    "oracle_treatment",
    "oracle_metadata",
)

OPTIONAL_ORACLE_TABLES: tuple[str, ...] = ("oracle_coded_event",)

ACHILLES_TABLES: tuple[str, ...] = (
    "achilles_analysis",
    "achilles_results",
    "achilles_results_dist",
)

_DUCKDB_ACHILLES_DDL: tuple[tuple[str, str], ...] = (
    (
        "achilles_analysis",
        "analysis_id INTEGER, "
        "analysis_name VARCHAR, "
        "stratum_1_name VARCHAR, "
        "stratum_2_name VARCHAR, "
        "stratum_3_name VARCHAR, "
        "stratum_4_name VARCHAR, "
        "stratum_5_name VARCHAR, "
        "is_default INTEGER, "
        "category VARCHAR",
    ),
    (
        "achilles_results",
        "analysis_id INTEGER, "
        "stratum_1 VARCHAR, "
        "stratum_2 VARCHAR, "
        "stratum_3 VARCHAR, "
        "stratum_4 VARCHAR, "
        "stratum_5 VARCHAR, "
        "count_value BIGINT",
    ),
    (
        "achilles_results_dist",
        "analysis_id INTEGER, "
        "stratum_1 VARCHAR, "
        "stratum_2 VARCHAR, "
        "stratum_3 VARCHAR, "
        "stratum_4 VARCHAR, "
        "stratum_5 VARCHAR, "
        "count_value BIGINT, "
        "min_value DOUBLE, "
        "max_value DOUBLE, "
        "avg_value DOUBLE, "
        "stdev_value DOUBLE, "
        "median_value DOUBLE, "
        "p10_value DOUBLE, "
        "p25_value DOUBLE, "
        "p75_value DOUBLE, "
        "p90_value DOUBLE",
    ),
)


def vocab_tables_for_version(cdm_version: str) -> tuple[str, ...]:
    """Return the OMOP vocabulary table tuple for ``cdm_version`` (``'5.4'`` or ``'5.5'``)."""
    if cdm_version == "5.5":
        return VOCABULARY_TABLES + V55_EXTRA_VOCABULARY_TABLES
    if cdm_version == "5.4":
        return VOCABULARY_TABLES
    raise SpecificationError(f"Unsupported cdm_version {cdm_version!r}; expected '5.4' or '5.5'")


def cdm_tables_for_version(cdm_version: str) -> tuple[str, ...]:
    """Return the full OMOP CDM table tuple for ``cdm_version`` (``'5.4'`` or ``'5.5'``)."""
    if cdm_version == "5.5":
        return ALL_CDM_TABLES_V55
    if cdm_version == "5.4":
        return ALL_CDM_TABLES
    raise SpecificationError(f"Unsupported cdm_version {cdm_version!r}; expected '5.4' or '5.5'")


def detect_cdm_version_from_parquet(parquet_root: Path) -> CdmVersion:
    """Detect whether a generated Parquet directory targets OMOP CDM ``'5.4'`` or ``'5.5'``."""
    cdm_src = parquet_root / "cdm" / "cdm_source.parquet"
    if cdm_src.is_file():
        tbl = pq.read_table(cdm_src, columns=["cdm_version"])
        vals = tbl.column("cdm_version").to_pylist()
        if vals and isinstance(vals[0], str) and vals[0].lstrip("v") == "5.5":
            return "5.5"
    return "5.4"


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


def _validate_identifier(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise SpecificationError(f"Invalid SQL identifier for {label}: {name!r}")
    return name


def _quote_identifier(name: str, label: str) -> str:
    return f'"{_validate_identifier(name, label)}"'


def _sql_path_literal(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "''")
    return f"'{escaped}'"


def copy_vocab_to_cdm(
    vocab_dir: Path,
    cdm_dir: Path,
    *,
    cdm_version: CdmVersion = "5.4",
    allow_hardlink: bool = False,
) -> None:
    """Attach OMOP CDM v5.4 (9) or v5.5 (12) vocabulary Parquet files into ``cdm_dir``.

    Copies bundled Tier-0 vocabulary files (preventing user output mutations from
    corrupting installed wheel assets). Only uses hardlinks when ``allow_hardlink=True``
    (e.g. for large user-compiled Tier-1 Athena caches). Removes stale v5.5-only files
    when writing CDM v5.4 into an existing directory.
    """
    cdm_dir.mkdir(parents=True, exist_ok=True)
    if cdm_version == "5.4":
        for extra in V55_EXTRA_VOCABULARY_TABLES:
            stale = cdm_dir / f"{extra}.parquet"
            if stale.exists() or stale.is_symlink():
                stale.unlink()
    for table in vocab_tables_for_version(cdm_version):
        src = vocab_dir / f"{table}.parquet"
        dst = cdm_dir / f"{table}.parquet"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if src.is_file():
            if allow_hardlink:
                try:
                    os.link(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
        elif table in _V55_EMPTY_VOCAB_SCHEMAS:
            schema = _V55_EMPTY_VOCAB_SCHEMAS[table]
            empty = pa.Table.from_pylist([], schema=schema)
            pq.write_table(empty, dst, compression="zstd")
        else:
            raise FileNotFoundError(f"Missing required vocabulary Parquet file: {src}")


def load_parquet_into_duckdb(
    parquet_root: Path,
    db_path: str | Path = ":memory:",
    *,
    cdm_schema: str = "main",
    oracle_schema: str = "oracle",
    cohort_schema: str | None = "results",
    init_achilles_tables: bool = False,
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
        cohort_schema: Optional OHDSI results schema where empty writable ``cohort`` and
            ``cohort_definition`` tables are created for DQD, Achilles, CohortMethod,
            PatientLevelPrediction, and CDMConnector (default ``"results"``). Pass
            ``None`` to skip creating the results schema.
        init_achilles_tables: If ``True``, pre-create lowercase Achilles 1.7.2 results tables
            (``achilles_analysis``, ``achilles_results``, ``achilles_results_dist``) in
            ``cohort_schema`` so ``Achilles`` and ``CodelistGenerator`` run without boilerplate.
        materialize: If ``True``, materialize DuckDB tables; if ``False``, register
            instant zero-copy views over the Parquet files.
        overwrite: When ``db_path`` is a file and already exists, remove it first.

    Returns:
        Open ``duckdb.DuckDBPyConnection`` pointing at the loaded database.
    """
    cdm_sch = _validate_identifier(cdm_schema, "cdm_schema")
    orc_sch = _validate_identifier(oracle_schema, "oracle_schema")
    if cdm_sch.lower() == orc_sch.lower():
        raise SpecificationError(
            "cdm_schema and oracle_schema must be distinct to keep cdm.* pure OMOP"
        )
    coh_sch = (
        None if cohort_schema is None else _validate_identifier(cohort_schema, "cohort_schema")
    )
    if init_achilles_tables and coh_sch is None:
        raise SpecificationError(
            "init_achilles_tables=True requires a non-None cohort_schema (results schema)"
        )
    if coh_sch is not None and coh_sch.lower() == orc_sch.lower():
        raise SpecificationError("cohort_schema and oracle_schema must be distinct")

    q_cdm = _quote_identifier(cdm_sch, "cdm_schema")
    q_orc = _quote_identifier(orc_sch, "oracle_schema")
    q_coh = None if coh_sch is None else _quote_identifier(coh_sch, "cohort_schema")

    # Validate all required source Parquet files BEFORE creating or mutating any target DB file
    cdm_dir = parquet_root / "cdm"
    cdm_ver = detect_cdm_version_from_parquet(parquet_root)
    tables = cdm_tables_for_version(cdm_ver)
    for table in tables:
        pq_file = cdm_dir / f"{table}.parquet"
        if not pq_file.is_file():
            raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")
    oracle_dir = parquet_root / "oracle"
    if oracle_dir.is_dir():
        for table in ORACLE_TABLES:
            pq_file = oracle_dir / f"{table}.parquet"
            if not pq_file.is_file():
                raise FileNotFoundError(f"Expected oracle Parquet table not found: {pq_file}")
        # Verify cdm/ and oracle/ share the same canonical spec_sha256 before loading
        orc_meta = pq.read_table(oracle_dir / "oracle_metadata.parquet", columns=["spec_sha256"])
        cdm_src = pq.read_table(cdm_dir / "cdm_source.parquet", columns=["source_description"])
        shas = orc_meta.column("spec_sha256").to_pylist()
        descs = cdm_src.column("source_description").to_pylist()
        if shas and descs and isinstance(descs[0], str) and "sha256=" in descs[0]:
            if f"sha256={shas[0]}" not in descs[0]:
                raise SpecificationError(
                    f"Mismatched cdm/ and oracle/ directories under {parquet_root}: "
                    f"oracle sha256={shas[0]} does not match cdm_source.source_description"
                )

    def _populate(con: duckdb.DuckDBPyConnection) -> None:
        if cdm_sch.lower() != "main":
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {q_cdm}")

        kind = "TABLE" if materialize else "VIEW"
        for table in tables:
            pq_file = cdm_dir / f"{table}.parquet"
            q_tbl = _quote_identifier(table, "table")
            con.execute(
                f"CREATE OR REPLACE {kind} {q_cdm}.{q_tbl} AS "
                f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
            )

        if q_coh is not None and coh_sch is not None and coh_sch.lower() != cdm_sch.lower():
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {q_coh}")
            for res_tbl in ("cohort", "cohort_definition"):
                pq_file = cdm_dir / f"{res_tbl}.parquet"
                if pq_file.is_file():
                    q_res = _quote_identifier(res_tbl, "table")
                    con.execute(
                        f"CREATE OR REPLACE TABLE {q_coh}.{q_res} AS "
                        f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
                    )

        if init_achilles_tables and q_coh is not None and coh_sch is not None:
            if coh_sch.lower() != "main":
                con.execute(f"CREATE SCHEMA IF NOT EXISTS {q_coh}")
            for ach_tbl, cols_ddl in _DUCKDB_ACHILLES_DDL:
                q_ach = _quote_identifier(ach_tbl, "table")
                con.execute(f"CREATE TABLE IF NOT EXISTS {q_coh}.{q_ach} ({cols_ddl})")

        oracle_dir = parquet_root / "oracle"
        if oracle_dir.is_dir():
            con.execute(f"CREATE SCHEMA IF NOT EXISTS {q_orc}")
            for table in ORACLE_TABLES + OPTIONAL_ORACLE_TABLES:
                pq_file = oracle_dir / f"{table}.parquet"
                if pq_file.is_file():
                    q_tbl = _quote_identifier(table, "table")
                    con.execute(
                        f"CREATE OR REPLACE {kind} {q_orc}.{q_tbl} AS "
                        f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
                    )

    if str(db_path) == ":memory:":
        con = duckdb.connect(":memory:")
        try:
            _populate(con)
        except Exception:
            con.close()
            raise
        return con

    resolved = Path(db_path)
    if resolved.is_dir():
        raise IsADirectoryError(f"DuckDB target path is a directory: {resolved}")
    if not overwrite and resolved.exists():
        raise FileExistsError(
            f"DuckDB database already exists: {resolved}; pass overwrite=True to replace it."
        )
    resolved.parent.mkdir(parents=True, exist_ok=True)

    # Atomic sibling-file build + os.replace() so a failed load never corrupts an existing DB
    tmp_db = resolved.parent / f".{resolved.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.duckdb"
    tmp_wal = tmp_db.with_suffix(tmp_db.suffix + ".wal")
    con = duckdb.connect(str(tmp_db))
    try:
        _populate(con)
        con.close()
    except Exception:
        con.close()
        for stray in (tmp_db, tmp_wal):
            if stray.exists():
                stray.unlink()
        raise

    if tmp_wal.exists():
        tmp_wal.unlink()
    try:
        os.replace(tmp_db, resolved)
    except Exception:
        for stray in (tmp_db, tmp_wal):
            if stray.exists():
                stray.unlink()
        raise
    stale_wal = resolved.with_suffix(resolved.suffix + ".wal")
    if stale_wal.exists():
        stale_wal.unlink()
    return duckdb.connect(str(resolved))


def load_parquet_into_sqlite(
    parquet_root: Path,
    sqlite_path: str | Path = ":memory:",
    *,
    oracle_path: str | Path | None = None,
    include_vocab: bool = True,
    init_achilles_tables: bool = False,
    create_indexes: bool = True,
    date_format: SqliteDateFormat = "unix_epoch",
    overwrite: bool = True,
    batch_size: int = 65_536,
) -> sqlite3.Connection:
    """Materialize an ``omopsim`` Parquet directory into an Eunomia-compatible SQLite database.

    Args:
        parquet_root: Directory containing ``cdm/`` (and optionally ``oracle/``).
        sqlite_path: Target ``.sqlite`` file path or ``":memory:"``. Contains pure OMOP
            tables only (zero ``oracle_*`` tables).
        oracle_path: Optional distinct ``.sqlite`` file path where isolated ``oracle_*``
            ground-truth tables are written alongside the CDM SQLite file.
        include_vocab: Whether to materialize OMOP vocabulary tables (default ``True``).
        init_achilles_tables: If ``True``, pre-create lowercase Achilles 1.7.2 results tables
            (``achilles_analysis``, ``achilles_results``, ``achilles_results_dist``).
        create_indexes: Whether to create core OHDSI analytical indexes (default ``True``).
        date_format: SQLite date/timestamp storage format: ``"unix_epoch"`` (default, integer
            epoch seconds for ``DATE`` and float epoch seconds for ``*_datetime``, matching
            OHDSI ``Eunomia``, ``DatabaseConnector``, and ``SqlRender``) or ``"iso"``
            (ISO-8601 ``TEXT`` strings).
        overwrite: When target file(s) already exist, replace them atomically; if ``False``,
            raise ``FileExistsError``.
        batch_size: Arrow record-batch size for streaming SQLite inserts.

    Returns:
        Open ``sqlite3.Connection`` pointing at the loaded OMOP CDM SQLite database.
    """
    cdm_ver = detect_cdm_version_from_parquet(parquet_root)
    oracle_dir = parquet_root / "oracle"
    present_optional = tuple(
        t for t in OPTIONAL_ORACLE_TABLES if (oracle_dir / f"{t}.parquet").is_file()
    )
    return _load_sqlite(
        parquet_root,
        sqlite_path,
        all_cdm_tables=cdm_tables_for_version(cdm_ver),
        vocab_tables=vocab_tables_for_version(cdm_ver),
        oracle_tables=ORACLE_TABLES + present_optional,
        oracle_path=oracle_path,
        include_vocab=include_vocab,
        init_achilles_tables=init_achilles_tables,
        create_indexes=create_indexes,
        date_format=date_format,
        overwrite=overwrite,
        batch_size=batch_size,
    )


def load_parquet_into_postgresql(
    parquet_root: Path,
    url: str,
    *,
    cdm_schema: str = "cdm",
    oracle_schema: str = "oracle",
    cohort_schema: str | None = "results",
    include_vocab: bool = True,
    include_oracle: bool = True,
    create_indexes: bool = True,
    overwrite: bool = True,
    batch_size: int = 131_072,
    dbapi_module: Any | None = None,  # noqa: ANN401
) -> dict[str, int]:
    """Validate schemas and stream an ``omopsim`` Parquet directory into PostgreSQL."""
    cdm_sch = _validate_identifier(cdm_schema, "cdm_schema")
    orc_sch = _validate_identifier(oracle_schema, "oracle_schema")
    if include_oracle and cdm_sch.lower() == orc_sch.lower():
        raise SpecificationError(
            "cdm_schema and oracle_schema must be distinct to keep cdm.* pure OMOP"
        )
    coh_sch = (
        None if cohort_schema is None else _validate_identifier(cohort_schema, "cohort_schema")
    )
    if include_oracle and coh_sch is not None and coh_sch.lower() == orc_sch.lower():
        raise SpecificationError("cohort_schema and oracle_schema must be distinct")
    cdm_ver = detect_cdm_version_from_parquet(parquet_root)
    oracle_dir = parquet_root / "oracle"
    present_optional = tuple(
        t for t in OPTIONAL_ORACLE_TABLES if (oracle_dir / f"{t}.parquet").is_file()
    )
    return _load_pg(
        parquet_root,
        url,
        all_cdm_tables=cdm_tables_for_version(cdm_ver),
        vocab_tables=vocab_tables_for_version(cdm_ver),
        oracle_tables=ORACLE_TABLES + present_optional,
        cdm_schema=cdm_sch,
        oracle_schema=orc_sch,
        cohort_schema=coh_sch,
        include_vocab=include_vocab,
        include_oracle=include_oracle,
        create_indexes=create_indexes,
        overwrite=overwrite,
        batch_size=batch_size,
        dbapi_module=dbapi_module,
    )
