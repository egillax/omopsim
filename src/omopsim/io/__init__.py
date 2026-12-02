"""OMOP CDM v5.4 / v5.5 schema metadata and Parquet / DuckDB / PostgreSQL sinks."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Literal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from omopsim._errors import SpecificationError
from omopsim.io._postgres import load_parquet_into_postgresql as _load_pg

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
            ("pack_concept_id", pa.int32()),
            ("drug_concept_id", pa.int32()),
            ("amount", pa.int32()),
            ("box_size", pa.int32()),
        ]
    ),
    "concept_metadata": pa.schema(
        [
            ("concept_id", pa.int32()),
            ("concept_category", pa.string()),
            ("reuse_status", pa.string()),
        ]
    ),
    "concept_relationship_metadata": pa.schema(
        [
            ("concept_id_1", pa.int32()),
            ("concept_id_2", pa.int32()),
            ("relationship_id", pa.string()),
            ("relationship_predicate_id", pa.string()),
            ("relationship_group", pa.int32()),
            ("mapping_source", pa.string()),
            ("confidence", pa.float64()),
            ("mapping_tool", pa.string()),
            ("mapper", pa.string()),
            ("reviewer", pa.string()),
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


_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _validate_identifier(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise SpecificationError(f"Invalid SQL identifier for {label}: {name!r}")
    return name


def _sql_path_literal(path: Path) -> str:
    escaped = str(path.resolve()).replace("'", "''")
    return f"'{escaped}'"


def copy_vocab_to_cdm(
    vocab_dir: Path,
    cdm_dir: Path,
    *,
    cdm_version: CdmVersion = "5.4",
) -> None:
    """Attach OMOP CDM v5.4 (9) or v5.5 (12) vocabulary Parquet files into ``cdm_dir``.

    Uses fast zero-copy hardlinks when on the same filesystem (crucial for large
    compiled Tier-1 Athena caches) and falls back cleanly to file copy otherwise.
    For OMOP CDM v5.5, optional v5.5 vocabulary tables absent from an older Tier-1
    Athena cache are materialized as empty schema-compliant Parquet files.
    """
    cdm_dir.mkdir(parents=True, exist_ok=True)
    for table in vocab_tables_for_version(cdm_version):
        src = vocab_dir / f"{table}.parquet"
        dst = cdm_dir / f"{table}.parquet"
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        if src.is_file():
            try:
                os.link(src, dst)
            except OSError:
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
    coh_sch = (
        None if cohort_schema is None else _validate_identifier(cohort_schema, "cohort_schema")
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
    cdm_ver = detect_cdm_version_from_parquet(parquet_root)
    for table in cdm_tables_for_version(cdm_ver):
        pq_file = cdm_dir / f"{table}.parquet"
        if not pq_file.is_file():
            raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")
        con.execute(
            f"CREATE OR REPLACE {kind} {cdm_sch}.{table} AS "
            f"SELECT * FROM read_parquet({_sql_path_literal(pq_file)})"
        )

    if coh_sch is not None and coh_sch != cdm_sch:
        con.execute(f"CREATE SCHEMA IF NOT EXISTS {coh_sch}")
        for res_tbl in ("cohort", "cohort_definition"):
            pq_file = cdm_dir / f"{res_tbl}.parquet"
            if pq_file.is_file():
                con.execute(
                    f"CREATE OR REPLACE TABLE {coh_sch}.{res_tbl} AS "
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
    if cdm_sch == orc_sch:
        raise SpecificationError(
            "cdm_schema and oracle_schema must be distinct to keep cdm.* pure OMOP v5.4"
        )
    coh_sch = (
        None if cohort_schema is None else _validate_identifier(cohort_schema, "cohort_schema")
    )
    cdm_ver = detect_cdm_version_from_parquet(parquet_root)
    return _load_pg(
        parquet_root,
        url,
        all_cdm_tables=cdm_tables_for_version(cdm_ver),
        vocab_tables=vocab_tables_for_version(cdm_ver),
        oracle_tables=ORACLE_TABLES,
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
