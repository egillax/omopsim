"""ADBC PostgreSQL streaming bulk loader for OMOP CDM v5.4 Parquet directories."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from omopsim._errors import OmopsimError, SpecificationError

# Key OHDSI analytical indexes applied after bulk COPY when create_indexes=True
_CDM_INDEX_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("idx_person_id", "person", ("person_id",)),
    ("idx_obs_period_pid", "observation_period", ("person_id",)),
    ("idx_visit_pid", "visit_occurrence", ("person_id",)),
    ("idx_cond_occ_pid", "condition_occurrence", ("person_id", "condition_concept_id")),
    ("idx_cond_era_pid", "condition_era", ("person_id", "condition_concept_id")),
    ("idx_drug_exp_pid", "drug_exposure", ("person_id", "drug_concept_id")),
    ("idx_drug_era_pid", "drug_era", ("person_id", "drug_concept_id")),
    ("idx_meas_pid", "measurement", ("person_id", "measurement_concept_id")),
    ("idx_death_pid", "death", ("person_id",)),
    ("idx_concept_id", "concept", ("concept_id",)),
    ("idx_ca_anc_desc", "concept_ancestor", ("ancestor_concept_id", "descendant_concept_id")),
    ("idx_ca_desc", "concept_ancestor", ("descendant_concept_id",)),
    ("idx_cr_c1", "concept_relationship", ("concept_id_1", "relationship_id")),
)


def arrow_type_to_pg(dtype: pa.DataType) -> str:
    """Map a PyArrow scalar type to its OMOP CDM v5.4 PostgreSQL SQL type."""
    if pa.types.is_int64(dtype):
        return "BIGINT"
    if pa.types.is_int32(dtype) or pa.types.is_int16(dtype) or pa.types.is_int8(dtype):
        return "INTEGER"
    if pa.types.is_float64(dtype):
        return "DOUBLE PRECISION"
    if pa.types.is_float32(dtype):
        return "REAL"
    if pa.types.is_date32(dtype) or pa.types.is_date64(dtype):
        return "DATE"
    if pa.types.is_timestamp(dtype):
        return "TIMESTAMP"
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return "TEXT"
    if pa.types.is_boolean(dtype):
        return "BOOLEAN"
    raise SpecificationError(f"Unsupported Arrow type for PostgreSQL DDL: {dtype}")


def create_table_ddl(schema: pa.Schema, qualified_table: str) -> str:
    """Build a PostgreSQL ``CREATE TABLE`` statement from a PyArrow schema."""
    col_defs = []
    for field in schema:
        pg_type = arrow_type_to_pg(field.type)
        null_clause = "" if field.nullable else " NOT NULL"
        col_defs.append(f"  {field.name} {pg_type}{null_clause}")
    body = ",\n".join(col_defs)
    return f"CREATE TABLE {qualified_table} (\n{body}\n)"


def index_ddl_statements(cdm_schema: str, *, include_vocab: bool = True) -> list[str]:
    """Return standard OHDSI analytical ``CREATE INDEX`` statements for ``cdm_schema``."""
    vocab_tables = {"concept", "concept_ancestor", "concept_relationship"}
    stmts: list[str] = []
    for idx_name, table, cols in _CDM_INDEX_SPECS:
        if not include_vocab and table in vocab_tables:
            continue
        col_list = ", ".join(cols)
        stmts.append(f"CREATE INDEX IF NOT EXISTS {idx_name} ON {cdm_schema}.{table} ({col_list})")
    return stmts


def _import_adbc_postgresql() -> Any:  # noqa: ANN401
    try:
        return importlib.import_module("adbc_driver_postgresql.dbapi")
    except ImportError as exc:
        raise OmopsimError(
            "PostgreSQL loading requires the optional ADBC PostgreSQL driver. "
            'Install it with: pip install "omopsim[postgresql]"'
        ) from exc


def ingest_parquet_table(
    cursor: Any,  # noqa: ANN401
    pq_file: Path,
    schema_name: str,
    table_name: str,
    *,
    overwrite: bool = True,
    batch_size: int = 131_072,
) -> int:
    """Create and stream-COPY a single Parquet file into PostgreSQL via ADBC."""
    pf = pq.ParquetFile(pq_file)
    arrow_schema = pf.schema_arrow
    qualified = f"{schema_name}.{table_name}"
    if overwrite:
        cursor.execute(f"DROP TABLE IF EXISTS {qualified} CASCADE")
    cursor.execute(create_table_ddl(arrow_schema, qualified))

    total_rows = int(pf.metadata.num_rows)
    if total_rows > 0:
        reader = pa.RecordBatchReader.from_batches(
            arrow_schema,
            pf.iter_batches(batch_size=batch_size),
        )
        cursor.adbc_ingest(
            table_name,
            reader,
            mode="append",
            db_schema_name=schema_name,
        )
    return total_rows


def load_parquet_into_postgresql(
    parquet_root: Path,
    url: str,
    *,
    all_cdm_tables: tuple[str, ...],
    vocab_tables: tuple[str, ...],
    oracle_tables: tuple[str, ...],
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
    """Stream an ``omopsim`` Parquet directory into PostgreSQL via ADBC binary COPY.

    Args:
        parquet_root: Directory containing ``cdm/`` (and optionally ``oracle/``).
        url: PostgreSQL connection URI (e.g. ``"postgresql://user:pass@host:5432/db"``).
        all_cdm_tables: Ordered tuple of OMOP CDM v5.4 table names.
        vocab_tables: Subset of table names belonging to OMOP vocabularies.
        oracle_tables: Isolated ``oracle.*`` table names.
        cdm_schema: Target PostgreSQL schema for OMOP CDM v5.4 tables.
        oracle_schema: Isolated PostgreSQL schema for ``oracle.*`` tables.
        cohort_schema: Optional results schema where empty ``cohort`` and
            ``cohort_definition`` tables are created for Circe / ``prognos`` / HADES.
        include_vocab: Whether to load the 9 vocabulary tables into ``cdm_schema``.
        include_oracle: Whether to load ``oracle/`` tables into ``oracle_schema``.
        create_indexes: Whether to create analytical B-tree indexes after loading.
        overwrite: Drop and recreate existing target tables if present.
        batch_size: Rows per PyArrow batch streamed into PostgreSQL COPY.
        dbapi_module: Optional DBAPI-compatible module override (used for unit testing).

    Returns:
        Dictionary mapping ``"<schema>.<table>"`` to ingested row counts.
    """
    driver = _import_adbc_postgresql() if dbapi_module is None else dbapi_module
    vocab_set = set(vocab_tables)
    cdm_dir = parquet_root / "cdm"
    oracle_dir = parquet_root / "oracle"
    ingested: dict[str, int] = {}

    con = driver.connect(url)
    try:
        with con.cursor() as cur:
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {cdm_schema}")
            if cohort_schema is not None and cohort_schema != cdm_schema:
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {cohort_schema}")

            for table in all_cdm_tables:
                if not include_vocab and table in vocab_set:
                    continue
                pq_file = cdm_dir / f"{table}.parquet"
                if not pq_file.is_file():
                    raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")
                rows = ingest_parquet_table(
                    cur,
                    pq_file,
                    cdm_schema,
                    table,
                    overwrite=overwrite,
                    batch_size=batch_size,
                )
                ingested[f"{cdm_schema}.{table}"] = rows

            if cohort_schema is not None and cohort_schema != cdm_schema:
                for res_tbl in ("cohort", "cohort_definition"):
                    pq_file = cdm_dir / f"{res_tbl}.parquet"
                    if pq_file.is_file():
                        rows = ingest_parquet_table(
                            cur,
                            pq_file,
                            cohort_schema,
                            res_tbl,
                            overwrite=overwrite,
                            batch_size=batch_size,
                        )
                        ingested[f"{cohort_schema}.{res_tbl}"] = rows

            if include_oracle and oracle_dir.is_dir():
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {oracle_schema}")
                for table in oracle_tables:
                    pq_file = oracle_dir / f"{table}.parquet"
                    if pq_file.is_file():
                        rows = ingest_parquet_table(
                            cur,
                            pq_file,
                            oracle_schema,
                            table,
                            overwrite=overwrite,
                            batch_size=batch_size,
                        )
                        ingested[f"{oracle_schema}.{table}"] = rows

            if create_indexes:
                for stmt in index_ddl_statements(cdm_schema, include_vocab=include_vocab):
                    cur.execute(stmt)

        con.commit()
    finally:
        con.close()

    return ingested
