"""ADBC PostgreSQL streaming bulk loader for OMOP CDM v5.4 / v5.5 Parquet directories."""

from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from omopsim._errors import OmopsimError, SpecificationError

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

# Key OHDSI analytical indexes applied after bulk COPY when create_indexes=True
_CDM_INDEX_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("idx_person_id", "person", ("person_id",)),
    ("idx_obs_period_pid", "observation_period", ("person_id",)),
    ("idx_visit_pid", "visit_occurrence", ("person_id",)),
    ("idx_visit_detail_pid", "visit_detail", ("person_id", "visit_occurrence_id")),
    ("idx_cond_occ_pid", "condition_occurrence", ("person_id", "condition_concept_id")),
    ("idx_cond_era_pid", "condition_era", ("person_id", "condition_concept_id")),
    ("idx_drug_exp_pid", "drug_exposure", ("person_id", "drug_concept_id")),
    ("idx_drug_era_pid", "drug_era", ("person_id", "drug_concept_id")),
    ("idx_meas_pid", "measurement", ("person_id", "measurement_concept_id")),
    ("idx_obs_pid", "observation", ("person_id", "observation_concept_id")),
    ("idx_proc_pid", "procedure_occurrence", ("person_id", "procedure_concept_id")),
    ("idx_death_pid", "death", ("person_id",)),
    ("idx_concept_id", "concept", ("concept_id",)),
    ("idx_concept_code_vocab", "concept", ("concept_code", "vocabulary_id", "domain_id")),
    ("idx_ca_anc_desc", "concept_ancestor", ("ancestor_concept_id", "descendant_concept_id")),
    ("idx_ca_desc", "concept_ancestor", ("descendant_concept_id",)),
    ("idx_cr_c1", "concept_relationship", ("concept_id_1", "relationship_id")),
    ("idx_cr_c2", "concept_relationship", ("concept_id_2", "relationship_id")),
)


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise SpecificationError(f"Invalid PostgreSQL identifier for {label}: {name!r}")
    return name


def _quote_ident(name: str, label: str = "identifier") -> str:
    validated = _validate_ident(name, label)
    return f'"{validated}"'


def arrow_type_to_pg(dtype: pa.DataType) -> str:
    """Map a PyArrow scalar type to its OMOP CDM v5.4/v5.5 PostgreSQL SQL type."""
    if pa.types.is_int64(dtype):
        return "BIGINT"
    if pa.types.is_uint64(dtype):
        return "NUMERIC(20, 0)"
    if pa.types.is_uint32(dtype):
        return "BIGINT"
    if (
        pa.types.is_int32(dtype)
        or pa.types.is_int16(dtype)
        or pa.types.is_int8(dtype)
        or pa.types.is_uint16(dtype)
        or pa.types.is_uint8(dtype)
    ):
        return "INTEGER"
    if pa.types.is_float64(dtype):
        return "DOUBLE PRECISION"
    if pa.types.is_float32(dtype):
        return "REAL"
    if pa.types.is_date32(dtype) or pa.types.is_date64(dtype):
        return "DATE"
    if pa.types.is_timestamp(dtype):
        if getattr(dtype, "tz", None) is not None:
            return "TIMESTAMP WITH TIME ZONE"
        return "TIMESTAMP"
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return "TEXT"
    if pa.types.is_boolean(dtype):
        return "BOOLEAN"
    raise SpecificationError(f"Unsupported Arrow type for PostgreSQL DDL: {dtype}")


def create_table_ddl(
    schema: pa.Schema,
    qualified_table: str | None = None,
    *,
    schema_name: str | None = None,
    table_name: str | None = None,
) -> str:
    """Build a strictly double-quoted PostgreSQL ``CREATE TABLE`` statement from a PyArrow schema.

    Double-quoting every identifier ensures reserved SQL keywords such as ``note_nlp."offset"``
    and mixed-case schema names match ADBC ``adbc_ingest`` identically.
    """
    if schema_name is not None and table_name is not None:
        target = f"{_quote_ident(schema_name, 'schema')}.{_quote_ident(table_name, 'table')}"
    elif qualified_table is not None:
        parts = qualified_table.split(".")
        if len(parts) == 2:
            target = f"{_quote_ident(parts[0], 'schema')}.{_quote_ident(parts[1], 'table')}"
        elif len(parts) == 1:
            target = _quote_ident(parts[0], "table")
        else:
            raise SpecificationError(f"Invalid qualified_table: {qualified_table!r}")
    else:
        raise SpecificationError("Provide either qualified_table or (schema_name, table_name)")

    col_defs = []
    for field in schema:
        pg_type = arrow_type_to_pg(field.type)
        null_clause = "" if field.nullable else " NOT NULL"
        quoted_col = _quote_ident(field.name, "column")
        col_defs.append(f"  {quoted_col} {pg_type}{null_clause}")
    body = ",\n".join(col_defs)
    return f"CREATE TABLE {target} (\n{body}\n)"


def index_ddl_statements(cdm_schema: str, *, include_vocab: bool = True) -> list[str]:
    """Return strictly quoted OHDSI analytical ``CREATE INDEX`` statements for ``cdm_schema``."""
    q_schema = _quote_ident(cdm_schema, "cdm_schema")
    vocab_tables = {"concept", "concept_ancestor", "concept_relationship"}
    stmts: list[str] = []
    for idx_name, table, cols in _CDM_INDEX_SPECS:
        if not include_vocab and table in vocab_tables:
            continue
        q_idx = _quote_ident(idx_name, "index")
        q_tbl = _quote_ident(table, "table")
        col_list = ", ".join(_quote_ident(c, "column") for c in cols)
        stmts.append(f"CREATE INDEX IF NOT EXISTS {q_idx} ON {q_schema}.{q_tbl} ({col_list})")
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
    if batch_size < 1:
        raise SpecificationError(f"batch_size must be >= 1, got {batch_size}")
    q_schema = _quote_ident(schema_name, "schema_name")
    q_table = _quote_ident(table_name, "table_name")
    qualified = f"{q_schema}.{q_table}"

    pf = pq.ParquetFile(pq_file)
    arrow_schema = pf.schema_arrow
    if overwrite:
        cursor.execute(f"DROP TABLE IF EXISTS {qualified}")
    cursor.execute(create_table_ddl(arrow_schema, schema_name=schema_name, table_name=table_name))

    total_rows = int(pf.metadata.num_rows)
    if total_rows > 0:
        # Cast UInt64 columns (e.g. oracle_metadata.seed) to Decimal128 for exact PG NUMERIC
        ingest_schema = arrow_schema
        has_uint64 = any(pa.types.is_uint64(f.type) for f in arrow_schema)
        if has_uint64:
            ingest_schema = pa.schema(
                [
                    pa.field(f.name, pa.decimal128(20, 0), nullable=f.nullable)
                    if pa.types.is_uint64(f.type)
                    else f
                    for f in arrow_schema
                ]
            )

            def _cast_batches() -> Any:  # noqa: ANN401
                for batch in pf.iter_batches(batch_size=batch_size):
                    cols = [
                        col.cast(pa.decimal128(20, 0)) if pa.types.is_uint64(col.type) else col
                        for col in batch.columns
                    ]
                    yield pa.RecordBatch.from_arrays(cols, schema=ingest_schema)

            reader = pa.RecordBatchReader.from_batches(ingest_schema, _cast_batches())
        else:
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
    """Stream an ``omopsim`` Parquet directory into PostgreSQL via ADBC binary COPY."""
    if batch_size < 1:
        raise SpecificationError(f"batch_size must be >= 1, got {batch_size}")
    cdm_sch = _validate_ident(cdm_schema, "cdm_schema")
    orc_sch = _validate_ident(oracle_schema, "oracle_schema")
    coh_sch = None if cohort_schema is None else _validate_ident(cohort_schema, "cohort_schema")
    if include_oracle and cdm_sch.lower() == orc_sch.lower():
        raise SpecificationError(
            "cdm_schema and oracle_schema must be distinct (case-insensitive) "
            "to keep cdm.* pure OMOP"
        )
    if include_oracle and coh_sch is not None and coh_sch.lower() == orc_sch.lower():
        raise SpecificationError(
            "cohort_schema and oracle_schema must be distinct (case-insensitive)"
        )

    driver = _import_adbc_postgresql() if dbapi_module is None else dbapi_module
    vocab_set = set(vocab_tables)
    all_cdm_set = set(all_cdm_tables)
    cdm_dir = parquet_root / "cdm"
    oracle_dir = parquet_root / "oracle"
    ingested: dict[str, int] = {}

    # Validate all required source Parquet files BEFORE opening/mutating the target DB
    for table in all_cdm_tables:
        if not include_vocab and table in vocab_set:
            continue
        pq_file = cdm_dir / f"{table}.parquet"
        if not pq_file.is_file():
            raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")
    if include_oracle and oracle_dir.is_dir():
        for table in oracle_tables:
            pq_file = oracle_dir / f"{table}.parquet"
            if not pq_file.is_file():
                raise FileNotFoundError(f"Expected oracle Parquet table not found: {pq_file}")
        cdm_src_path = cdm_dir / "cdm_source.parquet"
        if cdm_src_path.is_file():
            orc_meta = pq.read_table(
                oracle_dir / "oracle_metadata.parquet", columns=["spec_sha256"]
            )
            cdm_src = pq.read_table(cdm_src_path, columns=["source_description"])
            shas = orc_meta.column("spec_sha256").to_pylist()
            descs = cdm_src.column("source_description").to_pylist()
            if shas and descs and isinstance(descs[0], str) and "sha256=" in descs[0]:
                if f"sha256={shas[0]}" not in descs[0]:
                    raise SpecificationError(
                        f"Mismatched cdm/ and oracle/ directories under {parquet_root}: "
                        f"oracle sha256={shas[0]} does not match cdm_source.source_description"
                    )

    con = driver.connect(url)
    try:
        with con.cursor() as cur:
            q_cdm = _quote_ident(cdm_sch, "cdm_schema")
            cur.execute(f"CREATE SCHEMA IF NOT EXISTS {q_cdm}")
            if coh_sch is not None and coh_sch.lower() != cdm_sch.lower():
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {_quote_ident(coh_sch, 'cohort_schema')}")

            # When overwriting with CDM v5.4, remove stale v5.5-only vocabulary tables
            if overwrite and include_vocab:
                for extra_v55 in (
                    "pack_content",
                    "concept_metadata",
                    "concept_relationship_metadata",
                ):
                    if extra_v55 not in all_cdm_set:
                        cur.execute(
                            f"DROP TABLE IF EXISTS {q_cdm}.{_quote_ident(extra_v55, 'table')}"
                        )

            for table in all_cdm_tables:
                if not include_vocab and table in vocab_set:
                    continue
                pq_file = cdm_dir / f"{table}.parquet"
                rows = ingest_parquet_table(
                    cur,
                    pq_file,
                    cdm_sch,
                    table,
                    overwrite=overwrite,
                    batch_size=batch_size,
                )
                ingested[f"{cdm_sch}.{table}"] = rows

            if coh_sch is not None and coh_sch.lower() != cdm_sch.lower():
                for res_tbl in ("cohort", "cohort_definition"):
                    pq_file = cdm_dir / f"{res_tbl}.parquet"
                    if pq_file.is_file():
                        rows = ingest_parquet_table(
                            cur,
                            pq_file,
                            coh_sch,
                            res_tbl,
                            overwrite=overwrite,
                            batch_size=batch_size,
                        )
                        ingested[f"{coh_sch}.{res_tbl}"] = rows

            if include_oracle and oracle_dir.is_dir():
                cur.execute(f"CREATE SCHEMA IF NOT EXISTS {_quote_ident(orc_sch, 'oracle_schema')}")
                for table in oracle_tables:
                    pq_file = oracle_dir / f"{table}.parquet"
                    if pq_file.is_file():
                        rows = ingest_parquet_table(
                            cur,
                            pq_file,
                            orc_sch,
                            table,
                            overwrite=overwrite,
                            batch_size=batch_size,
                        )
                        ingested[f"{orc_sch}.{table}"] = rows
            elif overwrite and include_oracle:
                q_orc = _quote_ident(orc_sch, "oracle_schema")
                for table in oracle_tables:
                    cur.execute(f"DROP TABLE IF EXISTS {q_orc}.{_quote_ident(table, 'table')}")

            if create_indexes:
                for stmt in index_ddl_statements(cdm_sch, include_vocab=include_vocab):
                    cur.execute(stmt)

        con.commit()
    except Exception:
        if hasattr(con, "rollback"):
            try:
                con.rollback()
            except Exception:
                pass
        raise
    finally:
        con.close()

    return ingested
