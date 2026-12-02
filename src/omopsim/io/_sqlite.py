"""Eunomia-compatible SQLite materializer for OMOP CDM v5.4 / v5.5 Parquet directories."""

from __future__ import annotations

import os
import re
import sqlite3
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal, cast

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from omopsim._errors import SpecificationError

SqliteDateFormat = Literal["unix_epoch", "iso"]

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")

# Core OHDSI analytical indexes matching Eunomia / HADES query patterns
_SQLITE_CDM_INDEX_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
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

_SQLITE_ORACLE_INDEX_SPECS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("idx_oracle_person_pid", "oracle_person", ("person_id",)),
    ("idx_oracle_disease_pid", "oracle_disease_onset", ("person_id",)),
    ("idx_oracle_treatment_pid", "oracle_treatment", ("person_id",)),
    ("idx_oracle_coded_cid", "oracle_coded_event", ("condition_occurrence_id",)),
    ("idx_oracle_coded_pid", "oracle_coded_event", ("person_id", "target_anchor_concept_id")),
)

# Exact Achilles 1.7.2 lowercase results tables (SQLite types)
SQLITE_ACHILLES_DDL: tuple[str, ...] = (
    (
        'CREATE TABLE IF NOT EXISTS "achilles_analysis" ('
        '"analysis_id" INTEGER, '
        '"analysis_name" TEXT, '
        '"stratum_1_name" TEXT, '
        '"stratum_2_name" TEXT, '
        '"stratum_3_name" TEXT, '
        '"stratum_4_name" TEXT, '
        '"stratum_5_name" TEXT, '
        '"is_default" INTEGER, '
        '"category" TEXT'
        ")"
    ),
    (
        'CREATE TABLE IF NOT EXISTS "achilles_results" ('
        '"analysis_id" INTEGER, '
        '"stratum_1" TEXT, '
        '"stratum_2" TEXT, '
        '"stratum_3" TEXT, '
        '"stratum_4" TEXT, '
        '"stratum_5" TEXT, '
        '"count_value" INTEGER'
        ")"
    ),
    (
        'CREATE TABLE IF NOT EXISTS "achilles_results_dist" ('
        '"analysis_id" INTEGER, '
        '"stratum_1" TEXT, '
        '"stratum_2" TEXT, '
        '"stratum_3" TEXT, '
        '"stratum_4" TEXT, '
        '"stratum_5" TEXT, '
        '"count_value" INTEGER, '
        '"min_value" REAL, '
        '"max_value" REAL, '
        '"avg_value" REAL, '
        '"stdev_value" REAL, '
        '"median_value" REAL, '
        '"p10_value" REAL, '
        '"p25_value" REAL, '
        '"p75_value" REAL, '
        '"p90_value" REAL'
        ")"
    ),
)


def _validate_ident(name: str, label: str) -> str:
    if not _IDENT_RE.match(name):
        raise SpecificationError(f"Invalid SQLite identifier for {label}: {name!r}")
    return name


def _quote_ident(name: str, label: str = "identifier") -> str:
    return f'"{_validate_ident(name, label)}"'


def arrow_type_to_sqlite(
    dtype: pa.DataType,
    *,
    date_format: SqliteDateFormat = "unix_epoch",
) -> str:
    """Map a PyArrow scalar type to an OHDSI Eunomia-compatible SQLite column type.

    When ``date_format="unix_epoch"`` (default), ``DATE`` columns use SQLite ``DATE``
    affinity storing integer Unix epoch seconds (``days_since_1970 * 86400``) and
    timestamp columns use ``REAL`` affinity storing floating-point Unix epoch seconds,
    matching OHDSI ``Eunomia``, ``DatabaseConnector``, and ``SqlRender`` 100%.
    When ``date_format="iso"``, dates and timestamps use ``TEXT`` storing ISO-8601
    strings (``YYYY-MM-DD`` and ``YYYY-MM-DD HH:MM:SS``).
    """
    if (
        pa.types.is_int64(dtype)
        or pa.types.is_int32(dtype)
        or pa.types.is_int16(dtype)
        or pa.types.is_int8(dtype)
        or pa.types.is_uint32(dtype)
        or pa.types.is_uint16(dtype)
        or pa.types.is_uint8(dtype)
        or pa.types.is_boolean(dtype)
    ):
        return "INTEGER"
    if pa.types.is_uint64(dtype):
        # SQLite INTEGER is signed 64-bit and coerces overflowing numeric strings to lossy REAL;
        # TEXT preserves full unsigned 64-bit values (e.g. oracle_metadata.seed) losslessly.
        return "TEXT"
    if pa.types.is_float64(dtype) or pa.types.is_float32(dtype):
        return "REAL"
    if pa.types.is_date32(dtype) or pa.types.is_date64(dtype):
        return "DATE" if date_format == "unix_epoch" else "TEXT"
    if pa.types.is_timestamp(dtype):
        return "REAL" if date_format == "unix_epoch" else "TEXT"
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return "TEXT"
    raise SpecificationError(f"Unsupported Arrow type for SQLite DDL: {dtype}")


def sqlite_create_table_ddl(
    schema: pa.Schema,
    table_name: str,
    *,
    date_format: SqliteDateFormat = "unix_epoch",
) -> str:
    """Build a strictly double-quoted SQLite ``CREATE TABLE`` statement from a PyArrow schema."""
    q_table = _quote_ident(table_name, "table")
    col_defs: list[str] = []
    for field in schema:
        sql_type = arrow_type_to_sqlite(field.type, date_format=date_format)
        null_clause = "" if field.nullable else " NOT NULL"
        q_col = _quote_ident(field.name, "column")
        col_defs.append(f"  {q_col} {sql_type}{null_clause}")
    body = ",\n".join(col_defs)
    return f"CREATE TABLE {q_table} (\n{body}\n)"


def _convert_column_for_sqlite(
    col: pa.Array,
    *,
    date_format: SqliteDateFormat,
) -> Sequence[object]:
    """Convert a PyArrow array batch column to SQLite-bindable Python scalars."""
    dtype = col.type
    if pa.types.is_date32(dtype):
        if date_format == "unix_epoch":
            secs = cast(pa.Array, pc.multiply(col.cast(pa.int32()).cast(pa.int64()), 86_400))
            return secs.to_pylist()
        return [None if v is None else v.isoformat() for v in col.to_pylist()]
    if pa.types.is_date64(dtype):
        if date_format == "unix_epoch":
            secs = cast(pa.Array, pc.divide(col.cast(pa.int64()), 1_000))
            return secs.to_pylist()
        return [None if v is None else v.isoformat() for v in col.to_pylist()]
    if pa.types.is_timestamp(dtype):
        if date_format == "unix_epoch":
            tz = getattr(dtype, "tz", None)
            us_arr = col.cast(pa.timestamp("us", tz=tz)).cast(pa.int64())
            secs = cast(pa.Array, pc.divide(us_arr.cast(pa.float64()), 1_000_000.0))
            return secs.to_pylist()
        return [None if v is None else v.strftime("%Y-%m-%d %H:%M:%S") for v in col.to_pylist()]
    if pa.types.is_uint64(dtype):
        return [None if v is None else str(v) for v in col.to_pylist()]
    if pa.types.is_boolean(dtype):
        return [None if v is None else (1 if v else 0) for v in col.to_pylist()]
    return col.to_pylist()


def _ingest_parquet_into_sqlite(
    con: sqlite3.Connection,
    pq_file: Path,
    table_name: str,
    *,
    date_format: SqliteDateFormat,
    batch_size: int,
) -> int:
    """Create ``table_name`` in ``con`` and stream all rows from ``pq_file``."""
    pf = pq.ParquetFile(pq_file)
    schema = pf.schema_arrow
    q_table = _quote_ident(table_name, "table")
    con.execute(f"DROP TABLE IF EXISTS {q_table}")
    con.execute(sqlite_create_table_ddl(schema, table_name, date_format=date_format))

    total_rows = int(pf.metadata.num_rows)
    if total_rows > 0:
        placeholders = ", ".join("?" for _ in schema)
        insert_sql = f"INSERT INTO {q_table} VALUES ({placeholders})"
        for batch in pf.iter_batches(batch_size=batch_size):
            converted_cols = [
                _convert_column_for_sqlite(batch.column(i), date_format=date_format)
                for i in range(batch.num_columns)
            ]
            con.executemany(insert_sql, zip(*converted_cols, strict=True))
    return total_rows


def _create_sqlite_indexes(
    con: sqlite3.Connection,
    specs: tuple[tuple[str, str, tuple[str, ...]], ...],
    loaded_tables: set[str],
) -> None:
    for idx_name, table, cols in specs:
        if table not in loaded_tables:
            continue
        q_idx = _quote_ident(idx_name, "index")
        q_tbl = _quote_ident(table, "table")
        col_list = ", ".join(_quote_ident(c, "column") for c in cols)
        con.execute(f"CREATE INDEX IF NOT EXISTS {q_idx} ON {q_tbl} ({col_list})")


def _cleanup_sqlite_sidecars(db_path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        p = Path(f"{db_path}{suffix}")
        if p.exists():
            p.unlink()


def _populate_cdm_sqlite(
    con: sqlite3.Connection,
    cdm_dir: Path,
    *,
    cdm_tables: tuple[str, ...],
    vocab_tables: tuple[str, ...],
    include_vocab: bool,
    init_achilles_tables: bool,
    create_indexes: bool,
    date_format: SqliteDateFormat,
    batch_size: int,
) -> None:
    vocab_set = set(vocab_tables)
    loaded: set[str] = set()
    for table in cdm_tables:
        if not include_vocab and table in vocab_set:
            continue
        pq_file = cdm_dir / f"{table}.parquet"
        _ingest_parquet_into_sqlite(
            con,
            pq_file,
            table,
            date_format=date_format,
            batch_size=batch_size,
        )
        loaded.add(table)

    if init_achilles_tables:
        for ddl in SQLITE_ACHILLES_DDL:
            con.execute(ddl)

    if create_indexes:
        _create_sqlite_indexes(con, _SQLITE_CDM_INDEX_SPECS, loaded)

    con.commit()


def _populate_oracle_sqlite(
    con: sqlite3.Connection,
    oracle_dir: Path,
    *,
    oracle_tables: tuple[str, ...],
    create_indexes: bool,
    date_format: SqliteDateFormat,
    batch_size: int,
) -> None:
    loaded: set[str] = set()
    for table in oracle_tables:
        pq_file = oracle_dir / f"{table}.parquet"
        _ingest_parquet_into_sqlite(
            con,
            pq_file,
            table,
            date_format=date_format,
            batch_size=batch_size,
        )
        loaded.add(table)

    if create_indexes:
        _create_sqlite_indexes(con, _SQLITE_ORACLE_INDEX_SPECS, loaded)

    con.commit()


def _stage_sqlite_file(
    target: Path,
    populate_fn: Callable[[sqlite3.Connection], None],
) -> Path:
    """Create a staged sibling SQLite database ready for atomic ``os.replace()``."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = target.parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.sqlite"
    con = sqlite3.connect(str(tmp_db))
    try:
        con.execute("PRAGMA journal_mode = OFF")
        con.execute("PRAGMA synchronous = OFF")
        con.execute("PRAGMA temp_store = MEMORY")
        con.execute("PRAGMA cache_size = -64000")
        populate_fn(con)
        con.execute("ANALYZE")
        con.commit()
        con.execute("PRAGMA journal_mode = DELETE")
        con.execute("PRAGMA synchronous = FULL")
        con.close()
    except Exception:
        con.close()
        _cleanup_sqlite_sidecars(tmp_db)
        raise
    return tmp_db


def load_parquet_into_sqlite(
    parquet_root: Path,
    sqlite_path: str | Path = ":memory:",
    *,
    all_cdm_tables: tuple[str, ...],
    vocab_tables: tuple[str, ...],
    oracle_tables: tuple[str, ...],
    oracle_path: str | Path | None = None,
    include_vocab: bool = True,
    init_achilles_tables: bool = False,
    create_indexes: bool = True,
    date_format: SqliteDateFormat = "unix_epoch",
    overwrite: bool = True,
    batch_size: int = 65_536,
) -> sqlite3.Connection:
    """Materialize an ``omopsim`` Parquet directory into an Eunomia-compatible SQLite database.

    By default, the CDM SQLite file contains 100% pure OMOP tables (zero ``oracle_*`` tables).
    Pass ``oracle_path`` to materialize an isolated sibling SQLite database holding the
    ``oracle_*`` tables.
    """
    if date_format not in ("unix_epoch", "iso"):
        raise SpecificationError(
            f"Unsupported date_format {date_format!r}; expected 'unix_epoch' or 'iso'"
        )
    if isinstance(batch_size, bool) or batch_size < 1:
        raise SpecificationError(f"batch_size must be >= 1, got {batch_size!r}")

    is_memory = str(sqlite_path) == ":memory:"
    cdm_target = None if is_memory else Path(sqlite_path)
    orc_target: Path | None = None
    if oracle_path is not None:
        if str(oracle_path) == ":memory:":
            raise SpecificationError("oracle_path must be a filesystem path, not ':memory:'")
        orc_target = Path(oracle_path)

    # Validate target paths and overwrite guards BEFORE touching disk
    if cdm_target is not None:
        if cdm_target.is_dir():
            raise IsADirectoryError(f"SQLite target path is a directory: {cdm_target}")
        if not overwrite and cdm_target.exists():
            raise FileExistsError(
                f"SQLite database already exists: {cdm_target}; pass overwrite=True to replace it."
            )
    if orc_target is not None:
        if orc_target.is_dir():
            raise IsADirectoryError(f"Oracle SQLite target path is a directory: {orc_target}")
        if not overwrite and orc_target.exists():
            raise FileExistsError(
                f"Oracle SQLite database already exists: {orc_target}; "
                "pass overwrite=True to replace it."
            )
        if cdm_target is not None and cdm_target.resolve() == orc_target.resolve():
            raise SpecificationError(
                "sqlite_path and oracle_path must be distinct to keep main pure OMOP"
            )

    # Validate all required source Parquet files BEFORE creating or mutating any target DB file
    cdm_dir = parquet_root / "cdm"
    vocab_set = set(vocab_tables)
    for table in all_cdm_tables:
        if not include_vocab and table in vocab_set:
            continue
        pq_file = cdm_dir / f"{table}.parquet"
        if not pq_file.is_file():
            raise FileNotFoundError(f"Expected OMOP Parquet table not found: {pq_file}")

    oracle_dir = parquet_root / "oracle"
    if orc_target is not None:
        if not oracle_dir.is_dir():
            raise FileNotFoundError(
                f"oracle_path={orc_target} requested, but oracle directory not found: {oracle_dir}"
            )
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

    def _run_cdm(con: sqlite3.Connection) -> None:
        _populate_cdm_sqlite(
            con,
            cdm_dir,
            cdm_tables=all_cdm_tables,
            vocab_tables=vocab_tables,
            include_vocab=include_vocab,
            init_achilles_tables=init_achilles_tables,
            create_indexes=create_indexes,
            date_format=date_format,
            batch_size=batch_size,
        )

    def _run_oracle(con: sqlite3.Connection) -> None:
        _populate_oracle_sqlite(
            con,
            oracle_dir,
            oracle_tables=oracle_tables,
            create_indexes=create_indexes,
            date_format=date_format,
            batch_size=batch_size,
        )

    # Stage isolated oracle SQLite first (if requested) so any failure leaves targets untouched
    tmp_orc: Path | None = None
    tmp_cdm: Path | None = None
    try:
        if orc_target is not None:
            tmp_orc = _stage_sqlite_file(orc_target, _run_oracle)

        if is_memory:
            con = sqlite3.connect(":memory:")
            try:
                _run_cdm(con)
            except Exception:
                con.close()
                raise
            if tmp_orc is not None and orc_target is not None:
                os.replace(tmp_orc, orc_target)
                tmp_orc = None
            return con

        assert cdm_target is not None
        tmp_cdm = _stage_sqlite_file(cdm_target, _run_cdm)
        os.replace(tmp_cdm, cdm_target)
        tmp_cdm = None
        for suffix in ("-journal", "-wal", "-shm"):
            stale = Path(f"{cdm_target}{suffix}")
            if stale.exists():
                stale.unlink()
        if tmp_orc is not None and orc_target is not None:
            os.replace(tmp_orc, orc_target)
            tmp_orc = None
            for suffix in ("-journal", "-wal", "-shm"):
                stale = Path(f"{orc_target}{suffix}")
                if stale.exists():
                    stale.unlink()
        return sqlite3.connect(str(cdm_target))
    except Exception:
        if tmp_cdm is not None:
            _cleanup_sqlite_sidecars(tmp_cdm)
        if tmp_orc is not None:
            _cleanup_sqlite_sidecars(tmp_orc)
        raise
