"""Top-level declarative ``Simulation`` and ``SimulationRun`` orchestration."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import duckdb

from omopsim import _native
from omopsim._errors import SpecificationError, VocabularyError
from omopsim._spec import SPEC_SCHEMA_VERSION, canonical_spec_json, spec_sha256
from omopsim.clinical import ClinicalModel
from omopsim.io import (
    CdmVersion,
    copy_vocab_to_cdm,
    load_parquet_into_duckdb,
    load_parquet_into_postgresql,
)
from omopsim.oracle import OracleHandle
from omopsim.population import Population
from omopsim.site import SiteProfile
from omopsim.vocab import Vocab, core_vocab_dir

_MAX_CHUNK_SIZE = 10_000_000


@dataclass(slots=True)
class SimulationRun:
    """Materialized result of an ``omopsim`` simulation run backed by streaming Parquet."""

    simulation: Simulation
    fingerprint: str
    parquet_dir: Path
    row_counts: dict[str, int]
    oracle: OracleHandle | None = None
    _temp_dir: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def to_parquet(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Atomically export the complete ``cdm/`` (and optional ``oracle/``) Parquet directory."""
        raw_dst = Path(path)
        if raw_dst.is_symlink():
            raise SpecificationError(
                f"Refusing to export onto symlink path {raw_dst}; pass a real directory path."
            )
        dst = raw_dst.resolve()
        src = self.parquet_dir.resolve()
        if dst == src:
            return dst
        if src.is_relative_to(dst) or dst.is_relative_to(src):
            raise SpecificationError(
                f"Destination {dst} cannot be an ancestor or descendant of source {src}"
            )
        if dst.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Destination {dst} already exists; pass overwrite=True to replace it."
                )
            if not dst.is_dir():
                raise SpecificationError(
                    f"Refusing to overwrite non-directory path {dst}; pass a directory path."
                )

        dst.parent.mkdir(parents=True, exist_ok=True)
        # Stage full copy into a sibling temp directory BEFORE replacing an existing export
        stage = Path(tempfile.mkdtemp(prefix=f".{dst.name}_stage_", dir=dst.parent))
        backup: Path | None = None
        try:
            shutil.copytree(src, stage, dirs_exist_ok=True)
            if dst.exists():
                backup = Path(tempfile.mkdtemp(prefix=f".{dst.name}_bak_", dir=dst.parent))
                backup.rmdir()
                dst.rename(backup)
            stage.rename(dst)
            if backup is not None and backup.exists():
                shutil.rmtree(backup)
        except Exception:
            if not dst.exists() and backup is not None and backup.exists():
                backup.rename(dst)
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)
            raise
        return dst

    def to_duckdb(
        self,
        path: str | Path = ":memory:",
        *,
        cdm_schema: str = "main",
        oracle_schema: str = "oracle",
        cohort_schema: str | None = "results",
        materialize: bool = True,
        overwrite: bool = True,
    ) -> duckdb.DuckDBPyConnection:
        """Load the generated CDM (and optional oracle) into DuckDB."""
        return load_parquet_into_duckdb(
            self.parquet_dir,
            path,
            cdm_schema=cdm_schema,
            oracle_schema=oracle_schema,
            cohort_schema=cohort_schema,
            materialize=materialize,
            overwrite=overwrite,
        )

    def to_postgresql(
        self,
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
    ) -> dict[str, int]:
        """Bulk-load the generated OMOP CDM (and optional oracle) into PostgreSQL via ADBC."""
        return load_parquet_into_postgresql(
            self.parquet_dir,
            url,
            cdm_schema=cdm_schema,
            oracle_schema=oracle_schema,
            cohort_schema=cohort_schema,
            include_vocab=include_vocab,
            include_oracle=include_oracle,
            create_indexes=create_indexes,
            overwrite=overwrite,
            batch_size=batch_size,
        )

    def close(self) -> None:
        """Clean up any managed temporary Parquet staging directory."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


@dataclass(frozen=True, slots=True)
class Simulation:
    """Declarative two-layer OMOP CDM v5.4 / v5.5 simulation specification.

    Attributes:
        population: Target demographics and study calendar window.
        clinical: Unified Layer-1 general-population clinical biology model.
        site: Layer-2 healthcare-system observation lens (``gp``, ``claims``, ``ehr``, ``linked``).
        vocab: Vocabulary tier (defaults to zero-download ``Vocab.core()``).
        cdm_version: Target OMOP CDM version (``"5.4"`` or ``"5.5"``).
        seed: Master deterministic 64-bit RNG seed.
        chunk_size: Persons per deterministic Rayon worker chunk.
    """

    population: Population = field(default_factory=Population)
    clinical: ClinicalModel = field(default_factory=ClinicalModel.general_population)
    site: SiteProfile = field(default_factory=lambda: SiteProfile.preset("gp"))
    vocab: Vocab = field(default_factory=Vocab.core)
    cdm_version: CdmVersion = "5.4"
    seed: int = 42
    chunk_size: int = 8_192

    def __post_init__(self) -> None:
        if self.cdm_version not in ("5.4", "5.5"):
            raise SpecificationError(
                f"Simulation.cdm_version must be '5.4' or '5.5', got {self.cdm_version!r}"
            )
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
            or self.seed >= (1 << 64)
        ):
            raise SpecificationError(f"Simulation.seed must be a u64 integer, got {self.seed!r}")
        if (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
            or self.chunk_size < 1
            or self.chunk_size > _MAX_CHUNK_SIZE
        ):
            raise SpecificationError(
                f"Simulation.chunk_size must be in 1..={_MAX_CHUNK_SIZE}, got {self.chunk_size!r}"
            )

    def to_spec_dict(self) -> dict[str, Any]:
        """Serialize the complete simulation into the canonical Rust spec dictionary."""
        return {
            "schema_version": SPEC_SCHEMA_VERSION,
            "cdm_version": self.cdm_version,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "population": self.population.to_spec_dict(),
            "clinical": self.clinical.to_spec_dict(),
            "site": self.site.to_spec_dict(),
            "vocab": self.vocab.to_spec_dict(),
        }

    def to_spec_json(self) -> str:
        """Serialize and validate the canonical JSON specification through Rust."""
        raw = canonical_spec_json(self.to_spec_dict())
        try:
            _native.validate_spec_json(raw)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc
        return raw

    def fingerprint(self) -> str:
        """Return the deterministic SHA-256 hex digest of this simulation spec."""
        return spec_sha256(self.to_spec_json())

    def _resolve_vocab_dir(self) -> Path:
        if self.vocab.tier == "core":
            return core_vocab_dir()
        if self.vocab.path is None or not self.vocab.path.is_dir():
            raise VocabularyError(
                f"Vocabulary directory for tier={self.vocab.tier!r} does not exist: "
                f"{self.vocab.path}"
            )
        return self.vocab.path

    def generate(
        self,
        out_dir: str | Path | None = None,
        *,
        oracle: bool = True,
        overwrite: bool = True,
        num_threads: int | None = None,
    ) -> SimulationRun:
        """Run the Rust chunk-parallel DGP and stream OMOP CDM v5.4/v5.5 Parquet tables.

        Args:
            out_dir: Optional destination directory for ``cdm/`` (and ``oracle/``). When
                omitted, streams into a managed temporary directory.
            oracle: Whether to emit isolated ``oracle/`` latent ground-truth tables.
            overwrite: If ``False`` and ``out_dir`` already exists with ``cdm/`` or ``oracle/``
                content, raise ``FileExistsError``.
            num_threads: Optional explicit Rayon thread count (output is bit-for-bit
                identical across all thread counts).

        Returns:
            ``SimulationRun`` handle (supports context manager ``with sim.generate() as run:``).
        """
        if num_threads is not None and (isinstance(num_threads, bool) or num_threads < 1):
            raise SpecificationError(f"num_threads must be >= 1, got {num_threads!r}")

        spec_json = self.to_spec_json()
        digest = spec_sha256(spec_json)
        vocab_dir = self._resolve_vocab_dir()
        native_vocab_dir = None if self.vocab.tier == "core" else str(vocab_dir)

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="omopsim_")
            target_dir = Path(temp_dir.name)
            try:
                try:
                    row_counts = _native.generate_parquet(
                        spec_json,
                        digest,
                        str(target_dir),
                        vocab_dir=native_vocab_dir,
                        oracle=oracle,
                        num_threads=num_threads,
                    )
                except ValueError as exc:
                    raise SpecificationError(str(exc)) from exc
                copy_vocab_to_cdm(
                    vocab_dir,
                    target_dir / "cdm",
                    cdm_version=self.cdm_version,
                    allow_hardlink=(self.vocab.tier != "core"),
                )
            except Exception:
                temp_dir.cleanup()
                raise
        else:
            raw_target = Path(out_dir)
            if raw_target.is_symlink():
                raise SpecificationError(
                    f"Refusing to generate into symlink path {raw_target}; "
                    "pass a real directory path."
                )
            target_dir = raw_target
            if target_dir.exists():
                if not target_dir.is_dir():
                    raise SpecificationError(
                        f"Refusing to overwrite non-directory path {target_dir}"
                    )
                has_existing = (target_dir / "cdm").exists() or (target_dir / "oracle").exists()
                if not overwrite and has_existing:
                    raise FileExistsError(
                        f"Output directory {target_dir} already contains simulation outputs; "
                        "pass overwrite=True to replace."
                    )

            target_dir.parent.mkdir(parents=True, exist_ok=True)
            stage_dir = Path(
                tempfile.mkdtemp(prefix=f".{target_dir.name}_stage_", dir=target_dir.parent)
            )
            try:
                try:
                    row_counts = _native.generate_parquet(
                        spec_json,
                        digest,
                        str(stage_dir),
                        vocab_dir=native_vocab_dir,
                        oracle=oracle,
                        num_threads=num_threads,
                    )
                except ValueError as exc:
                    raise SpecificationError(str(exc)) from exc
                copy_vocab_to_cdm(
                    vocab_dir,
                    stage_dir / "cdm",
                    cdm_version=self.cdm_version,
                    allow_hardlink=(self.vocab.tier != "core"),
                )

                if not target_dir.exists():
                    stage_dir.rename(target_dir)
                else:
                    # Two-phase swap: keep cdm_bak alive until BOTH cdm/ AND oracle/ succeed so
                    # any exception rolls back both (never pairing a new CDM with an old oracle)
                    cdm_dst = target_dir / "cdm"
                    orc_dst = target_dir / "oracle"
                    cdm_bak: Path | None = None
                    orc_bak: Path | None = None
                    if cdm_dst.exists():
                        cdm_bak = target_dir / f".cdm_bak_{stage_dir.name}"
                        cdm_dst.rename(cdm_bak)
                    try:
                        (stage_dir / "cdm").rename(cdm_dst)
                        if oracle:
                            if orc_dst.exists():
                                orc_bak = target_dir / f".oracle_bak_{stage_dir.name}"
                                orc_dst.rename(orc_bak)
                            (stage_dir / "oracle").rename(orc_dst)
                        elif (orc_dst / "oracle_metadata.parquet").is_file():
                            orc_bak = target_dir / f".oracle_bak_{stage_dir.name}"
                            orc_dst.rename(orc_bak)
                    except BaseException:
                        # Roll back both oracle/ and cdm/ cleanly on any failure or interrupt
                        if orc_bak is not None and orc_bak.exists():
                            if orc_dst.exists():
                                shutil.rmtree(orc_dst, ignore_errors=True)
                            orc_bak.rename(orc_dst)
                        elif oracle and orc_dst.exists():
                            shutil.rmtree(orc_dst, ignore_errors=True)
                        if cdm_bak is not None and cdm_bak.exists():
                            if cdm_dst.exists():
                                shutil.rmtree(cdm_dst, ignore_errors=True)
                            cdm_bak.rename(cdm_dst)
                        elif cdm_dst.exists():
                            shutil.rmtree(cdm_dst, ignore_errors=True)
                        raise
                    if cdm_bak is not None and cdm_bak.exists():
                        shutil.rmtree(cdm_bak)
                    if orc_bak is not None and orc_bak.exists():
                        shutil.rmtree(orc_bak)
                    shutil.rmtree(stage_dir, ignore_errors=True)
            except Exception:
                if stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                raise

        oracle_handle = (
            OracleHandle(path=target_dir / "oracle", spec_sha256=digest) if oracle else None
        )
        return SimulationRun(
            simulation=self,
            fingerprint=digest,
            parquet_dir=target_dir,
            row_counts=row_counts,
            oracle=oracle_handle,
            _temp_dir=temp_dir,
        )
