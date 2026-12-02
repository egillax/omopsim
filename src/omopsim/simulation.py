"""Top-level declarative ``Simulation`` and ``SimulationRun`` orchestration."""

from __future__ import annotations

import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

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


@dataclass(slots=True)
class SimulationRun:
    """Materialized result of an ``omopsim`` simulation run backed by streaming Parquet."""

    simulation: Simulation
    fingerprint: str
    parquet_dir: Path
    row_counts: dict[str, int]
    oracle: OracleHandle | None = None
    _temp_dir: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    def to_parquet(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Export the complete ``cdm/`` (and optional ``oracle/``) Parquet directory."""
        dst = Path(path).resolve()
        src = self.parquet_dir.resolve()
        if dst == src:
            return dst
        if dst.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Destination {dst} already exists; pass overwrite=True to replace it."
                )
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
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
    ) -> dict[str, int]:
        """Bulk-load the generated OMOP CDM v5.4 (and optional oracle) into PostgreSQL via ADBC."""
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
        )

    def close(self) -> None:
        """Clean up any managed temporary Parquet staging directory."""
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


@dataclass(frozen=True, slots=True)
class Simulation:
    """Declarative two-layer OMOP CDM v5.4 simulation specification.

    Attributes:
        population: Target demographics and study calendar window.
        clinical: Unified Layer-1 general-population clinical biology model.
        site: Layer-2 healthcare-system observation lens (``gp``, ``claims``, ``ehr``, ``linked``).
        vocab: Vocabulary tier (defaults to zero-download ``Vocab.core()``).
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
        if self.seed < 0 or self.seed >= (1 << 64):
            raise SpecificationError(f"Simulation.seed must be a u64 integer, got {self.seed}")
        if self.chunk_size < 1:
            raise SpecificationError(f"Simulation.chunk_size must be >= 1, got {self.chunk_size}")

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
        num_threads: int | None = None,
    ) -> SimulationRun:
        """Run the Rust chunk-parallel DGP and stream OMOP CDM v5.4 Parquet tables.

        Args:
            out_dir: Optional destination directory for ``cdm/`` (and ``oracle/``). When
                omitted, streams into a managed temporary directory.
            oracle: Whether to emit isolated ``oracle/`` latent ground-truth tables.
            num_threads: Optional explicit Rayon thread count (output is bit-for-bit
                identical across all thread counts).

        Returns:
            ``SimulationRun`` handle for exporting to Parquet or DuckDB.
        """
        spec_json = self.to_spec_json()
        digest = spec_sha256(spec_json)
        vocab_dir = self._resolve_vocab_dir()

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="omopsim_")
            target_dir = Path(temp_dir.name)
        else:
            target_dir = Path(out_dir)
            target_dir.mkdir(parents=True, exist_ok=True)

        native_vocab_dir = None if self.vocab.tier == "core" else str(vocab_dir)
        row_counts = _native.generate_parquet(
            spec_json,
            digest,
            str(target_dir),
            vocab_dir=native_vocab_dir,
            oracle=oracle,
            num_threads=num_threads,
        )
        copy_vocab_to_cdm(vocab_dir, target_dir / "cdm", cdm_version=self.cdm_version)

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
