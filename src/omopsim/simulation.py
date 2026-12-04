"""Top-level declarative ``Simulation`` and ``SimulationRun`` orchestration."""

from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import duckdb

from omopsim._errors import SpecificationError, VocabularyError
from omopsim._spec import (
    DEFAULT_DGP_VERSION,
    SPEC_SCHEMA_VERSION,
    DgpVersion,
    canonical_spec_json,
    read_config_file,
    require_bool,
    validate_dgp_version,
    validate_u64_seed,
    write_config_file,
)
from omopsim._spec import native as _native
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
        init_achilles_tables: bool = False,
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
            init_achilles_tables=init_achilles_tables,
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
        dgp_version: DGP reproducibility version (only ``3`` is supported).
        seed: Master deterministic 64-bit RNG seed.
        chunk_size: Persons per deterministic Rayon worker chunk.
        allow_int64_keys: If ``False`` (default), enforce ``int32``-safe sequential primary keys
            and ``person_id`` values (``<= 2^31 - 1``) for R/HADES Andromeda compatibility.
    """

    population: Population = field(default_factory=Population)
    clinical: ClinicalModel = field(default_factory=ClinicalModel.general_population)
    site: SiteProfile = field(default_factory=lambda: SiteProfile.preset("gp"))
    vocab: Vocab = field(default_factory=Vocab.core)
    cdm_version: CdmVersion = "5.4"
    dgp_version: DgpVersion = DEFAULT_DGP_VERSION
    seed: int = 42
    chunk_size: int = 8_192
    allow_int64_keys: bool = False

    def __post_init__(self) -> None:
        if self.cdm_version not in ("5.4", "5.5"):
            raise SpecificationError(
                f"Simulation.cdm_version must be '5.4' or '5.5', got {self.cdm_version!r}"
            )
        validate_dgp_version(self.dgp_version, "Simulation.dgp_version")
        validate_u64_seed(self.seed, "Simulation.seed")
        if (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
            or self.chunk_size < 1
            or self.chunk_size > _MAX_CHUNK_SIZE
        ):
            raise SpecificationError(
                f"Simulation.chunk_size must be in 1..={_MAX_CHUNK_SIZE}, got {self.chunk_size!r}"
            )
        require_bool(self.allow_int64_keys, "Simulation.allow_int64_keys")
        if not self.allow_int64_keys and self.population.person_id_offset + self.population.n > (
            (1 << 31) - 1
        ):
            raise SpecificationError(
                f"person_id_offset ({self.population.person_id_offset}) + n ({self.population.n}) "
                "exceeds int32 limit (2147483647); set allow_int64_keys=True to opt into 64-bit IDs"
            )
        if (
            abs(self.clinical.baseline_hazard_multiplier - 1.0) > 1e-12
            and abs(self.site.baseline_hazard_multiplier - 1.0) > 1e-12
            and abs(self.clinical.baseline_hazard_multiplier - self.site.baseline_hazard_multiplier)
            > 1e-12
        ):
            raise SpecificationError(
                f"Conflicting baseline_hazard_multiplier on clinical "
                f"({self.clinical.baseline_hazard_multiplier}) and deprecated site "
                f"({self.site.baseline_hazard_multiplier})"
            )

    def to_spec_dict(self) -> dict[str, Any]:
        """Serialize the complete simulation into the canonical Rust spec dictionary."""
        return {
            "schema_version": SPEC_SCHEMA_VERSION,
            "dgp_version": self.dgp_version,
            "cdm_version": self.cdm_version,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "allow_int64_keys": self.allow_int64_keys,
            "population": self.population.to_spec_dict(),
            "clinical": self.clinical.to_spec_dict(),
            "site": self.site.to_spec_dict(),
            "vocab": self.vocab.to_spec_dict(),
        }

    def to_spec_json(self) -> str:
        """Serialize and validate the canonical JSON specification through Rust."""
        raw = canonical_spec_json(self.to_spec_dict())
        try:
            canon, _ = _native.canonical_spec_and_sha256(raw)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc
        return canon

    def fingerprint(self) -> str:
        """Return the deterministic SHA-256 hex digest of this simulation spec."""
        raw = canonical_spec_json(self.to_spec_dict())
        try:
            _, digest = _native.canonical_spec_and_sha256(raw)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc
        return digest

    def bio_spec_sha256(self) -> str:
        """Return the Layer-1 biological-only SHA-256 digest (invariant to site lens & offset)."""
        spec_json = self.to_spec_json()
        vocab_dir = None if self.vocab.tier == "core" else str(self._resolve_vocab_dir())
        try:
            return _native.compute_bio_spec_sha256(spec_json, vocab_dir)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

    def to_config_dict(self) -> dict[str, Any]:
        """Return a validated, JSON/TOML-serializable study configuration dictionary."""
        return dict(json.loads(self.to_spec_json()))

    def to_config(self, path: str | Path) -> Path:
        """Write this simulation configuration to a shareable ``.json`` or ``.toml`` file."""
        return write_config_file(path, self.to_config_dict())

    @classmethod
    def from_config(cls, source: str | Path | dict[str, Any]) -> Simulation:
        """Load and validate a ``Simulation`` from a ``.json`` / ``.toml`` file or dictionary."""
        data = read_config_file(source, kind="Simulation")

        if "schema_version" in data:
            sv = data["schema_version"]
            if isinstance(sv, bool) or not isinstance(sv, int) or sv != SPEC_SCHEMA_VERSION:
                raise SpecificationError(
                    f"Unsupported schema_version {sv!r} (expected {SPEC_SCHEMA_VERSION})"
                )
        raw_pop = data.get("population")
        if raw_pop is None:
            raw_pop = {}
        if not isinstance(raw_pop, dict):
            raise SpecificationError("config 'population' must be a mapping")
        pop = Population.from_spec_dict(raw_pop)

        raw_clin = data.get("clinical")
        if raw_clin is None:
            raw_clin = {}
        if not isinstance(raw_clin, dict):
            raise SpecificationError("config 'clinical' must be a mapping")
        clin = ClinicalModel.from_spec_dict(raw_clin)
        raw_site = data.get("site")
        if raw_site is None:
            site = SiteProfile.preset("gp")
        elif isinstance(raw_site, str):
            site = SiteProfile.preset(raw_site)  # type: ignore[arg-type]
        elif isinstance(raw_site, dict):
            site = SiteProfile.from_spec_dict(raw_site)
        else:
            raise SpecificationError("config 'site' must be a preset string or mapping")
        raw_vocab = data.get("vocab")
        if raw_vocab is None:
            vocab = Vocab.core()
        elif isinstance(raw_vocab, dict):
            vocab = Vocab.from_spec_dict(raw_vocab)
        else:
            raise SpecificationError("config 'vocab' must be a mapping")

        raw_dgp = validate_dgp_version(
            data.get("dgp_version", DEFAULT_DGP_VERSION), "Simulation.dgp_version"
        )
        raw_allow_i64 = require_bool(
            data.get("allow_int64_keys", False), "config 'allow_int64_keys'"
        )
        return cls(
            population=pop,
            clinical=clin,
            site=site,
            vocab=vocab,
            cdm_version=data.get("cdm_version", "5.4"),
            dgp_version=raw_dgp,
            seed=data.get("seed", 42),
            chunk_size=data.get("chunk_size", 8_192),
            allow_int64_keys=raw_allow_i64,
        )

    def _resolve_vocab_dir(self) -> Path:
        if self.vocab.tier == "core":
            return core_vocab_dir()
        if self.vocab.path is None or not self.vocab.path.is_dir():
            raise VocabularyError(
                f"Vocabulary directory for tier={self.vocab.tier!r} does not exist: "
                f"{self.vocab.path}"
            )
        return self.vocab.path

    def _run_native_into(
        self,
        target_dir: Path,
        *,
        spec_json: str,
        digest: str,
        vocab_dir: Path,
        native_vocab_dir: str | None,
        oracle: bool,
        num_threads: int | None,
    ) -> dict[str, int]:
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
        if self.vocab.tier == "core":
            _native.write_core_vocab_parquet(
                str(target_dir / "cdm"), is_v55=(self.cdm_version == "5.5")
            )
        else:
            copy_vocab_to_cdm(
                vocab_dir,
                target_dir / "cdm",
                cdm_version=self.cdm_version,
                allow_hardlink=True,
            )
        return row_counts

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

        vocab_dir = self._resolve_vocab_dir()
        native_vocab_dir = None if self.vocab.tier == "core" else str(vocab_dir)
        raw_spec = canonical_spec_json(self.to_spec_dict())
        try:
            spec_json, digest = _native.canonical_spec_and_sha256(raw_spec)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="omopsim_")
            target_dir = Path(temp_dir.name)
            try:
                row_counts = self._run_native_into(
                    target_dir,
                    spec_json=spec_json,
                    digest=digest,
                    vocab_dir=vocab_dir,
                    native_vocab_dir=native_vocab_dir,
                    oracle=oracle,
                    num_threads=num_threads,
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
                row_counts = self._run_native_into(
                    stage_dir,
                    spec_json=spec_json,
                    digest=digest,
                    vocab_dir=vocab_dir,
                    native_vocab_dir=native_vocab_dir,
                    oracle=oracle,
                    num_threads=num_threads,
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
