"""Typed Layer-0 bridge to the compiled Rust extension ``omopsim._native``."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from omopsim import _native as _native_mod

    _NativeModule = type(_native_mod)
else:
    _NativeModule = Any


def native() -> Any:  # noqa: ANN401
    """Return the compiled ``omopsim._native`` extension module."""
    return importlib.import_module("omopsim._native")


def native_version() -> str:
    """Return the compiled Rust crate version string."""
    return cast(str, native().native_version())


def validate_spec_json(spec_json: str) -> str:
    """Parse and validate a canonical ``SimulationSpec`` JSON payload in Rust."""
    return cast(str, native().validate_spec_json(spec_json))


def canonical_spec_and_sha256(spec_json: str) -> tuple[str, str]:
    """Validate and return ``(canonical_json, sha256_hex)`` computed in Rust."""
    return cast(tuple[str, str], native().canonical_spec_and_sha256(spec_json))


def compute_bio_spec_sha256(spec_json: str, vocab_dir: str | None = None) -> str:
    """Compute the Layer-1 biological-only SHA-256 digest in Rust."""
    return cast(str, native().compute_bio_spec_sha256(spec_json, vocab_dir))


def site_preset_json(name: str, cdm_source_name: str | None = None) -> str:
    """Return the canonical JSON for a built-in Rust ``SiteProfileSpec`` preset."""
    return cast(str, native().site_preset_json(name, cdm_source_name))


def core_vocab_sha256() -> str:
    """Return the content SHA-256 digest across all bundled Tier-0 core vocabulary Parquets."""
    return cast(str, native().core_vocab_sha256())


def athena_vocab_sha256(vocab_dir: str) -> str:
    """Return the content SHA-256 digest for a compiled Tier-1 Athena Parquet directory."""
    return cast(str, native().athena_vocab_sha256(vocab_dir))


def write_core_vocab_parquet(cdm_dir: str, *, is_v55: bool) -> None:
    """Write embedded Tier-0 vocabulary Parquet tables from Rust directly into ``cdm_dir``."""
    native().write_core_vocab_parquet(cdm_dir, is_v55)


def generate_parquet(
    spec_json: str,
    spec_sha256: str,
    out_dir: str,
    *,
    vocab_dir: str | None = None,
    oracle: bool = True,
    num_threads: int | None = None,
) -> dict[str, int]:
    """Run the chunk-parallel Rust simulator and stream Parquet files to ``out_dir``."""
    return cast(
        dict[str, int],
        native().generate_parquet(
            spec_json,
            spec_sha256,
            out_dir,
            vocab_dir=vocab_dir,
            oracle=oracle,
            num_threads=num_threads,
        ),
    )
