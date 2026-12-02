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
