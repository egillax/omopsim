"""Type stubs for the compiled Rust extension module ``omopsim._native``."""

from __future__ import annotations

def native_version() -> str: ...
def rng_smoke_sample(
    seed: int,
    n_persons: int,
    stream: str = "bio",
    num_threads: int | None = None,
) -> list[float]: ...
def validate_spec_json(spec_json: str) -> str: ...
def generate_parquet(
    spec_json: str,
    spec_sha256: str,
    out_dir: str,
    oracle: bool = True,
    num_threads: int | None = None,
) -> dict[str, int]: ...
