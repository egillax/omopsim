"""Type stubs for the compiled Rust extension module ``omopsim._native``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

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
    vocab_dir: str | None = None,
    oracle: bool = True,
    num_threads: int | None = None,
) -> dict[str, int]: ...
def oracle_evaluate_risk(
    spec_json: str,
    outcome: str,
    horizon_days: float,
    intervention: str,
    birth_days: NDArray[np.int32],
    index_days: NDArray[np.int32],
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
    u3: NDArray[np.float64],
    u4: NDArray[np.float64],
    u5: NDArray[np.float64],
    u_unobs: NDArray[np.float64],
    care_seeking: NDArray[np.float64],
    has_ulcer: NDArray[np.uint8],
    has_afib: NDArray[np.uint8],
    has_htn: NDArray[np.uint8],
    has_cad: NDArray[np.uint8],
    nsaid_arm: NDArray[np.int32],
    anticoag_arm: NDArray[np.int32],
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def oracle_structural_hr(
    spec_json: str,
    outcome: str,
    treat_1: str,
    treat_0: str,
) -> float: ...
