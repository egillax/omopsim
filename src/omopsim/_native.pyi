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
def derive_site_seed(master_seed: int, site_id: str) -> int: ...
def canonical_spec_and_sha256(spec_json: str) -> tuple[str, str]: ...
def compute_bio_spec_sha256(spec_json: str, vocab_dir: str | None = None) -> str: ...
def site_preset_json(name: str, cdm_source_name: str | None = None) -> str: ...
def core_vocab_sha256() -> str: ...
def athena_vocab_sha256(vocab_dir: str) -> str: ...
def write_core_vocab_parquet(cdm_dir: str, is_v55: bool = False) -> None: ...
def generate_parquet(
    spec_json: str,
    spec_sha256: str,
    out_dir: str,
    vocab_dir: str | None = None,
    oracle: bool = True,
    num_threads: int | None = None,
) -> dict[str, int]: ...
def oracle_structural_hr_from_parquet(
    oracle_dir: str,
    outcome: str,
    treat_1: str,
    treat_0: str,
) -> float: ...
def oracle_evaluate_from_parquet(
    oracle_dir: str,
    outcome: str,
    horizon_days: float,
    intervention: str,
    person_ids: NDArray[np.int64],
    index_days: NDArray[np.int32],
    peer_intervention: str | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]: ...
def oracle_conditional_hr_from_parquet(
    oracle_dir: str,
    outcome: str,
    treat_1: str,
    treat_0: str,
    at_days: float,
    person_ids: NDArray[np.int64],
    index_days: NDArray[np.int32],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
def oracle_marginal_effect_from_parquet(
    oracle_dir: str,
    outcome: str,
    treat_1: str,
    treat_0: str,
    horizon_days: float,
    person_ids: NDArray[np.int64],
    index_days: NDArray[np.int32],
) -> dict[str, float]: ...
