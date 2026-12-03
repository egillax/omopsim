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
def oracle_evaluate_risk(
    spec_json: str,
    outcome: str,
    horizon_days: float,
    intervention: str,
    person_ids: NDArray[np.int64],
    birth_days: NDArray[np.int32],
    index_days: NDArray[np.int32],
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
    u3: NDArray[np.float64],
    u4: NDArray[np.float64],
    u5: NDArray[np.float64],
    u_unobs: NDArray[np.float64],
    deprivation: NDArray[np.float64],
    care_seeking: NDArray[np.float64],
    adherence_pdc: NDArray[np.float64],
    provider_iv_nsaid: NDArray[np.float64],
    provider_iv_anticoag: NDArray[np.float64],
    state_flags: NDArray[np.uint32],
    nsaid_arm: NDArray[np.int32],
    anticoag_arm: NDArray[np.int32],
    last_gi_days: NDArray[np.int32],
    last_ami_days: NDArray[np.int32],
    last_stroke_days: NDArray[np.int32],
    last_sepsis_days: NDArray[np.int32],
    last_covid_days: NDArray[np.int32],
    last_flu_days: NDArray[np.int32],
    last_pneum_days: NDArray[np.int32],
    prior_counts: NDArray[np.uint32],
    hawkes_trigger_sum: NDArray[np.float64],
    peer_intervention: str | None = None,
) -> tuple[
    NDArray[np.float64],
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
