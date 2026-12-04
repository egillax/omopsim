//! In-process `extendr` Rust bindings for `omopsimR`.
//!
//! Calls `_native` (`omopsim-native`) directly inside the R process with zero Python
//! dependencies, zero subprocess spawns, zero temp CSV marshaling, and zero direct
//! stdout/stderr writes (CRAN-compliant).

use std::env;
use std::path::{Path, PathBuf};

use _native::oracle::{evaluate_marginal_effect, evaluate_risk_batch, true_structural_hr};
use _native::oracle_prep::{
    normalize_outcome_name, prepare_oracle_cohort_from_parquet, read_oracle_metadata,
};
use _native::pipeline::{
    engine_info_json, finalize_and_generate, load_spec_from_config_file, run_with_threads,
};
use _native::presets::default_simulation_spec;
use extendr_api::prelude::*;
use extendr_api::Result;

fn to_err(msg: impl Into<String>) -> Error {
    Error::Other(msg.into())
}

fn parse_threads_arg(threads: Nullable<i32>) -> Result<Option<usize>> {
    match threads {
        Nullable::NotNull(t) => {
            if t <= 0 {
                return Err(to_err("`threads` must be a positive integer."));
            }
            Ok(Some(t as usize))
        }
        Nullable::Null => Ok(None),
    }
}

/// Resolve effective Rayon thread count, honoring R's CRAN check core cap
/// (`_R_CHECK_LIMIT_CORES_`) and `RAYON_NUM_THREADS` whenever `threads` is unset.
fn effective_threads(explicit: Option<usize>) -> Option<usize> {
    let cran_cap = env::var("_R_CHECK_LIMIT_CORES_")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .is_some_and(|v| !v.is_empty() && v != "false" && v != "0");

    if let Some(t) = explicit {
        return Some(if cran_cap { t.min(2) } else { t });
    }
    if let Ok(raw) = env::var("RAYON_NUM_THREADS") {
        if let Ok(t) = raw.trim().parse::<usize>() {
            if t >= 1 {
                return Some(if cran_cap { t.min(2) } else { t });
            }
        }
    }
    if cran_cap {
        Some(2)
    } else {
        None
    }
}

fn parse_optional_path(p: Nullable<String>) -> Option<PathBuf> {
    match p {
        Nullable::NotNull(s) if !s.is_empty() => Some(PathBuf::from(s)),
        _ => None,
    }
}

fn parse_person_ids(person_ids: Vec<String>) -> std::result::Result<Vec<i64>, String> {
    let mut out = Vec::with_capacity(person_ids.len());
    for (idx, s) in person_ids.iter().enumerate() {
        let v = s
            .trim()
            .parse::<i64>()
            .map_err(|e| format!("invalid person_id at index {}: '{s}' ({e})", idx + 1))?;
        out.push(v);
    }
    Ok(out)
}

/// Return version, presets, CDM versions, and Tier-0 core vocabulary digest as JSON.
#[extendr]
fn rust_info_json() -> Result<String> {
    Ok(engine_info_json("extendr"))
}

/// Generate a synthetic OMOP CDM Parquet dataset directly from preset arguments.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_generate_from_preset(
    out_dir: &str,
    n_str: &str,
    site: &str,
    cdm_version: &str,
    dgp_version_str: &str,
    seed_str: &str,
    cal_start: &str,
    cal_end: &str,
    age_dist: &str,
    person_id_offset_str: &str,
    bg_cloud_str: &str,
    athena_dir: Nullable<String>,
    write_oracle: bool,
    allow_int64_keys: bool,
    threads: Nullable<i32>,
) -> Result<String> {
    let n = n_str
        .trim()
        .parse::<usize>()
        .map_err(|e| to_err(format!("invalid n '{n_str}': {e}")))?;
    let dgp_version = dgp_version_str
        .trim()
        .parse::<u32>()
        .map_err(|e| to_err(format!("invalid dgp_version '{dgp_version_str}': {e}")))?;
    let seed = seed_str
        .trim()
        .parse::<u64>()
        .map_err(|e| to_err(format!("invalid seed '{seed_str}': {e}")))?;
    let person_id_offset = person_id_offset_str
        .trim()
        .parse::<i64>()
        .map_err(|e| to_err(format!("invalid person_id_offset '{person_id_offset_str}': {e}")))?;
    let bg_cloud = bg_cloud_str
        .trim()
        .parse::<usize>()
        .map_err(|e| to_err(format!("invalid background_cloud '{bg_cloud_str}': {e}")))?;

    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let athena_path = parse_optional_path(athena_dir);

    let spec = default_simulation_spec(
        n,
        site,
        cdm_version,
        dgp_version,
        seed,
        cal_start,
        cal_end,
        age_dist,
        person_id_offset,
        bg_cloud,
        allow_int64_keys,
    )
    .map_err(to_err)?;

    let summary = finalize_and_generate(
        spec,
        Path::new(out_dir),
        athena_path,
        write_oracle,
        allow_int64_keys,
        num_threads,
    )
    .map_err(to_err)?;
    summary.to_json_string(Some("extendr")).map_err(to_err)
}

/// Generate a synthetic OMOP CDM Parquet dataset directly from a canonical JSON spec file.
#[extendr]
fn rust_generate_from_config(
    config_path: &str,
    out_dir: &str,
    write_oracle: bool,
    threads: Nullable<i32>,
) -> Result<String> {
    let spec = load_spec_from_config_file(Path::new(config_path)).map_err(to_err)?;
    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let summary = finalize_and_generate(
        spec,
        Path::new(out_dir),
        None,
        write_oracle,
        false,
        num_threads,
    )
    .map_err(to_err)?;
    summary.to_json_string(Some("extendr")).map_err(to_err)
}

/// Evaluate forward-conditioned Rao-Blackwellized Oracle risk in-process (zero CSV I/O).
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_evaluate_oracle_risk(
    oracle_dir: &str,
    person_ids: Vec<String>,
    start_days: Vec<i32>,
    outcome: &str,
    horizon_days: f64,
    intervention: &str,
    peer_intervention: Nullable<String>,
    threads: Nullable<i32>,
) -> Result<List> {
    if person_ids.len() != start_days.len() {
        return Err(to_err(
            "`person_ids` and `start_days` must have equal length.",
        ));
    }
    if person_ids.is_empty() {
        return Ok(list!(
            person_id = Vec::<String>::new(),
            start_day = Vec::<i32>::new(),
            true_risk = Vec::<f64>::new(),
            true_risk_se = Vec::<f64>::new(),
            true_survival = Vec::<f64>::new(),
            true_competing_death_risk = Vec::<f64>::new(),
            true_annual_hazard = Vec::<f64>::new()
        ));
    }

    let pids = parse_person_ids(person_ids).map_err(to_err)?;
    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let peer_opt = match peer_intervention {
        Nullable::NotNull(s) if !s.is_empty() => Some(s),
        _ => None,
    };

    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(Path::new(oracle_dir), &pids, &start_days, outcome)
            .map_err(to_err)?;
    let view = cohort.as_view();
    let res = run_with_threads(num_threads, || {
        evaluate_risk_batch(
            &meta.spec,
            &view,
            &norm_outcome,
            horizon_days,
            intervention,
            peer_opt.as_deref(),
        )
    })
    .map_err(to_err)?;

    let pid_strings: Vec<String> = pids.iter().map(|p| p.to_string()).collect();
    Ok(list!(
        person_id = pid_strings,
        start_day = start_days,
        true_risk = res.true_risk,
        true_risk_se = res.true_risk_se,
        true_survival = res.true_survival,
        true_competing_death_risk = res.true_competing_death_risk,
        true_annual_hazard = res.true_annual_hazard
    ))
}

/// Evaluate exact closed-form structural hazard ratio `true_hr` directly from `oracle/`.
#[extendr]
fn rust_true_hr(oracle_dir: &str, outcome: &str, treat_1: &str, treat_0: &str) -> Result<f64> {
    let meta = read_oracle_metadata(Path::new(oracle_dir)).map_err(to_err)?;
    let (norm_outcome, _, _) = normalize_outcome_name(outcome, &meta);
    true_structural_hr(&meta.spec, &norm_outcome, treat_1, treat_0).map_err(to_err)
}

/// Evaluate cohort marginal causal effect (RD, RR, RMST, marginal Cox HR) in-process.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_marginal_effect(
    oracle_dir: &str,
    person_ids: Vec<String>,
    start_days: Vec<i32>,
    outcome: &str,
    treat_1: &str,
    treat_0: &str,
    horizon_days: f64,
    threads: Nullable<i32>,
) -> Result<List> {
    if person_ids.len() != start_days.len() {
        return Err(to_err(
            "`person_ids` and `start_days` must have equal length.",
        ));
    }
    let pids = parse_person_ids(person_ids).map_err(to_err)?;
    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(Path::new(oracle_dir), &pids, &start_days, outcome)
            .map_err(to_err)?;
    let view = cohort.as_view();
    let m = run_with_threads(num_threads, || {
        evaluate_marginal_effect(
            &meta.spec,
            &view,
            &norm_outcome,
            treat_1,
            treat_0,
            horizon_days,
        )
    })
    .map_err(to_err)?;

    Ok(list!(
        outcome = norm_outcome,
        treat_1 = treat_1,
        treat_0 = treat_0,
        n_alive_at_index = m.n_alive_at_index as f64,
        horizon_days = m.horizon_days,
        mean_risk_treated = m.mean_risk_treated,
        mean_risk_comparator = m.mean_risk_comparator,
        marginal_rd = m.marginal_rd,
        marginal_rr = m.marginal_rr,
        marginal_log_rr = m.marginal_log_rr,
        rmst_treated = m.rmst_treated,
        rmst_comparator = m.rmst_comparator,
        rmst_diff = m.rmst_diff,
        pseudo_true_marginal_cox_hr = m.pseudo_true_marginal_cox_hr,
        pseudo_true_marginal_log_hr = m.pseudo_true_marginal_log_hr
    ))
}

extendr_module! {
    mod omopsim_r;
    fn rust_info_json;
    fn rust_generate_from_preset;
    fn rust_generate_from_config;
    fn rust_evaluate_oracle_risk;
    fn rust_true_hr;
    fn rust_marginal_effect;
}
