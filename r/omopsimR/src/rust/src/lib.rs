//! In-process `extendr` Rust bindings for `omopsimR`.
//!
//! Calls `_native` (`omopsim-native`) directly inside the R process with zero Python
//! dependencies, zero subprocess spawns, zero temp CSV marshaling, and zero direct
//! stdout/stderr writes (CRAN-compliant).

use std::env;
use std::path::{Path, PathBuf};

use _native::core_vocab::core_vocab_content_sha256;
use _native::network::{generate_network_with_options, NetworkClinicalOptions};
use _native::oracle::{evaluate_marginal_effect, evaluate_risk_batch, true_structural_hr};
use _native::oracle_prep::{
    normalize_outcome_name, prepare_oracle_cohort_from_parquet, read_oracle_metadata,
};
use _native::pipeline::{
    finalize_and_generate, load_spec_from_config_file, run_with_threads, GenerationSummary,
};
use _native::presets::default_simulation_spec;
use _native::spec::{DrugOutcomeEffectSpec, DEFAULT_DGP_VERSION};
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

fn opt_str_to_robj(opt: Option<String>) -> Robj {
    match opt {
        Some(v) => v.into_robj(),
        None => ().into_robj(),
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

fn summary_to_list(s: GenerationSummary) -> List {
    list!(
        out_dir = s.out_dir,
        cdm_version = s.cdm_version,
        dgp_version = s.dgp_version as i32,
        spec_sha256 = s.spec_sha256,
        bio_spec_sha256 = s.bio_spec_sha256,
        persons = s.persons as f64,
        total_clinical_rows = s.total_clinical_rows as f64,
        oracle = s.oracle,
        backend = "extendr"
    )
}

/// Return version, presets, CDM versions, and Tier-0 core vocabulary digest.
#[extendr]
fn rust_info() -> Result<List> {
    Ok(list!(
        version = env!("CARGO_PKG_VERSION"),
        backend = "extendr",
        default_dgp_version = DEFAULT_DGP_VERSION as i32,
        core_vocab_sha256 = core_vocab_content_sha256(),
        presets = vec!["gp", "claims", "ehr", "linked"],
        cdm_versions = vec!["5.4", "5.5"]
    ))
}

fn parse_effects_arg(effects_json: Nullable<String>) -> Result<Vec<DrugOutcomeEffectSpec>> {
    match effects_json {
        Nullable::NotNull(raw) if !raw.trim().is_empty() => {
            serde_json::from_str::<Vec<DrugOutcomeEffectSpec>>(&raw)
                .map_err(|e| to_err(format!("invalid `effects` specification: {e}")))
        }
        _ => Ok(Vec::new()),
    }
}

/// Generate a synthetic OMOP CDM Parquet dataset directly from preset arguments.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_generate_from_preset(
    out_dir: &str,
    n: i32,
    site: &str,
    cdm_version: &str,
    seed_str: &str,
    cal_start: &str,
    cal_end: &str,
    age_dist: &str,
    person_id_offset_str: &str,
    bg_cloud: i32,
    athena_dir: Nullable<String>,
    write_oracle: bool,
    allow_int64_keys: bool,
    threads: Nullable<i32>,
    effects_json: Nullable<String>,
) -> Result<List> {
    if n <= 0 {
        return Err(to_err("`n` must be a positive integer."));
    }
    if bg_cloud < 0 {
        return Err(to_err("`background_cloud` must be a non-negative integer."));
    }
    let seed = seed_str
        .trim()
        .parse::<u64>()
        .map_err(|e| to_err(format!("invalid seed '{seed_str}': {e}")))?;
    let person_id_offset = person_id_offset_str
        .trim()
        .parse::<i64>()
        .map_err(|e| to_err(format!("invalid person_id_offset '{person_id_offset_str}': {e}")))?;
    if person_id_offset < 0 {
        return Err(to_err("`person_id_offset` must be a non-negative integer."));
    }

    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let athena_path = parse_optional_path(athena_dir);
    let effects = parse_effects_arg(effects_json)?;

    let mut spec = default_simulation_spec(
        n as usize,
        site,
        cdm_version,
        DEFAULT_DGP_VERSION,
        seed,
        cal_start,
        cal_end,
        age_dist,
        person_id_offset,
        bg_cloud as usize,
        allow_int64_keys,
    )
    .map_err(to_err)?;
    if !effects.is_empty() {
        spec.clinical.effects = effects;
        spec.validate().map_err(to_err)?;
    }

    let summary = finalize_and_generate(
        spec,
        Path::new(out_dir),
        athena_path,
        write_oracle,
        allow_int64_keys,
        num_threads,
    )
    .map_err(to_err)?;
    Ok(summary_to_list(summary))
}

/// Generate a synthetic OMOP CDM Parquet dataset directly from a canonical JSON spec file.
#[extendr]
fn rust_generate_from_config(
    config_path: &str,
    out_dir: &str,
    write_oracle: bool,
    threads: Nullable<i32>,
) -> Result<List> {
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
    Ok(summary_to_list(summary))
}

/// Generate a multi-site federated synthetic OMOP CDM network directly in-process.
#[allow(clippy::too_many_arguments)]
#[extendr]
fn rust_generate_network(
    root_dir: &str,
    sites: Vec<String>,
    counts: Vec<i32>,
    mode: &str,
    format: &str,
    cdm_version: &str,
    seed_str: &str,
    cal_start: &str,
    cal_end: &str,
    bg_cloud: i32,
    athena_dir: Nullable<String>,
    write_oracle: bool,
    threads: Nullable<i32>,
    effects_json: Nullable<String>,
    negative_control_count: Nullable<i32>,
    misclassification: Nullable<bool>,
    unmeasured_confounding: Nullable<f64>,
) -> Result<List> {
    if bg_cloud < 0 {
        return Err(to_err("`background_cloud` must be a non-negative integer."));
    }
    let nc_count = match negative_control_count {
        Nullable::NotNull(v) if v >= 0 => v as usize,
        Nullable::NotNull(_) => {
            return Err(to_err(
                "`negative_control_count` must be a non-negative integer.",
            ));
        }
        Nullable::Null => 25,
    };
    let misc_enabled = match misclassification {
        Nullable::NotNull(v) => v,
        Nullable::Null => false,
    };
    let uc_override = match unmeasured_confounding {
        Nullable::NotNull(v) if v.is_finite() && v >= 0.0 => Some(v),
        Nullable::NotNull(_) => {
            return Err(to_err(
                "`unmeasured_confounding` must be a finite non-negative number.",
            ));
        }
        Nullable::Null => None,
    };
    let mut counts_usize = Vec::with_capacity(counts.len());
    for (idx, c) in counts.iter().enumerate() {
        if *c <= 0 {
            return Err(to_err(format!("`counts[{}]` must be a positive integer.", idx + 1)));
        }
        counts_usize.push(*c as usize);
    }
    let seed = seed_str
        .trim()
        .parse::<u64>()
        .map_err(|e| to_err(format!("invalid seed '{seed_str}': {e}")))?;

    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let athena_path = parse_optional_path(athena_dir);
    let effects = parse_effects_arg(effects_json)?;

    let summary = generate_network_with_options(
        Path::new(root_dir),
        &sites,
        &counts_usize,
        mode,
        format,
        cdm_version,
        seed,
        cal_start,
        cal_end,
        bg_cloud as usize,
        athena_path.as_deref(),
        write_oracle,
        Some("parquet"),
        num_threads,
        &effects,
        NetworkClinicalOptions {
            negative_control_count: nc_count,
            misclassification: misc_enabled,
            unmeasured_confounding: uc_override,
        },
    )
    .map_err(to_err)?;

    let mut site_names = Vec::with_capacity(summary.sites.len());
    let mut site_vals = Vec::with_capacity(summary.sites.len());
    for s in summary.sites {
        site_names.push(s.site_id.clone());
        let entry = list!(
            site_id = s.site_id,
            archetype = s.archetype,
            dir = s.dir,
            parquet_dir = s.parquet_dir,
            oracle_dir = opt_str_to_robj(s.oracle_dir),
            db_path = opt_str_to_robj(s.db_path),
            cdm_source_name = s.cdm_source_name,
            persons = s.persons as f64,
            total_clinical_rows = s.total_clinical_rows as f64,
            person_id_offset = s.person_id_offset as f64,
            seed = s.seed.to_string(),
            spec_sha256 = s.spec_sha256,
            bio_spec_sha256 = s.bio_spec_sha256
        );
        site_vals.push(entry.into_robj());
    }
    let sites_list = List::from_names_and_values(site_names, site_vals)?;

    Ok(list!(
        root_dir = summary.root_dir,
        manifest_path = summary.manifest_path,
        mode = summary.mode,
        format = summary.format,
        cdm_version = summary.cdm_version,
        dgp_version = summary.dgp_version as i32,
        seed = summary.seed.to_string(),
        sites = sites_list
    ))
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
        return Err(to_err("`person_ids` and `start_days` must have equal length."));
    }
    if person_ids.is_empty() {
        return Ok(list!(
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
    let res = run_with_threads(num_threads, || {
        evaluate_risk_batch(
            &meta.spec,
            &cohort,
            &norm_outcome,
            horizon_days,
            intervention,
            peer_opt.as_deref(),
        )
    })
    .map_err(to_err)?;

    Ok(list!(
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
        return Err(to_err("`person_ids` and `start_days` must have equal length."));
    }
    let pids = parse_person_ids(person_ids).map_err(to_err)?;
    let num_threads = effective_threads(parse_threads_arg(threads)?);
    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(Path::new(oracle_dir), &pids, &start_days, outcome)
            .map_err(to_err)?;
    let m = run_with_threads(num_threads, || {
        evaluate_marginal_effect(
            &meta.spec,
            &cohort,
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
    fn rust_info;
    fn rust_generate_from_preset;
    fn rust_generate_from_config;
    fn rust_generate_network;
    fn rust_evaluate_oracle_risk;
    fn rust_true_hr;
    fn rust_marginal_effect;
}
