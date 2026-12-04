//! In-process `extendr` Rust bindings for `omopsimR`.
//!
//! Calls `_native` (`omopsim-native`) directly inside the R process with zero Python
//! dependencies, zero subprocess spawns, zero temp CSV marshaling, and zero direct
//! stdout/stderr writes (CRAN-compliant).

use std::fs;
use std::path::{Path, PathBuf};

use _native::biology::BG_COND_MAX_COUNT;
use _native::core_vocab::{
    athena_dir_content_sha256, core_vocab_content_sha256, is_legacy_core_vocab_sha256,
    write_embedded_core_vocab, V54_CORE_VOCAB_FILES, V55_EXTRA_CORE_VOCAB_FILES,
};
use _native::oracle::{evaluate_marginal_effect, evaluate_risk_batch, true_structural_hr};
use _native::oracle_prep::{
    normalize_outcome_name, prepare_oracle_cohort_from_parquet, read_oracle_metadata,
};
use _native::presets::{
    bio_spec_sha256, default_simulation_spec, spec_canonical_json_and_sha256,
};
use _native::spec::{SimulationSpec, DEFAULT_DGP_VERSION};
use _native::vocab_index::VocabIndex;
use _native::writer::generate_to_parquet;
use extendr_api::prelude::*;
use extendr_api::Result;

fn to_err(msg: impl Into<String>) -> Error {
    Error::Other(msg.into())
}

fn copy_or_link_athena_vocab(vocab_dir: &Path, cdm_dir: &Path, is_v55: bool) -> std::result::Result<(), String> {
    fs::create_dir_all(cdm_dir)
        .map_err(|e| format!("failed to create {}: {e}", cdm_dir.display()))?;
    let mut names: Vec<&str> = V54_CORE_VOCAB_FILES.iter().map(|(n, _)| *n).collect();
    if is_v55 {
        names.extend(V55_EXTRA_CORE_VOCAB_FILES.iter().map(|(n, _)| *n));
    }
    for name in names {
        let src = vocab_dir.join(name);
        if !src.is_file() {
            if is_v55 && V55_EXTRA_CORE_VOCAB_FILES.iter().any(|(n, _)| *n == name) {
                if let Some((_, bytes)) =
                    V55_EXTRA_CORE_VOCAB_FILES.iter().find(|(n, _)| *n == name)
                {
                    let dst = cdm_dir.join(name);
                    if dst.symlink_metadata().is_ok() {
                        fs::remove_file(&dst)
                            .map_err(|e| format!("failed to replace fallback {name}: {e}"))?;
                    }
                    fs::write(&dst, bytes)
                        .map_err(|e| format!("failed to write fallback {name}: {e}"))?;
                    continue;
                }
            }
            return Err(format!("missing Athena vocabulary file: {}", src.display()));
        }
        let dst = cdm_dir.join(name);
        if dst.symlink_metadata().is_ok() {
            fs::remove_file(&dst)
                .map_err(|e| format!("failed to replace {}: {e}", dst.display()))?;
        }
        if fs::hard_link(&src, &dst).is_err() {
            fs::copy(&src, &dst)
                .map_err(|e| format!("failed to copy {} -> {}: {e}", src.display(), dst.display()))?;
        }
    }
    if !is_v55 {
        for (name, _) in V55_EXTRA_CORE_VOCAB_FILES {
            let stale = cdm_dir.join(name);
            if stale.symlink_metadata().is_ok() {
                fs::remove_file(&stale)
                    .map_err(|e| format!("failed to remove stale v5.5 vocab {name}: {e}"))?;
            }
        }
    }
    Ok(())
}

fn finalize_and_generate(
    mut spec: SimulationSpec,
    out_dir: &str,
    mut athena_dir: Option<PathBuf>,
    write_oracle: bool,
    allow_int64_keys: bool,
    num_threads: Option<usize>,
) -> std::result::Result<String, String> {
    if allow_int64_keys {
        spec.allow_int64_keys = true;
    }
    let out = PathBuf::from(out_dir);

    if let Some(ref adir) = athena_dir {
        spec.vocab.tier = "athena".to_string();
        spec.vocab.path = Some(adir.to_string_lossy().into_owned());
        spec.vocab.content_sha256 = Some(athena_dir_content_sha256(adir)?);
    } else if spec.vocab.tier == "athena" {
        let adir = PathBuf::from(
            spec.vocab
                .path
                .as_deref()
                .ok_or_else(|| "vocab.tier='athena' requires vocab.path".to_string())?,
        );
        let computed = athena_dir_content_sha256(&adir)?;
        if let Some(ref expected) = spec.vocab.content_sha256 {
            if expected != &computed {
                return Err(format!(
                    "vocab.content_sha256 mismatch for {}: config specifies '{expected}', computed '{computed}'",
                    adir.display()
                ));
            }
        } else {
            spec.vocab.content_sha256 = Some(computed);
        }
        athena_dir = Some(adir);
    } else {
        let computed = core_vocab_content_sha256();
        if let Some(ref expected) = spec.vocab.content_sha256 {
            if expected != &computed {
                if is_legacy_core_vocab_sha256(expected) {
                    spec.vocab.content_sha256 = Some(computed);
                } else {
                    return Err(format!(
                        "vocab.content_sha256 mismatch for Tier-0 core vocab: config specifies '{expected}', computed '{computed}'"
                    ));
                }
            }
        } else {
            spec.vocab.content_sha256 = Some(computed);
        }
    }
    spec.validate()?;

    let (spec_json, digest) = spec_canonical_json_and_sha256(&spec)?;
    let vocab_ref = athena_dir.as_deref();
    let v_idx = VocabIndex::load_optional(vocab_ref)?;
    let eff_bg = v_idx.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
    let nc_pool = v_idx.resolve_negative_control_pool(&spec);
    let bio_digest = bio_spec_sha256(&spec, eff_bg, &nc_pool)?;

    let stats = generate_to_parquet(
        &spec,
        &spec_json,
        &digest,
        &out,
        vocab_ref,
        write_oracle,
        num_threads,
    )?;

    let cdm_dir = out.join("cdm");
    if let Some(vdir) = vocab_ref {
        copy_or_link_athena_vocab(vdir, &cdm_dir, spec.is_cdm_v55())?;
    } else {
        write_embedded_core_vocab(&cdm_dir, spec.is_cdm_v55())?;
    }

    let total_rows = stats.persons
        + stats.observation_periods
        + stats.visits
        + stats.visit_details
        + stats.conditions
        + stats.condition_eras
        + stats.drugs
        + stats.drug_eras
        + stats.measurements
        + stats.observations
        + stats.procedures
        + stats.deaths
        + stats.payer_plan_periods;

    Ok(serde_json::json!({
        "out_dir": out.to_string_lossy(),
        "cdm_version": spec.cdm_version,
        "dgp_version": spec.dgp_version,
        "spec_sha256": digest,
        "bio_spec_sha256": bio_digest,
        "persons": stats.persons,
        "total_clinical_rows": total_rows,
        "oracle": write_oracle,
        "backend": "extendr",
    })
    .to_string())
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

/// Return active native Rust backend identifier (`"extendr"`).
#[extendr]
fn rust_backend() -> &'static str {
    "extendr"
}

/// Return version, presets, and Tier-0 core vocabulary digest as JSON.
#[extendr]
fn rust_info_json() -> Result<String> {
    Ok(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "default_dgp_version": DEFAULT_DGP_VERSION,
        "cdm_versions": ["5.4", "5.5"],
        "presets": ["gp", "claims", "ehr", "linked"],
        "core_vocab_sha256": core_vocab_content_sha256(),
        "backend": "extendr",
    })
    .to_string())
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

    let num_threads = match threads {
        Nullable::NotNull(t) => {
            if t <= 0 {
                return Err(to_err("`threads` must be a positive integer."));
            }
            Some(t as usize)
        }
        Nullable::Null => None,
    };
    let athena_path = match athena_dir {
        Nullable::NotNull(p) if !p.is_empty() => Some(PathBuf::from(p)),
        _ => None,
    };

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

    finalize_and_generate(
        spec,
        out_dir,
        athena_path,
        write_oracle,
        allow_int64_keys,
        num_threads,
    )
    .map_err(to_err)
}

/// Generate a synthetic OMOP CDM Parquet dataset directly from a canonical JSON spec file.
#[extendr]
fn rust_generate_from_config(
    config_path: &str,
    out_dir: &str,
    athena_dir: Nullable<String>,
    write_oracle: bool,
    allow_int64_keys: bool,
    threads: Nullable<i32>,
) -> Result<String> {
    let cfg = PathBuf::from(config_path);
    if cfg
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        return Err(to_err(format!(
            "omopsimR configPath expects a canonical JSON SimulationSpec file, got TOML '{}'; export with sim.to_config('study.json')",
            cfg.display()
        )));
    }
    let raw = fs::read_to_string(&cfg)
        .map_err(|e| to_err(format!("failed to read config {}: {e}", cfg.display())))?;
    let spec = SimulationSpec::parse_and_validate(&raw).map_err(to_err)?;

    let num_threads = match threads {
        Nullable::NotNull(t) => {
            if t <= 0 {
                return Err(to_err("`threads` must be a positive integer."));
            }
            Some(t as usize)
        }
        Nullable::Null => None,
    };
    let athena_path = match athena_dir {
        Nullable::NotNull(p) if !p.is_empty() => Some(PathBuf::from(p)),
        _ => None,
    };

    finalize_and_generate(
        spec,
        out_dir,
        athena_path,
        write_oracle,
        allow_int64_keys,
        num_threads,
    )
    .map_err(to_err)
}

/// Evaluate forward-conditioned Rao-Blackwellized Oracle risk in-process (zero CSV I/O).
#[extendr]
fn rust_evaluate_oracle_risk(
    oracle_dir: &str,
    person_ids: Vec<String>,
    start_days: Vec<i32>,
    outcome: &str,
    horizon_days: f64,
    intervention: &str,
    peer_intervention: Nullable<String>,
) -> Result<List> {
    if person_ids.len() != start_days.len() {
        return Err(to_err("`person_ids` and `start_days` must have equal length."));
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
    let peer_opt = match peer_intervention {
        Nullable::NotNull(s) if !s.is_empty() => Some(s),
        _ => None,
    };

    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(Path::new(oracle_dir), &pids, &start_days, outcome)
            .map_err(to_err)?;
    let view = cohort.as_view();
    let res = evaluate_risk_batch(
        &meta.spec,
        &view,
        &norm_outcome,
        horizon_days,
        intervention,
        peer_opt.as_deref(),
    )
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
#[extendr]
fn rust_marginal_effect(
    oracle_dir: &str,
    person_ids: Vec<String>,
    start_days: Vec<i32>,
    outcome: &str,
    treat_1: &str,
    treat_0: &str,
    horizon_days: f64,
) -> Result<List> {
    if person_ids.len() != start_days.len() {
        return Err(to_err("`person_ids` and `start_days` must have equal length."));
    }
    let pids = parse_person_ids(person_ids).map_err(to_err)?;
    let (meta, norm_outcome, cohort) =
        prepare_oracle_cohort_from_parquet(Path::new(oracle_dir), &pids, &start_days, outcome)
            .map_err(to_err)?;
    let view = cohort.as_view();
    let m = evaluate_marginal_effect(
        &meta.spec,
        &view,
        &norm_outcome,
        treat_1,
        treat_0,
        horizon_days,
    )
    .map_err(to_err)?;

    Ok(list!(
        n_alive_at_index = m.n_alive_at_index as i32,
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
    fn rust_backend;
    fn rust_info_json;
    fn rust_generate_from_preset;
    fn rust_generate_from_config;
    fn rust_evaluate_oracle_risk;
    fn rust_true_hr;
    fn rust_marginal_effect;
}
