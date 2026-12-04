//! Shared generation, config-loading, thread-scoping, and engine-info orchestration used by
//! both `omopsim-cli` and the `omopsimR` (`extendr`) native bindings.

use std::fs;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::core_vocab::{
    athena_dir_content_sha256, copy_or_link_athena_vocab, core_vocab_content_sha256,
    is_legacy_core_vocab_sha256, write_embedded_core_vocab,
};
use crate::presets::spec_canonical_json_and_sha256;
use crate::spec::{SimulationSpec, DEFAULT_DGP_VERSION};
use crate::writer::generate_to_parquet;

/// Structured summary returned after a full dataset generation run.
#[derive(Debug, Clone, Serialize)]
pub struct GenerationSummary {
    pub out_dir: String,
    pub cdm_version: String,
    pub dgp_version: u32,
    pub spec_sha256: String,
    pub bio_spec_sha256: String,
    pub persons: u64,
    pub total_clinical_rows: u64,
    pub oracle: bool,
}

impl GenerationSummary {
    /// Serialize summary to compact JSON, optionally tagging the active native backend.
    pub fn to_json_string(&self, backend: Option<&str>) -> Result<String, String> {
        let mut val = serde_json::to_value(self)
            .map_err(|e| format!("failed to serialize summary JSON: {e}"))?;
        if let (Some(b), Some(obj)) = (backend, val.as_object_mut()) {
            obj.insert("backend".to_string(), serde_json::Value::String(b.to_string()));
        }
        serde_json::to_string(&val).map_err(|e| format!("failed to serialize summary JSON: {e}"))
    }
}

/// Execute `f` inside a bounded Rayon thread pool when `num_threads` is `Some(t)`, or on the
/// default global pool when `None`.
pub fn run_with_threads<R, F>(num_threads: Option<usize>, f: F) -> Result<R, String>
where
    R: Send,
    F: FnOnce() -> Result<R, String> + Send,
{
    match num_threads {
        Some(0) => Err("num_threads must be >= 1".to_string()),
        Some(t) => {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .map_err(|e| format!("failed to build Rayon pool: {e}"))?;
            pool.install(f)
        }
        None => f(),
    }
}

/// Load and validate a canonical JSON `SimulationSpec` file, rejecting `.toml` loudly.
pub fn load_spec_from_config_file(path: &Path) -> Result<SimulationSpec, String> {
    if path
        .extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
    {
        return Err(format!(
            "native config loader expects a canonical JSON SimulationSpec file, got TOML '{}'; \
             export to JSON first (e.g. via Python `sim.to_config('study.json')`)",
            path.display()
        ));
    }
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read config {}: {e}", path.display()))?;
    SimulationSpec::parse_and_validate(&raw)
}

/// Finalize vocabulary provenance, run chunk-parallel Parquet generation, materialize vocabulary
/// Parquet tables into `out_dir/cdm/`, and return a structured `GenerationSummary`.
pub fn finalize_and_generate(
    mut spec: SimulationSpec,
    out_dir: &Path,
    mut athena_dir: Option<PathBuf>,
    write_oracle: bool,
    allow_int64_keys: bool,
    num_threads: Option<usize>,
) -> Result<GenerationSummary, String> {
    if allow_int64_keys {
        spec.allow_int64_keys = true;
    }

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
    let stats = generate_to_parquet(
        &spec,
        &spec_json,
        &digest,
        out_dir,
        vocab_ref,
        write_oracle,
        num_threads,
    )?;

    let cdm_dir = out_dir.join("cdm");
    if let Some(vdir) = vocab_ref {
        copy_or_link_athena_vocab(vdir, &cdm_dir, spec.is_cdm_v55())?;
    } else {
        write_embedded_core_vocab(&cdm_dir, spec.is_cdm_v55())?;
    }

    Ok(GenerationSummary {
        out_dir: out_dir.to_string_lossy().into_owned(),
        cdm_version: spec.cdm_version,
        dgp_version: spec.dgp_version,
        spec_sha256: digest,
        bio_spec_sha256: stats.bio_spec_sha256.clone(),
        persons: stats.persons,
        total_clinical_rows: stats.total_clinical_rows(),
        oracle: write_oracle,
    })
}

/// Serialize engine version, presets, CDM versions, and Tier-0 core vocabulary digest to JSON.
pub fn engine_info_json(backend: &str) -> String {
    serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "backend": backend,
        "default_dgp_version": DEFAULT_DGP_VERSION,
        "core_vocab_sha256": core_vocab_content_sha256(),
        "presets": ["gp", "claims", "ehr", "linked"],
        "cdm_versions": ["5.4", "5.5"],
    })
    .to_string()
}
