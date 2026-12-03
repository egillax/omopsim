//! Canonical built-in presets and deterministic JSON/SHA-256 fingerprinting shared across
//! Rust, Python, and the standalone `omopsim-cli`.

use serde_json::{Map, Value};

use crate::core_vocab::core_vocab_content_sha256;
use crate::sha256::sha256_hex;
use crate::spec::{
    CausalScenarioSpec, ClinicalSpec, DrugUtilizationSpec, EtlQuirksSpec, InpatientSpec,
    MisclassificationSpec, NonlinearHazardSpec, PopulationSpec, SccsScenarioSpec, SimulationSpec,
    SiteProfileSpec, VocabSpec, DEFAULT_DGP_VERSION, SPEC_SCHEMA_VERSION,
};

/// Build one of the 4 built-in healthcare-system `SiteProfileSpec` presets.
pub fn site_preset(name: &str, cdm_source_name: Option<&str>) -> Result<SiteProfileSpec, String> {
    let mut profile = match name {
        "gp" => SiteProfileSpec {
            name: "gp".to_string(),
            cdm_source_name: "omopsim_gp".to_string(),
            observation_mode: "registration".to_string(),
            median_obs_years: 9.0,
            lab_value_completeness: 0.88,
            inpatient_death_capture: 0.90,
            outpatient_death_capture: 0.82,
            discharge_coding_lag_days: 14.0,
            ltfu_frailty_slope: 0.10,
            baseline_hazard_multiplier: 1.0,
            staggered_entry_fraction: 0.0,
            icd_transition_date: None,
            coding_granularity: 1.0,
            calendar_shocks: Vec::new(),
            quirks: EtlQuirksSpec::default(),
            misclassification: MisclassificationSpec::default(),
            inpatient: InpatientSpec::default(),
            observation_weights: None,
            er_visit_rate_scale: None,
            capture_race_ethnicity: None,
        },
        "claims" => SiteProfileSpec {
            name: "claims".to_string(),
            cdm_source_name: "omopsim_claims".to_string(),
            observation_mode: "enrollment".to_string(),
            median_obs_years: 3.0,
            lab_value_completeness: 0.18,
            inpatient_death_capture: 0.55,
            outpatient_death_capture: 0.30,
            discharge_coding_lag_days: 2.0,
            ltfu_frailty_slope: 0.25,
            baseline_hazard_multiplier: 1.0,
            staggered_entry_fraction: 0.0,
            icd_transition_date: None,
            coding_granularity: 1.0,
            calendar_shocks: Vec::new(),
            quirks: EtlQuirksSpec::default(),
            misclassification: MisclassificationSpec::default(),
            inpatient: InpatientSpec::default(),
            observation_weights: None,
            er_visit_rate_scale: None,
            capture_race_ethnicity: None,
        },
        "ehr" => SiteProfileSpec {
            name: "ehr".to_string(),
            cdm_source_name: "omopsim_ehr".to_string(),
            observation_mode: "open_world_encounter".to_string(),
            median_obs_years: 4.5,
            lab_value_completeness: 0.94,
            inpatient_death_capture: 0.98,
            outpatient_death_capture: 0.25,
            discharge_coding_lag_days: 0.0,
            ltfu_frailty_slope: 0.35,
            baseline_hazard_multiplier: 1.0,
            staggered_entry_fraction: 0.0,
            icd_transition_date: None,
            coding_granularity: 1.0,
            calendar_shocks: Vec::new(),
            quirks: EtlQuirksSpec::default(),
            misclassification: MisclassificationSpec::default(),
            inpatient: InpatientSpec::default(),
            observation_weights: None,
            er_visit_rate_scale: None,
            capture_race_ethnicity: None,
        },
        "linked" => SiteProfileSpec {
            name: "linked".to_string(),
            cdm_source_name: "omopsim_linked".to_string(),
            observation_mode: "linked_registry".to_string(),
            median_obs_years: 10.0,
            lab_value_completeness: 0.95,
            inpatient_death_capture: 0.99,
            outpatient_death_capture: 0.98,
            discharge_coding_lag_days: 3.0,
            ltfu_frailty_slope: 0.05,
            baseline_hazard_multiplier: 1.0,
            staggered_entry_fraction: 0.0,
            icd_transition_date: None,
            coding_granularity: 1.0,
            calendar_shocks: Vec::new(),
            quirks: EtlQuirksSpec::default(),
            misclassification: MisclassificationSpec::default(),
            inpatient: InpatientSpec::default(),
            observation_weights: None,
            er_visit_rate_scale: None,
            capture_race_ethnicity: None,
        },
        other => {
            return Err(format!(
                "unknown SiteProfile preset '{other}'; expected 'gp', 'claims', 'ehr', or 'linked'"
            ));
        }
    };
    if let Some(src) = cdm_source_name {
        profile.cdm_source_name = src.to_string();
    }
    Ok(profile)
}

/// Construct a default `SimulationSpec` from high-level CLI/preset arguments.
#[allow(clippy::too_many_arguments)]
pub fn default_simulation_spec(
    n: usize,
    site_name: &str,
    cdm_version: &str,
    dgp_version: u32,
    seed: u64,
    calendar_start: &str,
    calendar_end: &str,
    age_dist: &str,
    person_id_offset: i64,
    background_cloud_size: usize,
    allow_int64_keys: bool,
) -> Result<SimulationSpec, String> {
    let spec = SimulationSpec {
        schema_version: SPEC_SCHEMA_VERSION,
        dgp_version,
        cdm_version: cdm_version.to_string(),
        seed,
        chunk_size: 8_192,
        allow_int64_keys,
        population: PopulationSpec {
            n,
            calendar_start: calendar_start.to_string(),
            calendar_end: calendar_end.to_string(),
            age_dist: age_dist.to_string(),
            female_fraction: 0.51,
            deprivation_std: 1.0,
            age_shift_years: 0.0,
            latent_shift: [0.0; 5],
            person_id_offset,
        },
        clinical: ClinicalSpec {
            model: "general_population".to_string(),
            unmeasured_confounding: 0.5,
            negative_control_count: 25,
            negative_control_concepts: None,
            negative_control_rate_scale: 1.0,
            background_cloud_size,
            baseline_hazard_multiplier: 1.0,
            chronic_recognition_lag_days: 0.0,
            calendar_shocks: Vec::new(),
            drug_utilization: DrugUtilizationSpec::default(),
            sccs: SccsScenarioSpec::default(),
            nonlinear_hazards: NonlinearHazardSpec::default(),
            causal_scenario: CausalScenarioSpec::default(),
            custom_tcos: Vec::new(),
            overrides: Vec::new(),
            background_cluster_strength: None,
            prescribing_shift: None,
        },
        site: site_preset(site_name, None)?,
        vocab: VocabSpec {
            tier: "core".to_string(),
            path: None,
            content_sha256: Some(core_vocab_content_sha256()),
        },
    };
    spec.validate()?;
    Ok(spec)
}

/// Recursively sort JSON object keys so Rust canonical JSON matches Python `json.dumps(sort_keys=True, separators=(",", ":"))`.
fn sort_json_value(v: Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut entries: Vec<(String, Value)> = map.into_iter().collect();
            entries.sort_by(|a, b| a.0.cmp(&b.0));
            let mut sorted = Map::with_capacity(entries.len());
            for (k, val) in entries {
                sorted.insert(k, sort_json_value(val));
            }
            Value::Object(sorted)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_value).collect()),
        other => other,
    }
}

/// Serialize any serde value into compact sorted-key canonical JSON matching Python's `canonical_spec_json`.
pub fn canonical_json_string<T: serde::Serialize>(val: &T) -> Result<String, String> {
    let v = serde_json::to_value(val).map_err(|e| format!("failed to serialize spec: {e}"))?;
    let sorted = sort_json_value(v);
    serde_json::to_string(&sorted).map_err(|e| format!("failed to format canonical JSON: {e}"))
}

/// Compute canonical SHA-256 over the full `SimulationSpec`.
pub fn spec_canonical_json_and_sha256(spec: &SimulationSpec) -> Result<(String, String), String> {
    let json = canonical_json_string(spec)?;
    let digest = sha256_hex(json.as_bytes());
    Ok((json, digest))
}

/// Compute biological-only SHA-256 over Layer-1 inputs (`dgp_version`, `seed`, `population`
/// excluding `person_id_offset`, `clinical` with effective `baseline_hazard_multiplier`,
/// `effective_bg_cloud_size`, and the resolved `nc_pool`).
///
/// Two coupled sites with identical `bio_spec_sha256` are guaranteed to generate identical
/// latent patients and biological timelines regardless of `SiteProfile` observation lenses.
pub fn bio_spec_sha256(
    spec: &SimulationSpec,
    effective_bg_cloud_size: usize,
    resolved_nc_pool: &[i32],
) -> Result<String, String> {
    let mut pop = spec.population.clone();
    pop.person_id_offset = 0;
    let mut clin = spec.clinical.clone();
    clin.baseline_hazard_multiplier = spec.effective_baseline_hazard_multiplier();
    clin.background_cloud_size = effective_bg_cloud_size;

    let payload = serde_json::json!({
        "schema_version": spec.schema_version,
        "dgp_version": spec.dgp_version,
        "seed": spec.seed,
        "population": pop,
        "clinical": clin,
        "resolved_nc_pool": resolved_nc_pool,
    });
    let json = canonical_json_string(&payload)?;
    Ok(sha256_hex(json.as_bytes()))
}

/// Return the default DGP version for new simulations (`2`).
pub const fn current_dgp_version() -> u32 {
    DEFAULT_DGP_VERSION
}
