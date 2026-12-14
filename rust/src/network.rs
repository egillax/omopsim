//! Single-source-of-truth multi-site federated OMOP CDM network archetypes, deterministic
//! seed derivation (FNV-1a 64-bit + SplitMix64), order-independent `person_id_offset`
//! allocation, and network generation orchestration shared across Rust, Python, and R.

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde::ser::SerializeMap;
use serde::Serialize;

use crate::core_vocab::{athena_dir_content_sha256, core_vocab_content_sha256};
use crate::pipeline;
use crate::presets::site_preset;
use crate::spec::{
    CausalScenarioSpec, ClinicalSpec, DrugOutcomeEffectSpec, DrugUtilizationSpec,
    MisclassificationSpec, NonlinearHazardSpec, PopulationSpec, SccsScenarioSpec, SimulationSpec,
    VocabSpec, DEFAULT_DGP_VERSION, SPEC_SCHEMA_VERSION,
};

/// Canonical federated healthcare-system site archetypes.
pub const NETWORK_ARCHETYPES: &[&str] = &[
    "eu_gp",
    "us_commercial_claims",
    "us_medicare_claims",
    "hospital_ehr",
    "nordic_linked",
];

struct ArchetypeDef {
    preset: &'static str,
    cdm_source_name: &'static str,
    age_dist: &'static str,
    latent_shift: [f64; 5],
    prescribing_shift: [f64; 4],
    unmeasured_confounding: f64,
    capture_race_ethnicity: bool,
    median_obs_years: f64,
    lab_value_completeness: f64,
    inpatient_death_capture: Option<f64>,
    outpatient_death_capture: Option<f64>,
    discharge_coding_lag_days: Option<f64>,
    staggered_entry_fraction: f64,
    coding_granularity: f64,
    default_icd_transition_date: Option<&'static str>,
}

fn archetype_def(archetype: &str) -> Result<ArchetypeDef, String> {
    match archetype {
        "eu_gp" => Ok(ArchetypeDef {
            preset: "gp",
            cdm_source_name: "omopsim_eu_gp",
            age_dist: "eu_gp",
            latent_shift: [0.0, 0.0, 0.0, 0.0, 0.0],
            prescribing_shift: [-0.25, -0.35, -0.20, -0.45],
            unmeasured_confounding: 0.45,
            capture_race_ethnicity: false,
            median_obs_years: 7.5,
            lab_value_completeness: 0.82,
            inpatient_death_capture: None,
            outpatient_death_capture: None,
            discharge_coding_lag_days: Some(14.0),
            staggered_entry_fraction: 0.25,
            coding_granularity: 0.55,
            default_icd_transition_date: None,
        }),
        "us_commercial_claims" => Ok(ArchetypeDef {
            preset: "claims",
            cdm_source_name: "omopsim_us_commercial_claims",
            age_dist: "us_commercial",
            latent_shift: [-0.20, -0.15, 0.0, 0.0, -0.25],
            prescribing_shift: [0.35, 0.45, 0.15, 0.50],
            unmeasured_confounding: 0.65,
            capture_race_ethnicity: true,
            median_obs_years: 2.8,
            lab_value_completeness: 0.25,
            inpatient_death_capture: Some(0.72),
            outpatient_death_capture: Some(0.12),
            discharge_coding_lag_days: None,
            staggered_entry_fraction: 0.40,
            coding_granularity: 0.85,
            default_icd_transition_date: Some("2015-10-01"),
        }),
        "us_medicare_claims" => Ok(ArchetypeDef {
            preset: "claims",
            cdm_source_name: "omopsim_us_medicare_claims",
            age_dist: "elderly_medicare",
            latent_shift: [0.20, 0.25, 0.05, 0.10, 0.30],
            prescribing_shift: [0.20, 0.25, 0.25, 0.10],
            unmeasured_confounding: 0.55,
            capture_race_ethnicity: true,
            median_obs_years: 4.5,
            lab_value_completeness: 0.30,
            inpatient_death_capture: Some(0.92),
            outpatient_death_capture: Some(0.88),
            discharge_coding_lag_days: None,
            staggered_entry_fraction: 0.20,
            coding_granularity: 0.90,
            default_icd_transition_date: Some("2015-10-01"),
        }),
        "hospital_ehr" => Ok(ArchetypeDef {
            preset: "ehr",
            cdm_source_name: "omopsim_hospital_ehr",
            age_dist: "general_adult",
            latent_shift: [0.30, 0.35, 0.15, 0.20, 0.40],
            prescribing_shift: [0.10, 0.30, 0.35, 0.25],
            unmeasured_confounding: 0.70,
            capture_race_ethnicity: true,
            median_obs_years: 4.0,
            lab_value_completeness: 0.96,
            inpatient_death_capture: Some(0.96),
            outpatient_death_capture: Some(0.22),
            discharge_coding_lag_days: None,
            staggered_entry_fraction: 0.30,
            coding_granularity: 1.40,
            default_icd_transition_date: None,
        }),
        "nordic_linked" => Ok(ArchetypeDef {
            preset: "linked",
            cdm_source_name: "omopsim_nordic_linked",
            age_dist: "eu_gp",
            latent_shift: [-0.05, -0.05, -0.05, -0.05, -0.05],
            prescribing_shift: [-0.15, -0.10, -0.30, -0.20],
            unmeasured_confounding: 0.35,
            capture_race_ethnicity: false,
            median_obs_years: 8.5,
            lab_value_completeness: 0.94,
            inpatient_death_capture: Some(0.99),
            outpatient_death_capture: Some(0.99),
            discharge_coding_lag_days: None,
            staggered_entry_fraction: 0.15,
            coding_granularity: 1.10,
            default_icd_transition_date: None,
        }),
        other => Err(format!(
            "unknown site archetype '{other}'; expected one of: {}",
            NETWORK_ARCHETYPES.join(", ")
        )),
    }
}

fn realistic_misclassification(preset: &str) -> MisclassificationSpec {
    let (fp, rev, asc) = match preset {
        "claims" => (0.045, 0.14, 0.92),
        "ehr" => (0.035, 0.10, 0.95),
        "gp" => (0.025, 0.18, 0.88),
        "linked" => (0.015, 0.05, 0.98),
        _ => (0.0, 0.0, 1.0),
    };
    MisclassificationSpec {
        enabled: true,
        rule_out_fp_per_visit_prob: fp,
        reverse_miscode_prob: rev,
        ascertainment_scale: asc,
        rule_out_repeat_prob: None,
    }
}

#[inline]
fn fnv1a_64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn splitmix64(value: u64) -> u64 {
    let mut z = value.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive a deterministic 64-bit per-site seed from `master_seed` and `site_id`.
///
/// Uses FNV-1a 64-bit over UTF-8 `site_id` bytes mixed with `master_seed` through SplitMix64
/// so reordering sites in a network never changes any site's RNG stream.
#[inline]
pub fn derive_site_seed(master_seed: u64, site_id: &str) -> u64 {
    let site_hash = fnv1a_64(site_id.as_bytes());
    let mixed = splitmix64(master_seed) ^ site_hash;
    splitmix64(mixed)
}

/// Compute order-independent `person_id_offset` values for a multi-site network.
///
/// - In `coupled` mode, every site gets offset `0` so latent patients align across sites.
/// - In `independent` mode, sites are ranked lexicographically by `site_id` (ASCII/UTF-8 byte
///   order) and assigned `rank * stride`, where `stride = max(1_000_000, 10^ceil(log10(max_n + 1)))`
///   computed with exact pure integer arithmetic.
pub fn compute_site_offsets(sites: &[String], counts: &[usize], coupled: bool) -> Vec<i64> {
    if coupled || sites.is_empty() {
        return vec![0_i64; sites.len()];
    }
    let max_n = counts.iter().copied().max().unwrap_or(0);
    let target = (max_n as u128).saturating_add(1);
    let mut stride: i64 = 1_000_000;
    while (stride as u128) < target {
        stride = stride.saturating_mul(10);
    }

    let mut order: Vec<usize> = (0..sites.len()).collect();
    order.sort_by(|&a, &b| sites[a].as_bytes().cmp(sites[b].as_bytes()));

    let mut offsets = vec![0_i64; sites.len()];
    for (rank, orig_idx) in order.into_iter().enumerate() {
        offsets[orig_idx] = (rank as i64).saturating_mul(stride);
    }
    offsets
}

/// Build a validated `SimulationSpec` for one canonical network site archetype in either
/// `independent` (`coupled = false`) or `coupled` (`coupled = true`) mode.
#[allow(clippy::too_many_arguments)]
pub fn build_network_site_spec(
    archetype: &str,
    n: usize,
    seed: u64,
    person_id_offset: i64,
    coupled: bool,
    cdm_version: &str,
    calendar_start: &str,
    calendar_end: &str,
    background_cloud_size: usize,
    negative_control_count: usize,
    misclassification: bool,
    icd_transition_date: Option<&str>,
    allow_int64_keys: bool,
    athena_dir: Option<&Path>,
) -> Result<SimulationSpec, String> {
    let def = archetype_def(archetype)?;

    let (age_dist, latent_shift, unmeasured_confounding, prescribing_shift) = if coupled {
        ("general_adult", [0.0; 5], 0.5, None)
    } else {
        (
            def.age_dist,
            def.latent_shift,
            def.unmeasured_confounding,
            Some(def.prescribing_shift),
        )
    };

    let mut site = site_preset(def.preset, Some(def.cdm_source_name))?;
    site.median_obs_years = def.median_obs_years;
    site.lab_value_completeness = def.lab_value_completeness;
    if let Some(v) = def.inpatient_death_capture {
        site.inpatient_death_capture = v;
    }
    if let Some(v) = def.outpatient_death_capture {
        site.outpatient_death_capture = v;
    }
    if let Some(v) = def.discharge_coding_lag_days {
        site.discharge_coding_lag_days = v;
    }
    site.staggered_entry_fraction = def.staggered_entry_fraction;
    site.coding_granularity = def.coding_granularity;
    site.icd_transition_date = icd_transition_date
        .or(def.default_icd_transition_date)
        .map(str::to_string);
    site.capture_race_ethnicity = Some(def.capture_race_ethnicity);
    if misclassification {
        site.misclassification = realistic_misclassification(def.preset);
    }

    let vocab = match athena_dir {
        Some(dir) => VocabSpec {
            tier: "athena".to_string(),
            path: Some(dir.to_string_lossy().into_owned()),
            content_sha256: Some(athena_dir_content_sha256(dir)?),
        },
        None => VocabSpec {
            tier: "core".to_string(),
            path: None,
            content_sha256: Some(core_vocab_content_sha256()),
        },
    };

    let spec = SimulationSpec {
        schema_version: SPEC_SCHEMA_VERSION,
        dgp_version: DEFAULT_DGP_VERSION,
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
            latent_shift,
            person_id_offset,
        },
        clinical: ClinicalSpec {
            model: "general_population".to_string(),
            unmeasured_confounding,
            negative_control_count,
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
            effects: Vec::new(),
            overrides: Vec::new(),
            background_cluster_strength: None,
            prescribing_shift,
        },
        site,
        vocab,
    };
    spec.validate()?;
    Ok(spec)
}

/// Per-site summary recorded in `NetworkGenerationSummary` and `network_manifest.json`.
#[derive(Debug, Clone, Serialize)]
pub struct NetworkSiteSummary {
    pub site_id: String,
    pub archetype: String,
    pub dir: String,
    pub parquet_dir: String,
    pub oracle_dir: Option<String>,
    pub db_path: Option<String>,
    pub cdm_source_name: String,
    pub persons: u64,
    pub total_clinical_rows: u64,
    pub person_id_offset: i64,
    pub seed: u64,
    pub spec_sha256: String,
    pub bio_spec_sha256: String,
}

/// Structured summary returned after generating a full multi-site federated network.
#[derive(Debug, Clone, Serialize)]
pub struct NetworkGenerationSummary {
    pub manifest_version: u32,
    pub schema_version: u32,
    pub mode: String,
    pub population_mode: String,
    pub format: String,
    pub cdm_version: String,
    pub dgp_version: u32,
    pub seed: u64,
    pub calendar_start: String,
    pub calendar_end: String,
    pub oracle_included: bool,
    pub root_dir: String,
    pub manifest_path: String,
    pub superpopulation_params: Option<serde_json::Value>,
    pub sites: Vec<NetworkSiteSummary>,
}

/// Serialize `sites` as an insertion-order-preserving JSON object keyed by `site_id`.
struct SitesMap<'a>(&'a [NetworkSiteSummary]);

impl Serialize for SitesMap<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for site in self.0 {
            map.serialize_entry(&site.site_id, site)?;
        }
        map.end()
    }
}

#[derive(Serialize)]
struct NetworkManifest<'a> {
    manifest_version: u32,
    schema_version: u32,
    mode: &'a str,
    population_mode: &'a str,
    format: &'a str,
    cdm_version: &'a str,
    dgp_version: u32,
    seed: u64,
    calendar_start: &'a str,
    calendar_end: &'a str,
    oracle_included: bool,
    root_dir: &'a str,
    superpopulation_params: Option<&'a serde_json::Value>,
    sites: SitesMap<'a>,
}

/// Generate a complete multi-site federated synthetic OMOP CDM network on disk.
///
/// For each site archetype in `sites`:
/// 1. Creates `<root_dir>/<site_id>/`.
/// 2. Writes pretty-printed canonical `<root_dir>/<site_id>/study.json`.
/// 3. Runs `pipeline::finalize_and_generate(...)` into `<root_dir>/<site_id>/<parquet_subdir>`
///    (or `<root_dir>/<site_id>` when `parquet_subdir` is `None`).
///
/// Finally writes `<root_dir>/network_manifest.json` via `serde_json::to_string_pretty` and
/// returns `NetworkGenerationSummary`.
#[allow(clippy::too_many_arguments)]
pub fn generate_network(
    root_dir: &Path,
    sites: &[String],
    counts: &[usize],
    mode: &str,
    format: &str,
    cdm_version: &str,
    master_seed: u64,
    calendar_start: &str,
    calendar_end: &str,
    background_cloud_size: usize,
    athena_dir: Option<&Path>,
    write_oracle: bool,
    parquet_subdir: Option<&str>,
    num_threads: Option<usize>,
) -> Result<NetworkGenerationSummary, String> {
    generate_network_with_effects(
        root_dir,
        sites,
        counts,
        mode,
        format,
        cdm_version,
        master_seed,
        calendar_start,
        calendar_end,
        background_cloud_size,
        athena_dir,
        write_oracle,
        parquet_subdir,
        num_threads,
        &[],
    )
}

/// Optional clinical/lens overrides for [`generate_network_with_options`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetworkClinicalOptions {
    pub negative_control_count: usize,
    pub misclassification: bool,
    pub unmeasured_confounding: Option<f64>,
}

impl Default for NetworkClinicalOptions {
    fn default() -> Self {
        Self {
            negative_control_count: 25,
            misclassification: false,
            unmeasured_confounding: None,
        }
    }
}

/// Generate a multi-site federated synthetic OMOP CDM network with optional declarative
/// drug-to-outcome causal effects applied consistently across all sites.
#[allow(clippy::too_many_arguments)]
pub fn generate_network_with_effects(
    root_dir: &Path,
    sites: &[String],
    counts: &[usize],
    mode: &str,
    format: &str,
    cdm_version: &str,
    master_seed: u64,
    calendar_start: &str,
    calendar_end: &str,
    background_cloud_size: usize,
    athena_dir: Option<&Path>,
    write_oracle: bool,
    parquet_subdir: Option<&str>,
    num_threads: Option<usize>,
    effects: &[DrugOutcomeEffectSpec],
) -> Result<NetworkGenerationSummary, String> {
    generate_network_with_options(
        root_dir,
        sites,
        counts,
        mode,
        format,
        cdm_version,
        master_seed,
        calendar_start,
        calendar_end,
        background_cloud_size,
        athena_dir,
        write_oracle,
        parquet_subdir,
        num_threads,
        effects,
        NetworkClinicalOptions::default(),
    )
}

/// Generate a multi-site federated synthetic OMOP CDM network with optional declarative
/// drug-to-outcome causal effects and clinical/observation-lens options applied across sites.
#[allow(clippy::too_many_arguments)]
pub fn generate_network_with_options(
    root_dir: &Path,
    sites: &[String],
    counts: &[usize],
    mode: &str,
    format: &str,
    cdm_version: &str,
    master_seed: u64,
    calendar_start: &str,
    calendar_end: &str,
    background_cloud_size: usize,
    athena_dir: Option<&Path>,
    write_oracle: bool,
    parquet_subdir: Option<&str>,
    num_threads: Option<usize>,
    effects: &[DrugOutcomeEffectSpec],
    options: NetworkClinicalOptions,
) -> Result<NetworkGenerationSummary, String> {
    if sites.is_empty() {
        return Err("sites must be non-empty".to_string());
    }
    if counts.len() != sites.len() {
        return Err(format!(
            "counts length ({}) must match sites length ({})",
            counts.len(),
            sites.len()
        ));
    }
    if !matches!(mode, "independent" | "coupled") {
        return Err(format!(
            "unknown population mode '{mode}'; expected 'independent' or 'coupled'"
        ));
    }
    if !matches!(format, "parquet" | "duckdb") {
        return Err(format!(
            "unknown format '{format}'; expected 'parquet' or 'duckdb'"
        ));
    }

    let mut seen: HashSet<&str> = HashSet::with_capacity(sites.len());
    for sid in sites {
        if !seen.insert(sid.as_str()) {
            return Err(format!("duplicate site archetype '{sid}'"));
        }
        let _ = archetype_def(sid)?;
    }

    let coupled = mode == "coupled";
    if coupled && counts.windows(2).any(|w| w[0] != w[1]) {
        return Err(
            "mode='coupled' requires an identical patient count across all sites".to_string(),
        );
    }

    let offsets = compute_site_offsets(sites, counts, coupled);

    fs::create_dir_all(root_dir)
        .map_err(|e| format!("failed to create {}: {e}", root_dir.display()))?;
    let root_canon = fs::canonicalize(root_dir).unwrap_or_else(|_| root_dir.to_path_buf());
    let root_str = root_canon.to_string_lossy().into_owned();

    let mut site_summaries = Vec::with_capacity(sites.len());
    for (idx, sid) in sites.iter().enumerate() {
        let n = counts[idx];
        let offset = offsets[idx];
        let site_seed = if coupled {
            master_seed
        } else {
            derive_site_seed(master_seed, sid)
        };
        let needs_int64 = (i128::from(offset) + (n as i128)) > i128::from(i32::MAX);

        let mut spec = build_network_site_spec(
            sid,
            n,
            site_seed,
            offset,
            coupled,
            cdm_version,
            calendar_start,
            calendar_end,
            background_cloud_size,
            options.negative_control_count,
            options.misclassification,
            None,
            needs_int64,
            athena_dir,
        )?;
        let mut needs_revalidation = false;
        if let Some(uc) = options.unmeasured_confounding {
            if !uc.is_finite() || uc < 0.0 {
                return Err(format!(
                    "unmeasured_confounding must be finite and >= 0.0, got {uc}"
                ));
            }
            spec.clinical.unmeasured_confounding = uc;
            needs_revalidation = true;
        }
        if !effects.is_empty() {
            spec.clinical.effects = effects.to_vec();
            needs_revalidation = true;
        }
        if needs_revalidation {
            spec.validate()?;
        }

        let site_dir = root_canon.join(sid);
        fs::create_dir_all(&site_dir)
            .map_err(|e| format!("failed to create {}: {e}", site_dir.display()))?;

        let cfg_path = site_dir.join("study.json");
        let pretty_spec = serde_json::to_string_pretty(&spec)
            .map_err(|e| format!("failed to serialize study.json for '{sid}': {e}"))?;
        fs::write(&cfg_path, format!("{pretty_spec}\n"))
            .map_err(|e| format!("failed to write {}: {e}", cfg_path.display()))?;

        let (pq_out_dir, pq_rel) = match parquet_subdir {
            Some(sub) if !sub.is_empty() => (site_dir.join(sub), format!("{sid}/{sub}")),
            _ => (site_dir.clone(), sid.clone()),
        };

        let cdm_source_name = spec.site.cdm_source_name.clone();
        let gen = pipeline::finalize_and_generate(
            spec,
            &pq_out_dir,
            athena_dir.map(Path::to_path_buf),
            write_oracle,
            needs_int64,
            num_threads,
        )?;

        let oracle_dir = if write_oracle {
            Some(format!("{pq_rel}/oracle"))
        } else {
            None
        };
        let db_path = match format {
            "duckdb" => Some(format!("{sid}/omopsim.duckdb")),
            _ => None,
        };

        site_summaries.push(NetworkSiteSummary {
            site_id: sid.clone(),
            archetype: sid.clone(),
            dir: sid.clone(),
            parquet_dir: pq_rel,
            oracle_dir,
            db_path,
            cdm_source_name,
            persons: gen.persons,
            total_clinical_rows: gen.total_clinical_rows,
            person_id_offset: offset,
            seed: site_seed,
            spec_sha256: gen.spec_sha256,
            bio_spec_sha256: gen.bio_spec_sha256,
        });
    }

    let manifest = NetworkManifest {
        manifest_version: 1,
        schema_version: SPEC_SCHEMA_VERSION,
        mode,
        population_mode: mode,
        format,
        cdm_version,
        dgp_version: DEFAULT_DGP_VERSION,
        seed: master_seed,
        calendar_start,
        calendar_end,
        oracle_included: write_oracle,
        root_dir: &root_str,
        superpopulation_params: None,
        sites: SitesMap(&site_summaries),
    };
    let manifest_path = root_canon.join("network_manifest.json");
    let manifest_json = serde_json::to_string_pretty(&manifest)
        .map_err(|e| format!("failed to serialize network_manifest.json: {e}"))?;
    fs::write(&manifest_path, format!("{manifest_json}\n"))
        .map_err(|e| format!("failed to write {}: {e}", manifest_path.display()))?;

    Ok(NetworkGenerationSummary {
        manifest_version: 1,
        schema_version: SPEC_SCHEMA_VERSION,
        mode: mode.to_string(),
        population_mode: mode.to_string(),
        format: format.to_string(),
        cdm_version: cdm_version.to_string(),
        dgp_version: DEFAULT_DGP_VERSION,
        seed: master_seed,
        calendar_start: calendar_start.to_string(),
        calendar_end: calendar_end.to_string(),
        oracle_included: write_oracle,
        root_dir: root_str,
        manifest_path: manifest_path.to_string_lossy().into_owned(),
        superpopulation_params: None,
        sites: site_summaries,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::biology::BG_COND_MAX_COUNT;
    use crate::presets::{bio_spec_sha256, spec_canonical_json_and_sha256};
    use crate::vocab_index::VocabIndex;

    #[test]
    fn derive_site_seed_matches_python_and_r_vectors() {
        // Exact parity with Python `omopsim.network._derive_site_seed` and R `test-omopsimR.R:765-766`
        assert_eq!(derive_site_seed(42, "eu_gp"), 4_409_653_975_017_894_336);
        assert_eq!(
            derive_site_seed(42, "us_commercial_claims"),
            2_391_078_930_612_562_972
        );
        assert_eq!(
            derive_site_seed(42, "us_medicare_claims"),
            13_448_793_756_962_534_171
        );
        assert_eq!(
            derive_site_seed(42, "hospital_ehr"),
            7_066_384_113_496_593_094
        );
        assert_eq!(
            derive_site_seed(42, "nordic_linked"),
            5_755_960_914_572_882_486
        );

        // Exact parity with large >2^31-1 seed vector in `test-omopsimR.R:515-516`
        assert_eq!(
            derive_site_seed(3_000_000_001, "eu_gp"),
            7_687_652_531_335_827_709
        );
        assert_eq!(
            derive_site_seed(3_000_000_001, "hospital_ehr"),
            7_657_372_459_787_962_096
        );
    }

    #[test]
    fn compute_site_offsets_is_order_independent_and_exact_integer_stride() {
        let fwd: Vec<String> = NETWORK_ARCHETYPES.iter().map(|s| (*s).to_string()).collect();
        let rev: Vec<String> = fwd.iter().rev().cloned().collect();
        let counts = vec![50; fwd.len()];

        let off_fwd = compute_site_offsets(&fwd, &counts, false);
        let off_rev = compute_site_offsets(&rev, &counts, false);
        assert_eq!(
            off_fwd,
            vec![0, 3_000_000, 4_000_000, 1_000_000, 2_000_000]
        );
        let rev_back: Vec<i64> = off_rev.into_iter().rev().collect();
        assert_eq!(off_fwd, rev_back);

        // Coupled mode always returns 0 for every site
        assert_eq!(compute_site_offsets(&fwd, &counts, true), vec![0; 5]);

        // Pure integer stride boundary checks: max(1_000_000, 10^ceil(log10(max_n + 1)))
        let pair = vec!["b".to_string(), "a".to_string()];
        assert_eq!(
            compute_site_offsets(&pair, &[999_999, 10], false),
            vec![1_000_000, 0]
        );
        assert_eq!(
            compute_site_offsets(&pair, &[1_000_000, 10], false),
            vec![10_000_000, 0]
        );
        assert_eq!(
            compute_site_offsets(&pair, &[9_999_999, 10], false),
            vec![10_000_000, 0]
        );
        assert_eq!(
            compute_site_offsets(&pair, &[10_000_000, 10], false),
            vec![100_000_000, 0]
        );
    }

    #[test]
    fn archetype_specs_match_python_fingerprints_independent_and_coupled() {
        let sites: Vec<String> = NETWORK_ARCHETYPES.iter().map(|s| (*s).to_string()).collect();
        let counts = vec![50_usize; sites.len()];
        let vocab = VocabIndex::empty();

        // Independent mode exact SHA-256 parity with Python `NetworkSimulation.default_network()`
        let expected_ind = [
            (
                "eu_gp",
                "b1a001ff0748066e776fe0ff3d684f880502d842261d7a4af4cb7a9a7e508332",
                "fc9a625857f7114d1e164b34ae5b0068daf20b8e63389a82729d7f0a23aa5321",
            ),
            (
                "us_commercial_claims",
                "7ea60d6c0527d7017d3189b34320f45e8d2de34f50a5df0d480a6b42ff79573a",
                "32b2593bb995c6721816d966fc9e253271260e24dded9474928d5c2a1b2bef00",
            ),
            (
                "us_medicare_claims",
                "208d2077036a6342747c530e092e8d5b04998d15037d7d7ffb4af1ea00ea94f5",
                "9bea062e0355cf3ed4ec3e4758bf2b0da2af697ebe2c9347c70b9ab41661fd7c",
            ),
            (
                "hospital_ehr",
                "8f6c5443a7cc89bd60609b50cd0e84e91abafa04fa34dbe3f552fa76482ee66d",
                "23a7807355ea5e320e677b9f3727ebe940bc13401580e23185596597951ff4a8",
            ),
            (
                "nordic_linked",
                "fefb3e216ba57c0903ff914a7cb1a536db0a28c9af9d4f663604f22e44101c3f",
                "28bf68b0a452ee7caa8fc737a0547b5def4abaa6a173584492cbfbafe88130dc",
            ),
        ];
        let offsets = compute_site_offsets(&sites, &counts, false);
        for (i, &(arch, exp_spec, exp_bio)) in expected_ind.iter().enumerate() {
            let spec = build_network_site_spec(
                arch,
                50,
                derive_site_seed(42, arch),
                offsets[i],
                false,
                "5.4",
                "2016-01-01",
                "2024-12-31",
                1_500,
                25,
                false,
                None,
                false,
                None,
            )
            .unwrap();
            let (_, spec_sha) = spec_canonical_json_and_sha256(&spec).unwrap();
            let eff_bg =
                vocab.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
            let nc_pool = vocab.resolve_negative_control_pool(&spec);
            let bio_sha = bio_spec_sha256(&spec, eff_bg, &nc_pool).unwrap();
            assert_eq!(spec_sha, exp_spec, "independent spec_sha256 mismatch for {arch}");
            assert_eq!(bio_sha, exp_bio, "independent bio_spec_sha256 mismatch for {arch}");
        }

        // Coupled mode exact SHA-256 parity: shared bio_spec_sha256, 5 distinct spec_sha256s
        let shared_bio = "1bbdd7e0c2f501c46557e3422d4bbd093564b68e3d9f27753ddc90899ecf5986";
        let expected_cpl = [
            (
                "eu_gp",
                "235bcde44b5b2a798b5c0509325afd41cbb5757bf5417d3535d1e50c98f5b075",
            ),
            (
                "us_commercial_claims",
                "88bebf7f5118733622b1e9125ec6dfd9e235049f525cc35532c8f4e61cdc3e1e",
            ),
            (
                "us_medicare_claims",
                "46536058693dddcd31e2368421fcaea0b2f5d093cb0d8656ba4ea78b79ce9d4e",
            ),
            (
                "hospital_ehr",
                "04224a716dd730d4e1f80af3337d76ff7aa2c8ccbc84aa3f457ca3f13634879d",
            ),
            (
                "nordic_linked",
                "fb2e1394b248c75912e56fade7006c01ce43e0f6983d91ffc0253e3173282c6c",
            ),
        ];
        for &(arch, exp_spec) in &expected_cpl {
            let spec = build_network_site_spec(
                arch,
                50,
                42,
                0,
                true,
                "5.4",
                "2016-01-01",
                "2024-12-31",
                1_500,
                25,
                false,
                None,
                false,
                None,
            )
            .unwrap();
            let (_, spec_sha) = spec_canonical_json_and_sha256(&spec).unwrap();
            let eff_bg =
                vocab.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
            let nc_pool = vocab.resolve_negative_control_pool(&spec);
            let bio_sha = bio_spec_sha256(&spec, eff_bg, &nc_pool).unwrap();
            assert_eq!(spec_sha, exp_spec, "coupled spec_sha256 mismatch for {arch}");
            assert_eq!(bio_sha, shared_bio, "coupled bio_spec_sha256 mismatch for {arch}");
        }
    }

    #[test]
    fn generate_network_order_independence_and_coupled_bio_invariant() {
        let base = std::env::temp_dir().join(format!(
            "omopsim_network_unit_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        let fwd_sites = vec!["eu_gp".to_string(), "hospital_ehr".to_string()];
        let rev_sites = vec!["hospital_ehr".to_string(), "eu_gp".to_string()];

        let net_fwd = generate_network(
            &base.join("ind_fwd"),
            &fwd_sites,
            &[25, 25],
            "independent",
            "parquet",
            "5.4",
            3_000_000_001,
            "2016-01-01",
            "2024-12-31",
            200,
            None,
            true,
            Some("parquet"),
            Some(1),
        )
        .unwrap();
        let net_rev = generate_network(
            &base.join("ind_rev"),
            &rev_sites,
            &[25, 25],
            "independent",
            "parquet",
            "5.4",
            3_000_000_001,
            "2016-01-01",
            "2024-12-31",
            200,
            None,
            true,
            Some("parquet"),
            Some(1),
        )
        .unwrap();

        // Exact integer tokens in manifest & study.json for >2^31-1 seed
        let manifest_txt = fs::read_to_string(&net_fwd.manifest_path).unwrap();
        assert!(manifest_txt.contains("\"seed\": 3000000001,"));
        let gp_study = fs::read_to_string(base.join("ind_fwd/eu_gp/study.json")).unwrap();
        let ehr_study = fs::read_to_string(base.join("ind_fwd/hospital_ehr/study.json")).unwrap();
        assert!(gp_study.contains("\"seed\": 7687652531335827709,"));
        assert!(ehr_study.contains("\"seed\": 7657372459787962096,"));

        // Order independence across independent runs
        for sid in &fwd_sites {
            let s_fwd = net_fwd.sites.iter().find(|s| &s.site_id == sid).unwrap();
            let s_rev = net_rev.sites.iter().find(|s| &s.site_id == sid).unwrap();
            assert_eq!(s_fwd.seed, s_rev.seed);
            assert_eq!(s_fwd.person_id_offset, s_rev.person_id_offset);
            assert_eq!(s_fwd.spec_sha256, s_rev.spec_sha256);
            assert_eq!(s_fwd.bio_spec_sha256, s_rev.bio_spec_sha256);
            let op_fwd =
                fs::read(base.join("ind_fwd").join(sid).join("parquet/oracle/oracle_person.parquet"))
                    .unwrap();
            let op_rev =
                fs::read(base.join("ind_rev").join(sid).join("parquet/oracle/oracle_person.parquet"))
                    .unwrap();
            assert_eq!(op_fwd, op_rev);
        }

        // Coupled mode: identical bio_spec_sha256 and bit-for-bit identical oracle_person.parquet
        let net_cpl = generate_network(
            &base.join("coupled"),
            &fwd_sites,
            &[25, 25],
            "coupled",
            "parquet",
            "5.4",
            42,
            "2016-01-01",
            "2024-12-31",
            200,
            None,
            true,
            Some("parquet"),
            Some(1),
        )
        .unwrap();
        assert_eq!(net_cpl.sites[0].bio_spec_sha256, net_cpl.sites[1].bio_spec_sha256);
        assert_ne!(net_cpl.sites[0].spec_sha256, net_cpl.sites[1].spec_sha256);
        assert_eq!(net_cpl.sites[0].person_id_offset, 0);
        assert_eq!(net_cpl.sites[1].person_id_offset, 0);
        let op_gp =
            fs::read(base.join("coupled/eu_gp/parquet/oracle/oracle_person.parquet")).unwrap();
        let op_ehr =
            fs::read(base.join("coupled/hospital_ehr/parquet/oracle/oracle_person.parquet"))
                .unwrap();
        assert_eq!(op_gp, op_ehr);

        // Coupled mode with custom clinical/lens options preserves coupled bio invariant
        let net_opts = generate_network_with_options(
            &base.join("coupled_opts"),
            &fwd_sites,
            &[25, 25],
            "coupled",
            "parquet",
            "5.4",
            42,
            "2016-01-01",
            "2024-12-31",
            200,
            None,
            true,
            Some("parquet"),
            Some(1),
            &[],
            NetworkClinicalOptions {
                negative_control_count: 60,
                misclassification: true,
                unmeasured_confounding: Some(0.0),
            },
        )
        .unwrap();
        assert_eq!(net_opts.sites[0].bio_spec_sha256, net_opts.sites[1].bio_spec_sha256);
        assert_ne!(net_opts.sites[0].spec_sha256, net_opts.sites[1].spec_sha256);
        let spec_gp: SimulationSpec = serde_json::from_str(
            &fs::read_to_string(base.join("coupled_opts/eu_gp/study.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(spec_gp.clinical.negative_control_count, 60);
        assert_eq!(spec_gp.clinical.unmeasured_confounding, 0.0);
        assert!(spec_gp.site.misclassification.enabled);

        let _ = fs::remove_dir_all(&base);
    }
}
