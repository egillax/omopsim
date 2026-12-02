//! Canonical `SimulationSpec` schema shared between Python and Rust.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::calendar::parse_iso_date;

pub const SPEC_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_DGP_VERSION: u32 = 2;
pub const MAX_POPULATION_N: usize = 100_000_000;
pub const MAX_CHUNK_SIZE: usize = 10_000_000;

fn default_dgp_version_legacy() -> u32 {
    1
}

fn default_cdm_version() -> String {
    "5.4".to_string()
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SimulationSpec {
    pub schema_version: u32,
    #[serde(default = "default_dgp_version_legacy")]
    pub dgp_version: u32,
    #[serde(default = "default_cdm_version")]
    pub cdm_version: String,
    pub seed: u64,
    pub chunk_size: usize,
    #[serde(default)]
    pub allow_int64_keys: bool,
    pub population: PopulationSpec,
    pub clinical: ClinicalSpec,
    pub site: SiteProfileSpec,
    pub vocab: VocabSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PopulationSpec {
    pub n: usize,
    pub calendar_start: String,
    pub calendar_end: String,
    pub age_dist: String,
    pub female_fraction: f64,
    pub deprivation_std: f64,
    pub age_shift_years: f64,
    #[serde(default)]
    pub latent_shift: [f64; 5],
    #[serde(default)]
    pub person_id_offset: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClinicalCalendarShockSpec {
    pub start_date: String,
    pub end_date: String,
    pub pathway: String,
    #[serde(default = "default_one")]
    pub hazard_multiplier: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PathwayOverrideSpec {
    pub pathway: String,
    pub prevalence_multiplier: f64,
    pub true_log_hr: Option<f64>,
    pub confounding_strength: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClinicalSpec {
    pub model: String,
    pub unmeasured_confounding: f64,
    pub negative_control_count: usize,
    pub background_cloud_size: usize,
    #[serde(default = "default_one")]
    pub baseline_hazard_multiplier: f64,
    #[serde(default)]
    pub chronic_recognition_lag_days: f64,
    #[serde(default)]
    pub calendar_shocks: Vec<ClinicalCalendarShockSpec>,
    pub overrides: Vec<PathwayOverrideSpec>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EtlQuirksSpec {
    pub drop_unit_concept_id: bool,
    pub drop_reference_ranges: bool,
    pub drop_death_table: bool,
    pub truncate_lookback_days: Option<u32>,
    pub day0_outcome_leakage_prob: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MisclassificationSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub rule_out_fp_per_visit_prob: f64,
    #[serde(default)]
    pub reverse_miscode_prob: f64,
    #[serde(default = "default_one")]
    pub ascertainment_scale: f64,
}

impl Default for MisclassificationSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            rule_out_fp_per_visit_prob: 0.0,
            reverse_miscode_prob: 0.0,
            ascertainment_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SiteCalendarShockSpec {
    pub start_date: String,
    pub end_date: String,
    #[serde(default = "default_one")]
    pub visit_rate_multiplier: f64,
    #[serde(default = "default_one")]
    pub ascertainment_multiplier: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SiteProfileSpec {
    pub name: String,
    pub cdm_source_name: String,
    pub observation_mode: String,
    pub median_obs_years: f64,
    pub lab_value_completeness: f64,
    pub inpatient_death_capture: f64,
    pub outpatient_death_capture: f64,
    pub discharge_coding_lag_days: f64,
    pub ltfu_frailty_slope: f64,
    #[serde(default = "default_one")]
    pub baseline_hazard_multiplier: f64,
    #[serde(default)]
    pub staggered_entry_fraction: f64,
    #[serde(default)]
    pub icd_transition_date: Option<String>,
    #[serde(default = "default_one")]
    pub coding_granularity: f64,
    #[serde(default)]
    pub calendar_shocks: Vec<SiteCalendarShockSpec>,
    pub quirks: EtlQuirksSpec,
    #[serde(default)]
    pub misclassification: MisclassificationSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VocabSpec {
    pub tier: String,
    pub path: Option<String>,
    #[serde(default)]
    pub content_sha256: Option<String>,
}

impl SimulationSpec {
    /// Parse and validate a JSON `SimulationSpec`, returning canonical serialized JSON.
    pub fn parse_and_validate(raw_json: &str) -> Result<Self, String> {
        let spec: Self = serde_json::from_str(raw_json)
            .map_err(|e| format!("invalid SimulationSpec JSON: {e}"))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Return `true` when targeting OMOP CDM v5.5.
    #[inline]
    pub fn is_cdm_v55(&self) -> bool {
        self.cdm_version == "5.5"
    }

    /// Resolve the effective Layer-1 baseline hazard multiplier, preferring
    /// `clinical.baseline_hazard_multiplier` while preserving v0.1 backwards compatibility
    /// with the deprecated `site.baseline_hazard_multiplier` field.
    #[inline]
    pub fn effective_baseline_hazard_multiplier(&self) -> f64 {
        if (self.clinical.baseline_hazard_multiplier - 1.0).abs() > 1e-12 {
            self.clinical.baseline_hazard_multiplier
        } else {
            self.site.baseline_hazard_multiplier
        }
    }

    /// Enforce structural invariants before simulation begins.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != SPEC_SCHEMA_VERSION {
            return Err(format!(
                "unsupported schema_version {} (expected {})",
                self.schema_version, SPEC_SCHEMA_VERSION
            ));
        }
        if !matches!(self.dgp_version, 1 | 2) {
            return Err(format!(
                "unsupported dgp_version {} (expected 1 or 2)",
                self.dgp_version
            ));
        }
        if !matches!(self.cdm_version.as_str(), "5.4" | "5.5") {
            return Err(format!(
                "unsupported cdm_version '{}' (expected '5.4' or '5.5')",
                self.cdm_version
            ));
        }
        if self.chunk_size == 0 || self.chunk_size > MAX_CHUNK_SIZE {
            return Err(format!(
                "chunk_size must be in 1..={MAX_CHUNK_SIZE}, got {}",
                self.chunk_size
            ));
        }
        if self.population.n == 0 || self.population.n > MAX_POPULATION_N {
            return Err(format!(
                "population.n must be in 1..={MAX_POPULATION_N}, got {}",
                self.population.n
            ));
        }
        if self.population.person_id_offset < 0 {
            return Err(format!(
                "population.person_id_offset must be >= 0, got {}",
                self.population.person_id_offset
            ));
        }
        let max_pid = self
            .population
            .person_id_offset
            .checked_add(self.population.n as i64)
            .ok_or_else(|| "population.person_id_offset + n overflows i64".to_string())?;
        if !self.allow_int64_keys && max_pid > i64::from(i32::MAX) {
            return Err(format!(
                "person_id_offset ({}) + population.n ({}) = {} exceeds int32 limit ({}); \
                 pass allow_int64_keys=true to opt into 64-bit keys",
                self.population.person_id_offset,
                self.population.n,
                max_pid,
                i32::MAX
            ));
        }
        let cal_start = parse_iso_date(&self.population.calendar_start)?;
        let cal_end = parse_iso_date(&self.population.calendar_end)?;
        if cal_start >= cal_end {
            return Err(format!(
                "population.calendar_start ({}) must precede calendar_end ({})",
                self.population.calendar_start, self.population.calendar_end
            ));
        }
        if !matches!(
            self.population.age_dist.as_str(),
            "general_adult" | "us_adult" | "eu_gp" | "elderly_medicare" | "all_ages"
        ) {
            return Err(format!(
                "unknown population.age_dist '{}'",
                self.population.age_dist
            ));
        }
        if !self.population.female_fraction.is_finite()
            || !(0.0..=1.0).contains(&self.population.female_fraction)
        {
            return Err("population.female_fraction must be finite and in [0.0, 1.0]".to_string());
        }
        if !self.population.deprivation_std.is_finite()
            || !(0.0..=10.0).contains(&self.population.deprivation_std)
        {
            return Err("population.deprivation_std must be finite and in [0.0, 10.0]".to_string());
        }
        if !self.population.age_shift_years.is_finite()
            || !(-50.0..=50.0).contains(&self.population.age_shift_years)
        {
            return Err("population.age_shift_years must be finite and in [-50.0, 50.0]".to_string());
        }
        for (idx, &v) in self.population.latent_shift.iter().enumerate() {
            if !v.is_finite() || !(-5.0..=5.0).contains(&v) {
                return Err(format!(
                    "population.latent_shift[{idx}] must be finite and in [-5.0, 5.0], got {v}"
                ));
            }
        }
        if self.clinical.model != "general_population" {
            return Err(format!(
                "unknown clinical.model '{}'; expected 'general_population'",
                self.clinical.model
            ));
        }
        if self.clinical.negative_control_count > 25 {
            return Err(format!(
                "clinical.negative_control_count must be in 0..=25, got {}",
                self.clinical.negative_control_count
            ));
        }
        if !self.clinical.unmeasured_confounding.is_finite()
            || !(0.0..=15.0).contains(&self.clinical.unmeasured_confounding)
        {
            return Err(
                "clinical.unmeasured_confounding must be finite and in [0.0, 15.0]".to_string(),
            );
        }
        if !self.clinical.baseline_hazard_multiplier.is_finite()
            || self.clinical.baseline_hazard_multiplier <= 0.0
            || self.clinical.baseline_hazard_multiplier > 100.0
        {
            return Err(
                "clinical.baseline_hazard_multiplier must be finite and in (0.0, 100.0]".to_string(),
            );
        }
        if !self.clinical.chronic_recognition_lag_days.is_finite()
            || !(0.0..=730.0).contains(&self.clinical.chronic_recognition_lag_days)
        {
            return Err(
                "clinical.chronic_recognition_lag_days must be finite and in [0.0, 730.0]"
                    .to_string(),
            );
        }
        for sh in &self.clinical.calendar_shocks {
            let s = parse_iso_date(&sh.start_date)?;
            let e = parse_iso_date(&sh.end_date)?;
            if s > e {
                return Err(format!(
                    "clinical.calendar_shocks start_date ({}) must be <= end_date ({})",
                    sh.start_date, sh.end_date
                ));
            }
            if !matches!(
                sh.pathway.as_str(),
                "cardiometabolic_renal"
                    | "afib_stroke"
                    | "oa_nsaid_gibleed"
                    | "depression_mental_health"
                    | "respiratory_infection"
                    | "aging_dementia"
            ) {
                return Err(format!(
                    "unknown clinical.calendar_shocks pathway '{}'",
                    sh.pathway
                ));
            }
            if !sh.hazard_multiplier.is_finite()
                || sh.hazard_multiplier <= 0.0
                || sh.hazard_multiplier > 20.0
            {
                return Err(format!(
                    "clinical.calendar_shocks hazard_multiplier must be finite and in (0.0, 20.0], got {}",
                    sh.hazard_multiplier
                ));
            }
        }
        let mut seen_pathways: HashSet<&str> = HashSet::new();
        for ov in &self.clinical.overrides {
            if !matches!(
                ov.pathway.as_str(),
                "cardiometabolic_renal"
                    | "afib_stroke"
                    | "oa_nsaid_gibleed"
                    | "depression_mental_health"
                    | "respiratory_infection"
                    | "aging_dementia"
            ) {
                return Err(format!("unknown clinical override pathway '{}'", ov.pathway));
            }
            if !seen_pathways.insert(ov.pathway.as_str()) {
                return Err(format!(
                    "duplicate clinical override for pathway '{}'",
                    ov.pathway
                ));
            }
            if !ov.prevalence_multiplier.is_finite()
                || ov.prevalence_multiplier <= 0.0
                || ov.prevalence_multiplier > 100.0
            {
                return Err(format!(
                    "override '{}': prevalence_multiplier must be finite and in (0.0, 100.0]",
                    ov.pathway
                ));
            }
            let supports_causal_override =
                matches!(ov.pathway.as_str(), "oa_nsaid_gibleed" | "afib_stroke");
            if let Some(hr) = ov.true_log_hr {
                if !supports_causal_override {
                    return Err(format!(
                        "override '{}': true_log_hr is only supported for causal pathways \
                         'oa_nsaid_gibleed' and 'afib_stroke'",
                        ov.pathway
                    ));
                }
                if !hr.is_finite() || !(-15.0..=15.0).contains(&hr) {
                    return Err(format!(
                        "override '{}': true_log_hr must be finite and in [-15.0, 15.0]",
                        ov.pathway
                    ));
                }
            }
            if let Some(cs) = ov.confounding_strength {
                if !supports_causal_override {
                    return Err(format!(
                        "override '{}': confounding_strength is only supported for causal pathways \
                         'oa_nsaid_gibleed' and 'afib_stroke'",
                        ov.pathway
                    ));
                }
                if !cs.is_finite() || !(0.0..=15.0).contains(&cs) {
                    return Err(format!(
                        "override '{}': confounding_strength must be finite and in [0.0, 15.0]",
                        ov.pathway
                    ));
                }
            }
        }
        if self.site.name.trim().is_empty() {
            return Err("site.name must be non-empty".to_string());
        }
        if self.site.cdm_source_name.trim().is_empty() {
            return Err("site.cdm_source_name must be non-empty".to_string());
        }
        if !matches!(
            self.site.observation_mode.as_str(),
            "registration" | "enrollment" | "open_world_encounter" | "linked_registry"
        ) {
            return Err(format!(
                "unknown site.observation_mode '{}'",
                self.site.observation_mode
            ));
        }
        if !self.site.median_obs_years.is_finite()
            || !(0.05..=200.0).contains(&self.site.median_obs_years)
        {
            return Err("site.median_obs_years must be finite and in [0.05, 200.0]".to_string());
        }
        if !self.site.lab_value_completeness.is_finite()
            || !(0.0..=1.0).contains(&self.site.lab_value_completeness)
        {
            return Err("site.lab_value_completeness must be finite and in [0.0, 1.0]".to_string());
        }
        if !self.site.inpatient_death_capture.is_finite()
            || !self.site.outpatient_death_capture.is_finite()
            || !(0.0..=1.0).contains(&self.site.inpatient_death_capture)
            || !(0.0..=1.0).contains(&self.site.outpatient_death_capture)
        {
            return Err("site death capture probabilities must be finite and in [0.0, 1.0]".to_string());
        }
        if !self.site.discharge_coding_lag_days.is_finite()
            || self.site.discharge_coding_lag_days < 0.0
        {
            return Err("site.discharge_coding_lag_days must be finite and >= 0.0".to_string());
        }
        if !self.site.ltfu_frailty_slope.is_finite()
            || !(-15.0..=15.0).contains(&self.site.ltfu_frailty_slope)
        {
            return Err("site.ltfu_frailty_slope must be finite and in [-15.0, 15.0]".to_string());
        }
        if !self.site.baseline_hazard_multiplier.is_finite()
            || self.site.baseline_hazard_multiplier <= 0.0
            || self.site.baseline_hazard_multiplier > 100.0
        {
            return Err(
                "site.baseline_hazard_multiplier must be finite and in (0.0, 100.0]".to_string(),
            );
        }
        if (self.clinical.baseline_hazard_multiplier - 1.0).abs() > 1e-12
            && (self.site.baseline_hazard_multiplier - 1.0).abs() > 1e-12
            && (self.clinical.baseline_hazard_multiplier - self.site.baseline_hazard_multiplier)
                .abs()
                > 1e-12
        {
            return Err(format!(
                "conflicting baseline_hazard_multiplier on clinical ({}) and deprecated site ({})",
                self.clinical.baseline_hazard_multiplier, self.site.baseline_hazard_multiplier
            ));
        }
        if !self.site.quirks.day0_outcome_leakage_prob.is_finite()
            || !(0.0..=1.0).contains(&self.site.quirks.day0_outcome_leakage_prob)
        {
            return Err(
                "site.quirks.day0_outcome_leakage_prob must be finite and in [0.0, 1.0]".to_string(),
            );
        }
        let mc = &self.site.misclassification;
        if !mc.rule_out_fp_per_visit_prob.is_finite()
            || !(0.0..=0.5).contains(&mc.rule_out_fp_per_visit_prob)
        {
            return Err(
                "site.misclassification.rule_out_fp_per_visit_prob must be finite and in [0.0, 0.5]"
                    .to_string(),
            );
        }
        if !mc.reverse_miscode_prob.is_finite() || !(0.0..=0.5).contains(&mc.reverse_miscode_prob) {
            return Err(
                "site.misclassification.reverse_miscode_prob must be finite and in [0.0, 0.5]"
                    .to_string(),
            );
        }
        if !mc.ascertainment_scale.is_finite()
            || mc.ascertainment_scale <= 0.0
            || mc.ascertainment_scale > 2.0
        {
            return Err(
                "site.misclassification.ascertainment_scale must be finite and in (0.0, 2.0]"
                    .to_string(),
            );
        }
        if !self.site.staggered_entry_fraction.is_finite()
            || !(0.0..=0.95).contains(&self.site.staggered_entry_fraction)
        {
            return Err(
                "site.staggered_entry_fraction must be finite and in [0.0, 0.95]".to_string(),
            );
        }
        if let Some(ref icd_dt) = self.site.icd_transition_date {
            parse_iso_date(icd_dt)?;
        }
        if !self.site.coding_granularity.is_finite()
            || !(0.0..=2.0).contains(&self.site.coding_granularity)
        {
            return Err("site.coding_granularity must be finite and in [0.0, 2.0]".to_string());
        }
        for sh in &self.site.calendar_shocks {
            let s = parse_iso_date(&sh.start_date)?;
            let e = parse_iso_date(&sh.end_date)?;
            if s > e {
                return Err(format!(
                    "site.calendar_shocks start_date ({}) must be <= end_date ({})",
                    sh.start_date, sh.end_date
                ));
            }
            if !sh.visit_rate_multiplier.is_finite()
                || !(0.0..=5.0).contains(&sh.visit_rate_multiplier)
            {
                return Err(format!(
                    "site.calendar_shocks visit_rate_multiplier must be finite and in [0.0, 5.0], got {}",
                    sh.visit_rate_multiplier
                ));
            }
            if !sh.ascertainment_multiplier.is_finite()
                || !(0.05..=2.0).contains(&sh.ascertainment_multiplier)
            {
                return Err(format!(
                    "site.calendar_shocks ascertainment_multiplier must be finite and in [0.05, 2.0], got {}",
                    sh.ascertainment_multiplier
                ));
            }
        }
        match self.vocab.tier.as_str() {
            "core" => {}
            "athena" => {
                if self.vocab.path.as_deref().unwrap_or("").trim().is_empty() {
                    return Err("vocab.tier 'athena' requires a non-empty vocab.path".to_string());
                }
            }
            other => {
                return Err(format!(
                    "unknown vocab.tier '{other}'; expected 'core' or 'athena'"
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_spec() -> SimulationSpec {
        SimulationSpec {
            schema_version: SPEC_SCHEMA_VERSION,
            dgp_version: DEFAULT_DGP_VERSION,
            cdm_version: "5.4".to_string(),
            seed: 42,
            chunk_size: 8192,
            allow_int64_keys: false,
            population: PopulationSpec {
                n: 1000,
                calendar_start: "2016-01-01".to_string(),
                calendar_end: "2024-12-31".to_string(),
                age_dist: "general_adult".to_string(),
                female_fraction: 0.51,
                deprivation_std: 1.0,
                age_shift_years: 0.0,
                latent_shift: [0.0; 5],
                person_id_offset: 0,
            },
            clinical: ClinicalSpec {
                model: "general_population".to_string(),
                unmeasured_confounding: 0.5,
                negative_control_count: 25,
                background_cloud_size: 1500,
                baseline_hazard_multiplier: 1.0,
                chronic_recognition_lag_days: 0.0,
                calendar_shocks: vec![],
                overrides: vec![],
            },
            site: SiteProfileSpec {
                name: "gp".to_string(),
                cdm_source_name: "omopsim_gp".to_string(),
                observation_mode: "registration".to_string(),
                median_obs_years: 9.0,
                lab_value_completeness: 0.85,
                inpatient_death_capture: 0.90,
                outpatient_death_capture: 0.80,
                discharge_coding_lag_days: 14.0,
                ltfu_frailty_slope: 0.15,
                baseline_hazard_multiplier: 1.0,
                staggered_entry_fraction: 0.0,
                icd_transition_date: None,
                coding_granularity: 1.0,
                calendar_shocks: vec![],
                quirks: EtlQuirksSpec {
                    drop_unit_concept_id: false,
                    drop_reference_ranges: false,
                    drop_death_table: false,
                    truncate_lookback_days: None,
                    day0_outcome_leakage_prob: 0.0,
                },
                misclassification: MisclassificationSpec::default(),
            },
            vocab: VocabSpec {
                tier: "core".to_string(),
                path: None,
                content_sha256: None,
            },
        }
    }

    #[test]
    fn roundtrip_and_validate_ok() {
        let spec = sample_spec();
        let json = serde_json::to_string(&spec).unwrap();
        let parsed = SimulationSpec::parse_and_validate(&json).unwrap();
        assert_eq!(parsed, spec);
    }

    #[test]
    fn rejects_zero_population() {
        let mut spec = sample_spec();
        spec.population.n = 0;
        assert!(spec.validate().is_err());
    }

    #[test]
    fn accepts_v55_and_rejects_unknown_cdm_version() {
        let mut spec = sample_spec();
        spec.cdm_version = "5.5".to_string();
        assert!(spec.validate().is_ok());
        assert!(spec.is_cdm_v55());

        spec.cdm_version = "5.3".to_string();
        assert!(spec.validate().is_err());
    }
}
