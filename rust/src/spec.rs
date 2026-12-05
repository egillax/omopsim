//! Canonical `SimulationSpec` schema shared between Python and Rust.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::calendar::parse_iso_date;

pub const SPEC_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_DGP_VERSION: u32 = 3;
pub const MAX_POPULATION_N: usize = 100_000_000;
pub const MAX_CHUNK_SIZE: usize = 10_000_000;
pub const MAX_NEGATIVE_CONTROLS: usize = 60;

fn default_dgp_version() -> u32 {
    DEFAULT_DGP_VERSION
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
    #[serde(default = "default_dgp_version")]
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

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DrugUtilizationSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub acei_to_arb_switch_prob: f64,
    #[serde(default)]
    pub warfarin_to_doac_switch_prob: f64,
    #[serde(default)]
    pub metformin_titration_prob: f64,
    #[serde(default)]
    pub statin_titration_prob: f64,
    #[serde(default)]
    pub stockpiling_prob: f64,
    #[serde(default = "default_one")]
    pub gap_noise_scale: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub htn_discontinuation_annual_rate: f64,
}

impl Default for DrugUtilizationSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            acei_to_arb_switch_prob: 0.0,
            warfarin_to_doac_switch_prob: 0.0,
            metformin_titration_prob: 0.0,
            statin_titration_prob: 0.0,
            stockpiling_prob: 0.0,
            gap_noise_scale: 1.0,
            htn_discontinuation_annual_rate: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SccsScenarioSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_one")]
    pub true_irr: f64,
    #[serde(default = "default_sccs_exp_rate")]
    pub exposure_annual_rate: f64,
    #[serde(default = "default_sccs_out_rate")]
    pub baseline_outcome_annual_rate: f64,
    #[serde(default = "default_sccs_exp_dur")]
    pub exposure_duration_days: i32,
    #[serde(default = "default_sccs_exp_gap")]
    pub exposure_min_gap_days: i32,
    #[serde(default = "default_sccs_rw_start")]
    pub risk_window_start_days: i32,
    #[serde(default = "default_sccs_rw_end")]
    pub risk_window_end_days: i32,
    #[serde(default = "default_sccs_refractory")]
    pub refractory_days: i32,
    #[serde(default)]
    pub seasonality_amp_exposure: f64,
    #[serde(default)]
    pub seasonality_amp_outcome: f64,
    #[serde(default = "default_sccs_peak")]
    pub seasonality_peak_day: f64,
    #[serde(default)]
    pub event_exposure_deferral_days: i32,
    #[serde(default = "default_one")]
    pub event_exposure_deferral_rr: f64,
    #[serde(default = "default_one")]
    pub post_event_contraindication_rr: f64,
    #[serde(default)]
    pub post_event_mortality_log_hr: f64,
    #[serde(default = "default_sccs_mort_days")]
    pub post_event_mortality_days: i32,
    #[serde(default = "default_sccs_exp_drug")]
    pub exposure_drug_concept_id: i32,
    #[serde(default = "default_sccs_exp_ingr")]
    pub exposure_ingredient_concept_id: i32,
    #[serde(default = "default_sccs_out_cid")]
    pub outcome_concept_id: i32,
}

fn default_sccs_exp_rate() -> f64 {
    0.30
}
fn default_sccs_out_rate() -> f64 {
    0.0025
}
fn default_sccs_exp_dur() -> i32 {
    14
}
fn default_sccs_exp_gap() -> i32 {
    30
}
fn default_sccs_rw_start() -> i32 {
    1
}
fn default_sccs_rw_end() -> i32 {
    28
}
fn default_sccs_refractory() -> i32 {
    7
}
fn default_sccs_peak() -> f64 {
    15.0
}
fn default_sccs_mort_days() -> i32 {
    30
}
fn default_sccs_exp_drug() -> i32 {
    crate::biology::DRUG_PREDNISONE.0
}
fn default_sccs_exp_ingr() -> i32 {
    crate::biology::DRUG_PREDNISONE.1
}
fn default_sccs_out_cid() -> i32 {
    4_245_975
}

impl Default for SccsScenarioSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            true_irr: 1.0,
            exposure_annual_rate: default_sccs_exp_rate(),
            baseline_outcome_annual_rate: default_sccs_out_rate(),
            exposure_duration_days: default_sccs_exp_dur(),
            exposure_min_gap_days: default_sccs_exp_gap(),
            risk_window_start_days: default_sccs_rw_start(),
            risk_window_end_days: default_sccs_rw_end(),
            refractory_days: default_sccs_refractory(),
            seasonality_amp_exposure: 0.0,
            seasonality_amp_outcome: 0.0,
            seasonality_peak_day: default_sccs_peak(),
            event_exposure_deferral_days: 0,
            event_exposure_deferral_rr: 1.0,
            post_event_contraindication_rr: 1.0,
            post_event_mortality_log_hr: 0.0,
            post_event_mortality_days: default_sccs_mort_days(),
            exposure_drug_concept_id: default_sccs_exp_drug(),
            exposure_ingredient_concept_id: default_sccs_exp_ingr(),
            outcome_concept_id: default_sccs_out_cid(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NonlinearHazardSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_hba1c_hinge")]
    pub hba1c_hinge_coef: f64,
    #[serde(default = "default_sbp_hinge")]
    pub sbp_hinge_coef: f64,
    #[serde(default = "default_egfr_hinge")]
    pub egfr_hinge_coef: f64,
    #[serde(default = "default_nl_inter")]
    pub interaction_coef: f64,
}

fn default_hba1c_hinge() -> f64 {
    0.28
}
fn default_sbp_hinge() -> f64 {
    0.14
}
fn default_egfr_hinge() -> f64 {
    0.25
}
fn default_nl_inter() -> f64 {
    0.08
}

impl Default for NonlinearHazardSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            hba1c_hinge_coef: default_hba1c_hinge(),
            sbp_hinge_coef: default_sbp_hinge(),
            egfr_hinge_coef: default_egfr_hinge(),
            interaction_coef: default_nl_inter(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalScenarioSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_causal_pathway")]
    pub pathway: String,
    #[serde(default)]
    pub early_log_hr: Option<f64>,
    #[serde(default)]
    pub late_log_hr: Option<f64>,
    #[serde(default = "default_changepoint")]
    pub changepoint_days: i32,
    #[serde(default)]
    pub hte_age_slope: f64,
    #[serde(default)]
    pub hte_female_shift: f64,
    #[serde(default)]
    pub hte_u1_slope: f64,
    #[serde(default)]
    pub hte_ulcer_shift: f64,
}

fn default_causal_pathway() -> String {
    "oa_nsaid_gibleed".to_string()
}
fn default_changepoint() -> i32 {
    90
}

impl Default for CausalScenarioSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            pathway: default_causal_pathway(),
            early_log_hr: None,
            late_log_hr: None,
            changepoint_days: default_changepoint(),
            hte_age_slope: 0.0,
            hte_female_shift: 0.0,
            hte_u1_slope: 0.0,
            hte_ulcer_shift: 0.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CustomTcoSpec {
    pub name: String,
    pub target_drug_concept_id: i32,
    pub target_ingredient_concept_id: i32,
    pub comparator_drug_concept_id: i32,
    pub comparator_ingredient_concept_id: i32,
    pub outcome_concept_id: i32,
    #[serde(default = "default_tco_init_rate")]
    pub initiation_annual_rate: f64,
    #[serde(default)]
    pub propensity_intercept: f64,
    #[serde(default)]
    pub propensity_age_coef: f64,
    #[serde(default)]
    pub propensity_u1_coef: f64,
    #[serde(default)]
    pub propensity_u_unobs_coef: f64,
    #[serde(default = "default_tco_out_rate")]
    pub baseline_outcome_annual_rate: f64,
    #[serde(default)]
    pub outcome_age_coef: f64,
    #[serde(default)]
    pub outcome_u1_coef: f64,
    #[serde(default)]
    pub outcome_u_unobs_coef: f64,
    #[serde(default)]
    pub true_log_hr: f64,
    #[serde(default)]
    pub early_log_hr: Option<f64>,
    #[serde(default)]
    pub late_log_hr: Option<f64>,
    #[serde(default = "default_changepoint")]
    pub changepoint_days: i32,
    #[serde(default)]
    pub hte_age_slope: f64,
    #[serde(default)]
    pub hte_female_shift: f64,
    #[serde(default = "default_tco_stop_rate")]
    pub treatment_stop_annual_rate: f64,
}

fn default_tco_init_rate() -> f64 {
    0.12
}
fn default_tco_out_rate() -> f64 {
    0.02
}
fn default_tco_stop_rate() -> f64 {
    0.50
}

/// Declarative drug-to-outcome causal effect multiplying the active-exposure hazard of
/// `outcome_concept_id` (`0` = all-cause death; `> 0` = OMOP standard `condition_concept_id`)
/// by `exp(log_hr)` whenever a patient is actively exposed to `ingredient_concept_id`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DrugOutcomeEffectSpec {
    pub ingredient_concept_id: i32,
    pub outcome_concept_id: i32,
    pub log_hr: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline_annual_rate: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClinicalSpec {
    pub model: String,
    pub unmeasured_confounding: f64,
    pub negative_control_count: usize,
    #[serde(default)]
    pub negative_control_concepts: Option<Vec<i32>>,
    #[serde(default = "default_one")]
    pub negative_control_rate_scale: f64,
    pub background_cloud_size: usize,
    #[serde(default = "default_one")]
    pub baseline_hazard_multiplier: f64,
    #[serde(default)]
    pub chronic_recognition_lag_days: f64,
    #[serde(default)]
    pub calendar_shocks: Vec<ClinicalCalendarShockSpec>,
    #[serde(default)]
    pub drug_utilization: DrugUtilizationSpec,
    #[serde(default)]
    pub sccs: SccsScenarioSpec,
    #[serde(default)]
    pub nonlinear_hazards: NonlinearHazardSpec,
    #[serde(default)]
    pub causal_scenario: CausalScenarioSpec,
    #[serde(default)]
    pub custom_tcos: Vec<CustomTcoSpec>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub effects: Vec<DrugOutcomeEffectSpec>,
    pub overrides: Vec<PathwayOverrideSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub background_cluster_strength: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prescribing_shift: Option<[f64; 4]>,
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rule_out_repeat_prob: Option<f64>,
}

impl Default for MisclassificationSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            rule_out_fp_per_visit_prob: 0.0,
            reverse_miscode_prob: 0.0,
            ascertainment_scale: 1.0,
            rule_out_repeat_prob: None,
        }
    }
}

/// Optional 10-element Layer-2 observation-process log-hazard/log-rate weights over
/// `[age_z, u1, u2, u3, u4, u5, deprivation, care_seeking, comorbidity_z, u_unobs]`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ObservationWeightsSpec {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ltfu: Option<[f64; 10]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub visit: Option<[f64; 10]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lab_order: Option<[f64; 10]>,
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
pub struct InpatientSpec {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub inpatient_mar_enabled: bool,
    #[serde(default = "default_true")]
    pub daily_ip_labs_enabled: bool,
    #[serde(default = "default_true")]
    pub readmission_30d_enabled: bool,
    #[serde(default = "default_one")]
    pub readmission_30d_rate_multiplier: f64,
}

fn default_true() -> bool {
    true
}

impl Default for InpatientSpec {
    fn default() -> Self {
        Self {
            enabled: false,
            inpatient_mar_enabled: true,
            daily_ip_labs_enabled: true,
            readmission_30d_enabled: true,
            readmission_30d_rate_multiplier: 1.0,
        }
    }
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
    #[serde(default)]
    pub inpatient: InpatientSpec,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observation_weights: Option<ObservationWeightsSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub er_visit_rate_scale: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture_race_ethnicity: Option<bool>,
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
        if self.dgp_version != DEFAULT_DGP_VERSION {
            return Err(format!(
                "unsupported dgp_version {}; only dgp_version={DEFAULT_DGP_VERSION} is supported",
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
            "general_adult"
                | "us_adult"
                | "us_commercial"
                | "eu_gp"
                | "elderly_medicare"
                | "all_ages"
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
        if self.clinical.negative_control_count > MAX_NEGATIVE_CONTROLS {
            return Err(format!(
                "clinical.negative_control_count must be in 0..={MAX_NEGATIVE_CONTROLS}, got {}",
                self.clinical.negative_control_count
            ));
        }
        if let Some(ref nc_ids) = self.clinical.negative_control_concepts {
            if nc_ids.len() > MAX_NEGATIVE_CONTROLS {
                return Err(format!(
                    "clinical.negative_control_concepts length {} exceeds max {MAX_NEGATIVE_CONTROLS}",
                    nc_ids.len()
                ));
            }
            let mut seen_nc: HashSet<i32> = HashSet::new();
            for &cid in nc_ids {
                if cid <= 0 {
                    return Err(format!(
                        "clinical.negative_control_concepts must contain positive concept IDs, got {cid}"
                    ));
                }
                if matches!(cid, 192_671 | 443_454 | 312_327) {
                    return Err(format!(
                        "clinical.negative_control_concepts cannot contain primary outcome concept_id {cid}"
                    ));
                }
                if !seen_nc.insert(cid) {
                    return Err(format!(
                        "duplicate concept_id {cid} in clinical.negative_control_concepts"
                    ));
                }
            }
        }
        if !self.clinical.negative_control_rate_scale.is_finite()
            || !(0.1..=10.0).contains(&self.clinical.negative_control_rate_scale)
        {
            return Err(
                "clinical.negative_control_rate_scale must be finite and in [0.1, 10.0]".to_string(),
            );
        }
        let dus = &self.clinical.drug_utilization;
        for (lbl, p) in [
            ("acei_to_arb_switch_prob", dus.acei_to_arb_switch_prob),
            ("warfarin_to_doac_switch_prob", dus.warfarin_to_doac_switch_prob),
            ("metformin_titration_prob", dus.metformin_titration_prob),
            ("statin_titration_prob", dus.statin_titration_prob),
            ("stockpiling_prob", dus.stockpiling_prob),
        ] {
            if !p.is_finite() || !(0.0..=1.0).contains(&p) {
                return Err(format!(
                    "clinical.drug_utilization.{lbl} must be finite and in [0.0, 1.0], got {p}"
                ));
            }
        }
        if !dus.gap_noise_scale.is_finite() || !(0.1..=5.0).contains(&dus.gap_noise_scale) {
            return Err(
                "clinical.drug_utilization.gap_noise_scale must be finite and in [0.1, 5.0]"
                    .to_string(),
            );
        }
        if !dus.htn_discontinuation_annual_rate.is_finite()
            || !(0.0..=5.0).contains(&dus.htn_discontinuation_annual_rate)
        {
            return Err(
                "clinical.drug_utilization.htn_discontinuation_annual_rate must be finite and in [0.0, 5.0]"
                    .to_string(),
            );
        }
        let sc = &self.clinical.sccs;
        if !sc.true_irr.is_finite() || !(0.05..=50.0).contains(&sc.true_irr) {
            return Err("clinical.sccs.true_irr must be finite and in [0.05, 50.0]".to_string());
        }
        if !sc.exposure_annual_rate.is_finite() || !(0.0..=10.0).contains(&sc.exposure_annual_rate) {
            return Err(
                "clinical.sccs.exposure_annual_rate must be finite and in [0.0, 10.0]".to_string(),
            );
        }
        if !sc.baseline_outcome_annual_rate.is_finite()
            || !(0.0..=2.0).contains(&sc.baseline_outcome_annual_rate)
        {
            return Err(
                "clinical.sccs.baseline_outcome_annual_rate must be finite and in [0.0, 2.0]"
                    .to_string(),
            );
        }
        if !(1..=60).contains(&sc.exposure_duration_days) {
            return Err(
                "clinical.sccs.exposure_duration_days must be in 1..=60 (DQD safe)".to_string(),
            );
        }
        if !(0..=365).contains(&sc.exposure_min_gap_days) {
            return Err("clinical.sccs.exposure_min_gap_days must be in 0..=365".to_string());
        }
        if sc.risk_window_start_days < 0 || sc.risk_window_end_days < sc.risk_window_start_days
            || sc.risk_window_end_days > 365
        {
            return Err(
                "clinical.sccs risk_window_start_days..=risk_window_end_days must satisfy 0 <= start <= end <= 365"
                    .to_string(),
            );
        }
        if !(0..=90).contains(&sc.refractory_days) {
            return Err("clinical.sccs.refractory_days must be in 0..=90".to_string());
        }
        if !sc.seasonality_amp_exposure.is_finite()
            || !(-2.5..=2.5).contains(&sc.seasonality_amp_exposure)
            || !sc.seasonality_amp_outcome.is_finite()
            || !(-2.5..=2.5).contains(&sc.seasonality_amp_outcome)
            || !sc.seasonality_peak_day.is_finite()
            || !(0.0..=366.0).contains(&sc.seasonality_peak_day)
        {
            return Err(
                "clinical.sccs seasonality amplitudes must be in [-2.5, 2.5] and peak_day in [0, 366]"
                    .to_string(),
            );
        }
        if !(0..=180).contains(&sc.event_exposure_deferral_days) {
            return Err(
                "clinical.sccs.event_exposure_deferral_days must be in 0..=180".to_string(),
            );
        }
        if !sc.event_exposure_deferral_rr.is_finite()
            || !(0.0..=5.0).contains(&sc.event_exposure_deferral_rr)
            || !sc.post_event_contraindication_rr.is_finite()
            || !(0.0..=5.0).contains(&sc.post_event_contraindication_rr)
        {
            return Err(
                "clinical.sccs deferral/contraindication RRs must be finite and in [0.0, 5.0]"
                    .to_string(),
            );
        }
        if !sc.post_event_mortality_log_hr.is_finite()
            || !(-5.0..=8.0).contains(&sc.post_event_mortality_log_hr)
            || !(0..=365).contains(&sc.post_event_mortality_days)
        {
            return Err(
                "clinical.sccs post_event_mortality_log_hr in [-5, 8] and days in 0..=365"
                    .to_string(),
            );
        }
        if sc.exposure_drug_concept_id <= 0
            || sc.exposure_ingredient_concept_id <= 0
            || sc.outcome_concept_id <= 0
        {
            return Err("clinical.sccs concept IDs must be positive integers".to_string());
        }
        let nl = &self.clinical.nonlinear_hazards;
        if !nl.hba1c_hinge_coef.is_finite()
            || !(0.0..=2.0).contains(&nl.hba1c_hinge_coef)
            || !nl.sbp_hinge_coef.is_finite()
            || !(0.0..=2.0).contains(&nl.sbp_hinge_coef)
            || !nl.egfr_hinge_coef.is_finite()
            || !(0.0..=2.0).contains(&nl.egfr_hinge_coef)
            || !nl.interaction_coef.is_finite()
            || !(-2.0..=2.0).contains(&nl.interaction_coef)
        {
            return Err("clinical.nonlinear_hazards coefficients out of bounds".to_string());
        }
        let cs = &self.clinical.causal_scenario;
        if !matches!(cs.pathway.as_str(), "oa_nsaid_gibleed" | "afib_stroke") {
            return Err(format!(
                "clinical.causal_scenario.pathway '{}' must be 'oa_nsaid_gibleed' or 'afib_stroke'",
                cs.pathway
            ));
        }
        if !(1..=3650).contains(&cs.changepoint_days) {
            return Err(
                "clinical.causal_scenario.changepoint_days must be in 1..=3650".to_string(),
            );
        }
        for opt in [cs.early_log_hr, cs.late_log_hr].into_iter().flatten() {
            if !opt.is_finite() || !(-10.0..=10.0).contains(&opt) {
                return Err("clinical.causal_scenario log_hr must be in [-10, 10]".to_string());
            }
        }
        for v in [
            cs.hte_age_slope,
            cs.hte_female_shift,
            cs.hte_u1_slope,
            cs.hte_ulcer_shift,
        ] {
            if !v.is_finite() || !(-5.0..=5.0).contains(&v) {
                return Err("clinical.causal_scenario HTE modifier must be in [-5, 5]".to_string());
            }
        }
        if self.clinical.custom_tcos.len() > 16 {
            return Err("clinical.custom_tcos supports at most 16 custom pathways".to_string());
        }
        let mut seen_tcos: HashSet<&str> = HashSet::new();
        for tco in &self.clinical.custom_tcos {
            let bytes = tco.name.as_bytes();
            if bytes.is_empty()
                || bytes.len() > 48
                || !bytes[0].is_ascii_lowercase()
                || !bytes
                    .iter()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || *b == b'_')
            {
                return Err(format!(
                    "custom_tco name '{}' must match ^[a-z][a-z0-9_]{{0,47}}$",
                    tco.name
                ));
            }
            if !seen_tcos.insert(tco.name.as_str()) {
                return Err(format!("duplicate custom_tco name '{}'", tco.name));
            }
            if tco.target_drug_concept_id <= 0
                || tco.target_ingredient_concept_id <= 0
                || tco.comparator_drug_concept_id <= 0
                || tco.comparator_ingredient_concept_id <= 0
                || tco.outcome_concept_id <= 0
            {
                return Err(format!(
                    "custom_tco '{}': all concept IDs must be positive",
                    tco.name
                ));
            }
            if tco.target_ingredient_concept_id == tco.comparator_ingredient_concept_id {
                return Err(format!(
                    "custom_tco '{}': target and comparator ingredient_concept_id must differ",
                    tco.name
                ));
            }
            if !tco.initiation_annual_rate.is_finite()
                || !(0.0..=5.0).contains(&tco.initiation_annual_rate)
                || !tco.baseline_outcome_annual_rate.is_finite()
                || !(0.0..=5.0).contains(&tco.baseline_outcome_annual_rate)
                || !tco.treatment_stop_annual_rate.is_finite()
                || !(0.0..=10.0).contains(&tco.treatment_stop_annual_rate)
                || !tco.true_log_hr.is_finite()
                || !(-10.0..=10.0).contains(&tco.true_log_hr)
                || !(1..=3650).contains(&tco.changepoint_days)
            {
                return Err(format!(
                    "custom_tco '{}': invalid rate, true_log_hr, or changepoint_days",
                    tco.name
                ));
            }
            for opt in [tco.early_log_hr, tco.late_log_hr].into_iter().flatten() {
                if !opt.is_finite() || !(-10.0..=10.0).contains(&opt) {
                    return Err(format!(
                        "custom_tco '{}': early/late log_hr must be in [-10, 10]",
                        tco.name
                    ));
                }
            }
            for coef in [
                tco.propensity_intercept,
                tco.propensity_age_coef,
                tco.propensity_u1_coef,
                tco.propensity_u_unobs_coef,
                tco.outcome_age_coef,
                tco.outcome_u1_coef,
                tco.outcome_u_unobs_coef,
                tco.hte_age_slope,
                tco.hte_female_shift,
            ] {
                if !coef.is_finite() || !(-5.0..=5.0).contains(&coef) {
                    return Err(format!(
                        "custom_tco '{}': propensity/outcome/HTE coefficients must be finite and in [-5, 5]",
                        tco.name
                    ));
                }
            }
        }
        if self.clinical.effects.len() > 64 {
            return Err("clinical.effects supports at most 64 drug-outcome effects".to_string());
        }
        let mut seen_effects: HashSet<(i32, i32)> = HashSet::new();
        for eff in &self.clinical.effects {
            if eff.ingredient_concept_id <= 0 {
                return Err(format!(
                    "clinical.effects ingredient_concept_id must be positive, got {}",
                    eff.ingredient_concept_id
                ));
            }
            if eff.outcome_concept_id < 0 {
                return Err(format!(
                    "clinical.effects outcome_concept_id must be >= 0 (0 = death), got {}",
                    eff.outcome_concept_id
                ));
            }
            if !seen_effects.insert((eff.ingredient_concept_id, eff.outcome_concept_id)) {
                return Err(format!(
                    "duplicate clinical.effects pair (ingredient={}, outcome={})",
                    eff.ingredient_concept_id, eff.outcome_concept_id
                ));
            }
            if !eff.log_hr.is_finite() || !(-10.0..=10.0).contains(&eff.log_hr) {
                return Err(format!(
                    "clinical.effects log_hr must be finite and in [-10, 10], got {}",
                    eff.log_hr
                ));
            }
            if let Some(r) = eff.baseline_annual_rate {
                if !r.is_finite() || r <= 0.0 || r > 5.0 {
                    return Err(format!(
                        "clinical.effects baseline_annual_rate must be finite and in (0, 5], got {r}"
                    ));
                }
            }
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
        if let Some(bcs) = self.clinical.background_cluster_strength {
            if !bcs.is_finite() || !(0.0..=2.0).contains(&bcs) {
                return Err(format!(
                    "clinical.background_cluster_strength must be finite and in [0.0, 2.0], got {bcs}"
                ));
            }
        }
        if let Some(ps) = self.clinical.prescribing_shift {
            for (idx, &v) in ps.iter().enumerate() {
                if !v.is_finite() || !(-5.0..=5.0).contains(&v) {
                    return Err(format!(
                        "clinical.prescribing_shift[{idx}] must be finite and in [-5.0, 5.0], got {v}"
                    ));
                }
            }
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
            || !(0.05..=2.0).contains(&mc.ascertainment_scale)
        {
            return Err(
                "site.misclassification.ascertainment_scale must be finite and in [0.05, 2.0]"
                    .to_string(),
            );
        }
        if let Some(rp) = mc.rule_out_repeat_prob {
            if !rp.is_finite() || !(0.0..=0.8).contains(&rp) {
                return Err(format!(
                    "site.misclassification.rule_out_repeat_prob must be finite and in [0.0, 0.8], got {rp}"
                ));
            }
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
        let ip = &self.site.inpatient;
        if !ip.readmission_30d_rate_multiplier.is_finite()
            || !(0.0..=5.0).contains(&ip.readmission_30d_rate_multiplier)
        {
            return Err(format!(
                "site.inpatient.readmission_30d_rate_multiplier must be finite and in [0.0, 5.0], got {}",
                ip.readmission_30d_rate_multiplier
            ));
        }
        if let Some(ref ow) = self.site.observation_weights {
            for (lbl, opt) in [
                ("ltfu", ow.ltfu),
                ("visit", ow.visit),
                ("lab_order", ow.lab_order),
            ] {
                if let Some(arr) = opt {
                    for (idx, &w) in arr.iter().enumerate() {
                        if !w.is_finite() || !(-5.0..=5.0).contains(&w) {
                            return Err(format!(
                                "site.observation_weights.{lbl}[{idx}] must be finite and in [-5.0, 5.0], got {w}"
                            ));
                        }
                    }
                }
            }
        }
        if let Some(er_s) = self.site.er_visit_rate_scale {
            if !er_s.is_finite() || !(0.0..=5.0).contains(&er_s) {
                return Err(format!(
                    "site.er_visit_rate_scale must be finite and in [0.0, 5.0], got {er_s}"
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
                negative_control_concepts: None,
                negative_control_rate_scale: 1.0,
                background_cloud_size: 1500,
                baseline_hazard_multiplier: 1.0,
                chronic_recognition_lag_days: 0.0,
                calendar_shocks: vec![],
                drug_utilization: DrugUtilizationSpec::default(),
                sccs: SccsScenarioSpec::default(),
                nonlinear_hazards: NonlinearHazardSpec::default(),
                causal_scenario: CausalScenarioSpec::default(),
                custom_tcos: vec![],
                effects: vec![],
                overrides: vec![],
                background_cluster_strength: None,
                prescribing_shift: None,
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
                inpatient: InpatientSpec::default(),
                observation_weights: None,
                er_visit_rate_scale: None,
                capture_race_ethnicity: None,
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

    #[test]
    fn rejects_legacy_dgp_versions() {
        for legacy in [0, 1, 2, 4] {
            let mut spec = sample_spec();
            spec.dgp_version = legacy;
            let err = spec.validate().unwrap_err();
            assert!(err.contains("only dgp_version=3 is supported"), "unexpected err: {err}");
        }
    }
}
