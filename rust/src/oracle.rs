//! Rayon-parallel exact analytical oracle evaluation (`true_risk`, `true_survival`,
//! `true_competing_death_risk`, `true_annual_hazard`, and counterfactuals `Y(1)` vs `Y(0)`).
//!
//! Calls the exact same single-source-of-truth hazard kernels in `hazards.rs` used during
//! Layer-1 generation, using Rao-Blackwellized forward conditioning over strictly future
//! upstream covariate transitions (`(t_0, t_end]`) combined with exact adaptive composite
//! 16-point Gauss-Legendre competing-risk quadrature and Common Random Numbers (CRN).

use rayon::prelude::*;

use crate::biology::{
    has_non_core_safety_effect, safety_effect_base_rate, COND_AMI, COND_CHF, COND_CKD,
    COND_DEMENTIA, COND_GIBLEED, COND_NAUSEA, COND_PNEUMONIA, COND_SEPSIS, COND_STROKE,
    DAYS_PER_YEAR, DRUG_AMLODIPINE, DRUG_ATORVASTATIN, DRUG_CITALOPRAM, DRUG_EMPAGLIFLOZIN,
    DRUG_FLUOXETINE, DRUG_GLIPIZIDE, DRUG_HCTZ, DRUG_LISINOPRIL, DRUG_LOSARTAN, DRUG_METFORMIN,
    DRUG_SEMAGLUTIDE, DRUG_SERTRALINE, DRUG_SITAGLIPTIN, DRUG_VENLAFAXINE,
    NEGATIVE_CONTROL_CONDITIONS,
};
use crate::calendar::{parse_iso_date, ymd_to_days};
use crate::hazards::{
    acuity_annual_rate, acuity_hazard_multiplier, afib_annual_rate, age_gate_day, ami_annual_rate,
    ami_unobs_extra_v3, anticoag_stop_annual_rate, build_breakpoints, cad_annual_rate,
    chf_annual_rate, ckd_annual_rate, clinical_shock_multiplier, constant_causal_log_hr,
    constant_custom_tco_log_hr, copd_annual_rate, custom_tco_effective_log_hr,
    custom_tco_has_non_ph_or_hte, death_linear_predictor, dementia_annual_rate,
    dm2_escalation_annual_rate_v3, effective_causal_log_hr, exact_all_cause_death_piecewise,
    exact_all_cause_death_piecewise_checkpoints, exact_competing_risk_piecewise,
    exact_competing_risk_piecewise_checkpoints, gi_bleed_annual_rate, gi_bleed_celecoxib_log_hr,
    gi_bleed_unobs_extra_v3, htn_annual_rate, is_in_acuity_window, lipid_annual_rate,
    malignancy_annual_rate, negative_control_annual_rate_v3, nsaid_stop_annual_rate,
    oa_annual_rate, p_afib_doac_fn_v3, p_afib_treat_fn, p_celecoxib_fn_v3, p_ppi_fn,
    pathway_has_non_ph_or_hte, pathway_override,
    pneumonia_alpha_daily, pneumonia_base_daily_rate, push_clinical_shock_cuts,
    safety_effect_baseline_annual_rate, sample_hawkes_events_piecewise, sample_piecewise_exp,
    sample_piecewise_recurrent,
    sample_seasonal_recurrent, sigmoid, stroke_annual_rate, stroke_anticoag_log_hr,
    stroke_unobs_extra_v3, t2dm_annual_rate, ulcer_annual_rate, year_bin_age, AcuityTarget,
    AnticoagArm, CompetingRiskSummary, CompetingSegment, DeathModifier, HazardInterval, NsaidArm,
    PpiArm, ACUITY_DURATION_DAYS, ACUITY_MAX_EVENTS, ACUITY_REFRACTORY_DAYS, DEATH_SHIFT_CHF,
    DEATH_SHIFT_CKD, DEATH_SHIFT_DEMENTIA, DEATH_SHIFT_MALIG, DEATH_SPIKE_AMI,
    DEATH_SPIKE_AMI_DAYS, DEATH_SPIKE_COVID, DEATH_SPIKE_COVID_DAYS, DEATH_SPIKE_GIBLEED,
    DEATH_SPIKE_GIBLEED_DAYS, DEATH_SPIKE_SEPSIS, DEATH_SPIKE_SEPSIS_DAYS, DEATH_SPIKE_STROKE,
    DEATH_SPIKE_STROKE_DAYS, GI_BLEED_ANTICOAG_LOG_HR, GI_BLEED_NONSELECTIVE_LOG_HR,
    GI_BLEED_PPI_LOG_HR, GI_BLEED_REFRACTORY_DAYS, OA_NSAID_INIT_ANNUAL_RATE,
};
use crate::oracle_prep::OwnedOracleCohort;
use crate::ou_labs::{nonlinear_lab_log_hr, AdaptedOuChain, LabHazardKind};
use crate::rng::{FeatureTag, Pcg64, StreamDomain};
use crate::sccs::simulate_sccs_from_state;
use crate::spec::{NonlinearHazardSpec, SimulationSpec, MAX_NEGATIVE_CONTROLS};

/// Bitmask flags representing patient state strictly at `t <= cohort_start_date`.
pub const FLAG_FEMALE: u32 = 1 << 0;
pub const FLAG_DEAD_AT_INDEX: u32 = 1 << 1;
pub const FLAG_HAS_HTN: u32 = 1 << 2;
pub const FLAG_HAS_LIPID: u32 = 1 << 3;
pub const FLAG_HAS_T2DM: u32 = 1 << 4;
pub const FLAG_HAS_CKD: u32 = 1 << 5;
pub const FLAG_HAS_CAD: u32 = 1 << 6;
pub const FLAG_HAS_AFIB: u32 = 1 << 7;
pub const FLAG_HAS_ULCER: u32 = 1 << 8;
pub const FLAG_HAS_OA: u32 = 1 << 9;
pub const FLAG_HAS_COPD: u32 = 1 << 10;
pub const FLAG_HAS_CHF: u32 = 1 << 11;
pub const FLAG_HAS_MALIG: u32 = 1 << 12;
pub const FLAG_HAS_DEMENTIA: u32 = 1 << 13;
pub const FLAG_HAS_AMI: u32 = 1 << 14;
pub const FLAG_HAS_STROKE: u32 = 1 << 15;
pub const FLAG_EVER_NSAID: u32 = 1 << 16;
pub const FLAG_ON_PPI: u32 = 1 << 17;
pub const FLAG_HAS_PRIOR_TARGET_NC: u32 = 1 << 18;
pub const FLAG_HAS_DEPRESSION: u32 = 1 << 19;
pub const FLAG_HAS_NAUSEA: u32 = 1 << 20;
pub const FLAG_EVER_AD: u32 = 1 << 21;
pub const FLAG_ACTIVE_AD: u32 = 1 << 22;

/// Sentinel for absent date in `i32` epoch-day arrays.
pub const NO_DAY: i32 = i32::MIN;

/// Number of Rao-Blackwellized forward trajectories per person (with O(1) no-jump cache).
const RB_TRAJECTORIES: usize = 128;

/// Resolve human-friendly non-core safety outcome aliases to standard Athena SNOMED concept IDs.
#[inline]
pub fn safety_outcome_alias_cid(name: &str) -> Option<i32> {
    match name.trim().to_ascii_lowercase().as_str() {
        "hypokalemia" => Some(437_833),
        "hyponatremia" => Some(435_515),
        "hyperkalemia" => Some(434_610),
        "cough" => Some(254_761),
        "angioedema" => Some(432_791),
        "aki" | "acute_kidney_injury" => Some(197_320),
        "gout" => Some(440_674),
        "hypotension" => Some(317_002),
        "syncope" => Some(4_206_148),
        _ => None,
    }
}

/// Supported exact-oracle target outcomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleOutcome {
    GiBleed,
    Stroke,
    Ami,
    Chf,
    Ckd,
    Dementia,
    Pneumonia,
    Sepsis,
    Nausea,
    Death,
    NegativeControl(usize),
    CustomTco(usize),
    SafetyEffect(i32),
}

impl OracleOutcome {
    pub fn parse(name: &str) -> Result<Self, String> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "gi_bleed" | "gibleed" | "192671" => Ok(Self::GiBleed),
            "stroke" | "ischemic_stroke" | "443454" => Ok(Self::Stroke),
            "ami" | "mi" | "312327" => Ok(Self::Ami),
            "chf" | "heart_failure" | "congestive_heart_failure" | "316139" => Ok(Self::Chf),
            "ckd" | "chronic_kidney_disease" | "46271022" => Ok(Self::Ckd),
            "dementia" | "4182210" => Ok(Self::Dementia),
            "pneumonia" | "255848" => Ok(Self::Pneumonia),
            "sepsis" | "132797" => Ok(Self::Sepsis),
            "nausea" | "31967" => Ok(Self::Nausea),
            "death" | "all_cause_death" | "mortality" | "0" => Ok(Self::Death),
            other => {
                if let Some(rest) = other.strip_prefix("negative_control:") {
                    let idx: usize = rest
                        .parse()
                        .map_err(|_| format!("invalid negative_control index in '{name}'"))?;
                    if idx >= MAX_NEGATIVE_CONTROLS {
                        return Err(format!(
                            "negative_control index {idx} out of range 0..{MAX_NEGATIVE_CONTROLS}"
                        ));
                    }
                    return Ok(Self::NegativeControl(idx));
                }
                if let Ok(cid) = other.parse::<i32>() {
                    if let Some(idx) = NEGATIVE_CONTROL_CONDITIONS.iter().position(|&c| c == cid) {
                        return Ok(Self::NegativeControl(idx));
                    }
                }
                Err(format!(
                    "unsupported oracle outcome '{name}'; expected 'gi_bleed', 'stroke', 'ami', \
                     'chf', 'ckd', 'dementia', 'pneumonia', 'sepsis', 'nausea', 'death', \
                     'negative_control:<0..{}>', 'custom_tco:<name>', a configured safety effect \
                     outcome, or a valid outcome concept_id",
                    MAX_NEGATIVE_CONTROLS - 1
                ))
            }
        }
    }

    pub fn parse_with_spec(name: &str, spec: &SimulationSpec) -> Result<Self, String> {
        let lower = name.trim().to_ascii_lowercase();
        if let Some(rest) = lower.strip_prefix("custom_tco:") {
            if let Some(idx) = spec
                .clinical
                .custom_tcos
                .iter()
                .position(|t| t.name == rest)
            {
                return Ok(Self::CustomTco(idx));
            }
            return Err(format!(
                "unknown custom_tco '{rest}'; configured custom_tcos: {:?}",
                spec.clinical
                    .custom_tcos
                    .iter()
                    .map(|t| t.name.as_str())
                    .collect::<Vec<_>>()
            ));
        }
        if let Some(cid) = safety_outcome_alias_cid(&lower) {
            if has_non_core_safety_effect(spec, cid) {
                return Ok(Self::SafetyEffect(cid));
            }
        }
        if let Ok(cid) = lower.parse::<i32>() {
            if !matches!(
                cid,
                0 | COND_GIBLEED
                    | COND_STROKE
                    | COND_AMI
                    | COND_CHF
                    | COND_CKD
                    | COND_DEMENTIA
                    | COND_PNEUMONIA
                    | COND_SEPSIS
                    | COND_NAUSEA
            ) {
                if let Some(idx) = spec
                    .clinical
                    .custom_tcos
                    .iter()
                    .position(|t| t.outcome_concept_id == cid)
                {
                    return Ok(Self::CustomTco(idx));
                }
                if has_non_core_safety_effect(spec, cid) {
                    return Ok(Self::SafetyEffect(cid));
                }
                if let Some(ref custom_ncs) = spec.clinical.negative_control_concepts {
                    if let Some(idx) = custom_ncs.iter().position(|&c| c == cid) {
                        return Ok(Self::NegativeControl(idx));
                    }
                }
            }
        }
        Self::parse(name)
    }
    #[inline]
    fn effect_outcome_cid(self) -> Option<i32> {
        match self {
            Self::Death => Some(0),
            Self::GiBleed => Some(COND_GIBLEED),
            Self::Stroke => Some(COND_STROKE),
            Self::Ami => Some(COND_AMI),
            Self::Chf => Some(COND_CHF),
            Self::Ckd => Some(COND_CKD),
            Self::Dementia => Some(COND_DEMENTIA),
            Self::Pneumonia => Some(COND_PNEUMONIA),
            Self::Nausea => Some(COND_NAUSEA),
            Self::SafetyEffect(cid) => Some(cid),
            Self::Sepsis | Self::NegativeControl(_) | Self::CustomTco(_) => None,
        }
    }
}

#[inline]
fn effect_log_hr_for_ingredient(spec: &SimulationSpec, ing_cid: i32, outcome_cid: i32) -> f64 {
    if ing_cid <= 0 || spec.clinical.effects.is_empty() {
        return 0.0;
    }
    spec.clinical
        .effects
        .iter()
        .find(|e| e.ingredient_concept_id == ing_cid && e.outcome_concept_id == outcome_cid)
        .map_or(0.0, |e| e.log_hr)
}

#[inline]
fn active_effect_log_hr(spec: &SimulationSpec, active_ings: &[i32], outcome_cid: i32) -> f64 {
    if active_ings.is_empty() || spec.clinical.effects.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for eff in &spec.clinical.effects {
        if eff.outcome_concept_id == outcome_cid
            && eff.log_hr.abs() > 1e-12
            && active_ings.contains(&eff.ingredient_concept_id)
        {
            sum += eff.log_hr;
        }
    }
    sum
}

#[inline]
fn active_effect_mult(spec: &SimulationSpec, active_ings: &[i32], outcome_cid: i32) -> f64 {
    let lhr = active_effect_log_hr(spec, active_ings, outcome_cid);
    if lhr.abs() > 1e-12 {
        lhr.exp()
    } else {
        1.0
    }
}

/// Apply counterfactual `do(Ingredient = target_ing)` by replacing any active ingredient from the
/// same therapeutic class (4-class HTN, 4-class T2DM 2nd-line, or 4-class SSRI/SNRI) with
/// `target_ing` (or removing all of that drug if `target_ing == 0`).
fn apply_ingredient_intervention(base_ings: &[i32], target_ing: i32) -> Vec<i32> {
    const HTN_CLASS: [i32; 4] = [
        DRUG_LISINOPRIL.1,
        DRUG_LOSARTAN.1,
        DRUG_AMLODIPINE.1,
        DRUG_HCTZ.1,
    ];
    const DM2_CLASS: [i32; 4] = [
        DRUG_GLIPIZIDE.1,
        DRUG_EMPAGLIFLOZIN.1,
        DRUG_SITAGLIPTIN.1,
        DRUG_SEMAGLUTIDE.1,
    ];
    const AD_CLASS: [i32; 4] = [
        DRUG_SERTRALINE.1,
        DRUG_FLUOXETINE.1,
        DRUG_CITALOPRAM.1,
        DRUG_VENLAFAXINE.1,
    ];
    if target_ing == 0 {
        return Vec::new();
    }
    let mut out: Vec<i32> = base_ings
        .iter()
        .copied()
        .filter(|&ing| {
            if HTN_CLASS.contains(&target_ing) {
                !HTN_CLASS.contains(&ing)
            } else if DM2_CLASS.contains(&target_ing) {
                !DM2_CLASS.contains(&ing)
            } else if AD_CLASS.contains(&target_ing) {
                !AD_CLASS.contains(&ing)
            } else {
                ing != target_ing
            }
        })
        .collect();
    if !out.contains(&target_ing) {
        out.push(target_ing);
    }
    out
}

/// Supported counterfactual treatment interventions `do(A = a)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreatmentIntervention {
    Observed,
    Nsaid(NsaidArm),
    Anticoag(AnticoagArm),
    Ppi(PpiArm),
    CustomTco(bool),
    Ingredient(i32),
}

impl TreatmentIntervention {
    fn parse_explicit_for_spec(
        name: &str,
        outcome: OracleOutcome,
        spec: &SimulationSpec,
    ) -> Result<Option<Self>, String> {
        let low = name.trim().to_ascii_lowercase();
        if let OracleOutcome::CustomTco(idx) = outcome {
            if let Some(tco) = spec.clinical.custom_tcos.get(idx) {
                if low == "target" || low == "custom_target" {
                    return Ok(Some(Self::CustomTco(true)));
                }
                if low == "comparator" || low == "custom_comparator" {
                    return Ok(Some(Self::CustomTco(false)));
                }
                if let Ok(cid) = low.parse::<i32>() {
                    if cid == tco.target_ingredient_concept_id || cid == tco.target_drug_concept_id
                    {
                        return Ok(Some(Self::CustomTco(true)));
                    }
                    if cid == tco.comparator_ingredient_concept_id
                        || cid == tco.comparator_drug_concept_id
                    {
                        return Ok(Some(Self::CustomTco(false)));
                    }
                }
            }
        }
        match low.as_str() {
            "observed" => Ok(Some(Self::Observed)),
            "none" | "unexposed" => Ok(None), // Context-dependent alias resolved by outcome/peer
            "custom_target" | "target" => Ok(Some(Self::CustomTco(true))),
            "custom_comparator" | "comparator" => Ok(Some(Self::CustomTco(false))),
            "no_nsaid" => Ok(Some(Self::Nsaid(NsaidArm::None))),
            "non_selective_nsaid" | "nsaid" | "diclofenac" | "naproxen" | "ibuprofen" => {
                Ok(Some(Self::Nsaid(NsaidArm::NonSelective)))
            }
            "celecoxib" | "1118084" => Ok(Some(Self::Nsaid(NsaidArm::Celecoxib))),
            "no_anticoag" => Ok(Some(Self::Anticoag(AnticoagArm::None))),
            "warfarin" | "1310149" => Ok(Some(Self::Anticoag(AnticoagArm::Warfarin))),
            "doac" | "apixaban" | "rivaroxaban" | "43013024" | "40241331" => {
                Ok(Some(Self::Anticoag(AnticoagArm::Doac)))
            }
            "no_ppi" => Ok(Some(Self::Ppi(PpiArm::None))),
            "omeprazole" | "ppi" | "923645" => Ok(Some(Self::Ppi(PpiArm::Omeprazole))),
            "no_drug" | "no_htn" | "no_dm2" => Ok(Some(Self::Ingredient(0))),
            "hydrochlorothiazide" | "hctz" | "thz" | "974166" => {
                Ok(Some(Self::Ingredient(DRUG_HCTZ.1)))
            }
            "lisinopril" | "acei" | "1308216" => Ok(Some(Self::Ingredient(DRUG_LISINOPRIL.1))),
            "losartan" | "arb" | "1367500" => Ok(Some(Self::Ingredient(DRUG_LOSARTAN.1))),
            "amlodipine" | "ccb" | "1332418" => Ok(Some(Self::Ingredient(DRUG_AMLODIPINE.1))),
            "empagliflozin" | "sglt2i" | "45774751" => {
                Ok(Some(Self::Ingredient(DRUG_EMPAGLIFLOZIN.1)))
            }
            "semaglutide" | "glp1ra" | "793143" => Ok(Some(Self::Ingredient(DRUG_SEMAGLUTIDE.1))),
            "sitagliptin" | "dpp4i" | "1580747" => Ok(Some(Self::Ingredient(DRUG_SITAGLIPTIN.1))),
            "glipizide" | "su" | "1560171" => Ok(Some(Self::Ingredient(DRUG_GLIPIZIDE.1))),
            "metformin" | "1503297" => Ok(Some(Self::Ingredient(DRUG_METFORMIN.1))),
            "atorvastatin" | "statin" | "1545958" => {
                Ok(Some(Self::Ingredient(DRUG_ATORVASTATIN.1)))
            }
            "sertraline" | "739138" => Ok(Some(Self::Ingredient(DRUG_SERTRALINE.1))),
            "fluoxetine" | "755695" => Ok(Some(Self::Ingredient(DRUG_FLUOXETINE.1))),
            "citalopram" | "797617" => Ok(Some(Self::Ingredient(DRUG_CITALOPRAM.1))),
            "venlafaxine" | "743670" => Ok(Some(Self::Ingredient(DRUG_VENLAFAXINE.1))),
            other => {
                if let Ok(cid) = other.parse::<i32>() {
                    if cid > 0
                        && spec
                            .clinical
                            .effects
                            .iter()
                            .any(|e| e.ingredient_concept_id == cid)
                    {
                        return Ok(Some(Self::Ingredient(cid)));
                    }
                }
                Err(format!(
                    "unknown treatment intervention '{other}'; expected 'observed', 'celecoxib', \
                     'non_selective_nsaid', 'no_nsaid', 'doac', 'warfarin', 'no_anticoag', \
                     'omeprazole', 'no_ppi', 'hydrochlorothiazide', 'lisinopril', 'losartan', \
                     'amlodipine', 'empagliflozin', 'semaglutide', 'sitagliptin', 'glipizide', \
                     'custom_target', 'custom_comparator', or 'none'"
                ))
            }
        }
    }

    pub fn parse_for_context(
        name: &str,
        outcome: OracleOutcome,
        peer: Option<Self>,
        spec: &SimulationSpec,
    ) -> Result<Self, String> {
        if let Some(explicit) = Self::parse_explicit_for_spec(name, outcome, spec)? {
            return Ok(explicit);
        }
        // Resolve ambiguous "none" / "unexposed" using peer class first, then outcome default
        if let Some(p) = peer {
            return match p {
                Self::Anticoag(_) => Ok(Self::Anticoag(AnticoagArm::None)),
                Self::Ppi(_) => Ok(Self::Ppi(PpiArm::None)),
                Self::Nsaid(_) => Ok(Self::Nsaid(NsaidArm::None)),
                Self::CustomTco(_) => Ok(Self::CustomTco(false)),
                Self::Ingredient(_) => Ok(Self::Ingredient(0)),
                Self::Observed => Err("cannot pair 'none' with 'observed'".to_string()),
            };
        }
        match outcome {
            OracleOutcome::Stroke => Ok(Self::Anticoag(AnticoagArm::None)),
            OracleOutcome::CustomTco(_) => Ok(Self::CustomTco(false)),
            _ => Ok(Self::Nsaid(NsaidArm::None)),
        }
    }

    pub fn parse_pair(
        treat_1: &str,
        treat_0: &str,
        outcome: OracleOutcome,
        spec: &SimulationSpec,
    ) -> Result<(Self, Self), String> {
        let e1 = Self::parse_explicit_for_spec(treat_1, outcome, spec)?;
        let e0 = Self::parse_explicit_for_spec(treat_0, outcome, spec)?;
        let a1 = match e1 {
            Some(v) => v,
            None => Self::parse_for_context(treat_1, outcome, e0, spec)?,
        };
        let a0 = match e0 {
            Some(v) => v,
            None => Self::parse_for_context(treat_0, outcome, Some(a1), spec)?,
        };
        Ok((a1, a0))
    }
}

/// Output arrays from `evaluate_risk_batch`.
pub struct OracleRiskResult {
    pub true_risk: Vec<f64>,
    pub true_risk_se: Vec<f64>,
    pub true_survival: Vec<f64>,
    pub true_competing_death_risk: Vec<f64>,
    pub true_annual_hazard: Vec<f64>,
}

/// Per-person analytical conditional cause-specific hazard ratio output.
pub struct ConditionalHrResult {
    pub conditional_hr: Vec<f64>,
    pub conditional_log_hr: Vec<f64>,
}

/// Cohort-level marginal causal estimands over `[0, horizon_days]`.
#[derive(Clone, Debug)]
pub struct MarginalEffectSummary {
    pub n_alive_at_index: usize,
    pub horizon_days: f64,
    pub mean_risk_treated: f64,
    pub mean_risk_comparator: f64,
    pub marginal_rd: f64,
    pub marginal_rr: f64,
    pub marginal_log_rr: f64,
    pub rmst_treated: f64,
    pub rmst_comparator: f64,
    pub rmst_diff: f64,
    pub pseudo_true_marginal_cox_hr: f64,
    pub pseudo_true_marginal_log_hr: f64,
}

/// Helper sampling a piecewise rate over `[start_day, end_day]` aligned to `cal_start + k*365`.
#[allow(clippy::too_many_arguments)]
fn sample_pw_oracle<F>(
    rng: &mut Pcg64,
    start_day: i32,
    end_day: i32,
    cal_start: i32,
    birth_day: i32,
    min_age: f64,
    extra_cuts: &[i32],
    mut rate_fn: F,
) -> Option<i32>
where
    F: FnMut(i32, f64) -> f64,
{
    if end_day <= start_day {
        return None;
    }
    let pts = build_breakpoints(start_day, end_day, cal_start, extra_cuts);
    if pts.len() < 2 {
        return None;
    }
    let mut intervals = Vec::with_capacity(pts.len() - 1);
    for win in pts.windows(2) {
        let s = win[0];
        let e = win[1];
        let age = year_bin_age(s, cal_start, birth_day).max(min_age);
        intervals.push(HazardInterval {
            start_day: s,
            end_day: e,
            annual_rate: rate_fn(s, age),
        });
    }
    sample_piecewise_exp(rng, &intervals)
}

/// Realized piecewise state along a single forward trajectory on `[t0, t_end]`.
struct ForwardState<'a> {
    htn_day: Option<i32>,
    t2dm_day: Option<i32>,
    ckd_day: Option<i32>,
    cad_day: Option<i32>,
    ami_day: Option<i32>,
    afib_day: Option<i32>,
    ulcer_day: Option<i32>,
    bp_drug_start: Option<i32>,
    met_start: Option<i32>,
    dm2_start: Option<i32>,
    ad_nausea_window: Option<(i32, i32)>,
    nsaid_arm: NsaidArm,
    nsaid_window: Option<(i32, i32)>,
    nsaid_tx_start: i32,
    anticoag_arm: AnticoagArm,
    anticoag_window: Option<(i32, i32)>,
    anticoag_tx_start: i32,
    anticoag_switch_day: Option<i32>,
    ppi_window: Option<(i32, i32)>,
    custom_tco_target_win: Option<(i32, i32)>,
    custom_tco_tx_start: i32,
    acuity_starts: &'a [i32],
    active_effect_ings: &'a [i32],
    copd_day: Option<i32>,
    last_pneum_day: i32,
    hawkes_trigger_sum: f64,
    hawkes_ref_day: i32,
    hawkes_triggers: &'a [i32],
    ou_chain: Option<&'a AdaptedOuChain>,
    death_mods: Vec<DeathModifier>,
}

/// Build exact piecewise competing-risk segments on `[eff_start_f, t_end_f]` with optional
/// extra checkpoint cuts for single-pass marginal curve integration.
#[allow(clippy::too_many_arguments)]
fn build_competing_segments(
    state: &ForwardState<'_>,
    eff_start_f: f64,
    t_end_f: f64,
    cal_start: i32,
    birth_day: i32,
    is_female: bool,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    care_seeking: f64,
    outcome: OracleOutcome,
    target_blocked: bool,
    last_gi_day: i32,
    local_pid: i64,
    extra_f_cuts: &[f64],
    spec: &SimulationSpec,
) -> Vec<CompetingSegment> {
    let mut cuts = Vec::with_capacity(24 + state.death_mods.len() * 2 + extra_f_cuts.len());
    cuts.push(eff_start_f);
    cuts.push(t_end_f);
    for &fc in extra_f_cuts {
        if fc > eff_start_f && fc < t_end_f {
            cuts.push(fc);
        }
    }
    let t_start_i = eff_start_f.floor() as i32;
    let t_end_i = t_end_f.ceil() as i32;
    let k0 = (t_start_i - cal_start).div_euclid(365) + 1;
    let mut yd = cal_start + k0 * 365;
    while yd < t_end_i {
        let yf = f64::from(yd);
        if yf > eff_start_f && yf < t_end_f {
            cuts.push(yf);
        }
        yd += 365;
    }

    let mut push_cut = |d: i32| {
        let df = f64::from(d);
        if df > eff_start_f && df < t_end_f {
            cuts.push(df);
        }
    };
    push_cut(cal_start.saturating_add(1));
    for m in &state.death_mods {
        push_cut(m.start_day);
        push_cut(m.end_day);
    }
    let cs = &spec.clinical.causal_scenario;
    let nl = &spec.clinical.nonlinear_hazards;
    let u_unobs = u_unobs_4[0];
    if matches!(
        outcome,
        OracleOutcome::GiBleed
            | OracleOutcome::Stroke
            | OracleOutcome::Ami
            | OracleOutcome::Chf
            | OracleOutcome::Pneumonia
    ) {
        for &a in state.acuity_starts {
            push_cut(a);
            push_cut(a.saturating_add(ACUITY_DURATION_DAYS));
        }
    }
    match outcome {
        OracleOutcome::GiBleed => {
            if last_gi_day != NO_DAY {
                push_cut(last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS));
            }
            if let Some(d) = state.ulcer_day {
                push_cut(d);
            }
            if let Some((s, e)) = state.nsaid_window {
                push_cut(s);
                push_cut(e);
                if cs.enabled && cs.pathway == "oa_nsaid_gibleed" {
                    push_cut(state.nsaid_tx_start.saturating_add(cs.changepoint_days));
                }
            }
            if let Some((s, e)) = state.anticoag_window {
                push_cut(s);
                push_cut(e);
            }
            if let Some((s, e)) = state.ppi_window {
                push_cut(s);
                push_cut(e);
            }
        }
        OracleOutcome::Stroke => {
            push_cut(age_gate_day(birth_day, 25.0));
            if let Some(d) = state.afib_day {
                push_cut(d);
            }
            if let Some(d) = state.htn_day {
                push_cut(d);
            }
            if let Some((s, e)) = state.anticoag_window {
                push_cut(s);
                push_cut(e);
                if cs.enabled && cs.pathway == "afib_stroke" {
                    push_cut(state.anticoag_tx_start.saturating_add(cs.changepoint_days));
                }
            }
            if let Some(sw) = state.anticoag_switch_day {
                push_cut(sw);
                if cs.enabled && cs.pathway == "afib_stroke" {
                    push_cut(sw.saturating_add(cs.changepoint_days));
                }
            }
            if cs.enabled && cs.pathway == "afib_stroke" {
                if let Some(d) = state.ulcer_day {
                    push_cut(d);
                }
            }
            if let Some(ou) = state.ou_chain {
                let mut oc = Vec::with_capacity(32);
                ou.push_knot_cuts(t_start_i, t_end_i, &mut oc);
                for d in oc {
                    push_cut(d);
                }
                for d in [
                    state.ckd_day,
                    state.t2dm_day,
                    state.bp_drug_start,
                    state.met_start,
                    state.dm2_start,
                ]
                .into_iter()
                .flatten()
                {
                    push_cut(d);
                }
            }
        }
        OracleOutcome::Ami => {
            push_cut(age_gate_day(birth_day, 25.0));
            if let Some(d) = state.cad_day {
                push_cut(d);
            }
            if let Some(d) = state.htn_day {
                push_cut(d);
            }
            if let Some(d) = state.t2dm_day {
                push_cut(d);
            }
            if let Some(ou) = state.ou_chain {
                let mut oc = Vec::with_capacity(32);
                ou.push_knot_cuts(t_start_i, t_end_i, &mut oc);
                for d in oc {
                    push_cut(d);
                }
                for d in [
                    state.ckd_day,
                    state.bp_drug_start,
                    state.met_start,
                    state.dm2_start,
                ]
                .into_iter()
                .flatten()
                {
                    push_cut(d);
                }
            }
        }
        OracleOutcome::CustomTco(tco_idx) => {
            push_cut(age_gate_day(birth_day, 18.0));
            if let Some(tco) = spec.clinical.custom_tcos.get(tco_idx) {
                if let Some((s, e)) = state.custom_tco_target_win {
                    push_cut(s);
                    push_cut(e);
                    push_cut(state.custom_tco_tx_start.saturating_add(tco.changepoint_days));
                }
            }
        }
        OracleOutcome::Chf => {
            push_cut(age_gate_day(birth_day, 18.0));
            if let Some(d) = state.ami_day {
                push_cut(d);
            }
        }
        OracleOutcome::Ckd => {
            push_cut(age_gate_day(birth_day, 18.0));
            if let Some(d) = state.t2dm_day {
                push_cut(d);
            }
            if let Some(ou) = state.ou_chain {
                let mut oc = Vec::with_capacity(32);
                ou.push_knot_cuts(t_start_i, t_end_i, &mut oc);
                for d in oc {
                    push_cut(d);
                }
                for d in [
                    state.htn_day,
                    state.bp_drug_start,
                    state.met_start,
                    state.dm2_start,
                ]
                .into_iter()
                .flatten()
                {
                    push_cut(d);
                }
            }
        }
        OracleOutcome::Dementia => {
            push_cut(age_gate_day(birth_day, 55.0));
        }
        OracleOutcome::Nausea => {
            if let Some((s, e)) = state.ad_nausea_window {
                push_cut(s);
                push_cut(e);
            }
        }
        OracleOutcome::SafetyEffect(_) => {
            push_cut(age_gate_day(birth_day, 18.0));
        }
        OracleOutcome::Pneumonia => {
            if let Some(cd) = state.copd_day {
                push_cut(cd);
            }
            if state.last_pneum_day != NO_DAY {
                push_cut(state.last_pneum_day.saturating_add(30));
            }
            for &td in state.hawkes_triggers {
                push_cut(td);
            }
        }
        OracleOutcome::Sepsis
        | OracleOutcome::NegativeControl(_)
        | OracleOutcome::Death => {}
    }
    if !spec.clinical.calendar_shocks.is_empty() {
        let mut shock_cuts = Vec::new();
        match outcome {
            OracleOutcome::GiBleed => {
                push_clinical_shock_cuts(spec, "oa_nsaid_gibleed", &mut shock_cuts);
            }
            OracleOutcome::Stroke => {
                push_clinical_shock_cuts(spec, "afib_stroke", &mut shock_cuts);
            }
            OracleOutcome::Ami => {
                push_clinical_shock_cuts(spec, "cardiometabolic_renal", &mut shock_cuts);
            }
            OracleOutcome::Dementia => {
                push_clinical_shock_cuts(spec, "aging_dementia", &mut shock_cuts);
            }
            OracleOutcome::Pneumonia => {
                push_clinical_shock_cuts(spec, "respiratory_infection", &mut shock_cuts);
            }
            OracleOutcome::Chf
            | OracleOutcome::Ckd
            | OracleOutcome::Sepsis
            | OracleOutcome::Nausea
            | OracleOutcome::NegativeControl(_)
            | OracleOutcome::CustomTco(_)
            | OracleOutcome::SafetyEffect(_)
            | OracleOutcome::Death => {}
        }
        for d in shock_cuts {
            push_cut(d);
        }
    }

    cuts.sort_by(|a, b| a.total_cmp(b));
    cuts.dedup();

    let age18_d = age_gate_day(birth_day, 18.0);
    let age25_d = age_gate_day(birth_day, 25.0);
    let age55_d = age_gate_day(birth_day, 55.0);
    let female_f = if is_female { 1.0 } else { 0.0 };
    let nausea_rate = 0.11 * (0.25 * female_f + 0.25 * u[2] + 0.20 * u[4]).exp();
    let gi_refractory_end = if last_gi_day != NO_DAY {
        last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS)
    } else {
        i32::MIN
    };
    let gi_causal_active = cs.enabled && cs.pathway == "oa_nsaid_gibleed";
    let stroke_causal_active = cs.enabled && cs.pathway == "afib_stroke";
    let base_cel_log_hr = gi_bleed_celecoxib_log_hr(spec);
    let gi_unobs_mult = gi_bleed_unobs_extra_v3(u_unobs_4, spec).exp();
    let stroke_unobs_mult = stroke_unobs_extra_v3(u_unobs_4, spec).exp();
    let ami_unobs_mult = ami_unobs_extra_v3(u_unobs_4, spec).exp();

    let cvd_lab_mult = |s_i: i32| -> f64 {
        eval_cardio_lab_mult(
            state.ou_chain,
            nl,
            s_i,
            birth_day,
            is_female,
            u,
            state.htn_day,
            state.t2dm_day,
            state.ckd_day,
            state.bp_drug_start,
            state.met_start,
            state.dm2_start,
            spec.seed,
            local_pid,
        )
    };
    let renal_lab_mult = |s_i: i32| -> f64 {
        let Some(ou) = state.ou_chain else {
            return 1.0;
        };
        let hba1c = ou.hba1c_at(
            s_i,
            u,
            state.t2dm_day,
            state.met_start,
            state.dm2_start,
            true,
            spec.seed,
            local_pid,
        );
        let sbp = ou.sbp_at(
            s_i,
            birth_day,
            u,
            state.htn_day,
            state.bp_drug_start,
            true,
            spec.seed,
            local_pid,
        );
        nonlinear_lab_log_hr(nl, LabHazardKind::RenalMicro, hba1c, sbp, 90.0).exp()
    };

    let mut segs = Vec::with_capacity(cuts.len());
    for win in cuts.windows(2) {
        let s = win[0];
        let e = win[1];
        if e <= s {
            continue;
        }
        let s_i = s.floor() as i32;
        let mid = 0.5 * (s + e);
        let mut death_shift = if s_i <= cal_start { -1000.0 } else { 0.0 };
        if death_shift >= 0.0 {
            for m in &state.death_mods {
                if f64::from(m.start_day) <= mid && f64::from(m.end_day) >= mid {
                    death_shift += m.log_hr;
                }
            }
        }

        let ev_rate = if target_blocked {
            0.0
        } else {
            let age = year_bin_age(s_i, cal_start, birth_day);
            match outcome {
                OracleOutcome::GiBleed => {
                    if s_i < gi_refractory_end {
                        0.0
                    } else {
                        let ns_now = match state.nsaid_window {
                            Some((ns, ne)) if s_i >= ns && s_i < ne => state.nsaid_arm,
                            _ => NsaidArm::None,
                        };
                        let ac_now =
                            state.anticoag_window.is_some_and(|(a, b)| s_i >= a && s_i < b);
                        let ppi_now = state.ppi_window.is_some_and(|(a, b)| s_i >= a && s_i < b);
                        let causal_mult = if gi_causal_active && ns_now == NsaidArm::Celecoxib {
                            let elapsed = f64::from(s_i - state.nsaid_tx_start).max(0.0);
                            let age_tx = ((i64::from(state.nsaid_tx_start) - i64::from(birth_day))
                                as f64
                                / DAYS_PER_YEAR)
                                .max(18.0);
                            let eff = effective_causal_log_hr(
                                spec,
                                "oa_nsaid_gibleed",
                                base_cel_log_hr,
                                elapsed,
                                age_tx,
                                is_female,
                                u[0],
                                state.ulcer_day.is_some_and(|ud| s_i >= ud),
                            );
                            (eff - base_cel_log_hr).exp()
                        } else {
                            1.0
                        };
                        gi_bleed_annual_rate(
                            u,
                            age,
                            u_unobs,
                            state.ulcer_day.is_some_and(|ud| s_i >= ud),
                            ac_now,
                            ppi_now,
                            ns_now,
                            spec,
                        ) * causal_mult
                            * clinical_shock_multiplier(spec, "oa_nsaid_gibleed", s_i)
                            * gi_unobs_mult
                            * acuity_hazard_multiplier(
                                AcuityTarget::GiBleed,
                                is_in_acuity_window(state.acuity_starts, s_i),
                            )
                            * active_effect_mult(spec, state.active_effect_ings, COND_GIBLEED)
                    }
                }
                OracleOutcome::Stroke => {
                    if s_i < age25_d {
                        0.0
                    } else {
                        let ac_now = match state.anticoag_window {
                            Some((a, b)) if s_i >= a && s_i < b => {
                                if state.anticoag_switch_day.is_some_and(|sw| s_i >= sw) {
                                    AnticoagArm::Doac
                                } else {
                                    state.anticoag_arm
                                }
                            }
                            _ => AnticoagArm::None,
                        };
                        let causal_mult = if stroke_causal_active && ac_now == AnticoagArm::Doac {
                            let tx_start = match state.anticoag_switch_day {
                                Some(sw) if s_i >= sw => sw,
                                _ => state.anticoag_tx_start,
                            };
                            let elapsed = f64::from(s_i - tx_start).max(0.0);
                            let age_tx = ((i64::from(tx_start) - i64::from(birth_day)) as f64
                                / DAYS_PER_YEAR)
                                .max(18.0);
                            let eff = effective_causal_log_hr(
                                spec,
                                "afib_stroke",
                                -0.10,
                                elapsed,
                                age_tx,
                                is_female,
                                u[0],
                                state.ulcer_day.is_some_and(|ud| s_i >= ud),
                            );
                            (eff - (-0.10)).exp()
                        } else {
                            1.0
                        };
                        stroke_annual_rate(
                            u,
                            age.max(25.0),
                            u_unobs,
                            state.afib_day.is_some_and(|d| s_i >= d),
                            state.htn_day.is_some_and(|d| s_i >= d),
                            ac_now,
                            spec,
                        ) * causal_mult
                            * cvd_lab_mult(s_i)
                            * clinical_shock_multiplier(spec, "afib_stroke", s_i)
                            * stroke_unobs_mult
                            * acuity_hazard_multiplier(
                                AcuityTarget::Stroke,
                                is_in_acuity_window(state.acuity_starts, s_i),
                            )
                            * active_effect_mult(spec, state.active_effect_ings, COND_STROKE)
                    }
                }
                OracleOutcome::Ami => {
                    if s_i < age25_d {
                        0.0
                    } else {
                        ami_annual_rate(
                            u,
                            age.max(25.0),
                            state.cad_day.is_some_and(|d| s_i >= d),
                            state.htn_day.is_some_and(|d| s_i >= d),
                            state.t2dm_day.is_some_and(|d| s_i >= d),
                            spec,
                        ) * cvd_lab_mult(s_i)
                            * clinical_shock_multiplier(spec, "cardiometabolic_renal", s_i)
                            * ami_unobs_mult
                            * acuity_hazard_multiplier(
                                AcuityTarget::Ami,
                                is_in_acuity_window(state.acuity_starts, s_i),
                            )
                            * active_effect_mult(spec, state.active_effect_ings, COND_AMI)
                    }
                }
                OracleOutcome::Chf => {
                    if s_i < age18_d {
                        0.0
                    } else {
                        chf_annual_rate(
                            u,
                            age.max(18.0),
                            state.ami_day.is_some_and(|ad| s_i >= ad),
                            spec,
                        ) * acuity_hazard_multiplier(
                            AcuityTarget::Chf,
                            is_in_acuity_window(state.acuity_starts, s_i),
                        ) * active_effect_mult(spec, state.active_effect_ings, COND_CHF)
                    }
                }
                OracleOutcome::Ckd => {
                    if s_i < age18_d {
                        0.0
                    } else {
                        ckd_annual_rate(
                            u,
                            age.max(18.0),
                            state.t2dm_day.is_some_and(|td| s_i >= td),
                            spec,
                        ) * renal_lab_mult(s_i)
                            * active_effect_mult(spec, state.active_effect_ings, COND_CKD)
                    }
                }
                OracleOutcome::Dementia => {
                    if s_i < age55_d {
                        0.0
                    } else {
                        dementia_annual_rate(u, age.max(55.0), spec)
                            * clinical_shock_multiplier(spec, "aging_dementia", s_i)
                            * active_effect_mult(spec, state.active_effect_ings, COND_DEMENTIA)
                    }
                }
                OracleOutcome::Nausea => {
                    if state
                        .ad_nausea_window
                        .is_some_and(|(a, b)| s_i >= a && s_i < b)
                    {
                        nausea_rate
                            * active_effect_mult(spec, state.active_effect_ings, COND_NAUSEA)
                    } else {
                        0.0
                    }
                }
                OracleOutcome::Pneumonia => {
                    if state.last_pneum_day != NO_DAY
                        && s_i < state.last_pneum_day.saturating_add(30)
                    {
                        0.0
                    } else {
                        let has_copd_now = state.copd_day.is_some_and(|cd| s_i >= cd);
                        pneumonia_base_daily_rate(u, age, has_copd_now, spec)
                            * DAYS_PER_YEAR
                            * clinical_shock_multiplier(spec, "respiratory_infection", s_i)
                            * acuity_hazard_multiplier(
                                AcuityTarget::Pneumonia,
                                is_in_acuity_window(state.acuity_starts, s_i),
                            )
                            * active_effect_mult(spec, state.active_effect_ings, COND_PNEUMONIA)
                    }
                }
                OracleOutcome::Sepsis => 0.0,
                OracleOutcome::NegativeControl(nc_idx) => negative_control_annual_rate_v3(
                    nc_idx,
                    age,
                    care_seeking,
                    u,
                    u_unobs_4,
                    spec,
                ),
                OracleOutcome::SafetyEffect(cid) => {
                    if s_i < age18_d {
                        0.0
                    } else {
                        safety_effect_baseline_annual_rate(
                            safety_effect_base_rate(spec, cid),
                            age.max(18.0),
                            care_seeking,
                            u[4],
                        ) * active_effect_mult(spec, state.active_effect_ings, cid)
                    }
                }
                OracleOutcome::CustomTco(tco_idx) => {
                    if s_i < age18_d {
                        0.0
                    } else if let Some(tco) = spec.clinical.custom_tcos.get(tco_idx) {
                        let age_std = (age.max(18.0) - 50.0) / 18.0;
                        let base_eta = tco.outcome_age_coef * age_std
                            + tco.outcome_u1_coef * u[0]
                            + tco.outcome_u_unobs_coef * u_unobs;
                        let tx_eff = match state.custom_tco_target_win {
                            Some((ts, te)) if s_i >= ts && s_i < te => {
                                let elapsed = f64::from(s_i - state.custom_tco_tx_start).max(0.0);
                                let age_tx = ((i64::from(state.custom_tco_tx_start)
                                    - i64::from(birth_day))
                                    as f64
                                    / DAYS_PER_YEAR)
                                    .max(18.0);
                                custom_tco_effective_log_hr(tco, elapsed, age_tx, is_female)
                            }
                            _ => 0.0,
                        };
                        tco.baseline_outcome_annual_rate * (base_eta + tx_eff).exp()
                    } else {
                        0.0
                    }
                }
                OracleOutcome::Death => 0.0,
            }
        };

        let (hawkes_amp, hawkes_decay) = if !target_blocked
            && outcome == OracleOutcome::Pneumonia
            && (state.last_pneum_day == NO_DAY || s_i >= state.last_pneum_day.saturating_add(30))
        {
            let mut trig_sum = if state.hawkes_trigger_sum > 0.0 {
                state.hawkes_trigger_sum
                    * (-0.14 * (s - f64::from(state.hawkes_ref_day)).max(0.0)).exp()
            } else {
                0.0
            };
            for &td in state.hawkes_triggers {
                let tdf = f64::from(td);
                if tdf <= s + 1e-9 {
                    trig_sum += (-0.14 * (s - tdf).max(0.0)).exp();
                }
            }
            if trig_sum > 1e-15 {
                let has_copd_now = state.copd_day.is_some_and(|cd| s_i >= cd);
                let age_at_start =
                    ((i64::from(cal_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR)
                        .max(0.0);
                let amp_yr = pneumonia_alpha_daily(u, age_at_start, has_copd_now)
                    * DAYS_PER_YEAR
                    * trig_sum;
                (amp_yr, 0.14 * DAYS_PER_YEAR)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        segs.push(CompetingSegment {
            start_day: s,
            end_day: e,
            event_rate: ev_rate,
            death_eta_shift: death_shift,
            hawkes_amp,
            hawkes_decay,
        });
    }
    segs
}

/// Evaluate exact piecewise competing-risk summary on a realized `ForwardState`.
#[allow(clippy::too_many_arguments)]
fn integrate_trajectory(
    state: &ForwardState<'_>,
    win_start: i32,
    t_end_f: f64,
    cal_start: i32,
    birth_day: i32,
    is_female: bool,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    care_seeking: f64,
    base_death_eta: f64,
    outcome: OracleOutcome,
    target_blocked: bool,
    last_gi_day: i32,
    local_pid: i64,
    initial_event_rate: f64,
    spec: &SimulationSpec,
) -> CompetingRiskSummary {
    let eff_start_f = f64::from(win_start).max(f64::from(cal_start));
    if t_end_f <= eff_start_f {
        return CompetingRiskSummary {
            true_risk: 0.0,
            true_survival: 1.0,
            true_competing_death_risk: 0.0,
            true_annual_hazard: initial_event_rate,
        };
    }

    if outcome == OracleOutcome::Death {
        // Layer 1 Stage-5 Gompertz mortality starts on `cal_start + 1` (zero mortality on `cal_start`).
        let death_start_f = eff_start_f.max(f64::from(cal_start.saturating_add(1)));
        if t_end_f <= death_start_f {
            return CompetingRiskSummary {
                true_risk: 0.0,
                true_survival: 1.0,
                true_competing_death_risk: 0.0,
                true_annual_hazard: 0.0,
            };
        }
        return exact_all_cause_death_piecewise(
            death_start_f,
            t_end_f,
            birth_day,
            base_death_eta,
            &state.death_mods,
        );
    }

    let segs = build_competing_segments(
        state,
        eff_start_f,
        t_end_f,
        cal_start,
        birth_day,
        is_female,
        u,
        u_unobs_4,
        care_seeking,
        outcome,
        target_blocked,
        last_gi_day,
        local_pid,
        &[],
        spec,
    );
    exact_competing_risk_piecewise(birth_day, base_death_eta, &segs, initial_event_rate)
}

/// Evaluate `(cum_risk, survival)` at sorted absolute day `checkpoints` on a `ForwardState`.
#[allow(clippy::too_many_arguments)]
fn integrate_trajectory_checkpoints(
    state: &ForwardState<'_>,
    win_start: i32,
    t_end_f: f64,
    cal_start: i32,
    birth_day: i32,
    is_female: bool,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    care_seeking: f64,
    base_death_eta: f64,
    outcome: OracleOutcome,
    target_blocked: bool,
    last_gi_day: i32,
    local_pid: i64,
    checkpoints: &[f64],
    spec: &SimulationSpec,
) -> Vec<(f64, f64)> {
    let eff_start_f = f64::from(win_start).max(f64::from(cal_start));
    if t_end_f <= eff_start_f {
        return vec![(0.0, 1.0); checkpoints.len()];
    }
    if outcome == OracleOutcome::Death {
        let death_start_f = eff_start_f.max(f64::from(cal_start.saturating_add(1)));
        return exact_all_cause_death_piecewise_checkpoints(
            death_start_f,
            t_end_f,
            birth_day,
            base_death_eta,
            &state.death_mods,
            checkpoints,
        );
    }
    let segs = build_competing_segments(
        state,
        eff_start_f,
        t_end_f,
        cal_start,
        birth_day,
        is_female,
        u,
        u_unobs_4,
        care_seeking,
        outcome,
        target_blocked,
        last_gi_day,
        local_pid,
        checkpoints,
        spec,
    );
    exact_competing_risk_piecewise_checkpoints(birth_day, base_death_eta, &segs, checkpoints)
}

/// Exact discrete-jump competing-risk integrator for recurrent post-pneumonia Sepsis.
///
/// `sepsis_jumps` is a strictly sorted slice of `(day, cond_jump_prob)` pairs in
/// `[win_start, t_end_f)` where `cond_jump_prob = P(sepsis on day | no sepsis on earlier days)`.
/// Because Layer-1 truncates events via `onset_day <= true_death_day` (`T_death >= day`),
/// a sepsis jump on integer day `d` survives competing mortality iff `T_death >= f64::from(d)`.
/// Guarantees exact partition of unity `true_risk + true_competing_death_risk + true_survival == 1.0`.
#[allow(clippy::too_many_arguments)]
fn integrate_sepsis_discrete(
    sepsis_jumps: &[(i32, f64)],
    death_mods: &[DeathModifier],
    win_start: i32,
    t_end_f: f64,
    cal_start: i32,
    birth_day: i32,
    base_death_eta: f64,
    initial_event_rate: f64,
    checkpoints: &[f64],
) -> (CompetingRiskSummary, Vec<(f64, f64)>) {
    let eff_start_f = f64::from(win_start).max(f64::from(cal_start));
    if t_end_f <= eff_start_f {
        return (
            CompetingRiskSummary {
                true_risk: 0.0,
                true_survival: 1.0,
                true_competing_death_risk: 0.0,
                true_annual_hazard: initial_event_rate,
            },
            vec![(0.0, 1.0); checkpoints.len()],
        );
    }
    let death_start_f = eff_start_f.max(f64::from(cal_start.saturating_add(1)));

    let mut query_times = Vec::with_capacity(sepsis_jumps.len() + checkpoints.len() + 1);
    for &(d, _) in sepsis_jumps {
        let df = f64::from(d);
        if df >= eff_start_f && df < t_end_f {
            query_times.push(df);
        }
    }
    for &cp in checkpoints {
        query_times.push(cp.clamp(eff_start_f, t_end_f));
    }
    query_times.push(t_end_f);
    query_times.sort_by(|a, b| a.total_cmp(b));
    query_times.dedup();

    let sd_vals: Vec<f64> = if t_end_f <= death_start_f {
        vec![1.0; query_times.len()]
    } else {
        exact_all_cause_death_piecewise_checkpoints(
            death_start_f,
            t_end_f,
            birth_day,
            base_death_eta,
            death_mods,
            &query_times,
        )
        .into_iter()
        .map(|(_, s)| s)
        .collect()
    };
    let lookup_sd = |t: f64| -> f64 {
        if t <= death_start_f {
            return 1.0;
        }
        match query_times.binary_search_by(|x| x.total_cmp(&t)) {
            Ok(i) => sd_vals[i],
            Err(i) => sd_vals[i.min(sd_vals.len() - 1)],
        }
    };

    let mut cum_risk = 0.0_f64;
    let mut cum_death = 0.0_f64;
    let mut s_ev = 1.0_f64;
    let mut prev_sd = 1.0_f64;
    let mut cp_out = Vec::with_capacity(checkpoints.len());
    let mut j_idx = 0_usize;
    let n_jumps = sepsis_jumps.len();

    for &raw_cp in checkpoints {
        let cp_t = raw_cp.clamp(eff_start_f, t_end_f);
        while j_idx < n_jumps {
            let (d, q) = sepsis_jumps[j_idx];
            let df = f64::from(d);
            if df >= cp_t {
                break;
            }
            if df >= eff_start_f && df < t_end_f {
                let sd = lookup_sd(df);
                if sd < prev_sd {
                    cum_death += s_ev * (prev_sd - sd);
                    prev_sd = sd;
                }
                cum_risk += s_ev * prev_sd * q;
                s_ev *= 1.0 - q;
            }
            j_idx += 1;
        }
        let sd_cp = lookup_sd(cp_t);
        if sd_cp < prev_sd {
            cum_death += s_ev * (prev_sd - sd_cp);
            prev_sd = sd_cp;
        }
        cp_out.push((cum_risk.clamp(0.0, 1.0), (s_ev * prev_sd).clamp(0.0, 1.0)));
    }

    while j_idx < n_jumps {
        let (d, q) = sepsis_jumps[j_idx];
        let df = f64::from(d);
        if df >= eff_start_f && df < t_end_f {
            let sd = lookup_sd(df);
            if sd < prev_sd {
                cum_death += s_ev * (prev_sd - sd);
                prev_sd = sd;
            }
            cum_risk += s_ev * prev_sd * q;
            s_ev *= 1.0 - q;
        }
        j_idx += 1;
    }
    let sd_end = lookup_sd(t_end_f);
    if sd_end < prev_sd {
        cum_death += s_ev * (prev_sd - sd_end);
        prev_sd = sd_end;
    }
    let true_survival = (s_ev * prev_sd).clamp(0.0, 1.0);
    (
        CompetingRiskSummary {
            true_risk: cum_risk.clamp(0.0, 1.0),
            true_survival,
            true_competing_death_risk: cum_death.clamp(0.0, 1.0),
            true_annual_hazard: initial_event_rate,
        },
        cp_out,
    )
}

/// Evaluate the cardiovascular nonlinear OU lab hazard multiplier at `day`.
#[allow(clippy::too_many_arguments)]
#[inline]
fn eval_cardio_lab_mult(
    ou_opt: Option<&AdaptedOuChain>,
    nl: &NonlinearHazardSpec,
    day: i32,
    birth_day: i32,
    is_female: bool,
    u: [f64; 5],
    htn_day: Option<i32>,
    t2dm_day: Option<i32>,
    ckd_day: Option<i32>,
    bp_drug_start: Option<i32>,
    met_start: Option<i32>,
    dm2_start: Option<i32>,
    seed: u64,
    local_pid: i64,
) -> f64 {
    let Some(ou) = ou_opt else {
        return 1.0;
    };
    let hba1c = ou.hba1c_at(day, u, t2dm_day, met_start, dm2_start, true, seed, local_pid);
    let sbp = ou.sbp_at(day, birth_day, u, htn_day, bp_drug_start, true, seed, local_pid);
    let (_, egfr) = ou.scr_and_egfr_at(day, birth_day, is_female, u, ckd_day, true, seed, local_pid);
    nonlinear_lab_log_hr(nl, LabHazardKind::Cardiovascular, hba1c, sbp, egfr).exp()
}

/// Evaluate exact conditional risk (and optional single-pass curve checkpoints) strictly from `F_{t_0}`.
#[inline]
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn eval_one_impl(
    idx: usize,
    cohort: &OwnedOracleCohort,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    outcome: OracleOutcome,
    horizon_days: f64,
    intervention: TreatmentIntervention,
    checkpoints_rel: Option<&[f64]>,
    allow_past_cal_end: bool,
) -> Result<(CompetingRiskSummary, f64, Vec<(f64, f64)>), String> {
    let flags = cohort.state_flags[idx];
    let n_cp = checkpoints_rel.map_or(0, |c| c.len());
    if (flags & FLAG_DEAD_AT_INDEX) != 0 {
        return Ok((
            CompetingRiskSummary {
                true_risk: 0.0,
                true_survival: 0.0,
                true_competing_death_risk: 0.0,
                true_annual_hazard: 0.0,
            },
            0.0,
            vec![(0.0, 0.0); n_cp],
        ));
    }

    let person_id = cohort.person_ids[idx];
    let local_pid_i64 = person_id.saturating_sub(spec.population.person_id_offset).max(0);
    let birth_day = cohort.birth_days[idx];
    let t0 = cohort.index_days[idx];
    let u = [
        cohort.u1[idx],
        cohort.u2[idx],
        cohort.u3[idx],
        cohort.u4[idx],
        cohort.u5[idx],
    ];
    let u_unobs = cohort.u_unobs[idx];
    let u_unobs_4 = [
        u_unobs,
        cohort.u_unobs_2[idx],
        cohort.u_unobs_3[idx],
        cohort.u_unobs_4[idx],
    ];
    let gi_unobs_mult = gi_bleed_unobs_extra_v3(u_unobs_4, spec).exp();
    let stroke_unobs_mult = stroke_unobs_extra_v3(u_unobs_4, spec).exp();
    let ami_unobs_mult = ami_unobs_extra_v3(u_unobs_4, spec).exp();
    let deprivation = cohort.deprivation[idx];
    let care_seeking = cohort.care_seeking[idx];
    let adherence_pdc = cohort.adherence_pdc[idx];
    let prov_iv_nsaid = cohort.provider_iv_nsaid[idx];
    let prov_iv_anticoag = cohort.provider_iv_anticoag[idx];
    let is_female = (flags & FLAG_FEMALE) != 0;
    let female_f = if is_female { 1.0 } else { 0.0 };

    let has_htn = (flags & FLAG_HAS_HTN) != 0;
    let has_lipid = (flags & FLAG_HAS_LIPID) != 0;
    let has_t2dm = (flags & FLAG_HAS_T2DM) != 0;
    let has_ckd = (flags & FLAG_HAS_CKD) != 0;
    let has_cad = (flags & FLAG_HAS_CAD) != 0;
    let has_afib = (flags & FLAG_HAS_AFIB) != 0;
    let has_ulcer = (flags & FLAG_HAS_ULCER) != 0;
    let has_oa = (flags & FLAG_HAS_OA) != 0;
    let has_copd = (flags & FLAG_HAS_COPD) != 0;
    let has_chf = (flags & FLAG_HAS_CHF) != 0;
    let has_malig = (flags & FLAG_HAS_MALIG) != 0;
    let has_dementia = (flags & FLAG_HAS_DEMENTIA) != 0;
    let has_ami = (flags & FLAG_HAS_AMI) != 0;
    let has_stroke = (flags & FLAG_HAS_STROKE) != 0;
    let ever_nsaid = (flags & FLAG_EVER_NSAID) != 0;
    let init_on_ppi = (flags & FLAG_ON_PPI) != 0;
    let has_prior_nc = (flags & FLAG_HAS_PRIOR_TARGET_NC) != 0;
    let has_depression = (flags & FLAG_HAS_DEPRESSION) != 0;
    let has_nausea = (flags & FLAG_HAS_NAUSEA) != 0;
    let ever_ad = (flags & FLAG_EVER_AD) != 0;
    let active_ad = (flags & FLAG_ACTIVE_AD) != 0;

    let opt_day = |d: i32, fallback_has: bool| -> Option<i32> {
        if d != NO_DAY {
            Some(d)
        } else if fallback_has {
            Some(t0)
        } else {
            None
        }
    };
    let rec_day = |d: i32| -> Option<i32> { (d != NO_DAY).then_some(d) };
    let init_htn_onset = opt_day(cohort.htn_onset_days[idx], has_htn);
    let init_t2dm_onset = opt_day(cohort.t2dm_onset_days[idx], has_t2dm);
    let init_ckd_onset = opt_day(cohort.ckd_onset_days[idx], has_ckd);
    let init_afib_onset = opt_day(cohort.afib_onset_days[idx], has_afib);
    let init_oa_onset = opt_day(cohort.oa_onset_days[idx], has_oa);
    let init_dep_onset = opt_day(cohort.dep_onset_days[idx], has_depression);
    let init_htn_rec = rec_day(cohort.htn_rec_days[idx]);
    let init_t2dm_rec = rec_day(cohort.t2dm_rec_days[idx]);
    let init_afib_rec = rec_day(cohort.afib_rec_days[idx]);
    let init_oa_rec = rec_day(cohort.oa_rec_days[idx]);
    let init_dep_rec = rec_day(cohort.dep_rec_days[idx]);
    let last_sccs_ev_day = cohort.last_sccs_ev_days[idx];
    let sccs_recent_evs: &[i32] = cohort.sccs_recent_ev_days[idx].as_slice();
    let sccs_recent_exps: &[i32] = cohort.sccs_recent_exp_days[idx].as_slice();
    let init_bp_start = rec_day(cohort.bp_drug_start_days[idx]);
    let init_met_start = rec_day(cohort.met_start_days[idx]);
    let init_dm2_start = rec_day(cohort.dm2_start_days[idx]);
    let init_nsaid_start = rec_day(cohort.nsaid_start_days[idx]);
    let init_ac_start = rec_day(cohort.anticoag_start_days[idx]);
    let init_custom_arm = cohort.custom_tco_arm[idx];
    let init_custom_start = rec_day(cohort.custom_tco_start_days[idx]);

    let last_gi_day = cohort.last_gi_days[idx];
    let last_ami_day = cohort.last_ami_days[idx];
    let last_stroke_day = cohort.last_stroke_days[idx];
    let last_sepsis_day = cohort.last_sepsis_days[idx];
    let last_covid_day = cohort.last_covid_days[idx];
    let last_flu_day = cohort.last_flu_days[idx];
    let last_pneum_day = cohort.last_pneum_days[idx];
    let pc = cohort.prior_counts[idx];
    let prior_gi_count = (pc & 0xFF) as usize;
    let prior_flu_count = ((pc >> 8) & 0xFF) as usize;
    let prior_covid_count = ((pc >> 16) & 0xFF) as usize;
    let prior_pneum_count = ((pc >> 24) & 0xFF) as usize;
    let hawkes_trigger_sum = cohort.hawkes_trigger_sum[idx].max(0.0);

    let init_nsaid = NsaidArm::from_i32(cohort.nsaid_arm[idx])?;
    let init_anticoag = AnticoagArm::from_i32(cohort.anticoag_arm[idx])?;

    // Strict half-open forward risk window `[win_start, t_end_f)` matching Layer-1 continuous time.
    // For factual `predict_risk()`, censor administratively at `cal_end_excl`; for counterfactual
    // `evaluate_marginal_effect()`, integrate the full uncensored `[0, horizon_days]` potential
    // outcome trajectory (`allow_past_cal_end = true`) so RMST and Struthers-Kalbfleisch Cox HR
    // never treat administratively censored patients as immortal.
    let cal_end_excl = cal_end.saturating_add(1);
    let win_start = t0.saturating_add(1).max(cal_start);
    let horizon_end_f = f64::from(t0) + 1.0 + horizon_days;
    let t_end_f = if allow_past_cal_end {
        horizon_end_f
    } else {
        horizon_end_f.min(f64::from(cal_end_excl))
    };
    let t_end = if allow_past_cal_end {
        t_end_f.ceil() as i32
    } else {
        (t_end_f.ceil() as i32).min(cal_end_excl)
    };
    let eff_cal_end_excl = if allow_past_cal_end {
        cal_end_excl.max(t_end)
    } else {
        cal_end_excl
    };
    let eff_cal_end = eff_cal_end_excl.saturating_sub(1);
    let eff_t0 = win_start;
    let checkpoints_abs: Vec<f64> = checkpoints_rel
        .map(|rels| {
            rels.iter()
                .map(|&tau| (f64::from(t0) + 1.0 + tau).min(t_end_f))
                .collect()
        })
        .unwrap_or_default();

    // Check if single-event target already occurred at <= t0, GI 3-event lifetime cap was reached,
    // or NC is disabled in spec.
    let effective_nc_len = spec
        .clinical
        .negative_control_concepts
        .as_ref()
        .map_or(spec.clinical.negative_control_count, Vec::len);
    let target_blocked = match outcome {
        OracleOutcome::Ami => has_ami,
        OracleOutcome::Stroke => has_stroke,
        OracleOutcome::Chf => has_chf,
        OracleOutcome::Ckd => has_ckd,
        OracleOutcome::Dementia => has_dementia,
        OracleOutcome::Nausea => has_nausea,
        OracleOutcome::Pneumonia => prior_pneum_count >= 3,
        OracleOutcome::Sepsis => false,
        OracleOutcome::GiBleed => prior_gi_count >= 3,
        OracleOutcome::NegativeControl(nc_idx) => has_prior_nc || nc_idx >= effective_nc_len,
        OracleOutcome::CustomTco(tco_idx) => {
            has_prior_nc || tco_idx >= spec.clinical.custom_tcos.len()
        }
        OracleOutcome::SafetyEffect(cid) => has_prior_nc || !has_non_core_safety_effect(spec, cid),
        OracleOutcome::Death => false,
    };

    // Baseline death modifiers strictly known at <= t0
    let base_death_eta = death_linear_predictor(u, u_unobs, spec);
    let mut base_death_mods = Vec::with_capacity(12);
    if has_chf {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: eff_cal_end_excl,
            log_hr: DEATH_SHIFT_CHF,
        });
    }
    if has_malig {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: eff_cal_end_excl,
            log_hr: DEATH_SHIFT_MALIG,
        });
    }
    if has_dementia {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: eff_cal_end_excl,
            log_hr: DEATH_SHIFT_DEMENTIA,
        });
    }
    if has_ckd {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: eff_cal_end_excl,
            log_hr: DEATH_SHIFT_CKD,
        });
    }
    for (d, win, shift) in [
        (last_ami_day, DEATH_SPIKE_AMI_DAYS, DEATH_SPIKE_AMI),
        (last_stroke_day, DEATH_SPIKE_STROKE_DAYS, DEATH_SPIKE_STROKE),
        (last_sepsis_day, DEATH_SPIKE_SEPSIS_DAYS, DEATH_SPIKE_SEPSIS),
        (last_covid_day, DEATH_SPIKE_COVID_DAYS, DEATH_SPIKE_COVID),
        (last_gi_day, DEATH_SPIKE_GIBLEED_DAYS, DEATH_SPIKE_GIBLEED),
    ] {
        if d != NO_DAY {
            let exp_end = d.saturating_add(win).min(eff_cal_end_excl);
            if exp_end > win_start {
                base_death_mods.push(DeathModifier {
                    start_day: d.min(win_start),
                    end_day: exp_end,
                    log_hr: shift,
                });
            }
        }
    }
    let sccs_cfg = &spec.clinical.sccs;
    let sccs_mort_active = sccs_cfg.enabled
        && sccs_cfg.post_event_mortality_log_hr.abs() > 1e-12
        && sccs_cfg.post_event_mortality_days > 0;
    if sccs_mort_active {
        if !sccs_recent_evs.is_empty() {
            for &ev_d in sccs_recent_evs {
                let exp_end = ev_d
                    .saturating_add(sccs_cfg.post_event_mortality_days)
                    .min(eff_cal_end_excl);
                if exp_end > win_start {
                    base_death_mods.push(DeathModifier {
                        start_day: ev_d.min(win_start),
                        end_day: exp_end,
                        log_hr: sccs_cfg.post_event_mortality_log_hr,
                    });
                }
            }
        } else if last_sccs_ev_day != NO_DAY {
            let exp_end = last_sccs_ev_day
                .saturating_add(sccs_cfg.post_event_mortality_days)
                .min(eff_cal_end_excl);
            if exp_end > win_start {
                base_death_mods.push(DeathModifier {
                    start_day: last_sccs_ev_day.min(win_start),
                    end_day: exp_end,
                    log_hr: sccs_cfg.post_event_mortality_log_hr,
                });
            }
        }
    }

    let eff_active_ings: Vec<i32> = match intervention {
        TreatmentIntervention::Ingredient(target_ing) => {
            apply_ingredient_intervention(&cohort.active_effect_ings[idx], target_ing)
        }
        _ => cohort.active_effect_ings[idx].clone(),
    };
    let eff_death_lhr = active_effect_log_hr(spec, &eff_active_ings, 0);
    if eff_death_lhr.abs() > 1e-12 {
        base_death_mods.push(DeathModifier {
            start_day: win_start,
            end_day: eff_cal_end_excl,
            log_hr: eff_death_lhr,
        });
    }

    // Resolve initial (baseline) treatment arms under `intervention`.
    // Under explicit counterfactual `do(A = a)`, uniformly anchor initiation at `t0` across both
    // arms (new-initiation intervention matching `conditional_hr()`); under `Observed`, preserve
    // prevalent users' actual historical `init_*_start`.
    let (base_nsaid_arm, base_nsaid_win, base_nsaid_tx_start) = match intervention {
        TreatmentIntervention::Nsaid(a) => (
            a,
            if a == NsaidArm::None {
                None
            } else {
                Some((t0, eff_cal_end_excl))
            },
            t0,
        ),
        _ => (
            init_nsaid,
            if init_nsaid == NsaidArm::None {
                None
            } else {
                Some((t0, eff_cal_end_excl))
            },
            init_nsaid_start.unwrap_or(t0),
        ),
    };
    let (base_ac_arm, base_ac_win, base_ac_tx_start) = match intervention {
        TreatmentIntervention::Anticoag(a) => (
            a,
            if a == AnticoagArm::None {
                None
            } else {
                Some((t0, eff_cal_end_excl))
            },
            t0,
        ),
        _ => (
            init_anticoag,
            if init_anticoag == AnticoagArm::None {
                None
            } else {
                Some((t0, eff_cal_end_excl))
            },
            init_ac_start.unwrap_or(t0),
        ),
    };
    // Hold baseline PPI constant across all NSAID interventions (true Controlled Direct Effect
    // consistent with `true_structural_hr()` and `conditional_hr()`).
    let base_ppi_win = match intervention {
        TreatmentIntervention::Ppi(PpiArm::Omeprazole) => Some((t0, eff_cal_end_excl)),
        TreatmentIntervention::Ppi(PpiArm::None) => None,
        _ => {
            if init_on_ppi {
                Some((t0, eff_cal_end_excl))
            } else {
                None
            }
        }
    };
    let (base_custom_win, base_custom_tx_start) = match intervention {
        TreatmentIntervention::CustomTco(true) => (Some((t0, eff_cal_end_excl)), t0),
        TreatmentIntervention::CustomTco(false) => (None, t0),
        _ => {
            if init_custom_arm == 2 {
                (Some((t0, eff_cal_end_excl)), init_custom_start.unwrap_or(t0))
            } else {
                (None, t0)
            }
        }
    };

    // Exact instantaneous annual event hazard at `win_start` (incorporating calendar shocks,
    // non-PH/HTE, and RB-averaged OU lab shift when `nl.enabled`)
    let nl = &spec.clinical.nonlinear_hazards;
    let cs = &spec.clinical.causal_scenario;
    let age_t0 = year_bin_age(eff_t0, cal_start, birth_day);
    let age18_d = age_gate_day(birth_day, 18.0);
    let age25_d = age_gate_day(birth_day, 25.0);
    let age55_d = age_gate_day(birth_day, 55.0);
    let age_at_start =
        ((i64::from(cal_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(0.0);
    let nausea_rate = 0.11 * (0.25 * female_f + 0.25 * u[2] + 0.20 * u[4]).exp();
    let mut pending_sepsis_jumps: Vec<(i32, f64)> = Vec::new();
    if outcome == OracleOutcome::Sepsis
        && last_pneum_day != NO_DAY
        && last_pneum_day <= t0
        && t0 - last_pneum_day < 4
        && (last_sepsis_day == NO_DAY || last_sepsis_day < last_pneum_day)
    {
        let age_p = ((i64::from(last_pneum_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR
            - 50.0)
            / 18.0;
        let p_tot = sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4])
            * sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p);
        let elapsed = (t0 - last_pneum_day).clamp(0, 3) as usize;
        let p_day = (p_tot * 0.25) / (1.0 - (elapsed as f64) * p_tot * 0.25).max(1e-12);
        for r in 0..(4 - elapsed) {
            let d = last_pneum_day + 1 + (elapsed + r) as i32;
            if d >= win_start && d <= eff_cal_end && f64::from(d) < t_end_f {
                let q = (p_day / (1.0 - (r as f64) * p_day).max(1e-12)).clamp(0.0, 1.0);
                pending_sepsis_jumps.push((d, q));
            }
        }
    }
    // Prefix-exact replay of Layer-1 adapted prodromal acuity W_i(t) strictly on `[cal_start, t0 + 1)`
    // (depends solely on baseline `(seed, local_pid, cal_start, birth_day, u)` — zero future leakage!)
    let (pre_acuity, active_pre_acuity): (Vec<i32>, Vec<i32>) = if t0 >= cal_start {
        let mut ac_rng = Pcg64::for_person_feature(
            spec.seed,
            local_pid_i64 as u64,
            StreamDomain::Biology,
            FeatureTag::BioProdromalAcuity,
        );
        let pre_end = t0.saturating_add(1).min(cal_end_excl);
        let pre_pts = build_breakpoints(cal_start, pre_end, cal_start, &[]);
        let mut pre_ints = Vec::with_capacity(pre_pts.len());
        for win in pre_pts.windows(2) {
            let s = win[0];
            let e = win[1];
            let age = year_bin_age(s, cal_start, birth_day);
            pre_ints.push(HazardInterval {
                start_day: s,
                end_day: e,
                annual_rate: acuity_annual_rate(u, age),
            });
        }
        let pre = sample_piecewise_recurrent(
            &mut ac_rng,
            &pre_ints,
            ACUITY_REFRACTORY_DAYS,
            ACUITY_MAX_EVENTS,
        );
        let active: Vec<i32> = pre
            .iter()
            .copied()
            .filter(|&a| a.saturating_add(ACUITY_DURATION_DAYS) > win_start)
            .collect();
        (pre, active)
    } else {
        (Vec::new(), Vec::new())
    };
    let rem_acuity = ACUITY_MAX_EVENTS.saturating_sub(pre_acuity.len());
    let ac_next_start = pre_acuity.last().map_or(win_start.max(cal_start), |&last| {
        win_start.max(last.saturating_add(ACUITY_REFRACTORY_DAYS))
    });

    let eval_initial_rate = |ou_opt: Option<&AdaptedOuChain>| -> f64 {
        if target_blocked || win_start >= eff_cal_end_excl {
            return 0.0;
        }
        match outcome {
            OracleOutcome::Death => {
                if eff_t0 <= cal_start {
                    0.0
                } else {
                    let base_rate = exact_all_cause_death_piecewise(
                        f64::from(eff_t0),
                        f64::from(eff_t0),
                        birth_day,
                        base_death_eta,
                        &base_death_mods,
                    )
                    .true_annual_hazard;
                    if let Some(ou) = ou_opt {
                        let (_, egfr) = ou.scr_and_egfr_at(
                            eff_t0,
                            birth_day,
                            is_female,
                            u,
                            init_ckd_onset,
                            true,
                            spec.seed,
                            local_pid_i64,
                        );
                        base_rate
                            * nonlinear_lab_log_hr(nl, LabHazardKind::Mortality, 5.5, 120.0, egfr)
                                .exp()
                    } else {
                        base_rate
                    }
                }
            }
            OracleOutcome::GiBleed => {
                if last_gi_day != NO_DAY
                    && eff_t0 < last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS)
                {
                    0.0
                } else {
                    let causal_mult = if cs.enabled
                        && cs.pathway == "oa_nsaid_gibleed"
                        && base_nsaid_arm == NsaidArm::Celecoxib
                    {
                        let base_cel = gi_bleed_celecoxib_log_hr(spec);
                        let elapsed = f64::from(eff_t0 - base_nsaid_tx_start).max(0.0);
                        let age_tx = ((i64::from(base_nsaid_tx_start) - i64::from(birth_day))
                            as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        (effective_causal_log_hr(
                            spec,
                            "oa_nsaid_gibleed",
                            base_cel,
                            elapsed,
                            age_tx,
                            is_female,
                            u[0],
                            has_ulcer,
                        ) - base_cel)
                            .exp()
                    } else {
                        1.0
                    };
                    gi_bleed_annual_rate(
                        u,
                        age_t0,
                        u_unobs,
                        has_ulcer,
                        base_ac_win.is_some(),
                        base_ppi_win.is_some(),
                        base_nsaid_arm,
                        spec,
                    ) * causal_mult
                        * clinical_shock_multiplier(spec, "oa_nsaid_gibleed", eff_t0)
                        * gi_unobs_mult
                        * acuity_hazard_multiplier(
                            AcuityTarget::GiBleed,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_GIBLEED)
                }
            }
            OracleOutcome::Stroke => {
                if eff_t0 < age25_d {
                    0.0
                } else {
                    let causal_mult = if cs.enabled
                        && cs.pathway == "afib_stroke"
                        && base_ac_arm == AnticoagArm::Doac
                    {
                        let elapsed = f64::from(eff_t0 - base_ac_tx_start).max(0.0);
                        let age_tx = ((i64::from(base_ac_tx_start) - i64::from(birth_day)) as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        (effective_causal_log_hr(
                            spec,
                            "afib_stroke",
                            -0.10,
                            elapsed,
                            age_tx,
                            is_female,
                            u[0],
                            has_ulcer,
                        ) - (-0.10))
                            .exp()
                    } else {
                        1.0
                    };
                    let lab_mult = eval_cardio_lab_mult(
                        ou_opt,
                        nl,
                        eff_t0,
                        birth_day,
                        is_female,
                        u,
                        init_htn_onset,
                        init_t2dm_onset,
                        init_ckd_onset,
                        init_bp_start,
                        init_met_start,
                        init_dm2_start,
                        spec.seed,
                        local_pid_i64,
                    );
                    stroke_annual_rate(
                        u,
                        age_t0.max(25.0),
                        u_unobs,
                        has_afib,
                        has_htn,
                        base_ac_arm,
                        spec,
                    ) * causal_mult
                        * lab_mult
                        * clinical_shock_multiplier(spec, "afib_stroke", eff_t0)
                        * stroke_unobs_mult
                        * acuity_hazard_multiplier(
                            AcuityTarget::Stroke,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_STROKE)
                }
            }
            OracleOutcome::Ami => {
                if eff_t0 < age25_d {
                    0.0
                } else {
                    let lab_mult = eval_cardio_lab_mult(
                        ou_opt,
                        nl,
                        eff_t0,
                        birth_day,
                        is_female,
                        u,
                        init_htn_onset,
                        init_t2dm_onset,
                        init_ckd_onset,
                        init_bp_start,
                        init_met_start,
                        init_dm2_start,
                        spec.seed,
                        local_pid_i64,
                    );
                    ami_annual_rate(u, age_t0.max(25.0), has_cad, has_htn, has_t2dm, spec)
                        * lab_mult
                        * clinical_shock_multiplier(spec, "cardiometabolic_renal", eff_t0)
                        * ami_unobs_mult
                        * acuity_hazard_multiplier(
                            AcuityTarget::Ami,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_AMI)
                }
            }
            OracleOutcome::Chf => {
                if eff_t0 < age18_d {
                    0.0
                } else {
                    chf_annual_rate(u, age_t0.max(18.0), has_ami, spec)
                        * acuity_hazard_multiplier(
                            AcuityTarget::Chf,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_CHF)
                }
            }
            OracleOutcome::Ckd => {
                if eff_t0 < age18_d {
                    0.0
                } else {
                    let lab_mult = if let Some(ou) = ou_opt {
                        let a1c = ou.hba1c_at(
                            eff_t0,
                            u,
                            init_t2dm_onset,
                            init_met_start,
                            init_dm2_start,
                            true,
                            spec.seed,
                            local_pid_i64,
                        );
                        let sbp = ou.sbp_at(
                            eff_t0,
                            birth_day,
                            u,
                            init_htn_onset,
                            init_bp_start,
                            true,
                            spec.seed,
                            local_pid_i64,
                        );
                        nonlinear_lab_log_hr(nl, LabHazardKind::RenalMicro, a1c, sbp, 90.0).exp()
                    } else {
                        1.0
                    };
                    ckd_annual_rate(u, age_t0.max(18.0), has_t2dm, spec)
                        * lab_mult
                        * active_effect_mult(spec, &eff_active_ings, COND_CKD)
                }
            }
            OracleOutcome::Dementia => {
                if eff_t0 < age55_d {
                    0.0
                } else {
                    dementia_annual_rate(u, age_t0.max(55.0), spec)
                        * clinical_shock_multiplier(spec, "aging_dementia", eff_t0)
                        * active_effect_mult(spec, &eff_active_ings, COND_DEMENTIA)
                }
            }
            OracleOutcome::Nausea => {
                if active_ad {
                    nausea_rate * active_effect_mult(spec, &eff_active_ings, COND_NAUSEA)
                } else {
                    0.0
                }
            }
            OracleOutcome::Pneumonia => {
                if target_blocked
                    || (last_pneum_day != NO_DAY && eff_t0 < last_pneum_day.saturating_add(30))
                {
                    0.0
                } else {
                    let base_yr = pneumonia_base_daily_rate(u, age_t0, has_copd, spec)
                        * DAYS_PER_YEAR
                        * clinical_shock_multiplier(spec, "respiratory_infection", eff_t0)
                        * acuity_hazard_multiplier(
                            AcuityTarget::Pneumonia,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_PNEUMONIA);
                    let exc_yr = if hawkes_trigger_sum > 0.0 {
                        pneumonia_alpha_daily(u, age_at_start, has_copd)
                            * DAYS_PER_YEAR
                            * hawkes_trigger_sum
                            * (-0.14 * f64::from((eff_t0 - t0).max(0))).exp()
                    } else {
                        0.0
                    };
                    base_yr + exc_yr
                }
            }
            OracleOutcome::Sepsis => {
                let pending_r = pending_sepsis_jumps
                    .first()
                    .filter(|&&(d, _)| d == eff_t0)
                    .map_or(0.0, |&(_, q)| q * DAYS_PER_YEAR);
                let pneum_ready = prior_pneum_count < 3
                    && (last_pneum_day == NO_DAY || eff_t0 >= last_pneum_day.saturating_add(30));
                let fut_r = if pneum_ready {
                    let p_daily = pneumonia_base_daily_rate(u, age_t0, has_copd, spec)
                        * clinical_shock_multiplier(spec, "respiratory_infection", eff_t0)
                        * acuity_hazard_multiplier(
                            AcuityTarget::Pneumonia,
                            is_in_acuity_window(&active_pre_acuity, eff_t0),
                        )
                        + pneumonia_alpha_daily(u, age_at_start, has_copd)
                            * hawkes_trigger_sum
                            * (-0.14_f64).exp();
                    let age_p = ((i64::from(eff_t0) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR
                        - 50.0)
                        / 18.0;
                    let p_tot = sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4])
                        * sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p);
                    p_daily * DAYS_PER_YEAR * p_tot
                } else {
                    0.0
                };
                pending_r + fut_r
            }
            OracleOutcome::NegativeControl(nc_idx) => {
                negative_control_annual_rate_v3(nc_idx, age_t0, care_seeking, u, u_unobs_4, spec)
            }
            OracleOutcome::SafetyEffect(cid) => {
                if eff_t0 < age18_d {
                    0.0
                } else {
                    safety_effect_baseline_annual_rate(
                        safety_effect_base_rate(spec, cid),
                        age_t0.max(18.0),
                        care_seeking,
                        u[4],
                    ) * active_effect_mult(spec, &eff_active_ings, cid)
                }
            }
            OracleOutcome::CustomTco(tco_idx) => {
                if eff_t0 < age18_d {
                    0.0
                } else if let Some(tco) = spec.clinical.custom_tcos.get(tco_idx) {
                    let age_std = (age_t0.max(18.0) - 50.0) / 18.0;
                    let base_eta = tco.outcome_age_coef * age_std
                        + tco.outcome_u1_coef * u[0]
                        + tco.outcome_u_unobs_coef * u_unobs;
                    let tx_eff = if base_custom_win.is_some() {
                        let elapsed = f64::from(eff_t0 - base_custom_tx_start).max(0.0);
                        let age_tx = ((i64::from(base_custom_tx_start) - i64::from(birth_day))
                            as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        custom_tco_effective_log_hr(tco, elapsed, age_tx, is_female)
                    } else {
                        0.0
                    };
                    tco.baseline_outcome_annual_rate * (base_eta + tx_eff).exp()
                } else {
                    0.0
                }
            }
        }
    };
    let mut initial_event_rate = if nl.enabled {
        if horizon_days == 0.0 || t_end_f <= f64::from(win_start) {
            let seed_mix_0 = spec.seed ^ (t0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let mut sum_r = 0.0;
            for m in 0..RB_TRAJECTORIES {
                let mut trng = Pcg64::for_person(
                    seed_mix_0,
                    (local_pid_i64 as u64).wrapping_mul(256).wrapping_add(m as u64),
                    StreamDomain::Oracle,
                );
                let ou = AdaptedOuChain::new_oracle_rollout(
                    spec.seed,
                    local_pid_i64,
                    cal_start,
                    t0,
                    eff_t0.max(t0),
                    &mut trng,
                );
                sum_r += eval_initial_rate(Some(&ou));
            }
            sum_r / (RB_TRAJECTORIES as f64)
        } else {
            0.0 // populated via RB average across `traj_ou` below
        }
    } else {
        eval_initial_rate(None)
    };

    if horizon_days == 0.0 || t_end_f <= f64::from(win_start) {
        return Ok((
            CompetingRiskSummary {
                true_risk: 0.0,
                true_survival: 1.0,
                true_competing_death_risk: 0.0,
                true_annual_hazard: initial_event_rate,
            },
            0.0,
            vec![(0.0, 1.0); n_cp],
        ));
    }

    // Precompute no-future-jump baseline summary ONCE (reused in O(1) whenever a trajectory has
    // zero upstream state transitions in `(t0, t_end]` and nonlinear OU is disabled)
    let base_state = ForwardState {
        htn_day: init_htn_onset,
        t2dm_day: init_t2dm_onset,
        ckd_day: init_ckd_onset,
        cad_day: if has_cad { Some(t0) } else { None },
        ami_day: if has_ami { Some(t0) } else { None },
        afib_day: if has_afib { Some(t0) } else { None },
        ulcer_day: if has_ulcer { Some(t0) } else { None },
        bp_drug_start: init_bp_start,
        met_start: init_met_start,
        dm2_start: init_dm2_start,
        ad_nausea_window: if active_ad {
            Some((win_start, eff_cal_end_excl))
        } else {
            None
        },
        nsaid_arm: base_nsaid_arm,
        nsaid_window: base_nsaid_win,
        nsaid_tx_start: base_nsaid_tx_start,
        anticoag_arm: base_ac_arm,
        anticoag_window: base_ac_win,
        anticoag_tx_start: base_ac_tx_start,
        anticoag_switch_day: None,
        ppi_window: base_ppi_win,
        custom_tco_target_win: base_custom_win,
        custom_tco_tx_start: base_custom_tx_start,
        acuity_starts: &active_pre_acuity,
        active_effect_ings: &eff_active_ings,
        copd_day: if has_copd { Some(t0) } else { None },
        last_pneum_day,
        hawkes_trigger_sum,
        hawkes_ref_day: t0,
        hawkes_triggers: &[],
        ou_chain: None,
        death_mods: base_death_mods.clone(),
    };
    let (base_summary, base_curve) = if outcome == OracleOutcome::Sepsis {
        integrate_sepsis_discrete(
            &pending_sepsis_jumps,
            &base_state.death_mods,
            win_start,
            t_end_f,
            cal_start,
            birth_day,
            base_death_eta,
            initial_event_rate,
            if n_cp > 0 && !nl.enabled {
                &checkpoints_abs
            } else {
                &[]
            },
        )
    } else {
        let bs = integrate_trajectory(
            &base_state,
            win_start,
            t_end_f,
            cal_start,
            birth_day,
            is_female,
            u,
            u_unobs_4,
            care_seeking,
            base_death_eta,
            outcome,
            target_blocked,
            last_gi_day,
            local_pid_i64,
            initial_event_rate,
            spec,
        );
        let bc = if n_cp > 0 && !nl.enabled {
            integrate_trajectory_checkpoints(
                &base_state,
                win_start,
                t_end_f,
                cal_start,
                birth_day,
                is_female,
                u,
                u_unobs_4,
                care_seeking,
                base_death_eta,
                outcome,
                target_blocked,
                last_gi_day,
                local_pid_i64,
                &checkpoints_abs,
                spec,
            )
        } else {
            Vec::new()
        };
        (bs, bc)
    };

    // Rao-Blackwellized forward conditioning over strictly future upstream transitions in
    // `[win_start, t_end)` with exact Common Random Numbers (CRN) across counterfactuals!
    let f_start = win_start;
    let adult_f_start = f_start.max(age18_d);
    let age25_f_start = f_start.max(age25_d);
    let age55_f_start = f_start.max(age55_d);
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let (dep_mult, _, _) = pathway_override(spec, "depression_mental_health");
    let covid_start = ymd_to_days(2020, 3, 1).max(f_start);

    let mut mean_risk = 0.0;
    let mut m2_risk = 0.0;
    let mut sum_surv = 0.0;
    let mut sum_death = 0.0;
    let mut sum_init_rate = 0.0;
    let mut sum_curve = vec![(0.0_f64, 0.0_f64); n_cp];
    let seed_mix = spec.seed ^ (t0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let lag_m = spec.clinical.chronic_recognition_lag_days;
    let dus = &spec.clinical.drug_utilization;
    let gi_causal_active = cs.enabled && cs.pathway == "oa_nsaid_gibleed";
    let stroke_causal_active = cs.enabled && cs.pathway == "afib_stroke";
    let base_cel_log_hr = gi_bleed_celecoxib_log_hr(spec);
    let gi_unobs_mult = gi_bleed_unobs_extra_v3(u_unobs_4, spec).exp();
    let stroke_unobs_mult = stroke_unobs_extra_v3(u_unobs_4, spec).exp();
    let ami_unobs_mult = ami_unobs_extra_v3(u_unobs_4, spec).exp();

    let local_pid = local_pid_i64 as u64;
    for m in 0..RB_TRAJECTORIES {
        let mut trng = Pcg64::for_person(
            seed_mix,
            local_pid
                .wrapping_mul(256)
                .wrapping_add(m as u64),
            StreamDomain::Oracle,
        );
        let traj_ou: Option<AdaptedOuChain> = if nl.enabled {
            Some(AdaptedOuChain::new_oracle_rollout(
                spec.seed,
                local_pid_i64,
                cal_start,
                t0,
                t_end,
                &mut trng,
            ))
        } else {
            None
        };
        if nl.enabled {
            sum_init_rate += eval_initial_rate(traj_ou.as_ref());
        }
        let mut changed = traj_ou.is_some();

        // 0. Future adapted prodromal acuity episodes W_i(t) on [ac_next_start, t_end)
        let mut traj_acuity: Vec<i32> = active_pre_acuity.clone();
        if rem_acuity > 0 && ac_next_start < t_end {
            let ac_pts = build_breakpoints(ac_next_start, t_end, cal_start, &[]);
            let mut ac_ints = Vec::with_capacity(ac_pts.len());
            for win in ac_pts.windows(2) {
                let s = win[0];
                let e = win[1];
                let age = year_bin_age(s, cal_start, birth_day);
                ac_ints.push(HazardInterval {
                    start_day: s,
                    end_day: e,
                    annual_rate: acuity_annual_rate(u, age),
                });
            }
            let fut_ac = sample_piecewise_recurrent(
                &mut trng,
                &ac_ints,
                ACUITY_REFRACTORY_DAYS,
                rem_acuity,
            );
            if !fut_ac.is_empty() {
                traj_acuity.extend(fut_ac);
                changed = true;
            }
        }
        let push_traj_acuity_cuts = |cuts: &mut Vec<i32>| {
            for &a in &traj_acuity {
                cuts.push(a);
                cuts.push(a.saturating_add(ACUITY_DURATION_DAYS));
            }
        };

        // 1. Future upstream chronic diseases (only if absent at t0)
        let htn_day = if has_htn {
            init_htn_onset
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| htn_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let lipid_day = if has_lipid {
            Some(t0)
        } else {
            sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| lipid_annual_rate(u, age, spec),
            )
        };
        let t2dm_day = if has_t2dm {
            init_t2dm_onset
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| t2dm_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        // Future BP / T2DM baseline drug starts when nonlinear lab hazards are enabled.
        // Gated on `init_*_start.is_none()` (NOT `!has_htn`/`!has_t2dm`!) using strictly `<= t0`
        // recognition status so newly diagnosed cohorts (`t0 == onset`) and pre-index unrecognized
        // chronic disease accurately receive future Metformin, 2nd-line DM, and BP therapy.
        let mut bp_drug_start = init_bp_start;
        let mut met_start = init_met_start;
        let mut dm2_start = init_dm2_start;
        if nl.enabled {
            if bp_drug_start.is_none() {
                let htn_rec_opt = if has_htn {
                    if let Some(r) = init_htn_rec {
                        Some(r)
                    } else if lag_m > 0.0 {
                        let onset = init_htn_onset.unwrap_or(t0);
                        let cap = onset.saturating_add(1_095);
                        if t0 < cap {
                            let rem = (trng.next_exponential() * lag_m).round().max(1.0) as i32;
                            Some(t0.saturating_add(rem).min(cap))
                        } else {
                            Some(cap)
                        }
                    } else {
                        init_htn_onset
                    }
                } else {
                    htn_day.map(|hd| {
                        if lag_m > 0.0 {
                            hd.saturating_add(
                                (trng.next_exponential() * lag_m).round().min(1_095.0) as i32,
                            )
                        } else {
                            hd
                        }
                    })
                };
                if let Some(rec) = htn_rec_opt {
                    let s = rec.saturating_add(7);
                    if s > t0 && s <= eff_cal_end {
                        bp_drug_start = Some(s);
                        changed = true;
                    }
                }
            }
            if met_start.is_none() || dm2_start.is_none() {
                let t2dm_rec_opt = if has_t2dm {
                    if let Some(r) = init_t2dm_rec {
                        Some(r)
                    } else if lag_m > 0.0 {
                        let onset = init_t2dm_onset.unwrap_or(t0);
                        let cap = onset.saturating_add(1_095);
                        if t0 < cap {
                            let rem = (trng.next_exponential() * lag_m).round().max(1.0) as i32;
                            Some(t0.saturating_add(rem).min(cap))
                        } else {
                            Some(cap)
                        }
                    } else {
                        init_t2dm_onset
                    }
                } else {
                    t2dm_day.map(|td| {
                        if lag_m > 0.0 {
                            td.saturating_add(
                                (trng.next_exponential() * lag_m).round().min(1_095.0) as i32,
                            )
                        } else {
                            td
                        }
                    })
                };
                if let Some(rec) = t2dm_rec_opt {
                    if met_start.is_none() {
                        let ms = rec.saturating_add(7);
                        if ms > t0 && ms <= eff_cal_end {
                            met_start = Some(ms);
                            changed = true;
                        }
                    }
                    if dm2_start.is_none() {
                        let esc_s = f_start.max(rec.saturating_add(60));
                        if esc_s < t_end {
                            let mut esc_cuts = Vec::with_capacity(1);
                            if let Some(hd) = htn_day {
                                esc_cuts.push(hd);
                            }
                            if let Some(sec) = sample_pw_oracle(
                                &mut trng,
                                esc_s,
                                t_end,
                                cal_start,
                                birth_day,
                                18.0,
                                &esc_cuts,
                                |s, _| {
                                    dm2_escalation_annual_rate_v3(
                                        u,
                                        htn_day.is_some_and(|hd| s >= hd),
                                        has_cad,
                                        u_unobs_4,
                                        spec,
                                    )
                                },
                            ) {
                                dm2_start = Some(sec);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        let ckd_day = if has_ckd {
            init_ckd_onset
        } else if outcome == OracleOutcome::Ckd {
            None
        } else {
            let mut cuts: Vec<i32> = t2dm_day.into_iter().collect();
            if let Some(ref ou) = traj_ou {
                ou.push_knot_cuts(adult_f_start, t_end, &mut cuts);
                cuts.extend([htn_day, bp_drug_start, met_start, dm2_start].into_iter().flatten());
            }
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &cuts,
                |s, age| {
                    let base = ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec)
                        * active_effect_mult(spec, &eff_active_ings, COND_CKD);
                    if let Some(ref ou) = traj_ou {
                        let a1c = ou.hba1c_at(
                            s, u, t2dm_day, met_start, dm2_start, true, spec.seed, local_pid_i64,
                        );
                        let sbp = ou.sbp_at(
                            s,
                            birth_day,
                            u,
                            htn_day,
                            bp_drug_start,
                            true,
                            spec.seed,
                            local_pid_i64,
                        );
                        base * nonlinear_lab_log_hr(nl, LabHazardKind::RenalMicro, a1c, sbp, 90.0)
                            .exp()
                    } else {
                        base
                    }
                },
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let cad_day = if has_cad {
            Some(t0)
        } else {
            let mut cuts = Vec::with_capacity(3);
            if let Some(d) = htn_day {
                cuts.push(d);
            }
            if let Some(d) = t2dm_day {
                cuts.push(d);
            }
            if let Some(d) = lipid_day {
                cuts.push(d);
            }
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &cuts,
                |s, age| {
                    cad_annual_rate(
                        u,
                        age,
                        female_f,
                        htn_day.is_some_and(|x| s >= x),
                        t2dm_day.is_some_and(|x| s >= x),
                        lipid_day.is_some_and(|x| s >= x),
                        spec,
                    )
                },
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let afib_day = if has_afib {
            Some(t0)
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| afib_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let ulcer_day = if has_ulcer {
            Some(t0)
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| ulcer_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let oa_day = if has_oa {
            Some(t0)
        } else {
            sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| oa_annual_rate(u, age, spec),
            )
        };
        let copd_day = if has_copd {
            Some(t0)
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| copd_annual_rate(u, age, spec),
            );
            if d.is_some() && outcome == OracleOutcome::Pneumonia {
                changed = true;
            }
            d
        };
        let mut ag_cuts = Vec::with_capacity(4);
        push_clinical_shock_cuts(spec, "aging_dementia", &mut ag_cuts);
        let malig_day = if has_malig {
            Some(t0)
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &ag_cuts,
                |s, age| {
                    malignancy_annual_rate(u, age, spec)
                        * clinical_shock_multiplier(spec, "aging_dementia", s)
                },
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let dem_day = if has_dementia {
            Some(t0)
        } else if outcome == OracleOutcome::Dementia {
            None
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                age55_f_start,
                t_end,
                cal_start,
                birth_day,
                55.0,
                &ag_cuts,
                |s, age| {
                    dementia_annual_rate(u, age, spec)
                        * clinical_shock_multiplier(spec, "aging_dementia", s)
                        * active_effect_mult(spec, &eff_active_ings, COND_DEMENTIA)
                },
            );
            if d.is_some() {
                changed = true;
            }
            d
        };

        // 2. Future treatment initiation / discontinuation / switching (respecting sustained `do(A = a)`)
        let (mut ac_arm, mut ac_win, mut ac_tx_start) =
            (base_ac_arm, base_ac_win, base_ac_tx_start);
        let mut ac_switch_day: Option<i32> = None;
        if !matches!(intervention, TreatmentIntervention::Anticoag(_)) {
            if init_anticoag != AnticoagArm::None {
                let sd_opt = sample_piecewise_exp(
                    &mut trng,
                    &[HazardInterval {
                        start_day: f_start,
                        end_day: t_end,
                        annual_rate: anticoag_stop_annual_rate(adherence_pdc),
                    }],
                );
                let eff_stop = if let Some(sd) = sd_opt {
                    ac_win = Some((t0, sd));
                    changed = true;
                    sd
                } else {
                    eff_cal_end_excl
                };
                // Model conditional future Warfarin -> DOAC switch given still on Warfarin at `t0`
                if init_anticoag == AnticoagArm::Warfarin
                    && dus.enabled
                    && dus.warfarin_to_doac_switch_prob > 0.0
                {
                    let p_sw = dus.warfarin_to_doac_switch_prob;
                    let init_s = init_ac_start.unwrap_or(t0);
                    let elapsed = f64::from(t0 - init_s).max(0.0);
                    let s_lag = if elapsed < 45.0 {
                        1.0
                    } else if elapsed >= 900.0 {
                        0.0
                    } else {
                        (-(elapsed - 45.0) / 210.0).exp()
                    };
                    let denom = (1.0 - p_sw) + p_sw * s_lag;
                    let p_cond = if denom > 1e-15 {
                        (p_sw * s_lag / denom).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    if p_cond > 0.0 && trng.next_bernoulli(p_cond) {
                        let sw = if elapsed < 45.0 {
                            let lag =
                                (45.0 + trng.next_exponential() * 210.0).clamp(45.0, 900.0) as i32;
                            init_s.saturating_add(lag)
                        } else {
                            let rem = (trng.next_exponential() * 210.0) as i32;
                            t0.saturating_add(1)
                                .saturating_add(rem)
                                .min(init_s.saturating_add(900))
                        };
                        if sw >= f_start && sw < eff_stop && sw <= eff_cal_end {
                            ac_switch_day = Some(sw);
                            changed = true;
                        }
                    }
                }
            } else {
                let afib_rec_opt = if has_afib {
                    if init_afib_rec.is_none() && lag_m > 0.0 {
                        let onset = init_afib_onset.unwrap_or(t0);
                        let cap = onset.saturating_add(1_095);
                        if t0 < cap {
                            let rem = (trng.next_exponential() * lag_m).round().max(1.0) as i32;
                            let r = t0.saturating_add(rem).min(cap);
                            if r < t_end { Some(r) } else { None }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    afib_day.and_then(|af_d| {
                        let r = if lag_m > 0.0 {
                            af_d.saturating_add(
                                (trng.next_exponential() * lag_m).round().min(1_095.0) as i32,
                            )
                        } else {
                            af_d
                        };
                        if r < t_end { Some(r) } else { None }
                    })
                };
                if let Some(af_rec) = afib_rec_opt {
                    let age_init = ((i64::from(af_rec) - i64::from(birth_day)) as f64
                        / DAYS_PER_YEAR)
                        .max(18.0);
                    let p_tr = p_afib_treat_fn(
                        age_init,
                        htn_day.is_some_and(|x| x <= af_rec),
                        t2dm_day.is_some_and(|x| x <= af_rec),
                        cad_day.is_some_and(|x| x <= af_rec),
                        u_unobs,
                        prov_iv_anticoag,
                        spec,
                    );
                    if trng.next_bernoulli(p_tr) {
                        let p_doac = p_afib_doac_fn_v3(
                            af_rec,
                            age_init,
                            ckd_day.is_some_and(|x| x <= af_rec),
                            ulcer_day.is_some_and(|x| x <= af_rec),
                            deprivation,
                            u_unobs_4,
                            prov_iv_anticoag,
                            spec,
                        );
                        let is_doac = trng.next_bernoulli(p_doac);
                        let sd = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: af_rec.saturating_add(1),
                                end_day: t_end,
                                annual_rate: anticoag_stop_annual_rate(adherence_pdc),
                            }],
                        )
                        .unwrap_or(eff_cal_end_excl);
                        ac_arm = if is_doac {
                            AnticoagArm::Doac
                        } else {
                            AnticoagArm::Warfarin
                        };
                        ac_win = Some((af_rec, sd));
                        ac_tx_start = af_rec;
                        if !is_doac
                            && dus.enabled
                            && dus.warfarin_to_doac_switch_prob > 0.0
                            && trng.next_bernoulli(dus.warfarin_to_doac_switch_prob)
                        {
                            let sw_lag = (45.0 + trng.next_exponential() * 210.0)
                                .clamp(45.0, 900.0) as i32;
                            let sw = af_rec.saturating_add(sw_lag);
                            if sw < sd && sw <= eff_cal_end {
                                ac_switch_day = Some(sw);
                            }
                        }
                        changed = true;
                    }
                }
            }
        }

        let (mut ns_arm, mut ns_win, mut ns_tx_start) =
            (base_nsaid_arm, base_nsaid_win, base_nsaid_tx_start);
        let mut ppi_win = base_ppi_win;
        let fix_nsaid = matches!(intervention, TreatmentIntervention::Nsaid(_));
        let fix_ppi = matches!(intervention, TreatmentIntervention::Ppi(_));
        if !fix_nsaid {
            if init_nsaid != NsaidArm::None {
                if let Some(sd) = sample_piecewise_exp(
                    &mut trng,
                    &[HazardInterval {
                        start_day: f_start,
                        end_day: t_end,
                        annual_rate: nsaid_stop_annual_rate(adherence_pdc),
                    }],
                ) {
                    ns_win = Some((t0, sd));
                    if init_on_ppi && !fix_ppi {
                        ppi_win = Some((t0, sd));
                    }
                    changed = true;
                }
            } else if !ever_nsaid {
                let oa_wait_start = if has_oa {
                    if init_oa_rec.is_some() || lag_m <= 0.0 {
                        Some(f_start)
                    } else {
                        let onset = init_oa_onset.unwrap_or(t0);
                        let cap = onset.saturating_add(1_095);
                        if t0 < cap {
                            let rem = (trng.next_exponential() * lag_m).round().max(1.0) as i32;
                            let r = t0.saturating_add(rem).min(cap);
                            if r < t_end { Some(r) } else { None }
                        } else {
                            Some(f_start)
                        }
                    }
                } else {
                    oa_day.and_then(|od| {
                        let r = if lag_m > 0.0 {
                            od.saturating_add(
                                (trng.next_exponential() * lag_m).round().min(1_095.0) as i32,
                            )
                        } else {
                            od
                        };
                        if r < t_end { Some(r) } else { None }
                    })
                };
                if let Some(ws) = oa_wait_start {
                    if let Some(init_d) = sample_piecewise_exp(
                        &mut trng,
                        &[HazardInterval {
                            start_day: ws,
                            end_day: t_end,
                            annual_rate: OA_NSAID_INIT_ANNUAL_RATE,
                        }],
                    ) {
                        let age_init = ((i64::from(init_d) - i64::from(birth_day)) as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        let p_cel = p_celecoxib_fn_v3(
                            age_init,
                            ulcer_day.is_some_and(|x| x <= init_d),
                            htn_day.is_some_and(|x| x <= init_d),
                            cad_day.is_some_and(|x| x <= init_d),
                            u_unobs_4,
                            prov_iv_nsaid,
                            spec,
                        );
                        let is_cel = trng.next_bernoulli(p_cel);
                        let sd = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: init_d.saturating_add(1),
                                end_day: t_end,
                                annual_rate: nsaid_stop_annual_rate(adherence_pdc),
                            }],
                        )
                        .unwrap_or(eff_cal_end_excl);
                        ns_arm = if is_cel {
                            NsaidArm::Celecoxib
                        } else {
                            NsaidArm::NonSelective
                        };
                        ns_win = Some((init_d, sd));
                        ns_tx_start = init_d;
                        if !fix_ppi
                            && trng.next_bernoulli(p_ppi_fn(
                                age_init,
                                ulcer_day.is_some_and(|x| x <= init_d),
                            ))
                        {
                            ppi_win = Some((init_d, sd));
                        }
                        changed = true;
                    }
                }
            }
        }

        // Future Custom TCO initiation / discontinuation (only for `OracleOutcome::CustomTco`)
        let (mut custom_win, mut custom_tx_start) = (base_custom_win, base_custom_tx_start);
        if let OracleOutcome::CustomTco(tco_idx) = outcome {
            if !matches!(intervention, TreatmentIntervention::CustomTco(_)) {
                if let Some(tco) = spec.clinical.custom_tcos.get(tco_idx) {
                    if init_custom_arm == 2 && tco.treatment_stop_annual_rate > 0.0 {
                        if let Some(sd) = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: f_start,
                                end_day: t_end,
                                annual_rate: tco.treatment_stop_annual_rate,
                            }],
                        ) {
                            custom_win = Some((t0, sd));
                            changed = true;
                        }
                    } else if init_custom_arm == 0
                        && adult_f_start < t_end
                        && tco.initiation_annual_rate > 0.0
                    {
                        if let Some(init_d) = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: adult_f_start,
                                end_day: t_end,
                                annual_rate: tco.initiation_annual_rate,
                            }],
                        ) {
                            let age_init = ((i64::from(init_d) - i64::from(birth_day)) as f64
                                / DAYS_PER_YEAR)
                                .max(18.0);
                            let age_std_i = (age_init - 50.0) / 18.0;
                            let p_t = sigmoid(
                                tco.propensity_intercept
                                    + tco.propensity_age_coef * age_std_i
                                    + tco.propensity_u1_coef * u[0]
                                    + tco.propensity_u_unobs_coef * u_unobs,
                            );
                            if trng.next_bernoulli(p_t) {
                                let sd = if tco.treatment_stop_annual_rate > 0.0 {
                                    sample_piecewise_exp(
                                        &mut trng,
                                        &[HazardInterval {
                                            start_day: init_d.saturating_add(1),
                                            end_day: t_end,
                                            annual_rate: tco.treatment_stop_annual_rate,
                                        }],
                                    )
                                    .unwrap_or(eff_cal_end_excl)
                                } else {
                                    eff_cal_end_excl
                                };
                                custom_win = Some((init_d, sd));
                                custom_tx_start = init_d;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        // 3. Future acute mortality-modifier events (excluding the target outcome itself!)
        let mut death_mods = base_death_mods.clone();
        if !has_ckd {
            if let Some(d) = ckd_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: eff_cal_end_excl,
                    log_hr: DEATH_SHIFT_CKD,
                });
            }
        }
        if !has_malig {
            if let Some(d) = malig_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: eff_cal_end_excl,
                    log_hr: DEATH_SHIFT_MALIG,
                });
            }
        }
        if !has_dementia {
            if let Some(d) = dem_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: eff_cal_end_excl,
                    log_hr: DEATH_SHIFT_DEMENTIA,
                });
            }
        }

        // Future AMI -> acute death spike + future CHF elevation
        let future_ami = if outcome == OracleOutcome::Ami || has_ami {
            None
        } else {
            let mut cuts = Vec::with_capacity(10);
            if let Some(d) = cad_day {
                cuts.push(d);
            }
            if let Some(d) = htn_day {
                cuts.push(d);
            }
            if let Some(d) = t2dm_day {
                cuts.push(d);
            }
            if let Some(ref ou) = traj_ou {
                ou.push_knot_cuts(age25_f_start, t_end, &mut cuts);
                cuts.extend([ckd_day, bp_drug_start, met_start, dm2_start].into_iter().flatten());
            }
            push_clinical_shock_cuts(spec, "cardiometabolic_renal", &mut cuts);
            push_traj_acuity_cuts(&mut cuts);
            sample_pw_oracle(
                &mut trng,
                age25_f_start,
                t_end,
                cal_start,
                birth_day,
                25.0,
                &cuts,
                |s, age| {
                    let base = ami_annual_rate(
                        u,
                        age,
                        cad_day.is_some_and(|x| s >= x),
                        htn_day.is_some_and(|x| s >= x),
                        t2dm_day.is_some_and(|x| s >= x),
                        spec,
                    ) * clinical_shock_multiplier(spec, "cardiometabolic_renal", s)
                        * ami_unobs_mult
                        * acuity_hazard_multiplier(
                            AcuityTarget::Ami,
                            is_in_acuity_window(&traj_acuity, s),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_AMI);
                    base * eval_cardio_lab_mult(
                        traj_ou.as_ref(),
                        nl,
                        s,
                        birth_day,
                        is_female,
                        u,
                        htn_day,
                        t2dm_day,
                        ckd_day,
                        bp_drug_start,
                        met_start,
                        dm2_start,
                        spec.seed,
                        local_pid_i64,
                    )
                },
            )
        };
        if let Some(d) = future_ami {
            changed = true;
            death_mods.push(DeathModifier {
                start_day: d,
                end_day: d.saturating_add(DEATH_SPIKE_AMI_DAYS).min(eff_cal_end_excl),
                log_hr: DEATH_SPIKE_AMI,
            });
        }
        let eff_ami_day = if has_ami { Some(t0) } else { future_ami };

        // Future CHF -> chronic death shift (self-excluded when target is CHF)
        if outcome != OracleOutcome::Chf && !has_chf {
            let mut cuts: Vec<i32> = future_ami.into_iter().collect();
            push_traj_acuity_cuts(&mut cuts);
            if let Some(cd) = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &cuts,
                |s, age| {
                    chf_annual_rate(u, age, eff_ami_day.is_some_and(|ad| s >= ad), spec)
                        * acuity_hazard_multiplier(
                            AcuityTarget::Chf,
                            is_in_acuity_window(&traj_acuity, s),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_CHF)
                },
            ) {
                changed = true;
                death_mods.push(DeathModifier {
                    start_day: cd,
                    end_day: eff_cal_end_excl,
                    log_hr: DEATH_SHIFT_CHF,
                });
            }
        }

        // Future Stroke -> acute death spike (when target is not Stroke)
        if outcome != OracleOutcome::Stroke && !has_stroke {
            let mut cuts = Vec::with_capacity(12);
            if let Some(d) = afib_day {
                cuts.push(d);
            }
            if let Some(d) = htn_day {
                cuts.push(d);
            }
            if let Some((s, e)) = ac_win {
                cuts.push(s);
                cuts.push(e);
                if stroke_causal_active {
                    cuts.push(ac_tx_start.saturating_add(cs.changepoint_days));
                }
            }
            if let Some(sw) = ac_switch_day {
                cuts.push(sw);
                if stroke_causal_active {
                    cuts.push(sw.saturating_add(cs.changepoint_days));
                }
            }
            if stroke_causal_active {
                if let Some(ud) = ulcer_day {
                    cuts.push(ud);
                }
            }
            if let Some(ref ou) = traj_ou {
                ou.push_knot_cuts(age25_f_start, t_end, &mut cuts);
                cuts.extend(
                    [ckd_day, t2dm_day, bp_drug_start, met_start, dm2_start]
                        .into_iter()
                        .flatten(),
                );
            }
            push_clinical_shock_cuts(spec, "afib_stroke", &mut cuts);
            push_traj_acuity_cuts(&mut cuts);
            if let Some(d) = sample_pw_oracle(
                &mut trng,
                age25_f_start,
                t_end,
                cal_start,
                birth_day,
                25.0,
                &cuts,
                |s, age| {
                    let ac_now = match ac_win {
                        Some((a, b)) if s >= a && s < b => {
                            if ac_switch_day.is_some_and(|sw| s >= sw) {
                                AnticoagArm::Doac
                            } else {
                                ac_arm
                            }
                        }
                        _ => AnticoagArm::None,
                    };
                    let causal_mult = if stroke_causal_active && ac_now == AnticoagArm::Doac {
                        let tx_s = match ac_switch_day {
                            Some(sw) if s >= sw => sw,
                            _ => ac_tx_start,
                        };
                        let elapsed = f64::from(s - tx_s).max(0.0);
                        let age_tx = ((i64::from(tx_s) - i64::from(birth_day)) as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        (effective_causal_log_hr(
                            spec,
                            "afib_stroke",
                            -0.10,
                            elapsed,
                            age_tx,
                            is_female,
                            u[0],
                            ulcer_day.is_some_and(|ud| s >= ud),
                        ) - (-0.10))
                            .exp()
                    } else {
                        1.0
                    };
                    let base = stroke_annual_rate(
                        u,
                        age,
                        u_unobs,
                        afib_day.is_some_and(|x| s >= x),
                        htn_day.is_some_and(|x| s >= x),
                        ac_now,
                        spec,
                    ) * causal_mult
                        * clinical_shock_multiplier(spec, "afib_stroke", s)
                        * stroke_unobs_mult
                        * acuity_hazard_multiplier(
                            AcuityTarget::Stroke,
                            is_in_acuity_window(&traj_acuity, s),
                        )
                        * active_effect_mult(spec, &eff_active_ings, COND_STROKE);
                    base * eval_cardio_lab_mult(
                        traj_ou.as_ref(),
                        nl,
                        s,
                        birth_day,
                        is_female,
                        u,
                        htn_day,
                        t2dm_day,
                        ckd_day,
                        bp_drug_start,
                        met_start,
                        dm2_start,
                        spec.seed,
                        local_pid_i64,
                    )
                },
            ) {
                changed = true;
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: d.saturating_add(DEATH_SPIKE_STROKE_DAYS).min(eff_cal_end_excl),
                    log_hr: DEATH_SPIKE_STROKE,
                });
            }
        }

        // Future GI Bleed -> acute death spike (respecting lifetime 3-bleed cap & refractory gap!)
        let rem_gi = 3_usize.saturating_sub(prior_gi_count);
        if outcome != OracleOutcome::GiBleed && rem_gi > 0 {
            let gi_start = if last_gi_day != NO_DAY {
                f_start.max(last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS))
            } else {
                f_start
            };
            if gi_start < t_end {
                let mut cuts = Vec::with_capacity(10);
                if let Some(d) = ulcer_day {
                    cuts.push(d);
                }
                if let Some((s, e)) = ac_win {
                    cuts.push(s);
                    cuts.push(e);
                }
                if let Some((s, e)) = ns_win {
                    cuts.push(s);
                    cuts.push(e);
                    if gi_causal_active {
                        cuts.push(ns_tx_start.saturating_add(cs.changepoint_days));
                    }
                }
                if let Some((s, e)) = ppi_win {
                    cuts.push(s);
                    cuts.push(e);
                }
                push_clinical_shock_cuts(spec, "oa_nsaid_gibleed", &mut cuts);
                push_traj_acuity_cuts(&mut cuts);
                let pts = build_breakpoints(gi_start, t_end, cal_start, &cuts);
                let mut gi_ints = Vec::with_capacity(pts.len());
                for win in pts.windows(2) {
                    let s = win[0];
                    let e = win[1];
                    let age = year_bin_age(s, cal_start, birth_day);
                    let ns_now = match ns_win {
                        Some((a, b)) if s >= a && s < b => ns_arm,
                        _ => NsaidArm::None,
                    };
                    let causal_mult = if gi_causal_active && ns_now == NsaidArm::Celecoxib {
                        let elapsed = f64::from(s - ns_tx_start).max(0.0);
                        let age_tx = ((i64::from(ns_tx_start) - i64::from(birth_day)) as f64
                            / DAYS_PER_YEAR)
                            .max(18.0);
                        (effective_causal_log_hr(
                            spec,
                            "oa_nsaid_gibleed",
                            base_cel_log_hr,
                            elapsed,
                            age_tx,
                            is_female,
                            u[0],
                            ulcer_day.is_some_and(|x| s >= x),
                        ) - base_cel_log_hr)
                            .exp()
                    } else {
                        1.0
                    };
                    gi_ints.push(HazardInterval {
                        start_day: s,
                        end_day: e,
                        annual_rate: gi_bleed_annual_rate(
                            u,
                            age,
                            u_unobs,
                            ulcer_day.is_some_and(|x| s >= x),
                            ac_win.is_some_and(|(a, b)| s >= a && s < b),
                            ppi_win.is_some_and(|(a, b)| s >= a && s < b),
                            ns_now,
                            spec,
                        ) * causal_mult
                            * clinical_shock_multiplier(spec, "oa_nsaid_gibleed", s)
                            * gi_unobs_mult
                            * acuity_hazard_multiplier(
                                AcuityTarget::GiBleed,
                                is_in_acuity_window(&traj_acuity, s),
                            )
                            * active_effect_mult(spec, &eff_active_ings, COND_GIBLEED),
                    });
                }
                for bd in sample_piecewise_recurrent(
                    &mut trng,
                    &gi_ints,
                    GI_BLEED_REFRACTORY_DAYS,
                    rem_gi,
                ) {
                    changed = true;
                    death_mods.push(DeathModifier {
                        start_day: bd,
                        end_day: bd.saturating_add(DEATH_SPIKE_GIBLEED_DAYS).min(eff_cal_end_excl),
                        log_hr: DEATH_SPIKE_GIBLEED,
                    });
                }
            }
        }

        // Future Flu / COVID -> Hawkes Pneumonia -> Sepsis acute death spikes
        // (Carrying exact pre-index caps, refractory periods, and memoryless Hawkes trigger sum!)
        let rem_flu = 3_usize.saturating_sub(prior_flu_count);
        let flu_start = if last_flu_day != NO_DAY {
            f_start.max(last_flu_day.saturating_add(120))
        } else {
            f_start
        };
        let flu_rate = 0.045 * resp_mult * (0.30 * u[3]).exp();
        let mut triggers = if rem_flu > 0 && flu_start < t_end {
            sample_seasonal_recurrent(&mut trng, flu_start, t_end, flu_rate, 0.65, 15.0, 120, rem_flu)
        } else {
            Vec::new()
        };
        let rem_covid = 2_usize.saturating_sub(prior_covid_count);
        let eff_covid_start = if last_covid_day != NO_DAY {
            covid_start.max(last_covid_day.saturating_add(180))
        } else {
            covid_start
        };
        if rem_covid > 0 && eff_covid_start < t_end {
            let covid_rate = 0.065 * resp_mult * (0.25 * u[3] + 0.15 * deprivation).exp();
            for cd in sample_seasonal_recurrent(
                &mut trng,
                eff_covid_start,
                t_end,
                covid_rate,
                0.40,
                340.0,
                180,
                rem_covid,
            ) {
                changed = true;
                death_mods.push(DeathModifier {
                    start_day: cd,
                    end_day: cd.saturating_add(DEATH_SPIKE_COVID_DAYS).min(eff_cal_end_excl),
                    log_hr: DEATH_SPIKE_COVID,
                });
                triggers.push(cd);
            }
        }
        triggers.sort_unstable();
        if outcome == OracleOutcome::Pneumonia && !triggers.is_empty() {
            changed = true;
        }

        // Pre-index recent pneumonia (within 0..3 days before index, without prior post-pneumonia
        // sepsis) still carries a live 1..=4 day conditional probability of triggering sepsis.
        if outcome != OracleOutcome::Sepsis
            && last_pneum_day != NO_DAY
            && last_pneum_day <= t0
            && t0 - last_pneum_day < 4
            && (last_sepsis_day == NO_DAY || last_sepsis_day < last_pneum_day)
        {
            let age_p = ((i64::from(last_pneum_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR
                - 50.0)
                / 18.0;
            let p_ip = sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4]);
            let p_sep = sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p);
            let p_tot = p_ip * p_sep;
            let elapsed = (t0 - last_pneum_day).clamp(0, 4) as f64;
            let rem = 4.0 - elapsed;
            let p_cond = ((p_tot * (rem / 4.0)) / (1.0 - p_tot * (elapsed / 4.0)).max(1e-12))
                .clamp(0.0, 1.0);
            if trng.next_bernoulli(p_cond) {
                let sd = t0 + 1 + (trng.next_uniform_open01() * rem) as i32;
                if sd <= eff_cal_end {
                    changed = true;
                    death_mods.push(DeathModifier {
                        start_day: sd,
                        end_day: sd.saturating_add(DEATH_SPIKE_SEPSIS_DAYS).min(eff_cal_end_excl),
                        log_hr: DEATH_SPIKE_SEPSIS,
                    });
                }
            }
        }

        let rem_pneum = 3_usize.saturating_sub(prior_pneum_count);
        let pneum_start = if last_pneum_day != NO_DAY {
            f_start.max(last_pneum_day.saturating_add(30))
        } else {
            f_start
        };
        let mut sepsis_jumps = if outcome == OracleOutcome::Sepsis {
            pending_sepsis_jumps.clone()
        } else {
            Vec::new()
        };
        if outcome != OracleOutcome::Pneumonia && rem_pneum > 0 && pneum_start < t_end {
            let mut p_cuts: Vec<i32> = copd_day.into_iter().collect();
            push_clinical_shock_cuts(spec, "respiratory_infection", &mut p_cuts);
            push_traj_acuity_cuts(&mut p_cuts);
            let p_pts = build_breakpoints(pneum_start, t_end, cal_start, &p_cuts);
            let mut p_base = Vec::with_capacity(p_pts.len());
            for win in p_pts.windows(2) {
                let s = win[0];
                let e = win[1];
                let age = year_bin_age(s, cal_start, birth_day);
                p_base.push(HazardInterval {
                    start_day: s,
                    end_day: e,
                    annual_rate: pneumonia_base_daily_rate(
                        u,
                        age,
                        copd_day.is_some_and(|x| s >= x),
                        spec,
                    ) * clinical_shock_multiplier(spec, "respiratory_infection", s)
                        * acuity_hazard_multiplier(
                            AcuityTarget::Pneumonia,
                            is_in_acuity_window(&traj_acuity, s),
                        ),
                });
            }
            let p_days = sample_hawkes_events_piecewise(
                &mut trng,
                pneum_start,
                t_end,
                &p_base,
                &triggers,
                hawkes_trigger_sum,
                t0,
                copd_day,
                pneumonia_alpha_daily(u, age_at_start, false),
                pneumonia_alpha_daily(u, age_at_start, true),
                0.14,
                30,
                rem_pneum,
            );
            for pd in p_days {
                let age_p =
                    ((i64::from(pd) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR - 50.0) / 18.0;
                if outcome == OracleOutcome::Sepsis {
                    let p_tot = sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4])
                        * sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p);
                    let p_day = p_tot * 0.25;
                    for r in 0..4_usize {
                        let d = pd + 1 + r as i32;
                        if d >= win_start && d <= eff_cal_end && f64::from(d) < t_end_f {
                            let q = (p_day / (1.0 - (r as f64) * p_day).max(1e-12)).clamp(0.0, 1.0);
                            sepsis_jumps.push((d, q));
                            changed = true;
                        }
                    }
                } else {
                    let is_ip = trng.next_bernoulli(sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4]));
                    if is_ip && trng.next_bernoulli(sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p)) {
                        let sd = pd + 1 + (trng.next_uniform_open01() * 4.0) as i32;
                        if sd <= eff_cal_end {
                            changed = true;
                            death_mods.push(DeathModifier {
                                start_day: sd,
                                end_day: sd.saturating_add(DEATH_SPIKE_SEPSIS_DAYS).min(eff_cal_end_excl),
                                log_hr: DEATH_SPIKE_SEPSIS,
                            });
                        }
                    }
                }
            }
        }

        // Future Depression -> SSRI/SNRI rollout strictly for `OracleOutcome::Nausea`
        // (isolated behind `outcome == OracleOutcome::Nausea` so other outcomes' RNG streams are untouched)
        let mut ad_nausea_win = if active_ad {
            Some((win_start, eff_cal_end_excl))
        } else {
            None
        };
        if outcome == OracleOutcome::Nausea && !has_nausea {
            let ad_stop_rate = 0.70 * (1.45 - adherence_pdc);
            if active_ad {
                if let Some(sd) = sample_piecewise_exp(
                    &mut trng,
                    &[HazardInterval {
                        start_day: f_start,
                        end_day: t_end,
                        annual_rate: ad_stop_rate,
                    }],
                ) {
                    ad_nausea_win = Some((win_start, sd.saturating_add(1)));
                    changed = true;
                }
            } else if !ever_ad {
                let dep_rec_opt = if let Some(dr) = init_dep_rec {
                    Some(dr)
                } else if has_depression {
                    if lag_m > 0.0 {
                        let onset = init_dep_onset.unwrap_or(t0);
                        let cap = onset.saturating_add(1_095);
                        if t0 < cap {
                            let rem = (trng.next_exponential() * lag_m).round().max(1.0) as i32;
                            Some(t0.saturating_add(rem).min(cap))
                        } else {
                            Some(cap)
                        }
                    } else {
                        init_dep_onset
                    }
                } else {
                    let mut dep_cuts = Vec::with_capacity(4);
                    push_clinical_shock_cuts(spec, "depression_mental_health", &mut dep_cuts);
                    sample_pw_oracle(
                        &mut trng,
                        adult_f_start,
                        t_end,
                        cal_start,
                        birth_day,
                        18.0,
                        &dep_cuts,
                        |s, _| {
                            0.032
                                * dep_mult
                                * (0.80 * u[2] + 0.25 * female_f).exp()
                                * clinical_shock_multiplier(spec, "depression_mental_health", s)
                        },
                    )
                    .map(|dd| {
                        if lag_m > 0.0 {
                            dd.saturating_add(
                                (trng.next_exponential() * lag_m).round().min(1_095.0) as i32,
                            )
                        } else {
                            dd
                        }
                    })
                };
                if let Some(dr) = dep_rec_opt {
                    let ad_start = dr.saturating_add(3);
                    if ad_start <= eff_cal_end && ad_start.saturating_add(1) < t_end {
                        let sd = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: ad_start.saturating_add(1),
                                end_day: t_end,
                                annual_rate: ad_stop_rate,
                            }],
                        )
                        .unwrap_or(eff_cal_end)
                        .max(ad_start);
                        ad_nausea_win = Some((ad_start.saturating_add(1), sd.saturating_add(1)));
                        changed = true;
                    }
                }
            }
        }

        // Future SCCS post-event mortality spikes conditioned strictly on pre-index SCCS state <= t0
        if sccs_mort_active && f_start < t_end {
            let init_last_ev = if last_sccs_ev_day != NO_DAY {
                Some(last_sccs_ev_day)
            } else {
                None
            };
            let sccs_out = simulate_sccs_from_state(
                sccs_cfg,
                f_start,
                t_end.saturating_sub(1),
                birth_day,
                u,
                care_seeking,
                sccs_recent_exps,
                init_last_ev.is_some(),
                init_last_ev,
                &mut trng,
            );
            if !sccs_out.death_mods.is_empty() {
                changed = true;
                death_mods.extend(sccs_out.death_mods);
            }
        }

        // Push knot-level eGFR mortality modifiers when nonlinear lab hazards are enabled
        if let Some(ref ou) = traj_ou {
            let mut mc = Vec::with_capacity(32);
            if let Some(d) = ckd_day {
                mc.push(d);
            }
            let m_start = win_start.max(cal_start.saturating_add(1));
            ou.push_knot_cuts(m_start, t_end, &mut mc);
            let pts = build_breakpoints(m_start, t_end, cal_start, &mc);
            for win in pts.windows(2) {
                let s = win[0];
                let e = win[1];
                let (_, egfr) = ou.scr_and_egfr_at(
                    s,
                    birth_day,
                    is_female,
                    u,
                    ckd_day,
                    true,
                    spec.seed,
                    local_pid_i64,
                );
                let delta = nonlinear_lab_log_hr(nl, LabHazardKind::Mortality, 5.5, 120.0, egfr);
                if delta.abs() > 1e-12 {
                    death_mods.push(DeathModifier {
                        start_day: s,
                        end_day: e,
                        log_hr: delta,
                    });
                }
            }
        }

        let traj_summary = if !changed {
            if n_cp > 0 {
                for (acc, &(rc, sc)) in sum_curve.iter_mut().zip(base_curve.iter()) {
                    acc.0 += rc;
                    acc.1 += sc;
                }
            }
            base_summary
        } else if outcome == OracleOutcome::Sepsis {
            let (sum_s, cv_s) = integrate_sepsis_discrete(
                &sepsis_jumps,
                &death_mods,
                win_start,
                t_end_f,
                cal_start,
                birth_day,
                base_death_eta,
                initial_event_rate,
                if n_cp > 0 { &checkpoints_abs } else { &[] },
            );
            if n_cp > 0 {
                for (acc, &(rc, sc)) in sum_curve.iter_mut().zip(cv_s.iter()) {
                    acc.0 += rc;
                    acc.1 += sc;
                }
            }
            sum_s
        } else {
            let st = ForwardState {
                htn_day,
                t2dm_day,
                ckd_day,
                cad_day,
                ami_day: eff_ami_day,
                afib_day,
                ulcer_day,
                bp_drug_start,
                met_start,
                dm2_start,
                ad_nausea_window: ad_nausea_win,
                nsaid_arm: ns_arm,
                nsaid_window: ns_win,
                nsaid_tx_start: ns_tx_start,
                anticoag_arm: ac_arm,
                anticoag_window: ac_win,
                anticoag_tx_start: ac_tx_start,
                anticoag_switch_day: ac_switch_day,
                ppi_window: ppi_win,
                custom_tco_target_win: custom_win,
                custom_tco_tx_start: custom_tx_start,
                acuity_starts: &traj_acuity,
                active_effect_ings: &eff_active_ings,
                copd_day,
                last_pneum_day,
                hawkes_trigger_sum,
                hawkes_ref_day: t0,
                hawkes_triggers: &triggers,
                ou_chain: traj_ou.as_ref(),
                death_mods,
            };
            if n_cp > 0 {
                let cv = integrate_trajectory_checkpoints(
                    &st,
                    win_start,
                    t_end_f,
                    cal_start,
                    birth_day,
                    is_female,
                    u,
                    u_unobs_4,
                    care_seeking,
                    base_death_eta,
                    outcome,
                    target_blocked,
                    last_gi_day,
                    local_pid_i64,
                    &checkpoints_abs,
                    spec,
                );
                for (acc, &(rc, sc)) in sum_curve.iter_mut().zip(cv.iter()) {
                    acc.0 += rc;
                    acc.1 += sc;
                }
            }
            integrate_trajectory(
                &st,
                win_start,
                t_end_f,
                cal_start,
                birth_day,
                is_female,
                u,
                u_unobs_4,
                care_seeking,
                base_death_eta,
                outcome,
                target_blocked,
                last_gi_day,
                local_pid_i64,
                initial_event_rate,
                spec,
            )
        };

        // Welford's online mean/variance prevents catastrophic cancellation on constant risks
        let k_f = (m + 1) as f64;
        let r = traj_summary.true_risk;
        let delta = r - mean_risk;
        mean_risk += delta / k_f;
        m2_risk += delta * (r - mean_risk);
        sum_surv += traj_summary.true_survival;
        sum_death += traj_summary.true_competing_death_risk;
    }

    let m_f = RB_TRAJECTORIES as f64;
    let inv_m = 1.0 / m_f;
    if nl.enabled {
        initial_event_rate = sum_init_rate * inv_m;
    }
    let se_risk = (m2_risk.max(0.0) / (m_f * (m_f - 1.0))).sqrt();
    let mean_curve: Vec<(f64, f64)> = sum_curve
        .into_iter()
        .map(|(sr, ss)| ((sr * inv_m).clamp(0.0, 1.0), (ss * inv_m).clamp(0.0, 1.0)))
        .collect();
    Ok((
        CompetingRiskSummary {
            true_risk: mean_risk.clamp(0.0, 1.0),
            true_survival: (sum_surv * inv_m).clamp(0.0, 1.0),
            true_competing_death_risk: (sum_death * inv_m).clamp(0.0, 1.0),
            true_annual_hazard: initial_event_rate,
        },
        se_risk,
        mean_curve,
    ))
}

/// Evaluate Rao-Blackwellized forward-conditioned oracle risk for every cohort entry in parallel.
pub fn evaluate_risk_batch(
    spec: &SimulationSpec,
    cohort: &OwnedOracleCohort,
    outcome_name: &str,
    horizon_days: f64,
    intervention_name: &str,
    peer_intervention_name: Option<&str>,
) -> Result<OracleRiskResult, String> {
    if horizon_days < 0.0 || !horizon_days.is_finite() {
        return Err(format!(
            "horizon_days must be finite and >= 0, got {horizon_days}"
        ));
    }
    let cal_start = parse_iso_date(&spec.population.calendar_start)?;
    let cal_end = parse_iso_date(&spec.population.calendar_end)?;
    let outcome = OracleOutcome::parse_with_spec(outcome_name, spec)?;
    let peer = match peer_intervention_name {
        Some(p) => TreatmentIntervention::parse_explicit_for_spec(p, outcome, spec)?,
        None => None,
    };
    let intervention =
        TreatmentIntervention::parse_for_context(intervention_name, outcome, peer, spec)?;
    let n = cohort.len();

    // Factual `Observed` queries censor at `calendar_end` for exact E/O calibration against
    // simulated events; explicit counterfactual `do(A = a)` interventions integrate uncensored
    // potential outcomes over the full `[0, horizon_days]` matching `marginal_effect()`.
    let allow_past_cal_end = !matches!(intervention, TreatmentIntervention::Observed);

    type RiskRow = (CompetingRiskSummary, f64, Vec<(f64, f64)>);
    let rows: Result<Vec<RiskRow>, String> = (0..n)
        .into_par_iter()
        .map(|i| {
            eval_one_impl(
                i,
                cohort,
                spec,
                cal_start,
                cal_end,
                outcome,
                horizon_days,
                intervention,
                None,
                allow_past_cal_end,
            )
        })
        .collect();
    let rows = rows?;

    let mut true_risk = Vec::with_capacity(n);
    let mut true_risk_se = Vec::with_capacity(n);
    let mut true_survival = Vec::with_capacity(n);
    let mut true_competing_death_risk = Vec::with_capacity(n);
    let mut true_annual_hazard = Vec::with_capacity(n);
    for (r, se, _) in rows {
        true_risk.push(r.true_risk);
        true_risk_se.push(se);
        true_survival.push(r.true_survival);
        true_competing_death_risk.push(r.true_competing_death_risk);
        true_annual_hazard.push(r.true_annual_hazard);
    }
    Ok(OracleRiskResult {
        true_risk,
        true_risk_se,
        true_survival,
        true_competing_death_risk,
        true_annual_hazard,
    })
}

/// Exact cause-specific structural hazard ratio `HR(treat_1 vs treat_0)` for `outcome`.
///
/// Rejects invalid/cross-class contrasts, `death`, AND any pathway configured with non-PH or HTE
/// (where no single scalar structural hazard ratio exists; use `evaluate_conditional_hr_batch` or
/// `evaluate_marginal_effect` instead).
pub fn true_structural_hr(
    spec: &SimulationSpec,
    outcome_name: &str,
    treat_1: &str,
    treat_0: &str,
) -> Result<f64, String> {
    let outcome = OracleOutcome::parse_with_spec(outcome_name, spec)?;
    let (t1, t0) = TreatmentIntervention::parse_pair(treat_1, treat_0, outcome, spec)?;

    // Reject 'observed' and cross-class contrasts explicitly
    let same_class = matches!(
        (t1, t0),
        (
            TreatmentIntervention::Nsaid(_),
            TreatmentIntervention::Nsaid(_)
        ) | (
            TreatmentIntervention::Anticoag(_),
            TreatmentIntervention::Anticoag(_)
        ) | (TreatmentIntervention::Ppi(_), TreatmentIntervention::Ppi(_))
            | (
                TreatmentIntervention::CustomTco(_),
                TreatmentIntervention::CustomTco(_)
            )
            | (
                TreatmentIntervention::Ingredient(_),
                TreatmentIntervention::Ingredient(_)
            )
    );
    if !same_class {
        return Err(format!(
            "unsupported structural HR contrast '{treat_1}' vs '{treat_0}'; both arms must be \
             explicit counterfactual treatments from the same drug class (NSAID, Anticoagulant, PPI, Ingredient, or CustomTco)"
        ));
    }

    let log_hr = match (outcome, t1, t0) {
        (OracleOutcome::Death, _, _) => {
            return Err(
                "all-cause 'death' has no single constant structural hazard ratio because \
                 treatment effects on mortality are mediated through acute clinical events; \
                 use marginal_effect() or counterfactuals() instead"
                    .to_string(),
            );
        }
        (OracleOutcome::NegativeControl(_), _, _) => 0.0,
        (
            OracleOutcome::GiBleed,
            TreatmentIntervention::Nsaid(a1),
            TreatmentIntervention::Nsaid(a0),
        ) => {
            if a1 != a0
                && (a1 == NsaidArm::Celecoxib || a0 == NsaidArm::Celecoxib)
                && pathway_has_non_ph_or_hte(spec, "oa_nsaid_gibleed")
            {
                return Err(
                    "pathway 'oa_nsaid_gibleed' has non-proportional hazards or heterogeneous \
                     treatment effects (HTE); no single scalar structural HR exists — use \
                     conditional_hr() or marginal_effect() instead"
                        .to_string(),
                );
            }
            let cel_log_hr =
                constant_causal_log_hr(spec, "oa_nsaid_gibleed", gi_bleed_celecoxib_log_hr(spec));
            let eff = |a: NsaidArm| match a {
                NsaidArm::None => 0.0,
                NsaidArm::NonSelective => GI_BLEED_NONSELECTIVE_LOG_HR,
                NsaidArm::Celecoxib => GI_BLEED_NONSELECTIVE_LOG_HR + cel_log_hr,
            };
            eff(a1) - eff(a0)
        }
        (
            OracleOutcome::GiBleed,
            TreatmentIntervention::Anticoag(a1),
            TreatmentIntervention::Anticoag(a0),
        ) => {
            let eff = |a: AnticoagArm| match a {
                AnticoagArm::None => 0.0,
                AnticoagArm::Warfarin | AnticoagArm::Doac => GI_BLEED_ANTICOAG_LOG_HR,
            };
            eff(a1) - eff(a0)
        }
        (
            OracleOutcome::GiBleed,
            TreatmentIntervention::Ppi(a1),
            TreatmentIntervention::Ppi(a0),
        ) => {
            let eff = |a: PpiArm| match a {
                PpiArm::None => 0.0,
                PpiArm::Omeprazole => GI_BLEED_PPI_LOG_HR,
            };
            eff(a1) - eff(a0)
        }
        (
            OracleOutcome::Stroke,
            TreatmentIntervention::Anticoag(a1),
            TreatmentIntervention::Anticoag(a0),
        ) => {
            if a1 != a0
                && (a1 == AnticoagArm::Doac || a0 == AnticoagArm::Doac)
                && pathway_has_non_ph_or_hte(spec, "afib_stroke")
            {
                return Err(
                    "pathway 'afib_stroke' has non-proportional hazards or heterogeneous \
                     treatment effects (HTE); no single scalar structural HR exists — use \
                     conditional_hr() or marginal_effect() instead"
                        .to_string(),
                );
            }
            let base_warf = stroke_anticoag_log_hr(AnticoagArm::Warfarin, spec);
            let doac_delta = constant_causal_log_hr(spec, "afib_stroke", -0.10);
            let eff = |a: AnticoagArm| match a {
                AnticoagArm::None => 0.0,
                AnticoagArm::Warfarin => base_warf,
                AnticoagArm::Doac => base_warf + doac_delta,
            };
            eff(a1) - eff(a0)
        }
        (
            OracleOutcome::CustomTco(idx),
            TreatmentIntervention::CustomTco(b1),
            TreatmentIntervention::CustomTco(b0),
        ) => {
            let tco = &spec.clinical.custom_tcos[idx];
            if b1 != b0 && custom_tco_has_non_ph_or_hte(tco) {
                return Err(format!(
                    "custom_tco '{}' has non-proportional hazards or heterogeneous treatment \
                     effects (HTE); no single scalar structural HR exists — use conditional_hr() \
                     or marginal_effect() instead",
                    tco.name
                ));
            }
            let const_lhr = constant_custom_tco_log_hr(tco);
            if b1 == b0 {
                0.0
            } else if b1 {
                const_lhr
            } else {
                -const_lhr
            }
        }
        (
            out,
            TreatmentIntervention::Ingredient(ing1),
            TreatmentIntervention::Ingredient(ing0),
        ) => {
            if let Some(ocid) = out.effect_outcome_cid() {
                effect_log_hr_for_ingredient(spec, ing1, ocid)
                    - effect_log_hr_for_ingredient(spec, ing0, ocid)
            } else {
                0.0
            }
        }
        // Same-class valid treatments that have exact structural null on target outcome
        (OracleOutcome::Stroke, TreatmentIntervention::Nsaid(_), TreatmentIntervention::Nsaid(_))
        | (OracleOutcome::Stroke, TreatmentIntervention::Ppi(_), TreatmentIntervention::Ppi(_))
        | (
            OracleOutcome::Stroke,
            TreatmentIntervention::CustomTco(_),
            TreatmentIntervention::CustomTco(_),
        )
        | (
            OracleOutcome::GiBleed,
            TreatmentIntervention::CustomTco(_),
            TreatmentIntervention::CustomTco(_),
        )
        | (OracleOutcome::Ami, _, _)
        | (OracleOutcome::Chf, _, _)
        | (OracleOutcome::Ckd, _, _)
        | (OracleOutcome::Dementia, _, _)
        | (OracleOutcome::Pneumonia, _, _)
        | (OracleOutcome::Sepsis, _, _)
        | (OracleOutcome::Nausea, _, _)
        | (OracleOutcome::CustomTco(_), _, _)
        | (OracleOutcome::SafetyEffect(_), _, _) => 0.0,
        _ => {
            return Err(format!(
                "unsupported treatment contrast ({treat_1} vs {treat_0}) for outcome '{outcome_name}'"
            ));
        }
    };
    Ok(log_hr.exp())
}

/// Evaluate exact per-person conditional cause-specific hazard ratio `HR_i(t_0 + at_days | X_i)`.
pub fn evaluate_conditional_hr_batch(
    spec: &SimulationSpec,
    cohort: &OwnedOracleCohort,
    outcome_name: &str,
    treat_1: &str,
    treat_0: &str,
    at_days: f64,
) -> Result<ConditionalHrResult, String> {
    if !at_days.is_finite() || at_days < 0.0 {
        return Err(format!("at_days must be finite and >= 0, got {at_days}"));
    }
    let outcome = OracleOutcome::parse_with_spec(outcome_name, spec)?;
    if outcome == OracleOutcome::Death {
        return Err(
            "all-cause 'death' has no direct conditional treatment HR; use marginal_effect()"
                .to_string(),
        );
    }
    let (t1, t0) = TreatmentIntervention::parse_pair(treat_1, treat_0, outcome, spec)?;
    let same_class = matches!(
        (t1, t0),
        (
            TreatmentIntervention::Nsaid(_),
            TreatmentIntervention::Nsaid(_)
        ) | (
            TreatmentIntervention::Anticoag(_),
            TreatmentIntervention::Anticoag(_)
        ) | (TreatmentIntervention::Ppi(_), TreatmentIntervention::Ppi(_))
            | (
                TreatmentIntervention::CustomTco(_),
                TreatmentIntervention::CustomTco(_)
            )
            | (
                TreatmentIntervention::Ingredient(_),
                TreatmentIntervention::Ingredient(_)
            )
    );
    if !same_class {
        return Err(format!(
            "unsupported conditional HR contrast '{treat_1}' vs '{treat_0}'; both arms must be \
             explicit counterfactual treatments from the same drug class"
        ));
    }

    let n = cohort.len();
    let mut conditional_log_hr = Vec::with_capacity(n);
    let mut conditional_hr = Vec::with_capacity(n);
    let base_cel = gi_bleed_celecoxib_log_hr(spec);
    let base_warf = stroke_anticoag_log_hr(AnticoagArm::Warfarin, spec);

    for i in 0..n {
        let flags = cohort.state_flags[i];
        if (flags & FLAG_DEAD_AT_INDEX) != 0 {
            conditional_log_hr.push(f64::NAN);
            conditional_hr.push(f64::NAN);
            continue;
        }
        let is_female = (flags & FLAG_FEMALE) != 0;
        let has_ulcer = (flags & FLAG_HAS_ULCER) != 0;
        let age_at_tx = ((i64::from(cohort.index_days[i]) - i64::from(cohort.birth_days[i])) as f64
            / DAYS_PER_YEAR)
            .max(18.0);
        let u0 = cohort.u1[i];

        let lhr = match (outcome, t1, t0) {
            (
                OracleOutcome::GiBleed,
                TreatmentIntervention::Nsaid(a1),
                TreatmentIntervention::Nsaid(a0),
            ) => {
                let eff_cel = effective_causal_log_hr(
                    spec,
                    "oa_nsaid_gibleed",
                    base_cel,
                    at_days,
                    age_at_tx,
                    is_female,
                    u0,
                    has_ulcer,
                );
                let arm_eff = |a: NsaidArm| match a {
                    NsaidArm::None => 0.0,
                    NsaidArm::NonSelective => GI_BLEED_NONSELECTIVE_LOG_HR,
                    NsaidArm::Celecoxib => GI_BLEED_NONSELECTIVE_LOG_HR + eff_cel,
                };
                arm_eff(a1) - arm_eff(a0)
            }
            (
                OracleOutcome::GiBleed,
                TreatmentIntervention::Anticoag(a1),
                TreatmentIntervention::Anticoag(a0),
            ) => {
                let eff = |a: AnticoagArm| match a {
                    AnticoagArm::None => 0.0,
                    AnticoagArm::Warfarin | AnticoagArm::Doac => GI_BLEED_ANTICOAG_LOG_HR,
                };
                eff(a1) - eff(a0)
            }
            (
                OracleOutcome::GiBleed,
                TreatmentIntervention::Ppi(a1),
                TreatmentIntervention::Ppi(a0),
            ) => {
                let eff = |a: PpiArm| match a {
                    PpiArm::None => 0.0,
                    PpiArm::Omeprazole => GI_BLEED_PPI_LOG_HR,
                };
                eff(a1) - eff(a0)
            }
            (
                OracleOutcome::Stroke,
                TreatmentIntervention::Anticoag(a1),
                TreatmentIntervention::Anticoag(a0),
            ) => {
                let eff_doac_delta = effective_causal_log_hr(
                    spec,
                    "afib_stroke",
                    -0.10,
                    at_days,
                    age_at_tx,
                    is_female,
                    u0,
                    has_ulcer,
                );
                let arm_eff = |a: AnticoagArm| match a {
                    AnticoagArm::None => 0.0,
                    AnticoagArm::Warfarin => base_warf,
                    AnticoagArm::Doac => base_warf + eff_doac_delta,
                };
                arm_eff(a1) - arm_eff(a0)
            }
            (
                OracleOutcome::CustomTco(idx),
                TreatmentIntervention::CustomTco(b1),
                TreatmentIntervention::CustomTco(b0),
            ) => {
                let tco = &spec.clinical.custom_tcos[idx];
                let eff = custom_tco_effective_log_hr(tco, at_days, age_at_tx, is_female);
                let v1 = if b1 { eff } else { 0.0 };
                let v0 = if b0 { eff } else { 0.0 };
                v1 - v0
            }
            (
                out,
                TreatmentIntervention::Ingredient(ing1),
                TreatmentIntervention::Ingredient(ing0),
            ) => {
                if let Some(ocid) = out.effect_outcome_cid() {
                    effect_log_hr_for_ingredient(spec, ing1, ocid)
                        - effect_log_hr_for_ingredient(spec, ing0, ocid)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        };
        conditional_log_hr.push(lhr);
        conditional_hr.push(lhr.exp());
    }

    Ok(ConditionalHrResult {
        conditional_hr,
        conditional_log_hr,
    })
}

/// Evaluate exact cohort-level marginal causal estimands (RD, RR, RMST, and Struthers-Kalbfleisch
/// pseudo-true marginal Cox HR) under `do(treat_1)` vs `do(treat_0)` over `[0, horizon_days]`.
pub fn evaluate_marginal_effect(
    spec: &SimulationSpec,
    cohort: &OwnedOracleCohort,
    outcome_name: &str,
    treat_1: &str,
    treat_0: &str,
    horizon_days: f64,
) -> Result<MarginalEffectSummary, String> {
    if !horizon_days.is_finite() || horizon_days <= 0.0 {
        return Err(format!(
            "horizon_days must be finite and > 0 for marginal_effect, got {horizon_days}"
        ));
    }
    let cal_start = parse_iso_date(&spec.population.calendar_start)?;
    let cal_end = parse_iso_date(&spec.population.calendar_end)?;
    let outcome = OracleOutcome::parse_with_spec(outcome_name, spec)?;
    let (a1, a0) = TreatmentIntervention::parse_pair(treat_1, treat_0, outcome, spec)?;
    let same_class = matches!(
        (a1, a0),
        (
            TreatmentIntervention::Nsaid(_),
            TreatmentIntervention::Nsaid(_)
        ) | (
            TreatmentIntervention::Anticoag(_),
            TreatmentIntervention::Anticoag(_)
        ) | (TreatmentIntervention::Ppi(_), TreatmentIntervention::Ppi(_))
            | (
                TreatmentIntervention::CustomTco(_),
                TreatmentIntervention::CustomTco(_)
            )
            | (
                TreatmentIntervention::Ingredient(_),
                TreatmentIntervention::Ingredient(_)
            )
    );
    if !same_class {
        return Err(format!(
            "unsupported marginal_effect contrast '{treat_1}' vs '{treat_0}'; both arms must be \
             explicit counterfactual treatments from the same drug class (NSAID, Anticoagulant, PPI, Ingredient, or CustomTco)"
        ));
    }

    // Build sorted adaptive relative horizon grid `(0, horizon_days]` (~<= 15d steps, 48..=240 pts)
    // including any non-PH changepoint for high-accuracy trapezoidal RMST and Struthers-Kalbfleisch HR.
    let n_grid = ((horizon_days / 15.0).ceil() as usize).clamp(48, 240);
    let mut rel_grid: Vec<f64> = (1..=n_grid)
        .map(|k| horizon_days * (k as f64) / (n_grid as f64))
        .collect();
    if spec.clinical.causal_scenario.enabled {
        let cp = f64::from(spec.clinical.causal_scenario.changepoint_days);
        for cand in [cp - 1.0, cp] {
            if cand > 0.0 && cand < horizon_days {
                rel_grid.push(cand);
            }
        }
    }
    if let OracleOutcome::CustomTco(idx) = outcome {
        if let Some(tco) = spec.clinical.custom_tcos.get(idx) {
            let cp = f64::from(tco.changepoint_days);
            for cand in [cp - 1.0, cp] {
                if cand > 0.0 && cand < horizon_days {
                    rel_grid.push(cand);
                }
            }
        }
    }
    rel_grid.sort_by(|a, b| a.total_cmp(b));
    let dedup_eps = (horizon_days * 1e-9).min(1e-6);
    rel_grid.dedup_by(|a, b| (*a - *b).abs() <= dedup_eps);
    if let Some(last) = rel_grid.last_mut() {
        *last = horizon_days;
    } else {
        rel_grid.push(horizon_days);
    }

    let n = cohort.len();
    type ArmCurveRow = (bool, Vec<(f64, f64)>);
    let eval_arm = |interv: TreatmentIntervention| -> Result<(usize, Vec<f64>, Vec<f64>), String> {
        let rows: Result<Vec<ArmCurveRow>, String> = (0..n)
            .into_par_iter()
            .map(|i| {
                let alive = (cohort.state_flags[i] & FLAG_DEAD_AT_INDEX) == 0;
                let (_, _, curve) = eval_one_impl(
                    i,
                    cohort,
                    spec,
                    cal_start,
                    cal_end,
                    outcome,
                    horizon_days,
                    interv,
                    Some(&rel_grid),
                    true,
                )?;
                Ok((alive, curve))
            })
            .collect();
        let rows = rows?;
        let g = rel_grid.len();
        let mut n_alive = 0_usize;
        let mut sum_f = vec![0.0_f64; g];
        let mut sum_s = vec![0.0_f64; g];
        for (alive, cv) in rows {
            if !alive {
                continue;
            }
            n_alive += 1;
            for k in 0..g {
                sum_f[k] += cv[k].0;
                sum_s[k] += cv[k].1;
            }
        }
        if n_alive == 0 {
            return Ok((0, vec![0.0; g], vec![0.0; g]));
        }
        let inv = 1.0 / (n_alive as f64);
        for k in 0..g {
            sum_f[k] *= inv;
            sum_s[k] *= inv;
        }
        Ok((n_alive, sum_f, sum_s))
    };

    let (n_alive, f1, s1) = eval_arm(a1)?;
    let (_, f0, s0) = eval_arm(a0)?;

    if n_alive == 0 {
        return Ok(MarginalEffectSummary {
            n_alive_at_index: 0,
            horizon_days,
            mean_risk_treated: f64::NAN,
            mean_risk_comparator: f64::NAN,
            marginal_rd: f64::NAN,
            marginal_rr: f64::NAN,
            marginal_log_rr: f64::NAN,
            rmst_treated: f64::NAN,
            rmst_comparator: f64::NAN,
            rmst_diff: f64::NAN,
            pseudo_true_marginal_cox_hr: f64::NAN,
            pseudo_true_marginal_log_hr: f64::NAN,
        });
    }

    let last = rel_grid.len() - 1;
    let r1 = f1[last];
    let r0 = f0[last];
    let marginal_rd = r1 - r0;
    let marginal_rr = if r0 > 0.0 {
        r1 / r0
    } else if r1 == 0.0 {
        1.0
    } else {
        f64::INFINITY
    };
    let marginal_log_rr = if marginal_rr.is_finite() && marginal_rr > 0.0 {
        marginal_rr.ln()
    } else {
        f64::NAN
    };

    // Trapezoidal RMST over [0, horizon_days] AND Struthers-Kalbfleisch / Lin-Wei exact
    // partial-likelihood score equation U(beta) = 0 on the marginal (F^(1), S^(1), F^(0), S^(0)) curve.
    let mut rmst_1 = 0.0;
    let mut rmst_0 = 0.0;
    let mut prev_t = 0.0;
    let mut prev_f1 = 0.0;
    let mut prev_f0 = 0.0;
    let mut prev_s1 = 1.0;
    let mut prev_s0 = 1.0;
    let mut segs_sk: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(rel_grid.len());
    let mut total_events = 0.0;
    for k in 0..rel_grid.len() {
        let dt = rel_grid[k] - prev_t;
        let s1_bar = 0.5 * (prev_s1 + s1[k]);
        let s0_bar = 0.5 * (prev_s0 + s0[k]);
        rmst_1 += s1_bar * dt;
        rmst_0 += s0_bar * dt;
        let df1 = (f1[k] - prev_f1).max(0.0);
        let df0 = (f0[k] - prev_f0).max(0.0);
        total_events += df1 + df0;
        segs_sk.push((df1, df0, s1_bar.max(1e-15), s0_bar.max(1e-15)));
        prev_t = rel_grid[k];
        prev_f1 = f1[k];
        prev_f0 = f0[k];
        prev_s1 = s1[k];
        prev_s0 = s0[k];
    }

    let (pseudo_log_hr, pseudo_hr) = if total_events <= 1e-15 {
        (0.0, 1.0)
    } else {
        let score = |beta: f64| -> f64 {
            let eb = beta.exp();
            let mut u = 0.0;
            for &(df1, df0, s1b, s0b) in &segs_sk {
                let w = (eb * s1b) / (eb * s1b + s0b);
                u += df1 - w * (df1 + df0);
            }
            u
        };
        let mut lo = -12.0_f64;
        let mut hi = 12.0_f64;
        // score(beta) is strictly decreasing in beta!
        if score(lo) <= 0.0 {
            (lo, lo.exp())
        } else if score(hi) >= 0.0 {
            (hi, hi.exp())
        } else {
            for _ in 0..64 {
                let mid = 0.5 * (lo + hi);
                if score(mid) > 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let b = 0.5 * (lo + hi);
            (b, b.exp())
        }
    };

    Ok(MarginalEffectSummary {
        n_alive_at_index: n_alive,
        horizon_days,
        mean_risk_treated: r1,
        mean_risk_comparator: r0,
        marginal_rd,
        marginal_rr,
        marginal_log_rr,
        rmst_treated: rmst_1,
        rmst_comparator: rmst_0,
        rmst_diff: rmst_1 - rmst_0,
        pseudo_true_marginal_cox_hr: pseudo_hr,
        pseudo_true_marginal_log_hr: pseudo_log_hr,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        CausalScenarioSpec, ClinicalSpec, CustomTcoSpec, DrugUtilizationSpec, EtlQuirksSpec,
        InpatientSpec, MisclassificationSpec, NonlinearHazardSpec, PopulationSpec,
        SccsScenarioSpec, SiteProfileSpec, VocabSpec, DEFAULT_DGP_VERSION, SPEC_SCHEMA_VERSION,
    };

    fn test_spec() -> SimulationSpec {
        SimulationSpec {
            schema_version: SPEC_SCHEMA_VERSION,
            dgp_version: DEFAULT_DGP_VERSION,
            cdm_version: "5.4".to_string(),
            seed: 42,
            chunk_size: 128,
            allow_int64_keys: false,
            population: PopulationSpec {
                n: 100,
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
                background_cloud_size: 1200,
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
                lab_value_completeness: 0.88,
                inpatient_death_capture: 0.90,
                outpatient_death_capture: 0.82,
                discharge_coding_lag_days: 14.0,
                ltfu_frailty_slope: 0.10,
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
    fn structural_hr_contracts_and_rejections() {
        let mut spec = test_spec();
        assert!(
            (true_structural_hr(&spec, "negative_control:0", "celecoxib", "non_selective_nsaid")
                .unwrap()
                - 1.0)
                .abs()
                < 1e-15
        );
        assert!(
            (true_structural_hr(&spec, "gi_bleed", "celecoxib", "non_selective_nsaid").unwrap()
                - (-0.35_f64).exp())
                .abs()
                < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "gi_bleed", "warfarin", "none").unwrap()
                - GI_BLEED_ANTICOAG_LOG_HR.exp())
                .abs()
                < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "gi_bleed", "omeprazole", "none").unwrap()
                - GI_BLEED_PPI_LOG_HR.exp())
                .abs()
                < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "stroke", "doac", "none").unwrap() - (-0.65_f64).exp())
                .abs()
                < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "stroke", "doac", "warfarin").unwrap() - (-0.10_f64).exp())
                .abs()
                < 1e-12
        );
        // Cross-class and death structural HR must fail loudly
        assert!(true_structural_hr(&spec, "gi_bleed", "celecoxib", "warfarin").is_err());
        assert!(true_structural_hr(&spec, "death", "celecoxib", "non_selective_nsaid").is_err());

        // Non-PH / HTE MUST cause true_structural_hr to fail loudly!
        spec.clinical.causal_scenario = CausalScenarioSpec {
            enabled: true,
            pathway: "oa_nsaid_gibleed".to_string(),
            early_log_hr: Some(-0.8),
            late_log_hr: Some(0.1),
            changepoint_days: 90,
            ..CausalScenarioSpec::default()
        };
        assert!(true_structural_hr(&spec, "gi_bleed", "celecoxib", "non_selective_nsaid").is_err());
        // Unrelated pathway still returns exact constant structural HR
        assert!(
            (true_structural_hr(&spec, "stroke", "doac", "warfarin").unwrap() - (-0.10_f64).exp())
                .abs()
                < 1e-12
        );

        // Custom TCO PH works; Custom TCO with HTE fails loudly
        spec.clinical.custom_tcos.push(CustomTcoSpec {
            name: "pos_ctrl_2x".to_string(),
            target_drug_concept_id: 1551170,
            target_ingredient_concept_id: 1551099,
            comparator_drug_concept_id: 19073187,
            comparator_ingredient_concept_id: 1713332,
            outcome_concept_id: 4245975,
            initiation_annual_rate: 0.15,
            propensity_intercept: 0.0,
            propensity_age_coef: 0.2,
            propensity_u1_coef: 0.1,
            propensity_u_unobs_coef: 0.0,
            baseline_outcome_annual_rate: 0.03,
            outcome_age_coef: 0.2,
            outcome_u1_coef: 0.2,
            outcome_u_unobs_coef: 0.0,
            true_log_hr: 2.0_f64.ln(),
            early_log_hr: None,
            late_log_hr: None,
            changepoint_days: 90,
            hte_age_slope: 0.0,
            hte_female_shift: 0.0,
            treatment_stop_annual_rate: 0.5,
        });
        assert!(
            (true_structural_hr(&spec, "custom_tco:pos_ctrl_2x", "target", "comparator").unwrap()
                - 2.0)
                .abs()
                < 1e-12
        );
        spec.clinical.custom_tcos[0].hte_age_slope = 0.3;
        assert!(
            true_structural_hr(&spec, "custom_tco:pos_ctrl_2x", "target", "comparator").is_err()
        );

        // Declarative drug_effects support exact structural HRs across arbitrary drug contrasts
        spec.clinical.effects.push(crate::spec::DrugOutcomeEffectSpec {
            ingredient_concept_id: DRUG_HCTZ.1,
            outcome_concept_id: COND_AMI,
            log_hr: 0.84_f64.ln(),
            baseline_annual_rate: None,
        });
        spec.clinical.effects.push(crate::spec::DrugOutcomeEffectSpec {
            ingredient_concept_id: DRUG_HCTZ.1,
            outcome_concept_id: COND_CHF,
            log_hr: 0.83_f64.ln(),
            baseline_annual_rate: None,
        });
        assert!(
            (true_structural_hr(&spec, "ami", "hydrochlorothiazide", "lisinopril").unwrap() - 0.84)
                .abs()
                < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "chf", "hctz", "acei").unwrap() - 0.83).abs() < 1e-12
        );
        assert!(
            (true_structural_hr(&spec, "ami", "lisinopril", "losartan").unwrap() - 1.0).abs()
                < 1e-12
        );
    }

    #[test]
    fn pneumonia_oracle_enforces_cap_refractory_hawkes_and_shocks() {
        let mut spec = test_spec();
        let cal_start = ymd_to_days(2016, 1, 1);
        let cal_end = ymd_to_days(2024, 12, 31);
        let t0 = ymd_to_days(2019, 6, 1);
        let birth_day = ymd_to_days(1950, 1, 1);

        let make_cohort = |prior_pneum: u32, last_pneum_day: i32, trig_sum: f64| OwnedOracleCohort {
            person_ids: vec![1],
            birth_days: vec![birth_day],
            index_days: vec![t0],
            u1: vec![0.2],
            u2: vec![0.1],
            u3: vec![0.0],
            u4: vec![0.6],
            u5: vec![0.3],
            u_unobs: vec![0.0],
            u_unobs_2: vec![0.0],
            u_unobs_3: vec![0.0],
            u_unobs_4: vec![0.0],
            deprivation: vec![0.0],
            care_seeking: vec![0.0],
            adherence_pdc: vec![0.85],
            provider_iv_nsaid: vec![0.0],
            provider_iv_anticoag: vec![0.0],
            state_flags: vec![0],
            nsaid_arm: vec![0],
            anticoag_arm: vec![0],
            last_gi_days: vec![NO_DAY],
            last_ami_days: vec![NO_DAY],
            last_stroke_days: vec![NO_DAY],
            last_sepsis_days: vec![NO_DAY],
            last_covid_days: vec![NO_DAY],
            last_flu_days: vec![NO_DAY],
            last_pneum_days: vec![last_pneum_day],
            prior_counts: vec![prior_pneum << 24],
            hawkes_trigger_sum: vec![trig_sum],
            htn_onset_days: vec![NO_DAY],
            t2dm_onset_days: vec![NO_DAY],
            ckd_onset_days: vec![NO_DAY],
            afib_onset_days: vec![NO_DAY],
            oa_onset_days: vec![NO_DAY],
            htn_rec_days: vec![NO_DAY],
            t2dm_rec_days: vec![NO_DAY],
            afib_rec_days: vec![NO_DAY],
            oa_rec_days: vec![NO_DAY],
            dep_onset_days: vec![NO_DAY],
            dep_rec_days: vec![NO_DAY],
            last_sccs_ev_days: vec![NO_DAY],
            sccs_recent_ev_days: vec![vec![]],
            sccs_recent_exp_days: vec![vec![]],
            bp_drug_start_days: vec![NO_DAY],
            met_start_days: vec![NO_DAY],
            dm2_start_days: vec![NO_DAY],
            nsaid_start_days: vec![NO_DAY],
            anticoag_start_days: vec![NO_DAY],
            custom_tco_arm: vec![0],
            custom_tco_start_days: vec![NO_DAY],
            active_effect_ings: vec![vec![]],
        };

        // 1. Lifetime 3-event cap -> exact zero risk and zero initial hazard
        let c_capped = make_cohort(3, t0 - 200, 1.0);
        let (r_cap, _, _) = eval_one_impl(
            0,
            &c_capped,
            &spec,
            cal_start,
            cal_end,
            OracleOutcome::Pneumonia,
            365.0,
            TreatmentIntervention::Observed,
            None,
            false,
        )
        .unwrap();
        assert_eq!(r_cap.true_risk, 0.0);
        assert_eq!(r_cap.true_annual_hazard, 0.0);

        // 2. Inside 30-day refractory gap (prior pneumonia 5 days ago, 20-day horizon) -> exact zero
        let c_ref = make_cohort(1, t0 - 5, 1.0);
        let (r_ref, _, _) = eval_one_impl(
            0,
            &c_ref,
            &spec,
            cal_start,
            cal_end,
            OracleOutcome::Pneumonia,
            20.0,
            TreatmentIntervention::Observed,
            None,
            false,
        )
        .unwrap();
        assert_eq!(r_ref.true_risk, 0.0);
        assert_eq!(r_ref.true_annual_hazard, 0.0);

        // 3. Recent influenza trigger (hawkes_trigger_sum = 1.0) strictly elevates 30-day risk & rate
        let c_no_trig = make_cohort(0, NO_DAY, 0.0);
        let c_trig = make_cohort(0, NO_DAY, 1.0);
        let (r_base, _, _) = eval_one_impl(
            0,
            &c_no_trig,
            &spec,
            cal_start,
            cal_end,
            OracleOutcome::Pneumonia,
            30.0,
            TreatmentIntervention::Observed,
            None,
            false,
        )
        .unwrap();
        let (r_trig, _, _) = eval_one_impl(
            0,
            &c_trig,
            &spec,
            cal_start,
            cal_end,
            OracleOutcome::Pneumonia,
            30.0,
            TreatmentIntervention::Observed,
            None,
            false,
        )
        .unwrap();
        assert!(
            r_trig.true_risk > r_base.true_risk * 5.0,
            "recent Hawkes trigger must substantially elevate 30d pneumonia risk: base={} trig={}",
            r_base.true_risk,
            r_trig.true_risk
        );
        assert!(r_trig.true_annual_hazard > r_base.true_annual_hazard * 10.0);

        // 4. Respiratory calendar shock elevates pneumonia risk & initial hazard
        spec.clinical
            .calendar_shocks
            .push(crate::spec::ClinicalCalendarShockSpec {
                start_date: "2019-05-01".to_string(),
                end_date: "2019-08-01".to_string(),
                pathway: "respiratory_infection".to_string(),
                hazard_multiplier: 4.0,
            });
        let (r_shock, _, _) = eval_one_impl(
            0,
            &c_no_trig,
            &spec,
            cal_start,
            cal_end,
            OracleOutcome::Pneumonia,
            30.0,
            TreatmentIntervention::Observed,
            None,
            false,
        )
        .unwrap();
        assert!(
            r_shock.true_risk > r_base.true_risk * 2.5,
            "respiratory shock must elevate 30d pneumonia risk: base={} shock={}",
            r_base.true_risk,
            r_shock.true_risk
        );
        assert!(r_shock.true_annual_hazard > r_base.true_annual_hazard * 3.5);
    }
}
