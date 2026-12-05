//! Layer 1: Strictly forward-in-time causal general-population latent biology & clinical pathways.
//!
//! Generates continuous-time demographics, 5-factor Gaussian copula multimorbidity,
//! explicit unmeasured confounder `U_unobs`, independent per-pathway provider preference IVs,
//! strictly causal time-varying chronic/acute disease onsets, adherence-driven treatment
//! episodes, exact-null negative controls, and competing piecewise-Gompertz all-cause mortality.

use std::borrow::Cow;

use rustc_hash::FxHashSet;

use crate::calendar::ymd_to_days;
use crate::hazards::{
    acuity_annual_rate, acuity_hazard_multiplier, afib_annual_rate, age_gate_day, ami_annual_rate,
    ami_unobs_extra_v3, anticoag_stop_annual_rate, build_breakpoints, cad_annual_rate,
    chf_annual_rate, ckd_annual_rate, clinical_shock_multiplier, copd_annual_rate,
    custom_tco_effective_log_hr, death_linear_predictor, dementia_annual_rate, dm2_class_probs_v3,
    dm2_escalation_annual_rate_v3, effective_causal_log_hr, gi_bleed_annual_rate,
    gi_bleed_celecoxib_log_hr, gi_bleed_unobs_extra_v3, htn_annual_rate, htn_class_probs_v3,
    is_in_acuity_window, lipid_annual_rate, malignancy_annual_rate,
    negative_control_annual_rate_v3, nsaid_stop_annual_rate, oa_annual_rate, p_afib_doac_fn_v3,
    p_afib_treat_fn, p_celecoxib_fn_v3, p_ppi_fn,
    pathway_override, pneumonia_alpha_daily, pneumonia_base_daily_rate, push_clinical_shock_cuts,
    pvd_annual_rate, safety_effect_baseline_annual_rate, sample_hawkes_events_piecewise,
    sample_piecewise_exp,
    sample_piecewise_gompertz, sample_piecewise_recurrent, sample_seasonal_recurrent, sigmoid,
    stroke_annual_rate, stroke_anticoag_log_hr, stroke_unobs_extra_v3, t2dm_annual_rate,
    ulcer_annual_rate, year_bin_age, AcuityTarget, AnticoagArm, DeathModifier, HazardInterval,
    NsaidArm, ACUITY_DURATION_DAYS, ACUITY_MAX_EVENTS, ACUITY_REFRACTORY_DAYS, DEATH_SHIFT_CHF,
    DEATH_SHIFT_CKD, DEATH_SHIFT_DEMENTIA, DEATH_SHIFT_MALIG, DEATH_SPIKE_AMI,
    DEATH_SPIKE_AMI_DAYS, DEATH_SPIKE_COVID, DEATH_SPIKE_COVID_DAYS, DEATH_SPIKE_GIBLEED,
    DEATH_SPIKE_GIBLEED_DAYS, DEATH_SPIKE_SEPSIS, DEATH_SPIKE_SEPSIS_DAYS, DEATH_SPIKE_STROKE,
    DEATH_SPIKE_STROKE_DAYS, GI_BLEED_PPI_LOG_HR, GI_BLEED_REFRACTORY_DAYS,
    OA_NSAID_INIT_ANNUAL_RATE,
};
use crate::ou_labs::{nonlinear_lab_log_hr, AdaptedOuChain, LabHazardKind};
use crate::rng::{provider_iv_normal, FeatureTag, Pcg64, StreamDomain};
use crate::sccs::simulate_sccs_for_person;
use crate::spec::SimulationSpec;
use crate::vocab_index::VocabIndex;

pub const BG_COND_BASE_ID: i32 = 2_000_001_000;
pub const BG_COND_MAX_COUNT: usize = 1_200;

pub const DAYS_PER_YEAR: f64 = 365.25;

// Distinct domain tags for independent per-pathway provider preference IVs.
const IV_TAG_NSAID: u64 = 0x4E53_4149_445F_4956;
const IV_TAG_ANTICOAG: u64 = 0x414E_5449_434F_4147;
const IV_TAG_DM: u64 = 0x444D_5F32_4E44_4956;

// OMOP standard demographic concept IDs
pub const GENDER_MALE: i32 = 8507;
pub const GENDER_FEMALE: i32 = 8532;
pub const RACE_WHITE: i32 = 8527;
pub const RACE_BLACK: i32 = 8516;
pub const RACE_ASIAN: i32 = 8515;
pub const RACE_PACIFIC: i32 = 8557;
pub const RACE_NATIVE: i32 = 8657;
pub const ETHNICITY_HISPANIC: i32 = 38003563;
pub const ETHNICITY_NOT_HISPANIC: i32 = 38003564;

// Verified real Athena Standard OMOP Condition concept IDs (synced with `_core_data.py`)
pub const COND_HTN: i32 = 320128;
pub const COND_T2DM: i32 = 201826;
pub const COND_DIAB_NEPHRO: i32 = 443731;
pub const COND_DIAB_RETINO: i32 = 4226121;
pub const COND_DIAB_NEURO: i32 = 37016354;
pub const COND_HYPERLIPID: i32 = 432867;
pub const COND_CKD: i32 = 46271022;
pub const COND_CAD: i32 = 317576;
pub const COND_AMI: i32 = 312327;
pub const COND_CHF: i32 = 316139;
pub const COND_PVD: i32 = 321052;
pub const COND_AFIB: i32 = 313217;
pub const COND_STROKE: i32 = 443454;
pub const COND_OA: i32 = 80180;
pub const COND_PEPTIC_ULCER: i32 = 4027663;
pub const COND_GIBLEED: i32 = 192671;
pub const COND_DEPRESSION: i32 = 4152280;
pub const COND_ANXIETY: i32 = 442077;
pub const COND_INSOMNIA: i32 = 436962;
pub const COND_NAUSEA: i32 = 31967;
pub const COND_COPD: i32 = 255573;
pub const COND_ASTHMA: i32 = 317009;
pub const COND_INFLUENZA: i32 = 4266367;
pub const COND_COVID19: i32 = 37311061;
pub const COND_PNEUMONIA: i32 = 255848;
pub const COND_SEPSIS: i32 = 132797;
pub const COND_DEMENTIA: i32 = 4182210;
pub const COND_MALIGNANCY: i32 = 443392;
pub const COND_LIVER: i32 = 4212540;
pub const COND_RA: i32 = 80809;

// 25 verified disjoint real Athena SNOMED Negative Control outcomes (HR == 1.00 wrt every drug)
pub const NEGATIVE_CONTROL_CONDITIONS: [i32; 25] = [
    139099, 40568467, 374375, 81151, 373478, 134438, 257007, 4002650, 81878, 194133, 260139,
    380094, 140673, 436070, 318800, 75860, 376382, 318736, 81902, 379019, 372328, 133141, 139900,
    440358, 195562,
];

// Verified real Athena Standard RxNorm (clinical_drug_id, ingredient_id) pairs (ALL 34)
pub const DRUG_CELECOXIB: (i32, i32) = (19029025, 1118084);
pub const DRUG_DICLOFENAC: (i32, i32) = (40162359, 1124300);
pub const DRUG_NAPROXEN: (i32, i32) = (19019273, 1115008);
pub const DRUG_IBUPROFEN: (i32, i32) = (19019072, 1177480);
pub const DRUG_OMEPRAZOLE: (i32, i32) = (19019418, 923645);
pub const DRUG_METFORMIN: (i32, i32) = (40164929, 1503297);
pub const DRUG_GLIPIZIDE: (i32, i32) = (19077638, 1560171);
pub const DRUG_EMPAGLIFLOZIN: (i32, i32) = (45774754, 45774751);
pub const DRUG_ATORVASTATIN: (i32, i32) = (19123592, 1545958);
pub const DRUG_LISINOPRIL: (i32, i32) = (19080128, 1308216);
pub const DRUG_AMLODIPINE: (i32, i32) = (1332419, 1332418);
pub const DRUG_METOPROLOL: (i32, i32) = (40167218, 1307046);
pub const DRUG_FUROSEMIDE: (i32, i32) = (957136, 956874);
pub const DRUG_WARFARIN: (i32, i32) = (40163554, 1310149);
pub const DRUG_APIXABAN: (i32, i32) = (43013030, 43013024);
pub const DRUG_RIVAROXABAN: (i32, i32) = (40244448, 40241331);
pub const DRUG_ASPIRIN: (i32, i32) = (19059056, 1112807);
pub const DRUG_SERTRALINE: (i32, i32) = (739209, 739138);
pub const DRUG_FLUOXETINE: (i32, i32) = (19077463, 755695);
pub const DRUG_CITALOPRAM: (i32, i32) = (19023636, 797617);
pub const DRUG_VENLAFAXINE: (i32, i32) = (743752, 743670);
pub const DRUG_ALBUTEROL: (i32, i32) = (42903088, 1154343);
pub const DRUG_TIOTROPIUM: (i32, i32) = (19112761, 1106776);
pub const DRUG_PREDNISONE: (i32, i32) = (1551170, 1551099);
pub const DRUG_AMOXICILLIN: (i32, i32) = (19073187, 1713332);
pub const DRUG_AZITHROMYCIN: (i32, i32) = (19073777, 1734104);
pub const DRUG_DONEPEZIL: (i32, i32) = (40223778, 715997);
pub const DRUG_MEMANTINE: (i32, i32) = (40222834, 701322);
pub const DRUG_LOSARTAN: (i32, i32) = (40185304, 1367500);
pub const DRUG_HCTZ: (i32, i32) = (19078106, 974166);
pub const DRUG_SITAGLIPTIN: (i32, i32) = (1465913, 1580747);
pub const DRUG_SEMAGLUTIDE: (i32, i32) = (37496844, 793143);

/// Non-hypertensive background drugs (HCTZ and Losartan are modeled in native HTN).
pub const BACKGROUND_DRUGS: [(i32, i32); 4] = [
    (19020053, 1125315), // acetaminophen 500 MG
    (40175210, 1501700), // levothyroxine 0.05 MG
    (19077548, 797399),  // gabapentin 300 MG
    (19080217, 948078),  // pantoprazole 40 MG
];

// 27 disjoint short/intermittent companion RxNorm drugs for K=32 syndrome clusters
const COMP_HYDROCORTISONE: (i32, i32) = (975168, 975125);
const COMP_TRIAMCINOLONE: (i32, i32) = (19019893, 903963);
const COMP_CLOTRIMAZOLE: (i32, i32) = (1000733, 1000632);
const COMP_DOXYCYCLINE: (i32, i32) = (1738611, 1738521);
const COMP_CYCLOBENZAPRINE: (i32, i32) = (778765, 778711);
const COMP_BACLOFEN: (i32, i32) = (715235, 715233);
const COMP_COLCHICINE: (i32, i32) = (1101556, 1101554);
const COMP_ALLOPURINOL: (i32, i32) = (1167323, 1167322);
const COMP_BENZONATATE: (i32, i32) = (1136682, 1136601);
const COMP_MONTELUKAST: (i32, i32) = (19023368, 1154161);
const COMP_CEPHALEXIN: (i32, i32) = (1786652, 1786621);
const COMP_CIPROFLOXACIN: (i32, i32) = (1797536, 1797513);
const COMP_FAMOTIDINE: (i32, i32) = (19019002, 953076);
const COMP_ONDANSETRON: (i32, i32) = (19005965, 1000560);
const COMP_DOCUSATE: (i32, i32) = (40238221, 941258);
const COMP_NITROFURANTOIN: (i32, i32) = (920299, 920293);
const COMP_OXYBUTYNIN: (i32, i32) = (40166446, 918906);
const COMP_ESTRADIOL: (i32, i32) = (1548198, 1548195);
const COMP_TAMSULOSIN: (i32, i32) = (40166539, 924566);
const COMP_FINASTERIDE: (i32, i32) = (19077375, 996416);
const COMP_CHOLECALCIFEROL: (i32, i32) = (19059823, 19095164);
const COMP_FERROUS_SULFATE: (i32, i32) = (19057006, 1396131);
const COMP_SUMATRIPTAN: (i32, i32) = (1140650, 1140643);
const COMP_ZOLPIDEM: (i32, i32) = (40163499, 744740);
const COMP_BUSPIRONE: (i32, i32) = (1465762, 733301);
const COMP_TOPIRAMATE: (i32, i32) = (742268, 742267);
const COMP_POTASSIUM_CHLORIDE: (i32, i32) = (44818279, 19049105);

#[inline]
fn cluster_companion_drug(cluster_k: usize, is_female: bool) -> (i32, i32) {
    match cluster_k {
        0 => COMP_HYDROCORTISONE,
        1 => COMP_TRIAMCINOLONE,
        2 => COMP_CLOTRIMAZOLE,
        3 => COMP_DOXYCYCLINE,
        4 => COMP_CYCLOBENZAPRINE,
        5 => COMP_BACLOFEN,
        6 => COMP_COLCHICINE,
        7 => COMP_ALLOPURINOL,
        8 => COMP_BENZONATATE,
        9 => COMP_MONTELUKAST,
        10 => COMP_CEPHALEXIN,
        11 => COMP_CIPROFLOXACIN,
        12 => COMP_HYDROCORTISONE,
        13 => COMP_DOXYCYCLINE,
        14 => COMP_FAMOTIDINE,
        15 => COMP_ONDANSETRON,
        16 => COMP_DOCUSATE,
        17 => COMP_NITROFURANTOIN,
        18 => COMP_OXYBUTYNIN,
        19 => {
            if is_female {
                COMP_ESTRADIOL
            } else {
                COMP_TAMSULOSIN
            }
        }
        20 => COMP_CHOLECALCIFEROL,
        21 => COMP_FERROUS_SULFATE,
        22 => COMP_SUMATRIPTAN,
        23 => COMP_ZOLPIDEM,
        24 => COMP_BUSPIRONE,
        25 => COMP_TOPIRAMATE,
        26 => COMP_POTASSIUM_CHLORIDE,
        27 => COMP_FAMOTIDINE,
        28 => COMP_CHOLECALCIFEROL,
        29 => COMP_CEPHALEXIN,
        30 => COMP_DOCUSATE,
        _ => {
            if is_female {
                COMP_ESTRADIOL
            } else {
                COMP_FINASTERIDE
            }
        }
    }
}

/// Clinical severity determining visit setting (OP / ER / IP / ICU) in Layer 2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventSeverity {
    ChronicOutpatient,
    AcuteOutpatient,
    Emergency,
    Inpatient,
    CriticalIcu,
}

/// Latent disease onset or acute clinical event from Layer 1.
#[derive(Clone, Debug)]
pub struct LatentCondition {
    pub pathway: Cow<'static, str>,
    pub concept_id: i32,
    pub onset_day: i32,
    /// Clinical recognition day (`>= onset_day`); equals `onset_day` unless
    /// `clinical.chronic_recognition_lag_days > 0` for chronic diseases.
    pub recognition_day: i32,
    pub is_chronic: bool,
    pub severity: EventSeverity,
    pub is_negative_control: bool,
}

/// Latent medication initiation & persistence episode from Layer 1.
#[derive(Clone, Debug)]
pub struct LatentTreatment {
    pub pathway: Cow<'static, str>,
    pub drug_concept_id: i32,
    pub ingredient_concept_id: i32,
    pub start_day: i32,
    pub stop_day: i32,
    /// If true, `stop_day` is strictly exclusive (`[start_day, stop_day)`) for Layer-2 refill
    /// emission (e.g. switched Warfarin terminating strictly before the DOAC switch day `sw`).
    pub stop_exclusive: bool,
    pub days_supply: i32,
    /// Exact probability of the assigned treatment arm `P(A = a_i | X_i)` for causal/pathway
    /// choices, or `None` (NULL in `oracle_treatment`) for incidental background drugs.
    pub true_propensity: Option<f64>,
    pub true_log_hr: f64,
}

/// Complete Layer-1 biological state & timeline for a single patient.
#[derive(Clone, Debug)]
pub struct LatentPerson {
    pub person_id: i64,
    pub gender_concept_id: i32,
    pub race_concept_id: i32,
    pub ethnicity_concept_id: i32,
    pub birth_day: i32,
    pub true_death_day: Option<i32>,
    pub terminal_inpatient: bool,
    pub u: [f64; 5],
    pub u_unobs: f64,
    /// Additional 3D independent unmeasured confounders (`[CV/vascular, GI/pain, SES]`).
    pub u_unobs_extra: [f64; 3],
    pub deprivation: f64,
    pub care_seeking: f64,
    pub adherence_pdc: f64,
    pub location_id: i64,
    pub care_site_id: i64,
    pub provider_id: i64,
    /// Primary NSAID provider preference IV (persisted as `provider_iv` for compatibility).
    pub provider_iv: f64,
    /// Independent AFib anticoagulation provider preference IV.
    pub provider_iv_anticoag: f64,
    /// Independent T2DM 2nd-line provider preference IV.
    pub provider_iv_dm: f64,
    pub conditions: Vec<LatentCondition>,
    pub treatments: Vec<LatentTreatment>,
    /// Strictly adapted Layer-1 prodromal acuity episode start days.
    pub acuity_starts: Vec<i32>,
    /// Optional Layer-1 adapted left-knot OU biomarker chain (populated when
    /// `clinical.nonlinear_hazards.enabled == true`).
    pub ou_chain: Option<AdaptedOuChain>,
}

/// Exact lower-triangular Cholesky factor `L` of the 5-factor multimorbidity correlation matrix.
/// Factors: [cardiometabolic, renal-vascular, neuro-psych, respiratory-inflamm, gi-onco-frailty].
const COPULA_CHOLESKY: [[f64; 5]; 5] = [
    [1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.5500, 0.8352, 0.0000, 0.0000, 0.0000],
    [0.1500, 0.0808, 0.9854, 0.0000, 0.0000],
    [0.2500, 0.1347, 0.1445, 0.9479, 0.0000],
    [0.3500, 0.2484, 0.2004, 0.2407, 0.8473],
];

/// Sample baseline age in years at `calendar_start` with distinct, realistic demographic
/// pyramids and smooth monotonically decreasing older-age density (no lower-bound spike).
fn sample_baseline_age(rng: &mut Pcg64, age_dist: &str, shift_years: f64) -> f64 {
    let u = rng.next_uniform_open01();
    let base = match age_dist {
        // Smooth monotonically decreasing density from 65 to 95 (pdf ~ (1 - x)^0.82)
        "elderly_medicare" => 65.0 + 30.0 * (1.0 - (1.0 - u).powf(0.55)),
        "all_ages" => {
            if u < 0.20 {
                1.0 + 17.0 * (u / 0.20)
            } else if u < 0.78 {
                18.0 + 47.0 * ((u - 0.20) / 0.58)
            } else {
                let t = (u - 0.78) / 0.22;
                65.0 + 30.0 * (1.0 - (1.0 - t).powf(0.55))
            }
        }
        // US adult pyramid: slightly younger working-age distribution (median ~46)
        "us_adult" => {
            if u < 0.36 {
                18.0 + 20.0 * (u / 0.36)
            } else if u < 0.78 {
                38.0 + 25.0 * ((u - 0.36) / 0.42)
            } else {
                let t = (u - 0.78) / 0.22;
                63.0 + 30.0 * (1.0 - (1.0 - t).powf(0.55))
            }
        }
        // US commercial insured working-age pyramid: strictly 18..=64 (commercial claims-like)
        "us_commercial" => {
            if u < 0.25 {
                18.0 + 12.0 * (u / 0.25)
            } else if u < 0.62 {
                30.0 + 18.0 * ((u - 0.25) / 0.37)
            } else {
                48.0 + 16.0 * ((u - 0.62) / 0.38)
            }
        }
        // European GP pyramid: older primary-care panel (median ~52)
        "eu_gp" => {
            if u < 0.22 {
                18.0 + 20.0 * (u / 0.22)
            } else if u < 0.66 {
                38.0 + 25.0 * ((u - 0.22) / 0.44)
            } else {
                let t = (u - 0.66) / 0.34;
                63.0 + 30.0 * (1.0 - (1.0 - t).powf(0.55))
            }
        }
        // "general_adult"
        _ => {
            if u < 0.30 {
                18.0 + 20.0 * (u / 0.30)
            } else if u < 0.72 {
                38.0 + 25.0 * ((u - 0.30) / 0.42)
            } else {
                let t = (u - 0.72) / 0.28;
                63.0 + 30.0 * (1.0 - (1.0 - t).powf(0.55))
            }
        }
    };
    if age_dist == "us_commercial" {
        (base + shift_years).clamp(18.0, 64.0)
    } else {
        (base + shift_years).clamp(1.0, 96.0)
    }
}

/// Draw a Zipf-distributed index in `0..n` with exponent `alpha = 1.15` and offset `q = 2.5`.
#[inline]
fn sample_zipf_index(rng: &mut Pcg64, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    let alpha = 1.15_f64;
    let q = 2.5_f64;
    let a1 = 1.0 - alpha; // -0.15
    let u = rng.next_uniform_open01();
    let lo = q.powf(a1);
    let hi = (q + n as f64).powf(a1);
    let x = (lo + u * (hi - lo)).powf(1.0 / a1) - q;
    (x.floor() as isize).clamp(0, (n - 1) as isize) as usize
}

/// Helper building piecewise-constant annual hazard intervals over `[start_day, end_day]`
/// aligned to `cal_start + k*365` plus `extra_cuts`, then sampling a single event day.
#[allow(clippy::too_many_arguments)]
fn sample_pw<F>(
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

/// Return `true` when `outcome_cid` is one of the core hazard-modeled Layer-1 endpoints
/// (`0` = all-cause mortality; or AMI, CHF, Stroke, CKD, GI Bleed, Pneumonia, Dementia, Nausea)
/// that support exact multiplicative hazard scaling for both protective (`log_hr < 0`) and
/// harmful (`log_hr > 0`) declarative drug effects.
#[inline]
pub fn is_core_effect_outcome(outcome_cid: i32) -> bool {
    matches!(
        outcome_cid,
        0 | COND_AMI
            | COND_CHF
            | COND_STROKE
            | COND_CKD
            | COND_GIBLEED
            | COND_PNEUMONIA
            | COND_DEMENTIA
            | COND_NAUSEA
    )
}

#[inline]
pub fn safety_effect_base_rate(spec: &SimulationSpec, outcome_cid: i32) -> f64 {
    spec.clinical
        .effects
        .iter()
        .find(|e| e.outcome_concept_id == outcome_cid && e.baseline_annual_rate.is_some())
        .and_then(|e| e.baseline_annual_rate)
        .unwrap_or(0.010)
}

#[inline]
pub fn has_non_core_safety_effect(spec: &SimulationSpec, outcome_cid: i32) -> bool {
    !is_core_effect_outcome(outcome_cid)
        && spec
            .clinical
            .effects
            .iter()
            .any(|e| e.outcome_concept_id == outcome_cid)
}

#[inline]
fn has_drug_effect_on(spec: &SimulationSpec, outcome_cid: i32) -> bool {
    spec.clinical
        .effects
        .iter()
        .any(|e| e.outcome_concept_id == outcome_cid && e.log_hr.abs() > 1e-12)
}

#[inline]
fn push_drug_effect_cuts(
    spec: &SimulationSpec,
    treatments: &[LatentTreatment],
    outcome_cid: i32,
    cuts: &mut Vec<i32>,
) {
    if spec.clinical.effects.is_empty() {
        return;
    }
    for eff in &spec.clinical.effects {
        if eff.outcome_concept_id != outcome_cid || eff.log_hr.abs() <= 1e-12 {
            continue;
        }
        for tx in treatments {
            if tx.ingredient_concept_id == eff.ingredient_concept_id {
                let s = tx.start_day.saturating_add(1);
                let e = if tx.stop_exclusive {
                    tx.stop_day
                } else {
                    tx.stop_day.saturating_add(1)
                };
                if e > s {
                    cuts.push(s);
                    cuts.push(e);
                }
            }
        }
    }
}

#[inline]
fn drug_effect_hazard_mult(
    spec: &SimulationSpec,
    treatments: &[LatentTreatment],
    outcome_cid: i32,
    day: i32,
) -> f64 {
    if spec.clinical.effects.is_empty() {
        return 1.0;
    }
    let mut sum_log_hr = 0.0;
    for eff in &spec.clinical.effects {
        if eff.outcome_concept_id != outcome_cid || eff.log_hr.abs() <= 1e-12 {
            continue;
        }
        let active = treatments.iter().any(|tx| {
            if tx.ingredient_concept_id != eff.ingredient_concept_id {
                return false;
            }
            let s = tx.start_day.saturating_add(1);
            let e = if tx.stop_exclusive {
                tx.stop_day
            } else {
                tx.stop_day.saturating_add(1)
            };
            day >= s && day < e
        });
        if active {
            sum_log_hr += eff.log_hr;
        }
    }
    if sum_log_hr.abs() > 1e-12 {
        sum_log_hr.exp()
    } else {
        1.0
    }
}

/// Simulate Layer-1 strictly forward-in-time latent biology for a single person `person_id`.
#[allow(clippy::too_many_arguments)]
pub fn simulate_latent_person(
    person_id: i64,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    bg_cloud_size: usize,
    nc_pool: &[i32],
    nc_pool_set: &FxHashSet<i32>,
    vocab: &VocabIndex,
    rng: &mut Pcg64,
) -> LatentPerson {
    let rebind_bio = |r: &mut Pcg64, tag: FeatureTag| {
        *r = Pcg64::for_person_feature(spec.seed, person_id as u64, StreamDomain::Biology, tag);
    };
    rebind_bio(rng, FeatureTag::BioDemographics);
    // -----------------------------------------------------------------------
    // Stage 1: Baseline demographics, 5-factor Gaussian copula, & independent IVs
    // -----------------------------------------------------------------------
    let is_female = rng.next_bernoulli(spec.population.female_fraction);
    let gender_concept_id = if is_female { GENDER_FEMALE } else { GENDER_MALE };

    let r_u = rng.next_uniform_open01();
    let race_concept_id = if r_u < 0.68 {
        RACE_WHITE
    } else if r_u < 0.82 {
        RACE_BLACK
    } else if r_u < 0.94 {
        RACE_ASIAN
    } else if r_u < 0.98 {
        RACE_NATIVE
    } else {
        RACE_PACIFIC
    };
    let ethnicity_concept_id = if rng.next_bernoulli(0.16) {
        ETHNICITY_HISPANIC
    } else {
        ETHNICITY_NOT_HISPANIC
    };

    let sampled_age = sample_baseline_age(
        rng,
        &spec.population.age_dist,
        spec.population.age_shift_years,
    );
    let birth_day = cal_start - (sampled_age * DAYS_PER_YEAR).round() as i32;
    let age_at_start = ((i64::from(cal_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(0.0);
    let age_std_start = (age_at_start - 50.0) / 18.0;
    let female_f = if is_female { 1.0 } else { 0.0 };

    let deprivation = rng.next_standard_normal() * spec.population.deprivation_std;
    let u_unobs = rng.next_standard_normal();

    let eps = [
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
    ];
    let ls = spec.population.latent_shift;
    let mu = [
        0.55 * age_std_start + 0.18 * deprivation - 0.12 * female_f + ls[0],
        0.60 * age_std_start + 0.12 * deprivation + ls[1],
        -0.08 * age_std_start + 0.25 * female_f + 0.22 * deprivation + ls[2],
        0.22 * age_std_start + 0.20 * deprivation + ls[3],
        0.65 * age_std_start + 0.15 * deprivation + ls[4],
    ];
    let mut u = [0.0; 5];
    for i in 0..5 {
        let mut s = mu[i];
        for (j, &e) in eps.iter().enumerate().take(i + 1) {
            s += COPULA_CHOLESKY[i][j] * e;
        }
        u[i] = s;
    }

    let care_seeking =
        0.25 * u[2] + 0.20 * u[4] + 0.15 * female_f + 0.90 * rng.next_standard_normal();
    let adherence_pdc = sigmoid(
        1.1 - 0.25 * deprivation - 0.20 * u[2] + 0.65 * rng.next_standard_normal(),
    )
    .clamp(0.25, 0.98);

    // Deterministic care-site / provider / location assignment (50 locations, 20 sites, 200 providers)
    let care_site_idx = ((rng.next_u64() % 20) + 1) as i64;
    let location_id = ((care_site_idx - 1) * 2 + (rng.next_u64() % 2) as i64) + 1;
    let provider_id = (care_site_idx - 1) * 10 + (rng.next_u64() % 10) as i64 + 1;

    // Three mutually independent provider-preference IVs (satisfies IV exclusion restriction!)
    let provider_iv_nsaid = provider_iv_normal(spec.seed, provider_id, IV_TAG_NSAID, 0.50);
    let provider_iv_anticoag = provider_iv_normal(spec.seed, provider_id, IV_TAG_ANTICOAG, 0.50);
    let provider_iv_dm = provider_iv_normal(spec.seed, provider_id, IV_TAG_DM, 0.50);

    // Horizon bounds: inclusive calendar `[cal_start, cal_end]` uses exclusive upper bound
    // `cal_end_excl = cal_end + 1` in continuous-time samplers so `cal_end` itself has full 1-day mass.
    // Mortality is sampled LAST in Stage 5 over `[cal_start + 1, cal_end_excl)` — zero survival-selection collider!
    let cal_end_excl = cal_end.saturating_add(1);
    let lookback_start = (cal_start - 1_825).max(birth_day + 365);
    let adult_start = lookback_start.max(age_gate_day(birth_day, 18.0));
    let age25_start = cal_start.max(age_gate_day(birth_day, 25.0));
    let age55_start = cal_start.max(age_gate_day(birth_day, 55.0));

    // 4D independent unmeasured confounders & strictly adapted prodromal acuity W_i(t)
    rebind_bio(rng, FeatureTag::BioUnobsExtra);
    let u_unobs_extra: [f64; 3] = [
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
    ];
    let u_unobs_4 = [
        u_unobs,
        u_unobs_extra[0],
        u_unobs_extra[1],
        u_unobs_extra[2],
    ];
    let mut acuity_starts: Vec<i32> = if cal_end_excl > cal_start {
        rebind_bio(rng, FeatureTag::BioProdromalAcuity);
        let ac_pts = build_breakpoints(cal_start, cal_end_excl, cal_start, &[]);
        let mut ac_intervals = Vec::with_capacity(ac_pts.len());
        for win in ac_pts.windows(2) {
            let s = win[0];
            let e = win[1];
            let age = year_bin_age(s, cal_start, birth_day);
            ac_intervals.push(HazardInterval {
                start_day: s,
                end_day: e,
                annual_rate: acuity_annual_rate(u, age),
            });
        }
        sample_piecewise_recurrent(rng, &ac_intervals, ACUITY_REFRACTORY_DAYS, ACUITY_MAX_EVENTS)
    } else {
        Vec::new()
    };

    let mut conditions = Vec::with_capacity(20);
    let mut treatments = Vec::with_capacity(10);

    #[allow(clippy::too_many_arguments)]
    fn add_cond(
        conditions: &mut Vec<LatentCondition>,
        cal_end: i32,
        birth_day: i32,
        pathway: impl Into<Cow<'static, str>>,
        concept_id: i32,
        onset_day: i32,
        is_chronic: bool,
        severity: EventSeverity,
        is_negative_control: bool,
    ) {
        if onset_day <= cal_end && onset_day >= birth_day {
            conditions.push(LatentCondition {
                pathway: pathway.into(),
                concept_id,
                onset_day,
                recognition_day: onset_day,
                is_chronic,
                severity,
                is_negative_control,
            });
        }
    }

    // -----------------------------------------------------------------------
    // Stage 2: Upstream Chronic Diseases (strictly forward-in-time piecewise hazards)
    // -----------------------------------------------------------------------
    let nl = &spec.clinical.nonlinear_hazards;
    let ou_chain: Option<AdaptedOuChain> = if nl.enabled {
        Some(AdaptedOuChain::new_full(
            spec.seed, person_id, cal_start, cal_end,
        ))
    } else {
        None
    };

    rebind_bio(rng, FeatureTag::BioChronic);
    let htn_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        htn_annual_rate(u, age, spec)
    });
    if let Some(d) = htn_day {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_HTN, d, true, EventSeverity::ChronicOutpatient, false);
    }

    let lipid_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        lipid_annual_rate(u, age, spec)
    });
    if let Some(d) = lipid_day {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_HYPERLIPID, d, true, EventSeverity::ChronicOutpatient, false);
    }

    let t2dm_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        t2dm_annual_rate(u, age, spec)
    });
    if let Some(d) = t2dm_day {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_T2DM, d, true, EventSeverity::ChronicOutpatient, false);
        // Microvascular diabetic complications strictly after T2DM onset (deferred to Stage 3b
        // under nonlinear lab-coupled hazards so smooth HbA1c/SBP depend acyclically on drugs!)
        if !nl.enabled {
            if let Some(dn) = sample_pw(rng, d + 90, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, _| {
                0.032 * (0.65 * u[1]).exp()
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_NEPHRO, dn, true, EventSeverity::ChronicOutpatient, false);
            }
            if let Some(dr) = sample_pw(rng, d + 90, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, _| {
                0.025 * (0.50 * u[0]).exp()
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_RETINO, dr, true, EventSeverity::ChronicOutpatient, false);
            }
            if let Some(dneu) = sample_pw(rng, d + 60, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, _| {
                0.035 * (0.45 * u[0]).exp()
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_NEURO, dneu, true, EventSeverity::ChronicOutpatient, false);
            }
        }
    }

    // CKD elevated strictly for t >= t2dm_day (deferred to Stage 3b under nonlinear lab-coupled
    // hazards or when a declarative drug effect targets CKD)
    let has_ckd_eff = has_drug_effect_on(spec, COND_CKD);
    let mut ckd_day: Option<i32> = None;
    if !nl.enabled && !has_ckd_eff {
        let ckd_cuts: Vec<i32> = t2dm_day.into_iter().collect();
        ckd_day = sample_pw(
            rng,
            adult_start,
            cal_end_excl,
            cal_start,
            birth_day,
            18.0,
            &ckd_cuts,
            |s, age| ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec),
        );
        if let Some(d) = ckd_day {
            add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_CKD, d, true, EventSeverity::ChronicOutpatient, false);
        }
    }

    // CAD elevated strictly after HTN, T2DM, and Hyperlipidemia onsets
    let mut cad_cuts = Vec::with_capacity(3);
    if let Some(d) = htn_day {
        cad_cuts.push(d);
    }
    if let Some(d) = t2dm_day {
        cad_cuts.push(d);
    }
    if let Some(d) = lipid_day {
        cad_cuts.push(d);
    }
    let cad_day = sample_pw(
        rng,
        adult_start,
        cal_end_excl,
        cal_start,
        birth_day,
        18.0,
        &cad_cuts,
        |s, age| {
            cad_annual_rate(
                u,
                age,
                female_f,
                htn_day.is_some_and(|d| s >= d),
                t2dm_day.is_some_and(|d| s >= d),
                lipid_day.is_some_and(|d| s >= d),
                spec,
            )
        },
    );
    if let Some(d) = cad_day {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_CAD, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // PVD elevated strictly after T2DM and HTN onsets
    let mut pvd_cuts = Vec::with_capacity(2);
    if let Some(d) = t2dm_day {
        pvd_cuts.push(d);
    }
    if let Some(d) = htn_day {
        pvd_cuts.push(d);
    }
    if let Some(d) = sample_pw(
        rng,
        adult_start,
        cal_end_excl,
        cal_start,
        birth_day,
        18.0,
        &pvd_cuts,
        |s, age| {
            pvd_annual_rate(
                u,
                age,
                t2dm_day.is_some_and(|td| s >= td),
                htn_day.is_some_and(|hd| s >= hd),
                spec,
            )
        },
    ) {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_PVD, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // AFib, Peptic Ulcer, Osteoarthritis
    let afib_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        afib_annual_rate(u, age, spec)
    });
    if let Some(d) = afib_day {
        add_cond(&mut conditions, cal_end, birth_day, "afib_stroke", COND_AFIB, d, true, EventSeverity::ChronicOutpatient, false);
    }

    let ulcer_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        ulcer_annual_rate(u, age, spec)
    });
    if let Some(d) = ulcer_day {
        add_cond(&mut conditions, cal_end, birth_day, "oa_nsaid_gibleed", COND_PEPTIC_ULCER, d, true, EventSeverity::ChronicOutpatient, false);
    }

    let oa_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        oa_annual_rate(u, age, spec)
    });
    if let Some(d) = oa_day {
        add_cond(&mut conditions, cal_end, birth_day, "oa_nsaid_gibleed", COND_OA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // Mental health chronic conditions
    let (dep_mult, _, _) = pathway_override(spec, "depression_mental_health");
    let mut dep_cuts = Vec::new();
    push_clinical_shock_cuts(spec, "depression_mental_health", &mut dep_cuts);
    let dep_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &dep_cuts, |s, _| {
        0.032 * dep_mult * (0.80 * u[2] + 0.25 * female_f).exp()
            * clinical_shock_multiplier(spec, "depression_mental_health", s)
    });
    if let Some(d) = dep_day {
        add_cond(&mut conditions, cal_end, birth_day, "depression_mental_health", COND_DEPRESSION, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &dep_cuts, |s, _| {
        0.028 * dep_mult * (0.75 * u[2]).exp()
            * clinical_shock_multiplier(spec, "depression_mental_health", s)
    }) {
        add_cond(&mut conditions, cal_end, birth_day, "depression_mental_health", COND_ANXIETY, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &dep_cuts, |s, age| {
        let a = (age - 50.0) / 18.0;
        0.025 * dep_mult * (0.60 * u[2] + 0.20 * a).exp()
            * clinical_shock_multiplier(spec, "depression_mental_health", s)
    }) {
        add_cond(&mut conditions, cal_end, birth_day, "depression_mental_health", COND_INSOMNIA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // Respiratory chronic conditions
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let copd_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &[], |_, age| {
        copd_annual_rate(u, age, spec)
    });
    if let Some(d) = copd_day {
        add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_COPD, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_pw(rng, lookback_start, cal_end_excl, cal_start, birth_day, 1.0, &[], |_, age| {
        let a = (age - 50.0) / 18.0;
        0.016 * resp_mult * (0.75 * u[3] - 0.25 * a).exp()
    }) {
        add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_ASTHMA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // Aging / Charlson chronic conditions (Dementia gated by time-varying age >= 55!)
    let mut ag_cuts = Vec::new();
    push_clinical_shock_cuts(spec, "aging_dementia", &mut ag_cuts);
    let has_dem_eff = has_drug_effect_on(spec, COND_DEMENTIA);
    let mut dem_day: Option<i32> = None;
    if !has_dem_eff {
        dem_day = sample_pw(rng, age55_start, cal_end_excl, cal_start, birth_day, 55.0, &ag_cuts, |s, age| {
            dementia_annual_rate(u, age, spec) * clinical_shock_multiplier(spec, "aging_dementia", s)
        });
        if let Some(d) = dem_day {
            add_cond(&mut conditions, cal_end, birth_day, "aging_dementia", COND_DEMENTIA, d, true, EventSeverity::ChronicOutpatient, false);
        }
    }
    let malig_day = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &ag_cuts, |s, age| {
        malignancy_annual_rate(u, age, spec) * clinical_shock_multiplier(spec, "aging_dementia", s)
    });
    if let Some(d) = malig_day {
        add_cond(&mut conditions, cal_end, birth_day, "aging_dementia", COND_MALIGNANCY, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &ag_cuts, |s, _| {
        0.006 * (0.55 * u[4] + 0.35 * u[2]).exp()
            * clinical_shock_multiplier(spec, "aging_dementia", s)
    }) {
        add_cond(&mut conditions, cal_end, birth_day, "aging_dementia", COND_LIVER, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_pw(rng, adult_start, cal_end_excl, cal_start, birth_day, 18.0, &ag_cuts, |s, _| {
        0.005 * (0.50 * u[3] + 0.35 * female_f).exp()
            * clinical_shock_multiplier(spec, "aging_dementia", s)
    }) {
        add_cond(&mut conditions, cal_end, birth_day, "aging_dementia", COND_RA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // -----------------------------------------------------------------------
    // Stage 2b: Optional Layer-1 Chronic Disease Recognition Lag
    //
    // Uses dedicated `FeatureTag::BioRecognition` RNG so enabling or changing
    // `chronic_recognition_lag_days` never perturbs chronic onset or acute RNG draws,
    // and consumes zero draws when `chronic_recognition_lag_days == 0.0`.
    // -----------------------------------------------------------------------
    let mean_rec_lag = spec.clinical.chronic_recognition_lag_days;
    let mut rec_rng = Pcg64::for_person_feature(
        spec.seed,
        person_id as u64,
        StreamDomain::Biology,
        FeatureTag::BioRecognition,
    );
    if mean_rec_lag > 0.0 {
        for c in &mut conditions {
            if c.is_chronic {
                let lag = (rec_rng.next_exponential() * mean_rec_lag)
                    .round()
                    .min(1_095.0) as i32;
                c.recognition_day = c.onset_day.saturating_add(lag);
            }
        }
    }
    fn find_rec_day(conditions: &[LatentCondition], cid: i32) -> Option<i32> {
        conditions
            .iter()
            .find(|c| c.concept_id == cid)
            .map(|c| c.recognition_day)
    }

    // -----------------------------------------------------------------------
    // Stage 3: Treatments (strictly after recognition, exact P(A = a_i | X_i) propensities)
    // -----------------------------------------------------------------------
    let dus = &spec.clinical.drug_utilization;
    let mut dus_rng = Pcg64::for_person_feature(
        spec.seed,
        person_id as u64,
        StreamDomain::Biology,
        FeatureTag::BioDus,
    );
    rebind_bio(rng, FeatureTag::BioTreatments);
    let mut bp_drug_start: Option<i32> = None;
    let mut met_start_day: Option<i32> = None;
    let mut dm2_start_day: Option<i32> = None;
    let mut ckd_pre_end: i32 = cal_end_excl;

    // When NonlinearHazardConfig or a declarative CKD drug effect deferred Stage-2 CKD,
    // pre-resolve treatment start dates (which do NOT depend on CKD) and sample pre-treatment
    // CKD BEFORE class-choice propensities so HTN/T2DM/AFib prescribing accurately sees prior CKD.
    let pre_sample_ckd = nl.enabled || has_ckd_eff;
    let mut pre_dm2_sampled = false;
    if pre_sample_ckd {
        bp_drug_start = find_rec_day(&conditions, COND_HTN)
            .map(|d| d + 7)
            .filter(|&d| d <= cal_end);
        met_start_day = find_rec_day(&conditions, COND_T2DM)
            .map(|d| d + 7)
            .filter(|&d| d <= cal_end);
        if let Some(d) = find_rec_day(&conditions, COND_T2DM) {
            let esc_start = d.saturating_add(60);
            if esc_start < cal_end_excl {
                let mut esc_cuts = Vec::with_capacity(2);
                if let Some(hd) = htn_day {
                    esc_cuts.push(hd);
                }
                if let Some(cd) = cad_day {
                    esc_cuts.push(cd);
                }
                dm2_start_day = sample_pw(
                    rng,
                    esc_start,
                    cal_end_excl,
                    cal_start,
                    birth_day,
                    18.0,
                    &esc_cuts,
                    |s, _| {
                        dm2_escalation_annual_rate_v3(
                            u,
                            htn_day.is_some_and(|hd| s >= hd),
                            cad_day.is_some_and(|cd| s >= cd),
                            u_unobs_4,
                            spec,
                        )
                    },
                );
            }
            pre_dm2_sampled = true;
        }
        if has_ckd_eff {
            let mut earliest_eff_day = cal_end_excl;
            let cand_starts: [Option<i32>; 10] = [
                bp_drug_start.map(|d| d.saturating_add(1)),
                met_start_day.map(|d| d.saturating_add(1)),
                dm2_start_day.map(|d| d.saturating_add(1)),
                find_rec_day(&conditions, COND_HYPERLIPID).map(|d| d.saturating_add(15)),
                find_rec_day(&conditions, COND_CAD).map(|d| d.saturating_add(4)),
                find_rec_day(&conditions, COND_AFIB).map(|d| d.saturating_add(1)),
                find_rec_day(&conditions, COND_OA).map(|d| d.saturating_add(1)),
                find_rec_day(&conditions, COND_DEPRESSION).map(|d| d.saturating_add(1)),
                find_rec_day(&conditions, COND_COPD).map(|d| d.saturating_add(6)),
                find_rec_day(&conditions, COND_DEMENTIA).map(|d| d.saturating_add(15)),
            ];
            for cand in cand_starts.into_iter().flatten() {
                if cand < earliest_eff_day {
                    earliest_eff_day = cand;
                }
            }
            ckd_pre_end = earliest_eff_day.clamp(adult_start, cal_end_excl);
        }
        if ckd_pre_end > adult_start {
            let mut ckd_pre_cuts = Vec::with_capacity(48);
            if let Some(d) = t2dm_day {
                ckd_pre_cuts.push(d);
            }
            if let Some(ref ou) = ou_chain {
                if let Some(d) = htn_day {
                    ckd_pre_cuts.push(d);
                }
                if let Some(d) = bp_drug_start {
                    ckd_pre_cuts.push(d);
                }
                if let Some(d) = met_start_day {
                    ckd_pre_cuts.push(d);
                }
                if let Some(d) = dm2_start_day {
                    ckd_pre_cuts.push(d);
                }
                ou.push_knot_cuts(adult_start, ckd_pre_end, &mut ckd_pre_cuts);
            }
            ckd_day = sample_pw(
                rng,
                adult_start,
                ckd_pre_end,
                cal_start,
                birth_day,
                18.0,
                &ckd_pre_cuts,
                |s, age| {
                    let base = ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec);
                    if let Some(ref ou) = ou_chain {
                        let hba1c = ou.hba1c_at(
                            s,
                            u,
                            t2dm_day,
                            met_start_day,
                            dm2_start_day,
                            true,
                            spec.seed,
                            person_id,
                        );
                        let sbp = ou.sbp_at(
                            s,
                            birth_day,
                            u,
                            htn_day,
                            bp_drug_start,
                            true,
                            spec.seed,
                            person_id,
                        );
                        base * nonlinear_lab_log_hr(nl, LabHazardKind::RenalMicro, hba1c, sbp, 90.0)
                            .exp()
                    } else {
                        base
                    }
                },
            );
            if let Some(d) = ckd_day {
                add_cond(
                    &mut conditions,
                    cal_end,
                    birth_day,
                    "cardiometabolic_renal",
                    COND_CKD,
                    d,
                    true,
                    EventSeverity::ChronicOutpatient,
                    false,
                );
                if mean_rec_lag > 0.0 {
                    let lag = (rec_rng.next_exponential() * mean_rec_lag)
                        .round()
                        .min(1_095.0) as i32;
                    if let Some(last) = conditions.last_mut() {
                        if last.concept_id == COND_CKD && last.onset_day == d {
                            last.recognition_day = d.saturating_add(lag);
                        }
                    }
                }
            }
        }
    }
    if let Some(d) = find_rec_day(&conditions, COND_HTN) {
        let tx_start = d + 7;
        if tx_start <= cal_end {
            bp_drug_start = Some(tx_start);
            let age_init =
                ((i64::from(tx_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(18.0);
            let probs = htn_class_probs_v3(
                tx_start,
                age_init,
                is_female,
                race_concept_id == RACE_BLACK,
                t2dm_day.is_some_and(|td| td <= tx_start),
                ckd_day.is_some_and(|cd| cd <= tx_start),
                cad_day.is_some_and(|cd| cd <= tx_start),
                u,
                u_unobs_4,
                provider_iv_dm,
                spec,
            );
            let r_htn = rng.next_uniform_open01();
            let (is_acei, drug, prop) = if r_htn < probs[0] {
                (true, DRUG_LISINOPRIL, probs[0])
            } else if r_htn < probs[0] + probs[1] {
                (false, DRUG_LOSARTAN, probs[1])
            } else if r_htn < probs[0] + probs[1] + probs[2] {
                (false, DRUG_AMLODIPINE, probs[2])
            } else {
                (false, DRUG_HCTZ, probs[3])
            };
            let mut htn_stop = cal_end;
            let mut arb_switch: Option<i32> = None;
            if is_acei
                && dus.enabled
                && dus.acei_to_arb_switch_prob > 0.0
                && dus_rng.next_bernoulli(dus.acei_to_arb_switch_prob)
            {
                let switch_lag =
                    (30.0 + dus_rng.next_exponential() * 150.0).clamp(30.0, 730.0) as i32;
                let sw = tx_start.saturating_add(switch_lag);
                if sw <= cal_end {
                    htn_stop = (sw - 1).max(tx_start);
                    arb_switch = Some(sw);
                }
            }
            if dus.enabled && dus.htn_discontinuation_annual_rate > 0.0 && tx_start < cal_end {
                let stop_rate = dus.htn_discontinuation_annual_rate
                    * (1.35 - adherence_pdc).clamp(0.25, 1.50);
                if let Some(disc_day) = sample_piecewise_exp(
                    &mut dus_rng,
                    &[HazardInterval {
                        start_day: tx_start.saturating_add(1),
                        end_day: cal_end_excl,
                        annual_rate: stop_rate,
                    }],
                ) {
                    let disc_stop = disc_day.min(cal_end).max(tx_start);
                    if disc_stop < htn_stop {
                        htn_stop = disc_stop;
                        arb_switch = None;
                    }
                }
            }
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: drug.0,
                ingredient_concept_id: drug.1,
                start_day: tx_start,
                stop_day: htn_stop,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(prop),
                true_log_hr: 0.0,
            });
            if let Some(sw) = arb_switch {
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("cardiometabolic_renal"),
                    drug_concept_id: DRUG_LOSARTAN.0,
                    ingredient_concept_id: DRUG_LOSARTAN.1,
                    start_day: sw,
                    stop_day: cal_end,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: None,
                    true_log_hr: 0.0,
                });
            }
        }
    }

    if let Some(d) = find_rec_day(&conditions, COND_HYPERLIPID) {
        let tx_start = d + 14;
        if tx_start <= cal_end && rng.next_bernoulli(0.70) {
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: DRUG_ATORVASTATIN.0,
                ingredient_concept_id: DRUG_ATORVASTATIN.1,
                start_day: tx_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(0.70),
                true_log_hr: 0.0,
            });
        }
    }

    if let Some(d) = find_rec_day(&conditions, COND_T2DM) {
        let met_start = d + 7;
        if met_start <= cal_end {
            met_start_day = Some(met_start);
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: DRUG_METFORMIN.0,
                ingredient_concept_id: DRUG_METFORMIN.1,
                start_day: met_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(1.0),
                true_log_hr: 0.0,
            });
        }
        let esc_start = d.saturating_add(60);
        if esc_start < cal_end_excl {
            let resolved_second_start = if pre_dm2_sampled {
                dm2_start_day
            } else {
                let mut esc_cuts = Vec::with_capacity(2);
                if let Some(hd) = htn_day {
                    esc_cuts.push(hd);
                }
                if let Some(cd) = cad_day {
                    esc_cuts.push(cd);
                }
                let sampled = sample_pw(
                    rng,
                    esc_start,
                    cal_end_excl,
                    cal_start,
                    birth_day,
                    18.0,
                    &esc_cuts,
                    |s, _| {
                        dm2_escalation_annual_rate_v3(
                            u,
                            htn_day.is_some_and(|hd| s >= hd),
                            cad_day.is_some_and(|cd| s >= cd),
                            u_unobs_4,
                            spec,
                        )
                    },
                );
                dm2_start_day = sampled;
                sampled
            };
            if let Some(second_start) = resolved_second_start {
                let age_sec = ((i64::from(second_start) - i64::from(birth_day)) as f64
                    / DAYS_PER_YEAR)
                    .max(18.0);
                let probs = dm2_class_probs_v3(
                    second_start,
                    age_sec,
                    is_female,
                    cad_day.is_some_and(|cd| cd <= second_start),
                    afib_day.is_some_and(|ad| ad <= second_start),
                    ckd_day.is_some_and(|cd| cd <= second_start),
                    deprivation,
                    u,
                    u_unobs_4,
                    provider_iv_dm,
                    spec,
                );
                let r_dm = rng.next_uniform_open01();
                let (drug2, prop) = if r_dm < probs[0] {
                    (DRUG_EMPAGLIFLOZIN, probs[0])
                } else if r_dm < probs[0] + probs[1] {
                    (DRUG_SEMAGLUTIDE, probs[1])
                } else if r_dm < probs[0] + probs[1] + probs[2] {
                    (DRUG_SITAGLIPTIN, probs[2])
                } else {
                    (DRUG_GLIPIZIDE, probs[3])
                };
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("cardiometabolic_renal"),
                    drug_concept_id: drug2.0,
                    ingredient_concept_id: drug2.1,
                    start_day: second_start,
                    stop_day: cal_end,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: Some(prop),
                    true_log_hr: 0.0,
                });
            }
        }
    }

    if let Some(d) = find_rec_day(&conditions, COND_CAD) {
        let asp_start = d + 3;
        if asp_start <= cal_end {
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: DRUG_ASPIRIN.0,
                ingredient_concept_id: DRUG_ASPIRIN.1,
                start_day: asp_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(1.0),
                true_log_hr: 0.0,
            });
        }
    }

    // AFib -> Anticoagulation (immediate decision at afib_day, adherence-driven memoryless stop)
    let mut anticoag_arm = AnticoagArm::None;
    let mut anticoag_window: Option<(i32, i32)> = None;
    let mut anticoag_switch_day: Option<i32> = None;
    if let Some(d) = find_rec_day(&conditions, COND_AFIB).filter(|&rd| rd <= cal_end) {
        let init_day = d;
        let age_init = ((i64::from(init_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(18.0);
        let p_treat = p_afib_treat_fn(
            age_init,
            htn_day.is_some_and(|hd| hd <= init_day),
            t2dm_day.is_some_and(|td| td <= init_day),
            cad_day.is_some_and(|cd| cd <= init_day),
            u_unobs,
            provider_iv_anticoag,
            spec,
        );
        if rng.next_bernoulli(p_treat) {
            let p_doac = p_afib_doac_fn_v3(
                init_day,
                age_init,
                ckd_day.is_some_and(|cd| cd <= init_day),
                ulcer_day.is_some_and(|ud| ud <= init_day),
                deprivation,
                u_unobs_4,
                provider_iv_anticoag,
                spec,
            );
            let is_doac = rng.next_bernoulli(p_doac);
            let drug = if is_doac {
                if rng.next_bernoulli(0.60) {
                    DRUG_APIXABAN
                } else {
                    DRUG_RIVAROXABAN
                }
            } else {
                DRUG_WARFARIN
            };
            let stop_day_excl = sample_piecewise_exp(
                rng,
                &[HazardInterval {
                    start_day: init_day.saturating_add(1),
                    end_day: cal_end_excl,
                    annual_rate: anticoag_stop_annual_rate(adherence_pdc),
                }],
            )
            .unwrap_or(cal_end_excl)
            .max(init_day.saturating_add(1));
            let stop_day = stop_day_excl.min(cal_end).max(init_day);
            anticoag_arm = if is_doac {
                AnticoagArm::Doac
            } else {
                AnticoagArm::Warfarin
            };
            anticoag_window = Some((init_day, stop_day_excl));
            let mut primary_stop = stop_day;
            let mut primary_stop_excl = false;
            if !is_doac
                && dus.enabled
                && dus.warfarin_to_doac_switch_prob > 0.0
                && dus_rng.next_bernoulli(dus.warfarin_to_doac_switch_prob)
            {
                let switch_lag =
                    (45.0 + dus_rng.next_exponential() * 210.0).clamp(45.0, 900.0) as i32;
                let sw = init_day.saturating_add(switch_lag);
                if sw < stop_day_excl && sw <= cal_end {
                    // Exclusive upper bound `sw` matches half-open `[start, stop)` in `oracle_prep`
                    // (zero future-switch leak at `t0 = sw - 1`) while `stop_exclusive = true` stops
                    // Layer-2 Warfarin refills strictly `< sw`.
                    primary_stop = sw;
                    primary_stop_excl = true;
                    anticoag_switch_day = Some(sw);
                }
            }
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("afib_stroke"),
                drug_concept_id: drug.0,
                ingredient_concept_id: drug.1,
                start_day: init_day,
                stop_day: primary_stop,
                stop_exclusive: primary_stop_excl,
                days_supply: 30,
                // Exact P(A = assigned arm | X) = P(treat | X) * P(arm | treat, X)
                true_propensity: Some(if is_doac {
                    p_treat * p_doac
                } else {
                    p_treat * (1.0 - p_doac)
                }),
                true_log_hr: stroke_anticoag_log_hr(anticoag_arm, spec),
            });
            if let Some(sw) = anticoag_switch_day {
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("afib_stroke"),
                    drug_concept_id: DRUG_APIXABAN.0,
                    ingredient_concept_id: DRUG_APIXABAN.1,
                    start_day: sw,
                    stop_day,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: None,
                    true_log_hr: stroke_anticoag_log_hr(AnticoagArm::Doac, spec),
                });
            }
        }
    }

    // OA -> NSAID + optional Omeprazole PPI (memoryless initiation & adherence-driven stop)
    let mut nsaid_arm = NsaidArm::None;
    let mut nsaid_window: Option<(i32, i32)> = None;
    let mut ppi_window: Option<(i32, i32)> = None;
    if let Some(d) = find_rec_day(&conditions, COND_OA).filter(|&rd| rd <= cal_end) {
        if let Some(init_day) = sample_piecewise_exp(
            rng,
            &[HazardInterval {
                start_day: d,
                end_day: cal_end_excl,
                annual_rate: OA_NSAID_INIT_ANNUAL_RATE,
            }],
        ) {
            let age_init =
                ((i64::from(init_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(18.0);
            let prior_ulcer = ulcer_day.is_some_and(|ud| ud <= init_day);
            let prior_htn = htn_day.is_some_and(|hd| hd <= init_day);
            let prior_cad = cad_day.is_some_and(|cd| cd <= init_day);
            let p_celecoxib = p_celecoxib_fn_v3(
                age_init,
                prior_ulcer,
                prior_htn,
                prior_cad,
                u_unobs_4,
                provider_iv_nsaid,
                spec,
            );
            let is_celecoxib = rng.next_bernoulli(p_celecoxib);
            let drug = if is_celecoxib {
                DRUG_CELECOXIB
            } else {
                let r = rng.next_uniform_open01();
                if r < 0.40 {
                    DRUG_DICLOFENAC
                } else if r < 0.75 {
                    DRUG_NAPROXEN
                } else {
                    DRUG_IBUPROFEN
                }
            };
            let stop_day_excl = sample_piecewise_exp(
                rng,
                &[HazardInterval {
                    start_day: init_day.saturating_add(1),
                    end_day: cal_end_excl,
                    annual_rate: nsaid_stop_annual_rate(adherence_pdc),
                }],
            )
            .unwrap_or(cal_end_excl)
            .max(init_day.saturating_add(1));
            let stop_day = stop_day_excl.min(cal_end).max(init_day);
            let celecoxib_log_hr = gi_bleed_celecoxib_log_hr(spec);
            nsaid_arm = if is_celecoxib {
                NsaidArm::Celecoxib
            } else {
                NsaidArm::NonSelective
            };
            nsaid_window = Some((init_day, stop_day_excl));
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("oa_nsaid_gibleed"),
                drug_concept_id: drug.0,
                ingredient_concept_id: drug.1,
                start_day: init_day,
                stop_day,
                stop_exclusive: false,
                days_supply: 30,
                // Exact P(A = assigned NSAID arm | initiation, X) so IPTW = 1 / true_propensity
                true_propensity: Some(if is_celecoxib {
                    p_celecoxib
                } else {
                    1.0 - p_celecoxib
                }),
                true_log_hr: if is_celecoxib { celecoxib_log_hr } else { 0.0 },
            });

            let p_ppi = p_ppi_fn(age_init, prior_ulcer);
            if rng.next_bernoulli(p_ppi) {
                ppi_window = Some((init_day, stop_day_excl));
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("oa_nsaid_gibleed"),
                    drug_concept_id: DRUG_OMEPRAZOLE.0,
                    ingredient_concept_id: DRUG_OMEPRAZOLE.1,
                    start_day: init_day,
                    stop_day,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: Some(p_ppi),
                    true_log_hr: GI_BLEED_PPI_LOG_HR,
                });
            }
        }
    }

    // Depression -> SSRI/SNRI + active-exposure Nausea (strictly within [ad_start + 1, ad_stop])
    if let Some(d) = find_rec_day(&conditions, COND_DEPRESSION) {
        let ad_start = d + 3;
        if ad_start <= cal_end {
            const AD_POOL: [(i32, i32); 4] = [
                DRUG_SERTRALINE,
                DRUG_FLUOXETINE,
                DRUG_CITALOPRAM,
                DRUG_VENLAFAXINE,
            ];
            let ad_idx = (rng.next_u64() % 4) as usize;
            let ad = AD_POOL[ad_idx];
            let ad_stop = sample_piecewise_exp(
                rng,
                &[HazardInterval {
                    start_day: ad_start.saturating_add(1),
                    end_day: cal_end_excl,
                    annual_rate: 0.70 * (1.45 - adherence_pdc),
                }],
            )
            .unwrap_or(cal_end)
            .max(ad_start);

            // Realistic 2nd/3rd-line antidepressant switching on an isolated RNG substream.
            // Switch times are sampled strictly forward and independent of `ad_stop`, preserving
            // the exact total exposure span, memoryless remaining-duration law, and nausea hazard.
            let mut sw_rng = Pcg64::for_person_feature(
                spec.seed,
                person_id as u64,
                StreamDomain::Biology,
                FeatureTag::BioAdSwitch,
            );
            let mut ad_spans: [((i32, i32), i32, i32); 3] = [(ad, ad_start, ad_stop); 3];
            let mut n_spans = 1usize;
            let sw1_p = sw_rng.next_bernoulli(0.28);
            let sw1_delta = 45 + (sw_rng.next_u64() % 76) as i32;
            let sw1_day = ad_start.saturating_add(sw1_delta);
            if sw1_p && sw1_day < ad_stop {
                let idx2 = (ad_idx + 1 + (sw_rng.next_u64() % 3) as usize) % 4;
                ad_spans[0].2 = sw1_day;
                ad_spans[1] = (AD_POOL[idx2], sw1_day, ad_stop);
                n_spans = 2;

                let sw2_p = sw_rng.next_bernoulli(0.40);
                let sw2_delta = 45 + (sw_rng.next_u64() % 76) as i32;
                let sw2_day = sw1_day.saturating_add(sw2_delta);
                if sw2_p && sw2_day < ad_stop {
                    let mut rem = [0usize; 2];
                    let mut ri = 0usize;
                    for c in 0..4 {
                        if c != ad_idx && c != idx2 {
                            rem[ri] = c;
                            ri += 1;
                        }
                    }
                    let idx3 = rem[(sw_rng.next_u64() % 2) as usize];
                    ad_spans[1].2 = sw2_day;
                    ad_spans[2] = (AD_POOL[idx3], sw2_day, ad_stop);
                    n_spans = 3;
                }
            }
            for &(span_ad, span_start, span_stop) in &ad_spans[..n_spans] {
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("depression_mental_health"),
                    drug_concept_id: span_ad.0,
                    ingredient_concept_id: span_ad.1,
                    start_day: span_start,
                    stop_day: span_stop,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: Some(0.25),
                    true_log_hr: 0.0,
                });
            }
            let nausea_rate = 0.11 * (0.25 * female_f + 0.25 * u[2] + 0.20 * u[4]).exp();
            let mut nau_cuts = Vec::new();
            push_drug_effect_cuts(spec, &treatments, COND_NAUSEA, &mut nau_cuts);
            let nau_s = ad_start.saturating_add(1);
            let nau_e = ad_stop.saturating_add(1);
            let nau_day = if nau_cuts.is_empty() {
                sample_piecewise_exp(
                    rng,
                    &[HazardInterval {
                        start_day: nau_s,
                        end_day: nau_e,
                        annual_rate: nausea_rate,
                    }],
                )
            } else {
                let nau_pts = build_breakpoints(nau_s, nau_e, cal_start, &nau_cuts);
                let mut nau_ints = Vec::with_capacity(nau_pts.len());
                for win in nau_pts.windows(2) {
                    nau_ints.push(HazardInterval {
                        start_day: win[0],
                        end_day: win[1],
                        annual_rate: nausea_rate
                            * drug_effect_hazard_mult(spec, &treatments, COND_NAUSEA, win[0]),
                    });
                }
                sample_piecewise_exp(rng, &nau_ints)
            };
            if let Some(nd) = nau_day {
                add_cond(&mut conditions, cal_end, birth_day, "depression_mental_health", COND_NAUSEA, nd, false, EventSeverity::AcuteOutpatient, false);
            }
        }
    }

    if let Some(d) = find_rec_day(&conditions, COND_COPD) {
        let inh_start = d + 5;
        if inh_start <= cal_end {
            let is_alb = rng.next_bernoulli(0.55);
            let inh = if is_alb { DRUG_ALBUTEROL } else { DRUG_TIOTROPIUM };
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("respiratory_infection"),
                drug_concept_id: inh.0,
                ingredient_concept_id: inh.1,
                start_day: inh_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(if is_alb { 0.55 } else { 0.45 }),
                true_log_hr: 0.0,
            });
        }
    }

    if let Some(d) = find_rec_day(&conditions, COND_DEMENTIA) {
        let dem_start = d + 14;
        if dem_start <= cal_end {
            let is_don = rng.next_bernoulli(0.65);
            let dem_drug = if is_don { DRUG_DONEPEZIL } else { DRUG_MEMANTINE };
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("aging_dementia"),
                drug_concept_id: dem_drug.0,
                ingredient_concept_id: dem_drug.1,
                start_day: dem_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(if is_don { 0.65 } else { 0.35 }),
                true_log_hr: 0.0,
            });
        }
    }

    // -----------------------------------------------------------------------
    // Stage 3b: Acyclic lab-coupled microvascular & CKD hazards (only when `nonlinear_hazards.enabled`)
    // -----------------------------------------------------------------------
    if let Some(ref ou) = ou_chain {
        let apply_rec = |conds: &mut Vec<LatentCondition>, rrng: &mut Pcg64, d: i32, cid: i32| {
            if mean_rec_lag > 0.0 {
                let lag = (rrng.next_exponential() * mean_rec_lag)
                    .round()
                    .min(1_095.0) as i32;
                if let Some(last) = conds.last_mut() {
                    if last.concept_id == cid && last.onset_day == d {
                        last.recognition_day = d.saturating_add(lag);
                    }
                }
            }
        };
        let mut renal_cuts = Vec::with_capacity(48);
        if let Some(d) = t2dm_day {
            renal_cuts.push(d);
        }
        if let Some(d) = htn_day {
            renal_cuts.push(d);
        }
        if let Some(d) = bp_drug_start {
            renal_cuts.push(d);
        }
        if let Some(d) = met_start_day {
            renal_cuts.push(d);
        }
        if let Some(d) = dm2_start_day {
            renal_cuts.push(d);
        }
        ou.push_knot_cuts(adult_start, cal_end_excl, &mut renal_cuts);
        let renal_mult_at = |s: i32| -> f64 {
            let hba1c = ou.hba1c_at(
                s, u, t2dm_day, met_start_day, dm2_start_day, true, spec.seed, person_id,
            );
            let sbp = ou.sbp_at(
                s, birth_day, u, htn_day, bp_drug_start, true, spec.seed, person_id,
            );
            nonlinear_lab_log_hr(nl, LabHazardKind::RenalMicro, hba1c, sbp, 90.0).exp()
        };
        if let Some(d) = t2dm_day {
            if let Some(dn) = sample_pw(rng, d + 90, cal_end_excl, cal_start, birth_day, 18.0, &renal_cuts, |s, _| {
                0.032 * (0.65 * u[1]).exp() * renal_mult_at(s)
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_NEPHRO, dn, true, EventSeverity::ChronicOutpatient, false);
                apply_rec(&mut conditions, &mut rec_rng, dn, COND_DIAB_NEPHRO);
            }
            if let Some(dr) = sample_pw(rng, d + 90, cal_end_excl, cal_start, birth_day, 18.0, &renal_cuts, |s, _| {
                0.025 * (0.50 * u[0]).exp() * renal_mult_at(s)
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_RETINO, dr, true, EventSeverity::ChronicOutpatient, false);
                apply_rec(&mut conditions, &mut rec_rng, dr, COND_DIAB_RETINO);
            }
            if let Some(dneu) = sample_pw(rng, d + 60, cal_end_excl, cal_start, birth_day, 18.0, &renal_cuts, |s, _| {
                0.035 * (0.45 * u[0]).exp() * renal_mult_at(s)
            }) {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_DIAB_NEURO, dneu, true, EventSeverity::ChronicOutpatient, false);
                apply_rec(&mut conditions, &mut rec_rng, dneu, COND_DIAB_NEURO);
            }
        }
        if has_ckd_eff && ckd_day.is_none() && ckd_pre_end < cal_end_excl {
            push_drug_effect_cuts(spec, &treatments, COND_CKD, &mut renal_cuts);
            ckd_day = sample_pw(
                rng,
                ckd_pre_end,
                cal_end_excl,
                cal_start,
                birth_day,
                18.0,
                &renal_cuts,
                |s, age| {
                    ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec)
                        * renal_mult_at(s)
                        * drug_effect_hazard_mult(spec, &treatments, COND_CKD, s)
                },
            );
            if let Some(d) = ckd_day {
                add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_CKD, d, true, EventSeverity::ChronicOutpatient, false);
                apply_rec(&mut conditions, &mut rec_rng, d, COND_CKD);
            }
        }
    } else if has_ckd_eff && ckd_day.is_none() && ckd_pre_end < cal_end_excl {
        let mut ckd_cuts: Vec<i32> = t2dm_day.into_iter().collect();
        push_drug_effect_cuts(spec, &treatments, COND_CKD, &mut ckd_cuts);
        ckd_day = sample_pw(
            rng,
            ckd_pre_end,
            cal_end_excl,
            cal_start,
            birth_day,
            18.0,
            &ckd_cuts,
            |s, age| {
                ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec)
                    * drug_effect_hazard_mult(spec, &treatments, COND_CKD, s)
            },
        );
        if let Some(d) = ckd_day {
            add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_CKD, d, true, EventSeverity::ChronicOutpatient, false);
            if mean_rec_lag > 0.0 {
                let lag = (rec_rng.next_exponential() * mean_rec_lag).round().min(1_095.0) as i32;
                if let Some(last) = conditions.last_mut() {
                    if last.concept_id == COND_CKD && last.onset_day == d {
                        last.recognition_day = d.saturating_add(lag);
                    }
                }
            }
        }
    }
    if has_dem_eff {
        let mut dem_cuts = Vec::new();
        push_clinical_shock_cuts(spec, "aging_dementia", &mut dem_cuts);
        push_drug_effect_cuts(spec, &treatments, COND_DEMENTIA, &mut dem_cuts);
        dem_day = sample_pw(
            rng,
            age55_start,
            cal_end_excl,
            cal_start,
            birth_day,
            55.0,
            &dem_cuts,
            |s, age| {
                dementia_annual_rate(u, age, spec)
                    * clinical_shock_multiplier(spec, "aging_dementia", s)
                    * drug_effect_hazard_mult(spec, &treatments, COND_DEMENTIA, s)
            },
        );
        if let Some(d) = dem_day {
            add_cond(&mut conditions, cal_end, birth_day, "aging_dementia", COND_DEMENTIA, d, true, EventSeverity::ChronicOutpatient, false);
            let mut dem_rec = d;
            if mean_rec_lag > 0.0 {
                let lag = (rec_rng.next_exponential() * mean_rec_lag).round().min(1_095.0) as i32;
                dem_rec = d.saturating_add(lag);
                if let Some(last) = conditions.last_mut() {
                    if last.concept_id == COND_DEMENTIA && last.onset_day == d {
                        last.recognition_day = dem_rec;
                    }
                }
            }
            let dem_start = dem_rec + 14;
            if dem_start <= cal_end {
                let is_don = rng.next_bernoulli(0.65);
                let dem_drug = if is_don { DRUG_DONEPEZIL } else { DRUG_MEMANTINE };
                treatments.push(LatentTreatment {
                    pathway: Cow::Borrowed("aging_dementia"),
                    drug_concept_id: dem_drug.0,
                    ingredient_concept_id: dem_drug.1,
                    start_day: dem_start,
                    stop_day: cal_end,
                    stop_exclusive: false,
                    days_supply: 30,
                    true_propensity: Some(if is_don { 0.65 } else { 0.35 }),
                    true_log_hr: 0.0,
                });
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage 4: Acute Clinical Outcomes & Exact-Null Negative Controls (strictly causal!)
    // -----------------------------------------------------------------------
    rebind_bio(rng, FeatureTag::BioAcute);
    let cvd_lab_mult_at = |s: i32| -> f64 {
        let Some(ref ou) = ou_chain else {
            return 1.0;
        };
        let hba1c = ou.hba1c_at(
            s, u, t2dm_day, met_start_day, dm2_start_day, true, spec.seed, person_id,
        );
        let sbp = ou.sbp_at(
            s, birth_day, u, htn_day, bp_drug_start, true, spec.seed, person_id,
        );
        let (_, egfr) = ou.scr_and_egfr_at(
            s, birth_day, is_female, u, ckd_day, true, spec.seed, person_id,
        );
        nonlinear_lab_log_hr(nl, LabHazardKind::Cardiovascular, hba1c, sbp, egfr).exp()
    };
    let push_cvd_ou_cuts = |start_d: i32, cuts: &mut Vec<i32>| {
        if let Some(ref ou) = ou_chain {
            ou.push_knot_cuts(start_d, cal_end_excl, cuts);
            if let Some(d) = ckd_day {
                cuts.push(d);
            }
            if let Some(d) = bp_drug_start {
                cuts.push(d);
            }
            if let Some(d) = met_start_day {
                cuts.push(d);
            }
            if let Some(d) = dm2_start_day {
                cuts.push(d);
            }
            if let Some(d) = t2dm_day {
                cuts.push(d);
            }
            if let Some(d) = htn_day {
                cuts.push(d);
            }
        }
    };
    let push_acuity_cuts = |cuts: &mut Vec<i32>| {
        for &a in &acuity_starts {
            cuts.push(a);
            cuts.push(a.saturating_add(ACUITY_DURATION_DAYS));
        }
    };
    let ami_unobs_mult = ami_unobs_extra_v3(u_unobs_4, spec).exp();
    let stroke_unobs_mult = stroke_unobs_extra_v3(u_unobs_4, spec).exp();
    let gi_unobs_mult = gi_bleed_unobs_extra_v3(u_unobs_4, spec).exp();
    // 4a. Acute Myocardial Infarction (age >= 25, elevated strictly after CAD/HTN/T2DM)
    let mut ami_cuts = Vec::with_capacity(8);
    if let Some(d) = cad_day {
        ami_cuts.push(d);
    }
    if let Some(d) = htn_day {
        ami_cuts.push(d);
    }
    if let Some(d) = t2dm_day {
        ami_cuts.push(d);
    }
    push_cvd_ou_cuts(age25_start, &mut ami_cuts);
    push_clinical_shock_cuts(spec, "cardiometabolic_renal", &mut ami_cuts);
    push_acuity_cuts(&mut ami_cuts);
    push_drug_effect_cuts(spec, &treatments, COND_AMI, &mut ami_cuts);
    let ami_day = sample_pw(
        rng,
        age25_start,
        cal_end_excl,
        cal_start,
        birth_day,
        25.0,
        &ami_cuts,
        |s, age| {
            ami_annual_rate(
                u,
                age,
                cad_day.is_some_and(|d| s >= d),
                htn_day.is_some_and(|d| s >= d),
                t2dm_day.is_some_and(|d| s >= d),
                spec,
            ) * cvd_lab_mult_at(s)
                * clinical_shock_multiplier(spec, "cardiometabolic_renal", s)
                * ami_unobs_mult
                * acuity_hazard_multiplier(
                    AcuityTarget::Ami,
                    is_in_acuity_window(&acuity_starts, s),
                )
                * drug_effect_hazard_mult(spec, &treatments, COND_AMI, s)
        },
    );
    if let Some(d) = ami_day {
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_AMI, d, false, EventSeverity::Inpatient, false);
        let bb_start = d + 2;
        if bb_start <= cal_end {
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: DRUG_METOPROLOL.0,
                ingredient_concept_id: DRUG_METOPROLOL.1,
                start_day: bb_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(1.0),
                true_log_hr: 0.0,
            });
        }
    }

    // 4b. Congestive Heart Failure (elevated strictly for t >= ami_day!)
    let mut chf_cuts: Vec<i32> = ami_day.into_iter().collect();
    push_acuity_cuts(&mut chf_cuts);
    push_drug_effect_cuts(spec, &treatments, COND_CHF, &mut chf_cuts);
    let chf_day = sample_pw(
        rng,
        adult_start,
        cal_end_excl,
        cal_start,
        birth_day,
        18.0,
        &chf_cuts,
        |s, age| {
            chf_annual_rate(u, age, ami_day.is_some_and(|ad| s >= ad), spec)
                * acuity_hazard_multiplier(
                    AcuityTarget::Chf,
                    is_in_acuity_window(&acuity_starts, s),
                )
                * drug_effect_hazard_mult(spec, &treatments, COND_CHF, s)
        },
    );
    if let Some(d) = chf_day {
        let chf_rec = if mean_rec_lag > 0.0 {
            let lag = (rec_rng.next_exponential() * mean_rec_lag)
                .round()
                .min(1_095.0) as i32;
            d.saturating_add(lag)
        } else {
            d
        };
        add_cond(&mut conditions, cal_end, birth_day, "cardiometabolic_renal", COND_CHF, d, true, EventSeverity::ChronicOutpatient, false);
        if let Some(last) = conditions.last_mut() {
            if last.concept_id == COND_CHF && last.onset_day == d {
                last.recognition_day = chf_rec;
            }
        }
        let fur_start = chf_rec + 5;
        if fur_start <= cal_end {
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("cardiometabolic_renal"),
                drug_concept_id: DRUG_FUROSEMIDE.0,
                ingredient_concept_id: DRUG_FUROSEMIDE.1,
                start_day: fur_start,
                stop_day: cal_end,
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: Some(1.0),
                true_log_hr: 0.0,
            });
        }
    }

    // 4c. Ischemic Stroke (age >= 25, elevated strictly after AFib/HTN, protected ONLY on active anticoag!)
    let cs = &spec.clinical.causal_scenario;
    let stroke_causal_active = cs.enabled && cs.pathway == "afib_stroke";
    let mut stroke_cuts = Vec::with_capacity(8);
    if let Some(d) = afib_day {
        stroke_cuts.push(d);
    }
    if let Some(d) = htn_day {
        stroke_cuts.push(d);
    }
    if let Some((s, e)) = anticoag_window {
        stroke_cuts.push(s);
        stroke_cuts.push(e);
        if stroke_causal_active {
            stroke_cuts.push(s.saturating_add(cs.changepoint_days));
        }
    }
    if let Some(sw) = anticoag_switch_day {
        stroke_cuts.push(sw);
        if stroke_causal_active {
            stroke_cuts.push(sw.saturating_add(cs.changepoint_days));
        }
    }
    if stroke_causal_active {
        if let Some(ud) = ulcer_day {
            stroke_cuts.push(ud);
        }
    }
    push_cvd_ou_cuts(age25_start, &mut stroke_cuts);
    push_clinical_shock_cuts(spec, "afib_stroke", &mut stroke_cuts);
    push_acuity_cuts(&mut stroke_cuts);
    push_drug_effect_cuts(spec, &treatments, COND_STROKE, &mut stroke_cuts);
    let stroke_day = sample_pw(
        rng,
        age25_start,
        cal_end_excl,
        cal_start,
        birth_day,
        25.0,
        &stroke_cuts,
        |s, age| {
            let ac_now = match anticoag_window {
                Some((ac_s, ac_e)) if s >= ac_s && s < ac_e => {
                    if anticoag_switch_day.is_some_and(|sw| s >= sw) {
                        AnticoagArm::Doac
                    } else {
                        anticoag_arm
                    }
                }
                _ => AnticoagArm::None,
            };
            let causal_mult = if stroke_causal_active && ac_now == AnticoagArm::Doac {
                let tx_start = match anticoag_switch_day {
                    Some(sw) if s >= sw => sw,
                    _ => anticoag_window.map_or(s, |(ac_s, _)| ac_s),
                };
                let elapsed = f64::from(s - tx_start).max(0.0);
                let age_tx =
                    ((i64::from(tx_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(18.0);
                let eff = effective_causal_log_hr(
                    spec,
                    "afib_stroke",
                    -0.10,
                    elapsed,
                    age_tx,
                    is_female,
                    u[0],
                    ulcer_day.is_some_and(|ud| s >= ud),
                );
                (eff - (-0.10)).exp()
            } else {
                1.0
            };
            stroke_annual_rate(
                u,
                age,
                u_unobs,
                afib_day.is_some_and(|d| s >= d),
                htn_day.is_some_and(|d| s >= d),
                ac_now,
                spec,
            ) * causal_mult
                * cvd_lab_mult_at(s)
                * clinical_shock_multiplier(spec, "afib_stroke", s)
                * stroke_unobs_mult
                * acuity_hazard_multiplier(
                    AcuityTarget::Stroke,
                    is_in_acuity_window(&acuity_starts, s),
                )
                * drug_effect_hazard_mult(spec, &treatments, COND_STROKE, s)
        },
    );
    if let Some(d) = stroke_day {
        add_cond(&mut conditions, cal_end, birth_day, "afib_stroke", COND_STROKE, d, false, EventSeverity::Inpatient, false);
    }

    // 4d. Gastrointestinal Hemorrhage (recurrent 45d gap, strictly active NSAID/PPI/Anticoag/Ulcer!)
    let gi_causal_active = cs.enabled && cs.pathway == "oa_nsaid_gibleed";
    let mut gi_cuts = Vec::with_capacity(8);
    if let Some(d) = ulcer_day {
        gi_cuts.push(d);
    }
    if let Some((s, e)) = anticoag_window {
        gi_cuts.push(s);
        gi_cuts.push(e);
    }
    if let Some((s, e)) = nsaid_window {
        gi_cuts.push(s);
        gi_cuts.push(e);
        if gi_causal_active {
            gi_cuts.push(s.saturating_add(cs.changepoint_days));
        }
    }
    if let Some((s, e)) = ppi_window {
        gi_cuts.push(s);
        gi_cuts.push(e);
    }
    push_clinical_shock_cuts(spec, "oa_nsaid_gibleed", &mut gi_cuts);
    push_acuity_cuts(&mut gi_cuts);
    push_drug_effect_cuts(spec, &treatments, COND_GIBLEED, &mut gi_cuts);
    let gi_pts = build_breakpoints(cal_start, cal_end_excl, cal_start, &gi_cuts);
    let mut gi_intervals = Vec::with_capacity(gi_pts.len());
    let base_cel_log_hr = gi_bleed_celecoxib_log_hr(spec);
    for win in gi_pts.windows(2) {
        let s = win[0];
        let e = win[1];
        let age = year_bin_age(s, cal_start, birth_day);
        let nsaid_now = match nsaid_window {
            Some((ns, ne)) if s >= ns && s < ne => nsaid_arm,
            _ => NsaidArm::None,
        };
        let on_ac_now = anticoag_window.is_some_and(|(as_, ae)| s >= as_ && s < ae);
        let on_ppi_now = ppi_window.is_some_and(|(ps, pe)| s >= ps && s < pe);
        let causal_mult = if gi_causal_active && nsaid_now == NsaidArm::Celecoxib {
            let tx_start = nsaid_window.map_or(s, |(ns, _)| ns);
            let elapsed = f64::from(s - tx_start).max(0.0);
            let age_tx =
                ((i64::from(tx_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(18.0);
            let eff = effective_causal_log_hr(
                spec,
                "oa_nsaid_gibleed",
                base_cel_log_hr,
                elapsed,
                age_tx,
                is_female,
                u[0],
                ulcer_day.is_some_and(|ud| s >= ud),
            );
            (eff - base_cel_log_hr).exp()
        } else {
            1.0
        };
        gi_intervals.push(HazardInterval {
            start_day: s,
            end_day: e,
            annual_rate: gi_bleed_annual_rate(
                u,
                age,
                u_unobs,
                ulcer_day.is_some_and(|ud| s >= ud),
                on_ac_now,
                on_ppi_now,
                nsaid_now,
                spec,
            ) * causal_mult
                * clinical_shock_multiplier(spec, "oa_nsaid_gibleed", s)
                * gi_unobs_mult
                * acuity_hazard_multiplier(
                    AcuityTarget::GiBleed,
                    is_in_acuity_window(&acuity_starts, s),
                )
                * drug_effect_hazard_mult(spec, &treatments, COND_GIBLEED, s),
        });
    }
    let gi_bleed_days =
        sample_piecewise_recurrent(rng, &gi_intervals, GI_BLEED_REFRACTORY_DAYS, 3);
    for &bleed_day in &gi_bleed_days {
        add_cond(&mut conditions, cal_end, birth_day, "oa_nsaid_gibleed", COND_GIBLEED, bleed_day, false, EventSeverity::Inpatient, false);
    }

    // 4e. Seasonal Influenza, COVID-19 waves -> Hawkes Pneumonia -> Sepsis
    let flu_rate = 0.045 * resp_mult * (0.30 * u[3]).exp();
    let mut acute_inf_days =
        sample_seasonal_recurrent(rng, cal_start, cal_end_excl, flu_rate, 0.65, 15.0, 120, 3);
    for &d in &acute_inf_days {
        add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_INFLUENZA, d, false, EventSeverity::AcuteOutpatient, false);
    }
    let covid_start = ymd_to_days(2020, 3, 1).max(cal_start);
    let mut covid_days = Vec::new();
    if covid_start < cal_end_excl {
        let covid_rate = 0.065 * resp_mult * (0.25 * u[3] + 0.15 * deprivation).exp();
        covid_days = sample_seasonal_recurrent(
            rng,
            covid_start,
            cal_end_excl,
            covid_rate,
            0.40,
            340.0,
            180,
            2,
        );
        for &d in &covid_days {
            add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_COVID19, d, false, EventSeverity::AcuteOutpatient, false);
            acute_inf_days.push(d);
        }
    }
    acute_inf_days.sort_unstable();
    let mut pneum_cuts: Vec<i32> = copd_day.into_iter().collect();
    push_clinical_shock_cuts(spec, "respiratory_infection", &mut pneum_cuts);
    push_acuity_cuts(&mut pneum_cuts);
    push_drug_effect_cuts(spec, &treatments, COND_PNEUMONIA, &mut pneum_cuts);
    let pneum_pts = build_breakpoints(cal_start, cal_end_excl, cal_start, &pneum_cuts);
    let mut pneum_base_intervals = Vec::with_capacity(pneum_pts.len());
    for win in pneum_pts.windows(2) {
        let s = win[0];
        let e = win[1];
        let age = year_bin_age(s, cal_start, birth_day);
        pneum_base_intervals.push(HazardInterval {
            start_day: s,
            end_day: e,
            annual_rate: pneumonia_base_daily_rate(
                u,
                age,
                copd_day.is_some_and(|cd| s >= cd),
                spec,
            ) * clinical_shock_multiplier(spec, "respiratory_infection", s)
                * acuity_hazard_multiplier(
                    AcuityTarget::Pneumonia,
                    is_in_acuity_window(&acuity_starts, s),
                )
                * drug_effect_hazard_mult(spec, &treatments, COND_PNEUMONIA, s),
        });
    }
    let pneum_days = sample_hawkes_events_piecewise(
        rng,
        cal_start,
        cal_end_excl,
        &pneum_base_intervals,
        &acute_inf_days,
        0.0,
        cal_start,
        copd_day,
        pneumonia_alpha_daily(u, age_at_start, false),
        pneumonia_alpha_daily(u, age_at_start, true),
        0.14,
        30,
        3,
    );
    let mut sepsis_days = Vec::new();
    for p_day in pneum_days {
        let age_p = ((i64::from(p_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR - 50.0) / 18.0;
        let sev = if rng.next_bernoulli(sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4])) {
            EventSeverity::Inpatient
        } else {
            EventSeverity::Emergency
        };
        add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_PNEUMONIA, p_day, false, sev, false);
        let is_amox = rng.next_bernoulli(0.55);
        let abx = if is_amox { DRUG_AMOXICILLIN } else { DRUG_AZITHROMYCIN };
        treatments.push(LatentTreatment {
            pathway: Cow::Borrowed("respiratory_infection"),
            drug_concept_id: abx.0,
            ingredient_concept_id: abx.1,
            start_day: p_day,
            stop_day: (p_day + 10).min(cal_end),
            stop_exclusive: false,
            days_supply: 10,
            true_propensity: Some(if is_amox { 0.55 } else { 0.45 }),
            true_log_hr: 0.0,
        });
        if sev == EventSeverity::Inpatient
            && rng.next_bernoulli(sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p))
        {
            let s_day = p_day + 1 + (rng.next_uniform_open01() * 4.0) as i32;
            if s_day <= cal_end {
                add_cond(&mut conditions, cal_end, birth_day, "respiratory_infection", COND_SEPSIS, s_day, false, EventSeverity::CriticalIcu, false);
                sepsis_days.push(s_day);
            }
        }
    }

    // 4f. Data-Driven Exact-Null Negative Control Outcomes (HR == 1.00 wrt every drug)
    rebind_bio(rng, FeatureTag::BioNegativeControls);
    let nc_pts = build_breakpoints(cal_start, cal_end_excl, cal_start, &[]);
    for (idx, &nc_concept) in nc_pool.iter().enumerate() {
        let mut nc_intervals = Vec::with_capacity(nc_pts.len());
        for win in nc_pts.windows(2) {
            let s = win[0];
            let e = win[1];
            let age = year_bin_age(s, cal_start, birth_day);
            nc_intervals.push(HazardInterval {
                start_day: s,
                end_day: e,
                annual_rate: negative_control_annual_rate_v3(
                    idx,
                    age,
                    care_seeking,
                    u,
                    u_unobs_4,
                    spec,
                ),
            });
        }
        if let Some(d) = sample_piecewise_exp(rng, &nc_intervals) {
            add_cond(&mut conditions, cal_end, birth_day, "negative_control", nc_concept, d, false, EventSeverity::AcuteOutpatient, true);
        }
    }

    // 4g. Background Condition Cloud (orthogonal-domain K=32 clusters or Zipf fallback when cluster_str == 0) & Background Drugs
    let cluster_str = spec.clinical.background_cluster_strength.unwrap_or(1.0);
    if bg_cloud_size > 0 && cal_end_excl > cal_start && cluster_str > 1e-12 {
        rebind_bio(rng, FeatureTag::BioSyndromeClusters);
        const K_CLUSTERS: usize = 32;
        let mut z_dom = [0.0_f64; K_CLUSTERS];
        let orth_sd = (1.0 - 0.04_f64).sqrt();
        for (k, zk) in z_dom.iter_mut().enumerate() {
            let eps_k = rng.next_standard_normal();
            if k < 24 {
                // 75% strictly orthogonal clinical-domain factors (zero frailty leakage!)
                *zk = eps_k;
            } else {
                // 25% mildly coupled to u[0..5] (|lambda| = 0.20, keeping R^2_{u|bg} <= 0.15)
                let u_slot = (k - 24) % 5;
                let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
                *zk = 0.20 * sign * u[u_slot] + orth_sd * eps_k;
            }
        }
        let mut comp_drug_count = 0_usize;
        let disp = 1.40 * cluster_str;
        let core_p = (0.62 * cluster_str).clamp(0.15, 0.75);
        let base_k_rate = 0.011;
        let mut cl_intervals = Vec::with_capacity(nc_pts.len());
        for (k, &zk) in z_dom.iter().enumerate() {
            cl_intervals.clear();
            for win in nc_pts.windows(2) {
                let s = win[0];
                let e = win[1];
                let a = (year_bin_age(s, cal_start, birth_day) - 50.0) / 18.0;
                cl_intervals.push(HazardInterval {
                    start_day: s,
                    end_day: e,
                    annual_rate: base_k_rate
                        * (disp * zk + 0.12 * a + 0.18 * care_seeking).exp(),
                });
            }
            let ep_days = sample_piecewise_recurrent(rng, &cl_intervals, 60, 2);
            if ep_days.is_empty() {
                continue;
            }
            let tier1_slots = if vocab.is_external() {
                let all_slots = vocab.cluster_slots(k);
                let cap = all_slots.partition_point(|&s| s < bg_cloud_size);
                if cap > 0 {
                    &all_slots[..cap]
                } else {
                    all_slots
                }
            } else {
                &[]
            };
            let avail_n = if vocab.is_external() {
                tier1_slots.len()
            } else if bg_cloud_size > k {
                ((bg_cloud_size - 1 - k) / K_CLUSTERS) + 1
            } else {
                0
            };
            if avail_n == 0 {
                continue;
            }
            let resolve_pos = |pos: usize| -> Option<usize> {
                if vocab.is_external() {
                    tier1_slots.get(pos).copied()
                } else {
                    let s_idx = k + pos * K_CLUSTERS;
                    if s_idx >= bg_cloud_size || (1100..=1199).contains(&s_idx) {
                        None
                    } else {
                        Some(s_idx)
                    }
                }
            };
            for ev_day in ep_days {
                let core_n = avail_n.min(4);
                let mut picked = [usize::MAX; 5];
                let mut n_picked = 0_usize;
                for pos in 0..core_n {
                    let p_emit = if pos == 0 { 0.88 } else { core_p };
                    if !rng.next_bernoulli(p_emit) {
                        continue;
                    }
                    let Some(slot) = resolve_pos(pos) else {
                        continue;
                    };
                    if picked[..n_picked].contains(&slot) {
                        continue;
                    }
                    let bg_cid = BG_COND_BASE_ID + slot as i32;
                    let resolved_cid = vocab.background_concept_id(slot).unwrap_or(bg_cid);
                    if nc_pool_set.contains(&resolved_cid)
                        || vocab.is_pathway_or_descendant(resolved_cid)
                        || has_non_core_safety_effect(spec, resolved_cid)
                    {
                        continue;
                    }
                    picked[n_picked] = slot;
                    n_picked += 1;
                    add_cond(
                        &mut conditions,
                        cal_end,
                        birth_day,
                        "background_cloud",
                        bg_cid,
                        ev_day,
                        false,
                        EventSeverity::AcuteOutpatient,
                        false,
                    );
                }
                if avail_n > core_n && rng.next_bernoulli(0.55) {
                    let tail_n = (avail_n - core_n).min(28);
                    let pos = core_n + sample_zipf_index(rng, tail_n);
                    if let Some(slot) = resolve_pos(pos) {
                        if !picked[..n_picked].contains(&slot) {
                            let bg_cid = BG_COND_BASE_ID + slot as i32;
                            let resolved_cid =
                                vocab.background_concept_id(slot).unwrap_or(bg_cid);
                            if !nc_pool_set.contains(&resolved_cid)
                                && !vocab.is_pathway_or_descendant(resolved_cid)
                                && !has_non_core_safety_effect(spec, resolved_cid)
                            {
                                n_picked += 1;
                                add_cond(
                                    &mut conditions,
                                    cal_end,
                                    birth_day,
                                    "background_cloud",
                                    bg_cid,
                                    ev_day,
                                    false,
                                    EventSeverity::AcuteOutpatient,
                                    false,
                                );
                            }
                        }
                    }
                }
                if n_picked > 0 && comp_drug_count < 4 && rng.next_bernoulli(0.45) {
                    let cdrug = cluster_companion_drug(k, is_female);
                    let dur = 14 + (rng.next_u64() % 17) as i32; // 14..=30 days intermittent
                    treatments.push(LatentTreatment {
                        pathway: Cow::Borrowed("background_drug"),
                        drug_concept_id: cdrug.0,
                        ingredient_concept_id: cdrug.1,
                        start_day: ev_day,
                        stop_day: ev_day.saturating_add(dur).min(cal_end),
                        stop_exclusive: false,
                        days_supply: dur,
                        true_propensity: None,
                        true_log_hr: 0.0,
                    });
                    comp_drug_count += 1;
                }
            }
        }
    } else {
        rebind_bio(rng, FeatureTag::BioBackground);
        if bg_cloud_size > 0 && cal_end_excl > cal_start {
            let mut bg_intervals = Vec::with_capacity(nc_pts.len());
            for win in nc_pts.windows(2) {
                let s = win[0];
                let e = win[1];
                let a = (year_bin_age(s, cal_start, birth_day) - 50.0) / 18.0;
                bg_intervals.push(HazardInterval {
                    start_day: s,
                    end_day: e,
                    annual_rate: 0.45 * (0.20 * a + 0.30 * care_seeking + 0.20 * u[4]).exp(),
                });
            }
            for ev_day in sample_piecewise_recurrent(rng, &bg_intervals, 14, 10) {
                let idx = sample_zipf_index(rng, bg_cloud_size);
                let bg_cid = BG_COND_BASE_ID + idx as i32;
                let resolved_cid = vocab.background_concept_id(idx).unwrap_or(bg_cid);
                if nc_pool_set.contains(&resolved_cid)
                    || vocab.is_pathway_or_descendant(resolved_cid)
                    || has_non_core_safety_effect(spec, resolved_cid)
                {
                    continue;
                }
                // In Tier-0, never collide background draws with mimic slots 1190..=1193
                if !vocab.is_external() && (1190..=1193).contains(&idx) {
                    continue;
                }
                add_cond(
                    &mut conditions,
                    cal_end,
                    birth_day,
                    "background_cloud",
                    bg_cid,
                    ev_day,
                    false,
                    EventSeverity::AcuteOutpatient,
                    false,
                );
            }
        }
    }

    rebind_bio(rng, FeatureTag::BioBackgroundDrugs);
    let bg_scale = (0.20 * age_std_start + 0.25 * care_seeking).exp();
    for (idx, &bg_drug) in BACKGROUND_DRUGS.iter().enumerate() {
        let rate = (0.025 / ((idx as f64) + 1.2)) * bg_scale;
        if let Some(d) = sample_piecewise_exp(
            rng,
            &[HazardInterval {
                start_day: cal_start,
                end_day: cal_end_excl,
                annual_rate: rate,
            }],
        ) {
            let dur = (30.0 + rng.next_exponential() * 120.0).min(730.0) as i32;
            treatments.push(LatentTreatment {
                pathway: Cow::Borrowed("background"),
                drug_concept_id: bg_drug.0,
                ingredient_concept_id: bg_drug.1,
                start_day: d,
                stop_day: (d + dur).min(cal_end),
                stop_exclusive: false,
                days_supply: 30,
                true_propensity: None,
                true_log_hr: 0.0,
            });
        }
    }

    // 4h. Optional Strictly Forward-in-Time SCCS Module (dedicated `FeatureTag::BioSccs`)
    let mut sccs_death_mods: Vec<DeathModifier> = Vec::new();
    if spec.clinical.sccs.enabled {
        let mut sccs_rng = Pcg64::for_person_feature(
            spec.seed,
            person_id as u64,
            StreamDomain::Biology,
            FeatureTag::BioSccs,
        );
        let sccs_out = simulate_sccs_for_person(
            &spec.clinical.sccs,
            cal_start,
            cal_end,
            birth_day,
            u,
            care_seeking,
            &mut sccs_rng,
        );
        treatments.extend(sccs_out.exposures);
        conditions.extend(sccs_out.outcomes);
        sccs_death_mods = sccs_out.death_mods;
    }

    // 4i. Optional Declarative Custom TCO Pathways (isolated per-TCO `FeatureTag::BioCustomTco`)
    if !spec.clinical.custom_tcos.is_empty() {
        let adult_cal_start = cal_start.max(age_gate_day(birth_day, 18.0));
        for (tco_idx, tco) in spec.clinical.custom_tcos.iter().enumerate() {
            let tco_seed = spec.seed ^ (tco_idx as u64).wrapping_mul(0x517C_C1B7_2722_0A95);
            let mut tco_rng = Pcg64::for_person_feature(
                tco_seed,
                person_id as u64,
                StreamDomain::Biology,
                FeatureTag::BioCustomTco,
            );
            let mut tco_target_win: Option<(i32, i32, f64)> = None;
            if adult_cal_start < cal_end_excl && tco.initiation_annual_rate > 0.0 {
                if let Some(init_day) = sample_piecewise_exp(
                    &mut tco_rng,
                    &[HazardInterval {
                        start_day: adult_cal_start,
                        end_day: cal_end_excl,
                        annual_rate: tco.initiation_annual_rate,
                    }],
                ) {
                    let age_init = ((i64::from(init_day) - i64::from(birth_day)) as f64
                        / DAYS_PER_YEAR)
                        .max(18.0);
                    let age_std_init = (age_init - 50.0) / 18.0;
                    let p_target = sigmoid(
                        tco.propensity_intercept
                            + tco.propensity_age_coef * age_std_init
                            + tco.propensity_u1_coef * u[0]
                            + tco.propensity_u_unobs_coef * u_unobs,
                    );
                    let is_target = tco_rng.next_bernoulli(p_target);
                    let stop_excl = if tco.treatment_stop_annual_rate > 0.0 {
                        sample_piecewise_exp(
                            &mut tco_rng,
                            &[HazardInterval {
                                start_day: init_day.saturating_add(1),
                                end_day: cal_end_excl,
                                annual_rate: tco.treatment_stop_annual_rate,
                            }],
                        )
                        .unwrap_or(cal_end_excl)
                        .max(init_day.saturating_add(1))
                    } else {
                        cal_end_excl
                    };
                    let stop_day = stop_excl.min(cal_end).max(init_day);
                    let (drug_cid, ing_cid) = if is_target {
                        (tco.target_drug_concept_id, tco.target_ingredient_concept_id)
                    } else {
                        (
                            tco.comparator_drug_concept_id,
                            tco.comparator_ingredient_concept_id,
                        )
                    };
                    let tco_pw: Cow<'static, str> = Cow::Owned(format!("custom_tco:{}", tco.name));
                    treatments.push(LatentTreatment {
                        pathway: tco_pw,
                        drug_concept_id: drug_cid,
                        ingredient_concept_id: ing_cid,
                        start_day: init_day,
                        stop_day,
                        stop_exclusive: false,
                        days_supply: 30,
                        true_propensity: Some(if is_target {
                            p_target
                        } else {
                            1.0 - p_target
                        }),
                        true_log_hr: if is_target { tco.true_log_hr } else { 0.0 },
                    });
                    if is_target {
                        tco_target_win = Some((init_day, stop_excl, age_init));
                    }
                }
            }
            if adult_cal_start < cal_end_excl && tco.baseline_outcome_annual_rate > 0.0 {
                let mut tco_cuts = Vec::with_capacity(3);
                if let Some((ts, te, _)) = tco_target_win {
                    tco_cuts.push(ts);
                    tco_cuts.push(te);
                    tco_cuts.push(ts.saturating_add(tco.changepoint_days));
                }
                if let Some(out_day) = sample_pw(
                    &mut tco_rng,
                    adult_cal_start,
                    cal_end_excl,
                    cal_start,
                    birth_day,
                    18.0,
                    &tco_cuts,
                    |s, age| {
                        let age_std = (age - 50.0) / 18.0;
                        let base_eta = tco.outcome_age_coef * age_std
                            + tco.outcome_u1_coef * u[0]
                            + tco.outcome_u_unobs_coef * u_unobs;
                        let tx_eff = match tco_target_win {
                            Some((ts, te, age_tx)) if s >= ts && s < te => {
                                custom_tco_effective_log_hr(
                                    tco,
                                    f64::from(s - ts),
                                    age_tx,
                                    is_female,
                                )
                            }
                            _ => 0.0,
                        };
                        tco.baseline_outcome_annual_rate * (base_eta + tx_eff).exp()
                    },
                ) {
                    add_cond(
                        &mut conditions,
                        cal_end,
                        birth_day,
                        format!("custom_tco:{}", tco.name),
                        tco.outcome_concept_id,
                        out_day,
                        false,
                        EventSeverity::Inpatient,
                        false,
                    );
                }
            }
        }
    }

    // 4j. Optional Declarative Non-Core Safety Effects (explicit Layer-1 baseline hazard
    // multiplied by exact active-exposure `exp(log_hr)` on `[tx.start_day + 1, tx_end_excl)`,
    // supporting both harmful and protective HRs and exact Oracle calibration).
    if !spec.clinical.effects.is_empty() && cal_end_excl > adult_start {
        let mut safety_cids: Vec<i32> = Vec::new();
        for eff in &spec.clinical.effects {
            if !is_core_effect_outcome(eff.outcome_concept_id)
                && !safety_cids.contains(&eff.outcome_concept_id)
            {
                safety_cids.push(eff.outcome_concept_id);
            }
        }
        for out_cid in safety_cids {
            let base_rate = safety_effect_base_rate(spec, out_cid);
            let mut eff_cuts = Vec::new();
            push_drug_effect_cuts(spec, &treatments, out_cid, &mut eff_cuts);
            let mut eff_rng = Pcg64::for_person_feature(
                spec.seed ^ ((out_cid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                person_id as u64,
                StreamDomain::Biology,
                FeatureTag::BioDrugEffects,
            );
            if let Some(ev_day) = sample_pw(
                &mut eff_rng,
                adult_start,
                cal_end_excl,
                cal_start,
                birth_day,
                18.0,
                &eff_cuts,
                |s, age| {
                    safety_effect_baseline_annual_rate(base_rate, age, care_seeking, u[4])
                        * drug_effect_hazard_mult(spec, &treatments, out_cid, s)
                },
            ) {
                add_cond(
                    &mut conditions,
                    cal_end,
                    birth_day,
                    "drug_effect",
                    out_cid,
                    ev_day,
                    false,
                    EventSeverity::AcuteOutpatient,
                    false,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // Stage 5: Competing Piecewise-Gompertz Mortality over `[cal_start + 1, cal_end_excl)`
    // (Everyone is alive at baseline `cal_start`; death occurs strictly in `[cal_start + 1, cal_end]`)
    // -----------------------------------------------------------------------
    rebind_bio(rng, FeatureTag::BioMortality);
    let base_death_eta = death_linear_predictor(u, u_unobs, spec);
    let mut death_mods = Vec::with_capacity(10);
    if let Some(d) = chf_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_CHF,
        });
    }
    if let Some(d) = malig_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_MALIG,
        });
    }
    if let Some(d) = dem_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_DEMENTIA,
        });
    }
    if let Some(d) = ckd_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_CKD,
        });
    }
    if let Some(d) = ami_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: d.saturating_add(DEATH_SPIKE_AMI_DAYS).min(cal_end_excl),
            log_hr: DEATH_SPIKE_AMI,
        });
    }
    if let Some(d) = stroke_day {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: d.saturating_add(DEATH_SPIKE_STROKE_DAYS).min(cal_end_excl),
            log_hr: DEATH_SPIKE_STROKE,
        });
    }
    for &d in &sepsis_days {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: d.saturating_add(DEATH_SPIKE_SEPSIS_DAYS).min(cal_end_excl),
            log_hr: DEATH_SPIKE_SEPSIS,
        });
    }
    for &d in &covid_days {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: d.saturating_add(DEATH_SPIKE_COVID_DAYS).min(cal_end_excl),
            log_hr: DEATH_SPIKE_COVID,
        });
    }
    for &d in &gi_bleed_days {
        death_mods.push(DeathModifier {
            start_day: d,
            end_day: d.saturating_add(DEATH_SPIKE_GIBLEED_DAYS).min(cal_end_excl),
            log_hr: DEATH_SPIKE_GIBLEED,
        });
    }
    death_mods.extend(sccs_death_mods);
    for eff in &spec.clinical.effects {
        if eff.outcome_concept_id != 0 || eff.log_hr.abs() <= 1e-12 {
            continue;
        }
        let mut spans: Vec<(i32, i32)> = Vec::new();
        for tx in &treatments {
            if tx.ingredient_concept_id == eff.ingredient_concept_id {
                let s = tx.start_day.saturating_add(1).max(cal_start.saturating_add(1));
                let e = if tx.stop_exclusive {
                    tx.stop_day
                } else {
                    tx.stop_day.saturating_add(1)
                }
                .min(cal_end_excl);
                if e > s {
                    spans.push((s, e));
                }
            }
        }
        spans.sort_unstable();
        let mut merged: Vec<(i32, i32)> = Vec::with_capacity(spans.len());
        for (s, e) in spans {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        for (s, e) in merged {
            death_mods.push(DeathModifier {
                start_day: s,
                end_day: e,
                log_hr: eff.log_hr,
            });
        }
    }
    if let Some(ref ou) = ou_chain {
        let mut mort_cuts = Vec::with_capacity(48);
        if let Some(d) = ckd_day {
            mort_cuts.push(d);
        }
        let m_start = cal_start.saturating_add(1);
        ou.push_knot_cuts(m_start, cal_end_excl, &mut mort_cuts);
        let pts = build_breakpoints(m_start, cal_end_excl, cal_start, &mort_cuts);
        for win in pts.windows(2) {
            let s = win[0];
            let e = win[1];
            let (_, egfr) = ou.scr_and_egfr_at(
                s, birth_day, is_female, u, ckd_day, true, spec.seed, person_id,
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

    let true_death_day = sample_piecewise_gompertz(
        rng,
        cal_start.saturating_add(1),
        cal_end_excl,
        birth_day,
        base_death_eta,
        &death_mods,
    );

    // -----------------------------------------------------------------------
    // Stage 6: Exact Competing-Risk Censoring at `true_death_day`
    // -----------------------------------------------------------------------
    let mut terminal_inpatient = false;
    if let Some(dd) = true_death_day {
        conditions.retain(|c| c.onset_day <= dd);
        treatments.retain(|t| t.start_day <= dd);
        acuity_starts.retain(|&d| d <= dd);
        for t in &mut treatments {
            t.stop_day = t.stop_day.min(dd);
        }
        terminal_inpatient = conditions.iter().any(|c| {
            matches!(
                c.severity,
                EventSeverity::Inpatient | EventSeverity::CriticalIcu
            ) && dd >= c.onset_day
                && dd - c.onset_day <= 30
        });
    }

    conditions.sort_by_key(|c| (c.onset_day, c.concept_id));
    treatments.sort_by_key(|t| (t.start_day, t.drug_concept_id));

    LatentPerson {
        person_id,
        gender_concept_id,
        race_concept_id,
        ethnicity_concept_id,
        birth_day,
        true_death_day,
        terminal_inpatient,
        u,
        u_unobs,
        u_unobs_extra,
        deprivation,
        care_seeking,
        adherence_pdc,
        location_id,
        care_site_id: care_site_idx,
        provider_id,
        provider_iv: provider_iv_nsaid,
        provider_iv_anticoag,
        provider_iv_dm,
        conditions,
        treatments,
        acuity_starts,
        ou_chain,
    }
}
