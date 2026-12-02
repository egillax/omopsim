//! Layer 1: Unified general-population latent biology & clinical pathways.
//!
//! Generates continuous-time demographics, 5-factor Gaussian copula multimorbidity,
//! explicit unmeasured confounder `U_unobs`, continuous-time disease onsets, acute
//! events, guideline + channeled treatment assignments with provider IV and adherence,
//! exact-null negative controls, and competing all-cause mortality.

use crate::calendar::ymd_to_days;
use crate::hazards::{
    ami_annual_rate, death_linear_predictor, gi_bleed_annual_rate, gi_bleed_celecoxib_log_hr,
    negative_control_annual_rate, pathway_override, sample_gompertz_death_day, sample_hawkes_events,
    stroke_annual_rate, stroke_anticoag_log_hr, AnticoagArm, NsaidArm,
};
use crate::rng::Pcg64;
use crate::spec::SimulationSpec;

pub const BG_COND_BASE_ID: i32 = 2_000_001_000;
pub const BG_COND_MAX_COUNT: usize = 1_200;

pub const DAYS_PER_YEAR: f64 = 365.25;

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

// Standard OMOP Condition concept IDs (matching Tier-0 vocab & RiskScore contracts)
pub const COND_HTN: i32 = 320128;
pub const COND_T2DM: i32 = 201826;
pub const COND_DIAB_NEPHRO: i32 = 200687;
pub const COND_DIAB_RETINO: i32 = 443732;
pub const COND_DIAB_NEURO: i32 = 443730;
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

// 25 exact-null negative-control conditions (HR == 1.00 wrt every drug)
pub const NEGATIVE_CONTROL_CONDITIONS: [i32; 25] = [
    139099, 133834, 374375, 28060, 81151, 377889, 140214, 257012, 134736, 380094, 194133, 260139,
    40481087, 137829, 140673, 434613, 318800, 75860, 378253, 436676, 81902, 373478, 380731,
    135333, 138384,
];

// Standard RxNorm (clinical_drug_id, ingredient_id) pairs
pub const DRUG_CELECOXIB: (i32, i32) = (1118088, 1118084);
pub const DRUG_DICLOFENAC: (i32, i32) = (1124310, 1124300);
pub const DRUG_NAPROXEN: (i32, i32) = (1115171, 1115008);
pub const DRUG_IBUPROFEN: (i32, i32) = (19019073, 1177480);
pub const DRUG_OMEPRAZOLE: (i32, i32) = (19095309, 923645);
pub const DRUG_METFORMIN: (i32, i32) = (1503328, 1503297);
pub const DRUG_GLIPIZIDE: (i32, i32) = (1560174, 1560171);
pub const DRUG_EMPAGLIFLOZIN: (i32, i32) = (45774754, 45774751);
pub const DRUG_ATORVASTATIN: (i32, i32) = (1545999, 1545958);
pub const DRUG_LISINOPRIL: (i32, i32) = (1308221, 1308216);
pub const DRUG_AMLODIPINE: (i32, i32) = (1332419, 1332418);
pub const DRUG_METOPROLOL: (i32, i32) = (1307188, 1307046);
pub const DRUG_FUROSEMIDE: (i32, i32) = (956908, 956874);
pub const DRUG_WARFARIN: (i32, i32) = (1310156, 1310149);
pub const DRUG_APIXABAN: (i32, i32) = (43013026, 43013024);
pub const DRUG_RIVAROXABAN: (i32, i32) = (40241335, 40241331);
pub const DRUG_ASPIRIN: (i32, i32) = (1112808, 1112807);
pub const DRUG_SERTRALINE: (i32, i32) = (739140, 739138);
pub const DRUG_FLUOXETINE: (i32, i32) = (755697, 755695);
pub const DRUG_CITALOPRAM: (i32, i32) = (797619, 797617);
pub const DRUG_VENLAFAXINE: (i32, i32) = (743671, 743670);
pub const DRUG_ALBUTEROL: (i32, i32) = (1154345, 1154343);
pub const DRUG_TIOTROPIUM: (i32, i32) = (1135712, 1135710);
pub const DRUG_PREDNISONE: (i32, i32) = (1551170, 1551099);
pub const DRUG_AMOXICILLIN: (i32, i32) = (1713671, 1713332);
pub const DRUG_AZITHROMYCIN: (i32, i32) = (1734108, 1734104);
pub const DRUG_DONEPEZIL: (i32, i32) = (715999, 715997);
pub const DRUG_MEMANTINE: (i32, i32) = (701324, 701322);

pub const BACKGROUND_DRUGS: [(i32, i32); 6] = [
    (1127433, 1125315), // acetaminophen
    (1501710, 1501700), // levothyroxine
    (797401, 797399),   // gabapentin
    (974167, 974166),   // hydrochlorothiazide
    (1367502, 1367500), // losartan
    (948080, 948078),   // pantoprazole
];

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
    pub pathway: &'static str,
    pub concept_id: i32,
    pub onset_day: i32,
    pub is_chronic: bool,
    pub severity: EventSeverity,
    pub is_negative_control: bool,
}

/// Latent medication initiation & persistence episode from Layer 1.
#[derive(Clone, Debug)]
pub struct LatentTreatment {
    pub pathway: &'static str,
    pub drug_concept_id: i32,
    pub ingredient_concept_id: i32,
    pub start_day: i32,
    pub stop_day: i32,
    pub days_supply: i32,
    pub true_propensity: f64,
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
    pub deprivation: f64,
    pub care_seeking: f64,
    pub adherence_pdc: f64,
    pub location_id: i64,
    pub care_site_id: i64,
    pub provider_id: i64,
    pub provider_iv: f64,
    pub conditions: Vec<LatentCondition>,
    pub treatments: Vec<LatentTreatment>,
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

#[inline]
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Sample a continuous-time constant-hazard event within `[start_day, end_day]`.
#[inline]
fn sample_exp_event(
    rng: &mut Pcg64,
    annual_rate: f64,
    start_day: i32,
    end_day: i32,
) -> Option<i32> {
    if annual_rate <= 0.0 || end_day <= start_day {
        return None;
    }
    let dt_years = rng.next_exponential() / annual_rate;
    let dt_days = (dt_years * DAYS_PER_YEAR) as i64;
    let candidate = i64::from(start_day) + dt_days;
    if candidate <= i64::from(end_day) {
        Some(candidate as i32)
    } else {
        None
    }
}

/// Sample recurrent Poisson events within `[start_day, end_day]` (capped for bounded memory).
fn sample_recurrent_events(
    rng: &mut Pcg64,
    annual_rate: f64,
    start_day: i32,
    end_day: i32,
    min_gap_days: i32,
    max_events: usize,
) -> Vec<i32> {
    let mut out = Vec::new();
    if annual_rate <= 0.0 || end_day <= start_day {
        return out;
    }
    let mut cur = start_day;
    while out.len() < max_events && cur < end_day {
        let dt_days = (rng.next_exponential() / annual_rate * DAYS_PER_YEAR).max(1.0) as i64;
        let next = i64::from(cur) + dt_days;
        if next > i64::from(end_day) {
            break;
        }
        let d = next as i32;
        out.push(d);
        cur = d.saturating_add(min_gap_days);
    }
    out
}

/// Sample baseline age in years at `calendar_start` from the configured age pyramid.
fn sample_baseline_age(rng: &mut Pcg64, age_dist: &str, shift_years: f64) -> f64 {
    let u = rng.next_uniform_open01();
    let base = match age_dist {
        "elderly_medicare" => 65.0 + 27.0 * u.powf(0.85),
        "all_ages" => {
            if u < 0.20 {
                1.0 + 17.0 * (u / 0.20)
            } else if u < 0.78 {
                18.0 + 47.0 * ((u - 0.20) / 0.58)
            } else {
                65.0 + 27.0 * ((u - 0.78) / 0.22).powf(0.9)
            }
        }
        // "general_adult" | "us_adult" | "eu_gp"
        _ => {
            if u < 0.30 {
                18.0 + 20.0 * (u / 0.30)
            } else if u < 0.72 {
                38.0 + 25.0 * ((u - 0.30) / 0.42)
            } else {
                63.0 + 27.0 * ((u - 0.72) / 0.28).powf(0.9)
            }
        }
    };
    (base + shift_years).clamp(1.0, 96.0)
}

/// Draw a Zipf-distributed index in `0..n` with exponent `alpha = 1.15` and offset `q = 2.5`.
///
/// Exact inverse-CDF via closed-form Hurwitz-Pareto approximation (O(1), zero heap alloc).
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

/// Simulate Layer-1 latent biology for a single person `person_id`.
pub fn simulate_latent_person(
    person_id: i64,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    rng: &mut Pcg64,
) -> LatentPerson {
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
    // Recompute exact age_at_start from integer birth_day so oracle.rs matches bit-for-bit
    let age_at_start = (cal_start - birth_day) as f64 / DAYS_PER_YEAR;
    let age_std = (age_at_start - 50.0) / 18.0;
    let female_f = if is_female { 1.0 } else { 0.0 };

    let deprivation = rng.next_standard_normal() * spec.population.deprivation_std;
    let u_unobs = rng.next_standard_normal();

    // 5-factor correlated Gaussian copula conditioned on age, sex, and deprivation
    let eps = [
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
        rng.next_standard_normal(),
    ];
    let mu = [
        0.55 * age_std + 0.18 * deprivation - 0.12 * female_f,
        0.60 * age_std + 0.12 * deprivation,
        -0.08 * age_std + 0.25 * female_f + 0.22 * deprivation,
        0.22 * age_std + 0.20 * deprivation,
        0.65 * age_std + 0.15 * deprivation,
    ];
    let mut u = [0.0; 5];
    for i in 0..5 {
        let mut s = mu[i];
        for (j, &e) in eps.iter().enumerate().take(i + 1) {
            s += COPULA_CHOLESKY[i][j] * e;
        }
        u[i] = s;
    }

    let care_seeking = 0.25 * u[2] + 0.20 * u[4] + 0.15 * female_f + 0.90 * rng.next_standard_normal();
    let adherence_pdc = sigmoid(1.1 - 0.25 * deprivation - 0.20 * u[2] + 0.65 * rng.next_standard_normal())
        .clamp(0.25, 0.98);

    // Deterministic care-site / provider / location assignment (50 locations, 20 sites, 200 providers)
    let care_site_idx = ((rng.next_u64() % 20) + 1) as i64;
    let location_id = ((care_site_idx - 1) * 2 + (rng.next_u64() % 2) as i64) + 1;
    let provider_id = (care_site_idx - 1) * 10 + (rng.next_u64() % 10) as i64 + 1;
    // Provider-preference IV depends deterministically on provider_id
    let provider_iv = (((provider_id * 2654435761_i64) % 1000) as f64 / 500.0 - 1.0) * 0.55;

    // Competing all-cause mortality (shared single-source-of-truth Gompertz kernel)
    let death_eta = death_linear_predictor(u, u_unobs, spec);
    let true_death_day = sample_gompertz_death_day(rng, age_at_start, death_eta, cal_start, cal_end);
    let bio_end = true_death_day.unwrap_or(cal_end).min(cal_end);
    let lookback_start = (cal_start - 1_825).max(birth_day + 365);

    let mut conditions = Vec::with_capacity(16);
    let mut treatments = Vec::with_capacity(8);
    let mut terminal_inpatient = false;

    let mut add_cond = |pathway: &'static str,
                        concept_id: i32,
                        onset_day: i32,
                        is_chronic: bool,
                        severity: EventSeverity,
                        is_negative_control: bool| {
        if onset_day <= bio_end && onset_day >= birth_day {
            conditions.push(LatentCondition {
                pathway,
                concept_id,
                onset_day,
                is_chronic,
                severity,
                is_negative_control,
            });
        }
    };

    // -----------------------------------------------------------------------
    // Pathway 1: Cardiometabolic & Renal
    // -----------------------------------------------------------------------
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let htn_rate = 0.045 * cm_mult * (0.65 * u[0] + 0.15 * u[1]).exp();
    let htn_day = sample_exp_event(rng, htn_rate, lookback_start, bio_end);
    if let Some(d) = htn_day {
        add_cond("cardiometabolic_renal", COND_HTN, d, true, EventSeverity::ChronicOutpatient, false);
        let drug = if rng.next_bernoulli(0.62) { DRUG_LISINOPRIL } else { DRUG_AMLODIPINE };
        treatments.push(LatentTreatment {
            pathway: "cardiometabolic_renal",
            drug_concept_id: drug.0,
            ingredient_concept_id: drug.1,
            start_day: (d + 7).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.62,
            true_log_hr: -0.22,
        });
    }

    let lipid_rate = 0.038 * cm_mult * (0.60 * u[0]).exp();
    let lipid_day = sample_exp_event(rng, lipid_rate, lookback_start, bio_end);
    if let Some(d) = lipid_day {
        add_cond("cardiometabolic_renal", COND_HYPERLIPID, d, true, EventSeverity::ChronicOutpatient, false);
        if rng.next_bernoulli(0.70) {
            treatments.push(LatentTreatment {
                pathway: "cardiometabolic_renal",
                drug_concept_id: DRUG_ATORVASTATIN.0,
                ingredient_concept_id: DRUG_ATORVASTATIN.1,
                start_day: (d + 14).min(bio_end),
                stop_day: bio_end,
                days_supply: 30,
                true_propensity: 0.70,
                true_log_hr: -0.25,
            });
        }
    }

    let t2dm_rate = 0.024 * cm_mult * (0.80 * u[0] + 0.15 * u[1]).exp();
    let t2dm_day = sample_exp_event(rng, t2dm_rate, lookback_start, bio_end);
    if let Some(d) = t2dm_day {
        add_cond("cardiometabolic_renal", COND_T2DM, d, true, EventSeverity::ChronicOutpatient, false);
        // Metformin first-line + second-line SGLT2i / SU
        treatments.push(LatentTreatment {
            pathway: "cardiometabolic_renal",
            drug_concept_id: DRUG_METFORMIN.0,
            ingredient_concept_id: DRUG_METFORMIN.1,
            start_day: (d + 7).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.85,
            true_log_hr: -0.18,
        });
        if rng.next_bernoulli(sigmoid(-1.2 + 0.4 * u[0])) {
            let second_start = (d + 180).min(bio_end);
            let sglt2_p = sigmoid(-0.4 + 0.35 * provider_iv + if second_start > ymd_to_days(2020, 1, 1) { 0.8 } else { 0.0 });
            let drug2 = if rng.next_bernoulli(sglt2_p) { DRUG_EMPAGLIFLOZIN } else { DRUG_GLIPIZIDE };
            treatments.push(LatentTreatment {
                pathway: "cardiometabolic_renal",
                drug_concept_id: drug2.0,
                ingredient_concept_id: drug2.1,
                start_day: second_start,
                stop_day: bio_end,
                days_supply: 30,
                true_propensity: sglt2_p,
                true_log_hr: if drug2 == DRUG_EMPAGLIFLOZIN { -0.30 } else { 0.0 },
            });
        }
        // Diabetic microvascular complications (feed DCSI & Charlson!)
        if let Some(dn) = sample_exp_event(rng, 0.032 * (0.65 * u[1]).exp(), d + 90, bio_end) {
            add_cond("cardiometabolic_renal", COND_DIAB_NEPHRO, dn, true, EventSeverity::ChronicOutpatient, false);
        }
        if let Some(dr) = sample_exp_event(rng, 0.025 * (0.50 * u[0]).exp(), d + 90, bio_end) {
            add_cond("cardiometabolic_renal", COND_DIAB_RETINO, dr, true, EventSeverity::ChronicOutpatient, false);
        }
        if let Some(dneu) = sample_exp_event(rng, 0.035 * (0.45 * u[0]).exp(), d + 60, bio_end) {
            add_cond("cardiometabolic_renal", COND_DIAB_NEURO, dneu, true, EventSeverity::ChronicOutpatient, false);
        }
    }

    let ckd_rate = 0.015 * cm_mult * (0.85 * u[1] + if t2dm_day.is_some() { 0.6 } else { 0.0 }).exp();
    if let Some(d) = sample_exp_event(rng, ckd_rate, lookback_start, bio_end) {
        add_cond("cardiometabolic_renal", COND_CKD, d, true, EventSeverity::ChronicOutpatient, false);
    }

    let cad_rate = 0.016 * cm_mult * (0.75 * u[0] + 0.25 * u[1] - 0.35 * female_f).exp();
    let cad_day = sample_exp_event(rng, cad_rate, lookback_start, bio_end);
    if let Some(d) = cad_day {
        add_cond("cardiometabolic_renal", COND_CAD, d, true, EventSeverity::ChronicOutpatient, false);
        treatments.push(LatentTreatment {
            pathway: "cardiometabolic_renal",
            drug_concept_id: DRUG_ASPIRIN.0,
            ingredient_concept_id: DRUG_ASPIRIN.1,
            start_day: (d + 3).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.80,
            true_log_hr: -0.20,
        });
    }

    let ami_rate = ami_annual_rate(u, cad_day.is_some(), spec);
    let ami_day = sample_exp_event(rng, ami_rate, cal_start.max(birth_day + 365 * 25), bio_end);
    if let Some(d) = ami_day {
        add_cond("cardiometabolic_renal", COND_AMI, d, false, EventSeverity::Inpatient, false);
        if true_death_day.is_some_and(|dd| dd - d <= 30) {
            terminal_inpatient = true;
        }
        treatments.push(LatentTreatment {
            pathway: "cardiometabolic_renal",
            drug_concept_id: DRUG_METOPROLOL.0,
            ingredient_concept_id: DRUG_METOPROLOL.1,
            start_day: (d + 2).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.85,
            true_log_hr: -0.20,
        });
    }

    let chf_rate = 0.010 * cm_mult * (0.75 * u[0] + 0.35 * u[1] + if ami_day.is_some() { 1.1 } else { 0.0 }).exp();
    if let Some(d) = sample_exp_event(rng, chf_rate, lookback_start, bio_end) {
        add_cond("cardiometabolic_renal", COND_CHF, d, true, EventSeverity::ChronicOutpatient, false);
        treatments.push(LatentTreatment {
            pathway: "cardiometabolic_renal",
            drug_concept_id: DRUG_FUROSEMIDE.0,
            ingredient_concept_id: DRUG_FUROSEMIDE.1,
            start_day: (d + 5).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.78,
            true_log_hr: 0.0,
        });
    }

    let pvd_rate = 0.009 * cm_mult * (0.60 * u[0] + 0.55 * u[1]).exp();
    if let Some(d) = sample_exp_event(rng, pvd_rate, lookback_start, bio_end) {
        add_cond("cardiometabolic_renal", COND_PVD, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // -----------------------------------------------------------------------
    // Pathway 2: Atrial Fibrillation & Ischemic Stroke
    // -----------------------------------------------------------------------
    let (afib_mult, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let afib_rate = 0.012 * afib_mult * (0.70 * u[0] + 0.55 * age_std).exp();
    let afib_day = sample_exp_event(rng, afib_rate, lookback_start, bio_end);
    let mut anticoag_arm = AnticoagArm::None;
    if let Some(d) = afib_day {
        add_cond("afib_stroke", COND_AFIB, d, true, EventSeverity::ChronicOutpatient, false);
        let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
        let p_treat = sigmoid(0.5 + 0.45 * age_std + 0.35 * u[0] + 0.30 * gamma_u * u_unobs + provider_iv);
        if rng.next_bernoulli(p_treat) {
            let p_doac = sigmoid(0.2 + if d >= ymd_to_days(2019, 1, 1) { 0.8 } else { -0.4 } + 0.4 * provider_iv);
            let is_doac = rng.next_bernoulli(p_doac);
            let drug = if is_doac {
                if rng.next_bernoulli(0.6) { DRUG_APIXABAN } else { DRUG_RIVAROXABAN }
            } else {
                DRUG_WARFARIN
            };
            let t_start = (d + 7).min(bio_end);
            anticoag_arm = if is_doac { AnticoagArm::Doac } else { AnticoagArm::Warfarin };
            let log_hr = stroke_anticoag_log_hr(anticoag_arm, spec);
            treatments.push(LatentTreatment {
                pathway: "afib_stroke",
                drug_concept_id: drug.0,
                ingredient_concept_id: drug.1,
                start_day: t_start,
                stop_day: bio_end,
                days_supply: 30,
                true_propensity: p_treat,
                true_log_hr: log_hr,
            });
        }
    }

    let stroke_rate = stroke_annual_rate(
        u,
        age_at_start,
        u_unobs,
        afib_day.is_some(),
        htn_day.is_some(),
        anticoag_arm,
        spec,
    );
    if let Some(d) = sample_exp_event(rng, stroke_rate, cal_start.max(birth_day + 365 * 25), bio_end) {
        add_cond("afib_stroke", COND_STROKE, d, false, EventSeverity::Inpatient, false);
        if true_death_day.is_some_and(|dd| dd - d <= 30) {
            terminal_inpatient = true;
        }
    }

    // -----------------------------------------------------------------------
    // Pathway 3: Osteoarthritis + NSAID (Celecoxib vs non-selective) -> GI Bleed
    // -----------------------------------------------------------------------
    let (gi_mult, _, gi_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let oa_rate = 0.042 * gi_mult * (0.65 * age_std + 0.50 * u[4] + 0.20 * u[0]).exp();
    let oa_day = sample_exp_event(rng, oa_rate, lookback_start, bio_end);
    let mut nsaid_arm = NsaidArm::None;

    let ulcer_rate = 0.008 * gi_mult * (0.55 * u[4] + 0.25 * age_std).exp();
    let ulcer_day = sample_exp_event(rng, ulcer_rate, lookback_start, bio_end);
    if let Some(d) = ulcer_day {
        add_cond("oa_nsaid_gibleed", COND_PEPTIC_ULCER, d, true, EventSeverity::ChronicOutpatient, false);
    }

    if let Some(d) = oa_day {
        add_cond("oa_nsaid_gibleed", COND_OA, d, true, EventSeverity::ChronicOutpatient, false);
        let init_day = (d + (rng.next_uniform_open01() * 60.0) as i32).max(cal_start).min(bio_end);
        let gamma_u = gi_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
        let prior_ulcer = if ulcer_day.is_some_and(|ud| ud <= init_day) { 1.0 } else { 0.0 };
        // Channeling: older / ulcer / frail patients preferentially receive Celecoxib
        let p_celecoxib = sigmoid(
            -0.35 + 0.45 * age_std + 0.85 * prior_ulcer + 0.35 * u[4] + 0.50 * gamma_u * u_unobs + provider_iv,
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
        let dur_days = (60.0 + rng.next_exponential() * 240.0).min(1_095.0) as i32;
        let stop_day = (init_day + dur_days).min(bio_end);
        let celecoxib_log_hr = gi_bleed_celecoxib_log_hr(spec);
        nsaid_arm = if is_celecoxib { NsaidArm::Celecoxib } else { NsaidArm::NonSelective };
        treatments.push(LatentTreatment {
            pathway: "oa_nsaid_gibleed",
            drug_concept_id: drug.0,
            ingredient_concept_id: drug.1,
            start_day: init_day,
            stop_day,
            days_supply: 30,
            true_propensity: p_celecoxib,
            true_log_hr: if is_celecoxib { celecoxib_log_hr } else { 0.0 },
        });
        if rng.next_bernoulli(sigmoid(-1.0 + 0.9 * prior_ulcer + 0.4 * age_std)) {
            treatments.push(LatentTreatment {
                pathway: "oa_nsaid_gibleed",
                drug_concept_id: DRUG_OMEPRAZOLE.0,
                ingredient_concept_id: DRUG_OMEPRAZOLE.1,
                start_day: init_day,
                stop_day,
                days_supply: 30,
                true_propensity: 0.45,
                true_log_hr: -0.40,
            });
        }
    }

    // Shared single-source-of-truth GI bleed continuous-time hazard across entire calendar window
    let gi_rate = gi_bleed_annual_rate(
        u,
        age_at_start,
        u_unobs,
        ulcer_day.is_some(),
        anticoag_arm != AnticoagArm::None,
        nsaid_arm,
        spec,
    );
    for bleed_day in sample_recurrent_events(rng, gi_rate, cal_start, bio_end, 45, 3) {
        add_cond("oa_nsaid_gibleed", COND_GIBLEED, bleed_day, false, EventSeverity::Inpatient, false);
        if true_death_day.is_some_and(|dd| dd - bleed_day <= 21) {
            terminal_inpatient = true;
        }
    }

    // -----------------------------------------------------------------------
    // Pathway 4: Mental Health (Depression + Anxiety + Insomnia)
    // -----------------------------------------------------------------------
    let (dep_mult, _, _) = pathway_override(spec, "depression_mental_health");
    let dep_rate = 0.032 * dep_mult * (0.80 * u[2] + 0.25 * female_f).exp();
    let dep_day = sample_exp_event(rng, dep_rate, lookback_start, bio_end);
    if let Some(d) = dep_day {
        add_cond("depression_mental_health", COND_DEPRESSION, d, true, EventSeverity::ChronicOutpatient, false);
        let ad = match rng.next_u64() % 4 {
            0 => DRUG_SERTRALINE,
            1 => DRUG_FLUOXETINE,
            2 => DRUG_CITALOPRAM,
            _ => DRUG_VENLAFAXINE,
        };
        let dur = (90.0 + rng.next_exponential() * 365.0).min(1_825.0) as i32;
        let ad_start = (d + 3).min(bio_end);
        treatments.push(LatentTreatment {
            pathway: "depression_mental_health",
            drug_concept_id: ad.0,
            ingredient_concept_id: ad.1,
            start_day: ad_start,
            stop_day: (ad_start + dur).min(bio_end),
            days_supply: 30,
            true_propensity: 0.75,
            true_log_hr: 0.0,
        });
        // Antidepressant-associated nausea (enables Reps 2021 3-year LTFU nausea study)
        let nausea_rate = 0.085 * (0.25 * female_f + 0.25 * u[2] + 0.20 * u[4]).exp();
        if let Some(nd) = sample_exp_event(rng, nausea_rate, ad_start + 1, bio_end) {
            add_cond("depression_mental_health", COND_NAUSEA, nd, false, EventSeverity::AcuteOutpatient, false);
        }
    }
    if let Some(d) = sample_exp_event(rng, 0.028 * dep_mult * (0.75 * u[2]).exp(), lookback_start, bio_end) {
        add_cond("depression_mental_health", COND_ANXIETY, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_exp_event(rng, 0.025 * dep_mult * (0.60 * u[2] + 0.20 * age_std).exp(), lookback_start, bio_end) {
        add_cond("depression_mental_health", COND_INSOMNIA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // -----------------------------------------------------------------------
    // Pathway 5: Respiratory & Acute Infection (COPD, Asthma, Flu, COVID -> Pneumonia/Sepsis)
    // -----------------------------------------------------------------------
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let copd_rate = 0.015 * resp_mult * (0.85 * u[3] + 0.45 * age_std).exp();
    let copd_day = sample_exp_event(rng, copd_rate, lookback_start, bio_end);
    if let Some(d) = copd_day {
        add_cond("respiratory_infection", COND_COPD, d, true, EventSeverity::ChronicOutpatient, false);
        let inh = if rng.next_bernoulli(0.55) { DRUG_ALBUTEROL } else { DRUG_TIOTROPIUM };
        treatments.push(LatentTreatment {
            pathway: "respiratory_infection",
            drug_concept_id: inh.0,
            ingredient_concept_id: inh.1,
            start_day: (d + 5).min(bio_end),
            stop_day: bio_end,
            days_supply: 30,
            true_propensity: 0.70,
            true_log_hr: 0.0,
        });
    }
    if let Some(d) = sample_exp_event(rng, 0.016 * resp_mult * (0.75 * u[3] - 0.25 * age_std).exp(), lookback_start, bio_end) {
        add_cond("respiratory_infection", COND_ASTHMA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // Influenza & post-2020 COVID-19 with acute cascade into pneumonia / sepsis
    let flu_rate = 0.045 * resp_mult * (0.30 * u[3]).exp();
    let mut acute_inf_days: Vec<i32> = sample_recurrent_events(rng, flu_rate, cal_start, bio_end, 120, 3);
    for &d in &acute_inf_days {
        add_cond("respiratory_infection", COND_INFLUENZA, d, false, EventSeverity::AcuteOutpatient, false);
    }
    let covid_start = ymd_to_days(2020, 3, 1).max(cal_start);
    if covid_start < bio_end {
        let covid_rate = 0.065 * resp_mult * (0.25 * u[3] + 0.15 * deprivation).exp();
        for d in sample_recurrent_events(rng, covid_rate, covid_start, bio_end, 180, 2) {
            add_cond("respiratory_infection", COND_COVID19, d, false, EventSeverity::AcuteOutpatient, false);
            acute_inf_days.push(d);
        }
    }
    // True continuous-time Hawkes cascade (Ogata thinning) from flu/COVID -> pneumonia -> sepsis
    acute_inf_days.sort_unstable();
    let pneum_base_daily = (0.003 * resp_mult * (0.45 * age_std + 0.50 * u[3] + if copd_day.is_some() { 0.65 } else { 0.0 }).exp()) / DAYS_PER_YEAR;
    let pneum_alpha_daily = 0.016 * (0.55 * age_std + 0.55 * u[3] + if copd_day.is_some() { 0.70 } else { 0.0 }).exp();
    let pneum_days = sample_hawkes_events(
        rng,
        cal_start,
        bio_end,
        pneum_base_daily,
        &acute_inf_days,
        pneum_alpha_daily,
        0.14, // ~7-day acute post-viral excitation half-life
        30,
        3,
    );
    for p_day in pneum_days {
        let sev = if rng.next_bernoulli(sigmoid(-0.8 + 0.6 * age_std + 0.5 * u[4])) {
            EventSeverity::Inpatient
        } else {
            EventSeverity::Emergency
        };
        add_cond("respiratory_infection", COND_PNEUMONIA, p_day, false, sev, false);
        let abx = if rng.next_bernoulli(0.55) { DRUG_AMOXICILLIN } else { DRUG_AZITHROMYCIN };
        treatments.push(LatentTreatment {
            pathway: "respiratory_infection",
            drug_concept_id: abx.0,
            ingredient_concept_id: abx.1,
            start_day: p_day,
            stop_day: (p_day + 10).min(bio_end),
            days_supply: 10,
            true_propensity: 0.90,
            true_log_hr: 0.0,
        });
        if sev == EventSeverity::Inpatient && rng.next_bernoulli(sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_std)) {
            let s_day = (p_day + 1 + (rng.next_uniform_open01() * 4.0) as i32).min(bio_end);
            add_cond("respiratory_infection", COND_SEPSIS, s_day, false, EventSeverity::CriticalIcu, false);
            if true_death_day.is_some_and(|dd| dd - s_day <= 21) {
                terminal_inpatient = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // Pathway 6: Aging, Dementia, & Charlson Multimorbidity
    // -----------------------------------------------------------------------
    let (dem_mult, _, _) = pathway_override(spec, "aging_dementia");
    if age_at_start >= 55.0 {
        let dem_rate = 0.008 * dem_mult * (1.05 * ((age_at_start - 65.0) / 10.0) + 0.55 * u[2] + 0.35 * u[4]).exp();
        if let Some(d) = sample_exp_event(rng, dem_rate, cal_start, bio_end) {
            add_cond("aging_dementia", COND_DEMENTIA, d, true, EventSeverity::ChronicOutpatient, false);
            let dem_drug = if rng.next_bernoulli(0.65) { DRUG_DONEPEZIL } else { DRUG_MEMANTINE };
            treatments.push(LatentTreatment {
                pathway: "aging_dementia",
                drug_concept_id: dem_drug.0,
                ingredient_concept_id: dem_drug.1,
                start_day: (d + 14).min(bio_end),
                stop_day: bio_end,
                days_supply: 30,
                true_propensity: 0.65,
                true_log_hr: 0.0,
            });
        }
    }
    if let Some(d) = sample_exp_event(rng, 0.007 * (0.65 * u[4] + 0.50 * age_std).exp(), lookback_start, bio_end) {
        add_cond("aging_dementia", COND_MALIGNANCY, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_exp_event(rng, 0.006 * (0.55 * u[4] + 0.35 * u[2]).exp(), lookback_start, bio_end) {
        add_cond("aging_dementia", COND_LIVER, d, true, EventSeverity::ChronicOutpatient, false);
    }
    if let Some(d) = sample_exp_event(rng, 0.005 * (0.50 * u[3] + 0.35 * female_f).exp(), lookback_start, bio_end) {
        add_cond("aging_dementia", COND_RA, d, true, EventSeverity::ChronicOutpatient, false);
    }

    // -----------------------------------------------------------------------
    // Pathway 7: Exact-Null Negative Control Outcomes (HR == 1.00 wrt every drug)
    // -----------------------------------------------------------------------
    let n_nc = spec.clinical.negative_control_count.min(NEGATIVE_CONTROL_CONDITIONS.len());
    for (idx, &nc_concept) in NEGATIVE_CONTROL_CONDITIONS[..n_nc].iter().enumerate() {
        let rate = negative_control_annual_rate(idx, age_at_start, care_seeking, u[4]);
        if let Some(d) = sample_exp_event(rng, rate, cal_start, bio_end) {
            add_cond("negative_control", nc_concept, d, false, EventSeverity::AcuteOutpatient, true);
        }
    }

    // -----------------------------------------------------------------------
    // Pathway 8: Zipf-Distributed Background Condition Cloud (high-dim sparsity)
    // -----------------------------------------------------------------------
    let cloud_n = spec.clinical.background_cloud_size.min(BG_COND_MAX_COUNT);
    if cloud_n > 0 && bio_end > cal_start {
        let bg_annual = 0.45 * (0.20 * age_std + 0.30 * care_seeking + 0.20 * u[4]).exp();
        for ev_day in sample_recurrent_events(rng, bg_annual, cal_start, bio_end, 14, 10) {
            let idx = sample_zipf_index(rng, cloud_n);
            add_cond(
                "background_cloud",
                BG_COND_BASE_ID + idx as i32,
                ev_day,
                false,
                EventSeverity::AcuteOutpatient,
                false,
            );
        }
    }

    // Background common medications (age/frailty/care-seeking driven)
    let bg_scale = (0.20 * age_std + 0.25 * care_seeking).exp();
    for (idx, &bg_drug) in BACKGROUND_DRUGS.iter().enumerate() {
        let rate = 0.025 / ((idx as f64) + 1.2);
        if let Some(d) = sample_exp_event(rng, rate * bg_scale, cal_start, bio_end) {
            let dur = (30.0 + rng.next_exponential() * 120.0).min(730.0) as i32;
            treatments.push(LatentTreatment {
                pathway: "background",
                drug_concept_id: bg_drug.0,
                ingredient_concept_id: bg_drug.1,
                start_day: d,
                stop_day: (d + dur).min(bio_end),
                days_supply: 30,
                true_propensity: 0.5,
                true_log_hr: 0.0,
            });
        }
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
        deprivation,
        care_seeking,
        adherence_pdc,
        location_id,
        care_site_id: care_site_idx,
        provider_id,
        provider_iv,
        conditions,
        treatments,
    }
}
