//! Layer 2: Healthcare-system `SiteProfile` observation lens + inline era materialization.
//!
//! Projects a Layer-1 `LatentPerson` through the configured `SiteProfileSpec`
//! (`gp`, `claims`, `ehr`, `linked`), producing strictly FK-valid, temporally consistent
//! OMOP CDM v5.4 clinical records and inline 30-day persistence `condition_era` / `drug_era`.

use std::borrow::Cow;

use rustc_hash::FxHashMap;

use crate::biology::{
    EventSeverity, LatentPerson, BG_COND_BASE_ID, COND_AFIB, COND_AMI, COND_ANXIETY, COND_ASTHMA,
    COND_CAD, COND_CHF, COND_CKD, COND_COPD, COND_COVID19, COND_DEMENTIA, COND_DEPRESSION,
    COND_DIAB_NEPHRO, COND_DIAB_NEURO, COND_DIAB_RETINO, COND_GIBLEED, COND_HTN, COND_HYPERLIPID,
    COND_INFLUENZA, COND_INSOMNIA, COND_LIVER, COND_MALIGNANCY, COND_NAUSEA, COND_OA,
    COND_PEPTIC_ULCER, COND_PNEUMONIA, COND_PVD, COND_RA, COND_SEPSIS, COND_STROKE, COND_T2DM,
    DAYS_PER_YEAR, GENDER_FEMALE,
};
use crate::calendar::ymd_to_days;
use crate::rng::Pcg64;
use crate::spec::SimulationSpec;
use crate::vocab_index::VocabIndex;

// Standard OMOP Visit / Type / Status / Procedure / Observation concept IDs
pub const VISIT_IP: i32 = 9201;
pub const VISIT_OP: i32 = 9202;
pub const VISIT_ER: i32 = 9203;
pub const VISIT_ICU: i32 = 32037;

pub const TYPE_CLAIM: i32 = 32810;
pub const TYPE_DEATH_CERT: i32 = 32815;
pub const TYPE_EHR: i32 = 32817;
pub const TYPE_EHR_ENCOUNTER: i32 = 32827;
pub const TYPE_EHR_RX: i32 = 32838;
pub const TYPE_LAB: i32 = 32856;
pub const TYPE_PHARMACY_CLAIM: i32 = 32869;

pub const STATUS_PRIMARY: i32 = 32902;
pub const STATUS_SECONDARY: i32 = 32908;

pub const PROC_EXAM: i32 = 40756884;
pub const PROC_ECG: i32 = 4066212;
pub const PROC_ENDOSCOPY: i32 = 4032404;

pub const OBS_SMOKING: i32 = 4041284;
pub const OBS_ALCOHOL: i32 = 4222303;

// Standard LOINC measurements + UCUM units + normal reference ranges
#[derive(Clone, Copy)]
struct LabMeta {
    concept_id: i32,
    unit_id: i32,
    unit_src: &'static str,
    loinc_code: &'static str,
    range_low: f64,
    range_high: f64,
}

const LAB_BMI: LabMeta = LabMeta { concept_id: 3038553, unit_id: 9531, unit_src: "kg/m2", loinc_code: "39156-5", range_low: 18.5, range_high: 24.9 };
const LAB_SBP: LabMeta = LabMeta { concept_id: 3004249, unit_id: 8876, unit_src: "mm[Hg]", loinc_code: "8480-6", range_low: 90.0, range_high: 120.0 };
const LAB_DBP: LabMeta = LabMeta { concept_id: 3012888, unit_id: 8876, unit_src: "mm[Hg]", loinc_code: "8462-4", range_low: 60.0, range_high: 80.0 };
const LAB_HBA1C: LabMeta = LabMeta { concept_id: 3004410, unit_id: 8554, unit_src: "%", loinc_code: "4548-4", range_low: 4.0, range_high: 5.6 };
const LAB_EGFR: LabMeta = LabMeta { concept_id: 3049187, unit_id: 8795, unit_src: "mL/min/{1.73_m2}", loinc_code: "62238-1", range_low: 60.0, range_high: 120.0 };
const LAB_CREAT: LabMeta = LabMeta { concept_id: 3016723, unit_id: 8840, unit_src: "mg/dL", loinc_code: "2160-0", range_low: 0.6, range_high: 1.2 };
const LAB_LDL: LabMeta = LabMeta { concept_id: 3028288, unit_id: 8840, unit_src: "mg/dL", loinc_code: "2089-1", range_low: 50.0, range_high: 100.0 };
const LAB_HGB: LabMeta = LabMeta { concept_id: 3000963, unit_id: 8713, unit_src: "g/dL", loinc_code: "718-7", range_low: 12.0, range_high: 17.5 };
const LAB_CRP: LabMeta = LabMeta { concept_id: 3020460, unit_id: 8751, unit_src: "mg/L", loinc_code: "1988-5", range_low: 0.0, range_high: 5.0 };
const LAB_TROPONIN: LabMeta = LabMeta { concept_id: 3033745, unit_id: 8725, unit_src: "ng/mL", loinc_code: "10839-9", range_low: 0.0, range_high: 0.04 };

/// Map a standard condition `concept_id` to `(icd10_id, icd10_code, icd9_id, icd9_code)`
/// matching `src/omopsim/vocab/_core_data.py`.
fn condition_source_mapping(concept_id: i32, day: i32) -> (i32, &'static str) {
    let use_icd9 = day < ymd_to_days(2015, 10, 1);
    let (id10, code10, id9, code9) = match concept_id {
        COND_HTN => (35207668, "I10", 44821949, "401.9"),
        COND_T2DM => (35206881, "E11.9", 44836914, "250.00"),
        COND_DIAB_NEPHRO => (35206869, "E11.21", 44835746, "250.40"),
        COND_DIAB_RETINO => (35206873, "E11.319", 44820682, "250.50"),
        COND_DIAB_NEURO => (35206877, "E11.40", 44829879, "250.60"),
        COND_HYPERLIPID => (35207105, "E78.5", 44832191, "272.4"),
        COND_CKD => (35209052, "N18.3", 44825777, "585.3"),
        COND_CAD => (35207701, "I25.10", 44825429, "414.01"),
        COND_AMI => (35207685, "I21.9", 44834721, "410.90"),
        COND_CHF => (35207804, "I50.9", 44826639, "428.0"),
        COND_PVD => (35207877, "I73.9", 44826658, "443.9"),
        COND_AFIB => (35207787, "I48.91", 44827786, "427.31"),
        COND_STROKE => (35207829, "I63.9", 44825461, "434.91"),
        COND_OA => (35208742, "M19.90", 44832609, "715.90"),
        COND_PEPTIC_ULCER => (35208297, "K27.9", 44830175, "533.90"),
        COND_GIBLEED => (35208469, "K92.2", 44820892, "578.9"),
        COND_DEPRESSION => (35207298, "F32.9", 44835852, "296.20"),
        COND_ANXIETY => (35207339, "F41.9", 44829972, "300.00"),
        COND_INSOMNIA => (35207512, "G47.00", 44821077, "780.52"),
        COND_NAUSEA => (35209536, "R11.0", 44824584, "787.02"),
        COND_COPD => (35208065, "J44.9", 44825525, "496"),
        COND_ASTHMA => (35208074, "J45.909", 44837107, "493.90"),
        COND_INFLUENZA => (35208013, "J11.1", 44835966, "487.1"),
        COND_COVID19 => (37310254, "U07.1", 37310254, "U07.1"),
        COND_PNEUMONIA => (35208031, "J18.9", 44821999, "486"),
        COND_SEPSIS => (35205452, "A41.9", 44837356, "995.91"),
        COND_DEMENTIA => (35207222, "F03.90", 44834597, "294.20"),
        COND_MALIGNANCY => (35206478, "C80.1", 44825243, "199.1"),
        COND_LIVER => (35208420, "K76.9", 44830213, "571.8"),
        COND_RA => (35208639, "M06.9", 44833790, "714.0"),
        // Negative controls (ICD-10-CM)
        139099 => (35208568, "L60.0", 35208568, "L60.0"),
        133834 => (35208592, "L82.1", 35208592, "L82.1"),
        374375 => (35207604, "H61.20", 35207604, "H61.20"),
        28060 => (35207994, "J02.9", 35207994, "J02.9"),
        81151 => (35211346, "S93.409A", 35211346, "S93.409A"),
        377889 => (35207587, "H52.4", 35207587, "H52.4"),
        140214 => (35208519, "L25.9", 35208519, "L25.9"),
        257012 => (35208048, "J30.9", 35208048, "J30.9"),
        134736 => (35208926, "M72.2", 35208926, "M72.2"),
        380094 => (35207634, "H81.10", 35207634, "H81.10"),
        194133 => (35208857, "M54.5", 35208857, "M54.5"),
        260139 => (35208034, "J20.9", 35208034, "J20.9"),
        40481087 => (35208005, "J06.9", 35208005, "J06.9"),
        137829 => (35207524, "G56.00", 35207524, "G56.00"),
        140673 => (35206819, "E03.9", 35206819, "E03.9"),
        434613 => (35207015, "E55.9", 35207015, "E55.9"),
        318800 => (35208280, "K21.9", 35208280, "K21.9"),
        75860 => (35208384, "K59.00", 35208384, "K59.00"),
        378253 => (35209565, "R51", 35209565, "R51"),
        436676 => (35207498, "G43.909", 35207498, "G43.909"),
        81902 => (35209115, "N39.0", 35209115, "N39.0"),
        373478 => (35207554, "H10.9", 35207554, "H10.9"),
        380731 => (35207618, "H66.90", 35207618, "H66.90"),
        135333 => (35205543, "B35.3", 35205543, "B35.3"),
        138384 => (35208561, "L50.9", 35208561, "L50.9"),
        c if c >= 2_000_001_000 => (0, "BG_CODE", 0, "BG_CODE"),
        _ => (0, "UNMAPPED", 0, "UNMAPPED"),
    };
    if use_icd9 { (id9, code9) } else { (id10, code10) }
}

// ---------------------------------------------------------------------------
// Per-person projected OMOP CDM v5.4 records (using local visit indices)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ObsPeriodRec {
    pub start_day: i32,
    pub end_day: i32,
    pub period_type_concept_id: i32,
}

#[derive(Clone, Debug)]
pub struct VisitRec {
    pub visit_concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub visit_type_concept_id: i32,
    pub provider_id: i64,
    pub care_site_id: i64,
}

#[derive(Clone, Debug)]
pub struct VisitDetailRec {
    pub visit_local_idx: usize,
    pub visit_detail_concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub visit_detail_type_concept_id: i32,
    pub provider_id: i64,
    pub care_site_id: i64,
}

#[derive(Clone, Debug)]
pub struct ConditionRec {
    pub concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub type_concept_id: i32,
    pub status_concept_id: i32,
    pub provider_id: i64,
    pub visit_local_idx: usize,
    pub visit_detail_local_idx: Option<usize>,
    pub source_concept_id: i32,
    pub source_value: Cow<'static, str>,
}

#[derive(Clone, Debug)]
pub struct ConditionEraRec {
    pub concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub occurrence_count: i32,
}

#[derive(Clone, Debug)]
pub struct DrugRec {
    pub concept_id: i32,
    pub ingredient_concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub type_concept_id: i32,
    pub refills: i32,
    pub quantity: f64,
    pub days_supply: i32,
    pub provider_id: i64,
    pub visit_local_idx: usize,
}

#[derive(Clone, Debug)]
pub struct DrugEraRec {
    pub ingredient_concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub exposure_count: i32,
    pub gap_days: i32,
}

#[derive(Clone, Debug)]
pub struct MeasurementRec {
    pub concept_id: i32,
    pub day: i32,
    pub type_concept_id: i32,
    pub value_as_number: Option<f64>,
    pub unit_concept_id: i32,
    pub range_low: Option<f64>,
    pub range_high: Option<f64>,
    pub provider_id: i64,
    pub visit_local_idx: usize,
    pub source_value: &'static str,
    pub unit_source_value: &'static str,
}

#[derive(Clone, Debug)]
pub struct ObservationRec {
    pub concept_id: i32,
    pub day: i32,
    pub type_concept_id: i32,
    pub value_as_number: Option<f64>,
    pub value_as_string: Option<&'static str>,
    pub provider_id: i64,
    pub visit_local_idx: usize,
}

#[derive(Clone, Debug)]
pub struct ProcedureRec {
    pub concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub type_concept_id: i32,
    pub provider_id: i64,
    pub visit_local_idx: usize,
}

#[derive(Clone, Debug)]
pub struct OracleOnsetRec {
    pub pathway: &'static str,
    pub concept_id: i32,
    pub true_onset_day: i32,
    pub first_observed_day: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct OracleTreatmentRec {
    pub pathway: &'static str,
    pub drug_concept_id: i32,
    pub ingredient_concept_id: i32,
    pub index_day: i32,
    pub true_propensity: f64,
    pub true_log_hr: f64,
}

/// Complete observed OMOP CDM v5.4 + Oracle projection for a single patient.
#[derive(Clone, Debug)]
pub struct ObservedPerson {
    pub latent: LatentPerson,
    pub obs_periods: Vec<ObsPeriodRec>,
    pub observed_death_day: Option<i32>,
    pub visits: Vec<VisitRec>,
    pub visit_details: Vec<VisitDetailRec>,
    pub conditions: Vec<ConditionRec>,
    pub condition_eras: Vec<ConditionEraRec>,
    pub drugs: Vec<DrugRec>,
    pub drug_eras: Vec<DrugEraRec>,
    pub measurements: Vec<MeasurementRec>,
    pub observations: Vec<ObservationRec>,
    pub procedures: Vec<ProcedureRec>,
    pub oracle_onsets: Vec<OracleOnsetRec>,
    pub oracle_treatments: Vec<OracleTreatmentRec>,
}

/// Check whether `day` falls inside any observation period, returning its `(start, end)`.
#[inline]
fn containing_period(periods: &[ObsPeriodRec], day: i32) -> Option<(i32, i32)> {
    for p in periods {
        if day >= p.start_day && day <= p.end_day {
            return Some((p.start_day, p.end_day));
        }
    }
    None
}

/// Sample non-overlapping observation period spells in `[cal_start, max_end]`.
fn sample_observation_periods(
    latent: &LatentPerson,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    rng: &mut Pcg64,
) -> Vec<ObsPeriodRec> {
    let min_start = cal_start.max(latent.birth_day);
    let max_end = latent.true_death_day.unwrap_or(cal_end).min(cal_end);
    if max_end <= min_start {
        return vec![ObsPeriodRec {
            start_day: min_start,
            end_day: min_start,
            period_type_concept_id: TYPE_EHR,
        }];
    }
    let span_days = (max_end - min_start) as f64;
    let period_type = match spec.site.observation_mode.as_str() {
        "enrollment" => TYPE_CLAIM,
        _ => TYPE_EHR,
    };

    let mut periods = Vec::with_capacity(2);
    let target_days = spec.site.median_obs_years * DAYS_PER_YEAR;

    // Frailty-dependent MNAR loss-to-follow-up multiplier
    let ltfu_mult = (-spec.site.ltfu_frailty_slope * latent.u[4]).exp();

    if spec.site.observation_mode == "enrollment" {
        // Claims-style closed enrollment spells with churn and possible multi-spell gap
        let mut cursor = min_start;
        if rng.next_bernoulli(0.45) {
            cursor += (rng.next_uniform_open01() * (span_days * 0.45)) as i32;
        }
        for spell in 0..2 {
            if cursor >= max_end - 30 {
                break;
            }
            let max_dur = span_days.max(1.0);
            let min_dur = 60.0_f64.min(max_dur);
            let dur = ((target_days * ltfu_mult) * (0.4 + 0.9 * rng.next_exponential()))
                .clamp(min_dur, max_dur) as i32;
            let end = (cursor + dur).min(max_end);
            periods.push(ObsPeriodRec {
                start_day: cursor,
                end_day: end,
                period_type_concept_id: period_type,
            });
            if spell == 0 && end < max_end - 180 && rng.next_bernoulli(0.28) {
                let gap = 45 + (rng.next_uniform_open01() * 300.0) as i32;
                cursor = end + gap;
            } else {
                break;
            }
        }
    } else {
        // GP registration / linked / EHR baseline window
        // ~65% present at study start, ~35% enter during study (yielding realistic <365d lookback mix)
        let start = if rng.next_bernoulli(0.65) {
            min_start
        } else {
            min_start + (rng.next_uniform_open01() * (span_days * 0.55)) as i32
        };
        let max_dur = (span_days * 1.5).max(1.0);
        let min_dur = 90.0_f64.min(max_dur);
        let dur = ((target_days * ltfu_mult) * (0.35 + 0.85 * rng.next_exponential()))
            .clamp(min_dur, max_dur) as i32;
        let mut end = (start + dur).min(max_end);
        if let Some(trunc) = spec.site.quirks.truncate_lookback_days {
            let t_days = trunc as i32;
            if end - start > t_days {
                end = start + t_days;
            }
        }
        periods.push(ObsPeriodRec {
            start_day: start,
            end_day: end.max(start),
            period_type_concept_id: period_type,
        });
    }

    if periods.is_empty() {
        periods.push(ObsPeriodRec {
            start_day: min_start,
            end_day: max_end,
            period_type_concept_id: period_type,
        });
    }
    periods
}

/// Inline 30-day persistence `condition_era` builder (runs in L1 cache per patient).
fn build_condition_eras(conditions: &[ConditionRec]) -> Vec<ConditionEraRec> {
    let mut grouped: FxHashMap<i32, Vec<(i32, i32)>> = FxHashMap::default();
    for c in conditions {
        grouped.entry(c.concept_id).or_default().push((c.start_day, c.end_day));
    }
    let mut eras = Vec::with_capacity(grouped.len());
    for (concept_id, mut spans) in grouped {
        spans.sort_unstable();
        let (mut cur_s, mut cur_e) = spans[0];
        let mut count = 1_i32;
        for &(s, e) in &spans[1..] {
            if s <= cur_e + 30 {
                cur_e = cur_e.max(e);
                count += 1;
            } else {
                eras.push(ConditionEraRec {
                    concept_id,
                    start_day: cur_s,
                    end_day: cur_e,
                    occurrence_count: count,
                });
                cur_s = s;
                cur_e = e;
                count = 1;
            }
        }
        eras.push(ConditionEraRec {
            concept_id,
            start_day: cur_s,
            end_day: cur_e,
            occurrence_count: count,
        });
    }
    eras.sort_by_key(|e| (e.start_day, e.concept_id));
    eras
}

/// Inline 30-day persistence `drug_era` builder rolled up to RxNorm `ingredient_concept_id`.
fn build_drug_eras(drugs: &[DrugRec]) -> Vec<DrugEraRec> {
    let mut grouped: FxHashMap<i32, Vec<(i32, i32)>> = FxHashMap::default();
    for d in drugs {
        grouped
            .entry(d.ingredient_concept_id)
            .or_default()
            .push((d.start_day, d.end_day));
    }
    let mut eras = Vec::with_capacity(grouped.len());
    for (ingredient_concept_id, mut spans) in grouped {
        spans.sort_unstable();
        let (mut cur_s, mut cur_e) = spans[0];
        let mut count = 1_i32;
        let mut gap_days = 0_i32;
        for &(s, e) in &spans[1..] {
            if s <= cur_e + 30 {
                if s > cur_e + 1 {
                    gap_days += s - cur_e - 1;
                }
                cur_e = cur_e.max(e);
                count += 1;
            } else {
                eras.push(DrugEraRec {
                    ingredient_concept_id,
                    start_day: cur_s,
                    end_day: cur_e,
                    exposure_count: count,
                    gap_days,
                });
                cur_s = s;
                cur_e = e;
                count = 1;
                gap_days = 0;
            }
        }
        eras.push(DrugEraRec {
            ingredient_concept_id,
            start_day: cur_s,
            end_day: cur_e,
            exposure_count: count,
            gap_days,
        });
    }
    eras.sort_by_key(|e| (e.start_day, e.ingredient_concept_id));
    eras
}

/// Exact per-patient Ornstein-Uhlenbeck longitudinal biomarker state tracker.
///
/// Tracks continuous-time transitions across visits:
/// `Y(t) = mu(t) + (Y_prev - mu_prev) * exp(-theta * dt) + sd_stat * sqrt(1 - exp(-2*theta*dt)) * Z`
/// yielding realistic within-person autocorrelation across visits while preserving acute spikes.
#[derive(Default)]
struct OuTracker {
    prev: [Option<(i32, f64, f64)>; 10], // (day, value, mu_at_day)
}

impl OuTracker {
    #[inline]
    fn slot(concept_id: i32) -> Option<(usize, f64, f64)> {
        // Returns (slot_index, theta_per_year, stationary_sd)
        match concept_id {
            3038553 => Some((0, 0.25, 1.8)),  // BMI: very slow drift
            3004249 => Some((1, 0.90, 7.5)),  // SBP
            3012888 => Some((2, 0.90, 4.8)),  // DBP
            3004410 => Some((3, 0.65, 0.38)), // HbA1c
            3049187 => Some((4, 0.30, 6.5)),  // eGFR: slow drift
            3016723 => Some((5, 0.45, 0.11)), // Creatinine
            3028288 => Some((6, 0.55, 15.0)), // LDL
            3000963 => Some((7, 2.50, 0.75)), // Hemoglobin
            3020460 => Some((8, 18.0, 2.0)),  // CRP: fast acute recovery
            3033745 => Some((9, 24.0, 0.01)), // Troponin: fast acute recovery
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        lab: LabMeta,
        latent: &LatentPerson,
        day: i32,
        is_acute_ip: bool,
        has_htn: bool,
        has_t2dm: bool,
        has_ckd: bool,
        has_gibleed: bool,
        has_ami: bool,
        has_inf: bool,
        rng: &mut Pcg64,
    ) -> f64 {
        let age = ((day - latent.birth_day) as f64 / DAYS_PER_YEAR).max(1.0);
        let female = latent.gender_concept_id == GENDER_FEMALE;
        let z = rng.next_standard_normal();

        // Acute positive-skewed biomarkers (CRP, Troponin) use direct acute spike model
        if lab.concept_id == 3020460 {
            let base = 1.5
                + 1.2 * latent.u[3].max(0.0)
                + if has_inf && is_acute_ip { 68.0 } else { 0.0 };
            let raw = (base + (base * 0.25 + 1.0) * z.abs()).clamp(0.1, 350.0);
            return (raw * 100.0).round() / 100.0;
        }
        if lab.concept_id == 3033745 {
            let raw = if has_ami && is_acute_ip {
                2.5 + 1.8 * z.abs()
            } else {
                0.012 + 0.008 * z.abs()
            }
            .clamp(0.001, 50.0);
            return (raw * 100.0).round() / 100.0;
        }

        let mu = match lab.concept_id {
            3038553 => {
                26.2 + 3.4 * latent.u[0] + if has_t2dm { 2.6 } else { 0.0 } + 0.04 * (age - 50.0)
            }
            3004249 => {
                122.0 + 9.5 * latent.u[0] + 0.35 * (age - 50.0) + if has_htn { 16.0 } else { 0.0 }
            }
            3012888 => 76.0 + 5.0 * latent.u[0] + if has_htn { 8.5 } else { 0.0 },
            3004410 => 5.35 + 0.35 * latent.u[0] + if has_t2dm { 1.85 } else { 0.0 },
            3049187 => {
                94.0 - 0.65 * (age - 40.0).max(0.0)
                    - 10.5 * latent.u[1]
                    - if has_ckd { 34.0 } else { 0.0 }
            }
            3016723 => {
                (0.88 - if female { 0.14 } else { 0.0 })
                    + 0.18 * latent.u[1].max(-1.0)
                    + if has_ckd { 0.95 } else { 0.0 }
            }
            3028288 => 108.0 + 24.0 * latent.u[0],
            3000963 => {
                (if female { 13.3 } else { 14.8 })
                    - 0.45 * latent.u[4]
                    - if has_gibleed && is_acute_ip { 3.8 } else { 0.0 }
            }
            _ => 0.5 * (lab.range_low + lab.range_high),
        };

        let raw = if let Some((slot, theta, sd_stat)) = Self::slot(lab.concept_id) {
            let val = match self.prev[slot] {
                Some((prev_day, prev_val, prev_mu)) if day >= prev_day => {
                    let dt = ((day - prev_day) as f64 / DAYS_PER_YEAR).max(1.0 / 365.25);
                    let phi = (-theta * dt).exp();
                    let cond_sd = sd_stat * (1.0 - phi * phi).max(0.0).sqrt();
                    mu + (prev_val - prev_mu) * phi + cond_sd * z
                }
                _ => mu + sd_stat * z,
            };
            self.prev[slot] = Some((day, val, mu));
            val
        } else {
            mu + z
        };

        let clamped = match lab.concept_id {
            3038553 => raw.clamp(14.0, 62.0),
            3004249 => raw.clamp(75.0, 230.0),
            3012888 => raw.clamp(45.0, 135.0),
            3004410 => raw.clamp(3.8, 15.0),
            3049187 => raw.clamp(8.0, 140.0),
            3016723 => raw.clamp(0.35, 11.0),
            3028288 => raw.clamp(30.0, 290.0),
            3000963 => raw.clamp(5.0, 20.0),
            _ => raw,
        };
        (clamped * 100.0).round() / 100.0
    }
}

/// Project a `LatentPerson` through Layer 2 (`SiteProfileSpec`) into OMOP CDM v5.4 records.
pub fn project_to_omop(
    latent: LatentPerson,
    spec: &SimulationSpec,
    vocab: &VocabIndex,
    cal_start: i32,
    cal_end: i32,
    rng: &mut Pcg64,
) -> ObservedPerson {
    let mut obs_periods = sample_observation_periods(&latent, spec, cal_start, cal_end, rng);

    let is_claims = spec.site.observation_mode == "enrollment";
    let cond_type = if is_claims { TYPE_CLAIM } else { TYPE_EHR };
    let visit_type = if is_claims { TYPE_CLAIM } else { TYPE_EHR_ENCOUNTER };
    let drug_type = if is_claims { TYPE_PHARMACY_CLAIM } else { TYPE_EHR_RX };

    // Determine observed death capture
    let observed_death_day = if spec.site.quirks.drop_death_table {
        None
    } else if let Some(dd) = latent.true_death_day {
        let cap_prob = if latent.terminal_inpatient {
            spec.site.inpatient_death_capture
        } else {
            spec.site.outpatient_death_capture
        };
        if containing_period(&obs_periods, dd).is_some() && rng.next_bernoulli(cap_prob) {
            Some(dd)
        } else {
            None
        }
    } else {
        None
    };

    // Clamp observation periods so no event ever exceeds observed_death_day
    if let Some(dd) = observed_death_day {
        for p in &mut obs_periods {
            if p.end_day > dd {
                p.end_day = dd;
            }
        }
        obs_periods.retain(|p| p.start_day <= p.end_day);
    }

    let mut visits: Vec<VisitRec> = Vec::with_capacity(16);
    let mut visit_details: Vec<VisitDetailRec> = Vec::with_capacity(4);
    let mut conditions: Vec<ConditionRec> = Vec::with_capacity(16);
    let mut drugs: Vec<DrugRec> = Vec::with_capacity(24);
    let mut measurements: Vec<MeasurementRec> = Vec::with_capacity(24);
    let mut observations: Vec<ObservationRec> = Vec::with_capacity(4);
    let mut procedures: Vec<ProcedureRec> = Vec::with_capacity(8);
    let mut oracle_onsets: Vec<OracleOnsetRec> = Vec::with_capacity(latent.conditions.len());
    let mut oracle_treatments: Vec<OracleTreatmentRec> = Vec::with_capacity(latent.treatments.len());

    // Helper: push a visit strictly within an observation period, returning (idx, end_day)
    let mut add_visit = |v_concept: i32, start: i32, dur_days: i32, p_end: i32| -> (usize, i32) {
        let end = (start + dur_days).min(p_end).max(start);
        let idx = visits.len();
        visits.push(VisitRec {
            visit_concept_id: v_concept,
            start_day: start,
            end_day: end,
            visit_type_concept_id: visit_type,
            provider_id: latent.provider_id,
            care_site_id: latent.care_site_id,
        });
        (idx, end)
    };

    let mut ou_tracker = OuTracker::default();

    // Helper: emit a measurement respecting site lab completeness, OU continuity, & ETL quirks
    let mut emit_lab = |lab: LabMeta,
                        day: i32,
                        visit_idx: usize,
                        is_acute_ip: bool,
                        has_htn: bool,
                        has_t2dm: bool,
                        has_ckd: bool,
                        has_gibleed: bool,
                        has_ami: bool,
                        has_inf: bool,
                        rng_inner: &mut Pcg64| {
        let value = if rng_inner.next_bernoulli(spec.site.lab_value_completeness) {
            Some(ou_tracker.sample(
                lab,
                &latent,
                day,
                is_acute_ip,
                has_htn,
                has_t2dm,
                has_ckd,
                has_gibleed,
                has_ami,
                has_inf,
                rng_inner,
            ))
        } else {
            None
        };
        let unit_id = if spec.site.quirks.drop_unit_concept_id { 0 } else { lab.unit_id };
        let (r_low, r_high) = if spec.site.quirks.drop_reference_ranges {
            (None, None)
        } else {
            (Some(lab.range_low), Some(lab.range_high))
        };
        measurements.push(MeasurementRec {
            concept_id: lab.concept_id,
            day,
            type_concept_id: TYPE_LAB,
            value_as_number: value,
            unit_concept_id: unit_id,
            range_low: r_low,
            range_high: r_high,
            provider_id: latent.provider_id,
            visit_local_idx: visit_idx,
            source_value: lab.loinc_code,
            unit_source_value: lab.unit_src,
        });
    };

    // Track disease onset days for biomarker coupling
    let has_cond_by = |cid: i32, day: i32| -> bool {
        latent.conditions.iter().any(|c| c.concept_id == cid && c.onset_day <= day)
    };

    // 1. Project clinical conditions + anchored visits + acute procedures/labs
    let mut active_chronic_observed: Vec<(i32, i32, i32, Cow<'static, str>)> = Vec::new();
    for c in &latent.conditions {
        let mut obs_day = c.onset_day;
        // Pre-existing chronic conditions diagnosed before registration are recorded at an early intake visit
        if c.is_chronic && obs_day < obs_periods[0].start_day {
            let intake_offset = (rng.next_uniform_open01() * 120.0) as i32;
            obs_day = (obs_periods[0].start_day + intake_offset).min(obs_periods[0].end_day);
        }
        // Apply hospital discharge coding lag in GP mode for inpatient acute events
        if !c.is_chronic
            && matches!(c.severity, EventSeverity::Inpatient | EventSeverity::CriticalIcu)
            && spec.site.discharge_coding_lag_days > 0.0
        {
            let lag = (rng.next_exponential() * spec.site.discharge_coding_lag_days).min(45.0) as i32;
            obs_day += lag;
        }

        let Some((_, p_end)) = containing_period(&obs_periods, obs_day) else {
            oracle_onsets.push(OracleOnsetRec {
                pathway: c.pathway,
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                first_observed_day: None,
            });
            continue;
        };

        // Ascertainment probability (higher for acute IP/ER than incidental outpatient)
        let p_obs = match c.severity {
            EventSeverity::CriticalIcu | EventSeverity::Inpatient => 0.96,
            EventSeverity::Emergency => 0.90,
            EventSeverity::ChronicOutpatient => 0.88,
            EventSeverity::AcuteOutpatient => 0.80,
        };
        if !rng.next_bernoulli(p_obs) {
            oracle_onsets.push(OracleOnsetRec {
                pathway: c.pathway,
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                first_observed_day: None,
            });
            continue;
        }

        let (v_concept, v_dur) = match c.severity {
            EventSeverity::CriticalIcu => (VISIT_IP, 4 + (rng.next_u64() % 6) as i32),
            EventSeverity::Inpatient => (VISIT_IP, 2 + (rng.next_u64() % 5) as i32),
            EventSeverity::Emergency => (VISIT_ER, 0),
            EventSeverity::ChronicOutpatient | EventSeverity::AcuteOutpatient => (VISIT_OP, 0),
        };
        let (v_idx, v_end) = add_visit(v_concept, obs_day, v_dur, p_end);

        let vd_idx = if matches!(c.severity, EventSeverity::Inpatient | EventSeverity::CriticalIcu) {
            let idx = visit_details.len();
            visit_details.push(VisitDetailRec {
                visit_local_idx: v_idx,
                visit_detail_concept_id: if c.severity == EventSeverity::CriticalIcu {
                    VISIT_ICU
                } else {
                    VISIT_IP
                },
                start_day: obs_day,
                end_day: v_end,
                visit_detail_type_concept_id: visit_type,
                provider_id: latent.provider_id,
                care_site_id: latent.care_site_id,
            });
            Some(idx)
        } else {
            None
        };

        let (emitted_cid, src_id, src_val): (i32, i32, Cow<'static, str>) =
            if c.concept_id >= BG_COND_BASE_ID {
                let slot = (c.concept_id - BG_COND_BASE_ID) as usize;
                if let Some((bg_cid, bg_src_id, bg_src_code)) = vocab.resolve_background(slot) {
                    (bg_cid, bg_src_id, Cow::Owned(bg_src_code.to_string()))
                } else {
                    let (sid, sval) = condition_source_mapping(c.concept_id, obs_day);
                    (c.concept_id, sid, Cow::Borrowed(sval))
                }
            } else if let Some((leaf_cid, leaf_src_id, leaf_src_code)) =
                vocab.scatter_anchor(c.concept_id, obs_day, rng)
            {
                if leaf_src_id != 0 {
                    (leaf_cid, leaf_src_id, Cow::Owned(leaf_src_code.to_string()))
                } else {
                    let (sid, sval) = condition_source_mapping(c.concept_id, obs_day);
                    (leaf_cid, sid, Cow::Borrowed(sval))
                }
            } else {
                let (sid, sval) = condition_source_mapping(c.concept_id, obs_day);
                (c.concept_id, sid, Cow::Borrowed(sval))
            };
        conditions.push(ConditionRec {
            concept_id: emitted_cid,
            start_day: obs_day,
            end_day: v_end,
            type_concept_id: cond_type,
            status_concept_id: if v_concept == VISIT_IP { STATUS_PRIMARY } else { STATUS_SECONDARY },
            provider_id: latent.provider_id,
            visit_local_idx: v_idx,
            visit_detail_local_idx: vd_idx,
            source_concept_id: src_id,
            source_value: src_val.clone(),
        });
        if c.is_chronic {
            active_chronic_observed.push((obs_day, emitted_cid, src_id, src_val));
        }
        oracle_onsets.push(OracleOnsetRec {
            pathway: c.pathway,
            concept_id: c.concept_id,
            true_onset_day: c.onset_day,
            first_observed_day: Some(obs_day),
        });

        // Acuity-driven MNAR diagnostic labs & procedures (Agniel 2018 timing/frequency signal)
        let has_htn = has_cond_by(COND_HTN, obs_day);
        let has_t2dm = has_cond_by(COND_T2DM, obs_day);
        let has_ckd = has_cond_by(COND_CKD, obs_day);
        let is_ip = v_concept == VISIT_IP || v_concept == VISIT_ER;
        match c.concept_id {
            COND_GIBLEED => {
                emit_lab(LAB_HGB, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, true, false, false, rng);
                emit_lab(LAB_CREAT, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, true, false, false, rng);
                procedures.push(ProcedureRec {
                    concept_id: PROC_ENDOSCOPY,
                    start_day: obs_day,
                    end_day: obs_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_AMI => {
                emit_lab(LAB_TROPONIN, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, false, true, false, rng);
                emit_lab(LAB_CREAT, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, false, true, false, rng);
                procedures.push(ProcedureRec {
                    concept_id: PROC_ECG,
                    start_day: obs_day,
                    end_day: obs_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_AFIB => {
                procedures.push(ProcedureRec {
                    concept_id: PROC_ECG,
                    start_day: obs_day,
                    end_day: obs_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_PNEUMONIA | COND_SEPSIS => {
                emit_lab(LAB_CRP, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, false, false, true, rng);
                emit_lab(LAB_CREAT, obs_day, v_idx, is_ip, has_htn, has_t2dm, has_ckd, false, false, true, rng);
            }
            _ => {}
        }
    }

    // 2. Project treatments into realistic refill series + anchored outpatient visits
    for t in &latent.treatments {
        oracle_treatments.push(OracleTreatmentRec {
            pathway: t.pathway,
            drug_concept_id: t.drug_concept_id,
            ingredient_concept_id: t.ingredient_concept_id,
            index_day: t.start_day,
            true_propensity: t.true_propensity,
            true_log_hr: t.true_log_hr,
        });

        let mut cur_day = t.start_day;
        if cur_day < obs_periods[0].start_day && t.stop_day > obs_periods[0].start_day {
            cur_day = obs_periods[0].start_day + (rng.next_u64() % 30) as i32;
        }
        let max_fills = 18_usize;
        let mut fills = 0_usize;
        while cur_day <= t.stop_day && fills < max_fills {
            let Some((_, p_end)) = containing_period(&obs_periods, cur_day) else {
                // Advance to next spell if any
                if let Some(next_p) = obs_periods.iter().find(|p| p.start_day > cur_day) {
                    cur_day = next_p.start_day;
                    continue;
                }
                break;
            };
            let supply = t.days_supply.max(1);
            let exp_end = (cur_day + supply - 1).min(p_end).max(cur_day);
            let actual_days = (exp_end - cur_day + 1).max(1);
            let (v_idx, _) = add_visit(VISIT_OP, cur_day, 0, p_end);
            drugs.push(DrugRec {
                concept_id: t.drug_concept_id,
                ingredient_concept_id: t.ingredient_concept_id,
                start_day: cur_day,
                end_day: exp_end,
                type_concept_id: drug_type,
                refills: if fills == 0 { 3 } else { 0 },
                quantity: f64::from(actual_days),
                days_supply: actual_days,
                provider_id: latent.provider_id,
                visit_local_idx: v_idx,
            });
            fills += 1;
            // Refill spacing governed by adherence_pdc (occasionally creating >30d era gaps)
            let gap = if rng.next_bernoulli(latent.adherence_pdc) {
                (rng.next_u64() % 8) as i32 - 2
            } else {
                12 + (rng.next_u64() % 38) as i32
            };
            cur_day = (cur_day + supply + gap).max(cur_day + 7);
        }
    }

    // 3. Routine outpatient wellness/monitoring visits + vitals/labs + smoking/alcohol observations
    for p in &obs_periods {
        let mut cur = p.start_day + 15 + (rng.next_u64() % 180) as i32;
        let mut n_routine = 0_usize;
        while cur <= p.end_day && n_routine < 6 {
            let (v_idx, _) = add_visit(VISIT_OP, cur, 0, p.end_day);
            // Re-record active chronic diagnoses on routine follow-up visits (realistic
            // occurrence-to-era multiplicity & supports 2-diagnosis confirmation cohorts like AFib)
            for (first_day, ch_cid, ch_src_id, ch_src_val) in &active_chronic_observed {
                if cur > *first_day && cur - *first_day <= 1_460 && rng.next_bernoulli(0.55) {
                    conditions.push(ConditionRec {
                        concept_id: *ch_cid,
                        start_day: cur,
                        end_day: cur,
                        type_concept_id: cond_type,
                        status_concept_id: STATUS_SECONDARY,
                        provider_id: latent.provider_id,
                        visit_local_idx: v_idx,
                        visit_detail_local_idx: None,
                        source_concept_id: *ch_src_id,
                        source_value: ch_src_val.clone(),
                    });
                }
            }
            let has_htn = has_cond_by(COND_HTN, cur);
            let has_t2dm = has_cond_by(COND_T2DM, cur);
            let has_ckd = has_cond_by(COND_CKD, cur);

            emit_lab(LAB_BMI, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            emit_lab(LAB_SBP, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            emit_lab(LAB_DBP, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);

            if has_t2dm || rng.next_bernoulli(0.35) {
                emit_lab(LAB_HBA1C, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            }
            if has_ckd || has_htn || has_t2dm || rng.next_bernoulli(0.40) {
                emit_lab(LAB_EGFR, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
                emit_lab(LAB_CREAT, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            }
            if rng.next_bernoulli(0.45) {
                emit_lab(LAB_LDL, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
                emit_lab(LAB_HGB, cur, v_idx, false, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            }
            if n_routine == 0 {
                procedures.push(ProcedureRec {
                    concept_id: PROC_EXAM,
                    start_day: cur,
                    end_day: cur,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
                let smoker = if latent.u[3] + 0.3 * latent.deprivation > 0.65 {
                    "Current smoker"
                } else if latent.u[3] > -0.2 {
                    "Former smoker"
                } else {
                    "Never smoker"
                };
                observations.push(ObservationRec {
                    concept_id: OBS_SMOKING,
                    day: cur,
                    type_concept_id: cond_type,
                    value_as_number: None,
                    value_as_string: Some(smoker),
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
                observations.push(ObservationRec {
                    concept_id: OBS_ALCOHOL,
                    day: cur,
                    type_concept_id: cond_type,
                    value_as_number: Some(((latent.u[2] + 1.5).max(0.0) * 3.0).round()),
                    value_as_string: None,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            n_routine += 1;
            let step = (270.0 + rng.next_exponential() * 240.0 * (-0.2 * latent.care_seeking).exp())
                .clamp(90.0, 730.0) as i32;
            cur += step;
        }
    }

    // 3b. Agniel (2018) MNAR lab ordering intensity in EHR (frailty & pre-mortality acuity panels)
    if spec.site.observation_mode == "open_world_encounter" {
        let acuity = (0.65 * latent.u[4] + 0.45 * latent.u[0] + 0.35 * latent.u[1]).clamp(-2.0, 4.0);
        let extra_panels = if latent.true_death_day.is_some() {
            3 + ((acuity.max(0.0) * 1.8) as usize).min(5)
        } else if acuity > 0.35 {
            1 + ((acuity * 1.1) as usize).min(4)
        } else {
            0
        };
        if extra_panels > 0 {
            let p_ref = &obs_periods[obs_periods.len() - 1];
            let anchor_end = latent
                .true_death_day
                .map(|dd| dd.min(p_ref.end_day))
                .unwrap_or(p_ref.end_day);
            for k in 0..extra_panels {
                let offset = 7 + (k as i32) * 28 + (rng.next_u64() % 21) as i32;
                let day = (anchor_end - offset).clamp(p_ref.start_day, p_ref.end_day);
                let (v_idx, _) = add_visit(VISIT_ER, day, 0, p_ref.end_day);
                let has_htn = has_cond_by(COND_HTN, day);
                let has_t2dm = has_cond_by(COND_T2DM, day);
                let has_ckd = has_cond_by(COND_CKD, day);
                emit_lab(LAB_CREAT, day, v_idx, true, has_htn, has_t2dm, has_ckd, false, false, false, rng);
                emit_lab(LAB_HGB, day, v_idx, true, has_htn, has_t2dm, has_ckd, false, false, false, rng);
                emit_lab(LAB_CRP, day, v_idx, true, has_htn, has_t2dm, has_ckd, false, false, false, rng);
            }
        }
    }

    // 4. Open-world EHR mode: tighten observation_period to observed encounter span if encounters exist
    if spec.site.observation_mode == "open_world_encounter" && !visits.is_empty() {
        let min_v = visits.iter().map(|v| v.start_day).min().unwrap_or(obs_periods[0].start_day);
        let max_v = visits.iter().map(|v| v.end_day).max().unwrap_or(obs_periods[0].end_day);
        obs_periods = vec![ObsPeriodRec {
            start_day: min_v,
            end_day: max_v.max(min_v),
            period_type_concept_id: TYPE_EHR,
        }];
    }

    // 5. Inline per-patient 30-day persistence eras in L1 cache
    let condition_eras = build_condition_eras(&conditions);
    let drug_eras = build_drug_eras(&drugs);

    ObservedPerson {
        latent,
        obs_periods,
        observed_death_day,
        visits,
        visit_details,
        conditions,
        condition_eras,
        drugs,
        drug_eras,
        measurements,
        observations,
        procedures,
        oracle_onsets,
        oracle_treatments,
    }
}
