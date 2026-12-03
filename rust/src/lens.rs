//! Layer 2: Healthcare-system `SiteProfile` observation lens + inline era materialization.
//!
//! Projects a Layer-1 `LatentPerson` through the configured `SiteProfileSpec`
//! (`gp`, `claims`, `ehr`, `linked`), producing strictly FK-valid, chronologically ordered
//! OMOP CDM v5.4/v5.5 clinical records and inline 30-day persistence eras.

use std::borrow::Cow;

use rustc_hash::FxHashMap;

use crate::biology::{
    EventSeverity, LatentPerson, BG_COND_BASE_ID, COND_AFIB, COND_AMI, COND_ANXIETY, COND_ASTHMA,
    COND_CAD, COND_CHF, COND_CKD, COND_COPD, COND_COVID19, COND_DEMENTIA, COND_DEPRESSION,
    COND_DIAB_NEPHRO, COND_DIAB_NEURO, COND_DIAB_RETINO, COND_GIBLEED, COND_HTN, COND_HYPERLIPID,
    COND_INFLUENZA, COND_INSOMNIA, COND_LIVER, COND_MALIGNANCY, COND_NAUSEA, COND_OA,
    COND_PEPTIC_ULCER, COND_PNEUMONIA, COND_PVD, COND_RA, COND_SEPSIS, COND_STROKE, COND_T2DM,
    DAYS_PER_YEAR, DRUG_AMLODIPINE, DRUG_AMOXICILLIN, DRUG_ASPIRIN, DRUG_ATORVASTATIN,
    DRUG_EMPAGLIFLOZIN, DRUG_FUROSEMIDE, DRUG_GLIPIZIDE, DRUG_LISINOPRIL, DRUG_METFORMIN,
    DRUG_METOPROLOL, DRUG_OMEPRAZOLE, DRUG_SEMAGLUTIDE, DRUG_SITAGLIPTIN, GENDER_FEMALE,
};
use crate::calendar::{parse_iso_date, ymd_to_days};
use crate::hazards::sigmoid;
use crate::ou_labs::{det_day_normal, exp_relax, TAU_LDL_DAYS, TAU_SBP_DAYS};
use crate::rng::{FeatureTag, Pcg64, StreamDomain};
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
pub const TYPE_INPATIENT_MAR: i32 = 32818;
pub const TYPE_EHR_ENCOUNTER: i32 = 32827;
pub const TYPE_EHR_RX: i32 = 32838;
pub const TYPE_LAB: i32 = 32856;
pub const TYPE_PHARMACY_CLAIM: i32 = 32869;

pub const STATUS_PRIMARY: i32 = 32902;
pub const STATUS_SECONDARY: i32 = 32908;

// Verified real Athena SNOMED Procedures & LOINC Observations (synced with `_core_data.py`)
pub const PROC_EXAM: i32 = 4036803;
pub const PROC_ECG: i32 = 4163951;
pub const PROC_ENDOSCOPY: i32 = 4294382;

pub const OBS_SMOKING: i32 = 43054909; // LOINC 72166-2 Tobacco smoking status
pub const OBS_SMOKER_NEVER: i32 = 45879404; // LOINC LA18978-9 Never smoker
pub const OBS_SMOKER_FORMER: i32 = 45883458; // LOINC LA15920-4 Former smoker
pub const OBS_SMOKER_CURRENT: i32 = 45881517; // LOINC LA18976-3 Current every day smoker
pub const OBS_ALCOHOL: i32 = 648994; // LOINC 111840-5 Alcohol use

// Background anti-hypertensive RxNorm ingredient IDs for biomarker drug effects
const ING_HCTZ: i32 = 974166;
const ING_LOSARTAN: i32 = 1367500;

// Verified LOINC measurements + UCUM units + normal reference ranges (synced with `_core_data.py`)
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
const LAB_EGFR: LabMeta = LabMeta { concept_id: 1619025, unit_id: 720870, unit_src: "mL/min/(173.10*-2.m2)", loinc_code: "98979-8", range_low: 60.0, range_high: 120.0 };
const LAB_CREAT: LabMeta = LabMeta { concept_id: 3016723, unit_id: 8840, unit_src: "mg/dL", loinc_code: "2160-0", range_low: 0.6, range_high: 1.2 };
const LAB_LDL: LabMeta = LabMeta { concept_id: 3028288, unit_id: 8840, unit_src: "mg/dL", loinc_code: "13457-7", range_low: 50.0, range_high: 100.0 };
const LAB_HGB: LabMeta = LabMeta { concept_id: 3000963, unit_id: 8713, unit_src: "g/dL", loinc_code: "718-7", range_low: 12.0, range_high: 17.5 };
const LAB_CRP: LabMeta = LabMeta { concept_id: 3020460, unit_id: 8751, unit_src: "mg/L", loinc_code: "1988-5", range_low: 0.0, range_high: 5.0 };
const LAB_TROPONIN: LabMeta = LabMeta { concept_id: 36306105, unit_id: 8725, unit_src: "ng/L", loinc_code: "89579-7", range_low: 0.0, range_high: 19.0 };

/// Verified real Athena 2026-10b active ICD-10-CM / ICD-9-CM source mappings matching
/// `src/omopsim/vocab/_core_data.py`. Returns `0` when an anchor has no direct same-level
/// Athena ICD Maps-to target (so `condition_source_concept_id` never contradicts `Maps to`).
fn condition_source_mapping(concept_id: i32, day: i32, icd_switch_day: i32) -> (i32, &'static str) {
    let use_icd9 = day < icd_switch_day;
    let (id10, code10, id9, code9) = match concept_id {
        COND_HTN => (35207668, "I10", 44821949, "401.9"),
        COND_T2DM => (35206882, "E11.9", 44836914, "250.00"),
        COND_DIAB_NEPHRO => (45591027, "E11.21", 0, "250.40"),
        COND_DIAB_RETINO => (0, "E11.319", 0, "250.50"),
        COND_DIAB_NEURO => (0, "E11.40", 0, "250.60"),
        COND_HYPERLIPID => (35207065, "E78.5", 44827629, "272.4"),
        COND_CKD => (35209279, "N18.9", 44836035, "585.9"),
        COND_CAD => (0, "I25.10", 44830080, "414.01"),
        COND_AMI => (1326588, "I21.9", 44835928, "410.90"),
        COND_CHF => (35207793, "I50.9", 44827796, "428.9"),
        COND_PVD => (35207860, "I73.9", 44835959, "443.9"),
        COND_AFIB => (45576876, "I48.91", 44821957, "427.31"),
        COND_STROKE => (35207821, "I63.9", 0, "434.91"),
        COND_OA => (45586894, "M19.90", 44831489, "715.90"),
        COND_PEPTIC_ULCER => (35208227, "K27.9", 44825505, "533"),
        COND_GIBLEED => (35208414, "K92.2", 44819812, "578.9"),
        COND_DEPRESSION => (0, "F32.9", 0, "296.20"),
        COND_ANXIETY => (35207173, "F41.9", 0, "300.00"),
        COND_INSOMNIA => (45571810, "G47.00", 44829292, "780.52"),
        COND_NAUSEA => (45534429, "R11.0", 44831591, "787.02"),
        COND_COPD => (35208025, "J44.9", 44829013, "496"),
        COND_ASTHMA => (45572171, "J45.998", 44821988, "493.90"),
        COND_INFLUENZA => (45581845, "J11.89", 44832419, "487.8"),
        COND_COVID19 => (702953, "U07.1", 0, "U07.1"),
        COND_PNEUMONIA => (35207956, "J18.9", 44829009, "486"),
        COND_SEPSIS => (35205553, "A41.9", 44820254, "995.91"),
        COND_DEMENTIA => (45538000, "F03.90", 44831083, "294.20"),
        COND_MALIGNANCY => (1567632, "C80", 44827567, "199.1"),
        COND_LIVER => (0, "K76.9", 0, "571.8"),
        COND_RA => (35208753, "M06.9", 44831487, "714.0"),
        // 25 Verified Disjoint Negative Controls
        139099 => (35208582, "L60.0", 44834958, "703.0"),
        40568467 => (1569811, "L82", 44821097, "702.1"),
        374375 => (45576813, "H61.20", 44834702, "380.4"),
        81151 => (45546040, "S93.409A", 44820150, "845.00"),
        373478 => (35207566, "H52.4", 44833487, "367.4"),
        134438 => (35208481, "L25.9", 44821092, "692.9"),
        257007 => (45591555, "J30.9", 44835974, "477.9"),
        4002650 => (1114418, "M67.A09", 0, "728.71"),
        81878 => (45576843, "H81.10", 44821940, "386.11"),
        194133 => (766412, "M54.50", 44819973, "724.2"),
        260139 => (35207966, "J20.9", 44833597, "466.0"),
        380094 => (45605567, "G56.00", 44834640, "354.0"),
        140673 => (35206859, "E03.9", 0, "244.9"),
        436070 => (35206992, "E55.9", 44829893, "268.9"),
        318800 => (1569558, "K21", 44822019, "530.81"),
        75860 => (45601182, "K59.00", 44827875, "564.00"),
        376382 => (45547738, "G44.209", 44836987, "307.81"),
        318736 => (45600786, "G43.909", 44825342, "346.90"),
        81902 => (35209324, "N39.0", 44820980, "599.0"),
        379019 => (35207530, "H10.9", 44830033, "372.30"),
        372328 => (45581732, "H66.90", 44831215, "382.9"),
        133141 => (35205808, "B35.3", 44822853, "110.4"),
        139900 => (35208543, "L50.9", 44833802, "708.9"),
        440358 => (0, "D17.9", 44832175, "214.9"),
        195562 => (1569665, "K64.9", 44831267, "455.6"),
        crate::sccs::DEFAULT_SCCS_OUTCOME_CONCEPT => (0, "K72.90", 0, "570"),
        374_022 => (0, "G81.90", 0, "342.90"),
        c if c >= BG_COND_BASE_ID => (0, "BG_CODE", 0, "BG_CODE"),
        _ => (0, "UNMAPPED", 0, "UNMAPPED"),
    };
    if use_icd9 {
        (id9, code9)
    } else {
        (id10, code10)
    }
}

// ---------------------------------------------------------------------------
// Per-person projected OMOP CDM v5.4/v5.5 records (using local visit indices)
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
    pub start_sec: i32,
    pub end_sec: i32,
    pub visit_type_concept_id: i32,
    pub provider_id: i64,
    pub care_site_id: i64,
    /// Anchor condition concept ID that initiated this hospitalization (persisted directly
    /// on the visit so GP delayed-discharge OP coding never erases the IP primary anchor).
    pub primary_anchor_cid: Option<i32>,
    /// Layer-1 biological onset day of the primary hospitalization anchor condition.
    pub primary_onset_day: Option<i32>,
    /// If the index hospitalization diagnosis was reverse-miscoded, records its mimic offset
    /// so any 30-day readmission remains consistent with `reverse_miscode_fn`.
    pub primary_mimic_offset: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct VisitDetailRec {
    pub visit_local_idx: usize,
    pub visit_detail_concept_id: i32,
    pub start_day: i32,
    pub end_day: i32,
    pub start_sec: i32,
    pub end_sec: i32,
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
    /// Oracle provenance: canonical anchor targeted by this row (`concept_id` for true codes).
    pub target_anchor_concept_id: i32,
    /// Oracle provenance: true iff this coded condition corresponds to a genuine biological event.
    pub is_tp: bool,
    /// Oracle provenance: biological onset day of the matched true event (`None` for rule-out FPs).
    pub matched_onset_day: Option<i32>,
    /// Oracle provenance category (`true_positive`, `chronic_repeat`, `rule_out_fp`, etc.).
    pub source_kind: &'static str,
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
    pub visit_local_idx: Option<usize>,
    pub visit_detail_local_idx: Option<usize>,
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
    pub time_of_day_sec: i32,
    pub type_concept_id: i32,
    pub value_as_number: Option<f64>,
    pub unit_concept_id: Option<i32>,
    pub range_low: Option<f64>,
    pub range_high: Option<f64>,
    pub provider_id: i64,
    pub visit_local_idx: usize,
    pub visit_detail_local_idx: Option<usize>,
    pub source_value: &'static str,
    pub unit_source_value: Option<&'static str>,
}

#[derive(Clone, Debug)]
pub struct ObservationRec {
    pub concept_id: i32,
    pub day: i32,
    pub type_concept_id: i32,
    pub value_as_number: Option<f64>,
    pub value_as_string: Option<&'static str>,
    pub value_as_concept_id: Option<i32>,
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
    pub pathway: Cow<'static, str>,
    pub concept_id: i32,
    pub true_onset_day: i32,
    pub recognition_day: i32,
    pub first_observed_day: Option<i32>,
}

#[derive(Clone, Debug)]
pub struct OracleTreatmentRec {
    pub pathway: Cow<'static, str>,
    pub drug_concept_id: i32,
    pub ingredient_concept_id: i32,
    pub index_day: i32,
    pub stop_day: i32,
    pub true_propensity: Option<f64>,
    pub true_log_hr: f64,
}

/// Complete observed OMOP CDM v5.4/v5.5 + Oracle projection for a single patient.
#[derive(Clone, Debug)]
pub struct ObservedPerson {
    pub latent: LatentPerson,
    pub obs_periods: Vec<ObsPeriodRec>,
    pub emit_payer_plan: bool,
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

/// Deferred measurement request sorted strictly chronologically before OU sampling.
#[derive(Clone, Copy)]
struct PendingLab {
    lab: LabMeta,
    day: i32,
    time_of_day_sec: i32,
    visit_local_idx: usize,
    visit_detail_local_idx: Option<usize>,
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

/// Sample strictly causal non-overlapping observation period spells in `[cal_start, cal_end]`.
///
/// ZERO future-death leakage: spell start dates and loss-to-follow-up durations are sampled
/// strictly from `[cal_start, cal_end]` WITHOUT EVER reading `latent.true_death_day`! Only
/// AFTER a spell's start and planned end are chosen is administrative/mortality censoring
/// applied forward in time (`end = planned_end.min(dd)`), and re-enrollment spells only
/// begin if the patient is still alive on `start2` (exact independent left truncation).
fn sample_observation_periods(
    latent: &LatentPerson,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    rng: &mut Pcg64,
) -> Vec<ObsPeriodRec> {
    let base_min_start = cal_start.max(latent.birth_day);
    let period_type = match spec.site.observation_mode.as_str() {
        "enrollment" => TYPE_CLAIM,
        _ => TYPE_EHR,
    };
    if cal_end <= base_min_start {
        return vec![ObsPeriodRec {
            start_day: base_min_start,
            end_day: base_min_start,
            period_type_concept_id: period_type,
        }];
    }
    let death_day = latent.true_death_day;
    // Optional strictly causal staggered entry: draw entry date unconditionally from
    // `[base_min_start, cal_end - 180]` WITHOUT reading `death_day`; if the patient died
    // before their independent entry date, return empty `Vec` (true left truncation, zero leak!).
    let min_start = if spec.site.staggered_entry_fraction > 0.0 {
        let stagger_max = (cal_end - 180).max(base_min_start);
        if stagger_max > base_min_start && rng.next_bernoulli(spec.site.staggered_entry_fraction) {
            let span = (i64::from(stagger_max) - i64::from(base_min_start)) as f64;
            base_min_start.saturating_add((rng.next_uniform_open01() * span) as i32)
        } else {
            base_min_start
        }
    } else {
        base_min_start
    };
    if death_day.is_some_and(|dd| dd < min_start) {
        return Vec::new();
    }
    // Use strictly calendar span (NEVER `true_death_day`!) to draw start & LTFU durations
    let cal_span_days = (i64::from(cal_end) - i64::from(min_start)).max(1) as f64;
    let target_days = (spec.site.median_obs_years * DAYS_PER_YEAR).clamp(30.0, 36_525.0);
    let ltfu_mult = (-spec.site.ltfu_frailty_slope * latent.u[4])
        .clamp(-15.0, 15.0)
        .exp();
    let eff_target = (target_days * ltfu_mult).clamp(30.0, 73_050.0);

    let mut periods = Vec::with_capacity(2);

    if spec.site.observation_mode == "enrollment" {
        // Claims-style closed enrollment spells with forward-in-time churn & re-enrollment
        let min_dur = 60.0_f64.min(cal_span_days);
        let dur1 = (eff_target * (0.40 + 0.90 * rng.next_exponential()))
            .clamp(min_dur, cal_span_days) as i32;
        let planned_end1 = (min_start.saturating_add(dur1)).min(cal_end);
        let died_in_spell1 = death_day.is_some_and(|dd| dd <= planned_end1);
        let end1 = death_day.map_or(planned_end1, |dd| planned_end1.min(dd)).max(min_start);
        periods.push(ObsPeriodRec {
            start_day: min_start,
            end_day: end1,
            period_type_concept_id: period_type,
        });
        // Independent forward-in-time re-enrollment spell if alive at `start2`
        if !died_in_spell1 && planned_end1 < cal_end - 180 && rng.next_bernoulli(0.32) {
            let gap = 45 + (rng.next_uniform_open01() * 300.0) as i32;
            let start2 = planned_end1.saturating_add(gap);
            if start2 <= cal_end && death_day.is_none_or(|dd| dd >= start2) {
                let rem_span = (i64::from(cal_end) - i64::from(start2)).max(1) as f64;
                let dur2 = (eff_target * (0.40 + 0.90 * rng.next_exponential()))
                    .clamp(60.0_f64.min(rem_span), rem_span) as i32;
                let planned_end2 = (start2.saturating_add(dur2)).min(cal_end);
                let end2 = death_day.map_or(planned_end2, |dd| planned_end2.min(dd)).max(start2);
                periods.push(ObsPeriodRec {
                    start_day: start2,
                    end_day: end2,
                    period_type_concept_id: period_type,
                });
            }
        }
    } else if spec.site.observation_mode == "linked_registry" {
        // Linked national registry: full longitudinal follow-up from calendar start
        let max_dur = (cal_span_days * 2.0).max(1.0);
        let min_dur = 180.0_f64.min(max_dur);
        let dur = (eff_target * (0.55 + 0.95 * rng.next_exponential()))
            .clamp(min_dur, max_dur) as i32;
        let planned_end = (min_start.saturating_add(dur)).min(cal_end);
        let end = death_day.map_or(planned_end, |dd| planned_end.min(dd)).max(min_start);
        periods.push(ObsPeriodRec {
            start_day: min_start,
            end_day: end,
            period_type_concept_id: period_type,
        });
    } else {
        // GP registration or EHR baseline catchment window starting strictly at `min_start`
        let max_dur = (cal_span_days * 1.5).max(1.0);
        let min_dur = 90.0_f64.min(max_dur);
        let dur = (eff_target * (0.35 + 0.85 * rng.next_exponential()))
            .clamp(min_dur, max_dur) as i32;
        let planned_end = (min_start.saturating_add(dur)).min(cal_end);
        let end = death_day.map_or(planned_end, |dd| planned_end.min(dd)).max(min_start);
        periods.push(ObsPeriodRec {
            start_day: min_start,
            end_day: end,
            period_type_concept_id: period_type,
        });
    }

    // Apply `truncate_lookback_days` causally across ALL modes by capping each spell's
    // maximum span forward from its start date (NEVER reading `true_death_day` to shift start!).
    if let Some(trunc) = spec.site.quirks.truncate_lookback_days {
        let t_days = i64::from(trunc);
        for p in &mut periods {
            let cap_end = (i64::from(p.start_day) + t_days).min(i64::from(cal_end)) as i32;
            p.end_day = p.end_day.min(cap_end).max(p.start_day);
        }
    }

    periods
}

/// Inline 30-day persistence `condition_era` builder (`s <= cur_e + 30`).
fn build_condition_eras(conditions: &[ConditionRec]) -> Vec<ConditionEraRec> {
    let mut grouped: FxHashMap<i32, Vec<(i32, i32)>> = FxHashMap::default();
    for c in conditions {
        grouped
            .entry(c.concept_id)
            .or_default()
            .push((c.start_day, c.end_day));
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

/// Inline 30-day persistence `drug_era` builder (`s <= cur_e + 30`, matching OHDSI & `condition_era`).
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
            // Standard OHDSI 30-day persistence window (`next_start <= prev_end + 30`)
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
/// Tracks zero-mean continuous-time OU residuals `R(t)` around time-varying mean `mu(t)`
/// (including causal disease AND medication effects):
/// `R(t) = R_prev * exp(-theta * dt) + sd_stat * sqrt(1 - exp(-2*theta*dt)) * Z`,
/// `Y(t) = mu(t) + R(t)`.
///
/// Because `PendingLab` records are sorted strictly chronologically before evaluation and
/// driven by the biological RNG stream, within-person residuals exhibit genuine positive
/// continuous-time OU autocorrelation AND identical underlying physiology across sites.
/// Exact race-free CKD-EPI 2021 creatinine equation (Inker et al., NEJM 2021).
#[inline]
fn ckd_epi_2021(scr_mg_dl: f64, age_years: f64, female: bool) -> f64 {
    let (kappa, alpha, sex_mult) = if female {
        (0.7, -0.241, 1.012)
    } else {
        (0.9, -0.302, 1.000)
    };
    let ratio = (scr_mg_dl / kappa).max(1e-4);
    142.0 * ratio.min(1.0).powf(alpha) * ratio.max(1.0).powf(-1.200) * 0.9938_f64.powf(age_years) * sex_mult
}

/// Deterministic SplitMix64 mixing helper for site-invariant OU Brownian bridge draws.
#[inline]
fn det_standard_normal(seed: u64, person_id: i64, tag: u64, day: i32) -> f64 {
    #[inline]
    fn sm64(mut z: u64) -> u64 {
        z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    let h = seed
        ^ (person_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ tag.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ ((day as i64 as u64).wrapping_mul(0x94D0_49BB_1331_11EB));
    let w1 = sm64(h);
    let w2 = sm64(w1);
    const INV_2_53: f64 = 1.0 / ((1_u64 << 53) as f64);
    let u1 = (((w1 >> 11) as f64) + 0.5) * INV_2_53;
    let u2 = (((w2 >> 11) as f64) + 0.5) * INV_2_53;
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

/// Site-invariant continuous-time Ornstein-Uhlenbeck biomarker field.
///
/// Pre-generates exact stationary continuous-time OU trajectories on a fixed 30-day biological
/// knot grid using strictly the biological RNG stream (`bio_lab_rng`) independent of any site's
/// visit or lab-ordering schedule, then evaluates in-between days via conditionally independent
/// stationary OU Brownian bridges. Consequently, projecting the same latent patient through `gp`,
/// `claims`, `ehr`, and `linked` yields the **exact same underlying biological biomarker value**
/// on any shared `(person_id, lab_concept_id, day)` (including acute inflammatory/cardiac/anemia
/// shifts driven purely by latent clinical state at `day`), with exact stationary OU marginals
/// and cross-knot covariance `sd_stat^2 * exp(-theta * |t - s|)`.
struct BioOuField {
    seed: u64,
    person_id: i64,
    cal_start: i32,
    knots: [Vec<f64>; 7],
}

const OU_KNOT_STEP_DAYS: i32 = 30;
const OU_SLOT_PARAMS: [(f64, f64); 7] = [
    (0.25, 2.2),  // 0: BMI
    (0.75, 8.5),  // 1: SBP
    (0.75, 5.2),  // 2: DBP
    (0.55, 0.45), // 3: HbA1c
    (0.35, 0.16), // 4: Creatinine / eGFR (shared log-Scr renal state)
    (0.50, 16.0), // 5: LDL
    (0.85, 0.85), // 6: Hemoglobin
];

impl BioOuField {
    fn new(
        seed: u64,
        person_id: i64,
        cal_start: i32,
        cal_end: i32,
        bio_lab_rng: &mut Pcg64,
    ) -> Self {
        let n_knots = ((cal_end - cal_start).max(0) / OU_KNOT_STEP_DAYS) as usize + 2;
        let dt_yr = f64::from(OU_KNOT_STEP_DAYS) / DAYS_PER_YEAR;
        let knots = std::array::from_fn(|slot| {
            let (theta, sd_stat) = OU_SLOT_PARAMS[slot];
            let phi = (-theta * dt_yr).exp();
            let step_sd = sd_stat * (1.0 - phi * phi).max(0.0).sqrt();
            let mut v = Vec::with_capacity(n_knots);
            let mut x = sd_stat * bio_lab_rng.next_standard_normal();
            v.push(x);
            for _ in 1..n_knots {
                x = x * phi + step_sd * bio_lab_rng.next_standard_normal();
                v.push(x);
            }
            v
        });
        Self {
            seed,
            person_id,
            cal_start,
            knots,
        }
    }

    #[inline]
    fn slot(concept_id: i32) -> Option<usize> {
        match concept_id {
            3038553 => Some(0), // BMI
            3004249 => Some(1), // SBP
            3012888 => Some(2), // DBP
            3004410 => Some(3), // HbA1c
            3016723 => Some(4), // Creatinine (log-Scr OU slot)
            1619025 => Some(4), // eGFR (CKD-EPI 2021 derived from shared log-Scr)
            3028288 => Some(5), // LDL
            3000963 => Some(6), // Hemoglobin
            _ => None,
        }
    }

    #[inline]
    fn residual(&self, slot: usize, day: i32) -> f64 {
        let knots = &self.knots[slot];
        let offset = (day - self.cal_start).max(0);
        let k = (offset / OU_KNOT_STEP_DAYS) as usize;
        if k + 1 >= knots.len() {
            return *knots.last().unwrap_or(&0.0);
        }
        let dt1 = offset - (k as i32) * OU_KNOT_STEP_DAYS;
        if dt1 == 0 {
            return knots[k];
        }
        let dt2 = OU_KNOT_STEP_DAYS - dt1;
        let (theta, sd_stat) = OU_SLOT_PARAMS[slot];
        let p1 = (-theta * (f64::from(dt1) / DAYS_PER_YEAR)).exp();
        let p2 = (-theta * (f64::from(dt2) / DAYS_PER_YEAR)).exp();
        let p12 = p1 * p2;
        let denom = (1.0 - p12 * p12).max(1e-12);
        let x0 = knots[k];
        let x1 = knots[k + 1];
        let cond_mean = (p1 * (1.0 - p2 * p2) * x0 + p2 * (1.0 - p1 * p1) * x1) / denom;
        let cond_sd = sd_stat * ((1.0 - p1 * p1) * (1.0 - p2 * p2) / denom).max(0.0).sqrt();
        let z = det_standard_normal(
            self.seed,
            self.person_id,
            0x0001_0000_0000_0000 | (slot as u64),
            day,
        );
        cond_mean + cond_sd * z
    }

    #[inline]
    fn sbp_value(
        &self,
        latent: &LatentPerson,
        day: i32,
        age: f64,
        has_htn: bool,
        on_bp_drug: bool,
    ) -> f64 {
        let mu = 122.0
            + 8.5 * latent.u[0]
            + 0.35 * (age - 50.0)
            + if has_htn { 18.0 } else { 0.0 }
            - if on_bp_drug { 12.0 } else { 0.0 };
        (mu + self.residual(1, day)).clamp(75.0, 230.0)
    }

    #[inline]
    fn scr_value(
        &self,
        latent: &LatentPerson,
        day: i32,
        age: f64,
        female: bool,
        has_ckd: bool,
    ) -> f64 {
        let base_ln_scr = (if female { -0.25 } else { -0.02 })
            + 0.0055 * (age - 40.0).max(0.0)
            + 0.14 * latent.u[1]
            + if has_ckd { 0.58 } else { 0.0 };
        (base_ln_scr + self.residual(4, day)).exp().clamp(0.35, 11.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn sample(
        &self,
        lab: LabMeta,
        latent: &LatentPerson,
        day: i32,
        has_htn: bool,
        has_t2dm: bool,
        has_ckd: bool,
        has_gibleed: bool,
        has_ami: bool,
        has_inf: bool,
        on_bp_drug: bool,
        on_metformin: bool,
        on_dm2_drug: bool,
        on_statin: bool,
    ) -> f64 {
        let age = ((i64::from(day) - i64::from(latent.birth_day)) as f64 / DAYS_PER_YEAR).max(1.0);
        let female = latent.gender_concept_id == GENDER_FEMALE;

        // Acute positive-skewed inflammatory/cardiac biomarkers (site-invariant per day,
        // driven purely by latent clinical onset state rather than encounter ordering flags)
        if lab.concept_id == LAB_CRP.concept_id {
            let z = det_standard_normal(self.seed, self.person_id, lab.concept_id as u64, day);
            let base = 1.5
                + 1.2 * latent.u[3].max(0.0)
                + if has_inf { 68.0 } else { 0.0 };
            let raw = (base + (base * 0.25 + 1.0) * z.abs()).clamp(0.1, 350.0);
            return (raw * 100.0).round() / 100.0;
        }
        if lab.concept_id == LAB_TROPONIN.concept_id {
            // High-sensitivity Troponin I in ng/L (LOINC 89579-7; normal 0-19 ng/L; AMI 180-3500 ng/L)
            let z = det_standard_normal(self.seed, self.person_id, lab.concept_id as u64, day);
            let raw = if has_ami {
                450.0 + 380.0 * z.abs()
            } else {
                5.0 + 4.5 * z.abs()
            }
            .clamp(1.0, 25_000.0);
            return (raw * 100.0).round() / 100.0;
        }

        let resid = match Self::slot(lab.concept_id) {
            Some(slot) => self.residual(slot, day),
            None => det_standard_normal(self.seed, self.person_id, lab.concept_id as u64, day),
        };

        let raw = match lab.concept_id {
            3038553 => {
                let mu = 26.2
                    + 3.2 * latent.u[0]
                    + if has_t2dm { 2.5 } else { 0.0 }
                    + 0.04 * (age - 50.0);
                mu + resid
            }
            3004249 => self.sbp_value(latent, day, age, has_htn, on_bp_drug),
            3012888 => {
                let mu = 76.0
                    + 4.5 * latent.u[0]
                    + if has_htn { 9.5 } else { 0.0 }
                    - if on_bp_drug { 6.0 } else { 0.0 };
                let sbp = self.sbp_value(latent, day, age, has_htn, on_bp_drug);
                (mu + resid).clamp(45.0, 135.0).min((sbp - 20.0).max(40.0))
            }
            3004410 => {
                let mu = 5.35
                    + 0.32 * latent.u[0]
                    + if has_t2dm { 2.10 } else { 0.0 }
                    - if on_metformin { 0.90 } else { 0.0 }
                    - if on_dm2_drug { 0.50 } else { 0.0 };
                mu + resid
            }
            3016723 => self.scr_value(latent, day, age, female, has_ckd),
            1619025 => {
                let scr = self.scr_value(latent, day, age, female, has_ckd);
                ckd_epi_2021(scr, age, female)
            }
            3028288 => {
                let mu = 112.0 + 22.0 * latent.u[0] - if on_statin { 35.0 } else { 0.0 };
                mu + resid
            }
            3000963 => {
                let mu = (if female { 13.3 } else { 14.8 })
                    - 0.45 * latent.u[4]
                    - if has_gibleed { 3.8 } else { 0.0 };
                mu + resid
            }
            _ => 0.5 * (lab.range_low + lab.range_high) + resid,
        };

        let clamped = match lab.concept_id {
            3038553 => raw.clamp(14.0, 62.0),
            3004249 => raw.clamp(75.0, 230.0),
            3012888 => raw.clamp(40.0, 135.0),
            3004410 => raw.clamp(3.8, 15.0),
            1619025 => raw.clamp(5.0, 150.0),
            3016723 => raw.clamp(0.35, 11.0),
            3028288 => raw.clamp(30.0, 290.0),
            3000963 => raw.clamp(5.0, 20.0),
            _ => raw,
        };
        (clamped * 100.0).round() / 100.0
    }
}

#[allow(clippy::too_many_arguments)]
fn push_visit(
    visits: &mut Vec<VisitRec>,
    v_concept: i32,
    start: i32,
    dur_days: i32,
    p_end: i32,
    visit_type: i32,
    provider_id: i64,
    care_site_id: i64,
) -> (usize, i32) {
    let end = (start + dur_days).min(p_end).max(start);
    // OP visits cover clinic hours 08:00-17:00; acute ED/IP/ICU visits cover full 24h [00:00, 23:59:59]
    let (start_sec, end_sec) = if v_concept == VISIT_OP {
        (28_800, 61_200)
    } else {
        (0, 86_399)
    };
    let idx = visits.len();
    visits.push(VisitRec {
        visit_concept_id: v_concept,
        start_day: start,
        end_day: end,
        start_sec,
        end_sec,
        visit_type_concept_id: visit_type,
        provider_id,
        care_site_id,
        primary_anchor_cid: None,
        primary_onset_day: None,
        primary_mimic_offset: None,
    });
    (idx, end)
}

/// Sample realistic time-of-day in seconds strictly inside the linked visit's timestamp bounds:
/// routine OP clinic hours (`08:00-16:30`) vs acute ED/IP off-hours (`00:30-06:00` / `19:30-23:30`).
#[inline]
fn sample_lab_time_sec(is_acute: bool, rng: &mut Pcg64) -> i32 {
    if is_acute && rng.next_bernoulli(0.60) {
        if rng.next_bernoulli(0.55) {
            // Early morning / overnight ED/inpatient (00:30 - 06:00)
            1_800 + (rng.next_u64() % 19_800) as i32
        } else {
            // Late evening (19:30 - 23:30)
            70_200 + (rng.next_u64() % 14_400) as i32
        }
    } else {
        // Routine clinic hours (08:00 - 16:30), strictly within OP visit [08:00, 17:00]
        28_800 + (rng.next_u64() % 30_600) as i32
    }
}

/// Project a `LatentPerson` through Layer 2 (`SiteProfileSpec`) into OMOP CDM v5.4/v5.5 records.
pub fn project_to_omop(
    latent: LatentPerson,
    spec: &SimulationSpec,
    vocab: &VocabIndex,
    cal_start: i32,
    cal_end: i32,
    bio_lab_rng: &mut Pcg64,
    rng: &mut Pcg64,
) -> ObservedPerson {
    let local_pid_u64 = latent.person_id as u64;
    let v2 = spec.dgp_version >= 2;
    let mk_site = |tag: FeatureTag| {
        Pcg64::for_person_feature(spec.seed, local_pid_u64, StreamDomain::SiteObservation, tag)
    };
    if v2 {
        *rng = mk_site(FeatureTag::SiteObsPeriods);
    }
    let mut obs_periods = sample_observation_periods(&latent, spec, cal_start, cal_end, rng);

    let is_claims = spec.site.observation_mode == "enrollment";
    let is_linked = spec.site.observation_mode == "linked_registry";
    let is_ehr = spec.site.observation_mode == "open_world_encounter";
    let emit_payer_plan = is_claims || is_linked;

    // Left-truncated before staggered entry: patient died prior to independent site enrollment.
    // Emit zero CDM records while preserving complete Layer-1 Oracle records (zero leakage!).
    if obs_periods.is_empty() {
        let oracle_onsets = latent
            .conditions
            .iter()
            .map(|c| OracleOnsetRec {
                pathway: c.pathway.clone(),
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                recognition_day: c.recognition_day,
                first_observed_day: None,
            })
            .collect();
        let oracle_treatments = latent
            .treatments
            .iter()
            .map(|t| OracleTreatmentRec {
                pathway: t.pathway.clone(),
                drug_concept_id: t.drug_concept_id,
                ingredient_concept_id: t.ingredient_concept_id,
                index_day: t.start_day,
                stop_day: t.stop_day,
                true_propensity: t.true_propensity,
                true_log_hr: t.true_log_hr,
            })
            .collect();
        return ObservedPerson {
            latent,
            obs_periods,
            emit_payer_plan,
            observed_death_day: None,
            visits: Vec::new(),
            visit_details: Vec::new(),
            conditions: Vec::new(),
            condition_eras: Vec::new(),
            drugs: Vec::new(),
            drug_eras: Vec::new(),
            measurements: Vec::new(),
            observations: Vec::new(),
            procedures: Vec::new(),
            oracle_onsets,
            oracle_treatments,
        };
    }

    let icd_switch_day = spec
        .site
        .icd_transition_date
        .as_deref()
        .and_then(|s| parse_iso_date(s).ok())
        .unwrap_or_else(|| ymd_to_days(2015, 10, 1));
    let coding_gran = spec.site.coding_granularity;
    let site_shocks: Vec<(i32, i32, f64, f64)> = spec
        .site
        .calendar_shocks
        .iter()
        .filter_map(|sh| {
            let s = parse_iso_date(&sh.start_date).ok()?;
            let e = parse_iso_date(&sh.end_date).ok()?;
            Some((s, e, sh.visit_rate_multiplier, sh.ascertainment_multiplier))
        })
        .collect();
    let shock_at = |day: i32| -> (f64, f64) {
        if site_shocks.is_empty() {
            return (1.0, 1.0);
        }
        let mut vm = 1.0;
        let mut am = 1.0;
        for &(s, e, v, a) in &site_shocks {
            if day >= s && day <= e {
                vm *= v;
                am *= a;
            }
        }
        (vm, am)
    };

    let cond_type = if is_claims { TYPE_CLAIM } else { TYPE_EHR };
    let visit_type = if is_claims { TYPE_CLAIM } else { TYPE_EHR_ENCOUNTER };
    let drug_type = if is_claims { TYPE_PHARMACY_CLAIM } else { TYPE_EHR_RX };

    // Determine observed death capture (only if true_death_day falls inside an observation period)
    if v2 {
        *rng = mk_site(FeatureTag::SiteDeath);
    }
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

    // Clamp observation periods so no clinical event ever exceeds observed_death_day
    if let Some(dd) = observed_death_day {
        for p in &mut obs_periods {
            if p.end_day > dd {
                p.end_day = dd;
            }
        }
        obs_periods.retain(|p| p.start_day <= p.end_day);
        if obs_periods.is_empty() {
            let s = cal_start.max(latent.birth_day).min(dd);
            obs_periods.push(ObsPeriodRec {
                start_day: s,
                end_day: dd,
                period_type_concept_id: if is_claims { TYPE_CLAIM } else { TYPE_EHR },
            });
        }
    }

    let mut visits: Vec<VisitRec> = Vec::with_capacity(16);
    let mut visit_details: Vec<VisitDetailRec> = Vec::with_capacity(4);
    let mut conditions: Vec<ConditionRec> = Vec::with_capacity(16);
    let mut drugs: Vec<DrugRec> = Vec::with_capacity(24);
    let mut pending_labs: Vec<PendingLab> = Vec::with_capacity(32);
    let mut observations: Vec<ObservationRec> = Vec::with_capacity(4);
    let mut procedures: Vec<ProcedureRec> = Vec::with_capacity(8);
    let mut oracle_onsets: Vec<OracleOnsetRec> = Vec::with_capacity(latent.conditions.len());
    let mut oracle_treatments: Vec<OracleTreatmentRec> =
        Vec::with_capacity(latent.treatments.len());

    // Track IP pneumonia visits so Sepsis links to the SAME hospitalization stay
    let mut ip_pneum_visits: Vec<(i32, usize, i32)> = Vec::new(); // (p_day, v_idx, p_end)

    // Pre-collect primary treatment initiation days for optional `day0_outcome_leakage_prob` quirk
    let primary_tx_starts: Vec<i32> = latent
        .treatments
        .iter()
        .filter(|t| matches!(t.pathway.as_ref(), "oa_nsaid_gibleed" | "afib_stroke"))
        .map(|t| t.start_day)
        .collect();

    // -----------------------------------------------------------------------
    // 1. Project clinical conditions + anchored visits + acute procedures/labs
    // -----------------------------------------------------------------------
    let mc = &spec.site.misclassification;
    let mut site_cond_rng = mk_site(FeatureTag::SiteConditions);
    let mut site_nc_rng = mk_site(FeatureTag::SiteNegativeControlConditions);
    let mut site_bg_rng = mk_site(FeatureTag::SiteBackgroundConditions);
    let mut site_mc_rng = mk_site(FeatureTag::SiteMisclassification);
    let mut site_sccs_rng = mk_site(FeatureTag::SiteSccs);
    let mut site_custom_tco_rng = mk_site(FeatureTag::SiteCustomTco);
    let mut active_chronic_observed: Vec<(i32, i32, i32, i32, i32, Cow<'static, str>)> = Vec::new();
    for c in &latent.conditions {
        let crng: &mut Pcg64 = if !v2 {
            rng
        } else if c.pathway.as_ref() == "background_cloud" {
            &mut site_bg_rng
        } else if c.pathway.as_ref() == "negative_control" {
            &mut site_nc_rng
        } else if c.pathway.as_ref() == "sccs" {
            &mut site_sccs_rng
        } else if c.pathway.starts_with("custom_tco") {
            &mut site_custom_tco_rng
        } else {
            &mut site_cond_rng
        };
        let mut obs_day = c.recognition_day;

        // Pre-existing chronic conditions diagnosed before registration are recorded at an early
        // intake visit drawn unconditionally from [0, 90) (NEVER peeking at future obs_end/death;
        // `containing_period` below causally drops intakes scheduled after death or LTFU).
        if c.is_chronic && obs_day < obs_periods[0].start_day {
            let intake_offset = (crng.next_uniform_open01() * 90.0) as i32;
            obs_day = obs_periods[0].start_day.saturating_add(intake_offset);
        }

        // Optional ETL quirk: Day-0 outcome leakage stamps near-index acute outcomes onto tx start_day
        let mut leaked_day0 = false;
        if spec.site.quirks.day0_outcome_leakage_prob > 0.0
            && matches!(c.concept_id, COND_GIBLEED | COND_AMI | COND_STROKE)
        {
            if let Some(&tx_d) = primary_tx_starts
                .iter()
                .find(|&&td| c.onset_day > td && c.onset_day - td <= 30)
            {
                if containing_period(&obs_periods, tx_d).is_some()
                    && crng.next_bernoulli(spec.site.quirks.day0_outcome_leakage_prob)
                {
                    obs_day = tx_d;
                    leaked_day0 = true;
                }
            }
        }

        // Check observation period BEFORE applying hospital discharge lag so GP coding lag
        // NEVER silently deletes fatal acute inpatient events!
        let Some((_, p_end)) = containing_period(&obs_periods, obs_day) else {
            oracle_onsets.push(OracleOnsetRec {
                pathway: c.pathway.clone(),
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                recognition_day: c.recognition_day,
                first_observed_day: None,
            });
            continue;
        };

        // Keep hospital admission anchored at `admit_day` (NEVER shifted forward by discharge lag!).
        // Only the condition recording date (`cond_day`) shifts when discharge coding lag applies,
        // and Day-0 leaked outcomes are never shifted off Day 0.
        let admit_day = obs_day;
        let discharge_lag = if !leaked_day0
            && !c.is_chronic
            && matches!(c.severity, EventSeverity::Inpatient | EventSeverity::CriticalIcu)
            && spec.site.discharge_coding_lag_days > 0.0
        {
            (crng.next_exponential() * spec.site.discharge_coding_lag_days).min(45.0) as i32
        } else {
            0
        };

        // Ascertainment probability (care_seeking modulates outpatient/NC ascertainment!)
        let cs_mod = (0.15 * latent.care_seeking).clamp(-0.20, 0.15);
        let base_p_obs = match c.severity {
            EventSeverity::CriticalIcu | EventSeverity::Inpatient => 0.96,
            EventSeverity::Emergency => 0.90,
            EventSeverity::ChronicOutpatient => (0.88 + 0.5 * cs_mod).clamp(0.70, 0.97),
            EventSeverity::AcuteOutpatient => (0.80 + cs_mod).clamp(0.55, 0.95),
        };
        let (_, shock_asc_mult) = shock_at(admit_day);
        let mut p_obs = if mc.enabled {
            (base_p_obs * mc.ascertainment_scale).clamp(0.01, 0.999)
        } else {
            base_p_obs
        };
        if (shock_asc_mult - 1.0).abs() > 1e-12
            && matches!(
                c.severity,
                EventSeverity::ChronicOutpatient | EventSeverity::AcuteOutpatient
            )
        {
            p_obs = (p_obs * shock_asc_mult).clamp(0.01, 0.999);
        }
        if !crng.next_bernoulli(p_obs) {
            oracle_onsets.push(OracleOnsetRec {
                pathway: c.pathway.clone(),
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                recognition_day: c.recognition_day,
                first_observed_day: None,
            });
            continue;
        }

        // In GP registration mode (v2), a delayed hospital discharge letter arriving strictly
        // after `p_end` (transfer-out or death) is never received rather than clamped backward
        // onto `p_end` (eliminating future-death leakage onto delayed GP letters).
        if v2
            && spec.site.observation_mode == "registration"
            && discharge_lag > 0
            && admit_day.saturating_add(discharge_lag) > p_end
        {
            oracle_onsets.push(OracleOnsetRec {
                pathway: c.pathway.clone(),
                concept_id: c.concept_id,
                true_onset_day: c.onset_day,
                recognition_day: c.recognition_day,
                first_observed_day: None,
            });
            continue;
        }

        // Link Sepsis directly to its triggering Inpatient Pneumonia hospitalization via `admit_day`
        let linked_pneum_visit = if c.concept_id == COND_SEPSIS {
            ip_pneum_visits
                .iter()
                .rev()
                .find(|&&(pd, _, _)| admit_day >= pd && admit_day - pd <= 10)
                .copied()
        } else {
            None
        };

        let (v_concept, v_idx, v_end) = if let Some((_, pv_idx, pv_p_end)) = linked_pneum_visit {
            let new_end = (admit_day + 3 + (crng.next_u64() % 4) as i32)
                .min(pv_p_end)
                .max(visits[pv_idx].end_day);
            visits[pv_idx].end_day = new_end;
            // Truncate any prior ward `visit_detail` on this IP stay before the ICU transfer day
            // so Pneumonia ward and Sepsis ICU `visit_detail` spans never overlap, and clamp any
            // condition anchored to that ward `visit_detail` to stay inside `[vd.start_day, vd.end_day]`.
            for (prior_vd_idx, vd) in visit_details.iter_mut().enumerate().rev() {
                if vd.visit_local_idx == pv_idx && vd.end_day >= admit_day {
                    let clamped_end = (admit_day - 1).max(vd.start_day);
                    vd.end_day = clamped_end;
                    for cond in &mut conditions {
                        if cond.visit_detail_local_idx == Some(prior_vd_idx) {
                            if cond.start_day > clamped_end {
                                cond.visit_detail_local_idx = None;
                            } else if cond.end_day > clamped_end {
                                cond.end_day = clamped_end;
                            }
                        }
                    }
                }
            }
            (VISIT_IP, pv_idx, new_end)
        } else {
            let (vc, v_dur) = match c.severity {
                EventSeverity::CriticalIcu => (VISIT_IP, 4 + (crng.next_u64() % 6) as i32),
                EventSeverity::Inpatient => (VISIT_IP, 2 + (crng.next_u64() % 5) as i32),
                EventSeverity::Emergency => (VISIT_ER, 0),
                EventSeverity::ChronicOutpatient | EventSeverity::AcuteOutpatient => (VISIT_OP, 0),
            };
            let (vi, ve) = push_visit(
                &mut visits,
                vc,
                admit_day,
                v_dur,
                p_end,
                visit_type,
                latent.provider_id,
                latent.care_site_id,
            );
            if vc == VISIT_IP {
                visits[vi].primary_anchor_cid = Some(c.concept_id);
                visits[vi].primary_onset_day = Some(c.onset_day);
            }
            if c.concept_id == COND_PNEUMONIA && vc == VISIT_IP {
                ip_pneum_visits.push((admit_day, vi, p_end));
            }
            (vc, vi, ve)
        };

        let vd_idx = if matches!(c.severity, EventSeverity::Inpatient | EventSeverity::CriticalIcu)
        {
            let idx = visit_details.len();
            visit_details.push(VisitDetailRec {
                visit_local_idx: v_idx,
                visit_detail_concept_id: if c.severity == EventSeverity::CriticalIcu {
                    VISIT_ICU
                } else {
                    VISIT_IP
                },
                start_day: admit_day,
                end_day: v_end,
                start_sec: 0,
                end_sec: 86_399,
                visit_detail_type_concept_id: visit_type,
                provider_id: latent.provider_id,
                care_site_id: latent.care_site_id,
            });
            Some(idx)
        } else {
            None
        };

        // Determine coded condition date & linked visit:
        // - In GP mode, delayed hospital discharge letters are coded on `cond_day = admit_day + lag`
        //   (on a GP OP follow-up visit if after IP discharge, keeping every condition inside its visit!).
        // - In Claims / Linked modes, billing lag stays within the IP stay `[admit_day, v_end]`.
        let (cond_day, cond_end_day, cond_v_idx, cond_vd_idx) = if discharge_lag > 0 {
            if spec.site.observation_mode == "registration" {
                let delayed = (admit_day + discharge_lag).min(p_end);
                if delayed > v_end {
                    let (gp_vi, gp_ve) = push_visit(
                        &mut visits,
                        VISIT_OP,
                        delayed,
                        0,
                        p_end,
                        visit_type,
                        latent.provider_id,
                        latent.care_site_id,
                    );
                    (delayed, gp_ve, gp_vi, None)
                } else {
                    (delayed, v_end, v_idx, vd_idx)
                }
            } else {
                let delayed = (admit_day + discharge_lag).min(v_end);
                (delayed, v_end, v_idx, vd_idx)
            }
        } else {
            (admit_day, v_end, v_idx, vd_idx)
        };

        // Optional reverse miscoding (Layer-2 false negative): true acute event miscoded as a
        // non-NC mimic background concept (drawn strictly from `SiteMisclassification` substream).
        let mimic_offset: Option<usize> = if mc.enabled
            && mc.reverse_miscode_prob > 0.0
            && matches!(c.concept_id, COND_GIBLEED | COND_AMI | COND_STROKE | COND_PNEUMONIA)
            && site_mc_rng.next_bernoulli(mc.reverse_miscode_prob)
            && !(vocab.is_external() && vocab.background_len() == 0)
        {
            Some(match c.concept_id {
                COND_GIBLEED => 0,
                COND_AMI => 1,
                COND_STROKE => 2,
                _ => 3,
            })
        } else {
            None
        };

        // Resolve standard + source concepts (NEVER leak Tier-0 ICD IDs onto external Athena bundles!)
        let (emitted_cid, src_id, src_val): (i32, i32, Cow<'static, str>) =
            if let Some(moff) = mimic_offset {
                if vocab.is_external() {
                    let slot = vocab.background_len() - 1 - (moff % vocab.background_len());
                    if let Some((bg_cid, bg_src_id, bg_src_code)) =
                        vocab.resolve_background_at(slot, cond_day, icd_switch_day)
                    {
                        (bg_cid, bg_src_id, Cow::Owned(bg_src_code.to_string()))
                    } else {
                        (c.concept_id, 0, Cow::Borrowed("UNMAPPED"))
                    }
                } else {
                    (BG_COND_BASE_ID + 1190 + moff as i32, 0, Cow::Borrowed("MIMIC_CODE"))
                }
            } else if c.is_negative_control && vocab.is_external() {
                if let Some((nc_sid, nc_scode)) =
                    vocab.resolve_nc_source(c.concept_id, cond_day, icd_switch_day)
                {
                    (c.concept_id, nc_sid, Cow::Owned(nc_scode.to_string()))
                } else {
                    (c.concept_id, 0, Cow::Borrowed("UNMAPPED"))
                }
            } else if c.concept_id >= BG_COND_BASE_ID && !c.is_negative_control {
                let slot = (c.concept_id - BG_COND_BASE_ID) as usize;
                if let Some((bg_cid, bg_src_id, bg_src_code)) =
                    vocab.resolve_background_at(slot, cond_day, icd_switch_day)
                {
                    (bg_cid, bg_src_id, Cow::Owned(bg_src_code.to_string()))
                } else {
                    (c.concept_id, 0, Cow::Borrowed("BG_CODE"))
                }
            } else if let Some((leaf_cid, leaf_src_id, leaf_src_code)) =
                vocab.scatter_anchor(c.concept_id, cond_day, icd_switch_day, coding_gran, crng)
            {
                if leaf_src_id != 0 {
                    (leaf_cid, leaf_src_id, Cow::Owned(leaf_src_code.to_string()))
                } else if vocab.is_external() {
                    (leaf_cid, 0, Cow::Borrowed("UNMAPPED"))
                } else {
                    let (sid, sval) = condition_source_mapping(c.concept_id, cond_day, icd_switch_day);
                    (leaf_cid, sid, Cow::Borrowed(sval))
                }
            } else if vocab.is_external() {
                (c.concept_id, 0, Cow::Borrowed("UNMAPPED"))
            } else {
                let (sid, sval) = condition_source_mapping(c.concept_id, cond_day, icd_switch_day);
                (c.concept_id, sid, Cow::Borrowed(sval))
            };

        let (is_tp_rec, src_kind) = if mimic_offset.is_some() {
            if v_concept == VISIT_IP && visits[v_idx].primary_mimic_offset.is_none() {
                visits[v_idx].primary_mimic_offset = mimic_offset;
            }
            (false, "reverse_miscode_fn")
        } else if c.pathway.as_ref() == "background_cloud" {
            (true, "background")
        } else if c.is_negative_control {
            (true, "negative_control")
        } else {
            (true, "true_positive")
        };

        conditions.push(ConditionRec {
            concept_id: emitted_cid,
            start_day: cond_day,
            end_day: cond_end_day,
            type_concept_id: cond_type,
            status_concept_id: if visits[cond_v_idx].visit_concept_id == VISIT_IP {
                STATUS_PRIMARY
            } else {
                STATUS_SECONDARY
            },
            provider_id: latent.provider_id,
            visit_local_idx: cond_v_idx,
            visit_detail_local_idx: cond_vd_idx,
            source_concept_id: src_id,
            source_value: src_val.clone(),
            target_anchor_concept_id: c.concept_id,
            is_tp: is_tp_rec,
            matched_onset_day: Some(c.onset_day),
            source_kind: src_kind,
        });
        if c.is_chronic && is_tp_rec {
            active_chronic_observed.push((
                cond_day,
                c.onset_day,
                c.concept_id,
                emitted_cid,
                src_id,
                src_val,
            ));
        }
        oracle_onsets.push(OracleOnsetRec {
            pathway: c.pathway.clone(),
            concept_id: c.concept_id,
            true_onset_day: c.onset_day,
            recognition_day: c.recognition_day,
            first_observed_day: if is_tp_rec { Some(cond_day) } else { None },
        });

        // Acuity-driven diagnostic labs & procedures happen on `admit_day` inside the acute visit
        let is_ip_or_er = v_concept == VISIT_IP || v_concept == VISIT_ER;
        let t_sec = sample_lab_time_sec(is_ip_or_er, crng);
        match c.concept_id {
            COND_GIBLEED => {
                pending_labs.push(PendingLab {
                    lab: LAB_HGB,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
                pending_labs.push(PendingLab {
                    lab: LAB_CREAT,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
                procedures.push(ProcedureRec {
                    concept_id: PROC_ENDOSCOPY,
                    start_day: admit_day,
                    end_day: admit_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_AMI => {
                pending_labs.push(PendingLab {
                    lab: LAB_TROPONIN,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
                pending_labs.push(PendingLab {
                    lab: LAB_CREAT,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
                procedures.push(ProcedureRec {
                    concept_id: PROC_ECG,
                    start_day: admit_day,
                    end_day: admit_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_AFIB => {
                procedures.push(ProcedureRec {
                    concept_id: PROC_ECG,
                    start_day: admit_day,
                    end_day: admit_day,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            COND_PNEUMONIA | COND_SEPSIS => {
                pending_labs.push(PendingLab {
                    lab: LAB_CRP,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
                pending_labs.push(PendingLab {
                    lab: LAB_CREAT,
                    day: admit_day,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: vd_idx,
                });
            }
            _ => {}
        }
    }

    // -----------------------------------------------------------------------
    // 2. Project treatments into full-duration refill series (no artificial 18-fill cap;
    //    pharmacy refills do NOT spawn fake OP visits!)
    // -----------------------------------------------------------------------
    let mut site_tx_rng = mk_site(FeatureTag::SiteTreatments);
    let mut site_bg_tx_rng = mk_site(FeatureTag::SiteBackgroundTreatments);
    let mut site_dus_rng = mk_site(FeatureTag::SiteDus);
    let dus = &spec.clinical.drug_utilization;
    for t in &latent.treatments {
        let is_sccs_tx = t.pathway.as_ref() == "sccs";
        let trng: &mut Pcg64 = if !v2 {
            rng
        } else if t.pathway.as_ref() == "background" {
            &mut site_bg_tx_rng
        } else if is_sccs_tx {
            &mut site_sccs_rng
        } else if t.pathway.starts_with("custom_tco") {
            &mut site_custom_tco_rng
        } else {
            &mut site_tx_rng
        };
        oracle_treatments.push(OracleTreatmentRec {
            pathway: t.pathway.clone(),
            drug_concept_id: t.drug_concept_id,
            ingredient_concept_id: t.ingredient_concept_id,
            index_day: t.start_day,
            stop_day: t.stop_day,
            true_propensity: t.true_propensity,
            true_log_hr: t.true_log_hr,
        });

        // Use realistic DQD-safe nominal fills (`<= 60` days: 10/14/30/60d).
        // Nominal fills <= 60d never trigger DQD's >60d post-death plausibility alert while
        // NEVER peeking at or truncating to future `true_death_day` (zero future-death leakage!).
        let supply = if is_sccs_tx {
            t.days_supply.clamp(1, 60)
        } else if dus.enabled && t.days_supply >= 30 {
            let r = site_dus_rng.next_uniform_open01();
            if r < 0.12 {
                14
            } else if r < 0.65 {
                30
            } else {
                60
            }
        } else if t.days_supply >= 30 && trng.next_bernoulli(0.40) {
            60
        } else {
            t.days_supply.max(1)
        };

        // Optional DUS longitudinal dose titration (doubles daily tablet quantity post-titration)
        let titrate_day: Option<i32> = if dus.enabled && !is_sccs_tx {
            let p_tit = if t.ingredient_concept_id == DRUG_METFORMIN.1 {
                dus.metformin_titration_prob
            } else if t.ingredient_concept_id == DRUG_ATORVASTATIN.1 {
                dus.statin_titration_prob
            } else {
                0.0
            };
            if p_tit > 0.0 && site_dus_rng.next_bernoulli(p_tit) {
                let lag = (60.0 + site_dus_rng.next_exponential() * 90.0).clamp(45.0, 540.0) as i32;
                Some(t.start_day.saturating_add(lag))
            } else {
                None
            }
        } else {
            None
        };

        let mut cur_day = t.start_day;
        if cur_day < obs_periods[0].start_day && t.stop_day >= obs_periods[0].start_day {
            // Draw first observed refill offset unconditionally without clamping to `t.stop_day`
            // (never pulls refills backward onto future `true_death_day`!).
            let jitter = (trng.next_u64() % (supply.min(30) as u64)) as i32;
            cur_day = obs_periods[0].start_day.saturating_add(jitter);
        }

        let emitted_drug_cid = if vocab.is_external() {
            vocab
                .scatter_drug(t.ingredient_concept_id, trng)
                .unwrap_or(t.drug_concept_id)
        } else {
            t.drug_concept_id
        };

        // Emit full-duration refill series with nominal dispensed `days_supply` (<= 60)
        // NEVER truncated at future `true_death_day` or `p_end` (zero pre-death future-death leak!).
        let mut fills = 0_usize;
        while if t.stop_exclusive {
            cur_day < t.stop_day
        } else {
            cur_day <= t.stop_day
        } {
            let Some((_, p_end)) = containing_period(&obs_periods, cur_day) else {
                if let Some(next_p) = obs_periods.iter().find(|p| p.start_day > cur_day) {
                    cur_day = next_p.start_day;
                    continue;
                }
                break;
            };
            let exp_end = cur_day.saturating_add(supply - 1);

            // Initial Rx links ONLY to an existing visit containing `cur_day` (0-day tolerance);
            // subsequent pharmacy refills (and discrete SCCS pharmacy bursts) leave visit NULL if none.
            let v_opt = if fills == 0 {
                if let Some(existing_idx) = visits
                    .iter()
                    .position(|v| cur_day >= v.start_day && cur_day <= v.end_day)
                {
                    Some(existing_idx)
                } else if is_sccs_tx {
                    None
                } else {
                    let (vi, _) = push_visit(
                        &mut visits,
                        VISIT_OP,
                        cur_day,
                        0,
                        p_end,
                        visit_type,
                        latent.provider_id,
                        latent.care_site_id,
                    );
                    Some(vi)
                }
            } else {
                None
            };

            let dose_mult = if titrate_day.is_some_and(|td| cur_day >= td) {
                2.0
            } else {
                1.0
            };

            drugs.push(DrugRec {
                concept_id: emitted_drug_cid,
                ingredient_concept_id: t.ingredient_concept_id,
                start_day: cur_day,
                end_day: exp_end,
                type_concept_id: drug_type,
                refills: if fills == 0 && supply >= 30 { 3 } else { 0 },
                quantity: f64::from(supply) * dose_mult,
                days_supply: supply,
                provider_id: latent.provider_id,
                visit_local_idx: v_opt,
                visit_detail_local_idx: None,
            });
            fills += 1;

            if is_sccs_tx {
                break;
            }

            // Refill spacing governed by adherence_pdc (+ optional DUS stockpiling & gap noise)
            let gap = if dus.enabled
                && dus.stockpiling_prob > 0.0
                && site_dus_rng.next_bernoulli(dus.stockpiling_prob)
            {
                -(5 + (site_dus_rng.next_u64() % 8) as i32)
            } else if trng.next_bernoulli(latent.adherence_pdc) {
                (trng.next_u64() % 8) as i32 - 2
            } else {
                let raw_gap = 10 + (trng.next_u64() % 38) as i32;
                if dus.enabled {
                    (f64::from(raw_gap) * dus.gap_noise_scale).round().clamp(1.0, 120.0) as i32
                } else {
                    raw_gap
                }
            };
            cur_day = cur_day.saturating_add((supply + gap).max(7));
        }
    }

    // Helper: disease active at day
    let has_cond_by = |cid: i32, day: i32| -> bool {
        latent
            .conditions
            .iter()
            .any(|c| c.concept_id == cid && c.onset_day <= day)
    };

    // -----------------------------------------------------------------------
    // 3. Routine outpatient wellness/monitoring visits across full observation period
    // -----------------------------------------------------------------------
    if v2 {
        *rng = mk_site(FeatureTag::SiteWellness);
    }
    let mut recorded_baseline_obs = false;
    for p in &obs_periods {
        let mut cur = p.start_day + 15 + (rng.next_u64() % 180) as i32;
        while cur <= p.end_day {
            let (visit_shock_mult, _) = shock_at(cur);
            if !site_shocks.is_empty()
                && visit_shock_mult < 1.0
                && !rng.next_bernoulli(visit_shock_mult.clamp(0.0, 1.0))
            {
                let step = (270.0
                    + rng.next_exponential() * 220.0 * (-0.20 * latent.care_seeking).exp())
                    .clamp(90.0, 730.0) as i32;
                cur = cur.saturating_add(step);
                continue;
            }
            let (v_idx, _) = push_visit(
                &mut visits,
                VISIT_OP,
                cur,
                0,
                p.end_day,
                visit_type,
                latent.provider_id,
                latent.care_site_id,
            );
            // Re-record active chronic diagnoses across entire follow-up (re-resolving ICD-9 vs
            // ICD-10 source codes cleanly on every recording date `cur` across `icd_switch_day`!)
            for (first_day, true_onset, anchor_cid, ch_cid, ch_src_id, ch_src_val) in
                &active_chronic_observed
            {
                if cur > *first_day && rng.next_bernoulli(0.55) {
                    let (rep_src_id, rep_src_val): (i32, Cow<'static, str>) = if vocab.is_external()
                    {
                        match vocab.resolve_leaf_source(*anchor_cid, *ch_cid, cur, icd_switch_day) {
                            Some((sid, scode)) if sid != 0 => (sid, Cow::Owned(scode.to_string())),
                            Some(_) => (0, Cow::Borrowed("UNMAPPED")),
                            None => (*ch_src_id, ch_src_val.clone()),
                        }
                    } else {
                        let (sid, sval) = condition_source_mapping(*anchor_cid, cur, icd_switch_day);
                        (sid, Cow::Borrowed(sval))
                    };
                    conditions.push(ConditionRec {
                        concept_id: *ch_cid,
                        start_day: cur,
                        end_day: cur,
                        type_concept_id: cond_type,
                        status_concept_id: STATUS_SECONDARY,
                        provider_id: latent.provider_id,
                        visit_local_idx: v_idx,
                        visit_detail_local_idx: None,
                        source_concept_id: rep_src_id,
                        source_value: rep_src_val,
                        target_anchor_concept_id: *anchor_cid,
                        is_tp: true,
                        matched_onset_day: Some(*true_onset),
                        source_kind: "chronic_repeat",
                    });
                }
            }
            let has_htn = has_cond_by(COND_HTN, cur);
            let has_t2dm = has_cond_by(COND_T2DM, cur);
            let has_ckd = has_cond_by(COND_CKD, cur);
            let t_sec = sample_lab_time_sec(false, rng);

            for lab in [LAB_BMI, LAB_SBP, LAB_DBP] {
                pending_labs.push(PendingLab {
                    lab,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
            }
            if has_t2dm || rng.next_bernoulli(0.35) {
                pending_labs.push(PendingLab {
                    lab: LAB_HBA1C,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
            }
            if has_ckd || has_htn || has_t2dm || rng.next_bernoulli(0.45) {
                pending_labs.push(PendingLab {
                    lab: LAB_EGFR,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
                pending_labs.push(PendingLab {
                    lab: LAB_CREAT,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
            }
            if rng.next_bernoulli(0.50) {
                pending_labs.push(PendingLab {
                    lab: LAB_LDL,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
                pending_labs.push(PendingLab {
                    lab: LAB_HGB,
                    day: cur,
                    time_of_day_sec: t_sec,
                    visit_local_idx: v_idx,
                    visit_detail_local_idx: None,
                });
            }

            if !recorded_baseline_obs {
                recorded_baseline_obs = true;
                procedures.push(ProcedureRec {
                    concept_id: PROC_EXAM,
                    start_day: cur,
                    end_day: cur,
                    type_concept_id: cond_type,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
                // Stochastic smoking & alcohol assessment with standard LOINC value_as_concept_id
                let smoke_score =
                    latent.u[3] + 0.30 * latent.deprivation + 0.45 * rng.next_standard_normal();
                let (smoke_str, smoke_cid) = if smoke_score > 0.70 {
                    ("Current every day smoker", OBS_SMOKER_CURRENT)
                } else if smoke_score > -0.20 {
                    ("Former smoker", OBS_SMOKER_FORMER)
                } else {
                    ("Never smoker", OBS_SMOKER_NEVER)
                };
                observations.push(ObservationRec {
                    concept_id: OBS_SMOKING,
                    day: cur,
                    type_concept_id: cond_type,
                    value_as_number: None,
                    value_as_string: Some(smoke_str),
                    value_as_concept_id: Some(smoke_cid),
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
                let alc_drinks =
                    ((latent.u[2] + 1.5 + 0.65 * rng.next_standard_normal()).max(0.0) * 3.0)
                        .round()
                        .min(35.0);
                observations.push(ObservationRec {
                    concept_id: OBS_ALCOHOL,
                    day: cur,
                    type_concept_id: cond_type,
                    value_as_number: Some(alc_drinks),
                    value_as_string: None,
                    value_as_concept_id: None,
                    provider_id: latent.provider_id,
                    visit_local_idx: v_idx,
                });
            }
            let base_step =
                (270.0 + rng.next_exponential() * 220.0 * (-0.20 * latent.care_seeking).exp())
                    .clamp(90.0, 730.0);
            let step = if !site_shocks.is_empty() && visit_shock_mult > 1.0 {
                (base_step / visit_shock_mult).clamp(30.0, 730.0) as i32
            } else {
                base_step as i32
            };
            cur = cur.saturating_add(step);
        }
    }

    // -----------------------------------------------------------------------
    // 3b. Strictly CAUSAL Agniel (2018) MNAR lab ordering in EHR (`open_world_encounter`)
    //
    // ZERO peeking at `latent.true_death_day`! Driven purely by current physiological acuity
    // at day `t` (age(t), latent frailty u[0], u[1], u[4], and already-present chronic/acute
    // conditions <= t) via a forward-in-time non-homogeneous Poisson process with off-hours times.
    // -----------------------------------------------------------------------
    if v2 {
        *rng = mk_site(FeatureTag::SiteAgnielMnar);
    }
    if is_ehr {
        for p in &obs_periods {
            let mut cur = p.start_day + 14;
            let mut n_mnar = 0_usize;
            while cur <= p.end_day && n_mnar < 16 {
                let age_now =
                    ((i64::from(cur) - i64::from(latent.birth_day)) as f64 / DAYS_PER_YEAR).max(1.0);
                let age_std = (age_now - 50.0) / 18.0;
                let n_active_severe = latent
                    .conditions
                    .iter()
                    .filter(|c| {
                        c.onset_day <= cur
                            && matches!(
                                c.concept_id,
                                COND_CHF
                                    | COND_CKD
                                    | COND_MALIGNANCY
                                    | COND_DEMENTIA
                                    | COND_CAD
                                    | COND_AFIB
                                    | COND_AMI
                                    | COND_STROKE
                                    | COND_SEPSIS
                                    | COND_GIBLEED
                            )
                    })
                    .count() as f64;
                let acuity = 0.55 * latent.u[4]
                    + 0.40 * latent.u[0]
                    + 0.35 * latent.u[1]
                    + 0.55 * age_std
                    + 0.35 * n_active_severe.min(5.0);
                let annual_panel_rate = (0.28 * (0.75 * acuity).exp()).clamp(0.02, 5.0);
                let wait_days =
                    (rng.next_exponential() / annual_panel_rate * DAYS_PER_YEAR).clamp(21.0, 900.0)
                        as i32;
                cur = cur.saturating_add(wait_days);
                if cur > p.end_day {
                    break;
                }
                let is_er = rng.next_bernoulli(sigmoid(-0.8 + 0.5 * acuity));
                let (v_idx, _) = push_visit(
                    &mut visits,
                    if is_er { VISIT_ER } else { VISIT_OP },
                    cur,
                    0,
                    p.end_day,
                    visit_type,
                    latent.provider_id,
                    latent.care_site_id,
                );
                let t_sec = sample_lab_time_sec(is_er, rng);
                for lab in [LAB_CREAT, LAB_HGB, LAB_CRP] {
                    pending_labs.push(PendingLab {
                        lab,
                        day: cur,
                        time_of_day_sec: t_sec,
                        visit_local_idx: v_idx,
                        visit_detail_local_idx: None,
                    });
                }
                n_mnar += 1;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3c. Strictly CAUSAL Layer-2 rule-out / diagnostic workup false positives
    //
    // Attaches ONLY to existing outpatient/ER visits (never creating new visits so EHR
    // observation_period denominators remain invariant), conditioned strictly on history
    // `<= v_day` (NEVER peeking at future `oracle_disease_onset`), drawn purely from
    // `SiteMisclassification` substream, and never entering `active_chronic_observed`.
    // -----------------------------------------------------------------------
    if mc.enabled && mc.rule_out_fp_per_visit_prob > 0.0 {
        const RULE_OUT_CANDIDATES: [(i32, f64); 8] = [
            (COND_AMI, 35.0),
            (COND_STROKE, 35.0),
            (COND_GIBLEED, 18.0),
            (COND_AFIB, 40.0),
            (COND_CHF, 40.0),
            (COND_T2DM, 18.0),
            (COND_PNEUMONIA, 18.0),
            (COND_DEMENTIA, 55.0),
        ];
        // Sort visit indices chronologically for deterministic causal processing
        let mut eligible_visits: Vec<(i32, usize)> = visits
            .iter()
            .enumerate()
            .filter(|(_, v)| v.visit_concept_id == VISIT_OP || v.visit_concept_id == VISIT_ER)
            .map(|(idx, v)| (v.start_day, idx))
            .collect();
        eligible_visits.sort_unstable();

        // Precompute earliest latent/observed day per rule-out candidate in O(C) to avoid
        // O(V * C) inner scans inside the visit loop.
        let mut ro_earliest: [i32; 8] = [i32::MAX; 8];
        for c in &latent.conditions {
            for (k, &(cand_cid, _)) in RULE_OUT_CANDIDATES.iter().enumerate() {
                if c.concept_id == cand_cid && c.onset_day < ro_earliest[k] {
                    ro_earliest[k] = c.onset_day;
                }
            }
        }
        for c in &conditions {
            for (k, &(cand_cid, _)) in RULE_OUT_CANDIDATES.iter().enumerate() {
                if c.target_anchor_concept_id == cand_cid && c.start_day < ro_earliest[k] {
                    ro_earliest[k] = c.start_day;
                }
            }
        }

        for (v_day, v_idx) in eligible_visits {
            if !site_mc_rng.next_bernoulli(mc.rule_out_fp_per_visit_prob) {
                continue;
            }
            let age_now =
                ((i64::from(v_day) - i64::from(latent.birth_day)) as f64 / DAYS_PER_YEAR).max(0.0);
            let mut valid_cands: [(i32, usize); 8] = [(0, 0); 8];
            let mut n_valid = 0_usize;
            for (k, &(cand_cid, min_age)) in RULE_OUT_CANDIDATES.iter().enumerate() {
                if age_now < min_age {
                    continue;
                }
                // STRICTLY CAUSAL: exclude ONLY conditions already present at <= v_day
                // (NEVER inspect future onset_day > v_day!).
                if ro_earliest[k] > v_day {
                    valid_cands[n_valid] = (cand_cid, k);
                    n_valid += 1;
                }
            }
            if n_valid == 0 {
                continue;
            }
            let pick = (site_mc_rng.next_u64() as usize) % n_valid;
            let (cand_cid, cand_slot) = valid_cands[pick];
            if v_day < ro_earliest[cand_slot] {
                ro_earliest[cand_slot] = v_day;
            }
            let (fp_cid, fp_src_id, fp_src_val): (i32, i32, Cow<'static, str>) =
                if let Some((leaf_cid, leaf_src_id, leaf_src_code)) =
                    vocab.scatter_anchor(cand_cid, v_day, icd_switch_day, coding_gran, &mut site_mc_rng)
                {
                    if leaf_src_id != 0 {
                        (leaf_cid, leaf_src_id, Cow::Owned(leaf_src_code.to_string()))
                    } else if vocab.is_external() {
                        (leaf_cid, 0, Cow::Borrowed("UNMAPPED"))
                    } else {
                        let (sid, sval) = condition_source_mapping(cand_cid, v_day, icd_switch_day);
                        (leaf_cid, sid, Cow::Borrowed(sval))
                    }
                } else if vocab.is_external() {
                    (cand_cid, 0, Cow::Borrowed("UNMAPPED"))
                } else {
                    let (sid, sval) = condition_source_mapping(cand_cid, v_day, icd_switch_day);
                    (cand_cid, sid, Cow::Borrowed(sval))
                };
            conditions.push(ConditionRec {
                concept_id: fp_cid,
                start_day: v_day,
                end_day: v_day,
                type_concept_id: cond_type,
                status_concept_id: STATUS_SECONDARY,
                provider_id: latent.provider_id,
                visit_local_idx: v_idx,
                visit_detail_local_idx: None,
                source_concept_id: fp_src_id,
                source_value: fp_src_val,
                target_anchor_concept_id: cand_cid,
                is_tp: false,
                matched_onset_day: None,
                source_kind: "rule_out_fp",
            });
        }
    }

    // -----------------------------------------------------------------------
    // 3d. Opt-in Lean InpatientModule (`FeatureTag::SiteInpatient`)
    //
    // Builds directly on existing inpatient/ICU `visit_detail` stays:
    // - Inpatient Medication Administration Records (`drug_type_concept_id = 32818`, `days_supply = 1`)
    //   linked to both `visit_occurrence_id` and `visit_detail_id`.
    // - Lean daily inpatient labs (Creatinine, Hemoglobin, plus acute CRP / Troponin).
    // - Strictly forward-causal 30-day hospital readmission hazard (NEVER peeking at `true_death_day`!).
    // -----------------------------------------------------------------------
    let ip_cfg = &spec.site.inpatient;
    if ip_cfg.enabled && !visit_details.is_empty() {
        let mut ip_rng = mk_site(FeatureTag::SiteInpatient);
        // Snapshot primary inpatient stays before any readmission appends
        let mut primary_stays: Vec<(usize, usize, i32, i32, i32, bool, i32)> = Vec::new();
        for (vd_idx, vd) in visit_details.iter().enumerate() {
            let v_idx = vd.visit_local_idx;
            let v = &visits[v_idx];
            if v.visit_concept_id != VISIT_IP {
                continue;
            }
            let is_icu = vd.visit_detail_concept_id == VISIT_ICU;
            let anchor_cid = v.primary_anchor_cid.unwrap_or_else(|| {
                conditions
                    .iter()
                    .find(|c| c.visit_local_idx == v_idx && c.status_concept_id == STATUS_PRIMARY)
                    .map_or(COND_CHF, |c| c.target_anchor_concept_id)
            });
            primary_stays.push((
                v_idx,
                vd_idx,
                vd.start_day,
                vd.end_day,
                v.end_day,
                is_icu,
                anchor_cid,
            ));
        }
        primary_stays.sort_by_key(|&(_, _, s, e, _, _, _)| (e, s));

        #[allow(clippy::too_many_arguments)]
        fn enrich_ip_stay(
            v_idx: usize,
            vd_idx: usize,
            v_start: i32,
            v_end: i32,
            is_icu: bool,
            anchor_cid: i32,
            ip_mar: bool,
            ip_labs: bool,
            provider_id: i64,
            vocab: &VocabIndex,
            ip_rng: &mut Pcg64,
            drugs: &mut Vec<DrugRec>,
            pending_labs: &mut Vec<PendingLab>,
        ) {
            let capped_end = v_end.min(v_start.saturating_add(9));
            if ip_mar {
                let mar_bit = |ing_cid: i32| -> u8 {
                    if ing_cid == DRUG_ASPIRIN.1 {
                        1 << 0
                    } else if ing_cid == DRUG_METOPROLOL.1 {
                        1 << 1
                    } else if ing_cid == DRUG_OMEPRAZOLE.1 {
                        1 << 2
                    } else if ing_cid == DRUG_AMOXICILLIN.1 {
                        1 << 3
                    } else if ing_cid == DRUG_FUROSEMIDE.1 {
                        1 << 4
                    } else {
                        0
                    }
                };
                let mut seen_mar = [0u8; 10];
                for d in drugs.iter() {
                    if d.type_concept_id == TYPE_INPATIENT_MAR
                        && d.visit_local_idx == Some(v_idx)
                        && d.start_day >= v_start
                        && d.start_day <= capped_end
                    {
                        seen_mar[(d.start_day - v_start) as usize] |=
                            mar_bit(d.ingredient_concept_id);
                    }
                }
                let mar_drugs: &[(i32, i32)] = match anchor_cid {
                    COND_AMI => &[DRUG_ASPIRIN, DRUG_METOPROLOL],
                    COND_STROKE => &[DRUG_ASPIRIN],
                    COND_GIBLEED => &[DRUG_OMEPRAZOLE],
                    COND_PNEUMONIA | COND_SEPSIS => &[DRUG_AMOXICILLIN],
                    _ => &[DRUG_FUROSEMIDE],
                };
                for &(d_cid, ing_cid) in mar_drugs {
                    let bit = mar_bit(ing_cid);
                    let emitted_cid = if vocab.is_external() {
                        vocab.scatter_drug(ing_cid, ip_rng).unwrap_or(d_cid)
                    } else {
                        d_cid
                    };
                    for day in v_start..=capped_end {
                        let off = (day - v_start) as usize;
                        // Deduplicate MAR administrations per (visit, day, ingredient)
                        if (seen_mar[off] & bit) != 0 {
                            continue;
                        }
                        seen_mar[off] |= bit;
                        drugs.push(DrugRec {
                            concept_id: emitted_cid,
                            ingredient_concept_id: ing_cid,
                            start_day: day,
                            end_day: day,
                            type_concept_id: TYPE_INPATIENT_MAR,
                            refills: 0,
                            quantity: 1.0,
                            days_supply: 1,
                            provider_id,
                            visit_local_idx: Some(v_idx),
                            visit_detail_local_idx: Some(vd_idx),
                        });
                    }
                }
            }
            if ip_labs {
                let lab_bit = |cid: i32| -> u8 {
                    if cid == LAB_CREAT.concept_id {
                        1 << 0
                    } else if cid == LAB_HGB.concept_id {
                        1 << 1
                    } else if cid == LAB_CRP.concept_id {
                        1 << 2
                    } else if cid == LAB_TROPONIN.concept_id {
                        1 << 3
                    } else {
                        0
                    }
                };
                let mut seen_lab = [0u8; 10];
                for x in pending_labs.iter() {
                    if x.visit_local_idx == v_idx && x.day >= v_start && x.day <= capped_end {
                        seen_lab[(x.day - v_start) as usize] |= lab_bit(x.lab.concept_id);
                    }
                }
                for day in v_start..=capped_end {
                    let off = (day - v_start) as usize;
                    let t_sec = 19_800 + (ip_rng.next_u64() % 7_200) as i32; // 05:30-07:30 inpatient labs
                    if (seen_lab[off] & (1 << 0)) == 0 {
                        seen_lab[off] |= 1 << 0;
                        pending_labs.push(PendingLab {
                            lab: LAB_CREAT,
                            day,
                            time_of_day_sec: t_sec,
                            visit_local_idx: v_idx,
                            visit_detail_local_idx: Some(vd_idx),
                        });
                    }
                    if (seen_lab[off] & (1 << 1)) == 0 {
                        seen_lab[off] |= 1 << 1;
                        pending_labs.push(PendingLab {
                            lab: LAB_HGB,
                            day,
                            time_of_day_sec: t_sec,
                            visit_local_idx: v_idx,
                            visit_detail_local_idx: Some(vd_idx),
                        });
                    }
                    if (is_icu || matches!(anchor_cid, COND_PNEUMONIA | COND_SEPSIS))
                        && day > v_start
                        && (seen_lab[off] & (1 << 2)) == 0
                    {
                        seen_lab[off] |= 1 << 2;
                        pending_labs.push(PendingLab {
                            lab: LAB_CRP,
                            day,
                            time_of_day_sec: t_sec,
                            visit_local_idx: v_idx,
                            visit_detail_local_idx: Some(vd_idx),
                        });
                    }
                    if anchor_cid == COND_AMI
                        && day == v_start + 1
                        && (seen_lab[off] & (1 << 3)) == 0
                    {
                        seen_lab[off] |= 1 << 3;
                        pending_labs.push(PendingLab {
                            lab: LAB_TROPONIN,
                            day,
                            time_of_day_sec: t_sec,
                            visit_local_idx: v_idx,
                            visit_detail_local_idx: Some(vd_idx),
                        });
                    }
                }
            }
        }

        // Enrich all primary inpatient stays (using exact visit_detail bounds `[vd_start, vd_end]`)
        for &(v_idx, vd_idx, vd_start, vd_end, _, is_icu, anchor_cid) in &primary_stays {
            enrich_ip_stay(
                v_idx,
                vd_idx,
                vd_start,
                vd_end,
                is_icu,
                anchor_cid,
                ip_cfg.inpatient_mar_enabled,
                ip_cfg.daily_ip_labs_enabled,
                latent.provider_id,
                vocab,
                &mut ip_rng,
                &mut drugs,
                &mut pending_labs,
            );
        }

        // Strictly forward-causal 30-day hospital readmission hazard
        if ip_cfg.readmission_30d_enabled && ip_cfg.readmission_30d_rate_multiplier > 0.0 {
            let mut seen_v_idx: Vec<usize> = Vec::with_capacity(primary_stays.len());
            for &(v_idx, _, _, _, v_end, _, anchor_cid) in &primary_stays {
                if seen_v_idx.contains(&v_idx) {
                    continue;
                }
                seen_v_idx.push(v_idx);
                // Aggregate ICU exposure across ALL visit_details on `v_idx` (e.g. Pneumonia->Sepsis)
                let stay_had_icu = primary_stays
                    .iter()
                    .any(|&(sv, _, _, _, _, s_icu, _)| sv == v_idx && s_icu);
                let age_dis =
                    ((i64::from(v_end) - i64::from(latent.birth_day)) as f64 / DAYS_PER_YEAR - 60.0)
                        / 15.0;
                let has_chf_now = has_cond_by(COND_CHF, v_end);
                let has_ckd_now = has_cond_by(COND_CKD, v_end);
                let has_copd_now = has_cond_by(COND_COPD, v_end);
                let base_p = sigmoid(
                    -2.05
                        + 0.45 * latent.u[4]
                        + 0.35 * age_dis
                        + if has_chf_now { 0.55 } else { 0.0 }
                        + if has_ckd_now { 0.40 } else { 0.0 }
                        + if has_copd_now { 0.35 } else { 0.0 }
                        + if stay_had_icu { 0.45 } else { 0.0 },
                );
                let p_readmit = (base_p * ip_cfg.readmission_30d_rate_multiplier).clamp(0.0, 0.90);
                let will_readmit = ip_rng.next_bernoulli(p_readmit);
                // Sample lag unconditionally (zero future-death leakage!)
                let lag = (1 + (ip_rng.next_exponential() * 11.0) as i32).clamp(1, 30);
                if !will_readmit {
                    continue;
                }
                let r_start = v_end.saturating_add(lag);
                let Some((_, p_end)) = containing_period(&obs_periods, r_start) else {
                    continue;
                };
                let r_dur = 2 + (ip_rng.next_u64() % 4) as i32;
                // Check overlap ONLY against already-active IP visits on `r_start` (strictly
                // causal: NEVER peeks at future IP stays starting > `r_start`, and NEVER drops
                // `lag == 1` readmissions due to self `v_idx`!).
                let overlaps_active_ip = visits.iter().enumerate().any(|(other_idx, v)| {
                    other_idx != v_idx
                        && v.visit_concept_id == VISIT_IP
                        && v.start_day <= r_start
                        && r_start <= v.end_day
                });
                if overlaps_active_ip {
                    continue;
                }
                let (rv_idx, rv_end) = push_visit(
                    &mut visits,
                    VISIT_IP,
                    r_start,
                    r_dur,
                    p_end,
                    visit_type,
                    latent.provider_id,
                    latent.care_site_id,
                );
                let r_icu = stay_had_icu && ip_rng.next_bernoulli(0.25);
                let rvd_idx = visit_details.len();
                visit_details.push(VisitDetailRec {
                    visit_local_idx: rv_idx,
                    visit_detail_concept_id: if r_icu { VISIT_ICU } else { VISIT_IP },
                    start_day: r_start,
                    end_day: rv_end,
                    start_sec: 0,
                    end_sec: 86_399,
                    visit_detail_type_concept_id: visit_type,
                    provider_id: latent.provider_id,
                    care_site_id: latent.care_site_id,
                });
                let readmit_anchor = if has_chf_now { COND_CHF } else { anchor_cid };
                let index_mimic = if has_chf_now {
                    None
                } else {
                    visits[v_idx].primary_mimic_offset
                };
                let index_onset_day = if has_chf_now {
                    latent
                        .conditions
                        .iter()
                        .filter(|c| c.concept_id == COND_CHF && c.onset_day <= v_end)
                        .map(|c| c.onset_day)
                        .min()
                } else {
                    visits[v_idx].primary_onset_day
                };
                let (rcid, rsid, rsval, r_is_tp, r_matched_onset): (
                    i32,
                    i32,
                    Cow<'static, str>,
                    bool,
                    Option<i32>,
                ) = if let Some(moff) = index_mimic {
                    // Stay consistent with reverse-miscoded index hospitalization
                    let (mcid, msid, msval) = if vocab.is_external() {
                        if vocab.background_len() > 0 {
                            let slot = vocab.background_len() - 1 - (moff % vocab.background_len());
                            if let Some((bg_cid, bg_src_id, bg_src_code)) =
                                vocab.resolve_background_at(slot, r_start, icd_switch_day)
                            {
                                (bg_cid, bg_src_id, Cow::Owned(bg_src_code.to_string()))
                            } else {
                                (readmit_anchor, 0, Cow::Borrowed("UNMAPPED"))
                            }
                        } else {
                            (readmit_anchor, 0, Cow::Borrowed("UNMAPPED"))
                        }
                    } else {
                        (
                            BG_COND_BASE_ID + 1190 + moff as i32,
                            0,
                            Cow::Borrowed("MIMIC_CODE"),
                        )
                    };
                    (mcid, msid, msval, false, None)
                } else {
                    let (cid, sid, sval): (i32, i32, Cow<'static, str>) =
                        if let Some((leaf_cid, leaf_src_id, leaf_src_code)) = vocab.scatter_anchor(
                            readmit_anchor,
                            r_start,
                            icd_switch_day,
                            coding_gran,
                            &mut ip_rng,
                        ) {
                            if leaf_src_id != 0 {
                                (leaf_cid, leaf_src_id, Cow::Owned(leaf_src_code.to_string()))
                            } else if vocab.is_external() {
                                (leaf_cid, 0, Cow::Borrowed("UNMAPPED"))
                            } else {
                                let (sid, sval) = condition_source_mapping(
                                    readmit_anchor,
                                    r_start,
                                    icd_switch_day,
                                );
                                (leaf_cid, sid, Cow::Borrowed(sval))
                            }
                        } else if vocab.is_external() {
                            (readmit_anchor, 0, Cow::Borrowed("UNMAPPED"))
                        } else {
                            let (sid, sval) =
                                condition_source_mapping(readmit_anchor, r_start, icd_switch_day);
                            (readmit_anchor, sid, Cow::Borrowed(sval))
                        };
                    (cid, sid, sval, index_onset_day.is_some(), index_onset_day)
                };
                visits[rv_idx].primary_anchor_cid = Some(readmit_anchor);
                visits[rv_idx].primary_onset_day = r_matched_onset;
                visits[rv_idx].primary_mimic_offset = index_mimic;
                conditions.push(ConditionRec {
                    concept_id: rcid,
                    start_day: r_start,
                    end_day: rv_end,
                    type_concept_id: cond_type,
                    status_concept_id: STATUS_PRIMARY,
                    provider_id: latent.provider_id,
                    visit_local_idx: rv_idx,
                    visit_detail_local_idx: Some(rvd_idx),
                    source_concept_id: rsid,
                    source_value: rsval,
                    target_anchor_concept_id: readmit_anchor,
                    is_tp: r_is_tp,
                    matched_onset_day: r_matched_onset,
                    source_kind: "readmission_30d",
                });
                enrich_ip_stay(
                    rv_idx,
                    rvd_idx,
                    r_start,
                    rv_end,
                    r_icu,
                    readmit_anchor,
                    ip_cfg.inpatient_mar_enabled,
                    ip_cfg.daily_ip_labs_enabled,
                    latent.provider_id,
                    vocab,
                    &mut ip_rng,
                    &mut drugs,
                    &mut pending_labs,
                );
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. Chronological sort of visits, visit_details, and lab draws!
    //    Includes `start_sec`/`end_sec` so `preceding_visit_occurrence_id` and
    //    `preceding_visit_detail_id` NEVER point backward in `*_start_datetime`.
    // -----------------------------------------------------------------------
    let mut visit_order: Vec<usize> = (0..visits.len()).collect();
    visit_order.sort_by_key(|&i| {
        (
            visits[i].start_day,
            visits[i].start_sec,
            visits[i].end_day,
            visits[i].end_sec,
            visits[i].visit_concept_id,
        )
    });
    let mut old_to_new_v = vec![0_usize; visits.len()];
    let mut sorted_visits = Vec::with_capacity(visits.len());
    for (new_idx, &old_idx) in visit_order.iter().enumerate() {
        old_to_new_v[old_idx] = new_idx;
        sorted_visits.push(visits[old_idx].clone());
    }
    visits = sorted_visits;

    for vd in &mut visit_details {
        vd.visit_local_idx = old_to_new_v[vd.visit_local_idx];
    }
    let mut vdet_order: Vec<usize> = (0..visit_details.len()).collect();
    vdet_order.sort_by_key(|&i| {
        (
            visit_details[i].start_day,
            visit_details[i].start_sec,
            visit_details[i].end_day,
            visit_details[i].end_sec,
            visit_details[i].visit_local_idx,
        )
    });
    let mut old_to_new_vd = vec![0_usize; visit_details.len()];
    let mut sorted_vdet = Vec::with_capacity(visit_details.len());
    for (new_idx, &old_idx) in vdet_order.iter().enumerate() {
        old_to_new_vd[old_idx] = new_idx;
        sorted_vdet.push(visit_details[old_idx].clone());
    }
    visit_details = sorted_vdet;

    for c in &mut conditions {
        c.visit_local_idx = old_to_new_v[c.visit_local_idx];
        c.visit_detail_local_idx = c.visit_detail_local_idx.map(|i| old_to_new_vd[i]);
    }
    conditions.sort_by_key(|c| (c.start_day, c.visit_local_idx, c.concept_id));

    for dr in &mut drugs {
        dr.visit_local_idx = dr.visit_local_idx.map(|i| old_to_new_v[i]);
        dr.visit_detail_local_idx = dr.visit_detail_local_idx.map(|i| old_to_new_vd[i]);
    }
    drugs.sort_by_key(|d| (d.start_day, d.concept_id));

    for o in &mut observations {
        o.visit_local_idx = old_to_new_v[o.visit_local_idx];
    }
    observations.sort_by_key(|o| (o.day, o.concept_id));

    for pr in &mut procedures {
        pr.visit_local_idx = old_to_new_v[pr.visit_local_idx];
    }
    procedures.sort_by_key(|pr| (pr.start_day, pr.concept_id));

    // Sort ALL lab draws strictly chronologically before OU sampling
    // (SBP precedes DBP; Creatinine precedes eGFR so CKD-EPI 2021 uses same-day Scr!)
    for pl in &mut pending_labs {
        pl.visit_local_idx = old_to_new_v[pl.visit_local_idx];
        pl.visit_detail_local_idx = pl.visit_detail_local_idx.map(|i| old_to_new_vd[i]);
    }
    pending_labs.sort_by_key(|pl| {
        let priority = if pl.lab.concept_id == LAB_SBP.concept_id {
            0
        } else if pl.lab.concept_id == LAB_DBP.concept_id {
            1
        } else if pl.lab.concept_id == LAB_CREAT.concept_id {
            2
        } else if pl.lab.concept_id == LAB_EGFR.concept_id {
            3
        } else {
            4
        };
        (pl.day, pl.time_of_day_sec, pl.visit_local_idx, priority, pl.lab.concept_id)
    });

    if v2 {
        *rng = mk_site(FeatureTag::SiteLabs);
    }
    let legacy_ou_field = if latent.ou_chain.is_none() {
        Some(BioOuField::new(
            spec.seed,
            latent.person_id,
            cal_start,
            cal_end,
            bio_lab_rng,
        ))
    } else {
        None
    };
    let earliest_cond = |cid: i32| -> Option<i32> {
        latent
            .conditions
            .iter()
            .filter(|c| c.concept_id == cid)
            .map(|c| c.onset_day)
            .min()
    };
    let earliest_tx_any = |ings: &[i32]| -> Option<i32> {
        latent
            .treatments
            .iter()
            .filter(|t| ings.contains(&t.ingredient_concept_id))
            .map(|t| t.start_day)
            .min()
    };
    let htn_onset_opt = earliest_cond(COND_HTN);
    let t2dm_onset_opt = earliest_cond(COND_T2DM);
    let ckd_onset_opt = earliest_cond(COND_CKD);
    let bp_start_opt = if latent.ou_chain.is_some() {
        // Match `biology.rs` & `oracle_prep.rs` strictly: only `cardiometabolic_renal` HTN drugs
        // (never incidental background Losartan/HCTZ) drive adapted-OU SBP relaxation!
        latent
            .treatments
            .iter()
            .filter(|t| {
                t.pathway.as_ref() == "cardiometabolic_renal"
                    && matches!(
                        t.ingredient_concept_id,
                        x if x == DRUG_LISINOPRIL.1 || x == DRUG_AMLODIPINE.1
                    )
            })
            .map(|t| t.start_day)
            .min()
    } else {
        earliest_tx_any(&[DRUG_LISINOPRIL.1, DRUG_AMLODIPINE.1, ING_HCTZ, ING_LOSARTAN])
    };
    let met_start_opt = if latent.ou_chain.is_some() {
        latent
            .treatments
            .iter()
            .filter(|t| {
                t.pathway.as_ref() == "cardiometabolic_renal"
                    && t.ingredient_concept_id == DRUG_METFORMIN.1
            })
            .map(|t| t.start_day)
            .min()
    } else {
        earliest_tx_any(&[DRUG_METFORMIN.1])
    };
    let dm2_start_opt = if latent.ou_chain.is_some() {
        latent
            .treatments
            .iter()
            .filter(|t| {
                t.pathway.as_ref() == "cardiometabolic_renal"
                    && (t.ingredient_concept_id == DRUG_EMPAGLIFLOZIN.1
                        || t.ingredient_concept_id == DRUG_GLIPIZIDE.1)
            })
            .map(|t| t.start_day)
            .min()
    } else {
        earliest_tx_any(&[DRUG_EMPAGLIFLOZIN.1, DRUG_GLIPIZIDE.1])
    };
    let statin_start_opt = earliest_tx_any(&[DRUG_ATORVASTATIN.1]);

    let mut measurements: Vec<MeasurementRec> = Vec::with_capacity(pending_labs.len());
    let is_female = latent.gender_concept_id == GENDER_FEMALE;

    // Precompute compact acute onset arrays & treatment windows once in O(C + T) to avoid
    // O(L * (C + T)) inner scans across all measurements.
    let mut gibleed_days: Vec<i32> = Vec::new();
    let mut ami_days: Vec<i32> = Vec::new();
    let mut inf_days: Vec<i32> = Vec::new();
    for c in &latent.conditions {
        match c.concept_id {
            COND_GIBLEED => gibleed_days.push(c.onset_day),
            COND_AMI => ami_days.push(c.onset_day),
            COND_PNEUMONIA | COND_SEPSIS => inf_days.push(c.onset_day),
            _ => {}
        }
    }
    let mut bp_wins: Vec<(i32, i32)> = Vec::new();
    let mut met_wins: Vec<(i32, i32)> = Vec::new();
    let mut dm2_wins: Vec<(i32, i32)> = Vec::new();
    let mut statin_wins: Vec<(i32, i32)> = Vec::new();
    for t in &latent.treatments {
        let win = (t.start_day, t.stop_day);
        let ing = t.ingredient_concept_id;
        if ing == DRUG_LISINOPRIL.1
            || ing == DRUG_AMLODIPINE.1
            || ing == ING_HCTZ
            || ing == ING_LOSARTAN
        {
            bp_wins.push(win);
        } else if ing == DRUG_METFORMIN.1 {
            met_wins.push(win);
        } else if ing == DRUG_EMPAGLIFLOZIN.1
            || ing == DRUG_GLIPIZIDE.1
            || ing == DRUG_SITAGLIPTIN.1
            || ing == DRUG_SEMAGLUTIDE.1
        {
            dm2_wins.push(win);
        } else if ing == DRUG_ATORVASTATIN.1 {
            statin_wins.push(win);
        }
    }
    let in_any_win = |wins: &[(i32, i32)], day: i32| -> bool {
        wins.iter().any(|&(s, e)| day >= s && day <= e)
    };
    let in_acute_win = |days: &[i32], day: i32, max_lag: i32| -> bool {
        days.iter().any(|&d| d <= day && day - d <= max_lag)
    };

    for pl in pending_labs {
        let has_htn = htn_onset_opt.is_some_and(|d| d <= pl.day);
        let has_t2dm = t2dm_onset_opt.is_some_and(|d| d <= pl.day);
        let has_ckd = ckd_onset_opt.is_some_and(|d| d <= pl.day);
        let on_bp = in_any_win(&bp_wins, pl.day);
        let on_met = in_any_win(&met_wins, pl.day);
        let on_dm2 = in_any_win(&dm2_wins, pl.day);
        let on_statin = in_any_win(&statin_wins, pl.day);

        // Evaluate site-invariant biological OU physiology from latent clinical state at `pl.day`
        let acute_gibleed = in_acute_win(&gibleed_days, pl.day, 3);
        let acute_ami = in_acute_win(&ami_days, pl.day, 3);
        let acute_inf = in_acute_win(&inf_days, pl.day, 7);
        let bio_val = if let Some(ref ou_chain) = latent.ou_chain {
            // Strictly forward-adapted left-knot OU evaluation + smooth exponential-filtered m(t)
            // (ZERO future-knot peeking!).
            let age =
                ((i64::from(pl.day) - i64::from(latent.birth_day)) as f64 / DAYS_PER_YEAR).max(1.0);
            let raw = match pl.lab.concept_id {
                c if c == LAB_CRP.concept_id => {
                    let z = det_day_normal(spec.seed, latent.person_id, c as u64, pl.day);
                    let base =
                        1.5 + 1.2 * latent.u[3].max(0.0) + if acute_inf { 68.0 } else { 0.0 };
                    (base + (base * 0.25 + 1.0) * z.abs()).clamp(0.1, 350.0)
                }
                c if c == LAB_TROPONIN.concept_id => {
                    let z = det_day_normal(spec.seed, latent.person_id, c as u64, pl.day);
                    if acute_ami {
                        (450.0 + 380.0 * z.abs()).clamp(1.0, 25_000.0)
                    } else {
                        (5.0 + 4.5 * z.abs()).clamp(1.0, 25_000.0)
                    }
                }
                3038553 => {
                    let r = ou_chain.forward_adapted_residual(0, pl.day, spec.seed, latent.person_id);
                    let mu = 26.2
                        + 3.2 * latent.u[0]
                        + 2.5 * exp_relax(pl.day, t2dm_onset_opt, 180.0)
                        + 0.04 * (age - 50.0);
                    (mu + r).clamp(14.0, 62.0)
                }
                3004249 => ou_chain.sbp_at(
                    pl.day,
                    latent.birth_day,
                    latent.u,
                    htn_onset_opt,
                    bp_start_opt,
                    false,
                    spec.seed,
                    latent.person_id,
                ),
                3012888 => {
                    let r = ou_chain.forward_adapted_residual(2, pl.day, spec.seed, latent.person_id);
                    let sbp = ou_chain.sbp_at(
                        pl.day,
                        latent.birth_day,
                        latent.u,
                        htn_onset_opt,
                        bp_start_opt,
                        false,
                        spec.seed,
                        latent.person_id,
                    );
                    let mu = 76.0
                        + 4.5 * latent.u[0]
                        + 9.5 * exp_relax(pl.day, htn_onset_opt, TAU_SBP_DAYS)
                        - 6.0 * exp_relax(pl.day, bp_start_opt, TAU_SBP_DAYS);
                    (mu + r).clamp(40.0, 135.0).min((sbp - 20.0).max(40.0))
                }
                3004410 => ou_chain.hba1c_at(
                    pl.day,
                    latent.u,
                    t2dm_onset_opt,
                    met_start_opt,
                    dm2_start_opt,
                    false,
                    spec.seed,
                    latent.person_id,
                ),
                3016723 => {
                    ou_chain
                        .scr_and_egfr_at(
                            pl.day,
                            latent.birth_day,
                            is_female,
                            latent.u,
                            ckd_onset_opt,
                            false,
                            spec.seed,
                            latent.person_id,
                        )
                        .0
                }
                1619025 => {
                    ou_chain
                        .scr_and_egfr_at(
                            pl.day,
                            latent.birth_day,
                            is_female,
                            latent.u,
                            ckd_onset_opt,
                            false,
                            spec.seed,
                            latent.person_id,
                        )
                        .1
                }
                3028288 => {
                    let r = ou_chain.forward_adapted_residual(5, pl.day, spec.seed, latent.person_id);
                    let mu = 112.0
                        + 22.0 * latent.u[0]
                        - 35.0 * exp_relax(pl.day, statin_start_opt, TAU_LDL_DAYS);
                    (mu + r).clamp(30.0, 290.0)
                }
                3000963 => {
                    let r = ou_chain.forward_adapted_residual(6, pl.day, spec.seed, latent.person_id);
                    let mu = (if is_female { 13.3 } else { 14.8 })
                        - 0.45 * latent.u[4]
                        - if acute_gibleed { 3.8 } else { 0.0 };
                    (mu + r).clamp(5.0, 20.0)
                }
                _ => 0.5 * (pl.lab.range_low + pl.lab.range_high),
            };
            (raw * 100.0).round() / 100.0
        } else {
            legacy_ou_field.as_ref().unwrap().sample(
                pl.lab,
                &latent,
                pl.day,
                has_htn,
                has_t2dm,
                has_ckd,
                acute_gibleed,
                acute_ami,
                acute_inf,
                on_bp,
                on_met,
                on_dm2,
                on_statin,
            )
        };
        let observed_val = if rng.next_bernoulli(spec.site.lab_value_completeness) {
            Some(bio_val)
        } else {
            None
        };

        // Sex-specific reference ranges for Hemoglobin and Creatinine
        let (base_lo, base_hi) = if pl.lab.concept_id == LAB_HGB.concept_id {
            if is_female { (12.0, 15.5) } else { (13.5, 17.5) }
        } else if pl.lab.concept_id == LAB_CREAT.concept_id {
            if is_female { (0.5, 1.1) } else { (0.7, 1.3) }
        } else {
            (pl.lab.range_low, pl.lab.range_high)
        };

        // When value_as_number is NULL (claims order-only labs), emit NULL ranges & units so
        // OHDSI FeatureExtraction/MeasurementRangeGroup.sql never misclassifies NULL as normal!
        let (unit_id, unit_src, r_low, r_high) = match observed_val {
            Some(_) => {
                let u_id = if spec.site.quirks.drop_unit_concept_id {
                    None
                } else {
                    Some(pl.lab.unit_id)
                };
                let (rl, rh) = if spec.site.quirks.drop_reference_ranges {
                    (None, None)
                } else {
                    (Some(base_lo), Some(base_hi))
                };
                (u_id, Some(pl.lab.unit_src), rl, rh)
            }
            None => (None, None, None, None),
        };

        measurements.push(MeasurementRec {
            concept_id: pl.lab.concept_id,
            day: pl.day,
            time_of_day_sec: pl.time_of_day_sec,
            type_concept_id: TYPE_LAB,
            value_as_number: observed_val,
            unit_concept_id: unit_id,
            range_low: r_low,
            range_high: r_high,
            provider_id: latent.provider_id,
            visit_local_idx: pl.visit_local_idx,
            visit_detail_local_idx: pl.visit_detail_local_idx,
            source_value: pl.lab.loinc_code,
            unit_source_value: unit_src,
        });
    }

    // -----------------------------------------------------------------------
    // 5. Open-world EHR mode: tighten observation_period across ALL observed clinical events,
    //    drug exposure end dates, AND captured death date (ZERO events/deaths outside obs_period!)
    // -----------------------------------------------------------------------
    if is_ehr && (!visits.is_empty() || !drugs.is_empty() || observed_death_day.is_some()) {
        let mut min_d = i32::MAX;
        let mut max_d = i32::MIN;
        for v in &visits {
            min_d = min_d.min(v.start_day);
            max_d = max_d.max(v.end_day);
        }
        for c in &conditions {
            min_d = min_d.min(c.start_day);
            max_d = max_d.max(c.end_day);
        }
        for d in &drugs {
            min_d = min_d.min(d.start_day);
            max_d = max_d.max(d.start_day);
        }
        for m in &measurements {
            min_d = min_d.min(m.day);
            max_d = max_d.max(m.day);
        }
        if let Some(dd) = observed_death_day {
            min_d = min_d.min(dd);
            max_d = max_d.max(dd);
        }
        if min_d <= max_d {
            obs_periods = vec![ObsPeriodRec {
                start_day: min_d,
                end_day: max_d,
                period_type_concept_id: TYPE_EHR,
            }];
        }
    }

    // 6. Inline per-patient 30-day persistence eras in L1 cache
    let condition_eras = build_condition_eras(&conditions);
    let drug_eras = build_drug_eras(&drugs);

    ObservedPerson {
        latent,
        obs_periods,
        emit_payer_plan,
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
