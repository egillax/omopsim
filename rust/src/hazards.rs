//! Single-source-of-truth continuous-time hazard kernels, piecewise samplers,
//! Hawkes thinning, and adaptive composite Gauss-Legendre competing-risk integration.
//!
//! Both Layer-1 simulation (`biology.rs`) and analytical oracle evaluation (`oracle.rs`)
//! call these exact functions so simulator and ground-truth oracle can never drift.

use std::f64::consts::TAU;

use crate::biology::DAYS_PER_YEAR;
use crate::calendar::{parse_iso_date, ymd_to_days};
use crate::rng::Pcg64;
use crate::spec::{CustomTcoSpec, SimulationSpec};

/// Baseline Gompertz mortality parameters (per year).
pub const DEATH_ALPHA0: f64 = 1.8e-5;
pub const DEATH_BETA: f64 = 0.088;

// Chronic mortality log-HR shifts (active strictly for t >= onset_day).
pub const DEATH_SHIFT_CHF: f64 = 0.50;
pub const DEATH_SHIFT_MALIG: f64 = 0.85;
pub const DEATH_SHIFT_DEMENTIA: f64 = 0.55;
pub const DEATH_SHIFT_CKD: f64 = 0.35;

// Acute mortality log-HR spikes (active strictly for t in [onset_day, onset_day + window]).
pub const DEATH_SPIKE_AMI: f64 = 2.80;
pub const DEATH_SPIKE_AMI_DAYS: i32 = 30;
pub const DEATH_SPIKE_STROKE: f64 = 2.40;
pub const DEATH_SPIKE_STROKE_DAYS: i32 = 30;
pub const DEATH_SPIKE_SEPSIS: f64 = 3.20;
pub const DEATH_SPIKE_SEPSIS_DAYS: i32 = 30;
pub const DEATH_SPIKE_COVID: f64 = 1.60;
pub const DEATH_SPIKE_COVID_DAYS: i32 = 30;
pub const DEATH_SPIKE_GIBLEED: f64 = 2.00;
pub const DEATH_SPIKE_GIBLEED_DAYS: i32 = 21;

// Pathway structural constants shared between biology.rs and oracle.rs.
pub const GI_BLEED_REFRACTORY_DAYS: i32 = 45;
pub const GI_BLEED_NONSELECTIVE_LOG_HR: f64 = 0.75;
pub const GI_BLEED_ANTICOAG_LOG_HR: f64 = 0.55;
pub const GI_BLEED_PPI_LOG_HR: f64 = -0.40;
pub const OA_NSAID_INIT_ANNUAL_RATE: f64 = 12.0;

// Layer-1 adapted prodromal acuity process W_i(t) constants.
pub const ACUITY_DURATION_DAYS: i32 = 45;
pub const ACUITY_REFRACTORY_DAYS: i32 = 75;
pub const ACUITY_MAX_EVENTS: usize = 6;

/// Acute outcome category modulated by Layer-1 prodromal acuity `W_i(t)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcuityTarget {
    Ami,
    Chf,
    Stroke,
    GiBleed,
    Pneumonia,
}

/// Annual initiation rate of strictly adapted prodromal acuity episodes `W_i(t)`.
/// Depends ONLY on baseline `(birth_day, u)` so `oracle.rs` can replay `[cal_start, t0]` exactly.
#[inline]
pub fn acuity_annual_rate(u: [f64; 5], age_years: f64) -> f64 {
    let age_std = (age_years - 50.0) / 18.0;
    (0.08 * (0.35 * age_std + 0.90 * u[0] + 0.30 * u[1] + 0.30 * u[3] + 0.80 * u[4]).exp())
        .clamp(0.005, 3.0)
}

/// Forward multiplicative hazard elevation while `W_i(t) == 1`.
#[inline]
pub fn acuity_hazard_multiplier(target: AcuityTarget, in_acuity: bool) -> f64 {
    if !in_acuity {
        return 1.0;
    }
    match target {
        AcuityTarget::Ami => 1.35_f64.exp(),
        AcuityTarget::Chf => 1.45_f64.exp(),
        AcuityTarget::Stroke => 0.95_f64.exp(),
        AcuityTarget::GiBleed => 0.85_f64.exp(),
        AcuityTarget::Pneumonia => 1.15_f64.exp(),
    }
}

/// Check whether calendar day `d` falls inside any `[start, start + ACUITY_DURATION_DAYS)` window.
#[inline]
pub fn is_in_acuity_window(acuity_starts: &[i32], day: i32) -> bool {
    acuity_starts
        .iter()
        .any(|&s| day >= s && day < s.saturating_add(ACUITY_DURATION_DAYS))
}

/// NSAID treatment arm encoding shared between `biology.rs`, `oracle.rs`, and Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum NsaidArm {
    None = 0,
    NonSelective = 1,
    Celecoxib = 2,
}

impl NsaidArm {
    pub fn from_i32(v: i32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::NonSelective),
            2 => Ok(Self::Celecoxib),
            other => Err(format!("invalid NsaidArm code {other}; expected 0, 1, or 2")),
        }
    }
}

/// Anticoagulant treatment arm encoding shared between `biology.rs`, `oracle.rs`, and Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum AnticoagArm {
    None = 0,
    Warfarin = 1,
    Doac = 2,
}

impl AnticoagArm {
    pub fn from_i32(v: i32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Warfarin),
            2 => Ok(Self::Doac),
            other => Err(format!(
                "invalid AnticoagArm code {other}; expected 0, 1, or 2"
            )),
        }
    }
}

/// Proton-pump inhibitor (Omeprazole) arm encoding shared between `biology.rs` and `oracle.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum PpiArm {
    None = 0,
    Omeprazole = 1,
}

impl PpiArm {
    pub fn from_i32(v: i32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::Omeprazole),
            other => Err(format!("invalid PpiArm code {other}; expected 0 or 1")),
        }
    }
}

/// Piecewise-constant annual hazard interval `[start_day, end_day]`.
#[derive(Clone, Copy, Debug)]
pub struct HazardInterval {
    pub start_day: i32,
    pub end_day: i32,
    pub annual_rate: f64,
}

/// Piecewise-constant additive log-HR modifier on Gompertz mortality `[start_day, end_day]`.
#[derive(Clone, Copy, Debug)]
pub struct DeathModifier {
    pub start_day: i32,
    pub end_day: i32,
    pub log_hr: f64,
}

/// Piecewise segment for exact competing-risk integration over `[start_day, end_day]`.
#[derive(Clone, Copy, Debug)]
pub struct CompetingSegment {
    pub start_day: f64,
    pub end_day: f64,
    pub event_rate: f64,
    pub death_eta_shift: f64,
    /// Optional exponentially decaying Hawkes excitation amplitude at `start_day` (`yr^-1`).
    pub hawkes_amp: f64,
    /// Hawkes exponential decay rate (`yr^-1`); `0.0` when `hawkes_amp == 0.0`.
    pub hawkes_decay: f64,
}

#[inline]
pub fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Helper reading optional pathway override `(prevalence_multiplier, true_log_hr, confounding_strength)`.
#[inline]
pub fn pathway_override(spec: &SimulationSpec, pathway: &str) -> (f64, Option<f64>, Option<f64>) {
    for ov in &spec.clinical.overrides {
        if ov.pathway == pathway {
            return (
                ov.prevalence_multiplier,
                ov.true_log_hr,
                ov.confounding_strength,
            );
        }
    }
    (1.0, None, None)
}

/// Build sorted, deduplicated integer breakpoints in `[start_day, end_day]` including yearly
/// steps anchored at `cal_start` plus any extra event/treatment transition days.
pub fn build_breakpoints(
    start_day: i32,
    end_day: i32,
    cal_start: i32,
    extra_cuts: &[i32],
) -> Vec<i32> {
    let mut pts = Vec::with_capacity(16 + extra_cuts.len());
    if end_day <= start_day {
        return pts;
    }
    pts.push(start_day);
    pts.push(end_day);
    // Align yearly age steps cleanly to cal_start + k * 365
    let k0 = (start_day - cal_start).div_euclid(365) + 1;
    let mut d = cal_start + k0 * 365;
    while d < end_day {
        if d > start_day {
            pts.push(d);
        }
        d += 365;
    }
    for &c in extra_cuts {
        if c > start_day && c < end_day {
            pts.push(c);
        }
    }
    pts.sort_unstable();
    pts.dedup();
    pts
}

/// Calendar-year bin age in years for a day `s` inside `[cal_start + k*365, cal_start + (k+1)*365)`.
///
/// Invariant to inserting arbitrary intra-year breakpoints (`index_date`, disease onset, drug
/// start/stop), ensuring `biology.rs` and `oracle.rs` evaluate the bit-for-bit identical
/// piecewise-constant hazard on every day `t`.
#[inline]
pub fn year_bin_age(day: i32, cal_start: i32, birth_day: i32) -> f64 {
    let k = (day - cal_start).div_euclid(365);
    let bin_mid = i64::from(cal_start) + i64::from(k) * 365 + 182;
    ((bin_mid - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(0.0)
}

/// Exact integer epoch day on which a person reaches `min_age_years`.
#[inline]
pub fn age_gate_day(birth_day: i32, min_age_years: f64) -> i32 {
    birth_day.saturating_add((min_age_years * DAYS_PER_YEAR).ceil() as i32)
}

/// Product of active Layer-1 `clinical.calendar_shocks` multipliers for `pathway` at `day`.
#[inline]
pub fn clinical_shock_multiplier(spec: &SimulationSpec, pathway: &str, day: i32) -> f64 {
    if spec.clinical.calendar_shocks.is_empty() {
        return 1.0;
    }
    let mut mult = 1.0;
    for sh in &spec.clinical.calendar_shocks {
        if sh.pathway == pathway {
            if let (Ok(s), Ok(e)) = (parse_iso_date(&sh.start_date), parse_iso_date(&sh.end_date)) {
                if day >= s && day <= e {
                    mult *= sh.hazard_multiplier;
                }
            }
        }
    }
    mult
}

/// Append piecewise breakpoints `[start_day, end_day + 1]` for active Layer-1 calendar shocks.
pub fn push_clinical_shock_cuts(spec: &SimulationSpec, pathway: &str, cuts: &mut Vec<i32>) {
    if spec.clinical.calendar_shocks.is_empty() {
        return;
    }
    for sh in &spec.clinical.calendar_shocks {
        if sh.pathway == pathway {
            if let (Ok(s), Ok(e)) = (parse_iso_date(&sh.start_date), parse_iso_date(&sh.end_date)) {
                cuts.push(s);
                cuts.push(e.saturating_add(1));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Baseline mortality & treatment assignment / persistence functions
// ---------------------------------------------------------------------------

/// Baseline linear predictor `eta_death` for competing Gompertz all-cause mortality
/// (excluding time-varying chronic/acute disease modifiers).
#[inline]
pub fn death_linear_predictor(u: [f64; 5], u_unobs: f64, spec: &SimulationSpec) -> f64 {
    0.32 * u[0]
        + 0.30 * u[1]
        + 0.20 * u[3]
        + 0.42 * u[4]
        + 0.25 * spec.clinical.unmeasured_confounding * u_unobs
        + spec.effective_baseline_hazard_multiplier().ln()
}

/// Instantaneous Gompertz mortality hazard (per year) at age `age_years`.
#[inline]
pub fn death_hazard_at_age(age_years: f64, death_eta: f64) -> f64 {
    let exponent = death_eta + DEATH_BETA * age_years;
    if exponent > 500.0 {
        return f64::INFINITY;
    }
    DEATH_ALPHA0 * exponent.exp()
}

/// Exact closed-form cumulative Gompertz mortality hazard from `age0` to `age0 + dt_years`.
#[inline]
pub fn death_cum_hazard(age0: f64, dt_years: f64, death_eta: f64) -> f64 {
    if dt_years <= 0.0 {
        return 0.0;
    }
    let exp0 = death_eta + DEATH_BETA * age0;
    if exp0 > 500.0 {
        return f64::INFINITY;
    }
    let alpha_e0 = DEATH_ALPHA0 * exp0.exp();
    let delta = (DEATH_BETA * dt_years).exp_m1();
    (alpha_e0 / DEATH_BETA) * delta
}

/// Memoryless exponential annual discontinuation hazard for NSAID episodes.
/// Higher `adherence_pdc` yields longer persistence and therefore causally longer exposure.
#[inline]
pub fn nsaid_stop_annual_rate(adherence_pdc: f64) -> f64 {
    (0.85 * (1.45 - adherence_pdc.clamp(0.25, 0.98))).max(0.20)
}

/// Memoryless exponential annual discontinuation hazard for chronic AFib anticoagulation.
#[inline]
pub fn anticoag_stop_annual_rate(adherence_pdc: f64) -> f64 {
    (0.26 * (1.45 - adherence_pdc.clamp(0.25, 0.98))).max(0.06)
}

/// Propensity `P(Omeprazole PPI co-prescription | OA NSAID initiator, observed covariates)`.
#[inline]
pub fn p_ppi_fn(age_years: f64, prior_ulcer: bool) -> f64 {
    let age_std = (age_years - 50.0) / 18.0;
    sigmoid(-1.0 + if prior_ulcer { 0.90 } else { 0.0 } + 0.40 * age_std)
}

/// Propensity `P(Anticoagulation | AFib diagnosis, observed covariates, U_unobs, provider_iv_anticoag)`.
/// Depends ONLY on observed covariates + independent `provider_iv_anticoag` at `gamma_u = 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn p_afib_treat_fn(
    age_years: f64,
    prior_htn: bool,
    prior_t2dm: bool,
    prior_cad: bool,
    u_unobs: f64,
    provider_iv_anticoag: f64,
    spec: &SimulationSpec,
) -> f64 {
    let (_, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let age_std = (age_years - 50.0) / 18.0;
    sigmoid(
        0.40 + 0.50 * age_std
            + if prior_htn { 0.45 } else { 0.0 }
            + if prior_t2dm { 0.35 } else { 0.0 }
            + if prior_cad { 0.35 } else { 0.0 }
            + 0.55 * gamma_u * u_unobs
            + provider_iv_anticoag,
    )
}

/// Propensity `P(Celecoxib | OA NSAID initiator)` incorporating 4D unmeasured confounding
/// (`u_unobs[0]` frailty + `u_unobs[2]` GI/pain) and Layer-1 `prescribing_shift[0]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn p_celecoxib_fn_v3(
    age_years: f64,
    prior_ulcer: bool,
    prior_htn: bool,
    prior_cad: bool,
    u_unobs_4: [f64; 4],
    provider_iv_nsaid: f64,
    spec: &SimulationSpec,
) -> f64 {
    let (_, _, gi_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let gamma_u = gi_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let age_std = (age_years - 50.0) / 18.0;
    let shift = spec.clinical.prescribing_shift.map_or(0.0, |s| s[0]);
    let u_eff = 0.55 * u_unobs_4[0] + 0.65 * u_unobs_4[2];
    sigmoid(
        -0.35
            + shift
            + 0.50 * age_std
            + if prior_ulcer { 0.90 } else { 0.0 }
            + if prior_htn { 0.30 } else { 0.0 }
            + if prior_cad { 0.25 } else { 0.0 }
            + 0.85 * gamma_u * u_eff
            + provider_iv_nsaid,
    )
}

/// Conditional probability `P(DOAC | treated AFib)` with realistic renal/bleeding/SES/era
/// channeling, 4D unmeasured confounding (`u_unobs[1]` CV + `u_unobs[3]` SES), and Layer-1
/// `prescribing_shift[1]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn p_afib_doac_fn_v3(
    init_day: i32,
    age_years: f64,
    has_ckd: bool,
    has_ulcer: bool,
    deprivation: f64,
    u_unobs_4: [f64; 4],
    provider_iv_anticoag: f64,
    spec: &SimulationSpec,
) -> f64 {
    let (_, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let age_std = (age_years - 50.0) / 18.0;
    let era_shift = if init_day >= ymd_to_days(2020, 1, 1) {
        0.95
    } else if init_day >= ymd_to_days(2018, 1, 1) {
        0.25
    } else {
        -0.55
    };
    let shift = spec.clinical.prescribing_shift.map_or(0.0, |s| s[1]);
    let u_eff = 0.55 * u_unobs_4[1] + 0.55 * u_unobs_4[3];
    sigmoid(
        0.15 + shift
            + era_shift
            - 0.35 * age_std
            - if has_ckd { 0.95 } else { 0.0 }
            - if has_ulcer { 0.35 } else { 0.0 }
            - 0.45 * deprivation
            + 0.70 * gamma_u * u_eff
            + 0.45 * provider_iv_anticoag,
    )
}

/// Softmax over 4 logits (numerically stable).
#[inline]
fn softmax4(logits: [f64; 4]) -> [f64; 4] {
    let m = logits[0].max(logits[1]).max(logits[2]).max(logits[3]);
    let e = [
        (logits[0] - m).exp(),
        (logits[1] - m).exp(),
        (logits[2] - m).exp(),
        (logits[3] - m).exp(),
    ];
    let s = e[0] + e[1] + e[2] + e[3];
    [e[0] / s, e[1] / s, e[2] / s, e[3] / s]
}

/// Native 4-class guideline-channeled LEGEND-HTN probabilities:
/// `[0: Lisinopril (ACEi), 1: Losartan (ARB), 2: Amlodipine (CCB), 3: HCTZ (Thiazide)]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn htn_class_probs_v3(
    init_day: i32,
    age_years: f64,
    is_female: bool,
    is_black: bool,
    has_t2dm: bool,
    has_ckd: bool,
    has_cad: bool,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    provider_iv_dm: f64,
    spec: &SimulationSpec,
) -> [f64; 4] {
    let gamma_u = spec.clinical.unmeasured_confounding;
    let age_std = (age_years - 50.0) / 18.0;
    let shift = spec.clinical.prescribing_shift.map_or(0.0, |s| s[2]);
    let fem = if is_female { 1.0 } else { 0.0 };
    let blk = if is_black { 1.0 } else { 0.0 };
    let dm = if has_t2dm { 1.0 } else { 0.0 };
    let ckd = if has_ckd { 1.0 } else { 0.0 };
    let cad = if has_cad { 1.0 } else { 0.0 };
    let post2019 = if init_day >= ymd_to_days(2019, 1, 1) {
        1.0
    } else {
        0.0
    };
    // Scale unobservable continuous latent u[0]/u[1] prescribing effects cleanly with
    // unmeasured_confounding (1.0 at the default 0.5, 0.0 when unmeasured_confounding == 0.0)
    // so `unmeasured_confounding = 0.0` has zero unobservable latent channeling.
    let u_lat_scale = (gamma_u / 0.5).clamp(0.0, 2.0);
    let l_acei = 0.25
        + shift
        + 0.85 * dm
        + 0.70 * ckd
        + 0.65 * cad
        - 0.30 * fem
        - 0.45 * blk
        + 0.10 * u_lat_scale * u[0]
        + 0.30 * gamma_u * u_unobs_4[1]
        + 0.35 * provider_iv_dm;
    let l_arb = -0.10
        + 0.70 * shift
        + 0.35 * age_std
        + 0.45 * fem
        + 0.60 * dm
        + 0.55 * ckd
        + 0.35 * post2019
        + 0.10 * u_lat_scale * u[0]
        + 0.25 * gamma_u * u_unobs_4[3]
        - 0.20 * provider_iv_dm;
    let l_ccb = 0.05
        + 0.55 * age_std
        + 1.05 * blk
        - 0.35 * dm
        + 0.10 * u_lat_scale * u[1]
        - 0.15 * gamma_u * u_unobs_4[1]
        + 0.20 * provider_iv_dm;
    let l_hctz = -0.15
        - 0.50 * shift
        - 0.35 * age_std
        + 0.30 * fem
        + 0.80 * blk
        - 0.65 * dm
        - 0.85 * ckd
        - 0.55 * cad
        - 0.15 * u_lat_scale * u[0]
        - 0.25 * gamma_u * u_unobs_4[0]
        - 0.20 * gamma_u * u_unobs_4[3];
    softmax4([l_acei, l_arb, l_ccb, l_hctz])
}

/// Continuous time-to-escalation annual rate for 2nd-line T2DM therapy.
#[inline]
pub fn dm2_escalation_annual_rate_v3(
    u: [f64; 5],
    has_htn: bool,
    has_cad: bool,
    u_unobs_4: [f64; 4],
    spec: &SimulationSpec,
) -> f64 {
    let gamma_u = spec.clinical.unmeasured_confounding;
    0.22 * (0.35 * u[0]
        + if has_htn { 0.30 } else { 0.0 }
        + if has_cad { 0.25 } else { 0.0 }
        + 0.35 * gamma_u * u_unobs_4[0])
        .exp()
}

/// Native 4-class guideline-channeled LEGEND-T2DM probabilities:
/// `[0: Empagliflozin (SGLT2i), 1: Semaglutide (GLP-1RA), 2: Sitagliptin (DPP-4i), 3: Glipizide (SU)]`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn dm2_class_probs_v3(
    init_day: i32,
    age_years: f64,
    is_female: bool,
    has_cad: bool,
    has_afib: bool,
    has_ckd: bool,
    deprivation: f64,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    provider_iv_dm: f64,
    spec: &SimulationSpec,
) -> [f64; 4] {
    let gamma_u = spec.clinical.unmeasured_confounding;
    let age_std = (age_years - 50.0) / 18.0;
    let shift = spec.clinical.prescribing_shift.map_or(0.0, |s| s[3]);
    let fem = if is_female { 1.0 } else { 0.0 };
    let cad = if has_cad { 1.0 } else { 0.0 };
    let afib = if has_afib { 1.0 } else { 0.0 };
    let ckd = if has_ckd { 1.0 } else { 0.0 };
    let post2020 = if init_day >= ymd_to_days(2020, 1, 1) {
        1.0
    } else {
        0.0
    };
    let l_sglt2 = -0.15
        + shift
        + 0.85 * cad
        + 0.65 * afib
        + 0.80 * ckd
        + 0.85 * post2020
        - 0.35 * deprivation
        + 0.55 * gamma_u * u_unobs_4[1]
        + 0.45 * provider_iv_dm;
    let u_lat_scale = (gamma_u / 0.5).clamp(0.0, 2.0);
    let l_glp1 = -0.45
        + 0.80 * shift
        - 0.45 * age_std
        + 0.70 * u_lat_scale * u[0]
        + 0.30 * fem
        + 1.05 * post2020
        - 0.50 * deprivation
        + 0.55 * gamma_u * u_unobs_4[3]
        + 0.30 * provider_iv_dm;
    let l_dpp4 = -0.10
        + 0.50 * age_std
        + 0.40 * ckd
        - 0.15 * post2020
        + 0.15 * gamma_u * u_unobs_4[0];
    let l_su = 0.25
        - 0.70 * shift
        + 0.25 * age_std
        + 0.60 * deprivation
        - 0.65 * post2020
        - 0.45 * gamma_u * u_unobs_4[0]
        - 0.50 * gamma_u * u_unobs_4[3]
        - 0.35 * provider_iv_dm;
    softmax4([l_sglt2, l_glp1, l_dpp4, l_su])
}

/// Extra 4D unmeasured-confounder log-HR shift on GI bleed
/// (adds GI/pain dimension `u_unobs_4[2]` on top of `u_unobs_4[0]`).
#[inline]
pub fn gi_bleed_unobs_extra_v3(u_unobs_4: [f64; 4], spec: &SimulationSpec) -> f64 {
    let (_, _, gi_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let gamma_u = gi_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    0.50 * gamma_u * u_unobs_4[2]
}

/// Extra 4D unmeasured-confounder log-HR shift on ischemic stroke
/// (adds CV/vascular dimension `u_unobs_4[1]` on top of `u_unobs_4[0]`).
#[inline]
pub fn stroke_unobs_extra_v3(u_unobs_4: [f64; 4], spec: &SimulationSpec) -> f64 {
    let (_, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    0.45 * gamma_u * u_unobs_4[1]
}

/// Extra 4D unmeasured-confounder log-HR shift on AMI
/// (couples AMI to CV/vascular unmeasured severity `u_unobs_4[1]`).
#[inline]
pub fn ami_unobs_extra_v3(u_unobs_4: [f64; 4], spec: &SimulationSpec) -> f64 {
    0.40 * spec.clinical.unmeasured_confounding * u_unobs_4[1]
}

// ---------------------------------------------------------------------------
// Upstream chronic disease hazard kernels (time-varying age_years)
// ---------------------------------------------------------------------------

#[inline]
pub fn htn_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.042 * cm_mult * (0.65 * u[0] + 0.15 * u[1] + 0.35 * age_std).exp()
}

#[inline]
pub fn lipid_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.036 * cm_mult * (0.60 * u[0] + 0.25 * age_std).exp()
}

#[inline]
pub fn t2dm_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.022 * cm_mult * (0.80 * u[0] + 0.15 * u[1] + 0.25 * age_std).exp()
}

#[inline]
pub fn ckd_annual_rate(
    u: [f64; 5],
    age_years: f64,
    has_t2dm: bool,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.014
        * cm_mult
        * (0.80 * u[1] + 0.35 * age_std + if has_t2dm { 0.65 } else { 0.0 }).exp()
}

#[inline]
pub fn cad_annual_rate(
    u: [f64; 5],
    age_years: f64,
    female_f: f64,
    has_htn: bool,
    has_t2dm: bool,
    has_lipid: bool,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.012
        * cm_mult
        * (0.65 * u[0]
            + 0.20 * u[1]
            + 0.35 * age_std
            - 0.35 * female_f
            + if has_htn { 0.30 } else { 0.0 }
            + if has_t2dm { 0.40 } else { 0.0 }
            + if has_lipid { 0.25 } else { 0.0 })
        .exp()
}

#[inline]
pub fn pvd_annual_rate(
    u: [f64; 5],
    age_years: f64,
    has_t2dm: bool,
    has_htn: bool,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.008
        * cm_mult
        * (0.55 * u[0]
            + 0.50 * u[1]
            + 0.30 * age_std
            + if has_t2dm { 0.35 } else { 0.0 }
            + if has_htn { 0.20 } else { 0.0 })
        .exp()
}

#[inline]
pub fn afib_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (afib_mult, _, _) = pathway_override(spec, "afib_stroke");
    let age_std = (age_years - 50.0) / 18.0;
    0.011 * afib_mult * (0.65 * u[0] + 0.60 * age_std).exp()
}

#[inline]
pub fn ulcer_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (gi_mult, _, _) = pathway_override(spec, "oa_nsaid_gibleed");
    let age_std = (age_years - 50.0) / 18.0;
    0.008 * gi_mult * (0.55 * u[4] + 0.25 * age_std).exp()
}

#[inline]
pub fn oa_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (gi_mult, _, _) = pathway_override(spec, "oa_nsaid_gibleed");
    let age_std = (age_years - 50.0) / 18.0;
    0.045 * gi_mult * (0.65 * age_std + 0.45 * u[4] + 0.20 * u[0]).exp()
}

#[inline]
pub fn copd_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let age_std = (age_years - 50.0) / 18.0;
    0.014 * resp_mult * (0.85 * u[3] + 0.45 * age_std).exp()
}

#[inline]
pub fn chf_annual_rate(
    u: [f64; 5],
    age_years: f64,
    has_ami: bool,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    0.009
        * cm_mult
        * (0.70 * u[0] + 0.35 * u[1] + 0.35 * age_std + if has_ami { 1.15 } else { 0.0 }).exp()
}

#[inline]
pub fn dementia_annual_rate(u: [f64; 5], age_years: f64, spec: &SimulationSpec) -> f64 {
    if age_years < 55.0 {
        return 0.0;
    }
    let (dem_mult, _, _) = pathway_override(spec, "aging_dementia");
    0.008 * dem_mult * (1.05 * ((age_years - 65.0) / 10.0) + 0.55 * u[2] + 0.35 * u[4]).exp()
}

#[inline]
pub fn malignancy_annual_rate(u: [f64; 5], age_years: f64, _spec: &SimulationSpec) -> f64 {
    if age_years < 18.0 {
        return 0.0;
    }
    let age_std = (age_years - 50.0) / 18.0;
    0.007 * (0.65 * u[4] + 0.50 * age_std).exp()
}

#[inline]
pub fn pneumonia_base_daily_rate(
    u: [f64; 5],
    age_years: f64,
    has_copd: bool,
    spec: &SimulationSpec,
) -> f64 {
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let age_std = (age_years - 50.0) / 18.0;
    (0.003
        * resp_mult
        * (0.45 * age_std + 0.50 * u[3] + if has_copd { 0.65 } else { 0.0 }).exp())
        / DAYS_PER_YEAR
}

#[inline]
pub fn pneumonia_alpha_daily(u: [f64; 5], age_years: f64, has_copd: bool) -> f64 {
    let age_std = (age_years - 50.0) / 18.0;
    0.016 * (0.55 * age_std + 0.55 * u[3] + if has_copd { 0.70 } else { 0.0 }).exp()
}

// ---------------------------------------------------------------------------
// Primary clinical outcome & negative control hazard kernels
// ---------------------------------------------------------------------------

/// True whether `CausalScenarioSpec` introduces non-PH or HTE on `pathway`.
#[inline]
pub fn pathway_has_non_ph_or_hte(spec: &SimulationSpec, pathway: &str) -> bool {
    let cs = &spec.clinical.causal_scenario;
    if !cs.enabled || cs.pathway != pathway {
        return false;
    }
    let base = if pathway == "oa_nsaid_gibleed" {
        gi_bleed_celecoxib_log_hr(spec)
    } else {
        -0.10
    };
    let non_ph = match (cs.early_log_hr, cs.late_log_hr) {
        (Some(a), Some(b)) => (a - b).abs() > 1e-12,
        (Some(a), None) => (a - base).abs() > 1e-12,
        (None, Some(b)) => (b - base).abs() > 1e-12,
        (None, None) => false,
    };
    let hte = cs.hte_age_slope.abs() > 1e-12
        || cs.hte_female_shift.abs() > 1e-12
        || cs.hte_u1_slope.abs() > 1e-12
        || cs.hte_ulcer_shift.abs() > 1e-12;
    non_ph || hte
}

/// Constant structural log-HR on `pathway` when `!pathway_has_non_ph_or_hte(spec, pathway)`.
///
/// Accounts for constant-PH `CausalScenarioSpec` overrides where `early_log_hr == late_log_hr`
/// with zero HTE modifiers.
#[inline]
pub fn constant_causal_log_hr(spec: &SimulationSpec, pathway: &str, base_log_hr: f64) -> f64 {
    let cs = &spec.clinical.causal_scenario;
    if !cs.enabled || cs.pathway != pathway {
        return base_log_hr;
    }
    cs.early_log_hr
        .or(cs.late_log_hr)
        .unwrap_or(base_log_hr)
        .clamp(-15.0, 15.0)
}

/// Effective treatment log-HR on `pathway` incorporating optional Non-PH & HTE modifiers.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn effective_causal_log_hr(
    spec: &SimulationSpec,
    pathway: &str,
    base_log_hr: f64,
    elapsed_days: f64,
    age_at_tx: f64,
    female: bool,
    u0: f64,
    has_ulcer: bool,
) -> f64 {
    let cs = &spec.clinical.causal_scenario;
    if !cs.enabled || cs.pathway != pathway {
        return base_log_hr;
    }
    let piece = if elapsed_days < f64::from(cs.changepoint_days) {
        cs.early_log_hr.unwrap_or(base_log_hr)
    } else {
        cs.late_log_hr.unwrap_or(base_log_hr)
    };
    let hte = cs.hte_age_slope * ((age_at_tx - 65.0) / 10.0)
        + if female { cs.hte_female_shift } else { 0.0 }
        + cs.hte_u1_slope * u0
        + if has_ulcer { cs.hte_ulcer_shift } else { 0.0 };
    (piece + hte).clamp(-15.0, 15.0)
}

/// True whether a `CustomTcoSpec` introduces non-PH or HTE.
#[inline]
pub fn custom_tco_has_non_ph_or_hte(tco: &CustomTcoSpec) -> bool {
    let non_ph = match (tco.early_log_hr, tco.late_log_hr) {
        (Some(a), Some(b)) => (a - b).abs() > 1e-12,
        (Some(a), None) => (a - tco.true_log_hr).abs() > 1e-12,
        (None, Some(b)) => (b - tco.true_log_hr).abs() > 1e-12,
        (None, None) => false,
    };
    non_ph || tco.hte_age_slope.abs() > 1e-12 || tco.hte_female_shift.abs() > 1e-12
}

/// Constant structural log-HR for a `CustomTcoSpec` when `!custom_tco_has_non_ph_or_hte(tco)`.
#[inline]
pub fn constant_custom_tco_log_hr(tco: &CustomTcoSpec) -> f64 {
    tco.early_log_hr
        .or(tco.late_log_hr)
        .unwrap_or(tco.true_log_hr)
        .clamp(-10.0, 10.0)
}

/// Effective treatment log-HR for a declarative `CustomTcoSpec` (target vs comparator).
#[inline]
pub fn custom_tco_effective_log_hr(
    tco: &CustomTcoSpec,
    elapsed_days: f64,
    age_at_tx: f64,
    female: bool,
) -> f64 {
    let piece = if elapsed_days < f64::from(tco.changepoint_days) {
        tco.early_log_hr.unwrap_or(tco.true_log_hr)
    } else {
        tco.late_log_hr.unwrap_or(tco.true_log_hr)
    };
    let hte = tco.hte_age_slope * ((age_at_tx - 65.0) / 10.0)
        + if female { tco.hte_female_shift } else { 0.0 };
    (piece + hte).clamp(-10.0, 10.0)
}

/// True log-hazard ratio for Celecoxib vs non-selective NSAID on GI hemorrhage.
#[inline]
pub fn gi_bleed_celecoxib_log_hr(spec: &SimulationSpec) -> f64 {
    pathway_override(spec, "oa_nsaid_gibleed").1.unwrap_or(-0.35)
}

/// Annual hazard rate for Gastrointestinal Hemorrhage (`192671`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn gi_bleed_annual_rate(
    u: [f64; 5],
    age_years: f64,
    u_unobs: f64,
    has_ulcer: bool,
    on_anticoag: bool,
    on_ppi: bool,
    nsaid_arm: NsaidArm,
    spec: &SimulationSpec,
) -> f64 {
    let (gi_mult, gi_hr_ov, gi_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let age_std = (age_years - 50.0) / 18.0;
    let gamma_u = gi_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let base_eta = 0.55 * u[4]
        + 0.30 * u[1]
        + 0.40 * age_std
        + 0.06 * age_std * age_std
        + if has_ulcer { 0.95 } else { 0.0 }
        + if on_anticoag {
            GI_BLEED_ANTICOAG_LOG_HR
        } else {
            0.0
        }
        + if on_ppi { GI_BLEED_PPI_LOG_HR } else { 0.0 }
        + 0.65 * gamma_u * u_unobs
        + spec.effective_baseline_hazard_multiplier().ln();
    let celecoxib_log_hr = gi_hr_ov.unwrap_or(-0.35);
    let drug_effect = match nsaid_arm {
        NsaidArm::None => 0.0,
        NsaidArm::NonSelective => GI_BLEED_NONSELECTIVE_LOG_HR,
        NsaidArm::Celecoxib => GI_BLEED_NONSELECTIVE_LOG_HR + celecoxib_log_hr,
    };
    0.0022 * gi_mult * (base_eta + drug_effect).exp()
}

/// True log-hazard ratio for anticoagulation on ischemic stroke (`443454`).
/// Preserves DOAC's `-0.10` relative edge over Warfarin even under `PathwayOverride("afib_stroke")`.
#[inline]
pub fn stroke_anticoag_log_hr(arm: AnticoagArm, spec: &SimulationSpec) -> f64 {
    let (_, afib_hr_ov, _) = pathway_override(spec, "afib_stroke");
    let warfarin_hr = afib_hr_ov.unwrap_or(-0.55);
    match arm {
        AnticoagArm::None => 0.0,
        AnticoagArm::Warfarin => warfarin_hr,
        AnticoagArm::Doac => warfarin_hr - 0.10,
    }
}

/// Annual hazard rate for Ischemic Stroke (`443454`).
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn stroke_annual_rate(
    u: [f64; 5],
    age_years: f64,
    u_unobs: f64,
    has_afib: bool,
    has_htn: bool,
    anticoag_arm: AnticoagArm,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 25.0 {
        return 0.0;
    }
    let (afib_mult, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let age_std = (age_years - 50.0) / 18.0;
    let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let drug_log_hr = stroke_anticoag_log_hr(anticoag_arm, spec);
    let eta = 0.60 * u[0]
        + 0.40 * u[1]
        + 0.45 * age_std
        + if has_afib { 1.15 } else { 0.0 }
        + if has_htn { 0.35 } else { 0.0 }
        + drug_log_hr
        + 0.40 * gamma_u * u_unobs
        + spec.effective_baseline_hazard_multiplier().ln();
    0.0040 * afib_mult * eta.exp()
}

/// Annual hazard rate for Acute Myocardial Infarction (`312327`).
#[inline]
pub fn ami_annual_rate(
    u: [f64; 5],
    age_years: f64,
    has_cad: bool,
    has_htn: bool,
    has_t2dm: bool,
    spec: &SimulationSpec,
) -> f64 {
    if age_years < 25.0 {
        return 0.0;
    }
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let age_std = (age_years - 50.0) / 18.0;
    let eta = 0.75 * u[0]
        + 0.35 * age_std
        + if has_cad { 0.80 } else { 0.0 }
        + if has_htn { 0.30 } else { 0.0 }
        + if has_t2dm { 0.35 } else { 0.0 }
        + spec.effective_baseline_hazard_multiplier().ln();
    0.0040 * cm_mult * eta.exp()
}

/// Deterministic SplitMix64 helper for mixed-sign 4D negative-control loadings.
#[inline]
fn splitmix64_step(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Map a u64 to uniform `[-1.0, +1.0]` deterministically.
#[inline]
fn u64_to_signed_unit(v: u64) -> f64 {
    let u = ((v >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64)); // [0, 1)
    2.0 * u - 1.0
}

/// Exact-null Negative Control annual hazard (`HR == 1.00` wrt every drug).
///
/// Uses deterministic `SplitMix64` mixed-sign loadings over the 4D unmeasured confounder
/// vector `u_unobs_4` (scaled strictly by `gamma_u`, guaranteeing exact d-separation at
/// `unmeasured_confounding == 0.0`) plus heterogeneous observed risk-factor loadings so
/// different TCOs produce distinct, non-collinear residual bias distributions for
/// `EmpiricalCalibration`.
#[inline]
pub fn negative_control_annual_rate_v3(
    nc_idx: usize,
    age_years: f64,
    care_seeking: f64,
    u: [f64; 5],
    u_unobs_4: [f64; 4],
    spec: &SimulationSpec,
) -> f64 {
    let (_, _, oa_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let (_, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let gamma_u = match (oa_u_ov, afib_u_ov) {
        (Some(a), Some(b)) => a.max(b),
        (Some(a), None) => a,
        (None, Some(b)) => b,
        (None, None) => spec.clinical.unmeasured_confounding,
    };
    let key0 = (nc_idx as u64).wrapping_mul(0xD1B5_4A32_D192_ED03) ^ 0x4E43_5F56_335F_4C44;
    let h1 = splitmix64_step(key0);
    let h2 = splitmix64_step(h1);
    let h3 = splitmix64_step(h2);
    let h4 = splitmix64_step(h3);
    let h5 = splitmix64_step(h4);
    let h6 = splitmix64_step(h5);

    // Mixed-sign 4D unmeasured loadings in [-0.85, +0.85] (zero-centered across NCs)
    let phi = [
        0.85 * u64_to_signed_unit(h1),
        0.85 * u64_to_signed_unit(h2),
        0.85 * u64_to_signed_unit(h3),
        0.85 * u64_to_signed_unit(h4),
    ];
    let unobs_lin = phi[0] * u_unobs_4[0]
        + phi[1] * u_unobs_4[1]
        + phi[2] * u_unobs_4[2]
        + phi[3] * u_unobs_4[3];

    // Heterogeneous observed risk-factor loadings (age, care_seeking, 1 latent factor)
    let age_coef = 0.20 + 0.35 * u64_to_signed_unit(h5);
    let cs_coef = 0.25 + 0.20 * u64_to_signed_unit(h6);
    let u_slot = (h6 as usize) % 5;
    let u_coef = 0.25 * u64_to_signed_unit(splitmix64_step(h6));

    let age_std = (age_years - 50.0) / 18.0;
    let base_rate =
        (0.018 / ((nc_idx as f64) + 1.5).powf(0.65)) * spec.clinical.negative_control_rate_scale;
    base_rate
        * (age_coef * age_std
            + cs_coef * care_seeking
            + 0.15 * u[4]
            + u_coef * u[u_slot]
            + gamma_u * unobs_lin)
            .exp()
}

/// Baseline annual hazard for a declarative non-core safety outcome (`Stage 4j`),
/// shared single-source-of-truth between Layer-1 `biology.rs` and `oracle.rs`.
#[inline]
pub fn safety_effect_baseline_annual_rate(
    base_rate: f64,
    age_years: f64,
    care_seeking: f64,
    u_frailty: f64,
) -> f64 {
    let age_std = (age_years - 50.0) / 18.0;
    base_rate * (0.20 * age_std + 0.15 * care_seeking + 0.15 * u_frailty).exp()
}

// ---------------------------------------------------------------------------
// Overflow-proof piecewise-constant & piecewise-Gompertz samplers
// ---------------------------------------------------------------------------

/// Sample a single continuous-time event from piecewise-constant annual hazard intervals
/// over half-open day segments `[start_day, end_day)` (returning an integer day in
/// `[start_day, end_day - 1]`).
///
/// Overflow-proof for arbitrarily small (`0.0`, `1e-300`) or large (`1e12`, `+inf`) rates.
pub fn sample_piecewise_exp(rng: &mut Pcg64, intervals: &[HazardInterval]) -> Option<i32> {
    let mut e = rng.next_exponential();
    for seg in intervals {
        let span = i64::from(seg.end_day) - i64::from(seg.start_day);
        if span <= 0 || seg.annual_rate <= 0.0 || seg.annual_rate.is_nan() {
            continue;
        }
        if seg.annual_rate.is_infinite() {
            return Some(seg.start_day);
        }
        let dt_years = span as f64 / DAYS_PER_YEAR;
        let seg_cum = seg.annual_rate * dt_years;
        if seg_cum.is_infinite() {
            return Some(seg.start_day);
        }
        if !seg_cum.is_finite() || seg_cum <= 0.0 {
            continue;
        }
        if e <= seg_cum {
            let frac = (e / seg_cum).clamp(0.0, 1.0);
            let offset = (frac * span as f64).floor() as i64;
            let day = (i64::from(seg.start_day) + offset).clamp(
                i64::from(seg.start_day),
                i64::from(seg.end_day) - 1,
            );
            return Some(day as i32);
        }
        e -= seg_cum;
    }
    None
}

/// Sample recurrent Poisson events from piecewise-constant annual hazard intervals
/// over half-open day segments `[start_day, end_day)` with refractory gap `min_gap_days`.
pub fn sample_piecewise_recurrent(
    rng: &mut Pcg64,
    intervals: &[HazardInterval],
    min_gap_days: i32,
    max_events: usize,
) -> Vec<i32> {
    let mut out = Vec::new();
    if intervals.is_empty() || max_events == 0 {
        return out;
    }
    let gap = min_gap_days.max(1);
    let mut cursor = intervals[0].start_day;
    let mut seg_idx = 0_usize;

    while out.len() < max_events && seg_idx < intervals.len() {
        let mut e = rng.next_exponential();
        let mut hit = None;
        while seg_idx < intervals.len() {
            let seg = intervals[seg_idx];
            if seg.end_day <= cursor {
                seg_idx += 1;
                continue;
            }
            let s = seg.start_day.max(cursor);
            let span = i64::from(seg.end_day) - i64::from(s);
            if span <= 0 || seg.annual_rate <= 0.0 || seg.annual_rate.is_nan() {
                seg_idx += 1;
                continue;
            }
            if seg.annual_rate.is_infinite() {
                hit = Some(s);
                break;
            }
            let seg_cum = seg.annual_rate * (span as f64 / DAYS_PER_YEAR);
            if seg_cum.is_infinite() {
                hit = Some(s);
                break;
            }
            if seg_cum <= 0.0 || !seg_cum.is_finite() {
                seg_idx += 1;
                continue;
            }
            if e <= seg_cum {
                let frac = (e / seg_cum).clamp(0.0, 1.0);
                let offset = (frac * span as f64).floor() as i64;
                let day = (i64::from(s) + offset)
                    .clamp(i64::from(s), i64::from(seg.end_day) - 1) as i32;
                hit = Some(day);
                break;
            }
            e -= seg_cum;
            seg_idx += 1;
        }
        match hit {
            Some(day) => {
                out.push(day);
                cursor = day.saturating_add(gap);
            }
            None => break,
        }
    }
    out
}

/// Sample seasonal recurrent events via exact Lewis-Shedler thinning:
/// `lambda(t) = base_annual_rate * (1 + amp * cos(2*pi * (doy(t) - peak_doy) / 365.25))`.
#[allow(clippy::too_many_arguments)]
pub fn sample_seasonal_recurrent(
    rng: &mut Pcg64,
    start_day: i32,
    end_day: i32,
    base_annual_rate: f64,
    amp: f64,
    peak_doy: f64,
    min_gap_days: i32,
    max_events: usize,
) -> Vec<i32> {
    let mut out = Vec::new();
    if end_day <= start_day
        || base_annual_rate <= 0.0
        || !base_annual_rate.is_finite()
        || max_events == 0
    {
        return out;
    }
    let amp = amp.clamp(0.0, 0.95);
    let upper_daily = (base_annual_rate * (1.0 + amp)) / DAYS_PER_YEAR;
    if upper_daily <= 0.0 || !upper_daily.is_finite() {
        return out;
    }
    let gap = min_gap_days.max(1) as f64;
    let mut t = f64::from(start_day);
    let t_end = f64::from(end_day);
    while t < t_end && out.len() < max_events {
        let rem_cum = upper_daily * (t_end - t);
        let e = rng.next_exponential();
        if e > rem_cum {
            break;
        }
        let dt = (e / upper_daily).min(t_end - t);
        let t_cand = t + dt;
        // Epoch day 0 = 1970-01-01 (day-of-year 0); mod 365.25 gives accurate seasonal phase.
        let doy = t_cand.rem_euclid(DAYS_PER_YEAR);
        let mult = 1.0 + amp * (TAU * (doy - peak_doy) / DAYS_PER_YEAR).cos();
        if rng.next_uniform_open01() * (1.0 + amp) <= mult {
            let day = (t_cand.floor() as i32).clamp(start_day, end_day - 1);
            out.push(day);
            t = f64::from(day) + gap;
        } else {
            t = t_cand;
        }
    }
    out
}

/// Exact Ogata thinning sampler for a Hawkes-excited event with time-varying piecewise
/// baseline rate, optional memoryless pre-index trigger state `initial_trigger_sum_at_ref`,
/// and time-varying COPD excitation jump at `copd_day`.
#[allow(clippy::too_many_arguments)]
pub fn sample_hawkes_events_piecewise(
    rng: &mut Pcg64,
    start_day: i32,
    end_day: i32,
    base_daily_intervals: &[HazardInterval],
    triggers: &[i32],
    initial_trigger_sum_at_ref: f64,
    ref_day: i32,
    copd_day: Option<i32>,
    alpha_no_copd: f64,
    alpha_with_copd: f64,
    decay_per_day: f64,
    min_gap_days: i32,
    max_events: usize,
) -> Vec<i32> {
    let mut events = Vec::new();
    if end_day <= start_day || max_events == 0 || base_daily_intervals.is_empty() {
        return events;
    }
    let mut t = f64::from(start_day);
    let t_end = f64::from(end_day);
    let ref_f = f64::from(ref_day);
    let copd_f = copd_day.map(f64::from);

    let base_at = |x: f64| -> (f64, f64) {
        let xd = x.floor() as i32;
        for seg in base_daily_intervals {
            if xd >= seg.start_day && xd < seg.end_day {
                return (seg.annual_rate, f64::from(seg.end_day));
            }
        }
        let last = base_daily_intervals[base_daily_intervals.len() - 1];
        (last.annual_rate, f64::from(last.end_day))
    };

    while t < t_end && events.len() < max_events {
        let (base_now, seg_end) = base_at(t);
        let has_copd_now = copd_f.is_some_and(|cd| t >= cd);
        let alpha_now = if has_copd_now {
            alpha_with_copd
        } else {
            alpha_no_copd
        };

        let mut exc_now = if initial_trigger_sum_at_ref > 0.0 && t >= ref_f {
            alpha_now * initial_trigger_sum_at_ref * (-decay_per_day * (t - ref_f)).exp()
        } else {
            0.0
        };
        let mut next_jump = seg_end.min(t_end);
        if let Some(cd) = copd_f {
            if cd > t && cd < next_jump {
                next_jump = cd;
            }
        }
        for &tr in triggers {
            let tr_f = f64::from(tr);
            if tr_f <= t {
                exc_now += alpha_now * (-decay_per_day * (t - tr_f)).exp();
            } else if tr_f < next_jump {
                next_jump = tr_f;
            }
        }

        let lambda_bar = base_now + exc_now;
        if lambda_bar <= 1e-12 || !lambda_bar.is_finite() {
            if next_jump < t_end {
                t = next_jump;
                continue;
            }
            break;
        }
        let max_cum = lambda_bar * (next_jump - t);
        let e = rng.next_exponential();
        if e >= max_cum {
            if next_jump >= t_end {
                break;
            }
            t = next_jump;
            continue;
        }
        let t_cand = t + (e / lambda_bar);
        let mut exc_cand = if initial_trigger_sum_at_ref > 0.0 && t_cand >= ref_f {
            alpha_now * initial_trigger_sum_at_ref * (-decay_per_day * (t_cand - ref_f)).exp()
        } else {
            0.0
        };
        for &tr in triggers {
            let tr_f = f64::from(tr);
            if tr_f <= t_cand {
                exc_cand += alpha_now * (-decay_per_day * (t_cand - tr_f)).exp();
            }
        }
        let lambda_cand = base_now + exc_cand;
        if rng.next_uniform_open01() * lambda_bar <= lambda_cand {
            let day = (t_cand.floor() as i32).clamp(start_day, end_day - 1);
            events.push(day);
            t = f64::from(day.saturating_add(min_gap_days.max(1)));
        } else {
            t = t_cand;
        }
    }
    events
}

/// Exact inverse-CDF piecewise Gompertz death day sampler over `[start_day, end_day]`
/// incorporating arbitrary overlapping chronic/acute `DeathModifier` intervals.
pub fn sample_piecewise_gompertz(
    rng: &mut Pcg64,
    start_day: i32,
    end_day: i32,
    birth_day: i32,
    base_death_eta: f64,
    modifiers: &[DeathModifier],
) -> Option<i32> {
    if end_day <= start_day {
        return None;
    }
    let mut cuts = Vec::with_capacity(2 + modifiers.len() * 2);
    cuts.push(start_day);
    cuts.push(end_day);
    for m in modifiers {
        if m.start_day > start_day && m.start_day < end_day {
            cuts.push(m.start_day);
        }
        if m.end_day > start_day && m.end_day < end_day {
            cuts.push(m.end_day);
        }
    }
    cuts.sort_unstable();
    cuts.dedup();

    let mut e = rng.next_exponential();
    for win in cuts.windows(2) {
        let s = win[0];
        let e_day = win[1];
        let span = i64::from(e_day) - i64::from(s);
        if span <= 0 {
            continue;
        }
        let mut shift = 0.0;
        for m in modifiers {
            if m.start_day <= s && m.end_day >= e_day {
                shift += m.log_hr;
            }
        }
        let eta = base_death_eta + shift;
        let age0 = ((i64::from(s) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(0.0);
        let dt_years = span as f64 / DAYS_PER_YEAR;
        let seg_h = death_cum_hazard(age0, dt_years, eta);
        if seg_h.is_infinite() {
            return Some(s);
        }
        if e <= seg_h {
            let exp0 = eta + DEATH_BETA * age0;
            let denom = DEATH_ALPHA0 * exp0.exp();
            let dt = if denom <= 0.0 || !denom.is_finite() {
                0.0
            } else {
                ((DEATH_BETA * e) / denom).ln_1p() / DEATH_BETA
            };
            let offset = if dt.is_finite() && dt >= 0.0 {
                (dt * DAYS_PER_YEAR).floor() as i64
            } else {
                0
            };
            let day = (i64::from(s) + offset).clamp(i64::from(s), i64::from(e_day) - 1);
            return Some(day as i32);
        }
        e -= seg_h;
    }
    None
}

// ---------------------------------------------------------------------------
// Adaptive Composite 16-Point Gauss-Legendre Competing-Risk Quadrature
// ---------------------------------------------------------------------------

const GL16_X: [f64; 16] = [
    -0.9894009349916499,
    -0.9445750230732326,
    -0.8656312023878318,
    -0.755_404_408_355_003,
    -0.6178762444026438,
    -0.4580167776572274,
    -0.2816035507792589,
    -0.0950125098376374,
    0.0950125098376374,
    0.2816035507792589,
    0.4580167776572274,
    0.6178762444026438,
    0.755_404_408_355_003,
    0.8656312023878318,
    0.9445750230732326,
    0.9894009349916499,
];

const GL16_W: [f64; 16] = [
    0.0271524594117541,
    0.0622535239386479,
    0.0951585116824928,
    0.1246289712555339,
    0.1495959888165767,
    0.1691565193950025,
    0.1826034150449236,
    0.1894506104550685,
    0.1894506104550685,
    0.1826034150449236,
    0.1691565193950025,
    0.1495959888165767,
    0.1246289712555339,
    0.0951585116824928,
    0.0622535239386479,
    0.0271524594117541,
];

/// Exact cause-specific cumulative incidence, competing death risk, and event-free survival.
#[derive(Clone, Copy, Debug)]
pub struct CompetingRiskSummary {
    /// Exact cause-specific cumulative incidence `P(T_k <= h, T_k < T_death)`.
    pub true_risk: f64,
    /// Exact event-free survival `P(T_k > h, T_death > h)`.
    pub true_survival: f64,
    /// Exact competing mortality before event `P(T_death <= h, T_death < T_k)`.
    pub true_competing_death_risk: f64,
    /// Instantaneous annual event hazard rate `lambda_k(t_0)`.
    pub true_annual_hazard: f64,
}

/// Exact cumulative event hazard over `[0, u]` (years) for `r0 + amp * exp(-decay * t)`.
#[inline]
fn segment_event_cum_hazard(r0: f64, amp: f64, decay: f64, u: f64) -> f64 {
    if amp <= 0.0 {
        r0 * u
    } else if decay > 1e-12 {
        r0 * u - amp * (-decay * u).exp_m1() / decay
    } else {
        (r0 + amp) * u
    }
}

/// Integrate one smooth sub-interval `[age0, age0 + dt_years]` with adaptive subdivision
/// so quadrature error stays below `1e-12` even at stiff hazards (`rate > 1000/yr`)
/// or sharp exponentially decaying Hawkes spikes.
#[allow(clippy::too_many_arguments)]
fn integrate_subsegment(
    age0: f64,
    dt_years: f64,
    event_rate: f64,
    hawkes_amp: f64,
    hawkes_decay: f64,
    death_eta: f64,
    cum_h: &mut f64,
    cif_event: &mut f64,
    cif_death: &mut f64,
) {
    if dt_years <= 0.0 || *cum_h > 700.0 {
        return;
    }
    let has_hawkes = hawkes_amp > 0.0 && hawkes_decay > 1e-12;
    // If an active Hawkes spike spans > 6 e-foldings across a long segment, split at 6 e-foldings
    // so the sharp active spike is resolved to full GL16 accuracy without over-subdividing the tail.
    if has_hawkes && hawkes_decay * dt_years > 6.0 {
        let dt_head = 6.0 / hawkes_decay;
        integrate_subsegment(
            age0,
            dt_head,
            event_rate,
            hawkes_amp,
            hawkes_decay,
            death_eta,
            cum_h,
            cif_event,
            cif_death,
        );
        let amp_tail = hawkes_amp * (-6.0_f64).exp();
        integrate_subsegment(
            age0 + dt_head,
            dt_years - dt_head,
            event_rate,
            if amp_tail > 1e-14 { amp_tail } else { 0.0 },
            hawkes_decay,
            death_eta,
            cum_h,
            cif_event,
            cif_death,
        );
        return;
    }

    let lam_d_start = death_hazard_at_age(age0, death_eta);
    let lam_d_end = death_hazard_at_age(age0 + dt_years, death_eta);
    let h_ev_tot = segment_event_cum_hazard(event_rate, hawkes_amp, hawkes_decay, dt_years);
    let h_d_tot = death_cum_hazard(age0, dt_years, death_eta);
    let h_tot = h_ev_tot + h_d_tot;
    let total_max = event_rate + hawkes_amp.max(0.0) + lam_d_end;

    // Exact analytical asymptotic split for ultra-stiff segments (e.g. total hazard mass > 40):
    // Survival collapses rapidly while age is essentially constant at `age0`.
    if !total_max.is_finite() || !h_tot.is_finite() || (!has_hawkes && total_max * dt_years > 40.0) || (has_hawkes && h_tot > 40.0) {
        let s_start = (-*cum_h).exp();
        let ev_0 = event_rate + hawkes_amp.max(0.0);
        let total_0 = ev_0 + lam_d_start;
        if total_0.is_infinite() {
            if lam_d_start.is_infinite() && !ev_0.is_infinite() {
                *cif_death += s_start;
            } else if ev_0.is_infinite() && !lam_d_start.is_infinite() {
                *cif_event += s_start;
            } else {
                *cif_death += s_start;
            }
            *cum_h = f64::INFINITY;
            return;
        }
        // Split off the active decay head `[0, min(dt_years, 36.0 / total_0)]` (or full `dt_years`
        // if Hawkes decay reduces the effective rate) and integrate with adaptive GL16.
        let active_dt = if has_hawkes {
            dt_years
        } else {
            (36.0 / total_0.max(1e-12)).min(dt_years)
        };
        let n_sub = (((event_rate + hawkes_amp.max(0.0) + death_hazard_at_age(age0 + active_dt, death_eta))
            * active_dt
            / 0.25)
            .max(if has_hawkes {
                hawkes_decay * active_dt / 1.5
            } else {
                0.0
            })
            .ceil() as usize)
            .clamp(1, 256);
        let step = active_dt / n_sub as f64;
        let mut amp_cur = hawkes_amp.max(0.0);
        let decay_step = if has_hawkes {
            (-hawkes_decay * step).exp()
        } else {
            1.0
        };
        for k in 0..n_sub {
            let a = age0 + k as f64 * step;
            let half = 0.5 * step;
            let mut sub_ev = 0.0;
            let mut sub_de = 0.0;
            for i in 0..16 {
                let u = half * (GL16_X[i] + 1.0);
                let h_ev = segment_event_cum_hazard(event_rate, amp_cur, hawkes_decay, u);
                let h_d = death_cum_hazard(a, u, death_eta);
                let s_u = (-(*cum_h + h_ev + h_d)).exp();
                let lam_ev = if has_hawkes {
                    event_rate + amp_cur * (-hawkes_decay * u).exp()
                } else {
                    event_rate + amp_cur
                };
                let lam_d = death_hazard_at_age(a + u, death_eta);
                sub_ev += GL16_W[i] * s_u * lam_ev;
                sub_de += GL16_W[i] * s_u * lam_d;
            }
            *cif_event += sub_ev * half;
            *cif_death += sub_de * half;
            *cum_h += segment_event_cum_hazard(event_rate, amp_cur, hawkes_decay, step)
                + death_cum_hazard(a, step, death_eta);
            amp_cur *= decay_step;
            if *cum_h > 700.0 {
                return;
            }
        }
        if active_dt < dt_years {
            *cum_h += segment_event_cum_hazard(
                event_rate,
                amp_cur,
                hawkes_decay,
                dt_years - active_dt,
            ) + death_cum_hazard(age0 + active_dt, dt_years - active_dt, death_eta);
        }
        return;
    }

    let n_sub = if has_hawkes {
        ((h_tot / 0.25).max(hawkes_decay * dt_years / 1.5).ceil() as usize).clamp(1, 256)
    } else {
        ((total_max * dt_years / 0.25).ceil() as usize).clamp(1, 256)
    };
    let step = dt_years / n_sub as f64;
    let mut amp_cur = hawkes_amp.max(0.0);
    let decay_step = if has_hawkes {
        (-hawkes_decay * step).exp()
    } else {
        1.0
    };
    for k in 0..n_sub {
        let a = age0 + k as f64 * step;
        let half = 0.5 * step;
        let mut sub_ev = 0.0;
        let mut sub_de = 0.0;
        for i in 0..16 {
            let u = half * (GL16_X[i] + 1.0);
            let h_ev = segment_event_cum_hazard(event_rate, amp_cur, hawkes_decay, u);
            let h_d = death_cum_hazard(a, u, death_eta);
            let s_u = (-(*cum_h + h_ev + h_d)).exp();
            let lam_ev = if has_hawkes {
                event_rate + amp_cur * (-hawkes_decay * u).exp()
            } else {
                event_rate + amp_cur
            };
            let lam_d = death_hazard_at_age(a + u, death_eta);
            sub_ev += GL16_W[i] * s_u * lam_ev;
            sub_de += GL16_W[i] * s_u * lam_d;
        }
        *cif_event += sub_ev * half;
        *cif_death += sub_de * half;
        *cum_h += segment_event_cum_hazard(event_rate, amp_cur, hawkes_decay, step)
            + death_cum_hazard(a, step, death_eta);
        amp_cur *= decay_step;
        if *cum_h > 700.0 {
            return;
        }
    }
}

/// Evaluate exact competing-risk probabilities across arbitrary piecewise segments.
pub fn exact_competing_risk_piecewise(
    birth_day: i32,
    base_death_eta: f64,
    segments: &[CompetingSegment],
    initial_event_rate: f64,
) -> CompetingRiskSummary {
    if segments.is_empty() {
        return CompetingRiskSummary {
            true_risk: 0.0,
            true_survival: 1.0,
            true_competing_death_risk: 0.0,
            true_annual_hazard: initial_event_rate,
        };
    }

    let mut cum_h = 0.0;
    let mut cif_event = 0.0;
    let mut cif_death = 0.0;

    for seg in segments {
        let dt_days = seg.end_day - seg.start_day;
        if dt_days <= 0.0 {
            continue;
        }
        let dt_years = dt_days / DAYS_PER_YEAR;
        let age0 = ((seg.start_day - f64::from(birth_day)) / DAYS_PER_YEAR).max(0.0);
        let eta = base_death_eta + seg.death_eta_shift;
        integrate_subsegment(
            age0,
            dt_years,
            seg.event_rate.max(0.0),
            seg.hawkes_amp.max(0.0),
            seg.hawkes_decay.max(0.0),
            eta,
            &mut cum_h,
            &mut cif_event,
            &mut cif_death,
        );
    }

    let survival = if cum_h.is_finite() {
        (-cum_h).exp().clamp(0.0, 1.0)
    } else {
        0.0
    };
    CompetingRiskSummary {
        true_risk: cif_event.clamp(0.0, 1.0),
        true_survival: survival,
        true_competing_death_risk: cif_death.clamp(0.0, 1.0),
        true_annual_hazard: initial_event_rate,
    }
}

/// Evaluate exact competing-risk `(cum_event_risk, event_free_survival)` at every sorted
/// checkpoint day in `checkpoints` in a single left-to-right pass over `segments`.
///
/// Assumes every checkpoint in `checkpoints` appears as a segment boundary (inserted in `cuts`).
pub fn exact_competing_risk_piecewise_checkpoints(
    birth_day: i32,
    base_death_eta: f64,
    segments: &[CompetingSegment],
    checkpoints: &[f64],
) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 1.0); checkpoints.len()];
    if checkpoints.is_empty() {
        return out;
    }
    let mut cum_h = 0.0;
    let mut cif_event = 0.0;
    let mut cif_death = 0.0;
    let mut cp_idx = 0_usize;

    let first_start = segments.first().map_or(f64::INFINITY, |s| s.start_day);
    while cp_idx < checkpoints.len() && checkpoints[cp_idx] <= first_start {
        out[cp_idx] = (0.0, 1.0);
        cp_idx += 1;
    }

    for seg in segments {
        let dt_days = seg.end_day - seg.start_day;
        if dt_days > 0.0 {
            let dt_years = dt_days / DAYS_PER_YEAR;
            let age0 = ((seg.start_day - f64::from(birth_day)) / DAYS_PER_YEAR).max(0.0);
            let eta = base_death_eta + seg.death_eta_shift;
            integrate_subsegment(
                age0,
                dt_years,
                seg.event_rate.max(0.0),
                seg.hawkes_amp.max(0.0),
                seg.hawkes_decay.max(0.0),
                eta,
                &mut cum_h,
                &mut cif_event,
                &mut cif_death,
            );
        }
        let surv = if cum_h.is_finite() {
            (-cum_h).exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
        let risk = cif_event.clamp(0.0, 1.0);
        while cp_idx < checkpoints.len() && checkpoints[cp_idx] <= seg.end_day + 1e-9 {
            out[cp_idx] = (risk, surv);
            cp_idx += 1;
        }
    }
    let final_surv = if cum_h.is_finite() {
        (-cum_h).exp().clamp(0.0, 1.0)
    } else {
        0.0
    };
    let final_risk = cif_event.clamp(0.0, 1.0);
    while cp_idx < checkpoints.len() {
        out[cp_idx] = (final_risk, final_surv);
        cp_idx += 1;
    }
    out
}

/// Evaluate exact all-cause piecewise Gompertz `(death_risk, survival)` at sorted `checkpoints`.
pub fn exact_all_cause_death_piecewise_checkpoints(
    start_day: f64,
    end_day: f64,
    birth_day: i32,
    base_death_eta: f64,
    modifiers: &[DeathModifier],
    checkpoints: &[f64],
) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 1.0); checkpoints.len()];
    if checkpoints.is_empty() || end_day <= start_day {
        return out;
    }
    let mut cuts = Vec::with_capacity(2 + modifiers.len() * 2 + checkpoints.len());
    cuts.push(start_day);
    cuts.push(end_day);
    for &cp in checkpoints {
        if cp > start_day && cp < end_day {
            cuts.push(cp);
        }
    }
    for m in modifiers {
        let ms = f64::from(m.start_day);
        let me = f64::from(m.end_day);
        if ms > start_day && ms < end_day {
            cuts.push(ms);
        }
        if me > start_day && me < end_day {
            cuts.push(me);
        }
    }
    cuts.sort_by(|a, b| a.total_cmp(b));
    cuts.dedup();

    let mut cp_idx = 0_usize;
    while cp_idx < checkpoints.len() && checkpoints[cp_idx] <= start_day {
        out[cp_idx] = (0.0, 1.0);
        cp_idx += 1;
    }
    let mut cum_h = 0.0_f64;
    for win in cuts.windows(2) {
        let s = win[0];
        let e = win[1];
        if e > s && cum_h.is_finite() {
            let mid = 0.5 * (s + e);
            let mut shift = 0.0;
            for m in modifiers {
                if f64::from(m.start_day) <= mid && f64::from(m.end_day) >= mid {
                    shift += m.log_hr;
                }
            }
            let age0 = ((s - f64::from(birth_day)) / DAYS_PER_YEAR).max(0.0);
            let dt_years = (e - s) / DAYS_PER_YEAR;
            cum_h += death_cum_hazard(age0, dt_years, base_death_eta + shift);
        }
        let surv = if cum_h.is_finite() {
            (-cum_h).exp().clamp(0.0, 1.0)
        } else {
            0.0
        };
        let risk = (1.0 - surv).clamp(0.0, 1.0);
        while cp_idx < checkpoints.len() && checkpoints[cp_idx] <= e + 1e-9 {
            out[cp_idx] = (risk, surv);
            cp_idx += 1;
        }
    }
    let final_surv = if cum_h.is_finite() {
        (-cum_h).exp().clamp(0.0, 1.0)
    } else {
        0.0
    };
    let final_risk = (1.0 - final_surv).clamp(0.0, 1.0);
    while cp_idx < checkpoints.len() {
        out[cp_idx] = (final_risk, final_surv);
        cp_idx += 1;
    }
    out
}

/// Convenience wrapper for single-segment constant-rate competing-risk evaluation.
pub fn exact_competing_risk(
    event_annual_rate: f64,
    age_at_index_years: f64,
    death_eta: f64,
    horizon_days: f64,
) -> CompetingRiskSummary {
    let h_days = horizon_days.max(0.0);
    if h_days == 0.0 {
        return CompetingRiskSummary {
            true_risk: 0.0,
            true_survival: 1.0,
            true_competing_death_risk: 0.0,
            true_annual_hazard: event_annual_rate,
        };
    }
    let start_day = age_at_index_years * DAYS_PER_YEAR;
    let seg = CompetingSegment {
        start_day,
        end_day: start_day + h_days,
        event_rate: event_annual_rate,
        death_eta_shift: 0.0,
        hawkes_amp: 0.0,
        hawkes_decay: 0.0,
    };
    exact_competing_risk_piecewise(0, death_eta, &[seg], event_annual_rate)
}

/// Exact all-cause piecewise Gompertz mortality probability across `DeathModifier` segments.
pub fn exact_all_cause_death_piecewise(
    start_day: f64,
    end_day: f64,
    birth_day: i32,
    base_death_eta: f64,
    modifiers: &[DeathModifier],
) -> CompetingRiskSummary {
    let initial_age = ((start_day - f64::from(birth_day)) / DAYS_PER_YEAR).max(0.0);
    let mut initial_shift = 0.0;
    for m in modifiers {
        if f64::from(m.start_day) <= start_day && f64::from(m.end_day) > start_day {
            initial_shift += m.log_hr;
        }
    }
    let initial_rate = death_hazard_at_age(initial_age, base_death_eta + initial_shift);
    if end_day <= start_day {
        return CompetingRiskSummary {
            true_risk: 0.0,
            true_survival: 1.0,
            true_competing_death_risk: 0.0,
            true_annual_hazard: initial_rate,
        };
    }

    let mut cuts = Vec::with_capacity(2 + modifiers.len() * 2);
    cuts.push(start_day);
    cuts.push(end_day);
    for m in modifiers {
        let ms = f64::from(m.start_day);
        let me = f64::from(m.end_day);
        if ms > start_day && ms < end_day {
            cuts.push(ms);
        }
        if me > start_day && me < end_day {
            cuts.push(me);
        }
    }
    cuts.sort_by(|a, b| a.total_cmp(b));
    cuts.dedup();

    let mut cum_h = 0.0;
    for win in cuts.windows(2) {
        let s = win[0];
        let e = win[1];
        if e <= s {
            continue;
        }
        let mid = 0.5 * (s + e);
        let mut shift = 0.0;
        for m in modifiers {
            if f64::from(m.start_day) <= mid && f64::from(m.end_day) >= mid {
                shift += m.log_hr;
            }
        }
        let age0 = ((s - f64::from(birth_day)) / DAYS_PER_YEAR).max(0.0);
        let dt_years = (e - s) / DAYS_PER_YEAR;
        cum_h += death_cum_hazard(age0, dt_years, base_death_eta + shift);
        if !cum_h.is_finite() {
            break;
        }
    }
    let survival = if cum_h.is_finite() {
        (-cum_h).exp().clamp(0.0, 1.0)
    } else {
        0.0
    };
    let risk = (1.0 - survival).clamp(0.0, 1.0);
    CompetingRiskSummary {
        true_risk: risk,
        true_survival: survival,
        true_competing_death_risk: 0.0,
        true_annual_hazard: initial_rate,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::StreamDomain;

    #[test]
    fn competing_risk_partition_of_unity_normal_and_stiff() {
        for rate in [0.0, 0.001, 0.08, 2.5, 50.0, 500.0, 5_000.0] {
            let res = exact_competing_risk(rate, 72.0, 0.4, 365.25 * 5.0);
            let sum = res.true_risk + res.true_competing_death_risk + res.true_survival;
            assert!(
                res.true_risk.is_finite()
                    && res.true_survival.is_finite()
                    && res.true_competing_death_risk.is_finite(),
                "non-finite output at rate={rate}: {res:?}"
            );
            assert!(
                (sum - 1.0).abs() < 1e-10,
                "partition of unity failed at rate={rate}: sum={sum}"
            );
        }
    }

    #[test]
    fn piecewise_exp_no_overflow_at_tiny_and_huge_rates() {
        let mut rng = Pcg64::for_person(1, 1, StreamDomain::Biology);
        let tiny = [HazardInterval {
            start_day: 0,
            end_day: 3_650,
            annual_rate: 1e-300,
        }];
        for _ in 0..1_000 {
            assert_eq!(sample_piecewise_exp(&mut rng, &tiny), None);
        }
        let huge = [HazardInterval {
            start_day: 100,
            end_day: 200,
            annual_rate: 1e12,
        }];
        assert_eq!(sample_piecewise_exp(&mut rng, &huge), Some(100));
    }

    #[test]
    fn piecewise_gompertz_matches_analytical_death_risk() {
        let birth_day = -25_567; // ~70 years old at day 0
        let base_eta = 0.3;
        let mods = [
            DeathModifier {
                start_day: 100,
                end_day: 130,
                log_hr: 2.8,
            },
            DeathModifier {
                start_day: 200,
                end_day: 730,
                log_hr: 0.85,
            },
        ];
        let exact = exact_all_cause_death_piecewise(0.0, 730.0, birth_day, base_eta, &mods);
        let n = 40_000_usize;
        let mut deaths = 0_usize;
        for pid in 1..=n as u64 {
            let mut rng = Pcg64::for_person(42, pid, StreamDomain::Biology);
            if sample_piecewise_gompertz(&mut rng, 0, 730, birth_day, base_eta, &mods).is_some() {
                deaths += 1;
            }
        }
        let emp = deaths as f64 / n as f64;
        let se = (exact.true_risk * (1.0 - exact.true_risk) / n as f64).sqrt();
        assert!(
            (emp - exact.true_risk).abs() < 3.5 * se,
            "piecewise Gompertz mismatch: emp={emp:.5} vs exact={:.5}",
            exact.true_risk
        );
    }

    #[test]
    fn monte_carlo_matches_exact_competing_risk_piecewise() {
        let birth_day = -25_567; // ~70y
        let base_eta = 0.4;
        let segs = [
            CompetingSegment {
                start_day: 0.0,
                end_day: 365.0,
                event_rate: 0.05,
                death_eta_shift: 0.0,
                hawkes_amp: 0.0,
                hawkes_decay: 0.0,
            },
            CompetingSegment {
                start_day: 365.0,
                end_day: 730.0,
                event_rate: 0.20,
                death_eta_shift: 0.60,
                hawkes_amp: 0.0,
                hawkes_decay: 0.0,
            },
        ];
        let exact = exact_competing_risk_piecewise(birth_day, base_eta, &segs, 0.05);
        let ev_intervals = [
            HazardInterval {
                start_day: 0,
                end_day: 365,
                annual_rate: 0.05,
            },
            HazardInterval {
                start_day: 365,
                end_day: 730,
                annual_rate: 0.20,
            },
        ];
        let d_mods = [DeathModifier {
            start_day: 365,
            end_day: 730,
            log_hr: 0.60,
        }];
        let n = 40_000_usize;
        let mut hits_e = 0_usize;
        let mut hits_d = 0_usize;
        for pid in 1..=n as u64 {
            let mut rng = Pcg64::for_person(999, pid, StreamDomain::Biology);
            let td = sample_piecewise_gompertz(&mut rng, 0, 730, birth_day, base_eta, &d_mods);
            let te = sample_piecewise_exp(&mut rng, &ev_intervals);
            match (te, td) {
                (Some(e), Some(d)) if e < d => hits_e += 1,
                (Some(e), Some(d)) if d < e => hits_d += 1,
                (Some(_), None) => hits_e += 1,
                (None, Some(_)) => hits_d += 1,
                _ => {}
            }
        }
        let emp_e = hits_e as f64 / n as f64;
        let emp_d = hits_d as f64 / n as f64;
        let se_e = (exact.true_risk * (1.0 - exact.true_risk) / n as f64).sqrt();
        let se_d = (exact.true_competing_death_risk * (1.0 - exact.true_competing_death_risk)
            / n as f64)
            .sqrt();
        assert!(
            (emp_e - exact.true_risk).abs() < 3.5 * se_e,
            "piecewise event CIF mismatch: emp={emp_e:.5} vs exact={:.5}",
            exact.true_risk
        );
        assert!(
            (emp_d - exact.true_competing_death_risk).abs() < 3.5 * se_d,
            "piecewise death CIF mismatch: emp={emp_d:.5} vs exact={:.5}",
            exact.true_competing_death_risk
        );
    }

    #[test]
    fn seasonal_recurrent_peaks_in_winter() {
        let mut winter = 0_usize;
        let mut summer = 0_usize;
        for pid in 1..=3_000_u64 {
            let mut rng = Pcg64::for_person(11, pid, StreamDomain::Biology);
            for d in sample_seasonal_recurrent(&mut rng, 16_801, 20_088, 0.08, 0.65, 15.0, 90, 4) {
                let doy = f64::from(d).rem_euclid(DAYS_PER_YEAR);
                if !(45.0..=320.0).contains(&doy) {
                    winter += 1;
                } else if (135.0..=225.0).contains(&doy) {
                    summer += 1;
                }
            }
        }
        assert!(
            winter > summer * 2,
            "seasonal flu did not peak in winter: winter={winter}, summer={summer}"
        );
    }

    #[test]
    fn monte_carlo_matches_exact_hawkes_competing_risk() {
        let birth_day = -25_567; // ~70y at day 0
        let base_eta = 0.25;
        let base_daily = 0.0002; // ~0.073/yr
        let alpha_daily = 0.045; // sharp Hawkes spike ~16.4/yr decaying at 0.14/d
        let decay_daily = 0.14;
        let trigger_day = 20_i32;

        // Exact 2-segment competing risk: [0, 20) base only; [20, 120) base + Hawkes spike
        let segs = [
            CompetingSegment {
                start_day: 0.0,
                end_day: f64::from(trigger_day),
                event_rate: base_daily * DAYS_PER_YEAR,
                death_eta_shift: 0.0,
                hawkes_amp: 0.0,
                hawkes_decay: 0.0,
            },
            CompetingSegment {
                start_day: f64::from(trigger_day),
                end_day: 120.0,
                event_rate: base_daily * DAYS_PER_YEAR,
                death_eta_shift: 0.0,
                hawkes_amp: alpha_daily * DAYS_PER_YEAR,
                hawkes_decay: decay_daily * DAYS_PER_YEAR,
            },
        ];
        let exact = exact_competing_risk_piecewise(birth_day, base_eta, &segs, base_daily * DAYS_PER_YEAR);
        let sum = exact.true_risk + exact.true_survival + exact.true_competing_death_risk;
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "Hawkes competing-risk partition of unity failed: sum={sum}"
        );
        assert!(exact.true_risk > 0.20, "expected substantial Hawkes risk, got {}", exact.true_risk);

        let base_ints = [HazardInterval {
            start_day: 0,
            end_day: 120,
            annual_rate: base_daily,
        }];
        let triggers = [trigger_day];
        let n = 40_000_usize;
        let mut hits_e = 0_usize;
        let mut hits_d = 0_usize;
        for pid in 1..=n as u64 {
            let mut rng = Pcg64::for_person(777, pid, StreamDomain::Biology);
            let td = sample_piecewise_gompertz(&mut rng, 0, 120, birth_day, base_eta, &[]);
            let evs = sample_hawkes_events_piecewise(
                &mut rng,
                0,
                120,
                &base_ints,
                &triggers,
                0.0,
                0,
                None,
                alpha_daily,
                alpha_daily,
                decay_daily,
                30,
                1,
            );
            let te = evs.first().copied();
            match (te, td) {
                (Some(e), Some(d)) if e < d => hits_e += 1,
                (Some(e), Some(d)) if d < e => hits_d += 1,
                (Some(_), None) => hits_e += 1,
                (None, Some(_)) => hits_d += 1,
                _ => {}
            }
        }
        let emp_e = hits_e as f64 / n as f64;
        let emp_d = hits_d as f64 / n as f64;
        let se_e = (exact.true_risk * (1.0 - exact.true_risk) / n as f64).sqrt();
        let se_d = (exact.true_competing_death_risk * (1.0 - exact.true_competing_death_risk)
            / n as f64)
            .sqrt();
        assert!(
            (emp_e - exact.true_risk).abs() < 3.5 * se_e,
            "Hawkes event CIF mismatch: emp={emp_e:.5} vs exact={:.5} (se={se_e:.5})",
            exact.true_risk
        );
        assert!(
            (emp_d - exact.true_competing_death_risk).abs() < 3.5 * se_d,
            "Hawkes death CIF mismatch: emp={emp_d:.5} vs exact={:.5} (se={se_d:.5})",
            exact.true_competing_death_risk
        );
    }
}
