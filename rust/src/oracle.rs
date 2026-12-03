//! Rayon-parallel exact analytical oracle evaluation (`true_risk`, `true_survival`,
//! `true_competing_death_risk`, `true_annual_hazard`, and counterfactuals `Y(1)` vs `Y(0)`).
//!
//! Calls the exact same single-source-of-truth hazard kernels in `hazards.rs` used during
//! Layer-1 generation, using Rao-Blackwellized forward conditioning over strictly future
//! upstream covariate transitions (`(t_0, t_end]`) combined with exact adaptive composite
//! 16-point Gauss-Legendre competing-risk quadrature and Common Random Numbers (CRN).

use rayon::prelude::*;

use crate::biology::{DAYS_PER_YEAR, NEGATIVE_CONTROL_CONDITIONS};
use crate::calendar::{parse_iso_date, ymd_to_days};
use crate::hazards::{
    afib_annual_rate, age_gate_day, ami_annual_rate, anticoag_stop_annual_rate, build_breakpoints,
    cad_annual_rate, chf_annual_rate, ckd_annual_rate, clinical_shock_multiplier,
    copd_annual_rate, death_linear_predictor, dementia_annual_rate,
    exact_all_cause_death_piecewise, exact_competing_risk_piecewise, gi_bleed_annual_rate,
    gi_bleed_celecoxib_log_hr, htn_annual_rate, lipid_annual_rate, malignancy_annual_rate,
    negative_control_annual_rate, nsaid_stop_annual_rate, oa_annual_rate, p_afib_doac_fn,
    p_afib_treat_fn, p_celecoxib_fn, p_ppi_fn, pathway_override, pneumonia_alpha_daily,
    pneumonia_base_daily_rate, push_clinical_shock_cuts, sample_hawkes_events_piecewise,
    sample_piecewise_exp, sample_piecewise_recurrent, sample_seasonal_recurrent, sigmoid,
    stroke_annual_rate, stroke_anticoag_log_hr, t2dm_annual_rate, ulcer_annual_rate, year_bin_age,
    AnticoagArm, CompetingRiskSummary, CompetingSegment, DeathModifier, HazardInterval, NsaidArm,
    PpiArm, DEATH_SHIFT_CHF, DEATH_SHIFT_CKD, DEATH_SHIFT_DEMENTIA, DEATH_SHIFT_MALIG,
    DEATH_SPIKE_AMI, DEATH_SPIKE_AMI_DAYS, DEATH_SPIKE_COVID, DEATH_SPIKE_COVID_DAYS,
    DEATH_SPIKE_GIBLEED, DEATH_SPIKE_GIBLEED_DAYS, DEATH_SPIKE_SEPSIS, DEATH_SPIKE_SEPSIS_DAYS,
    DEATH_SPIKE_STROKE, DEATH_SPIKE_STROKE_DAYS, GI_BLEED_ANTICOAG_LOG_HR,
    GI_BLEED_NONSELECTIVE_LOG_HR, GI_BLEED_PPI_LOG_HR, GI_BLEED_REFRACTORY_DAYS,
    OA_NSAID_INIT_ANNUAL_RATE,
};
use crate::rng::{Pcg64, StreamDomain};
use crate::spec::{SimulationSpec, MAX_NEGATIVE_CONTROLS};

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

/// Sentinel for absent date in `i32` epoch-day arrays.
pub const NO_DAY: i32 = i32::MIN;

/// Number of Rao-Blackwellized forward trajectories per person (with O(1) no-jump cache).
const RB_TRAJECTORIES: usize = 128;

/// Supported exact-oracle target outcomes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleOutcome {
    GiBleed,
    Stroke,
    Ami,
    Death,
    NegativeControl(usize),
}

impl OracleOutcome {
    pub fn parse(name: &str) -> Result<Self, String> {
        let lower = name.trim().to_ascii_lowercase();
        match lower.as_str() {
            "gi_bleed" | "gibleed" | "192671" => Ok(Self::GiBleed),
            "stroke" | "ischemic_stroke" | "443454" => Ok(Self::Stroke),
            "ami" | "mi" | "312327" => Ok(Self::Ami),
            "death" | "all_cause_death" | "mortality" => Ok(Self::Death),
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
                    "unsupported oracle outcome '{name}'; expected 'gi_bleed', 'stroke', 'ami', 'death', \
                     'negative_control:<0..{}>', or a negative-control concept_id",
                    MAX_NEGATIVE_CONTROLS - 1
                ))
            }
        }
    }

    pub fn nc_concept_id(self) -> Option<i32> {
        match self {
            Self::NegativeControl(idx) => NEGATIVE_CONTROL_CONDITIONS.get(idx).copied(),
            _ => None,
        }
    }
}

/// Supported counterfactual treatment interventions `do(A = a)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreatmentIntervention {
    Observed,
    Nsaid(NsaidArm),
    Anticoag(AnticoagArm),
    Ppi(PpiArm),
}

impl TreatmentIntervention {
    fn parse_explicit(name: &str) -> Result<Option<Self>, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "observed" => Ok(Some(Self::Observed)),
            "none" | "unexposed" => Ok(None), // Context-dependent alias resolved by outcome/peer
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
            other => Err(format!(
                "unknown treatment intervention '{other}'; expected 'observed', 'celecoxib', \
                 'non_selective_nsaid', 'no_nsaid', 'doac', 'warfarin', 'no_anticoag', \
                 'omeprazole', 'no_ppi', or 'none'"
            )),
        }
    }

    pub fn parse_for_context(
        name: &str,
        outcome: OracleOutcome,
        peer: Option<Self>,
    ) -> Result<Self, String> {
        if let Some(explicit) = Self::parse_explicit(name)? {
            return Ok(explicit);
        }
        // Resolve ambiguous "none" / "unexposed" using peer class first, then outcome default
        if let Some(p) = peer {
            return match p {
                Self::Anticoag(_) => Ok(Self::Anticoag(AnticoagArm::None)),
                Self::Ppi(_) => Ok(Self::Ppi(PpiArm::None)),
                Self::Nsaid(_) => Ok(Self::Nsaid(NsaidArm::None)),
                Self::Observed => Err("cannot pair 'none' with 'observed'".to_string()),
            };
        }
        match outcome {
            OracleOutcome::Stroke => Ok(Self::Anticoag(AnticoagArm::None)),
            _ => Ok(Self::Nsaid(NsaidArm::None)),
        }
    }

    pub fn parse_pair(
        treat_1: &str,
        treat_0: &str,
        outcome: OracleOutcome,
    ) -> Result<(Self, Self), String> {
        let e1 = Self::parse_explicit(treat_1)?;
        let e0 = Self::parse_explicit(treat_0)?;
        let a1 = match e1 {
            Some(v) => v,
            None => Self::parse_for_context(treat_1, outcome, e0)?,
        };
        let a0 = match e0 {
            Some(v) => v,
            None => Self::parse_for_context(treat_0, outcome, Some(a1))?,
        };
        Ok((a1, a0))
    }
}

/// Borrowed SoA view of cohort latent features strictly as of `t <= cohort_start_date`.
pub struct OracleCohortView<'a> {
    pub person_ids: &'a [i64],
    pub birth_days: &'a [i32],
    pub index_days: &'a [i32],
    pub u1: &'a [f64],
    pub u2: &'a [f64],
    pub u3: &'a [f64],
    pub u4: &'a [f64],
    pub u5: &'a [f64],
    pub u_unobs: &'a [f64],
    pub deprivation: &'a [f64],
    pub care_seeking: &'a [f64],
    pub adherence_pdc: &'a [f64],
    pub provider_iv_nsaid: &'a [f64],
    pub provider_iv_anticoag: &'a [f64],
    pub state_flags: &'a [u32],
    pub nsaid_arm: &'a [i32],
    pub anticoag_arm: &'a [i32],
    pub last_gi_days: &'a [i32],
    pub last_ami_days: &'a [i32],
    pub last_stroke_days: &'a [i32],
    pub last_sepsis_days: &'a [i32],
    pub last_covid_days: &'a [i32],
    pub last_flu_days: &'a [i32],
    pub last_pneum_days: &'a [i32],
    /// Bit-packed recurrent event counts strictly at `<= t0`:
    /// bits `0..8` = GI bleed (max 3), `8..16` = Flu (max 3),
    /// `16..24` = COVID (max 2), `24..32` = Pneumonia (max 3).
    pub prior_counts: &'a [u32],
    /// Exact memoryless Hawkes trigger sum at `t0`:
    /// `sum_{d in flu U covid, d <= t0} exp(-0.14 * (t0 - d))`.
    pub hawkes_trigger_sum: &'a [f64],
}

impl<'a> OracleCohortView<'a> {
    pub fn len(&self) -> usize {
        self.person_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.person_ids.is_empty()
    }

    pub fn validate_lengths(&self) -> Result<(), String> {
        let n = self.len();
        let all = [
            self.birth_days.len(),
            self.index_days.len(),
            self.u1.len(),
            self.u2.len(),
            self.u3.len(),
            self.u4.len(),
            self.u5.len(),
            self.u_unobs.len(),
            self.deprivation.len(),
            self.care_seeking.len(),
            self.adherence_pdc.len(),
            self.provider_iv_nsaid.len(),
            self.provider_iv_anticoag.len(),
            self.state_flags.len(),
            self.nsaid_arm.len(),
            self.anticoag_arm.len(),
            self.last_gi_days.len(),
            self.last_ami_days.len(),
            self.last_stroke_days.len(),
            self.last_sepsis_days.len(),
            self.last_covid_days.len(),
            self.last_flu_days.len(),
            self.last_pneum_days.len(),
            self.prior_counts.len(),
            self.hawkes_trigger_sum.len(),
        ];
        if all.iter().any(|&l| l != n) {
            return Err(
                "all cohort feature arrays passed to oracle must have identical length".to_string(),
            );
        }
        Ok(())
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
struct ForwardState {
    htn_day: Option<i32>,
    t2dm_day: Option<i32>,
    cad_day: Option<i32>,
    afib_day: Option<i32>,
    ulcer_day: Option<i32>,
    nsaid_arm: NsaidArm,
    nsaid_window: Option<(i32, i32)>,
    anticoag_arm: AnticoagArm,
    anticoag_window: Option<(i32, i32)>,
    ppi_window: Option<(i32, i32)>,
    death_mods: Vec<DeathModifier>,
}

/// Evaluate exact piecewise competing-risk summary on a realized `ForwardState`.
#[allow(clippy::too_many_arguments)]
fn integrate_trajectory(
    state: &ForwardState,
    win_start: i32,
    t_end_f: f64,
    cal_start: i32,
    birth_day: i32,
    u: [f64; 5],
    u_unobs: f64,
    care_seeking: f64,
    base_death_eta: f64,
    outcome: OracleOutcome,
    target_blocked: bool,
    last_gi_day: i32,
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

    // Collect exact breakpoints across yearly age grid, event covariates, and death modifiers
    let mut cuts = Vec::with_capacity(24 + state.death_mods.len() * 2);
    cuts.push(eff_start_f);
    cuts.push(t_end_f);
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
        }
        OracleOutcome::NegativeControl(_) | OracleOutcome::Death => {}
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
            OracleOutcome::NegativeControl(_) | OracleOutcome::Death => {}
        }
        for d in shock_cuts {
            push_cut(d);
        }
    }

    cuts.sort_by(|a, b| a.total_cmp(b));
    cuts.dedup();

    let age25_d = age_gate_day(birth_day, 25.0);
    let gi_refractory_end = if last_gi_day != NO_DAY {
        last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS)
    } else {
        i32::MIN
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
                        gi_bleed_annual_rate(
                            u,
                            age,
                            u_unobs,
                            state.ulcer_day.is_some_and(|ud| s_i >= ud),
                            ac_now,
                            ppi_now,
                            ns_now,
                            spec,
                        ) * clinical_shock_multiplier(spec, "oa_nsaid_gibleed", s_i)
                    }
                }
                OracleOutcome::Stroke => {
                    if s_i < age25_d {
                        0.0
                    } else {
                        let ac_now = match state.anticoag_window {
                            Some((a, b)) if s_i >= a && s_i < b => state.anticoag_arm,
                            _ => AnticoagArm::None,
                        };
                        stroke_annual_rate(
                            u,
                            age.max(25.0),
                            u_unobs,
                            state.afib_day.is_some_and(|d| s_i >= d),
                            state.htn_day.is_some_and(|d| s_i >= d),
                            ac_now,
                            spec,
                        ) * clinical_shock_multiplier(spec, "afib_stroke", s_i)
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
                        ) * clinical_shock_multiplier(spec, "cardiometabolic_renal", s_i)
                    }
                }
                OracleOutcome::NegativeControl(nc_idx) => {
                    negative_control_annual_rate(nc_idx, age, care_seeking, u[4], u_unobs, spec)
                }
                OracleOutcome::Death => 0.0,
            }
        };

        segs.push(CompetingSegment {
            start_day: s,
            end_day: e,
            event_rate: ev_rate,
            death_eta_shift: death_shift,
        });
    }

    exact_competing_risk_piecewise(birth_day, base_death_eta, &segs, initial_event_rate)
}

/// Evaluate exact conditional risk for one cohort entry strictly from `F_{t_0}`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_one(
    idx: usize,
    cohort: &OracleCohortView<'_>,
    spec: &SimulationSpec,
    cal_start: i32,
    cal_end: i32,
    outcome: OracleOutcome,
    horizon_days: f64,
    intervention: TreatmentIntervention,
) -> Result<(CompetingRiskSummary, f64), String> {
    let flags = cohort.state_flags[idx];
    if (flags & FLAG_DEAD_AT_INDEX) != 0 {
        return Ok((
            CompetingRiskSummary {
                true_risk: 0.0,
                true_survival: 0.0,
                true_competing_death_risk: 0.0,
                true_annual_hazard: 0.0,
            },
            0.0,
        ));
    }

    let person_id = cohort.person_ids[idx];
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
    let deprivation = cohort.deprivation[idx];
    let care_seeking = cohort.care_seeking[idx];
    let adherence_pdc = cohort.adherence_pdc[idx];
    let prov_iv_nsaid = cohort.provider_iv_nsaid[idx];
    let prov_iv_anticoag = cohort.provider_iv_anticoag[idx];
    let female_f = if (flags & FLAG_FEMALE) != 0 { 1.0 } else { 0.0 };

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

    // Strict half-open forward risk window `[win_start, t_end_f)` matching Layer-1 continuous time:
    // History includes `<= t0`; forward horizon covers `(t0, min(t0 + horizon_days, cal_end)]`
    // which in half-open day units is `[t0 + 1, min(t0 + 1 + horizon_days, cal_end + 1))`.
    let cal_end_excl = cal_end.saturating_add(1);
    let win_start = t0.saturating_add(1).max(cal_start);
    let t_end_f = (f64::from(t0) + 1.0 + horizon_days).min(f64::from(cal_end_excl));
    let t_end = (t_end_f.ceil() as i32).min(cal_end_excl);
    let eff_t0 = win_start;

    // Check if single-event target already occurred at <= t0, GI 3-event lifetime cap was reached,
    // or NC is disabled in spec.
    let target_blocked = match outcome {
        OracleOutcome::Ami => has_ami,
        OracleOutcome::Stroke => has_stroke,
        OracleOutcome::GiBleed => prior_gi_count >= 3,
        OracleOutcome::NegativeControl(nc_idx) => {
            has_prior_nc || nc_idx >= spec.clinical.negative_control_count
        }
        OracleOutcome::Death => false,
    };

    // Baseline death modifiers strictly known at <= t0
    let base_death_eta = death_linear_predictor(u, u_unobs, spec);
    let mut base_death_mods = Vec::with_capacity(10);
    if has_chf {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_CHF,
        });
    }
    if has_malig {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_MALIG,
        });
    }
    if has_dementia {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: cal_end_excl,
            log_hr: DEATH_SHIFT_DEMENTIA,
        });
    }
    if has_ckd {
        base_death_mods.push(DeathModifier {
            start_day: t0,
            end_day: cal_end_excl,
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
            let exp_end = d.saturating_add(win).min(cal_end_excl);
            if exp_end > win_start {
                base_death_mods.push(DeathModifier {
                    start_day: d.min(win_start),
                    end_day: exp_end,
                    log_hr: shift,
                });
            }
        }
    }

    // Resolve initial (baseline) treatment arms under `intervention`
    // (Controlled direct effect holding other medication classes at their natural/baseline process.)
    let (base_nsaid_arm, base_nsaid_win) = match intervention {
        TreatmentIntervention::Nsaid(a) => (
            a,
            if a == NsaidArm::None {
                None
            } else {
                Some((t0, cal_end_excl))
            },
        ),
        _ => (
            init_nsaid,
            if init_nsaid == NsaidArm::None {
                None
            } else {
                Some((t0, cal_end_excl))
            },
        ),
    };
    let (base_ac_arm, base_ac_win) = match intervention {
        TreatmentIntervention::Anticoag(a) => (
            a,
            if a == AnticoagArm::None {
                None
            } else {
                Some((t0, cal_end_excl))
            },
        ),
        _ => (
            init_anticoag,
            if init_anticoag == AnticoagArm::None {
                None
            } else {
                Some((t0, cal_end_excl))
            },
        ),
    };
    let base_ppi_win = match intervention {
        TreatmentIntervention::Ppi(PpiArm::Omeprazole) => Some((t0, cal_end_excl)),
        TreatmentIntervention::Ppi(PpiArm::None) => None,
        // Under do(no_nsaid), co-prescribed NSAID-gastroprotection PPI stops with the NSAID.
        TreatmentIntervention::Nsaid(NsaidArm::None) if init_nsaid != NsaidArm::None => None,
        _ => {
            if init_on_ppi {
                Some((t0, cal_end_excl))
            } else {
                None
            }
        }
    };

    // Exact instantaneous annual event hazard at `win_start` (zero MC noise)
    let age_t0 = year_bin_age(eff_t0, cal_start, birth_day);
    let age25_d = age_gate_day(birth_day, 25.0);
    let initial_event_rate = if target_blocked || win_start >= cal_end_excl {
        0.0
    } else {
        match outcome {
            OracleOutcome::Death => {
                if eff_t0 <= cal_start {
                    0.0
                } else {
                    exact_all_cause_death_piecewise(
                        f64::from(eff_t0),
                        f64::from(eff_t0),
                        birth_day,
                        base_death_eta,
                        &base_death_mods,
                    )
                    .true_annual_hazard
                }
            }
            OracleOutcome::GiBleed => {
                if last_gi_day != NO_DAY && eff_t0 < last_gi_day.saturating_add(GI_BLEED_REFRACTORY_DAYS)
                {
                    0.0
                } else {
                    gi_bleed_annual_rate(
                        u,
                        age_t0,
                        u_unobs,
                        has_ulcer,
                        base_ac_win.is_some(),
                        base_ppi_win.is_some(),
                        base_nsaid_arm,
                        spec,
                    )
                }
            }
            OracleOutcome::Stroke => {
                if eff_t0 < age25_d {
                    0.0
                } else {
                    stroke_annual_rate(
                        u,
                        age_t0.max(25.0),
                        u_unobs,
                        has_afib,
                        has_htn,
                        base_ac_arm,
                        spec,
                    )
                }
            }
            OracleOutcome::Ami => {
                if eff_t0 < age25_d {
                    0.0
                } else {
                    ami_annual_rate(u, age_t0.max(25.0), has_cad, has_htn, has_t2dm, spec)
                }
            }
            OracleOutcome::NegativeControl(nc_idx) => {
                negative_control_annual_rate(nc_idx, age_t0, care_seeking, u[4], u_unobs, spec)
            }
        }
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
        ));
    }

    // Precompute no-future-jump baseline summary ONCE (reused in O(1) whenever a trajectory has
    // zero upstream state transitions in `(t0, t_end]`)
    let base_state = ForwardState {
        htn_day: if has_htn { Some(t0) } else { None },
        t2dm_day: if has_t2dm { Some(t0) } else { None },
        cad_day: if has_cad { Some(t0) } else { None },
        afib_day: if has_afib { Some(t0) } else { None },
        ulcer_day: if has_ulcer { Some(t0) } else { None },
        nsaid_arm: base_nsaid_arm,
        nsaid_window: base_nsaid_win,
        anticoag_arm: base_ac_arm,
        anticoag_window: base_ac_win,
        ppi_window: base_ppi_win,
        death_mods: base_death_mods.clone(),
    };
    let base_summary = integrate_trajectory(
        &base_state,
        win_start,
        t_end_f,
        cal_start,
        birth_day,
        u,
        u_unobs,
        care_seeking,
        base_death_eta,
        outcome,
        target_blocked,
        last_gi_day,
        initial_event_rate,
        spec,
    );

    // Rao-Blackwellized forward conditioning over strictly future upstream transitions in
    // `[win_start, t_end)` with exact Common Random Numbers (CRN) across counterfactuals!
    let f_start = win_start;
    let adult_f_start = f_start.max(age_gate_day(birth_day, 18.0));
    let age25_f_start = f_start.max(age25_d);
    let age55_f_start = f_start.max(age_gate_day(birth_day, 55.0));
    let (resp_mult, _, _) = pathway_override(spec, "respiratory_infection");
    let age_at_start =
        ((i64::from(cal_start) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(0.0);
    let covid_start = ymd_to_days(2020, 3, 1).max(f_start);

    let mut mean_risk = 0.0;
    let mut m2_risk = 0.0;
    let mut sum_surv = 0.0;
    let mut sum_death = 0.0;
    let seed_mix = spec.seed ^ (t0 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);

    let local_pid = person_id.saturating_sub(spec.population.person_id_offset).max(0) as u64;
    for m in 0..RB_TRAJECTORIES {
        let mut trng = Pcg64::for_person(
            seed_mix,
            local_pid
                .wrapping_mul(256)
                .wrapping_add(m as u64),
            StreamDomain::Oracle,
        );
        let mut changed = false;

        // 1. Future upstream chronic diseases (only if absent at t0)
        let htn_day = if has_htn {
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
                |_, age| t2dm_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let ckd_day = if has_ckd {
            Some(t0)
        } else {
            let cuts: Vec<i32> = t2dm_day.into_iter().collect();
            let d = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &cuts,
                |s, age| ckd_annual_rate(u, age, t2dm_day.is_some_and(|td| s >= td), spec),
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
            sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &[],
                |_, age| copd_annual_rate(u, age, spec),
            )
        };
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
                &[],
                |_, age| malignancy_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };
        let dem_day = if has_dementia {
            Some(t0)
        } else {
            let d = sample_pw_oracle(
                &mut trng,
                age55_f_start,
                t_end,
                cal_start,
                birth_day,
                55.0,
                &[],
                |_, age| dementia_annual_rate(u, age, spec),
            );
            if d.is_some() {
                changed = true;
            }
            d
        };

        // 2. Future treatment initiation / discontinuation (respecting sustained `do(A = a)`)
        let (mut ac_arm, mut ac_win) = (base_ac_arm, base_ac_win);
        if !matches!(intervention, TreatmentIntervention::Anticoag(_)) {
            if init_anticoag != AnticoagArm::None {
                if let Some(sd) = sample_piecewise_exp(
                    &mut trng,
                    &[HazardInterval {
                        start_day: f_start,
                        end_day: t_end,
                        annual_rate: anticoag_stop_annual_rate(adherence_pdc),
                    }],
                ) {
                    ac_win = Some((t0, sd));
                    changed = true;
                }
            } else if !has_afib {
                if let Some(af_d) = afib_day {
                    let age_init = ((i64::from(af_d) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR)
                        .max(18.0);
                    let p_tr = p_afib_treat_fn(
                        age_init,
                        htn_day.is_some_and(|x| x <= af_d),
                        t2dm_day.is_some_and(|x| x <= af_d),
                        cad_day.is_some_and(|x| x <= af_d),
                        u_unobs,
                        prov_iv_anticoag,
                        spec,
                    );
                    if trng.next_bernoulli(p_tr) {
                        let is_doac = trng.next_bernoulli(p_afib_doac_fn(af_d, prov_iv_anticoag));
                        let sd = sample_piecewise_exp(
                            &mut trng,
                            &[HazardInterval {
                                start_day: af_d.saturating_add(1),
                                end_day: t_end,
                                annual_rate: anticoag_stop_annual_rate(adherence_pdc),
                            }],
                        )
                        .unwrap_or(cal_end + 1);
                        ac_arm = if is_doac {
                            AnticoagArm::Doac
                        } else {
                            AnticoagArm::Warfarin
                        };
                        ac_win = Some((af_d, sd));
                        changed = true;
                    }
                }
            }
        }

        let (mut ns_arm, mut ns_win) = (base_nsaid_arm, base_nsaid_win);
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
                    Some(f_start)
                } else {
                    oa_day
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
                        let p_cel = p_celecoxib_fn(
                            age_init,
                            ulcer_day.is_some_and(|x| x <= init_d),
                            htn_day.is_some_and(|x| x <= init_d),
                            cad_day.is_some_and(|x| x <= init_d),
                            u_unobs,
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
                        .unwrap_or(cal_end + 1);
                        ns_arm = if is_cel {
                            NsaidArm::Celecoxib
                        } else {
                            NsaidArm::NonSelective
                        };
                        ns_win = Some((init_d, sd));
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

        // 3. Future acute mortality-modifier events (excluding the target outcome itself!)
        let mut death_mods = base_death_mods.clone();
        if !has_ckd {
            if let Some(d) = ckd_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: cal_end_excl,
                    log_hr: DEATH_SHIFT_CKD,
                });
            }
        }
        if !has_malig {
            if let Some(d) = malig_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: cal_end_excl,
                    log_hr: DEATH_SHIFT_MALIG,
                });
            }
        }
        if !has_dementia {
            if let Some(d) = dem_day {
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: cal_end_excl,
                    log_hr: DEATH_SHIFT_DEMENTIA,
                });
            }
        }

        // Future AMI -> acute death spike + future CHF elevation
        let future_ami = if outcome == OracleOutcome::Ami || has_ami {
            None
        } else {
            let mut cuts = Vec::with_capacity(3);
            if let Some(d) = cad_day {
                cuts.push(d);
            }
            if let Some(d) = htn_day {
                cuts.push(d);
            }
            if let Some(d) = t2dm_day {
                cuts.push(d);
            }
            sample_pw_oracle(
                &mut trng,
                age25_f_start,
                t_end,
                cal_start,
                birth_day,
                25.0,
                &cuts,
                |s, age| {
                    ami_annual_rate(
                        u,
                        age,
                        cad_day.is_some_and(|x| s >= x),
                        htn_day.is_some_and(|x| s >= x),
                        t2dm_day.is_some_and(|x| s >= x),
                        spec,
                    )
                },
            )
        };
        if let Some(d) = future_ami {
            changed = true;
            death_mods.push(DeathModifier {
                start_day: d,
                end_day: d.saturating_add(DEATH_SPIKE_AMI_DAYS).min(cal_end_excl),
                log_hr: DEATH_SPIKE_AMI,
            });
        }
        let eff_ami_day = if has_ami { Some(t0) } else { future_ami };

        // Future CHF -> chronic death shift
        if !has_chf {
            let cuts: Vec<i32> = future_ami.into_iter().collect();
            if let Some(cd) = sample_pw_oracle(
                &mut trng,
                adult_f_start,
                t_end,
                cal_start,
                birth_day,
                18.0,
                &cuts,
                |s, age| chf_annual_rate(u, age, eff_ami_day.is_some_and(|ad| s >= ad), spec),
            ) {
                changed = true;
                death_mods.push(DeathModifier {
                    start_day: cd,
                    end_day: cal_end_excl,
                    log_hr: DEATH_SHIFT_CHF,
                });
            }
        }

        // Future Stroke -> acute death spike (when target is not Stroke)
        if outcome != OracleOutcome::Stroke && !has_stroke {
            let mut cuts = Vec::with_capacity(4);
            if let Some(d) = afib_day {
                cuts.push(d);
            }
            if let Some(d) = htn_day {
                cuts.push(d);
            }
            if let Some((s, e)) = ac_win {
                cuts.push(s);
                cuts.push(e);
            }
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
                        Some((a, b)) if s >= a && s < b => ac_arm,
                        _ => AnticoagArm::None,
                    };
                    stroke_annual_rate(
                        u,
                        age,
                        u_unobs,
                        afib_day.is_some_and(|x| s >= x),
                        htn_day.is_some_and(|x| s >= x),
                        ac_now,
                        spec,
                    )
                },
            ) {
                changed = true;
                death_mods.push(DeathModifier {
                    start_day: d,
                    end_day: d.saturating_add(DEATH_SPIKE_STROKE_DAYS).min(cal_end_excl),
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
                let mut cuts = Vec::with_capacity(6);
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
                }
                if let Some((s, e)) = ppi_win {
                    cuts.push(s);
                    cuts.push(e);
                }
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
                        ),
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
                        end_day: bd.saturating_add(DEATH_SPIKE_GIBLEED_DAYS).min(cal_end_excl),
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
                    end_day: cd.saturating_add(DEATH_SPIKE_COVID_DAYS).min(cal_end_excl),
                    log_hr: DEATH_SPIKE_COVID,
                });
                triggers.push(cd);
            }
        }
        triggers.sort_unstable();

        // Pre-index recent pneumonia (within 0..3 days before index, without prior post-pneumonia
        // sepsis) still carries a live 1..=4 day conditional probability of triggering sepsis.
        if last_pneum_day != NO_DAY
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
                if sd <= cal_end {
                    changed = true;
                    death_mods.push(DeathModifier {
                        start_day: sd,
                        end_day: sd.saturating_add(DEATH_SPIKE_SEPSIS_DAYS).min(cal_end_excl),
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
        if rem_pneum > 0 && pneum_start < t_end {
            let p_cuts: Vec<i32> = copd_day.into_iter().collect();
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
                let is_ip = trng.next_bernoulli(sigmoid(-0.8 + 0.6 * age_p + 0.5 * u[4]));
                if is_ip && trng.next_bernoulli(sigmoid(-1.6 + 0.5 * u[4] + 0.5 * age_p)) {
                    let sd = pd + 1 + (trng.next_uniform_open01() * 4.0) as i32;
                    if sd <= cal_end {
                        changed = true;
                        death_mods.push(DeathModifier {
                            start_day: sd,
                            end_day: sd.saturating_add(DEATH_SPIKE_SEPSIS_DAYS).min(cal_end_excl),
                            log_hr: DEATH_SPIKE_SEPSIS,
                        });
                    }
                }
            }
        }

        let traj_summary = if !changed {
            base_summary
        } else {
            let st = ForwardState {
                htn_day,
                t2dm_day,
                cad_day,
                afib_day,
                ulcer_day,
                nsaid_arm: ns_arm,
                nsaid_window: ns_win,
                anticoag_arm: ac_arm,
                anticoag_window: ac_win,
                ppi_window: ppi_win,
                death_mods,
            };
            integrate_trajectory(
                &st,
                win_start,
                t_end_f,
                cal_start,
                birth_day,
                u,
                u_unobs,
                care_seeking,
                base_death_eta,
                outcome,
                target_blocked,
                last_gi_day,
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
    let se_risk = (m2_risk.max(0.0) / (m_f * (m_f - 1.0))).sqrt();
    Ok((
        CompetingRiskSummary {
            true_risk: mean_risk.clamp(0.0, 1.0),
            true_survival: (sum_surv * inv_m).clamp(0.0, 1.0),
            true_competing_death_risk: (sum_death * inv_m).clamp(0.0, 1.0),
            true_annual_hazard: initial_event_rate,
        },
        se_risk,
    ))
}

/// Evaluate Rao-Blackwellized forward-conditioned oracle risk for every cohort entry in parallel.
pub fn evaluate_risk_batch(
    spec: &SimulationSpec,
    cohort: &OracleCohortView<'_>,
    outcome_name: &str,
    horizon_days: f64,
    intervention_name: &str,
    peer_intervention_name: Option<&str>,
) -> Result<OracleRiskResult, String> {
    cohort.validate_lengths()?;
    if horizon_days < 0.0 || !horizon_days.is_finite() {
        return Err(format!(
            "horizon_days must be finite and >= 0, got {horizon_days}"
        ));
    }
    let cal_start = parse_iso_date(&spec.population.calendar_start)?;
    let cal_end = parse_iso_date(&spec.population.calendar_end)?;
    let outcome = OracleOutcome::parse(outcome_name)?;
    let peer = match peer_intervention_name {
        Some(p) => TreatmentIntervention::parse_explicit(p)?,
        None => None,
    };
    let intervention = TreatmentIntervention::parse_for_context(intervention_name, outcome, peer)?;
    let n = cohort.len();

    let rows: Result<Vec<(CompetingRiskSummary, f64)>, String> = (0..n)
        .into_par_iter()
        .map(|i| {
            eval_one(
                i,
                cohort,
                spec,
                cal_start,
                cal_end,
                outcome,
                horizon_days,
                intervention,
            )
        })
        .collect();
    let rows = rows?;

    let mut true_risk = Vec::with_capacity(n);
    let mut true_risk_se = Vec::with_capacity(n);
    let mut true_survival = Vec::with_capacity(n);
    let mut true_competing_death_risk = Vec::with_capacity(n);
    let mut true_annual_hazard = Vec::with_capacity(n);
    for (r, se) in rows {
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
/// Rejects invalid/cross-class contrasts and `death` (which has no single constant structural
/// HR because mortality shifts through time-varying disease mediators) instead of silently
/// returning `1.0`.
pub fn true_structural_hr(
    spec: &SimulationSpec,
    outcome_name: &str,
    treat_1: &str,
    treat_0: &str,
) -> Result<f64, String> {
    let outcome = OracleOutcome::parse(outcome_name)?;
    let (t1, t0) = TreatmentIntervention::parse_pair(treat_1, treat_0, outcome)?;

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
    );
    if !same_class {
        return Err(format!(
            "unsupported structural HR contrast '{treat_1}' vs '{treat_0}'; both arms must be \
             explicit counterfactual treatments from the same drug class (NSAID, Anticoagulant, or PPI)"
        ));
    }

    let log_hr = match (outcome, t1, t0) {
        (OracleOutcome::Death, _, _) => {
            return Err(
                "all-cause 'death' has no single constant structural hazard ratio because \
                 treatment effects on mortality are mediated through acute clinical events; \
                 use counterfactuals() to obtain exact marginal/individual survival differences"
                    .to_string(),
            );
        }
        (OracleOutcome::NegativeControl(_), _, _) => 0.0,
        (
            OracleOutcome::GiBleed,
            TreatmentIntervention::Nsaid(a1),
            TreatmentIntervention::Nsaid(a0),
        ) => {
            let eff = |a: NsaidArm| match a {
                NsaidArm::None => 0.0,
                NsaidArm::NonSelective => GI_BLEED_NONSELECTIVE_LOG_HR,
                NsaidArm::Celecoxib => GI_BLEED_NONSELECTIVE_LOG_HR + gi_bleed_celecoxib_log_hr(spec),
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
        ) => stroke_anticoag_log_hr(a1, spec) - stroke_anticoag_log_hr(a0, spec),
        // Same-class valid treatments that have exact structural null on Stroke or AMI
        (OracleOutcome::Stroke, TreatmentIntervention::Nsaid(_), TreatmentIntervention::Nsaid(_))
        | (OracleOutcome::Stroke, TreatmentIntervention::Ppi(_), TreatmentIntervention::Ppi(_))
        | (OracleOutcome::Ami, _, _) => 0.0,
        _ => unreachable!(),
    };
    Ok(log_hr.exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        ClinicalSpec, DrugUtilizationSpec, EtlQuirksSpec, MisclassificationSpec, PopulationSpec,
        SccsScenarioSpec, SiteProfileSpec, VocabSpec, SPEC_SCHEMA_VERSION,
    };

    fn test_spec() -> SimulationSpec {
        SimulationSpec {
            schema_version: SPEC_SCHEMA_VERSION,
            dgp_version: 2,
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
                overrides: vec![],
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
        let spec = test_spec();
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
    }
}
