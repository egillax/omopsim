//! Single-source-of-truth continuous-time hazard kernels, Hawkes thinning, and
//! exact Gauss-Legendre competing-risk cumulative incidence integration.
//!
//! Both Layer-1 simulation (`biology.rs`) and analytical oracle evaluation (`oracle.rs`)
//! call these exact functions so simulator and ground-truth oracle can never drift.

use crate::biology::DAYS_PER_YEAR;
use crate::rng::Pcg64;
use crate::spec::SimulationSpec;

/// Baseline Gompertz mortality parameters (per year).
pub const DEATH_ALPHA0: f64 = 1.8e-5;
pub const DEATH_BETA: f64 = 0.088;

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
            other => Err(format!("invalid AnticoagArm code {other}; expected 0, 1, or 2")),
        }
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

/// Linear predictor `eta_death` for competing Gompertz all-cause mortality.
#[inline]
pub fn death_linear_predictor(u: [f64; 5], u_unobs: f64, spec: &SimulationSpec) -> f64 {
    0.35 * u[0]
        + 0.35 * u[1]
        + 0.22 * u[3]
        + 0.45 * u[4]
        + 0.20 * spec.clinical.unmeasured_confounding * u_unobs
        + spec.site.baseline_hazard_multiplier.ln()
}

/// Instantaneous Gompertz mortality hazard (per year) at age `age_years`.
#[inline]
pub fn death_hazard_at_age(age_years: f64, death_eta: f64) -> f64 {
    DEATH_ALPHA0 * (death_eta + DEATH_BETA * age_years).exp()
}

/// Exact closed-form cumulative Gompertz mortality hazard from `age0` to `age0 + dt_years`.
#[inline]
pub fn death_cum_hazard(age0: f64, dt_years: f64, death_eta: f64) -> f64 {
    if dt_years <= 0.0 {
        return 0.0;
    }
    let scale = (DEATH_ALPHA0 * death_eta.exp()) / DEATH_BETA;
    let e0 = (DEATH_BETA * age0).exp();
    let e1 = (DEATH_BETA * (age0 + dt_years)).exp();
    scale * (e1 - e0)
}

/// Exact inverse-CDF Gompertz survival draw from starting age `age0` (years).
#[inline]
pub fn sample_gompertz_death_day(
    rng: &mut Pcg64,
    age0: f64,
    death_eta: f64,
    cal_start: i32,
    cal_end: i32,
) -> Option<i32> {
    let alpha = DEATH_ALPHA0 * death_eta.exp();
    let exp_term = (DEATH_BETA * age0).exp();
    let e = rng.next_exponential();
    let dt_years = (1.0 + (DEATH_BETA * e) / (alpha * exp_term)).ln() / DEATH_BETA;
    if !dt_years.is_finite() {
        return None;
    }
    let death_day = i64::from(cal_start) + (dt_years * DAYS_PER_YEAR) as i64;
    if death_day <= i64::from(cal_end) {
        Some((death_day as i32).max(cal_start + 1))
    } else {
        None
    }
}

/// True log-hazard ratio for Celecoxib vs non-selective NSAID on GI hemorrhage.
#[inline]
pub fn gi_bleed_celecoxib_log_hr(spec: &SimulationSpec) -> f64 {
    pathway_override(spec, "oa_nsaid_gibleed").1.unwrap_or(-0.35)
}

/// Annual hazard rate for Gastrointestinal Hemorrhage (`192671`).
#[inline]
pub fn gi_bleed_annual_rate(
    u: [f64; 5],
    age_at_start: f64,
    u_unobs: f64,
    has_ulcer: bool,
    on_anticoag: bool,
    nsaid_arm: NsaidArm,
    spec: &SimulationSpec,
) -> f64 {
    let (gi_mult, gi_hr_ov, gi_u_ov) = pathway_override(spec, "oa_nsaid_gibleed");
    let age_std = (age_at_start - 50.0) / 18.0;
    let gamma_u = gi_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let base_eta = 0.55 * u[4]
        + 0.35 * u[1]
        + 0.40 * age_std
        + 0.06 * age_std * age_std
        + if has_ulcer { 0.95 } else { 0.0 }
        + if on_anticoag { 0.55 } else { 0.0 }
        + 0.35 * gamma_u * u_unobs
        + spec.site.baseline_hazard_multiplier.ln();
    let celecoxib_log_hr = gi_hr_ov.unwrap_or(-0.35);
    let drug_effect = match nsaid_arm {
        NsaidArm::None => 0.0,
        NsaidArm::NonSelective => 0.70,
        NsaidArm::Celecoxib => 0.70 + celecoxib_log_hr,
    };
    0.008 * gi_mult * (base_eta + drug_effect).exp()
}

/// True log-hazard ratio for anticoagulation on ischemic stroke (`443454`).
#[inline]
pub fn stroke_anticoag_log_hr(arm: AnticoagArm, spec: &SimulationSpec) -> f64 {
    let (_, afib_hr_ov, _) = pathway_override(spec, "afib_stroke");
    match arm {
        AnticoagArm::None => 0.0,
        AnticoagArm::Warfarin => afib_hr_ov.unwrap_or(-0.55),
        AnticoagArm::Doac => afib_hr_ov.unwrap_or(-0.65),
    }
}

/// Annual hazard rate for Ischemic Stroke (`443454`).
#[inline]
pub fn stroke_annual_rate(
    u: [f64; 5],
    age_at_start: f64,
    u_unobs: f64,
    has_afib: bool,
    has_htn: bool,
    anticoag_arm: AnticoagArm,
    spec: &SimulationSpec,
) -> f64 {
    let (afib_mult, _, afib_u_ov) = pathway_override(spec, "afib_stroke");
    let age_std = (age_at_start - 50.0) / 18.0;
    let gamma_u = afib_u_ov.unwrap_or(spec.clinical.unmeasured_confounding);
    let drug_log_hr = stroke_anticoag_log_hr(anticoag_arm, spec);
    let eta = 0.65 * u[0]
        + 0.45 * u[1]
        + 0.45 * age_std
        + if has_afib { 1.15 } else { 0.0 }
        + if has_htn { 0.35 } else { 0.0 }
        + drug_log_hr
        + 0.25 * gamma_u * u_unobs
        + spec.site.baseline_hazard_multiplier.ln();
    0.0055 * afib_mult * eta.exp()
}

/// Annual hazard rate for Acute Myocardial Infarction (`312327`).
#[inline]
pub fn ami_annual_rate(u: [f64; 5], has_cad: bool, spec: &SimulationSpec) -> f64 {
    let (cm_mult, _, _) = pathway_override(spec, "cardiometabolic_renal");
    let eta = 0.85 * u[0]
        + if has_cad { 0.90 } else { 0.0 }
        + spec.site.baseline_hazard_multiplier.ln();
    0.006 * cm_mult * eta.exp()
}

/// Exact-null Negative Control annual hazard (`HR == 1.00` wrt every drug).
#[inline]
pub fn negative_control_annual_rate(
    nc_idx: usize,
    age_at_start: f64,
    care_seeking: f64,
    u5: f64,
) -> f64 {
    let age_std = (age_at_start - 50.0) / 18.0;
    let base_rate = 0.018 / ((nc_idx as f64) + 1.5).powf(0.65);
    base_rate * (0.20 * age_std + 0.25 * care_seeking + 0.15 * u5).exp()
}

/// Exact Ogata thinning sampler for a Hawkes-excited event following trigger times `triggers`.
///
/// Hazard at day `t` (in days):
/// `lambda(t) = base_daily_rate + sum_{t_e <= t} alpha_daily * exp(-decay_per_day * (t - t_e))`
#[allow(clippy::too_many_arguments)]
pub fn sample_hawkes_events(
    rng: &mut Pcg64,
    start_day: i32,
    end_day: i32,
    base_daily_rate: f64,
    triggers: &[i32],
    alpha_daily: f64,
    decay_per_day: f64,
    min_gap_days: i32,
    max_events: usize,
) -> Vec<i32> {
    let mut events = Vec::new();
    if end_day <= start_day || max_events == 0 {
        return events;
    }
    let mut t = start_day as f64;
    let t_end = end_day as f64;
    while t < t_end && events.len() < max_events {
        // Compute current intensity and tight upper bound valid until the next trigger arrival
        let mut exc_now = 0.0;
        let mut next_trigger = t_end;
        for &tr in triggers {
            let tr_f = tr as f64;
            if tr_f <= t {
                exc_now += alpha_daily * (-decay_per_day * (t - tr_f)).exp();
            } else if tr_f < next_trigger {
                next_trigger = tr_f;
            }
        }
        let lambda_bar = base_daily_rate + exc_now;
        if lambda_bar <= 1e-12 {
            if next_trigger < t_end {
                t = next_trigger;
                continue;
            }
            break;
        }
        let dt = rng.next_exponential() / lambda_bar;
        let t_cand = t + dt;
        if t_cand >= next_trigger {
            if next_trigger >= t_end {
                break;
            }
            // Jump cleanly to next trigger where intensity increases
            t = next_trigger;
            continue;
        }
        // Evaluate true intensity at `t_cand` (strictly <= `lambda_bar` since no new triggers arrived)
        let mut exc_cand = 0.0;
        for &tr in triggers {
            let tr_f = tr as f64;
            if tr_f <= t_cand {
                exc_cand += alpha_daily * (-decay_per_day * (t_cand - tr_f)).exp();
            }
        }
        let lambda_cand = base_daily_rate + exc_cand;
        if rng.next_uniform_open01() * lambda_bar <= lambda_cand {
            let day = (t_cand.floor() as i32).clamp(start_day, end_day);
            events.push(day);
            t = (day + min_gap_days) as f64;
        } else {
            t = t_cand;
        }
    }
    events
}

// 16-point Gauss-Legendre nodes and weights on [-1, 1] (machine precision for smooth hazards).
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

/// Exact cause-specific cumulative incidence, competing death risk, and event-free survival
/// over horizon `horizon_days` for a constant-rate clinical event competing against Gompertz death.
#[derive(Clone, Copy, Debug)]
pub struct CompetingRiskSummary {
    /// Exact cause-specific cumulative incidence `P(T_k <= h, T_k < T_death)`.
    pub true_risk: f64,
    /// Exact event-free survival `P(T_k > h, T_death > h)`.
    pub true_survival: f64,
    /// Exact competing mortality before event `P(T_death <= h, T_death < T_k)`.
    pub true_competing_death_risk: f64,
    /// Instantaneous annual event hazard rate `lambda_k`.
    pub true_annual_hazard: f64,
}

/// Evaluate exact competing-risk probabilities via 16-point Gauss-Legendre quadrature.
pub fn exact_competing_risk(
    event_annual_rate: f64,
    age_at_index_years: f64,
    death_eta: f64,
    horizon_days: f64,
) -> CompetingRiskSummary {
    let h_years = (horizon_days / DAYS_PER_YEAR).max(0.0);
    if h_years == 0.0 {
        return CompetingRiskSummary {
            true_risk: 0.0,
            true_survival: 1.0,
            true_competing_death_risk: 0.0,
            true_annual_hazard: event_annual_rate,
        };
    }

    let half = 0.5 * h_years;
    let mut cif_event = 0.0;
    let mut cif_death = 0.0;
    for i in 0..16 {
        let u = half * (GL16_X[i] + 1.0);
        let h_d = death_cum_hazard(age_at_index_years, u, death_eta);
        let s_u = (-event_annual_rate * u - h_d).exp();
        let lam_d = death_hazard_at_age(age_at_index_years + u, death_eta);
        cif_event += GL16_W[i] * s_u * event_annual_rate;
        cif_death += GL16_W[i] * s_u * lam_d;
    }
    cif_event *= half;
    cif_death *= half;
    let h_d_end = death_cum_hazard(age_at_index_years, h_years, death_eta);
    let survival = (-event_annual_rate * h_years - h_d_end).exp();

    CompetingRiskSummary {
        true_risk: cif_event.clamp(0.0, 1.0),
        true_survival: survival.clamp(0.0, 1.0),
        true_competing_death_risk: cif_death.clamp(0.0, 1.0),
        true_annual_hazard: event_annual_rate,
    }
}

/// Evaluate exact all-cause Gompertz mortality probability over `horizon_days`.
pub fn exact_all_cause_death_risk(
    age_at_index_years: f64,
    death_eta: f64,
    horizon_days: f64,
) -> CompetingRiskSummary {
    let h_years = (horizon_days / DAYS_PER_YEAR).max(0.0);
    let h_d = death_cum_hazard(age_at_index_years, h_years, death_eta);
    let survival = (-h_d).exp().clamp(0.0, 1.0);
    let risk = (1.0 - survival).clamp(0.0, 1.0);
    CompetingRiskSummary {
        true_risk: risk,
        true_survival: survival,
        true_competing_death_risk: 0.0,
        true_annual_hazard: death_hazard_at_age(age_at_index_years, death_eta),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::StreamDomain;

    #[test]
    fn competing_risk_partition_of_unity() {
        let res = exact_competing_risk(0.08, 72.0, 0.4, 365.25 * 5.0);
        let sum = res.true_risk + res.true_competing_death_risk + res.true_survival;
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "partition of unity failed: sum={sum}"
        );
    }

    #[test]
    fn monte_carlo_matches_exact_competing_risk() {
        let rate = 0.12;
        let age0 = 70.0;
        let death_eta = 0.5;
        let h_days = 730.5;
        let exact = exact_competing_risk(rate, age0, death_eta, h_days);

        let n = 40_000_usize;
        let mut hits_event = 0_usize;
        let mut hits_death = 0_usize;
        for pid in 1..=n as u64 {
            let mut rng = Pcg64::for_person(999, pid, StreamDomain::Biology);
            let t_d = {
                let alpha = DEATH_ALPHA0 * death_eta.exp();
                let e = rng.next_exponential();
                (1.0 + (DEATH_BETA * e) / (alpha * (DEATH_BETA * age0).exp())).ln() / DEATH_BETA
                    * DAYS_PER_YEAR
            };
            let t_e = rng.next_exponential() / rate * DAYS_PER_YEAR;
            if t_e <= h_days && t_e < t_d {
                hits_event += 1;
            } else if t_d <= h_days && t_d < t_e {
                hits_death += 1;
            }
        }
        let emp_e = hits_event as f64 / n as f64;
        let emp_d = hits_death as f64 / n as f64;
        let se_e = (exact.true_risk * (1.0 - exact.true_risk) / n as f64).sqrt();
        let se_d = (exact.true_competing_death_risk * (1.0 - exact.true_competing_death_risk)
            / n as f64)
            .sqrt();
        assert!(
            (emp_e - exact.true_risk).abs() < 3.5 * se_e,
            "event CIF mismatch: emp={emp_e:.5} vs exact={:.5}",
            exact.true_risk
        );
        assert!(
            (emp_d - exact.true_competing_death_risk).abs() < 3.5 * se_d,
            "death CIF mismatch: emp={emp_d:.5} vs exact={:.5}",
            exact.true_competing_death_risk
        );
    }

    #[test]
    fn hawkes_thinning_excites_rate_after_triggers() {
        let mut count_excited = 0_usize;
        let mut count_base = 0_usize;
        for pid in 1..=2_000_u64 {
            let mut rng1 = Pcg64::for_person(7, pid, StreamDomain::Biology);
            let mut rng2 = Pcg64::for_person(7, pid, StreamDomain::Oracle);
            count_excited +=
                sample_hawkes_events(&mut rng1, 0, 365, 0.0001, &[50, 200], 0.05, 0.15, 14, 4)
                    .len();
            count_base +=
                sample_hawkes_events(&mut rng2, 0, 365, 0.0001, &[], 0.05, 0.15, 14, 4).len();
        }
        assert!(count_excited > count_base * 5);
    }
}
