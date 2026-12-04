//! Strictly forward-in-time Self-Controlled Case Series (SCCS) coupled point-process module.
//!
//! Simulates a bivariate non-homogeneous Poisson process `(exposure, acute outcome)` via exact
//! Lewis-Shedler thinning on the dedicated `FeatureTag::BioSccs` RNG substream:
//! - Clean baseline: uncapped rare acute outcome (`< 2%` cumulative incidence), short refractory
//!   gap (default 7 days), calendar seasonality on **both** exposure and outcome, and an exact
//!   within-person cause-specific incidence rate ratio (`true_irr`) during `[risk_start, risk_end]`
//!   relative to each exposure start date.
//! - Forward-causal assumption violation toggles (ZERO future peeking / time-reversed causation):
//!   1. `event_exposure_deferral_days` + `event_exposure_deferral_rr`: an acute event at `t_e`
//!      suppresses subsequent exposure hazard over `(t_e, t_e + deferral_days]`, naturally inducing
//!      a realistic pre-exposure dip in `[-deferral_days, -1]` without reversing time.
//!   2. `post_event_contraindication_rr`: after the first acute event `t_e`, all subsequent
//!      exposure hazard is multiplied by `post_event_contraindication_rr` (e.g. `0.0` or `0.10`).
//!   3. `post_event_mortality_log_hr` + `post_event_mortality_days`: each acute SCCS event injects
//!      a forward-in-time post-event mortality hazard spike into Stage-5 competing mortality,
//!      causing realistic event-dependent observation truncation.

use std::borrow::Cow;

use crate::biology::{
    DAYS_PER_YEAR, DRUG_PREDNISONE, EventSeverity, LatentCondition, LatentTreatment,
};
use crate::calendar::days_to_ymd;
use crate::hazards::DeathModifier;
use crate::rng::Pcg64;
use crate::spec::SccsScenarioSpec;

/// Default SCCS exposure: short-course Prednisone 20 MG Oral Tablet (in Tier-0 & Athena).
pub const DEFAULT_SCCS_EXPOSURE_DRUG: i32 = DRUG_PREDNISONE.0;
pub const DEFAULT_SCCS_EXPOSURE_INGREDIENT: i32 = DRUG_PREDNISONE.1;
/// Default SCCS acute rare outcome: Acute Hepatic Failure (SNOMED standard concept in Tier-0 & Athena,
/// disjoint from all cardiometabolic/AFib/OA pathways and all 25 core negative controls).
pub const DEFAULT_SCCS_OUTCOME_CONCEPT: i32 = 4_245_975;

/// Output produced by the forward-causal SCCS bivariate point process for one patient.
#[derive(Clone, Debug, Default)]
pub struct SccsPersonOutput {
    pub exposures: Vec<LatentTreatment>,
    pub outcomes: Vec<LatentCondition>,
    pub death_mods: Vec<DeathModifier>,
}

/// Day-of-year in `[0, 365]` for smooth calendar seasonality.
#[inline]
fn day_of_year(day: i32) -> f64 {
    let (y, m, d) = days_to_ymd(day);
    let is_leap = (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0);
    let cum_days: [i32; 12] = if is_leap {
        [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    } else {
        [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    };
    f64::from(cum_days[(m.saturating_sub(1) as usize).min(11)] + (d as i32) - 1)
}

#[inline]
fn seasonal_mult(day: i32, amp: f64, peak_doy: f64) -> f64 {
    if amp.abs() < 1e-12 {
        return 1.0;
    }
    let doy = day_of_year(day);
    let angle = std::f64::consts::TAU * (doy - peak_doy) / DAYS_PER_YEAR;
    (amp * angle.cos()).exp()
}

/// Simulate coupled forward-in-time SCCS exposures & outcomes over `[cal_start, cal_end]`.
///
/// Uses exact Lewis-Shedler thinning so exposure deferral, contraindication, seasonality, and
/// risk-window IRR are evaluated strictly from history `<= t` (zero future leakage!).
#[allow(clippy::too_many_arguments)]
pub fn simulate_sccs_for_person(
    sccs: &SccsScenarioSpec,
    cal_start: i32,
    cal_end: i32,
    birth_day: i32,
    u: [f64; 5],
    care_seeking: f64,
    rng: &mut Pcg64,
) -> SccsPersonOutput {
    simulate_sccs_from_state(
        sccs,
        cal_start,
        cal_end,
        birth_day,
        u,
        care_seeking,
        &[],
        false,
        None,
        rng,
    )
}

/// Forward-in-time SCCS rollout over inclusive `[cal_start, cal_end]` conditioned strictly on
/// pre-index history (`recent_exp_days <= t0`, `init_has_prior_event`, `init_last_ev_day <= t0`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_sccs_from_state(
    sccs: &SccsScenarioSpec,
    cal_start: i32,
    cal_end: i32,
    birth_day: i32,
    u: [f64; 5],
    care_seeking: f64,
    recent_exp_days: &[i32],
    init_has_prior_event: bool,
    init_last_ev_day: Option<i32>,
    rng: &mut Pcg64,
) -> SccsPersonOutput {
    let mut out = SccsPersonOutput::default();
    if !sccs.enabled || cal_end < cal_start {
        return out;
    }
    let cal_end_excl = cal_end.saturating_add(1);
    let t_start = f64::from(cal_start);
    let t_end = f64::from(cal_end_excl);

    // Individual time-invariant frailty / care-seeking multipliers (cancelled out by SCCS fixed effects!)
    let indiv_exp_mult = (0.35 * care_seeking + 0.25 * u[3]).clamp(-4.0, 4.0).exp();
    let indiv_out_mult = (0.45 * u[4] + 0.25 * u[1]).clamp(-4.0, 4.0).exp();

    let base_exp_annual = sccs.exposure_annual_rate * indiv_exp_mult;
    let base_out_annual = sccs.baseline_outcome_annual_rate * indiv_out_mult;
    if base_exp_annual <= 0.0 && base_out_annual <= 0.0 {
        return out;
    }

    let max_exp_season = sccs.seasonality_amp_exposure.abs().exp();
    let max_out_season = sccs.seasonality_amp_outcome.abs().exp();
    let max_exp_mod = 1.0_f64.max(sccs.event_exposure_deferral_rr)
        * 1.0_f64.max(sccs.post_event_contraindication_rr);
    let max_out_mod = 1.0_f64.max(sccs.true_irr);

    let max_exp_daily = (base_exp_annual * max_exp_season * max_exp_mod) / DAYS_PER_YEAR;
    let max_out_daily = (base_out_annual * max_out_season * max_out_mod) / DAYS_PER_YEAR;
    let max_total_daily = max_exp_daily + max_out_daily;
    if max_total_daily <= 0.0 || !max_total_daily.is_finite() {
        return out;
    }

    let exp_dur = sccs.exposure_duration_days.max(1);
    let exp_cooldown = (exp_dur + sccs.exposure_min_gap_days.max(0)).max(1);
    let rw_start = sccs.risk_window_start_days;
    let rw_end = sccs.risk_window_end_days;
    let refractory = sccs.refractory_days.max(0);
    let def_days = sccs.event_exposure_deferral_days.max(0);

    let mut exp_days: Vec<i32> = Vec::with_capacity(8 + recent_exp_days.len());
    exp_days.extend_from_slice(recent_exp_days);
    let mut has_prior_ev: bool = init_has_prior_event || init_last_ev_day.is_some();
    let mut last_exp_day: Option<i32> = recent_exp_days.iter().copied().max();
    let mut last_ev_day: Option<i32> = init_last_ev_day;

    let mut t = t_start;
    // Safety bound on total thinned proposals (far above any realistic count)
    let mut iters = 0_u32;
    while iters < 200_000 {
        iters += 1;
        let dt = rng.next_exponential() / max_total_daily;
        t += dt;
        if t >= t_end {
            break;
        }
        let day = (t.floor() as i32).clamp(cal_start, cal_end);

        // 1. Exact instantaneous exposure intensity at `day` given strictly past history `< day`
        let in_exp_cooldown = last_exp_day.is_some_and(|ed| day - ed < exp_cooldown);
        let lambda_exp_daily = if in_exp_cooldown || base_exp_annual <= 0.0 {
            0.0
        } else {
            let mut m = seasonal_mult(day, sccs.seasonality_amp_exposure, sccs.seasonality_peak_day);
            // Forward-in-time event -> exposure deferral: past event suppresses exposure in (t_e, t_e + def_days]
            if def_days > 0
                && last_ev_day.is_some_and(|ev| day >= ev && day - ev <= def_days)
            {
                m *= sccs.event_exposure_deferral_rr;
            }
            // Forward-in-time post-event contraindication: any prior event reduces future exposures
            if has_prior_ev && (sccs.post_event_contraindication_rr - 1.0).abs() > 1e-12 {
                m *= sccs.post_event_contraindication_rr;
            }
            (base_exp_annual * m) / DAYS_PER_YEAR
        };

        // 2. Exact instantaneous outcome intensity at `day` given strictly past history `<= day`
        let in_refractory = refractory > 0 && last_ev_day.is_some_and(|ev| day - ev < refractory);
        let lambda_out_daily = if in_refractory || base_out_annual <= 0.0 || day < birth_day {
            0.0
        } else {
            let mut m = seasonal_mult(day, sccs.seasonality_amp_outcome, sccs.seasonality_peak_day);
            let in_risk_window = exp_days.iter().any(|&ed| {
                let delta = day - ed;
                delta >= rw_start && delta <= rw_end
            });
            if in_risk_window {
                m *= sccs.true_irr;
            }
            (base_out_annual * m) / DAYS_PER_YEAR
        };

        let u_draw = rng.next_uniform_open01() * max_total_daily;
        if u_draw < lambda_exp_daily {
            exp_days.push(day);
            last_exp_day = Some(day);
            let stop_day = (day + exp_dur - 1).min(cal_end).max(day);
            out.exposures.push(LatentTreatment {
                pathway: Cow::Borrowed("sccs"),
                drug_concept_id: sccs.exposure_drug_concept_id,
                ingredient_concept_id: sccs.exposure_ingredient_concept_id,
                start_day: day,
                stop_day,
                stop_exclusive: false,
                days_supply: exp_dur.min(60),
                true_propensity: None,
                true_log_hr: sccs.true_irr.ln(),
            });
        } else if u_draw < lambda_exp_daily + lambda_out_daily {
            has_prior_ev = true;
            last_ev_day = Some(day);
            out.outcomes.push(LatentCondition {
                pathway: Cow::Borrowed("sccs"),
                concept_id: sccs.outcome_concept_id,
                onset_day: day,
                recognition_day: day,
                is_chronic: false,
                severity: EventSeverity::Inpatient,
                is_negative_control: false,
            });
            if sccs.post_event_mortality_log_hr.abs() > 1e-12 && sccs.post_event_mortality_days > 0 {
                out.death_mods.push(DeathModifier {
                    start_day: day,
                    end_day: day
                        .saturating_add(sccs.post_event_mortality_days)
                        .min(cal_end_excl),
                    log_hr: sccs.post_event_mortality_log_hr,
                });
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::ymd_to_days;
    use crate::rng::{FeatureTag, StreamDomain};

    #[test]
    fn clean_sccs_recovers_exact_irr() {
        let sccs = SccsScenarioSpec {
            enabled: true,
            true_irr: 3.0,
            exposure_annual_rate: 0.40,
            baseline_outcome_annual_rate: 0.008,
            exposure_duration_days: 14,
            exposure_min_gap_days: 30,
            risk_window_start_days: 1,
            risk_window_end_days: 28,
            refractory_days: 7,
            seasonality_amp_exposure: 0.0,
            seasonality_amp_outcome: 0.0,
            seasonality_peak_day: 15.0,
            event_exposure_deferral_days: 0,
            event_exposure_deferral_rr: 1.0,
            post_event_contraindication_rr: 1.0,
            post_event_mortality_log_hr: 0.0,
            post_event_mortality_days: 30,
            exposure_drug_concept_id: DEFAULT_SCCS_EXPOSURE_DRUG,
            exposure_ingredient_concept_id: DEFAULT_SCCS_EXPOSURE_INGREDIENT,
            outcome_concept_id: DEFAULT_SCCS_OUTCOME_CONCEPT,
        };
        let cal_s = ymd_to_days(2018, 1, 1);
        let cal_e = ymd_to_days(2022, 12, 31);
        let birth = ymd_to_days(1970, 1, 1);

        let mut ev_exposed = 0_u64;
        let mut ev_unexposed = 0_u64;
        let mut pt_exposed = 0_u64;
        let mut pt_unexposed = 0_u64;
        let total_days = (cal_e - cal_s + 1) as u64;

        for pid in 1..=8_000_u64 {
            let mut rng = Pcg64::for_person_feature(42, pid, StreamDomain::Biology, FeatureTag::BioSccs);
            let res = simulate_sccs_for_person(&sccs, cal_s, cal_e, birth, [0.0; 5], 0.0, &mut rng);
            let mut is_exp_day = vec![false; total_days as usize];
            for t in &res.exposures {
                let rs = (t.start_day + sccs.risk_window_start_days).max(cal_s);
                let re = (t.start_day + sccs.risk_window_end_days).min(cal_e);
                for d in rs..=re {
                    is_exp_day[(d - cal_s) as usize] = true;
                }
            }
            let e_pt = is_exp_day.iter().filter(|&&b| b).count() as u64;
            pt_exposed += e_pt;
            pt_unexposed += total_days - e_pt;
            for c in &res.outcomes {
                if is_exp_day[(c.onset_day - cal_s) as usize] {
                    ev_exposed += 1;
                } else {
                    ev_unexposed += 1;
                }
            }
        }
        let rate_e = (ev_exposed as f64) / (pt_exposed as f64);
        let rate_u = (ev_unexposed as f64) / (pt_unexposed as f64);
        let emp_irr = rate_e / rate_u;
        assert!(
            (emp_irr - 3.0).abs() < 0.30,
            "expected empirical IRR ~ 3.0, got {emp_irr:.3} (ev_e={ev_exposed}, ev_u={ev_unexposed})"
        );
    }

    #[test]
    fn forward_event_deferral_and_contraindication_work_causally() {
        let cal_s = ymd_to_days(2018, 1, 1);
        let cal_e = ymd_to_days(2022, 12, 31);
        let birth = ymd_to_days(1970, 1, 1);

        // 1. Strict contraindication (`post_event_contraindication_rr = 0.0`): ZERO exposures after first event
        let sccs_contra = SccsScenarioSpec {
            enabled: true,
            true_irr: 1.0,
            exposure_annual_rate: 0.60,
            baseline_outcome_annual_rate: 0.15,
            post_event_contraindication_rr: 0.0,
            ..SccsScenarioSpec::default()
        };
        let mut n_cases = 0;
        for pid in 1..=2_000_u64 {
            let mut rng = Pcg64::for_person_feature(99, pid, StreamDomain::Biology, FeatureTag::BioSccs);
            let res = simulate_sccs_for_person(&sccs_contra, cal_s, cal_e, birth, [0.0; 5], 0.0, &mut rng);
            if let Some(first_ev) = res.outcomes.first().map(|c| c.onset_day) {
                n_cases += 1;
                for ex in &res.exposures {
                    assert!(
                        ex.start_day <= first_ev,
                        "exposure {} occurred strictly after contraindication event {}",
                        ex.start_day,
                        first_ev
                    );
                }
            }
        }
        assert!(n_cases > 500);

        // 2. Forward deferral (`event_exposure_deferral_days = 14, rr = 0.05`) produces pre-exposure dip
        let sccs_def = SccsScenarioSpec {
            enabled: true,
            true_irr: 1.0,
            exposure_annual_rate: 0.80,
            baseline_outcome_annual_rate: 0.12,
            event_exposure_deferral_days: 14,
            event_exposure_deferral_rr: 0.05,
            ..SccsScenarioSpec::default()
        };
        let mut pre_14 = 0_u64;
        let mut post_14 = 0_u64;
        for pid in 1..=6_000_u64 {
            let mut rng = Pcg64::for_person_feature(77, pid, StreamDomain::Biology, FeatureTag::BioSccs);
            let res = simulate_sccs_for_person(&sccs_def, cal_s, cal_e, birth, [0.0; 5], 0.0, &mut rng);
            for ex in &res.exposures {
                for ev in &res.outcomes {
                    let delta = ev.onset_day - ex.start_day;
                    if (-14..=-1).contains(&delta) {
                        pre_14 += 1;
                    } else if (1..=14).contains(&delta) {
                        post_14 += 1;
                    }
                }
            }
        }
        assert!(post_14 > 80);
        assert!(
            (pre_14 as f64) < (post_14 as f64) * 0.25,
            "expected strong pre-exposure dip from forward event->exposure deferral: pre={pre_14}, post={post_14}"
        );
    }
}
