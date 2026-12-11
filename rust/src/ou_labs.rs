//! Adapted left-knot Layer-1 Ornstein-Uhlenbeck biomarker trajectories (`Y(t) = m(t) + R(t)`).
//!
//! Eliminates future-knot peeking (`knots[k+1]` is NEVER read at `t < t_{k+1}`):
//! - Knot grid starts at `grid_start = cal_start - 1825` (matching `biology.rs` 5-year lookback)
//!   with fixed 30-day spacing, and `for_hazard` setpoints clamp `eval_day = knot_day.min(day)`
//!   so even pre-grid queries cannot read future clinical changes.
//! - Layer-1 hazards read the **left-knot adapted state** `Y(t_k) = m(t_k) + R_k`, which is
//!   piecewise-constant on `[t_k, t_{k+1})` so competing-risk integration stays 100% exact
//!   and rejection-free via `sample_piecewise_exp` and `exact_competing_risk_piecewise`.
//! - Layer-2 lab measurements evaluate strictly forward from the left knot `R_k` to day `t`
//!   (`R(t) = exp(-theta*dt) * R_k + sd_stat * sqrt(1 - exp(-2*theta*dt)) * Z_day`), added to
//!   the smooth analytical exponential-filtered mean `m(t)` (with physiological clamping and
//!   2-decimal rounding in Layer 2, and no separate assay-noise term).
//! - Exact Oracle evaluation reconstructs pre-index knots `0..=k(t_0)` strictly from
//!   `FeatureTag::BioLabs` and samples fresh forward OU transitions for `k > k(t_0)` inside each
//!   Rao-Blackwellized trajectory (paired via CRN across counterfactual arms).

use crate::biology::DAYS_PER_YEAR;
use crate::rng::{FeatureTag, Pcg64, StreamDomain};
use crate::spec::NonlinearHazardSpec;

/// Pre-history span before `cal_start` (1,825 days = 5 years, covering the full Layer-1
/// lookback horizon in `biology.rs` so pre-study hazard queries never clamp to a future knot).
pub const OU_PRE_HISTORY_DAYS: i32 = 1_825;
pub const OU_KNOT_STEP_DAYS: i32 = 30;

/// `(theta_per_year, stationary_sd)` for the 7 longitudinal biomarker slots:
/// `[0: BMI, 1: SBP, 2: DBP, 3: HbA1c, 4: log-Scr (eGFR), 5: LDL, 6: Hemoglobin]`.
pub const OU_SLOT_PARAMS: [(f64, f64); 7] = [
    (0.25, 2.2),  // 0: BMI
    (0.75, 8.5),  // 1: SBP
    (0.75, 5.2),  // 2: DBP
    (0.55, 0.45), // 3: HbA1c
    (0.35, 0.16), // 4: Creatinine / eGFR (shared log-Scr renal state)
    (0.50, 16.0), // 5: LDL
    (0.85, 0.85), // 6: Hemoglobin
];

/// Clinical exponential relaxation time constants (days) for smooth mean `m(t)`.
pub const TAU_HBA1C_DAYS: f64 = 90.0;
pub const TAU_SBP_DAYS: f64 = 21.0;
pub const TAU_LDL_DAYS: f64 = 45.0;
pub const TAU_CKD_DAYS: f64 = 60.0;

/// Exact race-free CKD-EPI 2021 eGFR equation (Inker et al., NEJM 2021).
#[inline]
pub fn ckd_epi_2021(scr_mg_dl: f64, age_years: f64, female: bool) -> f64 {
    let (kappa, alpha, sex_mult) = if female {
        (0.7, -0.241, 1.012)
    } else {
        (0.9, -0.302, 1.000)
    };
    let ratio = (scr_mg_dl / kappa).max(1e-4);
    142.0
        * ratio.min(1.0).powf(alpha)
        * ratio.max(1.0).powf(-1.200)
        * 0.9938_f64.powf(age_years)
        * sex_mult
}

/// Exact analytical exponential-filter response in `[0, 1]` to a step turning on at `start_day`.
///
/// Solves `tau * dm/dt + m = 1_{t >= start_day}` with `m(start_day) = 0`.
#[inline]
pub fn exp_relax(day: i32, start_day: Option<i32>, tau_days: f64) -> f64 {
    let Some(ts) = start_day else {
        return 0.0;
    };
    if day < ts {
        return 0.0;
    }
    let dt = f64::from(day - ts);
    if dt <= 0.0 {
        return 0.0;
    }
    1.0 - (-dt / tau_days.max(1.0)).exp()
}

/// Deterministic SplitMix64 normal for site-invariant forward intra-knot day evaluation.
#[inline]
pub fn det_day_normal(seed: u64, person_id: i64, tag: u64, day: i32) -> f64 {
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

/// Strictly adapted left-knot OU residual chain `R_k` on `[cal_start - 365, cal_end + 30]`.
#[derive(Clone, Debug)]
pub struct AdaptedOuChain {
    pub grid_start: i32,
    pub knots: [Vec<f64>; 7],
}

impl AdaptedOuChain {
    /// Generate the complete Layer-1 OU knot chain on `FeatureTag::BioLabs` for one person.
    ///
    /// Draws knots slot-by-slot per knot index `k` (row-major over time `k = 0..n_knots`, then
    /// `slot = 0..7`) so truncating the prefix strictly at `k <= k(t_0)` consumes ZERO draws
    /// from any future knot `k > k(t_0)`!
    pub fn new_full(seed: u64, local_pid: i64, cal_start: i32, cal_end: i32) -> Self {
        let grid_start = cal_start - OU_PRE_HISTORY_DAYS;
        let n_knots = ((cal_end - grid_start).max(0) / OU_KNOT_STEP_DAYS) as usize + 2;
        let mut rng = Pcg64::for_person_feature(
            seed,
            local_pid as u64,
            StreamDomain::Biology,
            FeatureTag::BioLabs,
        );
        let dt_yr = f64::from(OU_KNOT_STEP_DAYS) / DAYS_PER_YEAR;
        let params: [(f64, f64); 7] = std::array::from_fn(|s| {
            let (theta, sd) = OU_SLOT_PARAMS[s];
            let phi = (-theta * dt_yr).exp();
            let step_sd = sd * (1.0 - phi * phi).max(0.0).sqrt();
            (phi, step_sd)
        });
        let mut knots: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::with_capacity(n_knots));
        // k = 0 stationary initial draw
        for s in 0..7 {
            knots[s].push(OU_SLOT_PARAMS[s].1 * rng.next_standard_normal());
        }
        // k = 1..n_knots exact forward Markov steps (chronological order!)
        for k in 1..n_knots {
            for s in 0..7 {
                let (phi, step_sd) = params[s];
                let prev = knots[s][k - 1];
                knots[s].push(prev * phi + step_sd * rng.next_standard_normal());
            }
        }
        Self { grid_start, knots }
    }

    /// Reconstruct ONLY the pre-index adapted prefix `0..=k(t_0)` from `FeatureTag::BioLabs`,
    /// then draw fresh forward Markov OU transitions for `k(t_0) + 1 .. n_knots` from `trng`.
    ///
    /// Guarantees mathematically ZERO peeking at realized post-index Layer-1 OU shocks!
    pub fn new_oracle_rollout(
        seed: u64,
        local_pid: i64,
        cal_start: i32,
        t0: i32,
        t_end: i32,
        trng: &mut Pcg64,
    ) -> Self {
        let grid_start = cal_start - OU_PRE_HISTORY_DAYS;
        let k0 = ((t0 - grid_start).max(0) / OU_KNOT_STEP_DAYS) as usize;
        let k_end = ((t_end - grid_start).max(0) / OU_KNOT_STEP_DAYS) as usize + 1;
        let n_knots = k_end.max(k0 + 1) + 1;

        let mut bio_rng = Pcg64::for_person_feature(
            seed,
            local_pid as u64,
            StreamDomain::Biology,
            FeatureTag::BioLabs,
        );
        let dt_yr = f64::from(OU_KNOT_STEP_DAYS) / DAYS_PER_YEAR;
        let params: [(f64, f64); 7] = std::array::from_fn(|s| {
            let (theta, sd) = OU_SLOT_PARAMS[s];
            let phi = (-theta * dt_yr).exp();
            let step_sd = sd * (1.0 - phi * phi).max(0.0).sqrt();
            (phi, step_sd)
        });
        let mut knots: [Vec<f64>; 7] = std::array::from_fn(|_| Vec::with_capacity(n_knots));
        for s in 0..7 {
            knots[s].push(OU_SLOT_PARAMS[s].1 * bio_rng.next_standard_normal());
        }
        // Prefix strictly for k <= k0 from Layer-1 BioLabs RNG
        for k in 1..=k0 {
            for s in 0..7 {
                let (phi, step_sd) = params[s];
                let prev = knots[s][k - 1];
                knots[s].push(prev * phi + step_sd * bio_rng.next_standard_normal());
            }
        }
        // Fresh forward rollout strictly for k > k0 from Oracle CRN trajectory RNG
        for k in (k0 + 1)..n_knots {
            for s in 0..7 {
                let (phi, step_sd) = params[s];
                let prev = knots[s][k - 1];
                knots[s].push(prev * phi + step_sd * trng.next_standard_normal());
            }
        }
        Self { grid_start, knots }
    }

    #[inline]
    pub fn knot_index(&self, day: i32) -> usize {
        let off = (day - self.grid_start).max(0);
        let k = (off / OU_KNOT_STEP_DAYS) as usize;
        k.min(self.knots[0].len().saturating_sub(1))
    }

    #[inline]
    pub fn knot_day(&self, k: usize) -> i32 {
        self.grid_start.saturating_add((k as i32) * OU_KNOT_STEP_DAYS)
    }

    /// Push all 30-day knot dates strictly inside `(start_day, end_day)` into `cuts`.
    pub fn push_knot_cuts(&self, start_day: i32, end_day: i32, cuts: &mut Vec<i32>) {
        if end_day <= start_day {
            return;
        }
        let k_start = if start_day < self.grid_start {
            0
        } else {
            self.knot_index(start_day) + 1
        };
        let k_end = self.knot_index(end_day);
        for k in k_start..=k_end {
            let kd = self.knot_day(k);
            if kd > start_day && kd < end_day {
                cuts.push(kd);
            }
        }
    }

    /// Left-knot residual `R_{k(day)}` (strictly piecewise-constant on `[t_k, t_{k+1})`).
    #[inline]
    pub fn left_knot_residual(&self, slot: usize, day: i32) -> f64 {
        let k = self.knot_index(day);
        self.knots[slot][k]
    }

    /// Strictly forward-adapted residual at arbitrary `day` conditioned ONLY on left knot `R_k`.
    /// NEVER reads `R_{k+1}`!
    #[inline]
    pub fn forward_adapted_residual(
        &self,
        slot: usize,
        day: i32,
        seed: u64,
        local_pid: i64,
    ) -> f64 {
        let k = self.knot_index(day);
        let x0 = self.knots[slot][k];
        let dt = (day - self.knot_day(k)).max(0);
        if dt == 0 {
            return x0;
        }
        let (theta, sd_stat) = OU_SLOT_PARAMS[slot];
        let phi = (-theta * (f64::from(dt) / DAYS_PER_YEAR)).exp();
        let cond_sd = sd_stat * (1.0 - phi * phi).max(0.0).sqrt();
        let z = det_day_normal(
            seed,
            local_pid,
            0x0002_0000_0000_0000 | (slot as u64),
            day,
        );
        phi * x0 + cond_sd * z
    }

    /// Smooth analytical HbA1c value at `day` using either left-knot (`for_hazard = true`) or
    /// forward-adapted (`for_hazard = false`) OU residual.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn hba1c_at(
        &self,
        day: i32,
        u: [f64; 5],
        t2dm_day: Option<i32>,
        met_start: Option<i32>,
        dm2_start: Option<i32>,
        for_hazard: bool,
        seed: u64,
        local_pid: i64,
    ) -> f64 {
        let eval_day = if for_hazard {
            self.knot_day(self.knot_index(day)).min(day)
        } else {
            day
        };
        let r = if for_hazard {
            self.left_knot_residual(3, day)
        } else {
            self.forward_adapted_residual(3, day, seed, local_pid)
        };
        let mu = 5.35
            + 0.45 * u[0]
            + 2.15 * exp_relax(eval_day, t2dm_day, TAU_HBA1C_DAYS)
            - 0.85 * exp_relax(eval_day, met_start, TAU_HBA1C_DAYS)
            - 0.45 * exp_relax(eval_day, dm2_start, TAU_HBA1C_DAYS);
        (mu + r).clamp(4.0, 14.5)
    }

    /// Smooth analytical SBP value at `day`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn sbp_at(
        &self,
        day: i32,
        birth_day: i32,
        u: [f64; 5],
        htn_day: Option<i32>,
        bp_drug_start: Option<i32>,
        for_hazard: bool,
        seed: u64,
        local_pid: i64,
    ) -> f64 {
        let eval_day = if for_hazard {
            self.knot_day(self.knot_index(day)).min(day)
        } else {
            day
        };
        let age = ((i64::from(eval_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(1.0);
        let r = if for_hazard {
            self.left_knot_residual(1, day)
        } else {
            self.forward_adapted_residual(1, day, seed, local_pid)
        };
        let mu = 122.0
            + 8.5 * u[0]
            + 0.35 * (age - 50.0)
            + 18.0 * exp_relax(eval_day, htn_day, TAU_SBP_DAYS)
            - 12.0 * exp_relax(eval_day, bp_drug_start, TAU_SBP_DAYS);
        (mu + r).clamp(75.0, 230.0)
    }

    /// Smooth analytical Scr & CKD-EPI 2021 eGFR at `day`.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    pub fn scr_and_egfr_at(
        &self,
        day: i32,
        birth_day: i32,
        female: bool,
        u: [f64; 5],
        ckd_day: Option<i32>,
        for_hazard: bool,
        seed: u64,
        local_pid: i64,
    ) -> (f64, f64) {
        let eval_day = if for_hazard {
            self.knot_day(self.knot_index(day)).min(day)
        } else {
            day
        };
        let age = ((i64::from(eval_day) - i64::from(birth_day)) as f64 / DAYS_PER_YEAR).max(1.0);
        let r = if for_hazard {
            self.left_knot_residual(4, day)
        } else {
            self.forward_adapted_residual(4, day, seed, local_pid)
        };
        let base_ln_scr = (if female { -0.25 } else { -0.02 })
            + 0.0055 * (age - 40.0).max(0.0)
            + 0.14 * u[1]
            + 0.58 * exp_relax(eval_day, ckd_day, TAU_CKD_DAYS);
        let scr = (base_ln_scr + r).exp().clamp(0.35, 11.0);
        let egfr = ckd_epi_2021(scr, age, female).clamp(5.0, 140.0);
        (scr, egfr)
    }
}

/// Target outcome class for calibrated nonlinear lab-coupled hazard shifts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabHazardKind {
    Cardiovascular, // AMI, Stroke
    RenalMicro,     // CKD, Diabetic Nephropathy/Retinopathy/Neuropathy
    Mortality,      // Competing all-cause death
}

/// Calibrated typed nonlinear hinge + interaction log-HR from adapted `(HbA1c, SBP, eGFR)`.
#[inline]
pub fn nonlinear_lab_log_hr(
    nl: &NonlinearHazardSpec,
    kind: LabHazardKind,
    hba1c: f64,
    sbp: f64,
    egfr: f64,
) -> f64 {
    if !nl.enabled {
        return 0.0;
    }
    let h_a1c = (hba1c - 6.5).max(0.0);
    let h_sbp = ((sbp - 130.0) / 10.0).max(0.0);
    let h_egfr = ((60.0 - egfr) / 15.0).max(0.0);
    match kind {
        LabHazardKind::Cardiovascular => (nl.hba1c_hinge_coef * h_a1c
            + nl.sbp_hinge_coef * h_sbp
            + nl.egfr_hinge_coef * h_egfr
            + nl.interaction_coef * h_a1c * h_sbp)
            .clamp(-4.0, 4.5),
        LabHazardKind::RenalMicro => {
            (nl.hba1c_hinge_coef * h_a1c + 0.5 * nl.sbp_hinge_coef * h_sbp).clamp(-3.0, 4.0)
        }
        LabHazardKind::Mortality => (0.5 * nl.egfr_hinge_coef * h_egfr).clamp(-2.0, 3.0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calendar::ymd_to_days;

    #[test]
    fn oracle_prefix_matches_full_chain_strictly_with_zero_future_peeking() {
        let cal_s = ymd_to_days(2016, 1, 1);
        let cal_e = ymd_to_days(2024, 12, 31);
        let t0 = ymd_to_days(2019, 5, 17); // Off-knot landmark!
        let full = AdaptedOuChain::new_full(42, 123, cal_s, cal_e);
        let mut trng = Pcg64::for_person(999, 123, StreamDomain::Oracle);
        let rollout = AdaptedOuChain::new_oracle_rollout(42, 123, cal_s, t0, cal_e, &mut trng);

        let k0 = full.knot_index(t0);
        assert!(k0 > 20);
        // Every knot <= k0 MUST be bit-for-bit identical!
        for s in 0..7 {
            for k in 0..=k0 {
                assert_eq!(full.knots[s][k], rollout.knots[s][k]);
            }
            // Post-index knot k0 + 1 comes from fresh rollout RNG (not identical to full!)
            assert_ne!(full.knots[s][k0 + 1], rollout.knots[s][k0 + 1]);
        }
    }

    #[test]
    fn smooth_exponential_filter_is_continuous_and_bounded() {
        let start = 1000;
        assert_eq!(exp_relax(999, Some(start), 90.0), 0.0);
        assert_eq!(exp_relax(1000, Some(start), 90.0), 0.0);
        let r90 = exp_relax(1090, Some(start), 90.0);
        assert!((r90 - (1.0 - (-1.0_f64).exp())).abs() < 1e-12);
        let r360 = exp_relax(1360, Some(start), 90.0);
        assert!(r360 > 0.98 && r360 < 1.0);
    }

    #[test]
    fn pre_grid_and_lookback_hazard_queries_never_peek_at_future_onsets() {
        let cal_s = ymd_to_days(2016, 1, 1);
        let cal_e = ymd_to_days(2024, 12, 31);
        let birth = ymd_to_days(1960, 1, 1);
        let chain = AdaptedOuChain::new_full(7, 99, cal_s, cal_e);
        let u = [0.4, 0.2, 0.0, 0.0, 0.1];

        // Lookback day 4 years before cal_start (well before old 365-day grid_start!)
        let d_lookback = cal_s - 1_460;
        assert!(d_lookback >= chain.grid_start);
        // Moving diabetes/HTN/CKD onset from just before cal_start-365 to after cal_start-365
        // MUST leave lookback hazard evaluations strictly unchanged!
        let a1c_before = chain.hba1c_at(d_lookback, u, Some(cal_s - 400), None, None, true, 7, 99);
        let a1c_after = chain.hba1c_at(d_lookback, u, Some(cal_s - 300), None, None, true, 7, 99);
        assert_eq!(a1c_before, a1c_after);

        let sbp_before =
            chain.sbp_at(d_lookback, birth, u, Some(cal_s - 400), None, true, 7, 99);
        let sbp_after =
            chain.sbp_at(d_lookback, birth, u, Some(cal_s - 300), None, true, 7, 99);
        assert_eq!(sbp_before, sbp_after);

        // Even for a hypothetical query strictly before grid_start, `eval_day.min(day)`
        // prevents reading any future clinical onset between `day` and `grid_start`.
        let d_pre_grid = chain.grid_start - 100;
        let a1c_pg_1 =
            chain.hba1c_at(d_pre_grid, u, Some(chain.grid_start - 10), None, None, true, 7, 99);
        let a1c_pg_2 =
            chain.hba1c_at(d_pre_grid, u, Some(chain.grid_start + 10), None, None, true, 7, 99);
        assert_eq!(a1c_pg_1, a1c_pg_2);

        let (_, egfr_pg_1) = chain.scr_and_egfr_at(
            d_pre_grid,
            birth,
            true,
            u,
            Some(chain.grid_start - 10),
            true,
            7,
            99,
        );
        let (_, egfr_pg_2) = chain.scr_and_egfr_at(
            d_pre_grid,
            birth,
            true,
            u,
            Some(chain.grid_start + 10),
            true,
            7,
            99,
        );
        assert_eq!(egfr_pg_1, egfr_pg_2);
    }
}
