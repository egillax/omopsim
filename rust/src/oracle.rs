//! Rayon-parallel exact analytical oracle evaluation (`true_risk`, `true_survival`,
//! `true_competing_death_risk`, `true_annual_hazard`, and counterfactuals `Y(1)` vs `Y(0)`).
//!
//! Calls the exact same hazard kernels in `hazards.rs` used during Layer-1 generation.

use rayon::prelude::*;

use crate::biology::{DAYS_PER_YEAR, NEGATIVE_CONTROL_CONDITIONS};
use crate::calendar::parse_iso_date;
use crate::hazards::{
    ami_annual_rate, death_linear_predictor, exact_all_cause_death_risk, exact_competing_risk,
    gi_bleed_annual_rate, gi_bleed_celecoxib_log_hr, negative_control_annual_rate,
    stroke_annual_rate, stroke_anticoag_log_hr, AnticoagArm, CompetingRiskSummary, NsaidArm,
};
use crate::spec::SimulationSpec;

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
                    if idx >= NEGATIVE_CONTROL_CONDITIONS.len() {
                        return Err(format!(
                            "negative_control index {idx} out of range 0..{}",
                            NEGATIVE_CONTROL_CONDITIONS.len()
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
                     'negative_control:<0..24>', or a negative-control concept_id"
                ))
            }
        }
    }
}

/// Supported counterfactual treatment interventions `do(A = a)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TreatmentIntervention {
    Observed,
    Nsaid(NsaidArm),
    Anticoag(AnticoagArm),
}

impl TreatmentIntervention {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name.trim().to_ascii_lowercase().as_str() {
            "observed" => Ok(Self::Observed),
            "none" | "unexposed" | "no_nsaid" => Ok(Self::Nsaid(NsaidArm::None)),
            "non_selective_nsaid" | "nsaid" | "diclofenac" | "naproxen" | "ibuprofen" => {
                Ok(Self::Nsaid(NsaidArm::NonSelective))
            }
            "celecoxib" | "1118084" => Ok(Self::Nsaid(NsaidArm::Celecoxib)),
            "no_anticoag" => Ok(Self::Anticoag(AnticoagArm::None)),
            "warfarin" | "1310149" => Ok(Self::Anticoag(AnticoagArm::Warfarin)),
            "doac" | "apixaban" | "rivaroxaban" | "43013024" | "40241331" => {
                Ok(Self::Anticoag(AnticoagArm::Doac))
            }
            other => Err(format!(
                "unknown treatment intervention '{other}'; expected 'celecoxib', \
                 'non_selective_nsaid', 'none', 'doac', 'warfarin', or 'no_anticoag'"
            )),
        }
    }
}

/// Borrowed SoA view of cohort latent features prepared by Python `OracleHandle`.
pub struct OracleCohortView<'a> {
    pub birth_days: &'a [i32],
    pub index_days: &'a [i32],
    pub u1: &'a [f64],
    pub u2: &'a [f64],
    pub u3: &'a [f64],
    pub u4: &'a [f64],
    pub u5: &'a [f64],
    pub u_unobs: &'a [f64],
    pub care_seeking: &'a [f64],
    pub has_ulcer: &'a [u8],
    pub has_afib: &'a [u8],
    pub has_htn: &'a [u8],
    pub has_cad: &'a [u8],
    pub nsaid_arm: &'a [i32],
    pub anticoag_arm: &'a [i32],
}

impl<'a> OracleCohortView<'a> {
    pub fn len(&self) -> usize {
        self.birth_days.len()
    }

    pub fn is_empty(&self) -> bool {
        self.birth_days.is_empty()
    }

    pub fn validate_lengths(&self) -> Result<(), String> {
        let n = self.len();
        let all = [
            self.index_days.len(),
            self.u1.len(),
            self.u2.len(),
            self.u3.len(),
            self.u4.len(),
            self.u5.len(),
            self.u_unobs.len(),
            self.care_seeking.len(),
            self.has_ulcer.len(),
            self.has_afib.len(),
            self.has_htn.len(),
            self.has_cad.len(),
            self.nsaid_arm.len(),
            self.anticoag_arm.len(),
        ];
        if all.iter().any(|&l| l != n) {
            return Err("all cohort feature arrays passed to oracle must have identical length".to_string());
        }
        Ok(())
    }
}

/// Output arrays from `evaluate_risk_batch`.
pub struct OracleRiskResult {
    pub true_risk: Vec<f64>,
    pub true_survival: Vec<f64>,
    pub true_competing_death_risk: Vec<f64>,
    pub true_annual_hazard: Vec<f64>,
}

/// Evaluate exact risk for one entry under an optional counterfactual intervention.
#[inline]
fn eval_one(
    idx: usize,
    cohort: &OracleCohortView<'_>,
    spec: &SimulationSpec,
    cal_start: i32,
    outcome: OracleOutcome,
    horizon_days: f64,
    intervention: TreatmentIntervention,
) -> Result<CompetingRiskSummary, String> {
    let u = [
        cohort.u1[idx],
        cohort.u2[idx],
        cohort.u3[idx],
        cohort.u4[idx],
        cohort.u5[idx],
    ];
    let u_unobs = cohort.u_unobs[idx];
    let birth_day = cohort.birth_days[idx];
    let index_day = cohort.index_days[idx];
    let age_at_start = (cal_start - birth_day) as f64 / DAYS_PER_YEAR;
    let age_at_index = ((index_day - birth_day) as f64 / DAYS_PER_YEAR).max(0.0);
    let death_eta = death_linear_predictor(u, u_unobs, spec);

    let mut nsaid = NsaidArm::from_i32(cohort.nsaid_arm[idx])?;
    let mut anticoag = AnticoagArm::from_i32(cohort.anticoag_arm[idx])?;
    match intervention {
        TreatmentIntervention::Observed => {}
        TreatmentIntervention::Nsaid(a) => nsaid = a,
        TreatmentIntervention::Anticoag(a) => anticoag = a,
    }

    let summary = match outcome {
        OracleOutcome::Death => exact_all_cause_death_risk(age_at_index, death_eta, horizon_days),
        OracleOutcome::GiBleed => {
            let rate = gi_bleed_annual_rate(
                u,
                age_at_start,
                u_unobs,
                cohort.has_ulcer[idx] != 0,
                anticoag != AnticoagArm::None,
                nsaid,
                spec,
            );
            exact_competing_risk(rate, age_at_index, death_eta, horizon_days)
        }
        OracleOutcome::Stroke => {
            let rate = stroke_annual_rate(
                u,
                age_at_start,
                u_unobs,
                cohort.has_afib[idx] != 0,
                cohort.has_htn[idx] != 0,
                anticoag,
                spec,
            );
            exact_competing_risk(rate, age_at_index, death_eta, horizon_days)
        }
        OracleOutcome::Ami => {
            let rate = ami_annual_rate(u, cohort.has_cad[idx] != 0, spec);
            exact_competing_risk(rate, age_at_index, death_eta, horizon_days)
        }
        OracleOutcome::NegativeControl(nc_idx) => {
            let rate = negative_control_annual_rate(
                nc_idx,
                age_at_start,
                cohort.care_seeking[idx],
                u[4],
            );
            exact_competing_risk(rate, age_at_index, death_eta, horizon_days)
        }
    };
    Ok(summary)
}

/// Evaluate exact analytical oracle risk for every cohort entry in Rayon parallel.
pub fn evaluate_risk_batch(
    spec: &SimulationSpec,
    cohort: &OracleCohortView<'_>,
    outcome_name: &str,
    horizon_days: f64,
    intervention_name: &str,
) -> Result<OracleRiskResult, String> {
    cohort.validate_lengths()?;
    if horizon_days < 0.0 || !horizon_days.is_finite() {
        return Err(format!("horizon_days must be finite and >= 0, got {horizon_days}"));
    }
    let cal_start = parse_iso_date(&spec.population.calendar_start)?;
    let outcome = OracleOutcome::parse(outcome_name)?;
    let intervention = TreatmentIntervention::parse(intervention_name)?;
    let n = cohort.len();

    let rows: Result<Vec<CompetingRiskSummary>, String> = (0..n)
        .into_par_iter()
        .map(|i| eval_one(i, cohort, spec, cal_start, outcome, horizon_days, intervention))
        .collect();
    let rows = rows?;

    let mut true_risk = Vec::with_capacity(n);
    let mut true_survival = Vec::with_capacity(n);
    let mut true_competing_death_risk = Vec::with_capacity(n);
    let mut true_annual_hazard = Vec::with_capacity(n);
    for r in rows {
        true_risk.push(r.true_risk);
        true_survival.push(r.true_survival);
        true_competing_death_risk.push(r.true_competing_death_risk);
        true_annual_hazard.push(r.true_annual_hazard);
    }
    Ok(OracleRiskResult {
        true_risk,
        true_survival,
        true_competing_death_risk,
        true_annual_hazard,
    })
}

/// Exact structural hazard ratio `HR(treat_1 vs treat_0)` for `outcome`.
pub fn true_structural_hr(
    spec: &SimulationSpec,
    outcome_name: &str,
    treat_1: &str,
    treat_0: &str,
) -> Result<f64, String> {
    let outcome = OracleOutcome::parse(outcome_name)?;
    let t1 = TreatmentIntervention::parse(treat_1)?;
    let t0 = TreatmentIntervention::parse(treat_0)?;
    let log_hr = match (outcome, t1, t0) {
        (OracleOutcome::NegativeControl(_), _, _) => 0.0,
        (OracleOutcome::GiBleed, TreatmentIntervention::Nsaid(a1), TreatmentIntervention::Nsaid(a0)) => {
            let eff = |a: NsaidArm| match a {
                NsaidArm::None => 0.0,
                NsaidArm::NonSelective => 0.70,
                NsaidArm::Celecoxib => 0.70 + gi_bleed_celecoxib_log_hr(spec),
            };
            eff(a1) - eff(a0)
        }
        (
            OracleOutcome::Stroke,
            TreatmentIntervention::Anticoag(a1),
            TreatmentIntervention::Anticoag(a0),
        ) => stroke_anticoag_log_hr(a1, spec) - stroke_anticoag_log_hr(a0, spec),
        _ => 0.0,
    };
    Ok(log_hr.exp())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{
        ClinicalSpec, EtlQuirksSpec, PopulationSpec, SiteProfileSpec, VocabSpec,
        SPEC_SCHEMA_VERSION,
    };

    fn test_spec() -> SimulationSpec {
        SimulationSpec {
            schema_version: SPEC_SCHEMA_VERSION,
            cdm_version: "5.4".to_string(),
            seed: 42,
            chunk_size: 128,
            population: PopulationSpec {
                n: 100,
                calendar_start: "2016-01-01".to_string(),
                calendar_end: "2024-12-31".to_string(),
                age_dist: "general_adult".to_string(),
                female_fraction: 0.51,
                deprivation_std: 1.0,
                age_shift_years: 0.0,
            },
            clinical: ClinicalSpec {
                model: "general_population".to_string(),
                unmeasured_confounding: 0.5,
                negative_control_count: 25,
                background_cloud_size: 1200,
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
                quirks: EtlQuirksSpec {
                    drop_unit_concept_id: false,
                    drop_reference_ranges: false,
                    drop_death_table: false,
                    truncate_lookback_days: None,
                    day0_outcome_leakage_prob: 0.0,
                },
            },
            vocab: VocabSpec {
                tier: "core".to_string(),
                path: None,
            },
        }
    }

    #[test]
    fn negative_control_counterfactual_hr_is_exact_one() {
        let spec = test_spec();
        let hr = true_structural_hr(&spec, "negative_control:0", "celecoxib", "non_selective_nsaid")
            .unwrap();
        assert!((hr - 1.0).abs() < 1e-15);

        let gi_hr =
            true_structural_hr(&spec, "gi_bleed", "celecoxib", "non_selective_nsaid").unwrap();
        assert!((gi_hr - (-0.35_f64).exp()).abs() < 1e-12);
    }
}
