//! Native Rust simulation, oracle, and Parquet engine for `omopsim`.

pub mod biology;
pub mod calendar;
pub mod core_vocab;
pub mod hazards;
pub mod lens;
pub mod oracle;
pub mod oracle_prep;
pub mod ou_labs;
pub mod pipeline;
pub mod presets;
pub mod rng;
pub mod sccs;
pub mod sha256;
pub mod spec;
pub mod vocab_index;
pub mod writer;

#[cfg(feature = "extension-module")]
mod pybindings {
    use std::collections::HashMap;
    use std::path::Path;

    use numpy::{PyArray1, PyReadonlyArray1};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::biology::BG_COND_MAX_COUNT;
    use crate::core_vocab::{
        athena_dir_content_sha256, core_vocab_content_sha256, write_embedded_core_vocab,
    };
    use crate::oracle::{
        evaluate_conditional_hr_batch, evaluate_marginal_effect, evaluate_risk_batch,
        true_structural_hr, OracleCohortView,
    };
    use crate::oracle_prep::{
        normalize_outcome_name, prepare_oracle_cohort_from_parquet, read_oracle_metadata,
    };
    use crate::presets::{
        bio_spec_sha256 as rust_bio_spec_sha256, canonical_json_string, site_preset,
        spec_canonical_json_and_sha256,
    };
    use crate::rng::{sample_normals_parallel, StreamDomain};
    use crate::spec::SimulationSpec;
    use crate::vocab_index::VocabIndex;
    use crate::writer::generate_to_parquet;

    #[pyfunction]
    fn native_version() -> &'static str {
        env!("CARGO_PKG_VERSION")
    }

    #[pyfunction]
    #[pyo3(signature = (seed, n_persons, stream="bio", num_threads=None))]
    fn rng_smoke_sample(
        py: Python<'_>,
        seed: u64,
        n_persons: usize,
        stream: &str,
        num_threads: Option<usize>,
    ) -> PyResult<Vec<f64>> {
        let domain = StreamDomain::from_name(stream).map_err(PyValueError::new_err)?;
        py.detach(|| sample_normals_parallel(seed, n_persons, domain, num_threads))
            .map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn validate_spec_json(spec_json: &str) -> PyResult<String> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        canonical_json_string(&spec).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn canonical_spec_and_sha256(spec_json: &str) -> PyResult<(String, String)> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        spec_canonical_json_and_sha256(&spec).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (spec_json, vocab_dir=None))]
    fn compute_bio_spec_sha256(spec_json: &str, vocab_dir: Option<&str>) -> PyResult<String> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        let vocab =
            VocabIndex::load_optional(vocab_dir.map(Path::new)).map_err(PyValueError::new_err)?;
        let eff_bg =
            vocab.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
        let nc_pool = vocab.resolve_negative_control_pool(&spec);
        rust_bio_spec_sha256(&spec, eff_bg, &nc_pool).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (name, cdm_source_name=None))]
    fn site_preset_json(name: &str, cdm_source_name: Option<&str>) -> PyResult<String> {
        let preset = site_preset(name, cdm_source_name).map_err(PyValueError::new_err)?;
        canonical_json_string(&preset).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn core_vocab_sha256() -> String {
        core_vocab_content_sha256()
    }

    #[pyfunction]
    fn athena_vocab_sha256(vocab_dir: &str) -> PyResult<String> {
        athena_dir_content_sha256(Path::new(vocab_dir)).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (cdm_dir, is_v55=false))]
    fn write_core_vocab_parquet(cdm_dir: &str, is_v55: bool) -> PyResult<()> {
        write_embedded_core_vocab(Path::new(cdm_dir), is_v55).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    #[pyo3(signature = (spec_json, spec_sha256, out_dir, vocab_dir=None, oracle=true, num_threads=None))]
    fn generate_parquet(
        py: Python<'_>,
        spec_json: &str,
        spec_sha256: &str,
        out_dir: &str,
        vocab_dir: Option<&str>,
        oracle: bool,
        num_threads: Option<usize>,
    ) -> PyResult<HashMap<String, u64>> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        if spec.vocab.tier == "athena" && vocab_dir.is_none() {
            return Err(PyValueError::new_err(
                "vocab.tier 'athena' requires an explicit compiled vocab_dir path",
            ));
        }
        let out_path = Path::new(out_dir).to_path_buf();
        let vocab_path = vocab_dir.map(|s| Path::new(s).to_path_buf());
        let spec_json_owned = spec_json.to_string();
        let spec_sha_owned = spec_sha256.to_string();

        let stats = py
            .detach(move || {
                generate_to_parquet(
                    &spec,
                    &spec_json_owned,
                    &spec_sha_owned,
                    &out_path,
                    vocab_path.as_deref(),
                    oracle,
                    num_threads,
                )
            })
            .map_err(PyValueError::new_err)?;

        let mut map = HashMap::with_capacity(13);
        map.insert("person".to_string(), stats.persons);
        map.insert("observation_period".to_string(), stats.observation_periods);
        map.insert("visit_occurrence".to_string(), stats.visits);
        map.insert("visit_detail".to_string(), stats.visit_details);
        map.insert("condition_occurrence".to_string(), stats.conditions);
        map.insert("condition_era".to_string(), stats.condition_eras);
        map.insert("drug_exposure".to_string(), stats.drugs);
        map.insert("drug_era".to_string(), stats.drug_eras);
        map.insert("measurement".to_string(), stats.measurements);
        map.insert("observation".to_string(), stats.observations);
        map.insert("procedure_occurrence".to_string(), stats.procedures);
        map.insert("death".to_string(), stats.deaths);
        map.insert("payer_plan_period".to_string(), stats.payer_plan_periods);
        Ok(map)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyfunction]
    #[pyo3(signature = (
        spec_json,
        outcome,
        horizon_days,
        intervention,
        person_ids,
        birth_days,
        index_days,
        u1,
        u2,
        u3,
        u4,
        u5,
        u_unobs,
        deprivation,
        care_seeking,
        adherence_pdc,
        provider_iv_nsaid,
        provider_iv_anticoag,
        state_flags,
        nsaid_arm,
        anticoag_arm,
        last_gi_days,
        last_ami_days,
        last_stroke_days,
        last_sepsis_days,
        last_covid_days,
        last_flu_days,
        last_pneum_days,
        prior_counts,
        hawkes_trigger_sum,
        peer_intervention=None
    ))]
    fn oracle_evaluate_risk<'py>(
        py: Python<'py>,
        spec_json: &str,
        outcome: &str,
        horizon_days: f64,
        intervention: &str,
        person_ids: PyReadonlyArray1<'py, i64>,
        birth_days: PyReadonlyArray1<'py, i32>,
        index_days: PyReadonlyArray1<'py, i32>,
        u1: PyReadonlyArray1<'py, f64>,
        u2: PyReadonlyArray1<'py, f64>,
        u3: PyReadonlyArray1<'py, f64>,
        u4: PyReadonlyArray1<'py, f64>,
        u5: PyReadonlyArray1<'py, f64>,
        u_unobs: PyReadonlyArray1<'py, f64>,
        deprivation: PyReadonlyArray1<'py, f64>,
        care_seeking: PyReadonlyArray1<'py, f64>,
        adherence_pdc: PyReadonlyArray1<'py, f64>,
        provider_iv_nsaid: PyReadonlyArray1<'py, f64>,
        provider_iv_anticoag: PyReadonlyArray1<'py, f64>,
        state_flags: PyReadonlyArray1<'py, u32>,
        nsaid_arm: PyReadonlyArray1<'py, i32>,
        anticoag_arm: PyReadonlyArray1<'py, i32>,
        last_gi_days: PyReadonlyArray1<'py, i32>,
        last_ami_days: PyReadonlyArray1<'py, i32>,
        last_stroke_days: PyReadonlyArray1<'py, i32>,
        last_sepsis_days: PyReadonlyArray1<'py, i32>,
        last_covid_days: PyReadonlyArray1<'py, i32>,
        last_flu_days: PyReadonlyArray1<'py, i32>,
        last_pneum_days: PyReadonlyArray1<'py, i32>,
        prior_counts: PyReadonlyArray1<'py, u32>,
        hawkes_trigger_sum: PyReadonlyArray1<'py, f64>,
        peer_intervention: Option<&str>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        if matches!(
            outcome.trim().to_ascii_lowercase().as_str(),
            "nausea" | "31967"
        ) {
            return Err(PyValueError::new_err(
                "legacy oracle_evaluate_risk does not accept depression/antidepressant arrays \
                 required for 'nausea'; use oracle_evaluate_from_parquet instead",
            ));
        }
        if spec.dgp_version >= 3
            || spec.clinical.nonlinear_hazards.enabled
            || spec.clinical.causal_scenario.enabled
            || !spec.clinical.custom_tcos.is_empty()
            || spec.clinical.chronic_recognition_lag_days > 0.0
            || (spec.clinical.drug_utilization.enabled
                && spec.clinical.drug_utilization.warfarin_to_doac_switch_prob > 0.0)
            || (spec.clinical.sccs.enabled
                && spec.clinical.sccs.post_event_mortality_log_hr.abs() > 1e-12)
        {
            return Err(PyValueError::new_err(
                "legacy oracle_evaluate_risk does not accept dgp_version>=3 or M4b/M4a extended \
                 arrays (nonlinear_hazards, causal_scenario, custom_tcos, \
                 chronic_recognition_lag_days, warfarin_to_doac_switch_prob, or SCCS mortality \
                 coupling); use oracle_evaluate_from_parquet instead",
            ));
        }
        let view = OracleCohortView {
            person_ids: person_ids.as_slice()?,
            birth_days: birth_days.as_slice()?,
            index_days: index_days.as_slice()?,
            u1: u1.as_slice()?,
            u2: u2.as_slice()?,
            u3: u3.as_slice()?,
            u4: u4.as_slice()?,
            u5: u5.as_slice()?,
            u_unobs: u_unobs.as_slice()?,
            u_unobs_2: None,
            u_unobs_3: None,
            u_unobs_4: None,
            deprivation: deprivation.as_slice()?,
            care_seeking: care_seeking.as_slice()?,
            adherence_pdc: adherence_pdc.as_slice()?,
            provider_iv_nsaid: provider_iv_nsaid.as_slice()?,
            provider_iv_anticoag: provider_iv_anticoag.as_slice()?,
            state_flags: state_flags.as_slice()?,
            nsaid_arm: nsaid_arm.as_slice()?,
            anticoag_arm: anticoag_arm.as_slice()?,
            last_gi_days: last_gi_days.as_slice()?,
            last_ami_days: last_ami_days.as_slice()?,
            last_stroke_days: last_stroke_days.as_slice()?,
            last_sepsis_days: last_sepsis_days.as_slice()?,
            last_covid_days: last_covid_days.as_slice()?,
            last_flu_days: last_flu_days.as_slice()?,
            last_pneum_days: last_pneum_days.as_slice()?,
            prior_counts: prior_counts.as_slice()?,
            hawkes_trigger_sum: hawkes_trigger_sum.as_slice()?,
            htn_onset_days: None,
            t2dm_onset_days: None,
            ckd_onset_days: None,
            afib_onset_days: None,
            oa_onset_days: None,
            htn_rec_days: None,
            t2dm_rec_days: None,
            afib_rec_days: None,
            oa_rec_days: None,
            dep_onset_days: None,
            dep_rec_days: None,
            last_sccs_ev_days: None,
            sccs_recent_ev_days: None,
            sccs_recent_exp_days: None,
            bp_drug_start_days: None,
            met_start_days: None,
            dm2_start_days: None,
            nsaid_start_days: None,
            anticoag_start_days: None,
            custom_tco_arm: None,
            custom_tco_start_days: None,
        };
        let res = py
            .detach(|| {
                evaluate_risk_batch(
                    &spec,
                    &view,
                    outcome,
                    horizon_days,
                    intervention,
                    peer_intervention,
                )
            })
            .map_err(PyValueError::new_err)?;

        Ok((
            PyArray1::from_vec(py, res.true_risk),
            PyArray1::from_vec(py, res.true_risk_se),
            PyArray1::from_vec(py, res.true_survival),
            PyArray1::from_vec(py, res.true_competing_death_risk),
            PyArray1::from_vec(py, res.true_annual_hazard),
        ))
    }

    #[pyfunction]
    fn oracle_structural_hr(
        spec_json: &str,
        outcome: &str,
        treat_1: &str,
        treat_0: &str,
    ) -> PyResult<f64> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        true_structural_hr(&spec, outcome, treat_1, treat_0).map_err(PyValueError::new_err)
    }

    #[pyfunction]
    fn oracle_structural_hr_from_parquet(
        oracle_dir: &str,
        outcome: &str,
        treat_1: &str,
        treat_0: &str,
    ) -> PyResult<f64> {
        let meta = read_oracle_metadata(Path::new(oracle_dir)).map_err(PyValueError::new_err)?;
        let (norm_outcome, _, _) = normalize_outcome_name(outcome, &meta);
        true_structural_hr(&meta.spec, &norm_outcome, treat_1, treat_0)
            .map_err(PyValueError::new_err)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyfunction]
    #[pyo3(signature = (
        oracle_dir,
        outcome,
        horizon_days,
        intervention,
        person_ids,
        index_days,
        peer_intervention=None
    ))]
    fn oracle_evaluate_from_parquet<'py>(
        py: Python<'py>,
        oracle_dir: &str,
        outcome: &str,
        horizon_days: f64,
        intervention: &str,
        person_ids: PyReadonlyArray1<'py, i64>,
        index_days: PyReadonlyArray1<'py, i32>,
        peer_intervention: Option<&str>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
        Bound<'py, PyArray1<f64>>,
    )> {
        let pids = person_ids.as_slice()?.to_vec();
        let idxs = index_days.as_slice()?.to_vec();
        let dir_owned = oracle_dir.to_string();
        let outcome_owned = outcome.to_string();
        let interv_owned = intervention.to_string();
        let peer_owned = peer_intervention.map(str::to_string);

        let res = py
            .detach(move || {
                let (meta, norm_outcome, cohort) = prepare_oracle_cohort_from_parquet(
                    Path::new(&dir_owned),
                    &pids,
                    &idxs,
                    &outcome_owned,
                )?;
                let view = cohort.as_view();
                evaluate_risk_batch(
                    &meta.spec,
                    &view,
                    &norm_outcome,
                    horizon_days,
                    &interv_owned,
                    peer_owned.as_deref(),
                )
            })
            .map_err(PyValueError::new_err)?;

        Ok((
            PyArray1::from_vec(py, res.true_risk),
            PyArray1::from_vec(py, res.true_risk_se),
            PyArray1::from_vec(py, res.true_survival),
            PyArray1::from_vec(py, res.true_competing_death_risk),
            PyArray1::from_vec(py, res.true_annual_hazard),
        ))
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    #[pyfunction]
    #[pyo3(signature = (
        oracle_dir,
        outcome,
        treat_1,
        treat_0,
        at_days,
        person_ids,
        index_days
    ))]
    fn oracle_conditional_hr_from_parquet<'py>(
        py: Python<'py>,
        oracle_dir: &str,
        outcome: &str,
        treat_1: &str,
        treat_0: &str,
        at_days: f64,
        person_ids: PyReadonlyArray1<'py, i64>,
        index_days: PyReadonlyArray1<'py, i32>,
    ) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
        let pids = person_ids.as_slice()?.to_vec();
        let idxs = index_days.as_slice()?.to_vec();
        let dir_owned = oracle_dir.to_string();
        let outcome_owned = outcome.to_string();
        let t1_owned = treat_1.to_string();
        let t0_owned = treat_0.to_string();

        let res = py
            .detach(move || {
                let (meta, norm_outcome, cohort) = prepare_oracle_cohort_from_parquet(
                    Path::new(&dir_owned),
                    &pids,
                    &idxs,
                    &outcome_owned,
                )?;
                let view = cohort.as_view();
                evaluate_conditional_hr_batch(
                    &meta.spec,
                    &view,
                    &norm_outcome,
                    &t1_owned,
                    &t0_owned,
                    at_days,
                )
            })
            .map_err(PyValueError::new_err)?;

        Ok((
            PyArray1::from_vec(py, res.conditional_hr),
            PyArray1::from_vec(py, res.conditional_log_hr),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    #[pyfunction]
    #[pyo3(signature = (
        oracle_dir,
        outcome,
        treat_1,
        treat_0,
        horizon_days,
        person_ids,
        index_days
    ))]
    fn oracle_marginal_effect_from_parquet(
        py: Python<'_>,
        oracle_dir: &str,
        outcome: &str,
        treat_1: &str,
        treat_0: &str,
        horizon_days: f64,
        person_ids: PyReadonlyArray1<'_, i64>,
        index_days: PyReadonlyArray1<'_, i32>,
    ) -> PyResult<HashMap<String, f64>> {
        let pids = person_ids.as_slice()?.to_vec();
        let idxs = index_days.as_slice()?.to_vec();
        let dir_owned = oracle_dir.to_string();
        let outcome_owned = outcome.to_string();
        let t1_owned = treat_1.to_string();
        let t0_owned = treat_0.to_string();

        let m = py
            .detach(move || {
                let (meta, norm_outcome, cohort) = prepare_oracle_cohort_from_parquet(
                    Path::new(&dir_owned),
                    &pids,
                    &idxs,
                    &outcome_owned,
                )?;
                let view = cohort.as_view();
                evaluate_marginal_effect(
                    &meta.spec,
                    &view,
                    &norm_outcome,
                    &t1_owned,
                    &t0_owned,
                    horizon_days,
                )
            })
            .map_err(PyValueError::new_err)?;

        let mut out = HashMap::with_capacity(12);
        out.insert("n_alive_at_index".to_string(), m.n_alive_at_index as f64);
        out.insert("horizon_days".to_string(), m.horizon_days);
        out.insert("mean_risk_treated".to_string(), m.mean_risk_treated);
        out.insert("mean_risk_comparator".to_string(), m.mean_risk_comparator);
        out.insert("marginal_rd".to_string(), m.marginal_rd);
        out.insert("marginal_rr".to_string(), m.marginal_rr);
        out.insert("marginal_log_rr".to_string(), m.marginal_log_rr);
        out.insert("rmst_treated".to_string(), m.rmst_treated);
        out.insert("rmst_comparator".to_string(), m.rmst_comparator);
        out.insert("rmst_diff".to_string(), m.rmst_diff);
        out.insert(
            "pseudo_true_marginal_cox_hr".to_string(),
            m.pseudo_true_marginal_cox_hr,
        );
        out.insert(
            "pseudo_true_marginal_log_hr".to_string(),
            m.pseudo_true_marginal_log_hr,
        );
        Ok(out)
    }

    #[pymodule]
    fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(native_version, m)?)?;
        m.add_function(wrap_pyfunction!(rng_smoke_sample, m)?)?;
        m.add_function(wrap_pyfunction!(validate_spec_json, m)?)?;
        m.add_function(wrap_pyfunction!(canonical_spec_and_sha256, m)?)?;
        m.add_function(wrap_pyfunction!(compute_bio_spec_sha256, m)?)?;
        m.add_function(wrap_pyfunction!(site_preset_json, m)?)?;
        m.add_function(wrap_pyfunction!(core_vocab_sha256, m)?)?;
        m.add_function(wrap_pyfunction!(athena_vocab_sha256, m)?)?;
        m.add_function(wrap_pyfunction!(write_core_vocab_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(generate_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_evaluate_risk, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_structural_hr, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_structural_hr_from_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_evaluate_from_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_conditional_hr_from_parquet, m)?)?;
        m.add_function(wrap_pyfunction!(oracle_marginal_effect_from_parquet, m)?)?;
        Ok(())
    }
}
