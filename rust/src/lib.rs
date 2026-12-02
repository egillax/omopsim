//! Native Rust simulation, oracle, and Parquet engine for `omopsim`.

pub mod biology;
pub mod calendar;
pub mod lens;
pub mod rng;
pub mod spec;
pub mod writer;

#[cfg(feature = "extension-module")]
mod pybindings {
    use std::collections::HashMap;
    use std::path::Path;

    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    use crate::rng::{sample_normals_parallel, StreamDomain};
    use crate::spec::SimulationSpec;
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
        serde_json::to_string(&spec).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyfunction]
    #[pyo3(signature = (spec_json, spec_sha256, out_dir, oracle=true, num_threads=None))]
    fn generate_parquet(
        py: Python<'_>,
        spec_json: &str,
        spec_sha256: &str,
        out_dir: &str,
        oracle: bool,
        num_threads: Option<usize>,
    ) -> PyResult<HashMap<String, u64>> {
        let spec = SimulationSpec::parse_and_validate(spec_json).map_err(PyValueError::new_err)?;
        let out_path = Path::new(out_dir).to_path_buf();
        let spec_json_owned = spec_json.to_string();
        let spec_sha_owned = spec_sha256.to_string();

        let stats = py
            .detach(move || {
                generate_to_parquet(
                    &spec,
                    &spec_json_owned,
                    &spec_sha_owned,
                    &out_path,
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

    #[pymodule]
    fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(native_version, m)?)?;
        m.add_function(wrap_pyfunction!(rng_smoke_sample, m)?)?;
        m.add_function(wrap_pyfunction!(validate_spec_json, m)?)?;
        m.add_function(wrap_pyfunction!(generate_parquet, m)?)?;
        Ok(())
    }
}
