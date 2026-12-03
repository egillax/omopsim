//! Native Rust Parquet landmark-state builder for `OracleHandle` and standalone `omopsim-cli`.
//!
//! Reads `oracle/oracle_metadata.parquet`, `oracle_person.parquet`, `oracle_disease_onset.parquet`,
//! and `oracle_treatment.parquet` directly without DuckDB, guaranteeing row-for-row parity between
//! Python `OracleHandle`, standalone `omopsim-cli oracle`, and zero-Python R `omopsimEvaluateOracleRisk()`.

use std::fs::File;
use std::path::Path;

use arrow_array::{Array, Date32Array, Float64Array, Int32Array, Int64Array, StringArray};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use rustc_hash::FxHashMap;

use crate::biology::{
    COND_AFIB, COND_AMI, COND_CAD, COND_CHF, COND_CKD, COND_COPD, COND_COVID19, COND_DEMENTIA,
    COND_DEPRESSION, COND_GIBLEED, COND_HTN, COND_HYPERLIPID, COND_INFLUENZA, COND_MALIGNANCY,
    COND_NAUSEA, COND_OA, COND_PEPTIC_ULCER, COND_PNEUMONIA, COND_SEPSIS, COND_STROKE, COND_T2DM,
    DRUG_AMLODIPINE, DRUG_APIXABAN, DRUG_ATORVASTATIN, DRUG_CELECOXIB, DRUG_CITALOPRAM,
    DRUG_DICLOFENAC, DRUG_EMPAGLIFLOZIN, DRUG_FLUOXETINE, DRUG_GLIPIZIDE, DRUG_HCTZ,
    DRUG_IBUPROFEN, DRUG_LISINOPRIL, DRUG_LOSARTAN, DRUG_METFORMIN, DRUG_NAPROXEN,
    DRUG_OMEPRAZOLE, DRUG_RIVAROXABAN, DRUG_SEMAGLUTIDE, DRUG_SERTRALINE, DRUG_SITAGLIPTIN,
    DRUG_VENLAFAXINE, DRUG_WARFARIN, GENDER_FEMALE, NEGATIVE_CONTROL_CONDITIONS,
};
use crate::oracle::{
    OracleCohortView, FLAG_ACTIVE_AD, FLAG_DEAD_AT_INDEX, FLAG_EVER_AD, FLAG_EVER_NSAID,
    FLAG_FEMALE, FLAG_HAS_AFIB, FLAG_HAS_AMI, FLAG_HAS_CAD, FLAG_HAS_CHF, FLAG_HAS_CKD,
    FLAG_HAS_COPD, FLAG_HAS_DEMENTIA, FLAG_HAS_DEPRESSION, FLAG_HAS_HTN, FLAG_HAS_LIPID,
    FLAG_HAS_MALIG, FLAG_HAS_NAUSEA, FLAG_HAS_OA, FLAG_HAS_PRIOR_TARGET_NC, FLAG_HAS_STROKE,
    FLAG_HAS_T2DM, FLAG_HAS_ULCER, FLAG_ON_PPI, NO_DAY,
};
use crate::spec::SimulationSpec;

/// Owned SoA cohort feature arrays built directly from `oracle/*.parquet`.
#[derive(Clone, Debug)]
pub struct OwnedOracleCohort {
    pub person_ids: Vec<i64>,
    pub birth_days: Vec<i32>,
    pub index_days: Vec<i32>,
    pub u1: Vec<f64>,
    pub u2: Vec<f64>,
    pub u3: Vec<f64>,
    pub u4: Vec<f64>,
    pub u5: Vec<f64>,
    pub u_unobs: Vec<f64>,
    pub u_unobs_2: Vec<f64>,
    pub u_unobs_3: Vec<f64>,
    pub u_unobs_4: Vec<f64>,
    pub deprivation: Vec<f64>,
    pub care_seeking: Vec<f64>,
    pub adherence_pdc: Vec<f64>,
    pub provider_iv_nsaid: Vec<f64>,
    pub provider_iv_anticoag: Vec<f64>,
    pub state_flags: Vec<u32>,
    pub nsaid_arm: Vec<i32>,
    pub anticoag_arm: Vec<i32>,
    pub last_gi_days: Vec<i32>,
    pub last_ami_days: Vec<i32>,
    pub last_stroke_days: Vec<i32>,
    pub last_sepsis_days: Vec<i32>,
    pub last_covid_days: Vec<i32>,
    pub last_flu_days: Vec<i32>,
    pub last_pneum_days: Vec<i32>,
    pub prior_counts: Vec<u32>,
    pub hawkes_trigger_sum: Vec<f64>,
    // M4b extended adapted-OU / non-PH / custom-TCO / recognition-lag / SCCS state strictly <= t0
    pub htn_onset_days: Vec<i32>,
    pub t2dm_onset_days: Vec<i32>,
    pub ckd_onset_days: Vec<i32>,
    pub afib_onset_days: Vec<i32>,
    pub oa_onset_days: Vec<i32>,
    pub htn_rec_days: Vec<i32>,
    pub t2dm_rec_days: Vec<i32>,
    pub afib_rec_days: Vec<i32>,
    pub oa_rec_days: Vec<i32>,
    pub dep_onset_days: Vec<i32>,
    pub dep_rec_days: Vec<i32>,
    pub last_sccs_ev_days: Vec<i32>,
    pub sccs_recent_ev_days: Vec<Vec<i32>>,
    pub sccs_recent_exp_days: Vec<Vec<i32>>,
    pub bp_drug_start_days: Vec<i32>,
    pub met_start_days: Vec<i32>,
    pub dm2_start_days: Vec<i32>,
    pub nsaid_start_days: Vec<i32>,
    pub anticoag_start_days: Vec<i32>,
    pub custom_tco_arm: Vec<i32>,
    pub custom_tco_start_days: Vec<i32>,
}

impl OwnedOracleCohort {
    pub fn as_view(&self) -> OracleCohortView<'_> {
        OracleCohortView {
            person_ids: &self.person_ids,
            birth_days: &self.birth_days,
            index_days: &self.index_days,
            u1: &self.u1,
            u2: &self.u2,
            u3: &self.u3,
            u4: &self.u4,
            u5: &self.u5,
            u_unobs: &self.u_unobs,
            u_unobs_2: Some(&self.u_unobs_2),
            u_unobs_3: Some(&self.u_unobs_3),
            u_unobs_4: Some(&self.u_unobs_4),
            deprivation: &self.deprivation,
            care_seeking: &self.care_seeking,
            adherence_pdc: &self.adherence_pdc,
            provider_iv_nsaid: &self.provider_iv_nsaid,
            provider_iv_anticoag: &self.provider_iv_anticoag,
            state_flags: &self.state_flags,
            nsaid_arm: &self.nsaid_arm,
            anticoag_arm: &self.anticoag_arm,
            last_gi_days: &self.last_gi_days,
            last_ami_days: &self.last_ami_days,
            last_stroke_days: &self.last_stroke_days,
            last_sepsis_days: &self.last_sepsis_days,
            last_covid_days: &self.last_covid_days,
            last_flu_days: &self.last_flu_days,
            last_pneum_days: &self.last_pneum_days,
            prior_counts: &self.prior_counts,
            hawkes_trigger_sum: &self.hawkes_trigger_sum,
            htn_onset_days: Some(&self.htn_onset_days),
            t2dm_onset_days: Some(&self.t2dm_onset_days),
            ckd_onset_days: Some(&self.ckd_onset_days),
            afib_onset_days: Some(&self.afib_onset_days),
            oa_onset_days: Some(&self.oa_onset_days),
            htn_rec_days: Some(&self.htn_rec_days),
            t2dm_rec_days: Some(&self.t2dm_rec_days),
            afib_rec_days: Some(&self.afib_rec_days),
            oa_rec_days: Some(&self.oa_rec_days),
            dep_onset_days: Some(&self.dep_onset_days),
            dep_rec_days: Some(&self.dep_rec_days),
            last_sccs_ev_days: Some(&self.last_sccs_ev_days),
            sccs_recent_ev_days: Some(&self.sccs_recent_ev_days),
            sccs_recent_exp_days: Some(&self.sccs_recent_exp_days),
            bp_drug_start_days: Some(&self.bp_drug_start_days),
            met_start_days: Some(&self.met_start_days),
            dm2_start_days: Some(&self.dm2_start_days),
            nsaid_start_days: Some(&self.nsaid_start_days),
            anticoag_start_days: Some(&self.anticoag_start_days),
            custom_tco_arm: Some(&self.custom_tco_arm),
            custom_tco_start_days: Some(&self.custom_tco_start_days),
        }
    }
}

/// Metadata parsed directly from `oracle/oracle_metadata.parquet`.
pub struct OracleParquetMeta {
    pub spec_json: String,
    pub spec: SimulationSpec,
    pub nc_concepts: Vec<i32>,
}

/// Read `oracle_metadata.parquet` directly via Rust Arrow/Parquet.
pub fn read_oracle_metadata(oracle_dir: &Path) -> Result<OracleParquetMeta, String> {
    let path = oracle_dir.join("oracle_metadata.parquet");
    let file = File::open(&path)
        .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
    let mut reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?
        .build()
        .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

    let batch = reader
        .next()
        .transpose()
        .map_err(|e| format!("parquet read error in {}: {e}", path.display()))?
        .ok_or_else(|| format!("{} is empty", path.display()))?;
    if batch.num_rows() == 0 {
        return Err(format!("{} has 0 rows", path.display()));
    }
    let spec_col = batch
        .column_by_name("spec_json")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        .ok_or("missing Utf8 column spec_json in oracle_metadata.parquet")?;
    let spec_json = spec_col.value(0).to_string();
    let mut spec = SimulationSpec::parse_and_validate(&spec_json)?;
    // Preserve legacy v0.1 metadata parity: pre-v0.2 oracle_metadata.parquet files lack both the
    // `dgp_version` column and the `"dgp_version"` key inside `spec_json` -> treat as v1.
    if batch.column_by_name("dgp_version").is_none()
        && serde_json::from_str::<serde_json::Value>(&spec_json)
            .ok()
            .and_then(|v| v.as_object().map(|m| !m.contains_key("dgp_version")))
            .unwrap_or(false)
    {
        spec.dgp_version = 1;
    }

    let nc_concepts: Vec<i32> = if let Some(nc_col) = batch
        .column_by_name("negative_control_concepts_json")
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
    {
        if nc_col.is_null(0) {
            NEGATIVE_CONTROL_CONDITIONS.to_vec()
        } else {
            serde_json::from_str::<Vec<i32>>(nc_col.value(0))
                .map_err(|e| format!("invalid negative_control_concepts_json: {e}"))?
        }
    } else {
        NEGATIVE_CONTROL_CONDITIONS.to_vec()
    };

    Ok(OracleParquetMeta {
        spec_json,
        spec,
        nc_concepts,
    })
}

/// Normalize a user outcome name/concept_id string against dynamic NC concepts & custom TCOs.
pub fn normalize_outcome_name(outcome: &str, meta: &OracleParquetMeta) -> (String, Option<i32>, Option<usize>) {
    let trimmed = outcome.trim();
    let low = trimmed.to_ascii_lowercase();
    if let Some(rest) = low.strip_prefix("custom_tco:") {
        if let Some(idx) = meta.spec.clinical.custom_tcos.iter().position(|t| t.name == rest) {
            let cid = meta.spec.clinical.custom_tcos[idx].outcome_concept_id;
            return (format!("custom_tco:{rest}"), Some(cid), Some(idx));
        }
    }
    if let Some(rest) = low.strip_prefix("negative_control:") {
        if let Ok(idx) = rest.parse::<usize>() {
            let cid = meta.nc_concepts.get(idx).copied();
            return (format!("negative_control:{idx}"), cid, None);
        }
    }
    if let Ok(cid) = low.parse::<i32>() {
        if !matches!(
            cid,
            COND_GIBLEED
                | COND_STROKE
                | COND_AMI
                | COND_CHF
                | COND_CKD
                | COND_DEMENTIA
                | COND_SEPSIS
                | COND_NAUSEA
        ) {
            // Check custom_tcos BEFORE nc_concepts (matching `OracleOutcome::parse_with_spec`)
            if let Some(idx) = meta
                .spec
                .clinical
                .custom_tcos
                .iter()
                .position(|t| t.outcome_concept_id == cid)
            {
                let name = &meta.spec.clinical.custom_tcos[idx].name;
                return (format!("custom_tco:{name}"), Some(cid), Some(idx));
            }
            if let Some(idx) = meta.nc_concepts.iter().position(|&c| c == cid) {
                return (format!("negative_control:{idx}"), Some(cid), None);
            }
        }
    }
    (trimmed.to_string(), None, None)
}

/// Build an `OwnedOracleCohort` strictly from history `<= index_days[i]` directly from Parquet.
pub fn prepare_oracle_cohort_from_parquet(
    oracle_dir: &Path,
    person_ids: &[i64],
    index_days: &[i32],
    outcome: &str,
) -> Result<(OracleParquetMeta, String, OwnedOracleCohort), String> {
    if person_ids.len() != index_days.len() {
        return Err(format!(
            "person_ids ({}) and index_days ({}) length mismatch",
            person_ids.len(),
            index_days.len()
        ));
    }
    let meta = read_oracle_metadata(oracle_dir)?;
    let (norm_outcome, target_prior_cid, custom_tco_idx) = normalize_outcome_name(outcome, &meta);
    let n = person_ids.len();

    let mut cohort = OwnedOracleCohort {
        person_ids: person_ids.to_vec(),
        birth_days: vec![0; n],
        index_days: index_days.to_vec(),
        u1: vec![0.0; n],
        u2: vec![0.0; n],
        u3: vec![0.0; n],
        u4: vec![0.0; n],
        u5: vec![0.0; n],
        u_unobs: vec![0.0; n],
        u_unobs_2: vec![0.0; n],
        u_unobs_3: vec![0.0; n],
        u_unobs_4: vec![0.0; n],
        deprivation: vec![0.0; n],
        care_seeking: vec![0.0; n],
        adherence_pdc: vec![0.0; n],
        provider_iv_nsaid: vec![0.0; n],
        provider_iv_anticoag: vec![0.0; n],
        state_flags: vec![0; n],
        nsaid_arm: vec![0; n],
        anticoag_arm: vec![0; n],
        last_gi_days: vec![NO_DAY; n],
        last_ami_days: vec![NO_DAY; n],
        last_stroke_days: vec![NO_DAY; n],
        last_sepsis_days: vec![NO_DAY; n],
        last_covid_days: vec![NO_DAY; n],
        last_flu_days: vec![NO_DAY; n],
        last_pneum_days: vec![NO_DAY; n],
        prior_counts: vec![0; n],
        hawkes_trigger_sum: vec![0.0; n],
        htn_onset_days: vec![NO_DAY; n],
        t2dm_onset_days: vec![NO_DAY; n],
        ckd_onset_days: vec![NO_DAY; n],
        afib_onset_days: vec![NO_DAY; n],
        oa_onset_days: vec![NO_DAY; n],
        htn_rec_days: vec![NO_DAY; n],
        t2dm_rec_days: vec![NO_DAY; n],
        afib_rec_days: vec![NO_DAY; n],
        oa_rec_days: vec![NO_DAY; n],
        dep_onset_days: vec![NO_DAY; n],
        dep_rec_days: vec![NO_DAY; n],
        last_sccs_ev_days: vec![NO_DAY; n],
        sccs_recent_ev_days: vec![Vec::new(); n],
        sccs_recent_exp_days: vec![Vec::new(); n],
        bp_drug_start_days: vec![NO_DAY; n],
        met_start_days: vec![NO_DAY; n],
        dm2_start_days: vec![NO_DAY; n],
        nsaid_start_days: vec![NO_DAY; n],
        anticoag_start_days: vec![NO_DAY; n],
        custom_tco_arm: vec![0; n],
        custom_tco_start_days: vec![NO_DAY; n],
    };

    if n == 0 {
        return Ok((meta, norm_outcome, cohort));
    }

    let mut pid_to_rows: FxHashMap<i64, Vec<usize>> = FxHashMap::default();
    pid_to_rows.reserve(n);
    for (row_idx, &pid) in person_ids.iter().enumerate() {
        pid_to_rows.entry(pid).or_default().push(row_idx);
    }

    // 1. Scan `oracle_person.parquet`
    let mut found = vec![false; n];
    {
        let path = oracle_dir.join("oracle_person.parquet");
        let file = File::open(&path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("oracle_person read error: {e}"))?;
            let col_pid = batch
                .column_by_name("person_id")
                .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                .ok_or("missing person_id in oracle_person.parquet")?;
            let col_gen = batch
                .column_by_name("gender_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing gender_concept_id in oracle_person.parquet")?;
            let col_bd = batch
                .column_by_name("true_birth_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>())
                .ok_or("missing true_birth_date in oracle_person.parquet")?;
            let col_dd = batch
                .column_by_name("true_death_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>())
                .ok_or("missing true_death_date in oracle_person.parquet")?;
            let col_u1 = batch
                .column_by_name("u1")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u1")?;
            let col_u2 = batch
                .column_by_name("u2")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u2")?;
            let col_u3 = batch
                .column_by_name("u3")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u3")?;
            let col_u4 = batch
                .column_by_name("u4")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u4")?;
            let col_u5 = batch
                .column_by_name("u5")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u5")?;
            let col_uu = batch
                .column_by_name("u_unobs")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing u_unobs")?;
            let col_uu2 = batch
                .column_by_name("u_unobs_2")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>());
            let col_uu3 = batch
                .column_by_name("u_unobs_3")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>());
            let col_uu4 = batch
                .column_by_name("u_unobs_4")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>());
            let col_dep = batch
                .column_by_name("deprivation")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing deprivation")?;
            let col_cs = batch
                .column_by_name("care_seeking")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing care_seeking")?;
            let col_pdc = batch
                .column_by_name("adherence_pdc")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing adherence_pdc")?;
            let col_iv = batch
                .column_by_name("provider_iv")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing provider_iv")?;
            let col_iv_ac = batch
                .column_by_name("provider_iv_anticoag")
                .and_then(|c| c.as_any().downcast_ref::<Float64Array>())
                .ok_or("missing provider_iv_anticoag")?;

            for i in 0..batch.num_rows() {
                let pid = col_pid.value(i);
                let Some(rows) = pid_to_rows.get(&pid) else {
                    continue;
                };
                let is_female = col_gen.value(i) == GENDER_FEMALE;
                let bd = col_bd.value(i);
                let dd = if col_dd.is_null(i) {
                    None
                } else {
                    Some(col_dd.value(i))
                };
                for &r in rows {
                    found[r] = true;
                    cohort.birth_days[r] = bd;
                    cohort.u1[r] = col_u1.value(i);
                    cohort.u2[r] = col_u2.value(i);
                    cohort.u3[r] = col_u3.value(i);
                    cohort.u4[r] = col_u4.value(i);
                    cohort.u5[r] = col_u5.value(i);
                    cohort.u_unobs[r] = col_uu.value(i);
                    if let Some(c) = col_uu2 {
                        cohort.u_unobs_2[r] = c.value(i);
                    }
                    if let Some(c) = col_uu3 {
                        cohort.u_unobs_3[r] = c.value(i);
                    }
                    if let Some(c) = col_uu4 {
                        cohort.u_unobs_4[r] = c.value(i);
                    }
                    cohort.deprivation[r] = col_dep.value(i);
                    cohort.care_seeking[r] = col_cs.value(i);
                    cohort.adherence_pdc[r] = col_pdc.value(i);
                    cohort.provider_iv_nsaid[r] = col_iv.value(i);
                    cohort.provider_iv_anticoag[r] = col_iv_ac.value(i);
                    if is_female {
                        cohort.state_flags[r] |= FLAG_FEMALE;
                    }
                    if let Some(d) = dd {
                        if d <= cohort.index_days[r] {
                            cohort.state_flags[r] |= FLAG_DEAD_AT_INDEX;
                        }
                    }
                }
            }
        }
    }
    let missing = found.iter().filter(|&&f| !f).count();
    if missing > 0 {
        return Err(format!(
            "{missing} cohort person_id(s) were not found in oracle_person.parquet"
        ));
    }

    let sccs_cfg = &meta.spec.clinical.sccs;
    let sccs_mort_days = if sccs_cfg.enabled
        && sccs_cfg.post_event_mortality_log_hr.abs() > 1e-12
        && sccs_cfg.post_event_mortality_days > 0
    {
        sccs_cfg.post_event_mortality_days
    } else {
        0
    };
    let sccs_exp_lookback = if sccs_mort_days > 0 {
        let exp_dur = sccs_cfg.exposure_duration_days.max(1);
        let exp_cooldown = (exp_dur + sccs_cfg.exposure_min_gap_days.max(0)).max(1);
        sccs_cfg.risk_window_end_days.max(exp_cooldown)
    } else {
        0
    };

    // 2. Scan `oracle_disease_onset.parquet` strictly for `true_onset_date <= index_day`
    let custom_tco_pw: Option<String> =
        custom_tco_idx.map(|idx| format!("custom_tco:{}", meta.spec.clinical.custom_tcos[idx].name));
    let mut cnt_gi = vec![0_u32; n];
    let mut cnt_flu = vec![0_u32; n];
    let mut cnt_covid = vec![0_u32; n];
    let mut cnt_pneum = vec![0_u32; n];
    {
        let path = oracle_dir.join("oracle_disease_onset.parquet");
        let file = File::open(&path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("oracle_disease_onset read error: {e}"))?;
            let col_pid = batch
                .column_by_name("person_id")
                .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                .ok_or("missing person_id in oracle_disease_onset")?;
            let col_pw = batch
                .column_by_name("pathway")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>());
            let col_cid = batch
                .column_by_name("condition_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing condition_concept_id in oracle_disease_onset")?;
            let col_td = batch
                .column_by_name("true_onset_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>())
                .ok_or("missing true_onset_date in oracle_disease_onset")?;
            let col_rd = batch
                .column_by_name("recognition_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>());

            for i in 0..batch.num_rows() {
                let pid = col_pid.value(i);
                let Some(rows) = pid_to_rows.get(&pid) else {
                    continue;
                };
                let pw = col_pw
                    .filter(|c| !c.is_null(i))
                    .map_or("", |c| c.value(i));
                let cid = col_cid.value(i);
                let td = col_td.value(i);
                let rd = col_rd
                    .filter(|c| !c.is_null(i))
                    .map_or(td, |c| c.value(i));
                for &r in rows {
                    let t0 = cohort.index_days[r];
                    if td > t0 {
                        continue;
                    }
                    if pw == "sccs" {
                        if cohort.last_sccs_ev_days[r] == NO_DAY
                            || td > cohort.last_sccs_ev_days[r]
                        {
                            cohort.last_sccs_ev_days[r] = td;
                        }
                        if sccs_mort_days > 0 && td.saturating_add(sccs_mort_days) > t0 {
                            cohort.sccs_recent_ev_days[r].push(td);
                        }
                    }
                    match cid {
                        COND_HTN => {
                            cohort.state_flags[r] |= FLAG_HAS_HTN;
                            if cohort.htn_onset_days[r] == NO_DAY || td < cohort.htn_onset_days[r] {
                                cohort.htn_onset_days[r] = td;
                            }
                            // Strictly zero-leakage: only expose recognition_date if already <= t0!
                            if rd <= t0
                                && (cohort.htn_rec_days[r] == NO_DAY || rd < cohort.htn_rec_days[r])
                            {
                                cohort.htn_rec_days[r] = rd;
                            }
                        }
                        COND_HYPERLIPID => cohort.state_flags[r] |= FLAG_HAS_LIPID,
                        COND_T2DM => {
                            cohort.state_flags[r] |= FLAG_HAS_T2DM;
                            if cohort.t2dm_onset_days[r] == NO_DAY || td < cohort.t2dm_onset_days[r]
                            {
                                cohort.t2dm_onset_days[r] = td;
                            }
                            if rd <= t0
                                && (cohort.t2dm_rec_days[r] == NO_DAY
                                    || rd < cohort.t2dm_rec_days[r])
                            {
                                cohort.t2dm_rec_days[r] = rd;
                            }
                        }
                        COND_CKD => {
                            cohort.state_flags[r] |= FLAG_HAS_CKD;
                            if cohort.ckd_onset_days[r] == NO_DAY || td < cohort.ckd_onset_days[r] {
                                cohort.ckd_onset_days[r] = td;
                            }
                        }
                        COND_CAD => cohort.state_flags[r] |= FLAG_HAS_CAD,
                        COND_AFIB => {
                            cohort.state_flags[r] |= FLAG_HAS_AFIB;
                            if cohort.afib_onset_days[r] == NO_DAY || td < cohort.afib_onset_days[r]
                            {
                                cohort.afib_onset_days[r] = td;
                            }
                            if rd <= t0
                                && (cohort.afib_rec_days[r] == NO_DAY
                                    || rd < cohort.afib_rec_days[r])
                            {
                                cohort.afib_rec_days[r] = rd;
                            }
                        }
                        COND_PEPTIC_ULCER => cohort.state_flags[r] |= FLAG_HAS_ULCER,
                        COND_OA => {
                            cohort.state_flags[r] |= FLAG_HAS_OA;
                            if cohort.oa_onset_days[r] == NO_DAY || td < cohort.oa_onset_days[r] {
                                cohort.oa_onset_days[r] = td;
                            }
                            if rd <= t0
                                && (cohort.oa_rec_days[r] == NO_DAY || rd < cohort.oa_rec_days[r])
                            {
                                cohort.oa_rec_days[r] = rd;
                            }
                        }
                        COND_COPD => cohort.state_flags[r] |= FLAG_HAS_COPD,
                        COND_CHF => cohort.state_flags[r] |= FLAG_HAS_CHF,
                        COND_MALIGNANCY => cohort.state_flags[r] |= FLAG_HAS_MALIG,
                        COND_DEMENTIA => cohort.state_flags[r] |= FLAG_HAS_DEMENTIA,
                        COND_DEPRESSION => {
                            cohort.state_flags[r] |= FLAG_HAS_DEPRESSION;
                            if cohort.dep_onset_days[r] == NO_DAY || td < cohort.dep_onset_days[r] {
                                cohort.dep_onset_days[r] = td;
                            }
                            if rd <= t0
                                && (cohort.dep_rec_days[r] == NO_DAY || rd < cohort.dep_rec_days[r])
                            {
                                cohort.dep_rec_days[r] = rd;
                            }
                        }
                        COND_NAUSEA => cohort.state_flags[r] |= FLAG_HAS_NAUSEA,
                        COND_AMI => {
                            cohort.state_flags[r] |= FLAG_HAS_AMI;
                            if cohort.last_ami_days[r] == NO_DAY || td > cohort.last_ami_days[r] {
                                cohort.last_ami_days[r] = td;
                            }
                        }
                        COND_STROKE => {
                            cohort.state_flags[r] |= FLAG_HAS_STROKE;
                            if cohort.last_stroke_days[r] == NO_DAY
                                || td > cohort.last_stroke_days[r]
                            {
                                cohort.last_stroke_days[r] = td;
                            }
                        }
                        COND_GIBLEED => {
                            cnt_gi[r] = (cnt_gi[r] + 1).min(255);
                            if cohort.last_gi_days[r] == NO_DAY || td > cohort.last_gi_days[r] {
                                cohort.last_gi_days[r] = td;
                            }
                        }
                        COND_SEPSIS => {
                            if cohort.last_sepsis_days[r] == NO_DAY
                                || td > cohort.last_sepsis_days[r]
                            {
                                cohort.last_sepsis_days[r] = td;
                            }
                        }
                        COND_COVID19 => {
                            cnt_covid[r] = (cnt_covid[r] + 1).min(255);
                            if cohort.last_covid_days[r] == NO_DAY || td > cohort.last_covid_days[r]
                            {
                                cohort.last_covid_days[r] = td;
                            }
                            cohort.hawkes_trigger_sum[r] += (-0.14 * f64::from(t0 - td)).exp();
                        }
                        COND_INFLUENZA => {
                            cnt_flu[r] = (cnt_flu[r] + 1).min(255);
                            if cohort.last_flu_days[r] == NO_DAY || td > cohort.last_flu_days[r] {
                                cohort.last_flu_days[r] = td;
                            }
                            cohort.hawkes_trigger_sum[r] += (-0.14 * f64::from(t0 - td)).exp();
                        }
                        COND_PNEUMONIA => {
                            cnt_pneum[r] = (cnt_pneum[r] + 1).min(255);
                            if cohort.last_pneum_days[r] == NO_DAY || td > cohort.last_pneum_days[r]
                            {
                                cohort.last_pneum_days[r] = td;
                            }
                        }
                        _ => {}
                    }
                    if target_prior_cid == Some(cid) {
                        let pw_matches = if let Some(ref want_pw) = custom_tco_pw {
                            pw == want_pw.as_str() || pw == "custom_tco"
                        } else {
                            pw.is_empty() || pw == "negative_control"
                        };
                        if pw_matches {
                            cohort.state_flags[r] |= FLAG_HAS_PRIOR_TARGET_NC;
                        }
                    }
                }
            }
        }
    }
    for r in 0..n {
        cohort.prior_counts[r] = (cnt_gi[r] & 255)
            | ((cnt_flu[r] & 255) << 8)
            | ((cnt_covid[r] & 255) << 16)
            | ((cnt_pneum[r] & 255) << 24);
    }

    // 3. Scan `oracle_treatment.parquet` strictly for `index_date <= index_day`
    let custom_tco_pair = custom_tco_idx.map(|idx| {
        let t = &meta.spec.clinical.custom_tcos[idx];
        (t.target_ingredient_concept_id, t.comparator_ingredient_concept_id)
    });
    {
        let path = oracle_dir.join("oracle_treatment.parquet");
        let file = File::open(&path)
            .map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?
            .build()
            .map_err(|e| format!("failed to build reader {}: {e}", path.display()))?;

        for batch_res in reader {
            let batch = batch_res.map_err(|e| format!("oracle_treatment read error: {e}"))?;
            let col_pid = batch
                .column_by_name("person_id")
                .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                .ok_or("missing person_id in oracle_treatment")?;
            let col_pw = batch
                .column_by_name("pathway")
                .and_then(|c| c.as_any().downcast_ref::<StringArray>());
            let col_ing = batch
                .column_by_name("ingredient_concept_id")
                .and_then(|c| c.as_any().downcast_ref::<Int32Array>())
                .ok_or("missing ingredient_concept_id in oracle_treatment")?;
            let col_idx = batch
                .column_by_name("index_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>())
                .ok_or("missing index_date in oracle_treatment")?;
            let col_stop = batch
                .column_by_name("stop_date")
                .and_then(|c| c.as_any().downcast_ref::<Date32Array>())
                .ok_or("missing stop_date in oracle_treatment")?;

            for i in 0..batch.num_rows() {
                let pid = col_pid.value(i);
                let Some(rows) = pid_to_rows.get(&pid) else {
                    continue;
                };
                let pw = col_pw
                    .filter(|c| !c.is_null(i))
                    .map_or("", |c| c.value(i));
                let ing = col_ing.value(i);
                let tx_start = col_idx.value(i);
                let tx_stop = col_stop.value(i);

                for &r in rows {
                    let t0 = cohort.index_days[r];
                    if tx_start > t0 {
                        continue;
                    }
                    if pw == "sccs" && sccs_exp_lookback > 0 && (t0 - tx_start) <= sccs_exp_lookback
                    {
                        cohort.sccs_recent_exp_days[r].push(tx_start);
                    }
                    let active = tx_stop > t0;
                    if (pw.is_empty() || pw == "oa_nsaid_gibleed")
                        && (ing == DRUG_CELECOXIB.1
                            || ing == DRUG_DICLOFENAC.1
                            || ing == DRUG_NAPROXEN.1
                            || ing == DRUG_IBUPROFEN.1)
                    {
                        cohort.state_flags[r] |= FLAG_EVER_NSAID;
                        if active {
                            let arm = if ing == DRUG_CELECOXIB.1 { 2 } else { 1 };
                            if arm >= cohort.nsaid_arm[r] {
                                cohort.nsaid_arm[r] = arm;
                                if cohort.nsaid_start_days[r] == NO_DAY
                                    || tx_start > cohort.nsaid_start_days[r]
                                {
                                    cohort.nsaid_start_days[r] = tx_start;
                                }
                            }
                        }
                    } else if (pw.is_empty() || pw == "afib_stroke")
                        && (ing == DRUG_APIXABAN.1
                            || ing == DRUG_RIVAROXABAN.1
                            || ing == DRUG_WARFARIN.1)
                    {
                        if active {
                            let arm = if ing == DRUG_WARFARIN.1 { 1 } else { 2 };
                            if arm >= cohort.anticoag_arm[r] {
                                cohort.anticoag_arm[r] = arm;
                                if cohort.anticoag_start_days[r] == NO_DAY
                                    || tx_start > cohort.anticoag_start_days[r]
                                {
                                    cohort.anticoag_start_days[r] = tx_start;
                                }
                            }
                        }
                    } else if (pw.is_empty() || pw == "oa_nsaid_gibleed")
                        && ing == DRUG_OMEPRAZOLE.1
                        && active
                    {
                        cohort.state_flags[r] |= FLAG_ON_PPI;
                    } else if ((pw.is_empty() || pw == "cardiometabolic_renal")
                        && (ing == DRUG_LISINOPRIL.1 || ing == DRUG_AMLODIPINE.1))
                        || (pw == "cardiometabolic_renal"
                            && (ing == DRUG_LOSARTAN.1 || ing == DRUG_HCTZ.1))
                    {
                        if cohort.bp_drug_start_days[r] == NO_DAY
                            || tx_start < cohort.bp_drug_start_days[r]
                        {
                            cohort.bp_drug_start_days[r] = tx_start;
                        }
                    } else if (pw.is_empty() || pw == "cardiometabolic_renal")
                        && ing == DRUG_METFORMIN.1
                    {
                        if cohort.met_start_days[r] == NO_DAY || tx_start < cohort.met_start_days[r]
                        {
                            cohort.met_start_days[r] = tx_start;
                        }
                    } else if (pw.is_empty() || pw == "cardiometabolic_renal")
                        && (ing == DRUG_GLIPIZIDE.1
                            || ing == DRUG_EMPAGLIFLOZIN.1
                            || ing == DRUG_SITAGLIPTIN.1
                            || ing == DRUG_SEMAGLUTIDE.1)
                    {
                        if cohort.dm2_start_days[r] == NO_DAY || tx_start < cohort.dm2_start_days[r]
                        {
                            cohort.dm2_start_days[r] = tx_start;
                        }
                    } else if ing == DRUG_ATORVASTATIN.1 {
                        // Statin tracked for completeness
                    } else if (pw.is_empty() || pw == "depression_mental_health")
                        && (ing == DRUG_SERTRALINE.1
                            || ing == DRUG_FLUOXETINE.1
                            || ing == DRUG_CITALOPRAM.1
                            || ing == DRUG_VENLAFAXINE.1)
                    {
                        cohort.state_flags[r] |= FLAG_EVER_AD;
                        if active {
                            cohort.state_flags[r] |= FLAG_ACTIVE_AD;
                        }
                    }

                    if let (Some((t_ing, c_ing)), Some(want_pw)) =
                        (custom_tco_pair, custom_tco_pw.as_deref())
                    {
                        if (pw == want_pw || pw == "custom_tco") && (ing == t_ing || ing == c_ing) {
                            if active {
                                let arm = if ing == t_ing { 2 } else { 1 };
                                if arm >= cohort.custom_tco_arm[r] {
                                    cohort.custom_tco_arm[r] = arm;
                                    cohort.custom_tco_start_days[r] = tx_start;
                                }
                            } else if cohort.custom_tco_arm[r] == 0 {
                                cohort.custom_tco_arm[r] = -1;
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((meta, norm_outcome, cohort))
}
