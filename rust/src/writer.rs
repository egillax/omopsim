//! Chunk-parallel Rayon streaming Parquet writer for OMOP CDM v5.4/v5.5 + `oracle.*`.
//!
//! Guarantees:
//! - Bit-for-bit thread invariance across any Rayon thread count.
//! - Exact prefix stability (`N1 < N2`) on EVERY table and EVERY primary/foreign key.
//! - Sequential 1-based `int32`-safe primary keys (`< 2^31 - 1` up to ~10M patients).
//! - Constant bounded memory `O(chunk_size)` via chunked Arrow `RecordBatch` streaming.

use std::fmt::Write as _;
use std::fs::{self, File};
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::{
    BooleanBuilder, Date32Builder, Float64Builder, Int32Builder, Int64Builder, StringBuilder,
    TimestampMicrosecondBuilder, UInt32Builder, UInt64Builder,
};
use arrow_array::{ArrayRef, RecordBatch};
use arrow_schema::{DataType, Field, Schema, SchemaRef, TimeUnit};
use parquet::arrow::ArrowWriter;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::properties::WriterProperties;
use rayon::prelude::*;
use rustc_hash::FxHashSet;

use crate::biology::{simulate_latent_person, BG_COND_MAX_COUNT};
use crate::calendar::{days_to_timestamp_us, days_to_ymd, parse_iso_date};
use crate::core_vocab::{athena_dir_content_sha256, core_vocab_content_sha256};
use crate::lens::{project_to_omop, ObservedPerson, TYPE_DEATH_CERT};
use crate::presets::bio_spec_sha256;
use crate::rng::{FeatureTag, Pcg64, StreamDomain};
use crate::spec::SimulationSpec;
use crate::vocab_index::VocabIndex;

const CDM_V54_STR: &str = "v5.4";
const CDM_V54_CONCEPT_ID: i32 = 756265;
const CDM_V55_STR: &str = "v5.5";
const CDM_V55_CONCEPT_ID: i32 = 902984;

/// Row count and provenance summary returned after generation completes.
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub persons: u64,
    pub observation_periods: u64,
    pub visits: u64,
    pub visit_details: u64,
    pub conditions: u64,
    pub condition_eras: u64,
    pub drugs: u64,
    pub drug_eras: u64,
    pub measurements: u64,
    pub observations: u64,
    pub procedures: u64,
    pub deaths: u64,
    pub payer_plan_periods: u64,
    pub bio_spec_sha256: String,
}

impl GenerationStats {
    /// Total clinical rows across all populated OMOP CDM clinical tables.
    pub fn total_clinical_rows(&self) -> u64 {
        self.persons
            + self.observation_periods
            + self.visits
            + self.visit_details
            + self.conditions
            + self.condition_eras
            + self.drugs
            + self.drug_eras
            + self.measurements
            + self.observations
            + self.procedures
            + self.deaths
            + self.payer_plan_periods
    }
}

/// Default ZSTD-compressed Parquet writer properties shared across the engine and CLI.
pub fn writer_props() -> WriterProperties {
    WriterProperties::builder()
        .set_compression(Compression::ZSTD(
            ZstdLevel::try_new(1).expect("valid ZSTD compression level 1"),
        ))
        .set_max_row_group_size(256_000)
        .build()
}

fn open_writer(path: &Path, schema: SchemaRef) -> Result<ArrowWriter<File>, String> {
    if path.symlink_metadata().is_ok() {
        fs::remove_file(path)
            .map_err(|e| format!("failed to replace {}: {e}", path.display()))?;
    }
    let file = File::create(path).map_err(|e| format!("failed to create {}: {e}", path.display()))?;
    ArrowWriter::try_new(file, schema, Some(writer_props()))
        .map_err(|e| format!("failed to init Parquet writer {}: {e}", path.display()))
}

fn write_empty_parquet(path: &Path, schema: SchemaRef) -> Result<(), String> {
    let mut writer = open_writer(path, schema.clone())?;
    let batch = RecordBatch::new_empty(schema);
    writer
        .write(&batch)
        .map_err(|e| format!("failed writing empty table {}: {e}", path.display()))?;
    writer
        .close()
        .map_err(|e| format!("failed closing empty table {}: {e}", path.display()))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Exact OMOP CDM v5.4 Arrow Schemas
// ---------------------------------------------------------------------------

fn ts_type() -> DataType {
    DataType::Timestamp(TimeUnit::Microsecond, None)
}

fn f(name: &str, dt: DataType, nullable: bool) -> Field {
    Field::new(name, dt, nullable)
}

fn schema_person() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("person_id", DataType::Int64, false),
        f("gender_concept_id", DataType::Int32, false),
        f("year_of_birth", DataType::Int32, false),
        f("month_of_birth", DataType::Int32, true),
        f("day_of_birth", DataType::Int32, true),
        f("birth_datetime", ts_type(), true),
        f("race_concept_id", DataType::Int32, false),
        f("ethnicity_concept_id", DataType::Int32, false),
        f("location_id", DataType::Int64, true),
        f("provider_id", DataType::Int64, true),
        f("care_site_id", DataType::Int64, true),
        f("person_source_value", DataType::Utf8, true),
        f("gender_source_value", DataType::Utf8, true),
        f("gender_source_concept_id", DataType::Int32, true),
        f("race_source_value", DataType::Utf8, true),
        f("race_source_concept_id", DataType::Int32, true),
        f("ethnicity_source_value", DataType::Utf8, true),
        f("ethnicity_source_concept_id", DataType::Int32, true),
    ]))
}

fn schema_observation_period() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("observation_period_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("observation_period_start_date", DataType::Date32, false),
        f("observation_period_end_date", DataType::Date32, false),
        f("period_type_concept_id", DataType::Int32, false),
    ]))
}

fn schema_death() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("person_id", DataType::Int64, false),
        f("death_date", DataType::Date32, false),
        f("death_datetime", ts_type(), true),
        f("death_type_concept_id", DataType::Int32, true),
        f("cause_concept_id", DataType::Int32, true),
        f("cause_source_value", DataType::Utf8, true),
        f("cause_source_concept_id", DataType::Int32, true),
    ]))
}

fn schema_visit_occurrence() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("visit_occurrence_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("visit_concept_id", DataType::Int32, false),
        f("visit_start_date", DataType::Date32, false),
        f("visit_start_datetime", ts_type(), true),
        f("visit_end_date", DataType::Date32, false),
        f("visit_end_datetime", ts_type(), true),
        f("visit_type_concept_id", DataType::Int32, false),
        f("provider_id", DataType::Int64, true),
        f("care_site_id", DataType::Int64, true),
        f("visit_source_value", DataType::Utf8, true),
        f("visit_source_concept_id", DataType::Int32, true),
        f("admitted_from_concept_id", DataType::Int32, true),
        f("admitted_from_source_value", DataType::Utf8, true),
        f("discharged_to_concept_id", DataType::Int32, true),
        f("discharged_to_source_value", DataType::Utf8, true),
        f("preceding_visit_occurrence_id", DataType::Int64, true),
    ]))
}

fn schema_visit_detail() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("visit_detail_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("visit_detail_concept_id", DataType::Int32, false),
        f("visit_detail_start_date", DataType::Date32, false),
        f("visit_detail_start_datetime", ts_type(), true),
        f("visit_detail_end_date", DataType::Date32, false),
        f("visit_detail_end_datetime", ts_type(), true),
        f("visit_detail_type_concept_id", DataType::Int32, false),
        f("provider_id", DataType::Int64, true),
        f("care_site_id", DataType::Int64, true),
        f("visit_detail_source_value", DataType::Utf8, true),
        f("visit_detail_source_concept_id", DataType::Int32, true),
        f("admitted_from_concept_id", DataType::Int32, true),
        f("admitted_from_source_value", DataType::Utf8, true),
        f("discharged_to_source_value", DataType::Utf8, true),
        f("discharged_to_concept_id", DataType::Int32, true),
        f("preceding_visit_detail_id", DataType::Int64, true),
        f("parent_visit_detail_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, false),
    ]))
}

fn schema_condition_occurrence() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("condition_occurrence_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("condition_concept_id", DataType::Int32, false),
        f("condition_start_date", DataType::Date32, false),
        f("condition_start_datetime", ts_type(), true),
        f("condition_end_date", DataType::Date32, true),
        f("condition_end_datetime", ts_type(), true),
        f("condition_type_concept_id", DataType::Int32, false),
        f("condition_status_concept_id", DataType::Int32, true),
        f("stop_reason", DataType::Utf8, true),
        f("provider_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, true),
        f("visit_detail_id", DataType::Int64, true),
        f("condition_source_value", DataType::Utf8, true),
        f("condition_source_concept_id", DataType::Int32, true),
        f("condition_status_source_value", DataType::Utf8, true),
    ]))
}

fn schema_condition_era() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("condition_era_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("condition_concept_id", DataType::Int32, false),
        f("condition_era_start_date", DataType::Date32, false),
        f("condition_era_end_date", DataType::Date32, false),
        f("condition_occurrence_count", DataType::Int32, true),
    ]))
}

fn schema_drug_exposure() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("drug_exposure_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("drug_concept_id", DataType::Int32, false),
        f("drug_exposure_start_date", DataType::Date32, false),
        f("drug_exposure_start_datetime", ts_type(), true),
        f("drug_exposure_end_date", DataType::Date32, false),
        f("drug_exposure_end_datetime", ts_type(), true),
        f("verbatim_end_date", DataType::Date32, true),
        f("drug_type_concept_id", DataType::Int32, false),
        f("stop_reason", DataType::Utf8, true),
        f("refills", DataType::Int32, true),
        f("quantity", DataType::Float64, true),
        f("days_supply", DataType::Int32, true),
        f("sig", DataType::Utf8, true),
        f("route_concept_id", DataType::Int32, true),
        f("lot_number", DataType::Utf8, true),
        f("provider_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, true),
        f("visit_detail_id", DataType::Int64, true),
        f("drug_source_value", DataType::Utf8, true),
        f("drug_source_concept_id", DataType::Int32, true),
        f("route_source_value", DataType::Utf8, true),
        f("dose_unit_source_value", DataType::Utf8, true),
    ]))
}

fn schema_drug_era() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("drug_era_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("drug_concept_id", DataType::Int32, false),
        f("drug_era_start_date", DataType::Date32, false),
        f("drug_era_end_date", DataType::Date32, false),
        f("drug_exposure_count", DataType::Int32, true),
        f("gap_days", DataType::Int32, true),
    ]))
}

fn schema_measurement(is_v55: bool) -> SchemaRef {
    let mut fields = vec![
        f("measurement_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("measurement_concept_id", DataType::Int32, false),
        f("measurement_date", DataType::Date32, false),
        f("measurement_datetime", ts_type(), true),
        f("measurement_time", DataType::Utf8, true),
        f("measurement_type_concept_id", DataType::Int32, false),
        f("operator_concept_id", DataType::Int32, true),
        f("value_as_number", DataType::Float64, true),
        f("value_as_concept_id", DataType::Int32, true),
        f("unit_concept_id", DataType::Int32, true),
        f("range_low", DataType::Float64, true),
        f("range_high", DataType::Float64, true),
        f("provider_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, true),
        f("visit_detail_id", DataType::Int64, true),
        f("measurement_source_value", DataType::Utf8, true),
        f("measurement_source_concept_id", DataType::Int32, true),
        f("unit_source_value", DataType::Utf8, true),
        f("unit_source_concept_id", DataType::Int32, true),
        f("value_source_value", DataType::Utf8, true),
    ];
    if is_v55 {
        fields.push(f("value_as_source_concept_id", DataType::Int32, true));
    }
    fields.push(f("measurement_event_id", DataType::Int64, true));
    fields.push(f("meas_event_field_concept_id", DataType::Int32, true));
    Arc::new(Schema::new(fields))
}

fn schema_observation(is_v55: bool) -> SchemaRef {
    let mut fields = vec![
        f("observation_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("observation_concept_id", DataType::Int32, false),
        f("observation_date", DataType::Date32, false),
        f("observation_datetime", ts_type(), true),
        f("observation_type_concept_id", DataType::Int32, false),
        f("value_as_number", DataType::Float64, true),
        f("value_as_string", DataType::Utf8, true),
        f("value_as_concept_id", DataType::Int32, true),
    ];
    if is_v55 {
        fields.push(f("value_as_date", DataType::Date32, true));
    }
    fields.extend([
        f("qualifier_concept_id", DataType::Int32, true),
        f("unit_concept_id", DataType::Int32, true),
        f("provider_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, true),
        f("visit_detail_id", DataType::Int64, true),
        f("observation_source_value", DataType::Utf8, true),
        f("observation_source_concept_id", DataType::Int32, true),
        f("unit_source_value", DataType::Utf8, true),
    ]);
    if is_v55 {
        fields.push(f("unit_source_concept_id", DataType::Int32, true));
    }
    fields.extend([
        f("qualifier_source_value", DataType::Utf8, true),
        f("value_source_value", DataType::Utf8, true),
    ]);
    if is_v55 {
        fields.push(f("value_as_source_concept_id", DataType::Int32, true));
    }
    fields.extend([
        f("observation_event_id", DataType::Int64, true),
        f("obs_event_field_concept_id", DataType::Int32, true),
    ]);
    Arc::new(Schema::new(fields))
}

fn schema_procedure_occurrence() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("procedure_occurrence_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("procedure_concept_id", DataType::Int32, false),
        f("procedure_date", DataType::Date32, false),
        f("procedure_datetime", ts_type(), true),
        f("procedure_end_date", DataType::Date32, true),
        f("procedure_end_datetime", ts_type(), true),
        f("procedure_type_concept_id", DataType::Int32, false),
        f("modifier_concept_id", DataType::Int32, true),
        f("quantity", DataType::Int32, true),
        f("provider_id", DataType::Int64, true),
        f("visit_occurrence_id", DataType::Int64, true),
        f("visit_detail_id", DataType::Int64, true),
        f("procedure_source_value", DataType::Utf8, true),
        f("procedure_source_concept_id", DataType::Int32, true),
        f("modifier_source_value", DataType::Utf8, true),
    ]))
}

fn schema_payer_plan_period() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("payer_plan_period_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("payer_plan_period_start_date", DataType::Date32, false),
        f("payer_plan_period_end_date", DataType::Date32, false),
        f("payer_concept_id", DataType::Int32, true),
        f("payer_source_value", DataType::Utf8, true),
        f("payer_source_concept_id", DataType::Int32, true),
        f("plan_concept_id", DataType::Int32, true),
        f("plan_source_value", DataType::Utf8, true),
        f("plan_source_concept_id", DataType::Int32, true),
        f("sponsor_concept_id", DataType::Int32, true),
        f("sponsor_source_value", DataType::Utf8, true),
        f("sponsor_source_concept_id", DataType::Int32, true),
        f("family_source_value", DataType::Utf8, true),
        f("stop_reason_concept_id", DataType::Int32, true),
        f("stop_reason_source_value", DataType::Utf8, true),
        f("stop_reason_source_concept_id", DataType::Int32, true),
    ]))
}

fn schema_oracle_person(is_v3: bool) -> SchemaRef {
    let mut fields = vec![
        f("person_id", DataType::Int64, false),
        f("gender_concept_id", DataType::Int32, false),
        f("true_birth_date", DataType::Date32, false),
        f("true_death_date", DataType::Date32, true),
        f("u1", DataType::Float64, false),
        f("u2", DataType::Float64, false),
        f("u3", DataType::Float64, false),
        f("u4", DataType::Float64, false),
        f("u5", DataType::Float64, false),
        f("u_unobs", DataType::Float64, false),
        f("deprivation", DataType::Float64, false),
        f("care_seeking", DataType::Float64, false),
        f("adherence_pdc", DataType::Float64, false),
        f("provider_id", DataType::Int64, false),
        f("provider_iv", DataType::Float64, false),
        f("provider_iv_anticoag", DataType::Float64, false),
        f("provider_iv_dm", DataType::Float64, false),
    ];
    if is_v3 {
        fields.push(f("u_unobs_2", DataType::Float64, false));
        fields.push(f("u_unobs_3", DataType::Float64, false));
        fields.push(f("u_unobs_4", DataType::Float64, false));
    }
    Arc::new(Schema::new(fields))
}

fn schema_oracle_disease_onset() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("person_id", DataType::Int64, false),
        f("pathway", DataType::Utf8, false),
        f("condition_concept_id", DataType::Int32, false),
        f("true_onset_date", DataType::Date32, false),
        f("first_observed_date", DataType::Date32, true),
        f("recognition_date", DataType::Date32, false),
    ]))
}

fn schema_oracle_treatment() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("person_id", DataType::Int64, false),
        f("pathway", DataType::Utf8, false),
        f("drug_concept_id", DataType::Int32, false),
        f("ingredient_concept_id", DataType::Int32, false),
        f("index_date", DataType::Date32, false),
        f("stop_date", DataType::Date32, false),
        f("true_propensity", DataType::Float64, true),
        f("true_log_hr", DataType::Float64, false),
    ]))
}

fn schema_oracle_coded_event() -> SchemaRef {
    Arc::new(Schema::new(vec![
        f("condition_occurrence_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("condition_concept_id", DataType::Int32, false),
        f("target_anchor_concept_id", DataType::Int32, false),
        f("condition_start_date", DataType::Date32, false),
        f("is_tp", DataType::Boolean, false),
        f("matched_onset_date", DataType::Date32, true),
        f("source_kind", DataType::Utf8, false),
    ]))
}

// ---------------------------------------------------------------------------
// Dimension tables (location, care_site, provider, cdm_source) & v5.4/v5.5 stubs
// ---------------------------------------------------------------------------

fn write_dimension_tables(
    cdm_dir: &Path,
    spec: &SimulationSpec,
    vocab: &VocabIndex,
    spec_sha256: &str,
    cal_end: i32,
) -> Result<(), String> {
    // location (40 deterministic locations)
    let loc_schema = Arc::new(Schema::new(vec![
        f("location_id", DataType::Int64, false),
        f("address_1", DataType::Utf8, true),
        f("address_2", DataType::Utf8, true),
        f("city", DataType::Utf8, true),
        f("state", DataType::Utf8, true),
        f("zip", DataType::Utf8, true),
        f("county", DataType::Utf8, true),
        f("location_source_value", DataType::Utf8, true),
        f("country_concept_id", DataType::Int32, true),
        f("country_source_value", DataType::Utf8, true),
        f("latitude", DataType::Float64, true),
        f("longitude", DataType::Float64, true),
    ]));
    let mut loc_id = Int64Builder::new();
    let mut addr1 = StringBuilder::new();
    let mut addr2 = StringBuilder::new();
    let mut city = StringBuilder::new();
    let mut state = StringBuilder::new();
    let mut zip = StringBuilder::new();
    let mut county = StringBuilder::new();
    let mut src = StringBuilder::new();
    let mut country_id = Int32Builder::new();
    let mut country_src = StringBuilder::new();
    let mut lat = Float64Builder::new();
    let mut lon = Float64Builder::new();
    let states = ["NL", "CA", "NY", "TX", "MA", "IL", "WA", "PA"];
    for i in 1..=40_i64 {
        loc_id.append_value(i);
        addr1.append_value(format!("{i}00 Health Park Way"));
        addr2.append_null();
        city.append_value(format!("SimCity_{i}"));
        state.append_value(states[(i as usize) % states.len()]);
        zip.append_value(format!("{:05}", 10_000 + i * 137));
        county.append_value(format!("District_{}", (i - 1) / 4 + 1));
        src.append_value(format!("LOC_{i:03}"));
        country_id.append_null();
        country_src.append_value("SYNTH");
        lat.append_value(40.0 + (i as f64) * 0.25);
        lon.append_value(-74.0 + (i as f64) * 0.30);
    }
    let loc_batch = RecordBatch::try_new(
        loc_schema.clone(),
        vec![
            Arc::new(loc_id.finish()),
            Arc::new(addr1.finish()),
            Arc::new(addr2.finish()),
            Arc::new(city.finish()),
            Arc::new(state.finish()),
            Arc::new(zip.finish()),
            Arc::new(county.finish()),
            Arc::new(src.finish()),
            Arc::new(country_id.finish()),
            Arc::new(country_src.finish()),
            Arc::new(lat.finish()),
            Arc::new(lon.finish()),
        ],
    )
    .map_err(|e| e.to_string())?;
    let mut w = open_writer(&cdm_dir.join("location.parquet"), loc_schema)?;
    w.write(&loc_batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;

    // care_site (20 deterministic care sites)
    let cs_schema = Arc::new(Schema::new(vec![
        f("care_site_id", DataType::Int64, false),
        f("care_site_name", DataType::Utf8, true),
        f("place_of_service_concept_id", DataType::Int32, true),
        f("location_id", DataType::Int64, true),
        f("care_site_source_value", DataType::Utf8, true),
        f("place_of_service_source_value", DataType::Utf8, true),
    ]));
    let mut cs_id = Int64Builder::new();
    let mut cs_name = StringBuilder::new();
    let mut pos_id = Int32Builder::new();
    let mut cs_loc = Int64Builder::new();
    let mut cs_src = StringBuilder::new();
    let mut pos_src = StringBuilder::new();
    for i in 1..=20_i64 {
        cs_id.append_value(i);
        cs_name.append_value(format!("{} Clinic {}", spec.site.name.to_uppercase(), i));
        pos_id.append_value(if i % 4 == 0 { 9201 } else { 9202 });
        cs_loc.append_value((i - 1) * 2 + 1);
        cs_src.append_value(format!("SITE_{i:02}"));
        pos_src.append_value(if i % 4 == 0 { "IP" } else { "OP" });
    }
    let cs_batch = RecordBatch::try_new(
        cs_schema.clone(),
        vec![
            Arc::new(cs_id.finish()),
            Arc::new(cs_name.finish()),
            Arc::new(pos_id.finish()),
            Arc::new(cs_loc.finish()),
            Arc::new(cs_src.finish()),
            Arc::new(pos_src.finish()),
        ],
    )
    .map_err(|e| e.to_string())?;
    let mut w = open_writer(&cdm_dir.join("care_site.parquet"), cs_schema)?;
    w.write(&cs_batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;

    // provider (200 deterministic providers, 10 per care_site)
    let prov_schema = Arc::new(Schema::new(vec![
        f("provider_id", DataType::Int64, false),
        f("provider_name", DataType::Utf8, true),
        f("npi", DataType::Utf8, true),
        f("dea", DataType::Utf8, true),
        f("specialty_concept_id", DataType::Int32, true),
        f("care_site_id", DataType::Int64, true),
        f("year_of_birth", DataType::Int32, true),
        f("gender_concept_id", DataType::Int32, true),
        f("provider_source_value", DataType::Utf8, true),
        f("specialty_source_value", DataType::Utf8, true),
        f("specialty_source_concept_id", DataType::Int32, true),
        f("gender_source_value", DataType::Utf8, true),
        f("gender_source_concept_id", DataType::Int32, true),
    ]));
    let specialties = [38004446_i32, 38004456, 38004451];
    let mut p_id = Int64Builder::new();
    let mut p_name = StringBuilder::new();
    let mut npi = StringBuilder::new();
    let mut dea = StringBuilder::new();
    let mut spec_id = Int32Builder::new();
    let mut p_cs = Int64Builder::new();
    let mut p_yob = Int32Builder::new();
    let mut p_gen = Int32Builder::new();
    let mut p_src = StringBuilder::new();
    let mut sp_src = StringBuilder::new();
    let mut sp_src_id = Int32Builder::new();
    let mut g_src = StringBuilder::new();
    let mut g_src_id = Int32Builder::new();
    for i in 1..=200_i64 {
        p_id.append_value(i);
        p_name.append_value(format!("Clinician_{i:03}"));
        npi.append_value(format!("{:010}", 1_000_000_000_i64 + i));
        dea.append_null();
        let sp = specialties[(i as usize) % specialties.len()];
        spec_id.append_value(sp);
        p_cs.append_value((i - 1) / 10 + 1);
        p_yob.append_value(1955 + (i % 35) as i32);
        let g = if i % 2 == 0 { 8532 } else { 8507 };
        p_gen.append_value(g);
        p_src.append_value(format!("PROV_{i:03}"));
        sp_src.append_value(format!("SPEC_{sp}"));
        sp_src_id.append_null();
        g_src.append_value(if g == 8532 { "F" } else { "M" });
        g_src_id.append_null();
    }
    let prov_batch = RecordBatch::try_new(
        prov_schema.clone(),
        vec![
            Arc::new(p_id.finish()),
            Arc::new(p_name.finish()),
            Arc::new(npi.finish()),
            Arc::new(dea.finish()),
            Arc::new(spec_id.finish()),
            Arc::new(p_cs.finish()),
            Arc::new(p_yob.finish()),
            Arc::new(p_gen.finish()),
            Arc::new(p_src.finish()),
            Arc::new(sp_src.finish()),
            Arc::new(sp_src_id.finish()),
            Arc::new(g_src.finish()),
            Arc::new(g_src_id.finish()),
        ],
    )
    .map_err(|e| e.to_string())?;
    let mut w = open_writer(&cdm_dir.join("provider.parquet"), prov_schema)?;
    w.write(&prov_batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;

    // cdm_source (1 row per site with distinct cdm_source_name & v5.4/v5.5 cdm_version_concept_id)
    let is_v55 = spec.is_cdm_v55();
    let (cdm_ver_str, cdm_ver_cid) = if is_v55 {
        (CDM_V55_STR, CDM_V55_CONCEPT_ID)
    } else {
        (CDM_V54_STR, CDM_V54_CONCEPT_ID)
    };
    let mut src_fields = vec![
        f("cdm_source_name", DataType::Utf8, false),
        f("cdm_source_abbreviation", DataType::Utf8, false),
        f("cdm_holder", DataType::Utf8, false),
        f("source_description", DataType::Utf8, true),
        f("source_documentation_reference", DataType::Utf8, true),
        f("cdm_etl_reference", DataType::Utf8, true),
        f("source_release_date", DataType::Date32, false),
    ];
    if is_v55 {
        src_fields.push(f("cdm_release_identifier", DataType::Utf8, true));
    }
    src_fields.extend([
        f("cdm_release_date", DataType::Date32, false),
        f("cdm_version", DataType::Utf8, true),
        f("cdm_version_concept_id", DataType::Int32, false),
        f("vocabulary_version", DataType::Utf8, false),
    ]);
    let src_schema = Arc::new(Schema::new(src_fields));
    let mut b_name = StringBuilder::new();
    let mut b_abbr = StringBuilder::new();
    let mut b_holder = StringBuilder::new();
    let mut b_desc = StringBuilder::new();
    let mut b_doc = StringBuilder::new();
    let mut b_etl = StringBuilder::new();
    let mut b_sdate = Date32Builder::new();
    let mut b_relid = StringBuilder::new();
    let mut b_cdate = Date32Builder::new();
    let mut b_cver = StringBuilder::new();
    let mut b_cvid = Int32Builder::new();
    let mut b_vver = StringBuilder::new();

    b_name.append_value(&spec.site.cdm_source_name);
    let abbr_25: String = spec.site.name.to_uppercase().chars().take(25).collect();
    b_abbr.append_value(&abbr_25);
    b_holder.append_value("omopsim synthetic generator");
    b_desc.append_value(format!(
        "Synthetic OMOP CDM {} generated by omopsim {} (profile={}, seed={}, sha256={})",
        cdm_ver_str,
        env!("CARGO_PKG_VERSION"),
        spec.site.name,
        spec.seed,
        spec_sha256,
    ));
    b_doc.append_value("https://github.com/egillax/omopsim");
    b_etl.append_value(format!("omopsim {}", env!("CARGO_PKG_VERSION")));
    b_sdate.append_value(cal_end);
    if is_v55 {
        let short_sha: String = spec_sha256.chars().take(12).collect();
        b_relid.append_value(format!("omopsim-{}-{short_sha}", env!("CARGO_PKG_VERSION")));
    }
    b_cdate.append_value(cal_end);
    b_cver.append_value(cdm_ver_str);
    b_cvid.append_value(cdm_ver_cid);
    let vocab_ver = vocab
        .vocabulary_version()
        .unwrap_or("v5.0 omopsim-0.1");
    let vocab_ver_20: String = vocab_ver.chars().take(20).collect();
    b_vver.append_value(&vocab_ver_20);

    let mut src_cols: Vec<ArrayRef> = vec![
        Arc::new(b_name.finish()),
        Arc::new(b_abbr.finish()),
        Arc::new(b_holder.finish()),
        Arc::new(b_desc.finish()),
        Arc::new(b_doc.finish()),
        Arc::new(b_etl.finish()),
        Arc::new(b_sdate.finish()),
    ];
    if is_v55 {
        src_cols.push(Arc::new(b_relid.finish()));
    }
    src_cols.extend([
        Arc::new(b_cdate.finish()) as ArrayRef,
        Arc::new(b_cver.finish()),
        Arc::new(b_cvid.finish()),
        Arc::new(b_vver.finish()),
    ]);
    let src_batch = RecordBatch::try_new(src_schema.clone(), src_cols).map_err(|e| e.to_string())?;
    let mut w = open_writer(&cdm_dir.join("cdm_source.parquet"), src_schema)?;
    w.write(&src_batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;

    // Empty v5.4 stub tables for strict DQD/Achilles schema completeness
    write_empty_parquet(
        &cdm_dir.join("device_exposure.parquet"),
        Arc::new(Schema::new(vec![
            f("device_exposure_id", DataType::Int64, false),
            f("person_id", DataType::Int64, false),
            f("device_concept_id", DataType::Int32, false),
            f("device_exposure_start_date", DataType::Date32, false),
            f("device_exposure_start_datetime", ts_type(), true),
            f("device_exposure_end_date", DataType::Date32, true),
            f("device_exposure_end_datetime", ts_type(), true),
            f("device_type_concept_id", DataType::Int32, false),
            f("unique_device_id", DataType::Utf8, true),
            f("production_id", DataType::Utf8, true),
            f("quantity", DataType::Int32, true),
            f("provider_id", DataType::Int64, true),
            f("visit_occurrence_id", DataType::Int64, true),
            f("visit_detail_id", DataType::Int64, true),
            f("device_source_value", DataType::Utf8, true),
            f("device_source_concept_id", DataType::Int32, true),
            f("unit_concept_id", DataType::Int32, true),
            f("unit_source_value", DataType::Utf8, true),
            f("unit_source_concept_id", DataType::Int32, true),
        ])),
    )?;
    let mut specimen_fields = vec![
        f("specimen_id", DataType::Int64, false),
        f("person_id", DataType::Int64, false),
        f("specimen_concept_id", DataType::Int32, false),
        f("specimen_type_concept_id", DataType::Int32, false),
        f("specimen_date", DataType::Date32, false),
        f("specimen_datetime", ts_type(), true),
        f("quantity", DataType::Float64, true),
        f("unit_concept_id", DataType::Int32, true),
        f("anatomic_site_concept_id", DataType::Int32, true),
        f("disease_status_concept_id", DataType::Int32, true),
        f("specimen_source_id", DataType::Utf8, true),
        f("specimen_source_value", DataType::Utf8, true),
        f("unit_source_value", DataType::Utf8, true),
        f("anatomic_site_source_value", DataType::Utf8, true),
        f("disease_status_source_value", DataType::Utf8, true),
    ];
    if is_v55 {
        specimen_fields.push(f("visit_occurrence_id", DataType::Int64, true));
        specimen_fields.push(f("visit_detail_id", DataType::Int64, true));
    }
    write_empty_parquet(&cdm_dir.join("specimen.parquet"), Arc::new(Schema::new(specimen_fields)))?;
    write_empty_parquet(
        &cdm_dir.join("note.parquet"),
        Arc::new(Schema::new(vec![
            f("note_id", DataType::Int64, false),
            f("person_id", DataType::Int64, false),
            f("note_date", DataType::Date32, false),
            f("note_datetime", ts_type(), true),
            f("note_type_concept_id", DataType::Int32, false),
            f("note_class_concept_id", DataType::Int32, false),
            f("note_title", DataType::Utf8, true),
            f("note_text", DataType::Utf8, false),
            f("encoding_concept_id", DataType::Int32, false),
            f("language_concept_id", DataType::Int32, false),
            f("provider_id", DataType::Int64, true),
            f("visit_occurrence_id", DataType::Int64, true),
            f("visit_detail_id", DataType::Int64, true),
            f("note_source_value", DataType::Utf8, true),
            f("note_event_id", DataType::Int64, true),
            f("note_event_field_concept_id", DataType::Int32, true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("note_nlp.parquet"),
        Arc::new(Schema::new(vec![
            f("note_nlp_id", DataType::Int64, false),
            f("note_id", DataType::Int64, false),
            f("section_concept_id", DataType::Int32, true),
            f("snippet", DataType::Utf8, true),
            f("offset", DataType::Utf8, true),
            f("lexical_variant", DataType::Utf8, false),
            f("note_nlp_concept_id", DataType::Int32, true),
            f("note_nlp_source_concept_id", DataType::Int32, true),
            f("nlp_system", DataType::Utf8, true),
            f("nlp_date", DataType::Date32, false),
            f("nlp_datetime", ts_type(), true),
            f("term_exists", DataType::Utf8, true),
            f("term_temporal", DataType::Utf8, true),
            f("term_modifiers", DataType::Utf8, true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("cost.parquet"),
        Arc::new(Schema::new(vec![
            f("cost_id", DataType::Int64, false),
            f("cost_event_id", DataType::Int64, false),
            f("cost_domain_id", DataType::Utf8, false),
            f("cost_type_concept_id", DataType::Int32, false),
            f("currency_concept_id", DataType::Int32, true),
            f("total_charge", DataType::Float64, true),
            f("total_cost", DataType::Float64, true),
            f("total_paid", DataType::Float64, true),
            f("paid_by_payer", DataType::Float64, true),
            f("paid_by_patient", DataType::Float64, true),
            f("paid_patient_copay", DataType::Float64, true),
            f("paid_patient_coinsurance", DataType::Float64, true),
            f("paid_patient_deductible", DataType::Float64, true),
            f("paid_by_primary", DataType::Float64, true),
            f("paid_ingredient_cost", DataType::Float64, true),
            f("paid_dispensing_fee", DataType::Float64, true),
            f("payer_plan_period_id", DataType::Int64, true),
            f("amount_allowed", DataType::Float64, true),
            f("revenue_code_concept_id", DataType::Int32, true),
            f("revenue_code_source_value", DataType::Utf8, true),
            f("drg_concept_id", DataType::Int32, true),
            f("drg_source_value", DataType::Utf8, true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("dose_era.parquet"),
        Arc::new(Schema::new(vec![
            f("dose_era_id", DataType::Int64, false),
            f("person_id", DataType::Int64, false),
            f("drug_concept_id", DataType::Int32, false),
            f("unit_concept_id", DataType::Int32, false),
            f("dose_value", DataType::Float64, false),
            f("dose_era_start_date", DataType::Date32, false),
            f("dose_era_end_date", DataType::Date32, false),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("episode.parquet"),
        Arc::new(Schema::new(vec![
            f("episode_id", DataType::Int64, false),
            f("person_id", DataType::Int64, false),
            f("episode_concept_id", DataType::Int32, false),
            f("episode_start_date", DataType::Date32, false),
            f("episode_start_datetime", ts_type(), true),
            f("episode_end_date", DataType::Date32, true),
            f("episode_end_datetime", ts_type(), true),
            f("episode_parent_id", DataType::Int64, true),
            f("episode_number", DataType::Int32, true),
            f("episode_object_concept_id", DataType::Int32, false),
            f("episode_type_concept_id", DataType::Int32, false),
            f("episode_source_value", DataType::Utf8, true),
            f("episode_source_concept_id", DataType::Int32, true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("episode_event.parquet"),
        Arc::new(Schema::new(vec![
            f("episode_id", DataType::Int64, false),
            f("event_id", DataType::Int64, false),
            f("episode_event_field_concept_id", DataType::Int32, false),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("fact_relationship.parquet"),
        Arc::new(Schema::new(vec![
            f("domain_concept_id_1", DataType::Int32, false),
            f("fact_id_1", DataType::Int64, false),
            f("domain_concept_id_2", DataType::Int32, false),
            f("fact_id_2", DataType::Int64, false),
            f("relationship_concept_id", DataType::Int32, false),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("source_to_concept_map.parquet"),
        Arc::new(Schema::new(vec![
            f("source_code", DataType::Utf8, false),
            f("source_concept_id", DataType::Int32, false),
            f("source_vocabulary_id", DataType::Utf8, false),
            f("source_code_description", DataType::Utf8, true),
            f("target_concept_id", DataType::Int32, false),
            f("target_vocabulary_id", DataType::Utf8, false),
            f("valid_start_date", DataType::Date32, false),
            f("valid_end_date", DataType::Date32, false),
            f("invalid_reason", DataType::Utf8, true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("metadata.parquet"),
        Arc::new(Schema::new(vec![
            f("metadata_id", DataType::Int64, false),
            f("metadata_concept_id", DataType::Int32, false),
            f("metadata_type_concept_id", DataType::Int32, false),
            f("name", DataType::Utf8, false),
            f("value_as_string", DataType::Utf8, true),
            f("value_as_concept_id", DataType::Int32, true),
            f("value_as_number", DataType::Float64, true),
            f("metadata_date", DataType::Date32, true),
            f("metadata_datetime", ts_type(), true),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("cohort.parquet"),
        Arc::new(Schema::new(vec![
            f("cohort_definition_id", DataType::Int64, false),
            f("subject_id", DataType::Int64, false),
            f("cohort_start_date", DataType::Date32, false),
            f("cohort_end_date", DataType::Date32, false),
        ])),
    )?;
    write_empty_parquet(
        &cdm_dir.join("cohort_definition.parquet"),
        Arc::new(Schema::new(vec![
            f("cohort_definition_id", DataType::Int64, false),
            f("cohort_definition_name", DataType::Utf8, false),
            f("cohort_definition_description", DataType::Utf8, true),
            f("definition_type_concept_id", DataType::Int32, false),
            f("cohort_definition_syntax", DataType::Utf8, true),
            f("subject_concept_id", DataType::Int32, false),
            f("cohort_initiation_date", DataType::Date32, true),
        ])),
    )?;
    Ok(())
}

fn write_oracle_metadata(
    oracle_dir: &Path,
    spec: &SimulationSpec,
    spec_json: &str,
    spec_sha256: &str,
    bio_sha256: &str,
    vocab_content_sha256: &str,
    nc_pool: &[i32],
) -> Result<(), String> {
    let schema = Arc::new(Schema::new(vec![
        f("spec_json", DataType::Utf8, false),
        f("spec_sha256", DataType::Utf8, false),
        f("bio_spec_sha256", DataType::Utf8, false),
        f("vocab_content_sha256", DataType::Utf8, false),
        f("dgp_version", DataType::UInt32, false),
        f("seed", DataType::UInt64, false),
        f("omopsim_version", DataType::Utf8, false),
        f("vocab_tier", DataType::Utf8, false),
        f("negative_control_concepts_json", DataType::Utf8, false),
    ]));
    let nc_json = serde_json::to_string(nc_pool).map_err(|e| e.to_string())?;
    let mut b_json = StringBuilder::new();
    let mut b_sha = StringBuilder::new();
    let mut b_bsha = StringBuilder::new();
    let mut b_vsha = StringBuilder::new();
    let mut b_dgp = UInt32Builder::new();
    let mut b_seed = UInt64Builder::new();
    let mut b_ver = StringBuilder::new();
    let mut b_tier = StringBuilder::new();
    let mut b_nc = StringBuilder::new();
    b_json.append_value(spec_json);
    b_sha.append_value(spec_sha256);
    b_bsha.append_value(bio_sha256);
    b_vsha.append_value(vocab_content_sha256);
    b_dgp.append_value(spec.dgp_version);
    b_seed.append_value(spec.seed);
    b_ver.append_value(env!("CARGO_PKG_VERSION"));
    b_tier.append_value(&spec.vocab.tier);
    b_nc.append_value(&nc_json);

    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(b_json.finish()),
            Arc::new(b_sha.finish()),
            Arc::new(b_bsha.finish()),
            Arc::new(b_vsha.finish()),
            Arc::new(b_dgp.finish()),
            Arc::new(b_seed.finish()),
            Arc::new(b_ver.finish()),
            Arc::new(b_tier.finish()),
            Arc::new(b_nc.finish()),
        ],
    )
    .map_err(|e| e.to_string())?;
    let mut w = open_writer(&oracle_dir.join("oracle_metadata.parquet"), schema)?;
    w.write(&batch).map_err(|e| e.to_string())?;
    w.close().map_err(|e| e.to_string())?;
    Ok(())
}

/// Running sequential 1-based primary-key counters across chunks.
#[derive(Default)]
struct SeqIds {
    obs_period: i64,
    visit: i64,
    visit_detail: i64,
    condition: i64,
    condition_era: i64,
    drug: i64,
    drug_era: i64,
    measurement: i64,
    observation: i64,
    procedure: i64,
    payer_plan: i64,
}

impl SeqIds {
    /// Preflight-check every clinical table primary key against `i32::MAX` (when `allow_int64_keys`
    /// is false) and `i64::MAX` before allocating or flushing a chunk.
    #[allow(clippy::too_many_arguments)]
    fn preflight_chunk(
        &self,
        allow_int64_keys: bool,
        n_op: usize,
        n_pp: usize,
        n_v: usize,
        n_vd: usize,
        n_c: usize,
        n_ce: usize,
        n_dr: usize,
        n_de: usize,
        n_m: usize,
        n_o: usize,
        n_pr: usize,
    ) -> Result<(), String> {
        let limit = if allow_int64_keys {
            i64::MAX
        } else {
            i64::from(i32::MAX)
        };
        let checks: [(&str, i64, usize); 11] = [
            ("observation_period", self.obs_period, n_op),
            ("payer_plan_period", self.payer_plan, n_pp),
            ("visit_occurrence", self.visit, n_v),
            ("visit_detail", self.visit_detail, n_vd),
            ("condition_occurrence", self.condition, n_c),
            ("condition_era", self.condition_era, n_ce),
            ("drug_exposure", self.drug, n_dr),
            ("drug_era", self.drug_era, n_de),
            ("measurement", self.measurement, n_m),
            ("observation", self.observation, n_o),
            ("procedure_occurrence", self.procedure, n_pr),
        ];
        for (table, current, add) in checks {
            let add_i64 = i64::try_from(add)
                .map_err(|_| format!("table '{table}' chunk size {add} overflows i64"))?;
            let next_max = current
                .checked_add(add_i64)
                .ok_or_else(|| format!("table '{table}' primary key overflows i64"))?;
            if next_max > limit {
                return Err(format!(
                    "table '{table}' sequential primary key would reach {next_max}, exceeding \
                     int32 safety limit ({}) for HADES/R Andromeda compatibility; pass \
                     allow_int64_keys=true to opt into 64-bit primary keys",
                    i32::MAX
                ));
            }
        }
        Ok(())
    }
}

/// Execute the full chunk-parallel simulation and stream Parquet tables to `out_dir`.
pub fn generate_to_parquet(
    spec: &SimulationSpec,
    spec_json: &str,
    spec_sha256: &str,
    out_dir: &Path,
    vocab_dir: Option<&Path>,
    write_oracle: bool,
    num_threads: Option<usize>,
) -> Result<GenerationStats, String> {
    let cal_start = parse_iso_date(&spec.population.calendar_start)?;
    let cal_end = parse_iso_date(&spec.population.calendar_end)?;
    let custom_pool = match num_threads {
        Some(0) => return Err("num_threads must be >= 1".to_string()),
        Some(t) => Some(
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .map_err(|e| format!("failed to build Rayon pool: {e}"))?,
        ),
        None => None,
    };
    let vocab = VocabIndex::load_optional(vocab_dir)?;
    let nc_pool = vocab.resolve_negative_control_pool(spec);
    let nc_pool_set: FxHashSet<i32> = nc_pool.iter().copied().collect();
    let bg_cloud_size =
        vocab.effective_cloud_size(spec.clinical.background_cloud_size, BG_COND_MAX_COUNT);
    let bio_sha = bio_spec_sha256(spec, bg_cloud_size, &nc_pool)?;
    let vocab_sha = if let Some(ref existing) = spec.vocab.content_sha256 {
        existing.clone()
    } else if let Some(vdir) = vocab_dir {
        athena_dir_content_sha256(vdir)?
    } else {
        core_vocab_content_sha256()
    };

    let cdm_dir = out_dir.join("cdm");
    fs::create_dir_all(&cdm_dir)
        .map_err(|e| format!("failed to create {}: {e}", cdm_dir.display()))?;
    let oracle_dir = out_dir.join("oracle");
    if write_oracle {
        fs::create_dir_all(&oracle_dir)
            .map_err(|e| format!("failed to create {}: {e}", oracle_dir.display()))?;
    } else if oracle_dir.join("oracle_metadata.parquet").is_file() {
        // Only remove a prior omopsim-owned `oracle/` directory (never an unrelated user folder)
        fs::remove_dir_all(&oracle_dir)
            .map_err(|e| format!("failed to clean stale {}: {e}", oracle_dir.display()))?;
    }

    write_dimension_tables(&cdm_dir, spec, &vocab, spec_sha256, cal_end)?;
    if write_oracle {
        write_oracle_metadata(
            &oracle_dir,
            spec,
            spec_json,
            spec_sha256,
            &bio_sha,
            &vocab_sha,
            &nc_pool,
        )?;
    }

    // Open streaming ArrowWriters for all populated clinical & oracle tables
    let s_person = schema_person();
    let s_obs_p = schema_observation_period();
    let s_death = schema_death();
    let s_visit = schema_visit_occurrence();
    let s_vdet = schema_visit_detail();
    let s_cond = schema_condition_occurrence();
    let s_cera = schema_condition_era();
    let s_drug = schema_drug_exposure();
    let s_dera = schema_drug_era();
    let is_v55 = spec.is_cdm_v55();
    let s_meas = schema_measurement(is_v55);
    let s_obs = schema_observation(is_v55);
    let s_proc = schema_procedure_occurrence();
    let s_payer = schema_payer_plan_period();

    let mut w_person = open_writer(&cdm_dir.join("person.parquet"), s_person.clone())?;
    let mut w_obs_p = open_writer(&cdm_dir.join("observation_period.parquet"), s_obs_p.clone())?;
    let mut w_death = open_writer(&cdm_dir.join("death.parquet"), s_death.clone())?;
    let mut w_visit = open_writer(&cdm_dir.join("visit_occurrence.parquet"), s_visit.clone())?;
    let mut w_vdet = open_writer(&cdm_dir.join("visit_detail.parquet"), s_vdet.clone())?;
    let mut w_cond = open_writer(&cdm_dir.join("condition_occurrence.parquet"), s_cond.clone())?;
    let mut w_cera = open_writer(&cdm_dir.join("condition_era.parquet"), s_cera.clone())?;
    let mut w_drug = open_writer(&cdm_dir.join("drug_exposure.parquet"), s_drug.clone())?;
    let mut w_dera = open_writer(&cdm_dir.join("drug_era.parquet"), s_dera.clone())?;
    let mut w_meas = open_writer(&cdm_dir.join("measurement.parquet"), s_meas.clone())?;
    let mut w_obs = open_writer(&cdm_dir.join("observation.parquet"), s_obs.clone())?;
    let mut w_proc = open_writer(&cdm_dir.join("procedure_occurrence.parquet"), s_proc.clone())?;
    let mut w_payer = open_writer(&cdm_dir.join("payer_plan_period.parquet"), s_payer.clone())?;

    let is_v3 = spec.dgp_version >= 3;
    let capture_race_eth = if is_v3 {
        spec.site.capture_race_ethnicity.unwrap_or(true)
    } else {
        true
    };
    let s_operson = schema_oracle_person(is_v3);
    let s_oonset = schema_oracle_disease_onset();
    let s_otreat = schema_oracle_treatment();
    let s_ocoded = schema_oracle_coded_event();
    let mut w_operson = if write_oracle {
        Some(open_writer(&oracle_dir.join("oracle_person.parquet"), s_operson.clone())?)
    } else {
        None
    };
    let mut w_oonset = if write_oracle {
        Some(open_writer(&oracle_dir.join("oracle_disease_onset.parquet"), s_oonset.clone())?)
    } else {
        None
    };
    let mut w_otreat = if write_oracle {
        Some(open_writer(&oracle_dir.join("oracle_treatment.parquet"), s_otreat.clone())?)
    } else {
        None
    };
    let mut w_ocoded = if write_oracle {
        Some(open_writer(&oracle_dir.join("oracle_coded_event.parquet"), s_ocoded.clone())?)
    } else {
        None
    };

    let mut seq = SeqIds::default();
    let mut stats = GenerationStats {
        bio_spec_sha256: bio_sha,
        ..GenerationStats::default()
    };
    let total_n = spec.population.n as i64;
    let chunk_size = spec.chunk_size.max(1) as i64;

    let mut start_pid = 1_i64;
    while start_pid <= total_n {
        let end_pid = (start_pid + chunk_size - 1).min(total_n);

        // Simulate persons in this chunk in parallel, preserving exact ascending person_id order
        let sim_chunk = || -> Vec<ObservedPerson> {
            (start_pid..=end_pid)
                .into_par_iter()
                .map(|pid| {
                    let mut bio_rng = Pcg64::for_person(spec.seed, pid as u64, StreamDomain::Biology);
                    let mut bio_lab_rng = if spec.dgp_version >= 2 {
                        Pcg64::for_person_feature(
                            spec.seed,
                            pid as u64,
                            StreamDomain::Biology,
                            FeatureTag::BioLabs,
                        )
                    } else {
                        Pcg64::for_person(
                            spec.seed ^ 0x4C41_4253_5F30_3031,
                            pid as u64,
                            StreamDomain::Biology,
                        )
                    };
                    let mut site_rng =
                        Pcg64::for_person(spec.seed, pid as u64, StreamDomain::SiteObservation);
                    let latent = simulate_latent_person(
                        pid,
                        spec,
                        cal_start,
                        cal_end,
                        bg_cloud_size,
                        &nc_pool,
                        &nc_pool_set,
                        &vocab,
                        &mut bio_rng,
                    );
                    project_to_omop(
                        latent,
                        spec,
                        &vocab,
                        cal_start,
                        cal_end,
                        &mut bio_lab_rng,
                        &mut site_rng,
                    )
                })
                .collect()
        };

        let chunk_persons = match &custom_pool {
            Some(pool) => pool.install(sim_chunk),
            None => sim_chunk(),
        };

        // Flush this chunk into Parquet writers in parallel with deterministic sequential IDs
        let pid_offset = spec.population.person_id_offset;
        let allow_i64 = spec.allow_int64_keys;
        let mut do_flush = || {
            flush_chunk(
                is_v55,
                is_v3,
                capture_race_eth,
                pid_offset,
                allow_i64,
                &chunk_persons,
                &mut seq,
                &mut stats,
                (&s_person, &mut w_person),
                (&s_obs_p, &mut w_obs_p),
                (&s_death, &mut w_death),
                (&s_visit, &mut w_visit),
                (&s_vdet, &mut w_vdet),
                (&s_cond, &mut w_cond),
                (&s_cera, &mut w_cera),
                (&s_drug, &mut w_drug),
                (&s_dera, &mut w_dera),
                (&s_meas, &mut w_meas),
                (&s_obs, &mut w_obs),
                (&s_proc, &mut w_proc),
                (&s_payer, &mut w_payer),
                (&s_operson, w_operson.as_mut()),
                (&s_oonset, w_oonset.as_mut()),
                (&s_otreat, w_otreat.as_mut()),
                (&s_ocoded, w_ocoded.as_mut()),
            )
        };
        match &custom_pool {
            Some(pool) => pool.install(do_flush)?,
            None => do_flush()?,
        }

        start_pid = end_pid + 1;
    }

    // Close all Parquet writers cleanly
    for (name, res) in [
        ("person", w_person.close()),
        ("observation_period", w_obs_p.close()),
        ("death", w_death.close()),
        ("visit_occurrence", w_visit.close()),
        ("visit_detail", w_vdet.close()),
        ("condition_occurrence", w_cond.close()),
        ("condition_era", w_cera.close()),
        ("drug_exposure", w_drug.close()),
        ("drug_era", w_dera.close()),
        ("measurement", w_meas.close()),
        ("observation", w_obs.close()),
        ("procedure_occurrence", w_proc.close()),
        ("payer_plan_period", w_payer.close()),
    ] {
        res.map_err(|e| format!("failed closing {name}.parquet: {e}"))?;
    }
    if let Some(w) = w_operson {
        w.close().map_err(|e| format!("failed closing oracle_person.parquet: {e}"))?;
    }
    if let Some(w) = w_oonset {
        w.close().map_err(|e| format!("failed closing oracle_disease_onset.parquet: {e}"))?;
    }
    if let Some(w) = w_otreat {
        w.close().map_err(|e| format!("failed closing oracle_treatment.parquet: {e}"))?;
    }
    if let Some(w) = w_ocoded {
        w.close().map_err(|e| format!("failed closing oracle_coded_event.parquet: {e}"))?;
    }

    Ok(stats)
}

#[allow(clippy::too_many_arguments)]
fn flush_chunk(
    is_v55: bool,
    is_v3: bool,
    capture_race_eth: bool,
    pid_offset: i64,
    allow_int64_keys: bool,
    persons: &[ObservedPerson],
    seq: &mut SeqIds,
    stats: &mut GenerationStats,
    person_out: (&SchemaRef, &mut ArrowWriter<File>),
    obs_p_out: (&SchemaRef, &mut ArrowWriter<File>),
    death_out: (&SchemaRef, &mut ArrowWriter<File>),
    visit_out: (&SchemaRef, &mut ArrowWriter<File>),
    vdet_out: (&SchemaRef, &mut ArrowWriter<File>),
    cond_out: (&SchemaRef, &mut ArrowWriter<File>),
    cera_out: (&SchemaRef, &mut ArrowWriter<File>),
    drug_out: (&SchemaRef, &mut ArrowWriter<File>),
    dera_out: (&SchemaRef, &mut ArrowWriter<File>),
    meas_out: (&SchemaRef, &mut ArrowWriter<File>),
    obs_out: (&SchemaRef, &mut ArrowWriter<File>),
    proc_out: (&SchemaRef, &mut ArrowWriter<File>),
    payer_out: (&SchemaRef, &mut ArrowWriter<File>),
    operson_out: (&SchemaRef, Option<&mut ArrowWriter<File>>),
    oonset_out: (&SchemaRef, Option<&mut ArrowWriter<File>>),
    otreat_out: (&SchemaRef, Option<&mut ArrowWriter<File>>),
    ocoded_out: (&SchemaRef, Option<&mut ArrowWriter<File>>),
) -> Result<(), String> {
    let n = persons.len();
    let n_op: usize = persons.iter().map(|p| p.obs_periods.len()).sum();
    let n_pp: usize = persons
        .iter()
        .map(|p| if p.emit_payer_plan { p.obs_periods.len() } else { 0 })
        .sum();
    let n_v: usize = persons.iter().map(|p| p.visits.len()).sum();
    let n_vd: usize = persons.iter().map(|p| p.visit_details.len()).sum();
    let n_c: usize = persons.iter().map(|p| p.conditions.len()).sum();
    let n_ce: usize = persons.iter().map(|p| p.condition_eras.len()).sum();
    let n_dr: usize = persons.iter().map(|p| p.drugs.len()).sum();
    let n_de: usize = persons.iter().map(|p| p.drug_eras.len()).sum();
    let n_m: usize = persons.iter().map(|p| p.measurements.len()).sum();
    let n_o: usize = persons.iter().map(|p| p.observations.len()).sum();
    let n_pr: usize = persons.iter().map(|p| p.procedures.len()).sum();

    seq.preflight_chunk(
        allow_int64_keys,
        n_op,
        n_pp,
        n_v,
        n_vd,
        n_c,
        n_ce,
        n_dr,
        n_de,
        n_m,
        n_o,
        n_pr,
    )?;

    let mut fmt_buf = String::with_capacity(32);

    // Person builders
    let mut p_id = Int64Builder::with_capacity(n);
    let mut p_gen = Int32Builder::with_capacity(n);
    let mut p_yob = Int32Builder::with_capacity(n);
    let mut p_mob = Int32Builder::with_capacity(n);
    let mut p_dob = Int32Builder::with_capacity(n);
    let mut p_bdt = TimestampMicrosecondBuilder::with_capacity(n);
    let mut p_race = Int32Builder::with_capacity(n);
    let mut p_eth = Int32Builder::with_capacity(n);
    let mut p_loc = Int64Builder::with_capacity(n);
    let mut p_prov = Int64Builder::with_capacity(n);
    let mut p_cs = Int64Builder::with_capacity(n);
    let mut p_src = StringBuilder::with_capacity(n, n * 10);
    let mut p_gsrc = StringBuilder::with_capacity(n, n);
    let mut p_gsrc_id = Int32Builder::with_capacity(n);
    let mut p_rsrc = StringBuilder::with_capacity(n, n * 6);
    let mut p_rsrc_id = Int32Builder::with_capacity(n);
    let mut p_esrc = StringBuilder::with_capacity(n, n * 12);
    let mut p_esrc_id = Int32Builder::with_capacity(n);

    // Obs period & payer builders
    let mut op_id = Int64Builder::with_capacity(n_op);
    let mut op_pid = Int64Builder::with_capacity(n_op);
    let mut op_s = Date32Builder::with_capacity(n_op);
    let mut op_e = Date32Builder::with_capacity(n_op);
    let mut op_t = Int32Builder::with_capacity(n_op);

    let mut pp_id = Int64Builder::with_capacity(n_op);
    let mut pp_pid = Int64Builder::with_capacity(n_op);
    let mut pp_s = Date32Builder::with_capacity(n_op);
    let mut pp_e = Date32Builder::with_capacity(n_op);
    let mut pp_pc = Int32Builder::with_capacity(n_op);
    let mut pp_ps = StringBuilder::with_capacity(n_op, n_op * 11);
    let mut pp_psc = Int32Builder::with_capacity(n_op);
    let mut pp_plc = Int32Builder::with_capacity(n_op);
    let mut pp_pls = StringBuilder::with_capacity(n_op, n_op * 13);
    let mut pp_plsc = Int32Builder::with_capacity(n_op);
    let mut pp_sc = Int32Builder::with_capacity(n_op);
    let mut pp_ss = StringBuilder::with_capacity(n_op, 0);
    let mut pp_ssc = Int32Builder::with_capacity(n_op);
    let mut pp_fam = StringBuilder::with_capacity(n_op, 0);
    let mut pp_stc = Int32Builder::with_capacity(n_op);
    let mut pp_sts = StringBuilder::with_capacity(n_op, 0);
    let mut pp_stsc = Int32Builder::with_capacity(n_op);

    // Death builders
    let mut d_pid = Int64Builder::new();
    let mut d_date = Date32Builder::new();
    let mut d_dt = TimestampMicrosecondBuilder::new();
    let mut d_type = Int32Builder::new();
    let mut d_cause = Int32Builder::new();
    let mut d_csrc = StringBuilder::new();
    let mut d_csrc_id = Int32Builder::new();

    // Visit & visit_detail builders
    let mut v_id = Int64Builder::with_capacity(n_v);
    let mut v_pid = Int64Builder::with_capacity(n_v);
    let mut v_cid = Int32Builder::with_capacity(n_v);
    let mut v_sd = Date32Builder::with_capacity(n_v);
    let mut v_sdt = TimestampMicrosecondBuilder::with_capacity(n_v);
    let mut v_ed = Date32Builder::with_capacity(n_v);
    let mut v_edt = TimestampMicrosecondBuilder::with_capacity(n_v);
    let mut v_type = Int32Builder::with_capacity(n_v);
    let mut v_prov = Int64Builder::with_capacity(n_v);
    let mut v_cs = Int64Builder::with_capacity(n_v);
    let mut v_src = StringBuilder::with_capacity(n_v, n_v * 5);
    let mut v_src_id = Int32Builder::with_capacity(n_v);
    let mut v_adm_id = Int32Builder::with_capacity(n_v);
    let mut v_adm_src = StringBuilder::with_capacity(n_v, 0);
    let mut v_dis_id = Int32Builder::with_capacity(n_v);
    let mut v_dis_src = StringBuilder::with_capacity(n_v, 0);
    let mut v_prev = Int64Builder::with_capacity(n_v);

    let mut vd_id = Int64Builder::with_capacity(n_vd);
    let mut vd_pid = Int64Builder::with_capacity(n_vd);
    let mut vd_cid = Int32Builder::with_capacity(n_vd);
    let mut vd_sd = Date32Builder::with_capacity(n_vd);
    let mut vd_sdt = TimestampMicrosecondBuilder::with_capacity(n_vd);
    let mut vd_ed = Date32Builder::with_capacity(n_vd);
    let mut vd_edt = TimestampMicrosecondBuilder::with_capacity(n_vd);
    let mut vd_type = Int32Builder::with_capacity(n_vd);
    let mut vd_prov = Int64Builder::with_capacity(n_vd);
    let mut vd_cs = Int64Builder::with_capacity(n_vd);
    let mut vd_src = StringBuilder::with_capacity(n_vd, n_vd * 7);
    let mut vd_src_id = Int32Builder::with_capacity(n_vd);
    let mut vd_adm_id = Int32Builder::with_capacity(n_vd);
    let mut vd_adm_src = StringBuilder::with_capacity(n_vd, 0);
    let mut vd_dis_src = StringBuilder::with_capacity(n_vd, 0);
    let mut vd_dis_id = Int32Builder::with_capacity(n_vd);
    let mut vd_prev = Int64Builder::with_capacity(n_vd);
    let mut vd_parent = Int64Builder::with_capacity(n_vd);
    let mut vd_vo_id = Int64Builder::with_capacity(n_vd);

    // Condition & condition_era builders
    let mut c_id = Int64Builder::with_capacity(n_c);
    let mut c_pid = Int64Builder::with_capacity(n_c);
    let mut c_cid = Int32Builder::with_capacity(n_c);
    let mut c_sd = Date32Builder::with_capacity(n_c);
    let mut c_sdt = TimestampMicrosecondBuilder::with_capacity(n_c);
    let mut c_ed = Date32Builder::with_capacity(n_c);
    let mut c_edt = TimestampMicrosecondBuilder::with_capacity(n_c);
    let mut c_type = Int32Builder::with_capacity(n_c);
    let mut c_stat = Int32Builder::with_capacity(n_c);
    let mut c_stop = StringBuilder::with_capacity(n_c, 0);
    let mut c_prov = Int64Builder::with_capacity(n_c);
    let mut c_vo = Int64Builder::with_capacity(n_c);
    let mut c_vd = Int64Builder::with_capacity(n_c);
    let mut c_src = StringBuilder::with_capacity(n_c, n_c * 7);
    let mut c_src_id = Int32Builder::with_capacity(n_c);
    let mut c_stsrc = StringBuilder::with_capacity(n_c, n_c * 9);

    let mut ce_id = Int64Builder::with_capacity(n_ce);
    let mut ce_pid = Int64Builder::with_capacity(n_ce);
    let mut ce_cid = Int32Builder::with_capacity(n_ce);
    let mut ce_sd = Date32Builder::with_capacity(n_ce);
    let mut ce_ed = Date32Builder::with_capacity(n_ce);
    let mut ce_cnt = Int32Builder::with_capacity(n_ce);

    // Drug & drug_era builders
    let mut dr_id = Int64Builder::with_capacity(n_dr);
    let mut dr_pid = Int64Builder::with_capacity(n_dr);
    let mut dr_cid = Int32Builder::with_capacity(n_dr);
    let mut dr_sd = Date32Builder::with_capacity(n_dr);
    let mut dr_sdt = TimestampMicrosecondBuilder::with_capacity(n_dr);
    let mut dr_ed = Date32Builder::with_capacity(n_dr);
    let mut dr_edt = TimestampMicrosecondBuilder::with_capacity(n_dr);
    let mut dr_ved = Date32Builder::with_capacity(n_dr);
    let mut dr_type = Int32Builder::with_capacity(n_dr);
    let mut dr_stop = StringBuilder::with_capacity(n_dr, 0);
    let mut dr_ref = Int32Builder::with_capacity(n_dr);
    let mut dr_qty = Float64Builder::with_capacity(n_dr);
    let mut dr_ds = Int32Builder::with_capacity(n_dr);
    let mut dr_sig = StringBuilder::with_capacity(n_dr, 0);
    let mut dr_route = Int32Builder::with_capacity(n_dr);
    let mut dr_lot = StringBuilder::with_capacity(n_dr, 0);
    let mut dr_prov = Int64Builder::with_capacity(n_dr);
    let mut dr_vo = Int64Builder::with_capacity(n_dr);
    let mut dr_vd = Int64Builder::with_capacity(n_dr);
    let mut dr_src = StringBuilder::with_capacity(n_dr, n_dr * 10);
    let mut dr_src_id = Int32Builder::with_capacity(n_dr);
    let mut dr_rsrc = StringBuilder::with_capacity(n_dr, 0);
    let mut dr_dsrc = StringBuilder::with_capacity(n_dr, 0);

    let mut de_id = Int64Builder::with_capacity(n_de);
    let mut de_pid = Int64Builder::with_capacity(n_de);
    let mut de_cid = Int32Builder::with_capacity(n_de);
    let mut de_sd = Date32Builder::with_capacity(n_de);
    let mut de_ed = Date32Builder::with_capacity(n_de);
    let mut de_cnt = Int32Builder::with_capacity(n_de);
    let mut de_gap = Int32Builder::with_capacity(n_de);

    // Measurement builders
    let mut m_id = Int64Builder::with_capacity(n_m);
    let mut m_pid = Int64Builder::with_capacity(n_m);
    let mut m_cid = Int32Builder::with_capacity(n_m);
    let mut m_d = Date32Builder::with_capacity(n_m);
    let mut m_dt = TimestampMicrosecondBuilder::with_capacity(n_m);
    let mut m_time = StringBuilder::with_capacity(n_m, n_m * 8);
    let mut m_type = Int32Builder::with_capacity(n_m);
    let mut m_op = Int32Builder::with_capacity(n_m);
    let mut m_val = Float64Builder::with_capacity(n_m);
    let mut m_vcid = Int32Builder::with_capacity(n_m);
    let mut m_uid = Int32Builder::with_capacity(n_m);
    let mut m_rl = Float64Builder::with_capacity(n_m);
    let mut m_rh = Float64Builder::with_capacity(n_m);
    let mut m_prov = Int64Builder::with_capacity(n_m);
    let mut m_vo = Int64Builder::with_capacity(n_m);
    let mut m_vd = Int64Builder::with_capacity(n_m);
    let mut m_src = StringBuilder::with_capacity(n_m, n_m * 7);
    let mut m_src_id = Int32Builder::with_capacity(n_m);
    let mut m_usrc = StringBuilder::with_capacity(n_m, n_m * 6);
    let mut m_usrc_id = Int32Builder::with_capacity(n_m);
    let mut m_vsrc = StringBuilder::with_capacity(n_m, n_m * 6);
    let mut m_vsrc_id = Int32Builder::with_capacity(if is_v55 { n_m } else { 0 });
    let mut m_ev_id = Int64Builder::with_capacity(n_m);
    let mut m_ev_fid = Int32Builder::with_capacity(n_m);

    // Observation builders
    let mut o_id = Int64Builder::with_capacity(n_o);
    let mut o_pid = Int64Builder::with_capacity(n_o);
    let mut o_cid = Int32Builder::with_capacity(n_o);
    let mut o_d = Date32Builder::with_capacity(n_o);
    let mut o_dt = TimestampMicrosecondBuilder::with_capacity(n_o);
    let mut o_type = Int32Builder::with_capacity(n_o);
    let mut o_vnum = Float64Builder::with_capacity(n_o);
    let mut o_vstr = StringBuilder::with_capacity(n_o, n_o * 12);
    let mut o_vcid = Int32Builder::with_capacity(n_o);
    let mut o_vdate = Date32Builder::with_capacity(if is_v55 { n_o } else { 0 });
    let mut o_qcid = Int32Builder::with_capacity(n_o);
    let mut o_uid = Int32Builder::with_capacity(n_o);
    let mut o_prov = Int64Builder::with_capacity(n_o);
    let mut o_vo = Int64Builder::with_capacity(n_o);
    let mut o_vd = Int64Builder::with_capacity(n_o);
    let mut o_src = StringBuilder::with_capacity(n_o, n_o * 10);
    let mut o_src_id = Int32Builder::with_capacity(n_o);
    let mut o_usrc = StringBuilder::with_capacity(n_o, 0);
    let mut o_usrc_id = Int32Builder::with_capacity(if is_v55 { n_o } else { 0 });
    let mut o_qsrc = StringBuilder::with_capacity(n_o, 0);
    let mut o_vsrc = StringBuilder::with_capacity(n_o, n_o * 12);
    let mut o_vsrc_id = Int32Builder::with_capacity(if is_v55 { n_o } else { 0 });
    let mut o_ev_id = Int64Builder::with_capacity(n_o);
    let mut o_ev_fid = Int32Builder::with_capacity(n_o);

    // Procedure builders
    let mut pr_id = Int64Builder::with_capacity(n_pr);
    let mut pr_pid = Int64Builder::with_capacity(n_pr);
    let mut pr_cid = Int32Builder::with_capacity(n_pr);
    let mut pr_sd = Date32Builder::with_capacity(n_pr);
    let mut pr_sdt = TimestampMicrosecondBuilder::with_capacity(n_pr);
    let mut pr_ed = Date32Builder::with_capacity(n_pr);
    let mut pr_edt = TimestampMicrosecondBuilder::with_capacity(n_pr);
    let mut pr_type = Int32Builder::with_capacity(n_pr);
    let mut pr_mod = Int32Builder::with_capacity(n_pr);
    let mut pr_qty = Int32Builder::with_capacity(n_pr);
    let mut pr_prov = Int64Builder::with_capacity(n_pr);
    let mut pr_vo = Int64Builder::with_capacity(n_pr);
    let mut pr_vd = Int64Builder::with_capacity(n_pr);
    let mut pr_src = StringBuilder::with_capacity(n_pr, n_pr * 12);
    let mut pr_src_id = Int32Builder::with_capacity(n_pr);
    let mut pr_msrc = StringBuilder::with_capacity(n_pr, 0);

    // Oracle builders
    let write_oracle = operson_out.1.is_some();
    let mut orp_pid = Int64Builder::new();
    let mut orp_gen = Int32Builder::new();
    let mut orp_bd = Date32Builder::new();
    let mut orp_dd = Date32Builder::new();
    let mut orp_u1 = Float64Builder::new();
    let mut orp_u2 = Float64Builder::new();
    let mut orp_u3 = Float64Builder::new();
    let mut orp_u4 = Float64Builder::new();
    let mut orp_u5 = Float64Builder::new();
    let mut orp_uu = Float64Builder::new();
    let mut orp_dep = Float64Builder::new();
    let mut orp_cs = Float64Builder::new();
    let mut orp_pdc = Float64Builder::new();
    let mut orp_prov = Int64Builder::new();
    let mut orp_iv = Float64Builder::new();
    let mut orp_iv_ac = Float64Builder::new();
    let mut orp_iv_dm = Float64Builder::new();
    let mut orp_uu2 = Float64Builder::new();
    let mut orp_uu3 = Float64Builder::new();
    let mut orp_uu4 = Float64Builder::new();

    let mut oro_pid = Int64Builder::new();
    let mut oro_pw = StringBuilder::new();
    let mut oro_cid = Int32Builder::new();
    let mut oro_td = Date32Builder::new();
    let mut oro_od = Date32Builder::new();
    let mut oro_rd = Date32Builder::new();

    let mut ort_pid = Int64Builder::new();
    let mut ort_pw = StringBuilder::new();
    let mut ort_did = Int32Builder::new();
    let mut ort_iid = Int32Builder::new();
    let mut ort_day = Date32Builder::new();
    let mut ort_stop = Date32Builder::new();
    let mut ort_prop = Float64Builder::new();
    let mut ort_hr = Float64Builder::new();

    let emit_ocoded = ocoded_out.1.is_some();
    let mut orc_cid_pk = Int64Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_pid = Int64Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_cid = Int32Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_anc = Int32Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_sd = Date32Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_tp = BooleanBuilder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_mod = Date32Builder::with_capacity(if emit_ocoded { n_c } else { 0 });
    let mut orc_sk = StringBuilder::with_capacity(if emit_ocoded { n_c } else { 0 }, 0);

    let mut visit_global_ids: Vec<i64> = Vec::new();
    let mut vdet_global_ids: Vec<i64> = Vec::new();

    for obs in persons {
        let lp = &obs.latent;
        let pid = lp.person_id + pid_offset;

        if !obs.obs_periods.is_empty() {
            let (yob, mob, dob) = days_to_ymd(lp.birth_day);

            p_id.append_value(pid);
            p_gen.append_value(lp.gender_concept_id);
            p_yob.append_value(yob);
            p_mob.append_value(mob as i32);
            p_dob.append_value(dob as i32);
            p_bdt.append_value(days_to_timestamp_us(lp.birth_day, 0));
            let eff_race = if capture_race_eth {
                lp.race_concept_id
            } else {
                0
            };
            let eff_eth = if capture_race_eth {
                lp.ethnicity_concept_id
            } else {
                0
            };
            p_race.append_value(eff_race);
            p_eth.append_value(eff_eth);
            p_loc.append_value(lp.location_id);
            p_prov.append_value(lp.provider_id);
            p_cs.append_value(lp.care_site_id);
            fmt_buf.clear();
            let _ = write!(&mut fmt_buf, "P{pid:09}");
            p_src.append_value(&fmt_buf);
            p_gsrc.append_value(if lp.gender_concept_id == 8532 { "F" } else { "M" });
            p_gsrc_id.append_null();
            p_rsrc.append_value(match eff_race {
                8527 => "R8527",
                8516 => "R8516",
                8515 => "R8515",
                8557 => "R8557",
                8657 => "R8657",
                _ => "R0",
            });
            p_rsrc_id.append_null();
            p_esrc.append_value(match eff_eth {
                38003563 => "Hispanic",
                38003564 => "Not Hispanic",
                _ => "Unknown",
            });
            p_esrc_id.append_null();
            stats.persons += 1;
        }

        for p in &obs.obs_periods {
            seq.obs_period += 1;
            op_id.append_value(seq.obs_period);
            op_pid.append_value(pid);
            op_s.append_value(p.start_day);
            op_e.append_value(p.end_day);
            op_t.append_value(p.period_type_concept_id);
            stats.observation_periods += 1;

            if obs.emit_payer_plan {
                seq.payer_plan += 1;
                pp_id.append_value(seq.payer_plan);
                pp_pid.append_value(pid);
                pp_s.append_value(p.start_day);
                pp_e.append_value(p.end_day);
                pp_pc.append_null();
                pp_ps.append_value("SYNTH_PAYER");
                pp_psc.append_null();
                pp_plc.append_null();
                pp_pls.append_value("STANDARD_PLAN");
                pp_plsc.append_null();
                pp_sc.append_null();
                pp_ss.append_null();
                pp_ssc.append_null();
                pp_fam.append_null();
                pp_stc.append_null();
                pp_sts.append_null();
                pp_stsc.append_null();
                stats.payer_plan_periods += 1;
            }
        }

        if let Some(dd) = obs.observed_death_day {
            d_pid.append_value(pid);
            d_date.append_value(dd);
            // Stamp end-of-day (23:59:59) so same-day inpatient/clinical events never exceed death_datetime
            d_dt.append_value(days_to_timestamp_us(dd, 86_399));
            d_type.append_value(TYPE_DEATH_CERT);
            d_cause.append_null();
            d_csrc.append_null();
            d_csrc_id.append_null();
            stats.deaths += 1;
        }

        visit_global_ids.clear();
        let mut prev_vo: Option<i64> = None;
        for v in &obs.visits {
            seq.visit += 1;
            let gid = seq.visit;
            visit_global_ids.push(gid);
            v_id.append_value(gid);
            v_pid.append_value(pid);
            v_cid.append_value(v.visit_concept_id);
            v_sd.append_value(v.start_day);
            v_sdt.append_value(days_to_timestamp_us(v.start_day, i64::from(v.start_sec)));
            v_ed.append_value(v.end_day);
            v_edt.append_value(days_to_timestamp_us(v.end_day, i64::from(v.end_sec)));
            v_type.append_value(v.visit_type_concept_id);
            v_prov.append_value(v.provider_id);
            v_cs.append_value(v.care_site_id);
            v_src.append_value(match v.visit_concept_id {
                9201 => "V9201",
                9202 => "V9202",
                9203 => "V9203",
                32037 => "V32037",
                _ => "V0",
            });
            v_src_id.append_null();
            v_adm_id.append_null();
            v_adm_src.append_null();
            v_dis_id.append_null();
            v_dis_src.append_null();
            v_prev.append_option(prev_vo);
            prev_vo = Some(gid);
            stats.visits += 1;
        }

        vdet_global_ids.clear();
        let mut prev_vd: Option<i64> = None;
        for vd in &obs.visit_details {
            seq.visit_detail += 1;
            let gid = seq.visit_detail;
            vdet_global_ids.push(gid);
            vd_id.append_value(gid);
            vd_pid.append_value(pid);
            vd_cid.append_value(vd.visit_detail_concept_id);
            vd_sd.append_value(vd.start_day);
            vd_sdt.append_value(days_to_timestamp_us(vd.start_day, i64::from(vd.start_sec)));
            vd_ed.append_value(vd.end_day);
            vd_edt.append_value(days_to_timestamp_us(vd.end_day, i64::from(vd.end_sec)));
            vd_type.append_value(vd.visit_detail_type_concept_id);
            vd_prov.append_value(vd.provider_id);
            vd_cs.append_value(vd.care_site_id);
            vd_src.append_value(match vd.visit_detail_concept_id {
                9201 => "VD9201",
                32037 => "VD32037",
                _ => "VD0",
            });
            vd_src_id.append_null();
            vd_adm_id.append_null();
            vd_adm_src.append_null();
            vd_dis_src.append_null();
            vd_dis_id.append_null();
            vd_prev.append_option(prev_vd);
            vd_parent.append_null();
            vd_vo_id.append_value(visit_global_ids[vd.visit_local_idx]);
            prev_vd = Some(gid);
            stats.visit_details += 1;
        }

        for c in &obs.conditions {
            seq.condition += 1;
            c_id.append_value(seq.condition);
            c_pid.append_value(pid);
            c_cid.append_value(c.concept_id);
            c_sd.append_value(c.start_day);
            c_sdt.append_value(days_to_timestamp_us(c.start_day, 36_000));
            c_ed.append_value(c.end_day);
            c_edt.append_value(days_to_timestamp_us(c.end_day, 54_000));
            c_type.append_value(c.type_concept_id);
            c_stat.append_value(c.status_concept_id);
            c_stop.append_null();
            c_prov.append_value(c.provider_id);
            c_vo.append_value(visit_global_ids[c.visit_local_idx]);
            c_vd.append_option(c.visit_detail_local_idx.map(|idx| vdet_global_ids[idx]));
            c_src.append_value(c.source_value.as_ref());
            if c.source_concept_id != 0 {
                c_src_id.append_value(c.source_concept_id);
            } else {
                c_src_id.append_null();
            }
            c_stsrc.append_value(if c.status_concept_id == 32902 { "PRIMARY" } else { "SECONDARY" });
            if emit_ocoded {
                orc_cid_pk.append_value(seq.condition);
                orc_pid.append_value(pid);
                orc_cid.append_value(c.concept_id);
                orc_anc.append_value(c.target_anchor_concept_id);
                orc_sd.append_value(c.start_day);
                orc_tp.append_value(c.is_tp);
                orc_mod.append_option(c.matched_onset_day);
                orc_sk.append_value(c.source_kind);
            }
            stats.conditions += 1;
        }

        for ce in &obs.condition_eras {
            seq.condition_era += 1;
            ce_id.append_value(seq.condition_era);
            ce_pid.append_value(pid);
            ce_cid.append_value(ce.concept_id);
            ce_sd.append_value(ce.start_day);
            ce_ed.append_value(ce.end_day);
            ce_cnt.append_value(ce.occurrence_count);
            stats.condition_eras += 1;
        }

        for dr in &obs.drugs {
            seq.drug += 1;
            dr_id.append_value(seq.drug);
            dr_pid.append_value(pid);
            dr_cid.append_value(dr.concept_id);
            dr_sd.append_value(dr.start_day);
            dr_sdt.append_value(days_to_timestamp_us(dr.start_day, 36_000));
            dr_ed.append_value(dr.end_day);
            dr_edt.append_value(days_to_timestamp_us(dr.end_day, 54_000));
            dr_ved.append_value(dr.end_day);
            dr_type.append_value(dr.type_concept_id);
            dr_stop.append_null();
            dr_ref.append_value(dr.refills);
            dr_qty.append_value(dr.quantity);
            dr_ds.append_value(dr.days_supply);
            dr_sig.append_null();
            dr_route.append_null();
            dr_lot.append_null();
            dr_prov.append_value(dr.provider_id);
            dr_vo.append_option(dr.visit_local_idx.map(|idx| visit_global_ids[idx]));
            dr_vd.append_option(dr.visit_detail_local_idx.map(|idx| vdet_global_ids[idx]));
            fmt_buf.clear();
            let _ = write!(&mut fmt_buf, "RX{}", dr.concept_id);
            dr_src.append_value(&fmt_buf);
            dr_src_id.append_value(dr.concept_id);
            dr_rsrc.append_null();
            dr_dsrc.append_null();
            stats.drugs += 1;
        }

        for de in &obs.drug_eras {
            seq.drug_era += 1;
            de_id.append_value(seq.drug_era);
            de_pid.append_value(pid);
            de_cid.append_value(de.ingredient_concept_id);
            de_sd.append_value(de.start_day);
            de_ed.append_value(de.end_day);
            de_cnt.append_value(de.exposure_count);
            de_gap.append_value(de.gap_days);
            stats.drug_eras += 1;
        }

        for m in &obs.measurements {
            seq.measurement += 1;
            m_id.append_value(seq.measurement);
            m_pid.append_value(pid);
            m_cid.append_value(m.concept_id);
            m_d.append_value(m.day);
            m_dt.append_value(days_to_timestamp_us(m.day, i64::from(m.time_of_day_sec)));
            let hh = m.time_of_day_sec / 3_600;
            let mm = (m.time_of_day_sec % 3_600) / 60;
            let ss = m.time_of_day_sec % 60;
            fmt_buf.clear();
            let _ = write!(&mut fmt_buf, "{hh:02}:{mm:02}:{ss:02}");
            m_time.append_value(&fmt_buf);
            m_type.append_value(m.type_concept_id);
            m_op.append_null();
            m_val.append_option(m.value_as_number);
            m_vcid.append_null();
            m_uid.append_option(m.unit_concept_id);
            m_rl.append_option(m.range_low);
            m_rh.append_option(m.range_high);
            m_prov.append_value(m.provider_id);
            m_vo.append_value(visit_global_ids[m.visit_local_idx]);
            m_vd.append_option(m.visit_detail_local_idx.map(|idx| vdet_global_ids[idx]));
            m_src.append_value(m.source_value);
            m_src_id.append_value(m.concept_id);
            m_usrc.append_option(m.unit_source_value);
            m_usrc_id.append_option(m.unit_concept_id);
            match m.value_as_number {
                Some(v) => {
                    let scaled = (v * 100.0).round() as i64;
                    let whole = scaled / 100;
                    let frac = (scaled % 100).abs();
                    fmt_buf.clear();
                    let _ = write!(&mut fmt_buf, "{whole}.{frac:02}");
                    m_vsrc.append_value(&fmt_buf);
                }
                None => m_vsrc.append_null(),
            }
            if is_v55 {
                m_vsrc_id.append_null();
            }
            m_ev_id.append_null();
            m_ev_fid.append_null();
            stats.measurements += 1;
        }

        for o in &obs.observations {
            seq.observation += 1;
            o_id.append_value(seq.observation);
            o_pid.append_value(pid);
            o_cid.append_value(o.concept_id);
            o_d.append_value(o.day);
            o_dt.append_value(days_to_timestamp_us(o.day, 36_000));
            o_type.append_value(o.type_concept_id);
            o_vnum.append_option(o.value_as_number);
            o_vstr.append_option(o.value_as_string);
            o_vcid.append_option(o.value_as_concept_id);
            if is_v55 {
                o_vdate.append_null();
            }
            o_qcid.append_null();
            o_uid.append_null();
            o_prov.append_value(o.provider_id);
            o_vo.append_value(visit_global_ids[o.visit_local_idx]);
            o_vd.append_null();
            fmt_buf.clear();
            let _ = write!(&mut fmt_buf, "OBS{}", o.concept_id);
            o_src.append_value(&fmt_buf);
            o_src_id.append_value(o.concept_id);
            o_usrc.append_null();
            if is_v55 {
                o_usrc_id.append_null();
            }
            o_qsrc.append_null();
            o_vsrc.append_option(o.value_as_string);
            if is_v55 {
                o_vsrc_id.append_option(o.value_as_concept_id);
            }
            o_ev_id.append_null();
            o_ev_fid.append_null();
            stats.observations += 1;
        }

        for pr in &obs.procedures {
            seq.procedure += 1;
            pr_id.append_value(seq.procedure);
            pr_pid.append_value(pid);
            pr_cid.append_value(pr.concept_id);
            pr_sd.append_value(pr.start_day);
            pr_sdt.append_value(days_to_timestamp_us(pr.start_day, 36_000));
            pr_ed.append_value(pr.end_day);
            pr_edt.append_value(days_to_timestamp_us(pr.end_day, 43_200));
            pr_type.append_value(pr.type_concept_id);
            pr_mod.append_null();
            pr_qty.append_value(1);
            pr_prov.append_value(pr.provider_id);
            pr_vo.append_value(visit_global_ids[pr.visit_local_idx]);
            pr_vd.append_null();
            fmt_buf.clear();
            let _ = write!(&mut fmt_buf, "PROC{}", pr.concept_id);
            pr_src.append_value(&fmt_buf);
            pr_src_id.append_value(pr.concept_id);
            pr_msrc.append_null();
            stats.procedures += 1;
        }

        if write_oracle {
            orp_pid.append_value(pid);
            orp_gen.append_value(lp.gender_concept_id);
            orp_bd.append_value(lp.birth_day);
            orp_dd.append_option(lp.true_death_day);
            orp_u1.append_value(lp.u[0]);
            orp_u2.append_value(lp.u[1]);
            orp_u3.append_value(lp.u[2]);
            orp_u4.append_value(lp.u[3]);
            orp_u5.append_value(lp.u[4]);
            orp_uu.append_value(lp.u_unobs);
            orp_dep.append_value(lp.deprivation);
            orp_cs.append_value(lp.care_seeking);
            orp_pdc.append_value(lp.adherence_pdc);
            orp_prov.append_value(lp.provider_id);
            orp_iv.append_value(lp.provider_iv);
            orp_iv_ac.append_value(lp.provider_iv_anticoag);
            orp_iv_dm.append_value(lp.provider_iv_dm);
            if is_v3 {
                orp_uu2.append_value(lp.u_unobs_extra[0]);
                orp_uu3.append_value(lp.u_unobs_extra[1]);
                orp_uu4.append_value(lp.u_unobs_extra[2]);
            }

            for oo in &obs.oracle_onsets {
                oro_pid.append_value(pid);
                oro_pw.append_value(oo.pathway.as_ref());
                oro_cid.append_value(oo.concept_id);
                oro_td.append_value(oo.true_onset_day);
                oro_od.append_option(oo.first_observed_day);
                oro_rd.append_value(oo.recognition_day);
            }
            for ot in &obs.oracle_treatments {
                ort_pid.append_value(pid);
                ort_pw.append_value(ot.pathway.as_ref());
                ort_did.append_value(ot.drug_concept_id);
                ort_iid.append_value(ot.ingredient_concept_id);
                ort_day.append_value(ot.index_day);
                ort_stop.append_value(ot.stop_day);
                ort_prop.append_option(ot.true_propensity);
                ort_hr.append_value(ot.true_log_hr);
            }
        }
    }

    // Build all RecordBatches and compress/write all 16 Parquet tables concurrently via Rayon
    fn push_job<'a>(
        jobs: &mut Vec<(&'a mut ArrowWriter<File>, RecordBatch)>,
        schema: &SchemaRef,
        w: &'a mut ArrowWriter<File>,
        cols: Vec<ArrayRef>,
    ) -> Result<(), String> {
        let batch = RecordBatch::try_new(schema.clone(), cols).map_err(|e| e.to_string())?;
        if batch.num_rows() > 0 {
            jobs.push((w, batch));
        }
        Ok(())
    }

    let mut jobs: Vec<(&mut ArrowWriter<File>, RecordBatch)> = Vec::with_capacity(16);

    push_job(
        &mut jobs,
        person_out.0,
        person_out.1,
        vec![
            Arc::new(p_id.finish()),
            Arc::new(p_gen.finish()),
            Arc::new(p_yob.finish()),
            Arc::new(p_mob.finish()),
            Arc::new(p_dob.finish()),
            Arc::new(p_bdt.finish()),
            Arc::new(p_race.finish()),
            Arc::new(p_eth.finish()),
            Arc::new(p_loc.finish()),
            Arc::new(p_prov.finish()),
            Arc::new(p_cs.finish()),
            Arc::new(p_src.finish()),
            Arc::new(p_gsrc.finish()),
            Arc::new(p_gsrc_id.finish()),
            Arc::new(p_rsrc.finish()),
            Arc::new(p_rsrc_id.finish()),
            Arc::new(p_esrc.finish()),
            Arc::new(p_esrc_id.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        obs_p_out.0,
        obs_p_out.1,
        vec![
            Arc::new(op_id.finish()),
            Arc::new(op_pid.finish()),
            Arc::new(op_s.finish()),
            Arc::new(op_e.finish()),
            Arc::new(op_t.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        payer_out.0,
        payer_out.1,
        vec![
            Arc::new(pp_id.finish()),
            Arc::new(pp_pid.finish()),
            Arc::new(pp_s.finish()),
            Arc::new(pp_e.finish()),
            Arc::new(pp_pc.finish()),
            Arc::new(pp_ps.finish()),
            Arc::new(pp_psc.finish()),
            Arc::new(pp_plc.finish()),
            Arc::new(pp_pls.finish()),
            Arc::new(pp_plsc.finish()),
            Arc::new(pp_sc.finish()),
            Arc::new(pp_ss.finish()),
            Arc::new(pp_ssc.finish()),
            Arc::new(pp_fam.finish()),
            Arc::new(pp_stc.finish()),
            Arc::new(pp_sts.finish()),
            Arc::new(pp_stsc.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        death_out.0,
        death_out.1,
        vec![
            Arc::new(d_pid.finish()),
            Arc::new(d_date.finish()),
            Arc::new(d_dt.finish()),
            Arc::new(d_type.finish()),
            Arc::new(d_cause.finish()),
            Arc::new(d_csrc.finish()),
            Arc::new(d_csrc_id.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        visit_out.0,
        visit_out.1,
        vec![
            Arc::new(v_id.finish()),
            Arc::new(v_pid.finish()),
            Arc::new(v_cid.finish()),
            Arc::new(v_sd.finish()),
            Arc::new(v_sdt.finish()),
            Arc::new(v_ed.finish()),
            Arc::new(v_edt.finish()),
            Arc::new(v_type.finish()),
            Arc::new(v_prov.finish()),
            Arc::new(v_cs.finish()),
            Arc::new(v_src.finish()),
            Arc::new(v_src_id.finish()),
            Arc::new(v_adm_id.finish()),
            Arc::new(v_adm_src.finish()),
            Arc::new(v_dis_id.finish()),
            Arc::new(v_dis_src.finish()),
            Arc::new(v_prev.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        vdet_out.0,
        vdet_out.1,
        vec![
            Arc::new(vd_id.finish()),
            Arc::new(vd_pid.finish()),
            Arc::new(vd_cid.finish()),
            Arc::new(vd_sd.finish()),
            Arc::new(vd_sdt.finish()),
            Arc::new(vd_ed.finish()),
            Arc::new(vd_edt.finish()),
            Arc::new(vd_type.finish()),
            Arc::new(vd_prov.finish()),
            Arc::new(vd_cs.finish()),
            Arc::new(vd_src.finish()),
            Arc::new(vd_src_id.finish()),
            Arc::new(vd_adm_id.finish()),
            Arc::new(vd_adm_src.finish()),
            Arc::new(vd_dis_src.finish()),
            Arc::new(vd_dis_id.finish()),
            Arc::new(vd_prev.finish()),
            Arc::new(vd_parent.finish()),
            Arc::new(vd_vo_id.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        cond_out.0,
        cond_out.1,
        vec![
            Arc::new(c_id.finish()),
            Arc::new(c_pid.finish()),
            Arc::new(c_cid.finish()),
            Arc::new(c_sd.finish()),
            Arc::new(c_sdt.finish()),
            Arc::new(c_ed.finish()),
            Arc::new(c_edt.finish()),
            Arc::new(c_type.finish()),
            Arc::new(c_stat.finish()),
            Arc::new(c_stop.finish()),
            Arc::new(c_prov.finish()),
            Arc::new(c_vo.finish()),
            Arc::new(c_vd.finish()),
            Arc::new(c_src.finish()),
            Arc::new(c_src_id.finish()),
            Arc::new(c_stsrc.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        cera_out.0,
        cera_out.1,
        vec![
            Arc::new(ce_id.finish()),
            Arc::new(ce_pid.finish()),
            Arc::new(ce_cid.finish()),
            Arc::new(ce_sd.finish()),
            Arc::new(ce_ed.finish()),
            Arc::new(ce_cnt.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        drug_out.0,
        drug_out.1,
        vec![
            Arc::new(dr_id.finish()),
            Arc::new(dr_pid.finish()),
            Arc::new(dr_cid.finish()),
            Arc::new(dr_sd.finish()),
            Arc::new(dr_sdt.finish()),
            Arc::new(dr_ed.finish()),
            Arc::new(dr_edt.finish()),
            Arc::new(dr_ved.finish()),
            Arc::new(dr_type.finish()),
            Arc::new(dr_stop.finish()),
            Arc::new(dr_ref.finish()),
            Arc::new(dr_qty.finish()),
            Arc::new(dr_ds.finish()),
            Arc::new(dr_sig.finish()),
            Arc::new(dr_route.finish()),
            Arc::new(dr_lot.finish()),
            Arc::new(dr_prov.finish()),
            Arc::new(dr_vo.finish()),
            Arc::new(dr_vd.finish()),
            Arc::new(dr_src.finish()),
            Arc::new(dr_src_id.finish()),
            Arc::new(dr_rsrc.finish()),
            Arc::new(dr_dsrc.finish()),
        ],
    )?;

    push_job(
        &mut jobs,
        dera_out.0,
        dera_out.1,
        vec![
            Arc::new(de_id.finish()),
            Arc::new(de_pid.finish()),
            Arc::new(de_cid.finish()),
            Arc::new(de_sd.finish()),
            Arc::new(de_ed.finish()),
            Arc::new(de_cnt.finish()),
            Arc::new(de_gap.finish()),
        ],
    )?;

    let mut meas_cols: Vec<ArrayRef> = vec![
        Arc::new(m_id.finish()),
        Arc::new(m_pid.finish()),
        Arc::new(m_cid.finish()),
        Arc::new(m_d.finish()),
        Arc::new(m_dt.finish()),
        Arc::new(m_time.finish()),
        Arc::new(m_type.finish()),
        Arc::new(m_op.finish()),
        Arc::new(m_val.finish()),
        Arc::new(m_vcid.finish()),
        Arc::new(m_uid.finish()),
        Arc::new(m_rl.finish()),
        Arc::new(m_rh.finish()),
        Arc::new(m_prov.finish()),
        Arc::new(m_vo.finish()),
        Arc::new(m_vd.finish()),
        Arc::new(m_src.finish()),
        Arc::new(m_src_id.finish()),
        Arc::new(m_usrc.finish()),
        Arc::new(m_usrc_id.finish()),
        Arc::new(m_vsrc.finish()),
    ];
    if is_v55 {
        meas_cols.push(Arc::new(m_vsrc_id.finish()));
    }
    meas_cols.push(Arc::new(m_ev_id.finish()));
    meas_cols.push(Arc::new(m_ev_fid.finish()));
    push_job(&mut jobs, meas_out.0, meas_out.1, meas_cols)?;

    let mut obs_cols: Vec<ArrayRef> = vec![
        Arc::new(o_id.finish()),
        Arc::new(o_pid.finish()),
        Arc::new(o_cid.finish()),
        Arc::new(o_d.finish()),
        Arc::new(o_dt.finish()),
        Arc::new(o_type.finish()),
        Arc::new(o_vnum.finish()),
        Arc::new(o_vstr.finish()),
        Arc::new(o_vcid.finish()),
    ];
    if is_v55 {
        obs_cols.push(Arc::new(o_vdate.finish()));
    }
    obs_cols.extend([
        Arc::new(o_qcid.finish()) as ArrayRef,
        Arc::new(o_uid.finish()),
        Arc::new(o_prov.finish()),
        Arc::new(o_vo.finish()),
        Arc::new(o_vd.finish()),
        Arc::new(o_src.finish()),
        Arc::new(o_src_id.finish()),
        Arc::new(o_usrc.finish()),
    ]);
    if is_v55 {
        obs_cols.push(Arc::new(o_usrc_id.finish()));
    }
    obs_cols.extend([
        Arc::new(o_qsrc.finish()) as ArrayRef,
        Arc::new(o_vsrc.finish()),
    ]);
    if is_v55 {
        obs_cols.push(Arc::new(o_vsrc_id.finish()));
    }
    obs_cols.extend([
        Arc::new(o_ev_id.finish()) as ArrayRef,
        Arc::new(o_ev_fid.finish()),
    ]);
    push_job(&mut jobs, obs_out.0, obs_out.1, obs_cols)?;

    push_job(
        &mut jobs,
        proc_out.0,
        proc_out.1,
        vec![
            Arc::new(pr_id.finish()),
            Arc::new(pr_pid.finish()),
            Arc::new(pr_cid.finish()),
            Arc::new(pr_sd.finish()),
            Arc::new(pr_sdt.finish()),
            Arc::new(pr_ed.finish()),
            Arc::new(pr_edt.finish()),
            Arc::new(pr_type.finish()),
            Arc::new(pr_mod.finish()),
            Arc::new(pr_qty.finish()),
            Arc::new(pr_prov.finish()),
            Arc::new(pr_vo.finish()),
            Arc::new(pr_vd.finish()),
            Arc::new(pr_src.finish()),
            Arc::new(pr_src_id.finish()),
            Arc::new(pr_msrc.finish()),
        ],
    )?;

    if let Some(w) = operson_out.1 {
        let mut orp_cols: Vec<ArrayRef> = vec![
            Arc::new(orp_pid.finish()),
            Arc::new(orp_gen.finish()),
            Arc::new(orp_bd.finish()),
            Arc::new(orp_dd.finish()),
            Arc::new(orp_u1.finish()),
            Arc::new(orp_u2.finish()),
            Arc::new(orp_u3.finish()),
            Arc::new(orp_u4.finish()),
            Arc::new(orp_u5.finish()),
            Arc::new(orp_uu.finish()),
            Arc::new(orp_dep.finish()),
            Arc::new(orp_cs.finish()),
            Arc::new(orp_pdc.finish()),
            Arc::new(orp_prov.finish()),
            Arc::new(orp_iv.finish()),
            Arc::new(orp_iv_ac.finish()),
            Arc::new(orp_iv_dm.finish()),
        ];
        if is_v3 {
            orp_cols.push(Arc::new(orp_uu2.finish()));
            orp_cols.push(Arc::new(orp_uu3.finish()));
            orp_cols.push(Arc::new(orp_uu4.finish()));
        }
        push_job(&mut jobs, operson_out.0, w, orp_cols)?;
    }
    if let Some(w) = oonset_out.1 {
        push_job(
            &mut jobs,
            oonset_out.0,
            w,
            vec![
                Arc::new(oro_pid.finish()),
                Arc::new(oro_pw.finish()),
                Arc::new(oro_cid.finish()),
                Arc::new(oro_td.finish()),
                Arc::new(oro_od.finish()),
                Arc::new(oro_rd.finish()),
            ],
        )?;
    }
    if let Some(w) = otreat_out.1 {
        push_job(
            &mut jobs,
            otreat_out.0,
            w,
            vec![
                Arc::new(ort_pid.finish()),
                Arc::new(ort_pw.finish()),
                Arc::new(ort_did.finish()),
                Arc::new(ort_iid.finish()),
                Arc::new(ort_day.finish()),
                Arc::new(ort_stop.finish()),
                Arc::new(ort_prop.finish()),
                Arc::new(ort_hr.finish()),
            ],
        )?;
    }
    if let Some(w) = ocoded_out.1 {
        push_job(
            &mut jobs,
            ocoded_out.0,
            w,
            vec![
                Arc::new(orc_cid_pk.finish()),
                Arc::new(orc_pid.finish()),
                Arc::new(orc_cid.finish()),
                Arc::new(orc_anc.finish()),
                Arc::new(orc_sd.finish()),
                Arc::new(orc_tp.finish()),
                Arc::new(orc_mod.finish()),
                Arc::new(orc_sk.finish()),
            ],
        )?;
    }

    jobs.into_par_iter()
        .try_for_each(|(w, batch)| w.write(&batch).map_err(|e| e.to_string()))?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seq_ids_enforces_int32_ceiling_and_allows_int64_opt_in() {
        let seq = SeqIds {
            measurement: i64::from(i32::MAX) - 3,
            ..Default::default()
        };
        // Adding 3 reaches exact i32::MAX -> allowed
        assert!(seq
            .preflight_chunk(false, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0)
            .is_ok());
        // Adding 4 exceeds i32::MAX -> rejected loudly when allow_int64_keys = false
        let err = seq
            .preflight_chunk(false, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0)
            .unwrap_err();
        assert!(err.contains("measurement") && err.contains("int32"));
        // Opt-in 64-bit keys allows exceeding i32::MAX
        assert!(seq
            .preflight_chunk(true, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0)
            .is_ok());
    }
}
