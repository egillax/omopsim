# `omopsim` OMOP CDM v5.4 Schema & Verification Contract

## 1. Table Coverage

### 1.1 Populated Clinical & Health-System Tables (`cdm.*`)
1. `cdm_source` (1 row per site; unique `cdm_source_name`, `cdm_version = 'v5.4'`, `cdm_version_concept_id = 756265`, `source_description` recording canonical `spec_sha256` & `omopsim` version)
2. `person`
3. `observation_period`
4. `death`
5. `visit_occurrence`
6. `visit_detail` (populated for IP/ICU stays, especially `ehr` / `linked`)
7. `condition_occurrence`
8. `condition_era` (materialized inline in Rust using the standard OHDSI 30-day persistence window)
9. `drug_exposure`
10. `drug_era` (materialized inline in Rust using RxNorm ingredient rollup + 30-day persistence window)
11. `measurement`
12. `observation`
13. `procedure_occurrence`
14. `payer_plan_period` (populated for `claims` / `linked`, optional for `gp` / `ehr`)
15. `location`
16. `care_site`
17. `provider`

### 1.2 Standardized Vocabulary Tables (`cdm.*`)
`concept`, `vocabulary`, `domain`, `concept_class`, `concept_relationship`, `relationship`, `concept_synonym`, `concept_ancestor`, `drug_strength`.

### 1.3 Empty Schema-Complete v5.4 Stubs (`cdm.*`)
Created with exact OMOP CDM v5.4 DDL so `DQD v5.4` and `Achilles` never fail on missing tables:
`device_exposure`, `specimen`, `note`, `note_nlp`, `cost`, `dose_era`, `episode`, `episode_event`, `fact_relationship`, `metadata`, `source_to_concept_map`, `cohort`, `cohort_definition`.

### 1.4 Isolated Ground-Truth Oracle Tables (`oracle.*`)
Never mixed into `cdm.*`:
`oracle_person`, `oracle_disease_onset`, `oracle_treatment`, `oracle_metadata`.

---

## 2. Exact Column Types & Nullability (Arrow / DuckDB / PostgreSQL)

All clinical PK/FK columns use signed 64-bit integer (`INT64` / `BIGINT`) in Parquet & DDL while sequential values remain safely `< 2^31 - 1` up to ~10M patients for R/HADES `int32` compatibility.

| OMOP v5.4 Logical Type | Parquet / Arrow | DuckDB | PostgreSQL |
|---|---|---|---|
| `integer` / `bigint` IDs | `int64` (PKs/person_id) / `int32` (concept_id, counts) | `BIGINT` / `INTEGER` | `BIGINT` / `INTEGER` |
| `date` | `date32[day]` | `DATE` | `DATE` |
| `datetime` | `timestamp[us]` (UTC-naive) | `TIMESTAMP` | `TIMESTAMP` |
| `float` (`value_as_number`, `range_low/high`, `quantity`) | `float64` | `DOUBLE` | `DOUBLE PRECISION` |
| `varchar(n)` | `utf8` | `VARCHAR` | `VARCHAR(n)` |

### OMOP CDM v5.4 Mandatory Column Compliance (vs v5.3)
- `visit_occurrence`: `admitted_from_concept_id` / `admitted_from_source_value`, `discharged_to_concept_id` / `discharged_to_source_value` (v5.4 renames from v5.3 `admitting_source_*` / `discharge_to_*`).
- `visit_detail`: `admitted_from_*`, `discharged_to_*`, `parent_visit_detail_id`.
- `condition_occurrence`, `drug_exposure`, `measurement`, `observation`, `procedure_occurrence`: include `visit_detail_id`, `*_type_concept_id` (standard EHR/Claims type concept `32817`/`32810`/`32827`), `*_source_concept_id`.
- `measurement`: include v5.4 `unit_source_concept_id`, `measurement_event_id`, `meas_event_field_concept_id`.
- `procedure_occurrence`: include v5.4 `procedure_end_date`, `procedure_end_datetime`.
- `observation`: include v5.4 `value_source_value`, `observation_event_id`, `obs_event_field_concept_id`.
- `cdm_source`: include v5.4 `cdm_version_concept_id = 756265`.

---

## 3. Verified OHDSI Tooling SQL Contracts

Verified directly against `prognos`, `FeatureExtraction`, `Circe`, `DQD v5.4`, and `Achilles`:

1. **`cdm_source` & `vocabulary` provenance:**
   - Distinct `cdm_source_name` per site profile.
   - `vocabulary` contains `vocabulary_id = 'None'` with non-null `vocabulary_version`.
2. **`Concepts("condition", ancestors=True)`:**
   - `concept_ancestor` links clinical conditions under `ancestor_concept_id = 441840` (`Clinical finding`) with `min_levels_of_separation > 2`, and every referenced `concept_id` exists in `concept`.
3. **`Concepts("drug", ancestors=True)`:**
   - `concept_ancestor` links clinical drugs to standard RxNorm `Ingredient` (`standard_concept = 'S' AND domain_id = 'Drug' AND concept_class_id = 'Ingredient'`) in Tier-0 `Vocab.core()`, and additionally to WHO `ATC` classification ancestors when compiled via Tier-1 `Vocab.athena()`.
4. **`RiskScore("dcsi")`:**
   - `concept_relationship` contains `relationship_id = 'Maps to'` from `source.vocabulary_id = 'ICD9CM'` (`concept_code LIKE pattern`) to `target.vocabulary_id = 'SNOMED'`.
5. **`RiskScore("charlson" | "chads2" | "cha2ds2_vasc")` & `ConceptCounts`:**
   - Queries `condition_era` / `drug_era` joined to `concept_ancestor` (including excluded-ancestor rules).
6. **`MeasurementValues(as_range_groups=True)`:**
   - Keys on `(measurement_concept_id, COALESCE(unit_concept_id, 0))` with non-null `value_as_number`, valid UCUM `unit_concept_id`, and non-null `range_low < range_high` (except where intentionally perturbed by site profile / ETL quirks, e.g. `claims` order-only labs).

---

## 4. Built-In Structural & Anti-Eunomia Invariants (`omopsim validate`)

Every generated CDM (unless an ETL-quirk toggle explicitly disables an invariant) must pass 100%:

1. **Zero dangling FKs:**
   - Every clinical `person_id` exists in `person`.
   - Every non-null `visit_occurrence_id` exists in `visit_occurrence` for the *same* `person_id`.
   - Every non-null `visit_detail_id` exists in `visit_detail` for the *same* `person_id` and `visit_occurrence_id`.
   - Every non-null `provider_id`, `care_site_id`, `location_id` exists in its dimension table.
   - Every `*_concept_id` (`!= 0`) and every `concept_ancestor` / `concept_relationship` endpoint exists in `concept`.
2. **Strict temporal integrity:**
   - `birth_date <= observation_period_start_date <= observation_period_end_date <= calendar_end`.
   - Non-overlapping `observation_period` spells per `person_id`.
   - `condition_start_date <= condition_end_date`, `drug_exposure_start_date <= drug_exposure_end_date`, `visit_start_date <= visit_end_date`.
   - No post-death clinical events (`event_date <= death_date` except allowed small post-mortem lab/death-notification windows where configured).
   - Realistic age span (no 1940s modern drugs, no Eunomia 30–49 truncation).
3. **Domain & demographic sanity:**
   - `gender_concept_id IN (8507, 8532)`.
   - Valid `days_supply > 0` on dispensing/prescribing rows.
   - Non-empty `death`, `care_site`, `provider`, `location`, `visit_occurrence` (OP/ED/IP mix appropriate to `SiteProfile`), `condition_era`, `drug_era`, and numeric `measurement` rows.
4. **Release validation bar (M4):**
   - **≥ 98% DQD v5.4 pass rate** across `claims`, `gp`, and `ehr`.
   - Clean **Achilles** run with zero SQL errors.
   - End-to-end execution of `prognos` (all 6 classic studies, `RiskScore`, `MeasurementValues`, Circe cohorts) and R `CDMConnector` / `PLP` / `CohortMethod`.
