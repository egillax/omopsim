# `omopsim` 3-Tier Vocabulary & Licensing Manifest

## 1. Core Principle

Generated patients **always** carry **real OMOP Standard Concept IDs** (`standard_concept = 'S'`) so `prognos`, `FeatureExtraction`, `Circe`, `PredictionTaskCatalogue`, `PhenotypeLibrary`, `RiskScore`, `DQD`, `Achilles`, and HADES work out of the box—**without** redistributing copyrighted SNOMED CT, WHO ATC, CPT-4, or MedDRA source files in our Apache-2.0 package.

---

## 2. Licensing Classification of OMOP Vocabularies

| Vocabulary | License / Redistribution Status | Bundled in Tier-0 `vocab="core"`? |
|---|---|---|
| **OMOP Structural** (`Domain`, `Vocabulary`, `Concept Class`, `Relationship`, `Visit`, `Gender`, `Race`, `Ethnicity`, `Condition/Drug/Meas/Obs/Visit/Death Type`, `None`) | OHDSI Apache-2.0 | **Yes — verbatim** |
| **NLM RxNorm Current Prescribable Content** (`RxNorm` clinical drugs, ingredients + `drug_strength`) | US Public Domain / NLM open (excludes proprietary FDB/Multum/SNOMED sub-sources) | **Yes — verbatim subset** |
| **LOINC & UCUM** | Regenstrief open license (free redistribution with copyright notice in `NOTICE`) | **Yes — verbatim lab/unit subset** |
| **ICD-10-CM, ICD-9-CM, CVX** | US Government Public Domain (NCHS / CDC) | **Yes — verbatim subset** |
| **SNOMED CT** | SNOMED International Affiliate License (bulk redistribution prohibited; GPS is `CC BY-ND 4.0`, incompatible with Apache-2.0) | **No proprietary text/code/hierarchy** — clean-room surrogate layer only |
| **WHO ATC** | WHO CC redistribution restrictions on full ATC/DDD index | **No proprietary WHO strings** — clean-room drug-class grouping layer only |
| **CPT-4, MedDRA, Read, Multum, FDB** | Proprietary | **Never bundled** (supported via Tier-1 Athena) |

---

## 3. Tier-0: Bundled Clean-Room Core (`Vocab.core()`, Default)

Shipped directly inside the wheel at `src/omopsim/vocab/_core/*.parquet` (~2–5 MB total) for **zero-friction offline use**:

1. **Verbatim open vocabularies:**
   - Complete OMOP structural concepts (`Gender`, `Race`, `Ethnicity`, `Visit`, `* Type`, `Condition Status`, `CDM` v5.4 version concept `756265`, `None` vocabulary row).
   - Real NLM RxNorm Ingredients & Clinical Drugs (~300–600 drugs covering all v0.1 pathways + Zipf drug cloud) with real `drug_strength` rows and real ingredient $\to$ drug `concept_ancestor` links.
   - Real LOINC measurements (~50–150 labs/vitals including BMI `3038553`, SBP `3004249`, DBP `3012888`, HbA1c `3004410`, eGFR `3049187`, Creatinine `3016723`, LDL `3028288`, Hemoglobin `3000963`, CRP `3020460`, Troponin `3033745`) + real UCUM `unit_concept_id`s + clinically realistic age/sex `range_low` / `range_high`.
   - Real US Public Domain ICD-10-CM & ICD-9-CM source concepts (so `condition_source_concept_id` and `condition_source_value` look authentic AND `RiskScore("dcsi")` `ICD9CM -> SNOMED` `Maps to` joins succeed).

2. **Clean-room standard condition & drug-group layer (~1,000–2,000 concepts):**
   - Emits **exact real OHDSI Apache-2.0 surrogate `concept_id` integers** with `standard_concept = 'S'`, `domain_id`, and `vocabulary_id` (`'SNOMED'` for conditions/procedures/observations, `'ATC'` for classification ancestors).
   - Uses **original clean-room English display names** (never copied from SNOMED CT FSNs or WHO ATC strings) and non-proprietary placeholder `concept_code` values on SNOMED rows (verified in `prognos` and HADES: **no** OHDSI SQL matches on SNOMED `concept_code`; only `ICD9CM` `concept_code` patterns and `ATC` code lengths `1/3/4/5` are inspected).
   - Provides a **self-authored grouping DAG** in `concept_ancestor` and `concept_relationship` satisfying:
     - `441840` (`Clinical finding`) ancestor root with `min_levels_of_separation > 2` for `Concepts("condition", ancestors=True)`.
     - Standard drug Ingredient + ATC length `1/3/4/5` group ancestors for `Concepts("drug", ancestors=True)`.
     - All ancestor and `ICD9CM -> SNOMED` `Maps to` relationships required by `RiskScore("charlson")`, `RiskScore("chads2")`, `RiskScore("cha2ds2_vasc")`, `RiskScore("dcsi")`, HFRS, and the 6 classic OHDSI PLP studies.
     - **0 dangling keys**: every `ancestor_concept_id`, `descendant_concept_id`, `concept_id_1`, `concept_id_2` exists in `concept` (fixing Eunomia's 98.9% dangling ancestor defect).

3. **Automated Licensing Audit Gate (`tests/test_vocab_licensing.py`):**
   - Verifies zero rows from `CPT4`, `MedDRA`, `NDC`/`Multum`/`FDB` proprietary vocabularies in `vocab/_core/`.
   - Verifies `NOTICE` contains the required Regenstrief LOINC & UCUM attribution statements.
   - Verifies 100% referential integrity across `concept`, `concept_ancestor`, `concept_relationship`, `drug_strength`, `vocabulary`, `domain`, `concept_class`, `relationship`.

---

## 4. Tier-1: Plug-In Athena Compiler (`Vocab.athena(path)`)

For users who have legitimately downloaded OMOP vocabularies from [Athena](https://athena.ohdsi.org/):

```bash
omopsim vocab compile /path/to/athena_bundle.zip -o ~/.cache/omopsim/athena_v2026/
```

```python
vocab = omopsim.Vocab.athena("~/.cache/omopsim/athena_v2026/")
```

- **Rust streaming compiler (`vocab_compiler.rs`):** parses Athena tab-delimited CSVs directly from `.zip` or directory into typed Zstd Parquet tables in ~10 seconds.
- **Granular Leaf Scattering:** builds a compact `leaf_index.parquet` mapping each clinical pathway's anchor `concept_id` (e.g., `201826` T2DM) to weighted real SNOMED leaf descendants + real mapped ICD-10-CM/ICD-9-CM source codes + full real Zipf background condition/drug universe (~10k–30k concepts).
- **Result:** Arbitrary unseen `PhenotypeLibrary` / ATLAS Circe JSON cohort definitions execute natively against the generated CDM.

---

## 5. Tier-2 (Optional): Local Eunomia Compatibility Loader

Optionally accepts a user's existing `EUNOMIA_DATA_FOLDER` path (never bundled) for direct side-by-side comparison benchmarks against legacy Eunomia datasets.
