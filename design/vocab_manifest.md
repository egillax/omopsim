# `omopsim` 2-Tier Vocabulary & Licensing Manifest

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
| **SNOMED CT** | SNOMED International Affiliate License (bulk redistribution prohibited; GPS is `CC BY-ND 4.0`, incompatible with Apache-2.0) | **Clean-room anchor layer only** (zero SNOMED source files/codes/labels; minimal ~100-edge anchor grouping) |
| **WHO ATC** | WHO CC redistribution restrictions on full ATC/DDD index | **Never bundled** (supported via Tier-1 Athena) |
| **CPT-4, MedDRA, Read, Multum, FDB** | Proprietary | **Never bundled** (supported via Tier-1 Athena) |

---

## 3. Tier-0: Bundled Clean-Room Core (`Vocab.core()`, Default)

Shipped directly inside the wheel at `omopsim/vocab/_core/*.parquet` and embedded in `omopsim-cli` (**~80 KB total** across all 12 CDM v5.5 / 9 CDM v5.4 tables, **1,723 concepts** = **513 verified Athena non-custom concepts** + 1,210 custom `omopsim_bg` concepts) for **zero-friction offline use**:

1. **Verbatim open vocabularies:**
   - Complete OMOP structural concepts (`Gender`, `Race`, `Ethnicity`, `Visit`, `* Type`, `Condition Status`, `CDM` v5.4 version concept `756265` and v5.5 `902984` with `standard_concept = 'S'` verified directly against OHDSI Athena 2026-10b, `None` vocabulary row, Medicare `Specialty` concepts).
   - **130 real NLM RxNorm concepts** (**65 Ingredients + 65 Clinical Drugs**) covering all `dgp_version=3` pathways (4-class HTN, 4-class T2DM, AFib, OA/GI, respiratory, psych, dementia, concomitant background drugs) with Athena-verified `drug_strength` rows and real ingredient $\to$ drug `concept_ancestor` links.
   - **40 real LOINC measurements** (vitals, metabolic, renal/CKD-EPI 2021 eGFR, lipid, CBC, hepatic, cardiac high-sensitivity Troponin I & BNP/NT-proBNP, endocrine, inflammatory) + **24 real UCUM `unit_concept_id`s** + clinically realistic sex-specific `range_low` / `range_high`.
   - **23 standard procedures** + **52 ICD-10-CM & 48 ICD-9-CM** US Public Domain source concepts with 100% Athena-verified `Maps to` relationships (including ICD-9-CM `'250.4'` `44824074 -> 192279 -> concept_ancestor -> 443731` for `RiskScore("dcsi")`).

2. **Clean-room standard condition & background layer:**
   - Emits **exact real OHDSI Apache-2.0 surrogate `concept_id` integers** with `standard_concept = 'S'`, `domain_id`, and `vocabulary_id` (`'SNOMED'` for verified clinical anchor conditions/procedures/observations, `'omopsim_bg'` for custom synthetic `2_000_001_000+` background cloud concepts). Zero WHO ATC rows are bundled in Tier-0.
   - Uses **original clean-room synthetic display names (`Synthetic ...`)** on all `vocabulary_id = 'SNOMED'` rows (zero verbatim SNOMED CT FSNs/Preferred Terms on SNOMED rows, zero WHO ATC strings) and non-proprietary `CORE_*` placeholder `concept_code` values (verified in `prognos` and HADES: **no** OHDSI SQL matches on SNOMED `concept_code`; only `ICD9CM` `concept_code` patterns are inspected). Validity dates use uniform placeholder bounds (`1970-01-01`–`2099-12-31`).
   - Provides a **minimal anchor grouping DAG** in `concept_ancestor` and `concept_relationship` whose induced closure over all **513 shipped non-custom concept IDs** matches Athena 2026-10b on active `Maps to`, `concept_ancestor` pairs & separation levels, clinical-drug `drug_strength` rows (omitting ingredient self-rows; placeholder validity dates), and `relationship` flags:
     - `441840` (`Clinical finding`) ancestor root with `min_levels_of_separation > 2` for `Concepts("condition", ancestors=True)`.
     - Standard RxNorm `Ingredient` ancestors for `Concepts("drug", ancestors=True)` (with full WHO ATC classification available via Tier-1 `Vocab.athena()`).
     - Visit hierarchy (`9201` Inpatient → `32037` ICU, plus self-rows matching Athena 2026-10b).
     - All ancestor and `ICD9CM -> SNOMED` `Maps to` relationships required by `RiskScore("charlson")`, `RiskScore("chads2")`, `RiskScore("cha2ds2_vasc")`, `RiskScore("dcsi")`, HFRS, and the 6 classic OHDSI PLP studies.
     - **0 dangling keys**: every `ancestor_concept_id`, `descendant_concept_id`, `concept_id_1`, `concept_id_2`, `domain_id`, `vocabulary_id`, `concept_class_id`, and `relationship_id` exists in its respective table.

3. **Automated Licensing Audit Gate (`tests/test_vocab_licensing.py`):**
   - Verifies zero rows from `ATC`, `CPT4`, `MedDRA`, `NDC`/`Multum`/`FDB` proprietary vocabularies in `vocab/_core/`.
   - Verifies `NOTICE` contains the required Regenstrief LOINC & UCUM attribution statements and Apache-2.0 provenance notices.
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

- **DuckDB-backed Athena compiler (`src/omopsim/vocab/_athena.py`):** parses Athena tab-delimited CSVs directly from `.zip` (staged safely beside the output cache, never in `/tmp`) or directory into typed Zstd Parquet tables.
- **Granular Leaf Scattering:** builds compact `_omopsim_leaf_index.parquet` and `_omopsim_background_cloud.parquet` mapping each clinical pathway's anchor `concept_id` (e.g., `201826` T2DM) to weighted real SNOMED leaf descendants + real mapped ICD-10-CM/ICD-9-CM source codes + full real Zipf background condition universe (excluding all pathway/negative-control descendants & ancestors, cross-pathway sub-anchors, and sex/pregnancy/neonatal-restricted codes).
- **Result:** Arbitrary unseen `PhenotypeLibrary` / ATLAS Circe JSON cohort definitions and full WHO ATC drug-group analyses execute natively against the generated CDM.
