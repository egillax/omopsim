# `omopsim` — Research & Engineering Handoff Brief

> **Origin:** Handed off from the `prognos` session (`de79d1bb-c7f8-44fd-86ca-4270e9e6ab89`) on 2026-12-02 after a 3-agent SOTA, epidemiological DGP, and systems/licensing investigation.
> **Reference blueprint repo on this machine:** `/home/egill/github/prognos` (`ohdsi-main` `824681b`) — reuse its proven `uv` + `maturin` + `PyO3 0.30 (abi3-py311)` + `Rayon` + `PCG64` + `parquet` + `DuckDB`/`ADBC PostgreSQL` patterns.

---

## 1. Vision & Why This Matters

Build a **standalone Apache-2.0 Python + Rust (+ CLI, R-compatible via DuckDB/Parquet)** package that programmatically generates **realistic, multi-modality synthetic observational health data natively in OMOP CDM v5.4** — replacing OHDSI `Eunomia` (`GiBleed_5.3`) for method development, prediction/causal benchmarking, scale testing, tutorials, and federated network simulation.

### Core Positioning (Verified Empty Quadrant in 2020–2026 SOTA)
Nothing today simultaneously offers:
1. **Zero real patient data (no PHI / DUA / GPU training / privacy leakage)** — unlike `HALO` (*Nat Comms* 2023), `CEHR-GPT`/`CEHR-XGPT` (2024–25), `ETHOS` (*npj DM* 2024), `Delphi-2M` (*Nature* 2025), `Foresight` (*Lancet DH* 2024), `EHR-Safe` (*npj DM* 2023), `FlexGen-EHR` (*ICLR* 2024), `TimEHR` (*JBHI* 2025), `Plasmode` (Franklin 2014), or OHDSI `MethodEvaluation` positive controls (Schuemie 2020).
2. **Native OMOP CDM v5.4 at 100k–10M patient scale in seconds** — unlike `Synthea + ETL-Synthea` (`1.5–6 hours` for 1M OMOP patients, textbook-deterministic per Chen et al. *BMC MIDM* 2019, poor medication diversity per Hodges et al. *JAMIA Open* 2023), `PySynthea` (arXiv:2606.28346, FHIR/CSV only), `omock` v0.7.0 (random schema-only R mocks with truncated vocabularies), or `simDAG`/`simcausal`/`simsurv`/`hesim` (flat toy tables).
3. **Explicit Healthcare-System Observation Profiles (`claims`, `gp`, `ehr`, `icu`, `linked`, `network`)** — projecting the *same underlying latent biology* through distinct real-world recording, missingness, coding, and censoring filters (Hripcsak & Albers *JAMIA* 2013/2015; Goldstein *JAMIA* 2017; Agniel et al. *BMJ* 2018; Madigan et al. *AJE* 2013).
4. **Exact Analytical Ground-Truth Oracle (`oracle.*` sidecar)** — exact cause-specific risk $p^*(x, t)$, survival $S^*(t\mid x)$, baseline hazard $H_0^*(t)$, counterfactuals $Y(0), Y(1)$ / CATE / HR, negative controls ($\text{HR} \equiv 1.0$), and exact **strong-calibration error = calibration loss + grouping loss** (Van Calster 2019; Perez-Lebel *ICLR* 2023).

---

## 2. Empirical Audit: Exact Ways Eunomia (`GiBleed_5.3`) Is Broken

Direct SQL inspection of `~/.cache/prognos/eunomia/GiBleed_5.3_prognos1.duckdb` established the concrete invariants `omopsim` must beat:
- **Cohort & age:** 2,694 patients, **100% aged 30–49** (0 `<30`, 0 `>=50`); 24 patients prescribed Celecoxib in the **1940s**; 0 rows in `death`, `care_site`, `provider`, `location`, `payer_plan_period`, `drug_strength`, `device_exposure`, `visit_detail`.
- **`observation_period`:** **5,343 rows for 2,694 persons** (2,649 orphan rows!); every real person observed from birth for 31.2–110.5 years (0% `<365d` prior obs, only 2.9% 1-yr LTFU).
- **Outcomes:** All 479 GI bleeds occur strictly in days **`[5, 89]`** (0 after day 89, 0 prior outcomes, 0 day-0 outcomes).
- **`measurement`:** 44,053 rows, **0 non-null `value_as_number`**, **0 non-zero `unit_concept_id`**, **0 `range_low`/`range_high`** (`MeasurementValues` returns empty).
- **`visit_occurrence`:** 1,037 rows, **100% Inpatient (`9201`)**, 0 Outpatient, 0 ER; **>99% of clinical `visit_occurrence_id` FKs are dangling**.
- **Vocabularies & Risk Scores:** Only **444 rows in `concept`**, **0 ATC**, **0 ICD-9-CM**, **98.9% dangling `concept_ancestor` keys**. `RiskScore("dcsi")` returns 0 rows; `CHADS2`/`CHA2DS2-VASc` hit 0 HTN/CHF/T2DM/AFib; all 6 classic OHDSI PLP studies in `prognos/docs/guides/classic-studies.md` return 0 patients.

---

## 3. Core Scientific Architecture: Two-Layer DGP

Separate **latent clinical biology** from the **healthcare-system observation lens**:

$$\mathcal{D}_{\text{OMOP}}^{(s)} \;=\; \mathcal{O}_s\!\Big(\mathcal{B}\big(\Theta_{\text{bio}},\, \mathcal{P}_s\big)\Big)$$

### Layer 1 — Latent Clinical & Biological DGP ($\mathcal{B}$) + Analytical Oracle
1. **Demographics & Latent Multimorbidity Factors** ($\mathbf{u}_i \in \mathbb{R}^K$ via Gaussian copula conditioned on age, sex, socioeconomic deprivation $S_i$):
   - $u_1$: cardiometabolic (HTN, T2DM, dyslipidemia, BMI, CAD, MI, CHF, AFib, ischemic stroke)
   - $u_2$: renal-vascular (CKD/eGFR, PVD, diabetic nephropathy, hemorrhage)
   - $u_3$: neuro-psychiatric (depression, anxiety, insomnia, dementia, alcohol misuse)
   - $u_4$: respiratory-inflammatory (COPD, asthma, flu/COVID pneumonia, sepsis)
   - $u_5$: GI/oncologic/general frailty (OA, peptic ulcer, GI bleed, malignancy, baseline mortality)
   - **Explicit Unmeasured Confounder / Effect Modifier** $U_i^{\text{unobs}} \sim \mathcal{N}(0, 1)$ (never written to OMOP) — directly dials residual confounding and irreducible **grouping loss**.
2. **Coupled Continuous-Time Multi-State Competing Risks + Hawkes Process**:
   - Piecewise-Weibull / Gompertz baseline hazards + calendar trends + configurable structural complexity in $\eta_{i,k}$ (main effects, non-linearities like `age²`/`BMI²`, higher-order interactions like `COPD × age`, non-proportional hazards) + Hawkes acute cascade kernels.
   - **Avoid the Synthea Trap:** Hand-specify only **~8–15 composable clinical archetypes** (covering all 6 classic OHDSI PLP studies + causal benchmarks: OA/NSAID→GI bleed, AFib→stroke, T2DM/CKD/DCSI, Depression→21 outcomes/3y LTFU nausea, Flu/COVID→COVER-H/I/F, Dementia/Walters DRS) paired with a **Zipf-distributed age/sex/frailty-conditioned background code cloud** (5k–30k concepts) so feature matrices have realistic OMOP dimensionality & sparsity.
   - Competing all-cause mortality absorbs the patient in Layer 1.
3. **Coupled Longitudinal Continuous Biomarkers**:
   - BMI, SBP, DBP, HbA1c, eGFR, Creatinine, LDL, Hemoglobin, CRP, Troponin evolving via mixed-effects / Ornstein-Uhlenbeck trajectories shifted by disease onset and drugs, each with true LOINC concept ID, UCUM unit, and age/sex `range_low`/`range_high`.
4. **Treatment Assignment, Adherence & Negative Controls**:
   - Guideline thresholds + channeling / confounding by indication (configurable observed + $U^{\text{unobs}}$ weights) + provider-preference random effects $\nu_{\text{provider}}$ (IV) + adherence/PDC refill gaps (`drug_era` 30-day persistence).
   - **20–50 true Negative Control Outcomes** ($\text{HR} \equiv 1.00$, confounded by age/utilization) for Schuemie empirical calibration.
5. **Exact Ground-Truth Oracle Sidecar (`oracle.*` schema / directory, keeping `cdm.*` pure OMOP v5.4)**:
   - `oracle_person` (latent $\mathbf{u}_i$, $U_i^{\text{unobs}}$, care-seeking $H_i$, true subgroup, true biological death date)
   - `oracle_disease_onset` (true biological onset vs delayed/missed observed diagnosis)
   - `oracle_counterfactuals` / on-demand `oracle.predict(cohort_rows, horizon)`: exact cause-specific cumulative incidence $p^*_{i,k}(t_0, h)$, survival $S^*_{i,k}(h)$, counterfactuals $Y(0), Y(1)$, CATE/HR, and exact decomposition into **calibration loss** vs **grouping loss**.

### Layer 2 — Healthcare System `SiteProfile` Observation Lens ($\mathcal{O}_s$)

| Dimension | `claims` *(CCAE / MDCR / Optum)* | `gp` *(IPCI / CPRD / SIDIAP)* | `ehr` *(MIMIC / AMC / Optum EHR)* | `linked` *(CPRD-HES-ONS / Nordic)* |
|---|---|---|---|---|
| **`observation_period`** | Closed enrollment spells, churn (med 2–4y), multi-spell gaps | Long continuous registration (med 7–12y) | **Open-world encounter-inferred** (fragmented, short lookback, trailing healthy truncation) | Long closed registration + linkage |
| **Visits (`visit_occurrence`)** | Complete cross-facility OP/ED/IP | Dense GP/OP; delayed/incomplete IP | Dense IP/ED/ICU (`visit_detail`); blind to outside care | Complete GP + IP/ED/ICU |
| **Diagnoses** | Billing ICD-10-CM/9-CM → SNOMED; rule-out & upcoding noise | Coarser primary-care coding; 7–30d hospital discharge lag | Fine SNOMED + primary/secondary IP `condition_status_concept_id` | Dual GP + primary IP |
| **Drugs** | Pharmacy **dispensing** (`days_supply`, refills, PDC); misses OTC | GP **prescribing**; misses hospital/IV drugs & primary non-adherence | Dense inpatient MAR; poor outpatient refill history | Prescribing + dispensing + MAR |
| **Labs (`measurement`)** | **70–95% order-only / NULL `value_as_number`**; missing BMI/BP | Rich outpatient vitals/chronic panels + **MNAR acuity labs** | Very dense inpatient labs with strong **Agniel 2018 timing/frequency MNAR** | High-completeness numeric labs + ranges |
| **`death`** | Incomplete (25–50%; death often looks like disenrollment) | Moderate-high (75–90%) w/ notification lag | **~98% in-hospital, ~15–35% out-of-hospital** (silent competing-risk distortion) | ~98–99% via NDI linkage |

Plus **cross-site & temporal shift knobs**: case-mix shift, baseline-hazard shift, MAR/MNAR LTFU censoring slopes, ETL quirks (`unit_concept_id=0` vs `9531` for BMI, missing `range_low/high`, missing `death` table, truncated lookback, day-0 outcome leakage), calendar/guideline drift (ICD-9→10, SGLT2i/DOAC adoption, 2020 COVID shock), and **v0.2 `calibrate_from_achilles(achilles_results.csv)`** to match real site pyramids/obs-periods/Zipf tails from non-PHI summary CSVs.

---

## 4. OMOP CDM v5.4 Contract & Vocabulary Licensing (CRITICAL)

### Exact SQL Requirements Verified Against `prognos` / `FeatureExtraction` / `Circe` / `DQD`
- **`cdm_source`**: distinct `cdm_source_name` per site (used by `prognos` provenance checks), v5.4 mandatory `cdm_version_concept_id`, plus `vocabulary` row `vocabulary_id = 'None'`.
- **`Concepts("condition", ancestors=True)`**: SNOMED `Clinical finding` (`441840`) in `concept_ancestor` with `min_levels_of_separation > 2` (plus `CONDITION_GROUPS_KEPT`).
- **`Concepts("drug", ancestors=True)`**: `concept_ancestor` joined to `concept` where `(vocabulary_id = 'ATC' AND LENGTH(concept_code) IN (1,3,4,5)) OR (standard_concept = 'S' AND domain_id = 'Drug' AND concept_class_id = 'Ingredient')`.
- **`RiskScore("dcsi")`**: requires `concept_relationship` with `relationship_id = 'Maps to'` from `vocabulary_id = 'ICD9CM'` to `vocabulary_id = 'SNOMED'`.
- **`RiskScore("charlson"|"chads2"|"cha2ds2_vasc")`** and **`ConceptCounts`**: read `condition_era` and `drug_era` (30-day persistence window) + `concept_ancestor` (including excluded ancestors).
- **`MeasurementValues`**: keys on `(measurement_concept_id, COALESCE(unit_concept_id, 0))`; `as_range_groups=True` requires non-null `range_low` AND `range_high`.
- **100% valid FKs & temporal ordering**: `birth <= obs_start <= event <= obs_end`, valid `visit_occurrence_id`s, valid `gender_concept_id IN (8507, 8532)`, orthogonal race & ethnicity, clean `days_supply`.

### Vocabulary Licensing Rules & 3-Tier BYOV Strategy
Real standard OMOP `concept_id` integers (OHDSI Apache-2.0 surrogate IDs) are **non-negotiable** so `Circe`, `PhenotypeLibrary`, `PredictionTaskCatalogue`, `RiskScore`, and `FeatureExtraction` work out of the box. However:
- **Can bundle openly:** OMOP structural vocabs (Apache 2.0), US Public Domain ICD-10-CM / ICD-9-CM / CVX, NLM RxNorm **Current Prescribable Content** (`SAB=RXNORM`/`MTHSPL` + `drug_strength`, NOT full Athena RxNorm with FDB/Multum), LOINC & UCUM (Regenstrief open license with copyright notice).
- **Do NOT bulk-bundle in Apache-2.0 PyPI/Docker:** SNOMED CT (affiliate license; note SNOMED's `CC BY-ND` Global Patient Set strips `IS-A` hierarchies so it cannot populate `concept_ancestor`), WHO ATC (commercial redistribution restriction), CPT-4 (AMA), MedDRA (MSSO).

**3-Tier BYOV Solution:**
1. **Tier 0 — Built-in Clean-Room Core (`vocab="core"`, ~2–5 MB Parquet in wheel):** OMOP structural + NLM RxNorm Prescribable + top ~500 LOINC/UCUM labs + public-domain ICD-10-CM/ICD-9-CM + real OMOP `concept_id` integers (~1k–2k concepts) with clean-room clinical archetype display names and a minimal self-authored grouping DAG covering all `RiskScore`s, HFRS, `MeasurementValues`, and core cohorts.
2. **Tier 1 — Plug-In Athena Compiler (`omopsim vocab compile athena.zip -o vocab_cache/`):** ~10s Parquet compiler over a user's legitimately downloaded Athena CSVs, unlocking the full real SNOMED/ATC `concept_ancestor` graph and scattering archetypes into realistic granular leaf concepts so arbitrary `PhenotypeLibrary` / ATLAS Circe JSON cohorts run natively.
3. **Tier 2 (optional):** Compatibility loader for a user's local `EUNOMIA_DATA_FOLDER`.

---

## 5. Proposed API, Rust/Parquet Scale Engine & MVP Roadmap

### Callable Python API (plus CLI & R/DuckDB interop)
```python
import omopsim as os

sim = os.Simulation(
    population=os.Population(n=100_000, calendar=("2016-01-01", "2024-12-31"), age_dist="us_adult"),
    clinical=os.ClinicalModel.preset("cardiometabolic_bleed").with_treatment_policy(
        target_drug=1118084, confounding_strength=0.8, true_log_hr=-0.35
    ),
    site=os.SiteProfile.preset("gp"),  # "claims" | "gp" | "ehr" | "icu" | "linked" | custom
    vocab=os.Vocab.core(),             # or os.Vocab.athena("/path/to/athena_cache")
    seed=42,
)
run = sim.generate(oracle=True)
run.to_parquet("./sim_cdm/")           # cdm/ + oracle/ partitioned Parquet
db = run.to_duckdb("./sim.duckdb")     # instant DuckDB views or materialized tables
run.to_postgresql("postgresql://...", cdm_schema="cdm", cohort_schema="results")
```
- **Interoperability:** Works natively with `prognos.connect(db)` (zero package coupling), `ohdsi-circepy` / `CohortGenerator`, R `CDMConnector::cdmFromCon()`, HADES (`PLP`, `CohortMethod`, `DQD`, `Achilles`), and CLI (`omopsim generate --profile gp --n 1000000 --out ./sim_cdm`).

### High-Scale Engine Architecture (Reusing `prognos`'s Rust Stack)
- **Analytical continuous-time event sampling** ($O(\text{events})$ via piecewise-constant hazard inversion + Ogata thinning — NOT Synthea's daily tick loop).
- **Deterministic chunk-parallel Rust** (`PyO3` + `Rayon` + `SplitMix64(seed, person_id) -> PCG64`): bit-for-bit identical across thread counts AND prefix-stable (`10k` is an exact prefix of `1M`).
- **Inline per-patient `condition_era` / `drug_era` materialization** in L1/L2 cache (eliminates SQL era ETL!).
- **Streaming SoA → partitioned Parquet** (`LZ4`/`Zstd`, naturally sorted by `(person_id, start_date)`).
- **Target throughput (~150 rows/pt):** `100k` pts in `1.5–4s` (`<0.5 GB` RSS); `1M` pts (~150M rows) in `15–35s` laptop / `5–12s` 32c server (`<2.5 GB` RSS) vs `1.5–6 hours` for Synthea + ETL-Synthea.

### Anti-Goals (Keep Scope Crisp!)
- Do **not** fall into the Synthea trap of hand-coding 100 clinical modules.
- Do **not** add PHI-trained neural/GAN/LLM generators (keep zero-PHI, CPU-fast, deterministic, oracle-bearing).
- Do **not** export FHIR/HL7/C-CDA or redistribute copyrighted Athena vocabularies.
- Frame clearly as a **methods benchmark, software/pipeline testing, and oracle evaluation tool** — never clinical evidence.

### MVP (v0.1) Acceptance Gate
1. OMOP CDM v5.4 core tables + Tier-0 clean-room vocab + Tier-1 `AthenaVocab` Parquet compiler.
2. Rust Rayon/PCG64 streaming generator hitting **1M patients in <30s (<2 GB RAM)** → Parquet, DuckDB, PostgreSQL, CLI.
3. Latent-factor core + 6–8 clinical archetypes + Zipf background cloud + 3 `SiteProfile` presets (`claims`, `gp`, `ehr`) + `oracle` sidecar (`true_risk`, `true_survival`, `true_counterfactuals`, calibration vs grouping loss).
4. **Validation bar:** ≥98% **DQD v5.4** pass rate, clean **Achilles** run, end-to-end execution of `prognos` (all analyses including `RiskScore`, `MeasurementValues`, Circe cohorts) and R `CDMConnector` + `PLP` + `CohortMethod`, plus realism metrics vs Eunomia/Synthea (Zipf exponent, comorbidity log-OR correlation, Agniel MNAR lab AUROC, inter-visit burstiness).

---

## 6. Suggested First Steps for This Session

1. Read this `HANDOFF.md` carefully and align with Egill on any open design choices (package name `omopsim` vs alternatives, initial archetype set — e.g. classic OHDSI PLP studies + strong-calibration/grouping-loss pilot tasks, and Python-prototype-first vs Rust-from-day-1).
2. Draft the concise architectural spec / ADRs (`design/architecture.md`, DGP math spec, Tier-0 vocabulary manifest & licensing checklist, OMOP v5.4 DDL contract).
3. Scaffold the repo (`pyproject.toml`, `rust/Cargo.toml`, `uv`, `ruff`, `ty`, `pytest`, CI) mirroring `/home/egill/github/prognos`, and build vertical slice #1 (Tier-0 vocab + single-profile generator → DuckDB → `prognos` + DQD verification).
