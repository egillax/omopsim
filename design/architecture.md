# `omopsim` Architecture & Design Decisions

## 1. Purpose & Positioning

`omopsim` is a standalone Apache-2.0 **Python + R (`omopsimR`) + Rust CLI** library that generates **realistic, multi-modality synthetic observational health data natively in OMOP CDM v5.4 and v5.5** at **100k–10M patient scale in seconds** on CPU, with:

- **Zero real patient data:** no protected health information (PHI), no data use agreement (DUA), no GPU training, and zero memorization or privacy risk.
- **One unified general-population database** queried by standard OHDSI cohort definitions (`Circe`, `PredictionTaskCatalogue`, `PhenotypeLibrary`, `CohortGenerator`, `prognos`, HADES) rather than one-off per-task toy tables.
- **Two-layer data-generating process (DGP)** separating latent clinical biology ($\mathcal{B}$) from healthcare-system observation filters ($\mathcal{O}_s$: insurance `claims`, general practice `gp`, hospital electronic health record `ehr`, and `linked` national registry).
- **Rao-Blackwellized forward-conditioned ground-truth oracle (`oracle.*`)** kept strictly outside `cdm.*`.
- **Zero-friction Tier-0 standard vocabulary (`vocab="core"`)** bundled in the wheel, plus an optional **Tier-1 Athena Parquet compiler (`Vocab.athena()`)**.

> **Scope disclaimer:** `omopsim` is a methods benchmark, software/pipeline verification, tutorial, and oracle evaluation tool—never clinical evidence.

---

## 2. Architectural Decision Records (ADRs)

### ADR-001: Package Name & Import Conventions
- **Decision:** Name the package `omopsim` (Apache-2.0). Never alias as `os` in documentation or tests; use `import omopsim` or `import omopsim as osim`.
- **Rationale:** Self-documenting, PyPI-available, clear searchability in OHDSI/Python ecosystems.

### ADR-002: Rust-from-Day-One Core Engine (Mirroring `prognos`)
- **Decision:** Implement the simulation, RNG, inline era builder, forward-conditioned oracle hazard kernels, and Parquet streaming writer in Rust (`rust/`, PyO3 0.30 with `abi3-py311`, `parquet 55`, `rayon`, `maturin`). Keep Python strictly for declarative configuration specs, presets, DuckDB-backed Athena vocabulary compilation (`vocab/_athena.py`), DuckDB/PostgreSQL sinks, validation, CLI, and analytical reference tests.
- **Rationale:** Reuses the proven `prognos` build/packaging toolchain, hits the 1M-patient `~30–40s` / `<2 GB` streaming RSS target without a rewrite, and guarantees **single-source-of-truth hazard math** between event generation and oracle evaluation.

### ADR-003: Unified General-Population Database + Multi-Site Networks
- **Decision:** Generate a single coherent general-population database (`gp`, `claims`, `ehr`, or `linked`, defaulting to `dgp_version=3`) in which all major chronic/acute clinical pathways (65 RxNorm ingredients, 40 LOINCs, 23 procedures, 100 structured background ICD-10-CM conditions, 25 negative controls) coexist inside the same patients via a shared 5-factor multimorbidity copula, 4D orthogonal unmeasured confounding, and 10-cluster feature geometry. Support multi-site federated studies (`NetworkSimulation` / `omopsimNetwork()`) with shared or independent populations and site-level random effects, plus optional pathway overrides (`true_log_hr`, `confounding_strength`).
- **Rationale:** Mirrors real OHDSI federated databases and avoids the Synthea trap of brittle per-disease toy modules.

### ADR-004: Zero-Friction 2-Tier BYOV Vocabulary Architecture
- **Decision:** Default `Vocab.core()` is bundled inside the wheel and embedded directly inside `omopsim-cli` (~80 KB Parquet across 12 tables, 513 verified Athena non-custom concepts + 1,210 `omopsim_bg` concepts) using **real standard OHDSI `concept_id`s** (`standard_concept = 'S'`), verbatim open-license vocabularies (OMOP structural, NLM RxNorm Current Prescribable Content + `drug_strength`, Regenstrief LOINC + UCUM, US Public Domain ICD-10-CM/ICD-9-CM), and clean-room `Synthetic ...` labels + Athena-verified minimal grouping DAG for SNOMED condition/visit ancestors (zero WHO ATC, SNOMED CT, CPT-4, or MedDRA redistribution). Power users can optionally compile local Athena CSVs via `omopsim vocab compile athena.zip` (`Vocab.athena()`).
- **Rationale:** Zero network/registration friction out of the box, 100% Apache-2.0 clean, and full compatibility with `prognos`, `FeatureExtraction`, `RiskScore`, `Circe`, `DQD`, `Achilles`, and `CDMConnector`.

### ADR-005: Deterministic Parallelism & `int32`-Safe Sequential Primary Keys
- **Decision:**
  1. Per-person RNG derives two independent `PCG64` streams via `SplitMix64(seed, person_id, domain_tag)` — one for **Layer 1 (biology)** and one for **Layer 2 (site observation lens)**.
  2. Simulation executes in fixed-size Rayon chunks (default `chunk_size = 8_192` persons). Chunks are emitted in strict deterministic `person_id` order (`1..=N`).
  3. Primary keys for every clinical event table (`condition_occurrence_id`, `drug_exposure_id`, `measurement_id`, etc.) are assigned as **1-based sequential integers** via per-chunk row-count prefix sums before Parquet flush.
- **Rationale:**
  - **Bit-for-bit thread invariance:** identical output across 1, 4, 16, or 64 threads.
  - **Exact prefix stability:** `N=10_000` is an exact prefix of `N=1_000_000` on every table and every ID.
  - **Cross-site biological coupling:** running the same `(population, clinical, seed)` under `gp`, `claims`, and `ehr` produces the *exact same latent patients and biological timelines*, isolating the observation lens $\mathcal{O}_s$.
  - **HADES / R `int32` safety:** sequential IDs remain `< 2^31 - 1` up to ~10M patients, avoiding silent 32-bit integer overflows in legacy R / `Andromeda` tools.

### ADR-006: Compact Oracle State + On-Demand Rao-Blackwellized Rust Evaluation
- **Decision:** Persist compact per-person latent state in an isolated `oracle/` directory (or `oracle` database schema) and compute forward-conditioned competing-risk cumulative incidence $p^*_{i,k}(t_0, h)$ (with Monte Carlo standard error `true_risk_se`), survival $S^*_{i,k}(h)$, exact structural hazard ratios `true_hr`, and counterfactuals $Y(0), Y(1)$ on demand via Rust kernels sharing `hazards.rs` directly with `biology.rs`. Defer specialized calibration-decomposition / grouping-loss helpers until needed.
- **Rationale:** Avoids disk explosion (`N × outcomes × horizons`) at 1M–10M scale while keeping `cdm.*` 100% pure OMOP CDM v5.4/v5.5.

---

## 3. Package & Module Layering

Enforced continuously via `import-linter` (`pyproject.toml`):

```text
Layer 5 (CLI):               omopsim._cli
Layer 4 (Network):           omopsim.network
Layer 3 (Orchestration):     omopsim.simulation, omopsim.validate
Layer 2 (Subsystems):        omopsim.oracle, omopsim.io, omopsim.vocab, omopsim.cohorts
Layer 1 (Declarative Specs): omopsim.population, omopsim.clinical, omopsim.site
Layer 0 (Core / Native):     omopsim._spec, omopsim._errors, omopsim._rust
```

### Zero-Python R Interface (`r/omopsimR/`)

`omopsimR` embeds the `omopsim-native` Rust crate directly in-process via `extendr` (with `Vocab.core()` bundled and zero subprocess or temporary CSV marshaling). It loads Parquet directly into DuckDB or SQLite via native `DBI`/`duckdb`/`RSQLite`, exposing `omopsimCdm()` for DARWIN EU `CDMConnector`, `omopsimConnectionDetails()` for OHDSI HADES `DatabaseConnector`, `omopsimNetwork()` for federated multi-site studies, and `omopsimEvaluateOracleRisk()` / `omopsimTrueHr()` / `omopsimMarginalEffect()` for exact Rust Oracle parity without Python. Standalone CRAN/release tarballs are staged by `tools/stage_cran_tarball.py`.

### Python / Rust Seam

1. Python builds immutable, validated config objects (`Population`, `ClinicalModel`, `SiteProfile`, `Vocab`, `Simulation`) and compiles them into a canonical JSON `SimulationSpec` (with schema version and canonical SHA-256 hash stored in `cdm_source` / `oracle_metadata`).
2. Rust (`omopsim._native`) receives the `SimulationSpec` JSON, vocabulary Parquet paths, output directory, and thread/chunk settings; streams chunk-ordered Parquet files directly to disk (`cdm/*.parquet` + optional `oracle/*.parquet`) without materializing giant Python objects in RAM.
3. Python sinks (`to_parquet`, `to_duckdb`, `to_postgresql`) expose zero-copy DuckDB views or materialized OMOP v5.4 tables, and bulk ADBC PostgreSQL ingestion.

---

## 4. Rust Crate Architecture (`rust/src/`)

| Module | Responsibility |
|---|---|
| `lib.rs` | PyO3 `_native` module registration & thin Python bindings |
| `pipeline.rs` | Shared config loading, vocab provenance, thread-scoping, and generation/info orchestration for `omopsim-cli` and `omopsimR` |
| `presets.rs` | Canonical `SiteProfile` presets, `SimulationSpec` builders, and SHA-256 canonicalization |
| `core_vocab.rs` | Embedded Tier-0 OMOP vocabulary Parquets (via `build.rs`) and Tier-1 Athena copy/digest helpers |
| `vocab_index.rs` | Compact in-memory Tier-0/Tier-1 leaf-scattering and negative-control index |
| `calendar.rs` | Pure-integer ISO date/epoch calendar arithmetic |
| `sha256.rs` | Zero-dependency FIPS 180-4 SHA-256 implementation |
| `ou_labs.rs` | Strictly forward-adapted continuous-time Ornstein-Uhlenbeck biomarker chains |
| `sccs.rs` | Forward-causal self-controlled case series (SCCS) bivariate point process |
| `oracle_prep.rs` | Direct Parquet-to-cohort oracle feature reconstruction |
| `rng.rs` | `SplitMix64` key derivation + NumPy-compatible `PCG64` (`bio` & `site` streams) + standard Normal / Exponential / Gamma / Zipf / Poisson samplers |
| `spec.rs` | `serde` structs for `SimulationSpec` and strict parameter validation |
| `biology.rs` | Layer 1: demographics, 5-factor Gaussian copula + $U^{\text{unobs}}$, piecewise-Weibull/Gompertz + Ogata thinning competing risks, Hawkes cascades, OU biomarkers, treatment & PDC, negative controls |
| `hazards.rs` | Single-source-of-truth piecewise-constant / Gompertz / seasonal-Hawkes hazard & competing-risk kernels shared by `biology.rs` and `oracle.rs` |
| `oracle.rs` | Rao-Blackwellized forward-conditioned competing-risk CIF $p^*$ (+ `true_risk_se`), survival $S^*$, structural `true_hr`, conditional HR, counterfactuals, and marginal causal effects |
| `lens.rs` | Layer 2: `SiteProfile` observation projection (`claims`, `gp`, `ehr`, `linked`), visit generation, causal MNAR lab ordering, inline per-patient `condition_era` & `drug_era` (30-day persistence) |
| `writer.rs` | Chunked Rayon pool → SoA Arrow/Parquet buffers → sequential ID prefix sums → Zstd Parquet files (CDM v5.4 & v5.5) |

---

## 5. Performance & Resource Budgets (v0.1 Gate)

Assuming ~150 total clinical rows per patient:

| Scale | Approx. Rows | Target Wall Time | Peak RSS |
|---|---|---|---|
| `10,000` patients | ~1.5M | `< 0.5 s` | `< 150 MB` |
| `100,000` patients | ~15M | `1.5–4 s` | `< 500 MB` |
| `1,000,000` patients | ~170M clinical | `~30–40 s` laptop (`5–12 s` 32-core) | `< 2.0 GB` (Parquet streaming) |

Peak RSS stays bounded by `O(num_threads × chunk_size × rows_per_person)` rather than `O(N)` because each completed chunk is flushed to Parquet row groups and its buffers are reused.
