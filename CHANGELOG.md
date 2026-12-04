# Changelog

All notable changes to `omopsim` are documented in this file.

## [Unreleased]

### R Package (`omopsimR`) & CRAN Readiness
- **In-Process Native Rust Engine (`extendr`):** `omopsimR` now embeds `omopsim-native` directly inside the R shared library via `extendr` (removing subprocess calls, temp CSV marshaling, and external binary downloads).
- **New R Oracle Exports:** Added `omopsimTrueHr()` (closed-form structural hazard ratio) and `omopsimMarginalEffect()` (counterfactual marginal risk difference, risk ratio, RMST difference, and marginal Cox HR), plus `threads` and `athenaDir` support on `omopsimNetwork()`.
- **CRAN Hygiene & Lean R Dependencies:** Trimmed `omopsimR` dependencies to `Imports: DBI, duckdb` and `Suggests: DatabaseConnector, testthat` (removing `omopsimCdm()`, `jsonlite`, `RSQLite`, `bit64`, and `dplyr` dependencies), added `tools/stage_cran_tarball.py` (offline vendored tarball < 5 MB with `inst/AUTHORS` attribution), isolated DuckDB storage (`shared_home = FALSE`), respected `_R_CHECK_LIMIT_CORES_` thread caps, and added runnable `\examples{}` across all exported Rd pages.
- **SQLite, Legacy DGP & Runtime Simplification:**
  - Dropped SQLite export (`load_parquet_into_sqlite()`, `SimulationRun.to_sqlite()`, `--sqlite`) and the `omopsim fixture build` CLI subcommand in favor of native Parquet + DuckDB + PostgreSQL sinks.
  - Dropped legacy `dgp_version=1` and `dgp_version=2` replay paths (enforcing single-DGP `dgp_version=3` across Rust, Python, and R) and removed the superseded DuckDB-SQL oracle path.
  - Relocated the 2,897-line clean-room vocabulary generator out of the runtime package (`src/omopsim/vocab/_core_data.py` -> `tools/build_core_vocab.py`).
  - Deduplicated Rust orchestration (`rust/src/pipeline.rs`, `rust/src/network.rs`, `rust/build.rs`), dropped unused `flate2`/`lz4`/`bytes` Rust dependencies, removed the `omopsim._rust` shim, and consolidated shared Python spec validators, SQL path/identifier helpers, and JSON/TOML config I/O in `omopsim._spec`.

## [0.1.0] - 2026-12-04

Initial public release of `omopsim` (`Python`, zero-Python R `omopsimR`, and standalone Rust `omopsim-cli`).

### Core Engine & Data Generating Process (DGP, `dgp_version=3`, default)
- **Two-Layer Causal DGP ($\mathcal{D}_s = \mathcal{O}_s \circ \mathcal{B}$):** Decouples continuous-time latent clinical biology from healthcare-system observation lenses (`gp`, `claims`, `ehr`, `linked`) using thread-invariant, prefix-stable `SplitMix64 → PCG64` per-person streams.
- **Layer 1 Realism (`dgp_version=3`):**
  - 5-factor Gaussian copula multimorbidity + 4-dimensional orthogonal unmeasured confounding (`u_unobs_4`) + 10 correlated feature clusters (`effective_rank_ratio` `0.76–0.78`).
  - **65 verified RxNorm ingredients** including guideline-driven 4-class HTN (`ACEi`, `ARB`, `CCB`, `Thiazide`), 4-class T2DM (`Metformin`, `Sulfonylurea`, `SGLT2i`, `GLP-1 RA`), AFib (`DOAC`, `Warfarin`), OA (`Celecoxib`, `NSAIDs`, `PPIs`), statins, beta-blockers, and acute therapies.
  - **40 LOINC measurement panels** with site-invariant continuous-time Ornstein-Uhlenbeck longitudinal trajectories, **23 procedures**, **100 structured ICD-10-CM background diseases**, and **25 disjoint exact-null negative controls**.
  - Acute Hawkes respiratory/cardiorenal cascades and prospective acuity episodes.
- **Layer 2 Healthcare-System Lens (`SiteProfile`):**
  - Realistic site signatures: claims vitals capture (`1.2–1.7%` vs `90–94%` GP/EHR), commercial 18–64 age cliff, EU GP GDPR race suppression, ER/IP visit rates, secondary IP coding, calibrated GI bleed PPV (`0.64–0.83`), orthogonal LTFU floor, and prospective Agniel (2018) EHR acute lab-workup ordering.
  - Configurable site perturbations and ETL-quirk toggles for robustness testing.
- **Rao-Blackwellized Ground-Truth Oracle (`oracle.*`):**
  - Exact structural hazard ratios (`true_hr`), counterfactuals (`counterfactuals`), and forward-conditioned competing-risk cumulative incidence (`predict_risk` + `true_risk_se`) across all **8 clinical endpoints** (`ami`, `stroke`, `gi_bleed`, `chf`, `ckd`, `dementia`, `nausea`, `sepsis`), mortality, and negative controls.

### Multi-Site Networks, R Package & Vocabulary
- **Multi-Site Federated Networks:** `NetworkSimulation` / `NetworkOracle` in Python and `omopsimNetwork()` in `omopsimR` with shared or independent populations and site-level random effects.
- **Zero-Python R Package (`omopsimR`):** Native R wrapper over `omopsim-cli` with `omopsimInstallCli()` (auto-downloading verified precompiled GitHub Release binaries), `omopsimGenerate()`, `omopsimNetwork()`, `omopsimCdm()` (DARWIN EU `CDMConnector`), `omopsimConnectionDetails()` (OHDSI HADES `DatabaseConnector`), and `omopsimEvaluateOracleRisk()`.
- **2-Tier Clean-Room Vocabulary:** Bundled 80 KB offline `Vocab.core()` (513 verified Athena non-custom concepts; zero SNOMED CT, WHO ATC, CPT-4, or MedDRA redistribution) plus `omopsim vocab compile` (`Vocab.athena()`) for full Tier-1 Athena leaf scattering.
- **OMOP CDM v5.4 & v5.5 Compliance:** Passes **10,376 / 10,376 (100.00%) OHDSI DataQualityDashboard 2.9.1 checks** across all 4 site profiles and both CDM versions, plus OHDSI `Achilles 1.7.2`, `PatientLevelPrediction`, `CohortMethod`, `EmpiricalCalibration`, `SelfControlledCaseSeries`, `CDMConnector`, and `prognos`.
