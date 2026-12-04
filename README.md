# `omopsim`

[![CI](https://github.com/egillax/omopsim/actions/workflows/ci.yml/badge.svg)](https://github.com/egillax/omopsim/actions/workflows/ci.yml)
[![Website & Docs](https://img.shields.io/badge/docs-egillax.github.io%2Fomopsim-0d9488)](https://egillax.github.io/omopsim/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**Fast, deterministic, zero-PHI synthetic observational health data generator native to OMOP CDM v5.4 and v5.5** — powered by Rust + Parquet with native **Python**, zero-Python **R (`omopsimR`)**, and standalone **CLI** interfaces.

Built for OHDSI HADES and DARWIN EU method benchmarking, clinical prediction & causal-inference evaluation with exact ground truth, federated multi-site transportability studies, and pipeline testing.

**[Explore the Website & Docs → `egillax.github.io/omopsim`](https://egillax.github.io/omopsim/)**

---

## Why `omopsim`?

- **One Unified General-Population CDM (`dgp_version=3`, default):** Generate a single coherent 10k–10M patient database containing 65 RxNorm drugs, 40 LOINC lab/vital panels, 23 procedures, 100 structured background diseases, 25 disjoint exact-null negative controls, and correlated multimorbidity clusters—then query it with standard OHDSI cohort definitions (`Circe`, `PhenotypeLibrary`, `CohortGenerator`, `PatientLevelPrediction`, `CohortMethod`, `SelfControlledCaseSeries`, `CDMConnector`, `prognos`).
- **Strictly Forward-in-Time Two-Layer Causal DGP ($\mathcal{D}_s = \mathcal{O}_s \circ \mathcal{B}$):** Separates **Layer 1** latent clinical biology (5-factor Gaussian copula multimorbidity, 4-dimensional orthogonal unmeasured confounding, piecewise-constant competing risks + Hawkes respiratory/acute cascades, guideline-driven 4-class HTN/T2DM/AFib/OA prescribing, provider IVs, chronological Ornstein-Uhlenbeck longitudinal labs) from **Layer 2** healthcare-system observation lenses (`gp`, `claims`, `ehr`, `linked`) capturing claims vitals sparsity, commercial age cliffs, EU GDPR race suppression, Agniel (2018) EHR lab-presence signals, and site-specific mortality/LTFU capture.
- **Rao-Blackwellized Forward-Conditioned Ground-Truth Oracle (`oracle.*`):** Persists compact latent state outside `cdm.*` and evaluates exact structural hazard ratios (`true_hr`), individual counterfactuals (`counterfactuals`), and competing-risk cumulative incidence (`predict_risk` with Monte Carlo SE `true_risk_se`) across all **8 clinical endpoints** (`ami`, `stroke`, `gi_bleed`, `chf`, `ckd`, `dementia`, `nausea`, `sepsis`), mortality, and negative controls using the exact same Rust hazard kernels.
- **Multi-Site Federated Networks:** Simulate multi-database networks (`NetworkSimulation` in Python, `omopsimNetwork()` in R) with shared or independent populations, site-level random effects, and cross-site transportability evaluation.
- **Clean-Room 2-Tier Vocabulary:** Ships an **80 KB** offline `Vocab.core()` (513 verified Athena non-custom concepts across OMOP structural, NLM RxNorm, LOINC, UCUM, ICD-10-CM/9-CM; zero WHO ATC, SNOMED CT, CPT-4, or MedDRA bulk redistribution), plus `omopsim vocab compile athena.zip` (`Vocab.athena()`) for full Tier-1 Athena leaf scattering.
- **Million-Patient Speed, Bit-Exact Determinism:** Thread-invariant, prefix-stable `SplitMix64 → PCG64` Rust + Rayon engine streaming **1,000,000 patients (~171M clinical rows) in ~33–36 seconds** (`~1.06 GB` streaming Parquet RSS), passing **10,376 / 10,376 (100.00%) OHDSI DataQualityDashboard 2.9.1 checks** on CDM v5.4 & v5.5.

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and educational use—never clinical evidence.

---

## Quickstart

### Python

```bash
pip install omopsim
```

```python
import omopsim as osim

sim = osim.Simulation(
    population=osim.Population(n=20_000, calendar=("2016-01-01", "2024-12-31")),
    clinical=osim.ClinicalModel.general_population(),
    site=osim.SiteProfile.preset("gp"),  # "gp" | "claims" | "ehr" | "linked"
    vocab=osim.Vocab.core(),  # or osim.Vocab.athena("/path/to/athena_parquet")
    cdm_version="5.5",  # "5.4" (default) or "5.5"
    seed=42,
)

with sim.generate("./out_gp", oracle=True) as run:
    # Materialize into DuckDB (pure CDM in main.*, isolated oracle.* schema)
    con = run.to_duckdb("./out_gp.duckdb")
    con.close()

    # Evaluate exact forward-conditioned competing-risk ground truth
    cohort = {
        "person_id": [1, 2, 3],
        "cohort_start_date": ["2020-01-01", "2020-01-01", "2020-01-01"],
    }
    risks = run.oracle.predict_risk(cohort, outcome="gi_bleed", horizon_days=730)
    cf = run.oracle.counterfactuals(
        cohort,
        outcome="gi_bleed",
        treat_1="celecoxib",
        treat_0="non_selective_nsaid",
        horizon_days=365,
    )
```

### R (`omopsimR` — Zero Python, Zero Rust Compiler Required)

`omopsimR` drives the standalone precompiled Rust `omopsim-cli` binary directly and plugs into both **OHDSI HADES** (`DatabaseConnector`, `PatientLevelPrediction`, `CohortMethod`, `SelfControlledCaseSeries`) and **DARWIN EU** (`CDMConnector`, `IncidencePrevalence`, `DrugUtilisation`).

```r
# Install R package from GitHub and fetch precompiled omopsim-cli binary
remotes::install_github("egillax/omopsim", subdir = "r/omopsimR")
omopsimR::omopsimInstallCli()

library(omopsimR)

# Generate a 20k-patient OMOP CDM v5.4 DuckDB database + oracle
ds <- omopsimGenerate(
  outDir = "./out_gp",
  n = 20000L,
  site = "gp",
  cdmVersion = "5.4",
  seed = 42L,
  format = "duckdb"
)

# Connect to DARWIN EU (CDMConnector) or OHDSI HADES (DatabaseConnector)
cdm <- omopsimCdm(ds)
connDetails <- omopsimConnectionDetails(ds)

# Or simulate a 4-site federated network in one call
net <- omopsimNetwork(
  outDir = "./out_net",
  sites = c(eu_gp = "gp", us_claims = "claims", hospital_ehr = "ehr", nordic = "linked"),
  nPerSite = 10000L,
  seed = 2026L
)
```

### CLI

```bash
# Generate 100k GP patients in OMOP CDM v5.5 to Parquet + DuckDB and validate
omopsim generate --profile gp --n 100000 --cdm-version 5.5 --seed 42 --out ./gp_100k --duckdb ./gp_100k.duckdb
omopsim validate ./gp_100k

# Optional Tier-1 full Athena vocabulary compilation (zero bulk redistribution in wheel)
omopsim vocab compile /path/to/athena.zip --out ./athena_parquet
```

---

## Validation Highlights (`1,000,000` Patients, Tier-1 Athena & OHDSI HADES)

| Validation Gate | Result (`dgp_version=3`) |
| --- | --- |
| **OHDSI DataQualityDashboard 2.9.1** (`4 sites × CDM v5.4 & v5.5`) | **10,376 / 10,376 checks passed (100.00%, 0 errors)** |
| **OHDSI Achilles 1.7.2** | `0` SQL errors (`277` analyses + `84` distributions) |
| **1M-Patient Generation (4 × 250k Tier-1 Athena)** | **`36.5 s`** (`27,421 pts/s`), `6.02 GB` Zstd Parquet (`1.06 GB` streaming RSS) |
| **Multi-Site OHDSI `CohortMethod` + `EmpiricalCalibration`** | `OA Celecoxib vs NSAID` **4/4 sites** calibrated CI coverage (`HR 0.839`, true `0.705`); `AFib DOAC vs Warfarin` `Cal HR 0.911` (true `0.905`); `T2DM SGLT2i vs SU` `Cal HR 1.021` (true `1.000`); NC Type-I error `7.6% → 3.2%` |
| **Multi-Task `PatientLevelPrediction` + Exact 8-Endpoint Oracle** | All **32/32** site × outcome cells scored against exact Oracle; EHR GI Bleed AUROC **`0.716`** (E/O `0.80` LR / `1.13` Cox); positive EHR Agniel (2018) lab-presence lift (`+0.0055` CHF, `+0.0026` AMI) vs near-zero in claims |
| **Clinical Site Signatures** | Claims vitals `1.2–1.7%` vs GP `93.7%` / EHR `90.1%`; Commercial 18–64 age cliff (`p90 = 64`, zero `80+`); EU GP GDPR `0%` race; GI Bleed 1-code PPV `0.64–0.83` (`def3` IP/ER `0.93–0.97`) |

See [benchmarks/realism_and_speed.md](benchmarks/realism_and_speed.md) and the full [Benchmarks Explorer](https://egillax.github.io/omopsim/benchmarks.html) for detailed tables and reproducible scripts.

---

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run ty check --error-on-warning
uv run lint-imports
cargo clippy --manifest-path rust/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path rust/Cargo.toml --lib
uv run pytest
R CMD INSTALL --install-tests --no-multiarch r/omopsimR
OMOPSIM_CLI="$PWD/rust/target/release/omopsim-cli" Rscript -e 'testthat::test_package("omopsimR", stop_on_failure = TRUE)'
```

Technical specifications: [design/architecture.md](design/architecture.md) · [design/dgp_spec.md](design/dgp_spec.md) · [design/vocab_manifest.md](design/vocab_manifest.md) · [design/omop_v54_contract.md](design/omop_v54_contract.md).

## Citation

```bibtex
@software{fridgeirsson2026omopsim,
  author  = {Fridgeirsson, Egill},
  title   = {omopsim: Fast, Deterministic Multi-Modality Synthetic OMOP CDM Generator with Analytical Oracle},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/egillax/omopsim},
  license = {Apache-2.0}
}
```
