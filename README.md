# `omopsim`

[![CI](https://github.com/egillax/omopsim/actions/workflows/ci.yml/badge.svg)](https://github.com/egillax/omopsim/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-egillax.github.io%2Fomopsim-0e7490)](https://egillax.github.io/omopsim/)
[![Release](https://img.shields.io/github/v/release/egillax/omopsim)](https://github.com/egillax/omopsim/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Deterministic synthetic observational health data generator native to the **Observational Medical Outcomes Partnership Common Data Model (OMOP CDM v5.4 and v5.5)** with zero protected health information (PHI), implemented in Rust with **Python**, zero-Python **R (`omopsimR`)**, and standalone command-line (**CLI**) interfaces.

Documentation and benchmarks: **[egillax.github.io/omopsim](https://egillax.github.io/omopsim/)**

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and teaching—never clinical evidence.

---

## Overview

- **Two-layer data-generating process (DGP, `dgp_version=3` default):** Separates continuous-time latent clinical biology (5-factor copula, 4-dimensional orthogonal unmeasured confounding, 10 feature clusters, 65 RxNorm drug ingredients, 40 Ornstein–Uhlenbeck LOINC labs, 23 procedures, 100 structured background ICD-10-CM conditions, and 25 disjoint exact-null negative controls) from healthcare-system observation lenses: general practice (`gp`), insurance claims (`claims`), hospital electronic health record (`ehr`), and linked registry (`linked`).
- **Isolated analytical oracle (`oracle.*`):** Evaluates forward-conditioned competing-risk cumulative incidence (`predict_risk` with Monte Carlo standard error `true_risk_se`), exact structural hazard ratios (`true_hr`), counterfactuals (`counterfactuals`, `marginal_effect`), phenotype sensitivity and positive predictive value (`evaluate_phenotype`), incidence and prevalence, drug utilization (`true_drug_utilization`), and self-controlled case series incidence rate ratios (`true_irr`) using the same Rust hazard kernels used during generation.
- **Federated multi-site simulation:** `NetworkSimulation` (Python) and `omopsimNetwork()` (R) generate multi-database studies across five built-in healthcare archetypes (`eu_gp`, `us_commercial_claims`, `us_medicare_claims`, `hospital_ehr`, `nordic_linked`) in `independent` or `coupled` population modes.
- **2-tier clean-room vocabulary:** Bundles an 80 KB offline `Vocab.core()` (513 verified Athena non-custom concepts across OMOP structural vocabularies, NLM RxNorm, LOINC, UCUM, and ICD-10-CM/ICD-9-CM; zero SNOMED CT, WHO ATC, CPT-4, or MedDRA redistribution), plus `omopsim vocab compile athena.zip` (`Vocab.athena()`) for full Athena leaf scattering.
- **CPU performance & determinism:** Thread-invariant, prefix-stable `SplitMix64 -> PCG64` Rust + Rayon engine streaming 1,000,000 patients (~171M clinical rows) in ~33–36 s at ~1.06 GB peak streaming Parquet memory (resident set size, RSS).

---

## Quickstart

### Python (3.11–3.14)

Install a prebuilt `abi3` wheel from [GitHub Releases](https://github.com/egillax/omopsim/releases) or build from source:

```bash
pip install git+https://github.com/egillax/omopsim.git
```

```python
import omopsim as osim

sim = osim.Simulation(
    population=osim.Population(n=20_000, calendar=("2016-01-01", "2024-12-31")),
    clinical=osim.ClinicalModel.general_population(),
    site=osim.SiteProfile.preset("ehr"),  # "gp" | "claims" | "ehr" | "linked"
    vocab=osim.Vocab.core(),  # or osim.Vocab.athena("./athena_pq")
    cdm_version="5.5",  # "5.4" (default) or "5.5"
    seed=42,
)

with sim.generate("./out_ehr", oracle=True) as run:
    con = run.to_duckdb("./out_ehr.duckdb")
    con.close()

    cohort = {"person_id": [1, 2, 3], "cohort_start_date": ["2020-01-01"] * 3}
    risks = run.oracle.predict_risk(cohort, outcome="gi_bleed", horizon_days=730)
    hr = run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
    cf = run.oracle.counterfactuals(
        cohort,
        outcome="gi_bleed",
        treat_1="celecoxib",
        treat_0="non_selective_nsaid",
        horizon_days=365,
    )
```

### R (`omopsimR` — zero Python, zero Rust compiler required)

`omopsimR` invokes precompiled `omopsim-cli` release binaries directly and connects to both **DARWIN EU** (`CDMConnector`) and **OHDSI HADES** (`DatabaseConnector`, `PatientLevelPrediction`, `CohortMethod`).

```r
remotes::install_github("egillax/omopsim", subdir = "r/omopsimR")
omopsimR::omopsimInstallCli()

library(omopsimR)

ds <- omopsimGenerate(
  outDir = "./out_gp",
  n = 20000L,
  site = "gp",
  cdmVersion = "5.4",
  seed = 42L,
  format = "duckdb"
)

cdm <- omopsimCdm(ds)                     # DARWIN EU CDMConnector
conn <- omopsimConnectionDetails(ds)      # OHDSI HADES DatabaseConnector

net <- omopsimNetwork(
  outDir = "./out_net",
  sites = c("eu_gp", "us_commercial_claims", "hospital_ehr", "nordic_linked"),
  nPerSite = 10000L,
  seed = 2026L
)
```

### CLI

```bash
# Generate 100k GP patients to Parquet + DuckDB and validate CDM contracts
omopsim generate --profile gp --n 100000 --cdm-version 5.5 --seed 42 --out ./gp_100k --duckdb ./gp_100k.duckdb
omopsim validate ./gp_100k

# Optional Tier-1 Athena compilation for full SNOMED/ATC leaf scattering
omopsim vocab compile /path/to/athena.zip --out ./athena_parquet
```

---

## Validation Summary

| Check | Result |
| --- | --- |
| OHDSI DataQualityDashboard 2.9.1 (`4 sites × CDM v5.4 & v5.5`) | 10,376 / 10,376 passed (0 failures, 0 SQL errors) |
| OHDSI Achilles 1.7.2 | 0 SQL errors (277 analyses, 84 distributions) |
| 1M-patient Tier-1 Athena generation (`4 × 250k`) | 36.5 s (27,421 pts/s), 6.02 GB Zstd Parquet, 1.06 GB peak memory (RSS) |
| Multi-site `CohortMethod` + `EmpiricalCalibration` (1M Athena) | Osteoarthritis celecoxib vs non-selective NSAID: 4/4 sites calibrated 95% confidence interval coverage (hazard ratio 0.839, true 0.705); atrial fibrillation DOAC vs warfarin: calibrated HR 0.911 (true 0.905); type 2 diabetes SGLT2i vs sulfonylurea: calibrated HR 1.021 (true 1.000); negative-control Type-I error 3.2% |
| Multi-task `PatientLevelPrediction` + 8-endpoint Oracle (1M Athena) | 32/32 site × outcome cells scored against exact Oracle; hospital EHR gastrointestinal bleed area under the receiver operating characteristic curve (AUROC) 0.716 (Cox expected-to-observed ratio 1.13); positive EHR lab-presence AUROC lift (+0.0055 heart failure, +0.0026 myocardial infarction) vs near-zero in claims |

Full tables and reproducible scripts: [benchmarks/realism_and_speed.md](benchmarks/realism_and_speed.md) and [egillax.github.io/omopsim/benchmarks.html](https://egillax.github.io/omopsim/benchmarks.html).

## Scope & Current Limitations

- Adult general population only (pediatric, neonatal, and obstetric pathways are not modeled).
- No unstructured clinical text (`note` / `note_nlp`), imaging, or genomic tables.
- Prescribing depends on diagnoses, latent severity, and secular trends rather than real-time lab-value titration loops.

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

Design specifications: [design/architecture.md](design/architecture.md) · [design/dgp_spec.md](design/dgp_spec.md) · [design/vocab_manifest.md](design/vocab_manifest.md) · [design/omop_v54_contract.md](design/omop_v54_contract.md).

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
