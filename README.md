# `omopsim`

[![CI](https://github.com/egillax/omopsim/actions/workflows/ci.yml/badge.svg)](https://github.com/egillax/omopsim/actions/workflows/ci.yml)
[![Docs](https://img.shields.io/badge/docs-egillax.github.io%2Fomopsim-0f766e)](https://egillax.github.io/omopsim/)
[![Release](https://img.shields.io/github/v/release/egillax/omopsim)](https://github.com/egillax/omopsim/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Deterministic synthetic **Observational Medical Outcomes Partnership Common Data Model (OMOP CDM v5.4 and v5.5)** generator with zero protected health information (PHI), built in Rust with **Python**, zero-Python **R (`omopsimR`)**, and standalone command-line (**CLI**) interfaces.

Real clinical databases hide counterfactual outcomes, unmeasured confounding, and the Bayes-optimal prediction ceiling behind privacy walls; small static fixtures lack scale and cross-site shift. `omopsim` separates latent clinical biology from healthcare-system observation lenses (`gp`, `claims`, `ehr`, `linked`) and pairs every database with an isolated analytical oracle built from the same hazard kernels.

Website, guides, and benchmarks: **[egillax.github.io/omopsim](https://egillax.github.io/omopsim/)**

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and teaching—never clinical evidence.

---

## Core Capabilities

- **Two-layer data-generating process (DGP):** Separates continuous-time latent clinical biology (multimorbidity copula, tunable unmeasured confounding, 65 RxNorm drugs, 40 Ornstein–Uhlenbeck LOINC labs, 23 procedures, 100 structured background diseases, 25 disjoint exact-null negative controls) from healthcare-system observation filters (`gp`, `claims`, `ehr`, `linked`).
- **Isolated analytical oracle (`oracle.*`):** Evaluates competing-risk cumulative incidence via Rao-Blackwellized Monte Carlo integration of the generative hazard kernels (`predict_risk` + `true_risk_se`), closed-form structural hazard ratios (`true_hr`), individual counterfactuals (`counterfactuals`, `marginal_effect`), phenotype sensitivity and PPV (`evaluate_phenotype`), incidence/prevalence, drug utilization, and self-controlled case series (SCCS) incidence rate ratios strictly from `<= cohort_start_date`.
- **Multi-site federated networks:** `NetworkSimulation` (Python) and `omopsimNetwork()` (R) simulate multi-database studies across five healthcare archetypes (`eu_gp`, `us_commercial_claims`, `us_medicare_claims`, `hospital_ehr`, `nordic_linked`) in `independent` or `coupled` population modes.
- **2-tier clean-room vocabulary:** Bundles an 80 KB offline `Vocab.core()` (513 verified Athena non-custom concepts from OMOP structural vocabularies, NLM RxNorm, LOINC, UCUM, and ICD-10-CM/ICD-9-CM; zero SNOMED CT, WHO ATC, CPT-4, or MedDRA redistribution), plus `omopsim vocab compile athena.zip` (`Vocab.athena()`) for full Athena leaf scattering.
- **CPU performance & determinism:** Thread-invariant, prefix-stable `SplitMix64 -> PCG64` Rust engine streaming directly to Zstd Parquet, DuckDB, SQLite, and PostgreSQL.

---

## Quickstart

### Python (3.11–3.14)

Install a prebuilt `abi3` wheel directly from [GitHub Releases](https://github.com/egillax/omopsim/releases) (no Rust toolchain needed — pick the Linux, macOS, or Windows wheel for your platform):

```bash
pip install https://github.com/egillax/omopsim/releases/download/v0.1.0/omopsim-0.1.0-cp311-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl
```

Or build from source (requires Rust >= 1.85):

```bash
pip install "omopsim @ git+https://github.com/egillax/omopsim.git"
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
    rows = con.execute(
        "SELECT person_id, MIN(condition_start_date)::VARCHAR "
        "FROM main.condition_occurrence "
        "WHERE condition_concept_id = 80180 GROUP BY 1 LIMIT 50"
    ).fetchall()
    con.close()

    cohort = {
        "person_id": [r[0] for r in rows],
        "cohort_start_date": [r[1] for r in rows],
    }
    risks = run.oracle.predict_risk(cohort, outcome="gi_bleed", horizon_days=365)
    hr = run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
```

### R (`omopsimR` — zero Python, embedded native Rust via `extendr`)

`omopsimR` compiles the native Rust engine directly into the R package via `extendr` (no Python, no `reticulate`, and no external CLI binary needed) and connects to DARWIN EU (`CDMConnector`) and OHDSI HADES (`DatabaseConnector`). Requires Rust >= 1.85 when installing from source.

```r
# Install self-contained offline vendored source tarball from GitHub Releases:
install.packages(
  "https://github.com/egillax/omopsim/releases/latest/download/omopsimR_0.1.0.tar.gz",
  repos = NULL,
  type = "source"
)

library(omopsimR)

ds <- omopsimGenerate(
  outDir = "./out_gp",
  n = 20000L,
  site = "gp",
  cdmVersion = "5.4",
  seed = 42L,
  format = "duckdb"
)

cdm  <- omopsimCdm(ds)                     # DARWIN EU CDMConnector
conn <- omopsimConnectionDetails(ds)       # OHDSI HADES DatabaseConnector
hr   <- omopsimTrueHr(ds, "gi_bleed", "celecoxib", "non_selective_nsaid")

net <- omopsimNetwork(
  outDir = "./out_net",
  sites = c("eu_gp", "us_commercial_claims", "hospital_ehr", "nordic_linked"),
  nPerSite = 10000L,
  seed = 2026L
)
```

### Command-Line Interfaces

```bash
# Standalone zero-Python binary from GitHub Releases (Parquet output)
omopsim-cli generate --site gp --n 100000 --seed 42 --out ./gp_100k
omopsim-cli info

# Python CLI adds DuckDB materialization, validation, and Athena compilation
omopsim generate --profile gp --n 100000 --cdm-version 5.5 --seed 42 --out ./gp_100k --duckdb ./gp_100k.duckdb
omopsim validate ./gp_100k
omopsim vocab compile /path/to/athena.zip --out ./athena_parquet
```

---

## Validation Summary

| Benchmark | Measured Result |
| --- | --- |
| OHDSI DataQualityDashboard 2.9.1 (`4 sites × CDM v5.4 & v5.5`) | 10,376 / 10,376 passed (0 failures, 0 SQL errors) |
| OHDSI Achilles 1.7.2 | 0 SQL errors (277 analyses, 84 distributions) |
| 1M patients, single-site `Vocab.core()` (24 vCPUs) | 33.3 s (5.14 M rows/s), 2.03 GB Zstd Parquet, 1.06 GB peak RSS |
| 1M patients, 4-site Tier-1 Athena (32 threads) | 36.5 s (27,421 patients/s), 6.02 GB total Zstd Parquet |
| `CohortMethod` + `EmpiricalCalibration` (1M Athena) | AFib DOAC vs warfarin cal HR 0.911 (true 0.905); T2DM SGLT2i vs SU cal HR 1.021 (true 1.000); OA celecoxib vs nsNSAID 4/4 per-site CI coverage (pooled cal HR 0.839, true 0.705); negative-control Type-I error 3.2% |
| `PatientLevelPrediction` vs. Oracle (Hospital EHR, 250k) | All 8 endpoints scored against Oracle ceiling; GI bleed AUROC 0.716 (Oracle 0.790, Cox E/O 1.13); EHR lab-presence AUROC lift +0.0055 (CHF) / +0.0026 (AMI) vs near-zero in claims |

Full tables, plots, and reproducible scripts: [benchmarks/realism_and_speed.md](benchmarks/realism_and_speed.md) and [egillax.github.io/omopsim/benchmarks.html](https://egillax.github.io/omopsim/benchmarks.html).

## Scope & Current Limitations

- Adult general population only (pediatric, neonatal, and obstetric pathways are not currently modeled).
- No unstructured clinical notes (`note` / `note_nlp`), imaging, or genomic tables.
- Prescribing responds to diagnoses, latent severity, and secular trends rather than real-time lab-value titration loops.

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
NOT_CRAN=true R CMD INSTALL --install-tests --no-multiarch r/omopsimR
Rscript -e 'testthat::test_package("omopsimR", stop_on_failure = TRUE)'
python3 tools/stage_cran_tarball.py --out-dir /tmp/cran_out --max-mb 5.0
```

Design specifications: [design/architecture.md](design/architecture.md) · [design/dgp_spec.md](design/dgp_spec.md) · [design/vocab_manifest.md](design/vocab_manifest.md) · [design/omop_v54_contract.md](design/omop_v54_contract.md).

## Citation

```bibtex
@software{fridgeirsson2026omopsim,
  author  = {Fridgeirsson, Egill},
  title   = {omopsim: Deterministic Multi-Modality Synthetic OMOP CDM Generator with Analytical Oracle},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/egillax/omopsim},
  license = {Apache-2.0}
}
```
