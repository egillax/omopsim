# `omopsim`

Fast, deterministic, zero-PHI synthetic observational health data generator native to **OMOP CDM v5.4 and v5.5**, powered by Rust + Parquet and built for method benchmarking, prediction/causal evaluation, pipeline testing, and multi-site simulation.

## Key Capabilities

- **Unified General-Population CDM:** Generate a single coherent 10k–10M patient population and query it directly with standard OHDSI cohort definitions (`Circe`, `PredictionTaskCatalogue`, `PhenotypeLibrary`, `prognos`, HADES).
- **Two-Layer DGP:** Separates latent clinical biology (5-factor Gaussian copula multimorbidity, continuous-time competing risks + Hawkes cascades, Ornstein-Uhlenbeck longitudinal labs, treatment channeling + provider IV + adherence, 25 exact-null negative controls) from healthcare-system observation profiles (`gp`, `claims`, `ehr`, `linked`).
- **Exact Analytical Ground-Truth Oracle:** Persists compact latent state in an isolated `oracle.*` schema and evaluates exact competing-risk cumulative incidence, counterfactuals, and true hazard ratios on demand using the same single-source-of-truth Rust hazard kernels.
- **Zero-Friction Standard Vocabulary (`Vocab.core()`):** Ships real standard OMOP `concept_id`s out of the box with zero extra downloads (`100.00%` OHDSI DataQualityDashboard pass rate on both **CDM v5.4** and **CDM v5.5** across all 4 site profiles), plus an optional Athena Parquet compiler (`omopsim vocab compile athena.zip`) for full-Athena leaf scattering.
- **High-Scale Rust Engine:** Deterministic, thread-invariant, prefix-stable `SplitMix64 -> PCG64` generation with inline era materialization and streaming Parquet, DuckDB, and ADBC PostgreSQL sinks (**1M GP patients / 162M CDM rows in 22.9 s and 1.0 GB peak RSS**).

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and educational use—never clinical evidence.

## Quickstart

```python
import omopsim as osim

sim = osim.Simulation(
    population=osim.Population(n=20_000, calendar=("2010-01-01", "2024-12-31")),
    clinical=osim.ClinicalModel.general_population(),
    site=osim.SiteProfile.preset("gp"),  # "claims" | "gp" | "ehr" | "linked"
    vocab=osim.Vocab.core(),  # or osim.Vocab.athena("/path/to/athena_parquet")
    cdm_version="5.5",  # "5.4" (default) or "5.5"
    seed=42,
)

run = sim.generate("./out_gp", oracle=True)

# Materialize into DuckDB (pure CDM in main.*, results.cohort, isolated oracle.*)
con = run.to_duckdb("./out_gp.duckdb")

# Query exact analytical ground truth from the same Rust hazard kernels
assert run.oracle is not None
risks = run.oracle.predict_risk(
    person_ids=[1, 2, 3],
    index_dates=["2020-01-01", "2020-01-01", "2020-01-01"],
    outcome="gi_bleed",
    horizon_days=730,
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

## Benchmarks & OHDSI Ecosystem Validation

See [benchmarks/realism_and_speed.md](benchmarks/realism_and_speed.md) for the complete head-to-head comparison against `Eunomia (GiBleed_5.3)`, OHDSI ecosystem validation (`DataQualityDashboard 2.9.1` 100.00% across all 4 sites, `Achilles 1.7.2`, `CDMConnector 2.5.1`, `PatientLevelPrediction 6.7.0`, `CohortMethod 6.0.2`, `EmpiricalCalibration 3.1.4`, `prognos` + `PredictionTaskCatalogue`), and 10k/100k/1M scaling results.

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run ty check --error-on-warning
uv run lint-imports
uv run pytest
cargo test --manifest-path rust/Cargo.toml --lib
```

See [design/architecture.md](design/architecture.md), [design/dgp_spec.md](design/dgp_spec.md), [design/vocab_manifest.md](design/vocab_manifest.md), and [design/omop_v54_contract.md](design/omop_v54_contract.md) for detailed technical specifications.
