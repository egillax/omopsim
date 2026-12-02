# `omopsim`

Fast, deterministic, zero-PHI synthetic observational health data generator native to **OMOP CDM v5.4 and v5.5**, powered by Rust + Parquet and built for method benchmarking, prediction/causal evaluation, pipeline testing, and multi-site simulation.

## Key Capabilities

- **Unified General-Population CDM:** Generate a single coherent 10k–10M patient population and query it directly with standard OHDSI cohort definitions (`Circe`, `PredictionTaskCatalogue`, `PhenotypeLibrary`, `prognos`, HADES).
- **Strictly Forward-in-Time Two-Layer Causal DGP:** Separates latent clinical biology (5-factor Gaussian copula multimorbidity, piecewise-constant competing risks + Hawkes respiratory cascades, adherence-driven treatment episodes, independent per-pathway provider IVs, chronological Ornstein-Uhlenbeck longitudinal labs with real drug effects, 25 disjoint exact-null negative controls) from healthcare-system observation profiles (`gp`, `claims`, `ehr`, `linked`).
- **Rao-Blackwellized Forward-Conditioned Ground-Truth Oracle:** Persists compact latent state in an isolated `oracle.*` schema and evaluates exact structural hazard ratios (`true_hr`), counterfactuals (`counterfactuals`), and Rao-Blackwellized competing-risk cumulative incidence (`predict_risk` with Monte Carlo standard error `true_risk_se`) strictly from `<= cohort_start_date` history using the same single-source-of-truth Rust hazard kernels.
- **Clean-Room Standard Vocabulary (`Vocab.core()`):** Ships verified real Athena standard OMOP `concept_id`s (Apache-2.0 / US Public Domain RxNorm, ICD-10-CM, ICD-9-CM, Regenstrief LOINC & UCUM; zero WHO ATC, SNOMED CT, CPT-4, or MedDRA bulk redistribution), plus an optional Athena Parquet compiler (`omopsim vocab compile athena.zip`) for full-Athena leaf scattering.
- **High-Scale Rust Engine:** Deterministic, thread-invariant, prefix-stable `SplitMix64 -> PCG64` generation with inline era materialization and streaming Parquet, DuckDB, and ADBC PostgreSQL sinks.

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and educational use—never clinical evidence.

## Quickstart

```python
import omopsim as osim

sim = osim.Simulation(
    population=osim.Population(n=20_000, calendar=("2016-01-01", "2024-12-31")),
    clinical=osim.ClinicalModel.general_population(),
    site=osim.SiteProfile.preset("gp"),  # "claims" | "gp" | "ehr" | "linked"
    vocab=osim.Vocab.core(),  # or osim.Vocab.athena("/path/to/athena_parquet")
    cdm_version="5.5",  # "5.4" (default) or "5.5"
    seed=42,
)

with sim.generate("./out_gp", oracle=True) as run:
    # Materialize into DuckDB (pure CDM in main.*, results.cohort, isolated oracle.*)
    con = run.to_duckdb("./out_gp.duckdb")
    con.close()

    # Query forward-conditioned ground truth from the same Rust hazard kernels
    assert run.oracle is not None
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

### CLI

```bash
# Generate 100k GP patients in OMOP CDM v5.5 to Parquet + DuckDB and validate
omopsim generate --profile gp --n 100000 --cdm-version 5.5 --seed 42 --out ./gp_100k --duckdb ./gp_100k.duckdb
omopsim validate ./gp_100k

# Optional Tier-1 full Athena vocabulary compilation (zero bulk redistribution in wheel)
omopsim vocab compile /path/to/athena.zip --out ./athena_parquet
```

## Benchmarks & OHDSI Ecosystem Validation

See [benchmarks/realism_and_speed.md](benchmarks/realism_and_speed.md) and the checked-in scripts in [benchmarks/](benchmarks/) for reproducible OHDSI ecosystem validation (`DataQualityDashboard 2.9.1` on CDM v5.4 & v5.5, `Achilles`, `CDMConnector`, `PatientLevelPrediction`, `CohortMethod` + `EmpiricalCalibration`, `prognos` + `PredictionTaskCatalogue`) and scaling benchmarks.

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
```

See [design/architecture.md](design/architecture.md), [design/dgp_spec.md](design/dgp_spec.md), [design/vocab_manifest.md](design/vocab_manifest.md), and [design/omop_v54_contract.md](design/omop_v54_contract.md) for detailed technical specifications.
