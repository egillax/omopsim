# `omopsim`

Fast, deterministic, zero-PHI synthetic observational health data generator native to **OMOP CDM v5.4**, powered by Rust + Parquet and built for method benchmarking, prediction/causal evaluation, pipeline testing, and multi-site simulation.

## Key Capabilities

- **Unified General-Population CDM:** Generate a single coherent 100k–10M patient population and query it with standard OHDSI cohort definitions (`Circe`, `PredictionTaskCatalogue`, `PhenotypeLibrary`, `prognos`, HADES).
- **Two-Layer DGP:** Separates latent clinical biology (multimorbidity copula, continuous-time competing risks + Hawkes cascades, OU longitudinal labs, treatment channeling/adherence, exact-null negative controls) from healthcare-system observation profiles (`gp`, `claims`, `ehr`, `linked`).
- **Exact Analytical Ground-Truth Oracle:** Persists compact latent state in an isolated `oracle.*` schema and evaluates exact risk, survival, and counterfactuals on demand using the same Rust hazard kernels.
- **Zero-Friction Standard Vocabulary (`vocab="core"`):** Ships real standard OMOP `concept_id`s out of the box with no extra downloads, plus an optional Rust Athena compiler (`omopsim vocab compile athena.zip`) for arbitrary full-Athena cohorts.
- **High-Scale Rust Engine:** Deterministic, thread-invariant, prefix-stable `SplitMix64 -> PCG64` generation with inline era materialization and streaming Parquet / DuckDB / PostgreSQL sinks.

> **Disclaimer:** `omopsim` generates purely synthetic data for methods benchmarking, software verification, and educational use—never clinical evidence.

## Quickstart *(in development — v0.1)*

```python
import omopsim as osim

sim = osim.Simulation(
    population=osim.Population(n=100_000, calendar=("2016-01-01", "2024-12-31")),
    clinical=osim.ClinicalModel.general_population(),
    site=osim.SiteProfile.preset("gp"),  # "claims" | "gp" | "ehr" | "linked"
    vocab=osim.Vocab.core(),  # or osim.Vocab.athena("/path/to/athena_cache")
    seed=42,
)
```

## Development

```bash
uv sync
uv run ruff check
uv run ruff format --check
uv run ty check --error-on-warning
uv run lint-imports
uv run pytest
cargo test --manifest-path rust/Cargo.toml
```

See [design/architecture.md](design/architecture.md), [design/dgp_spec.md](design/dgp_spec.md), [design/vocab_manifest.md](design/vocab_manifest.md), and [design/omop_v54_contract.md](design/omop_v54_contract.md) for detailed technical specifications.
