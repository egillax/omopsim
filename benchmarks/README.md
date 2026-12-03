# `omopsim` Reproducible `dgp_version=2` Benchmark Suites

This package provides five self-contained, zero-extra-dependency (pure `numpy` + `scipy` + `duckdb`) OHDSI methodology benchmark suites pinned to `PINNED_DGP_VERSION = 2` (keyed per-feature RNG substreams).

Every suite evaluates CDM-only estimators against exact Layer-1 analytical ground truth from `OracleHandle` and publishes repeated-seed point estimates, sample SDs, 95% Student-t confidence intervals, calibration diagnostics, and Oracle regret—never circular pass/fail gates asserting one model must beat another by an arbitrary margin.

## Suites

| Suite | Module / Entry Point | Site & Scenario | Estimators Benchmarked | Exact Oracle Ground Truth |
| --- | --- | --- | --- | --- |
| **`plp`** | `benchmarks.suites.plp.run_plp_bench` | `ehr`, `NonlinearHazardConfig.default_coupled()`, landmark `2019-01-01`, 2-year horizon | Split-sample (50/50) ridge logistic regression on CDM demographics, prior comorbidities, and latest HbA1c/SBP/eGFR for AMI & Stroke | `OracleHandle.predict_risk(..., horizon_days=730)`: Oracle AUROC ceiling, AUROC regret, Oracle Brier floor, Oracle Brier regret, E/O calibration & Cox slope |
| **`causal`** | `benchmarks.suites.causal.run_causal_bench` | `gp`, `unmeasured_confounding=0.0`, `oa_nsaid_gibleed`, `CustomTcoPathway.positive_control("pc_2x", true_hr=2.0)`, 15 negative controls | Crude vs propensity-score stabilized IPTW Poisson IRR (with Huber-White sandwich SEs) on Celecoxib vs Non-Selective NSAID (`gi_bleed`), `pc_2x`, and 15 negative controls | `OracleHandle.true_hr()` and `OracleHandle.marginal_effect()`: log-HR bias, absolute error, 95% CI coverage, empirical negative-control null mean & SD |
| **`phenotype`** | `benchmarks.suites.phenotype.run_phenotype_bench` | `ehr`, `MisclassificationProfile.realistic("ehr")`, `chronic_recognition_lag_days=60.0` | Broad (`>=1 code`) vs specific (`>=2 codes >=30d apart`) T2DM phenotypes; `any visit` vs `inpatient visit` acute AMI phenotypes | `OracleHandle.evaluate_phenotype()` (`person_prevalent`, `person_incident`, `episode`): sensitivity, specificity, PPV, F1, median onset lag, unobserved true cases |
| **`sccs`** | `benchmarks.suites.sccs.run_sccs_bench` | `linked`, `clean` (`true_irr=2.5`) vs `event_deferral` (`days=14, rr=0.10`) | Exact within-person conditional Poisson SCCS MLE over exposed vs unexposed observed person-days for `[1, 28]` risk window and `[-14, -1]` pre-exposure diagnostic | `OracleHandle.true_irr()`: true vs estimated IRR, log-IRR bias, Fisher SE, 95% CI coverage, pre-exposure dip diagnostic |
| **`dus`** | `benchmarks.suites.dus.run_dus_bench` | `claims`, `DrugUtilizationConfig.realistic()` | Observed 30-day vs 90-day permissible refill-gap 180d/365d persistence (Lisinopril, Metformin) and observed ACEi->ARB / Warfarin->DOAC switch rates | `OracleHandle.true_drug_utilization()`: true vs observed 180d/365d persistence, refill-gap bias, true vs observed switch rates & bias |

## CLI Usage

Run all five suites or any comma-separated subset from the repository root:

```bash
# Run all 5 suites across 3 seeds (n=3000) and save JSON + Markdown reports
uv run python -m benchmarks.run_suite --suite all --seeds 1,2,3 --n 3000 --out-dir out/benchmarks

# Run a targeted subset of suites
uv run python -m benchmarks.run_suite --suite plp,dus --seeds 1,2 --n 2000 --out-dir out/plp_dus

# Print Markdown summary directly to stdout without writing files
uv run python -m benchmarks.run_suite --suite causal --seeds 1,2,3 --n 4000
```

## Programmatic Usage

```python
from benchmarks import (
    PINNED_DGP_VERSION,
    BenchmarkReport,
    render_markdown,
    run_causal_bench,
    run_dus_bench,
    run_phenotype_bench,
    run_plp_bench,
    run_sccs_bench,
)

summary = run_plp_bench(seeds=(1, 2, 3), n=3_000)
assert summary.dgp_version == PINNED_DGP_VERSION
print(summary.summary["mean_brier_regret"])
```

## `dgp_version=2` Pinning & Output Format

- Every suite instantiates `Simulation(..., dgp_version=PINNED_DGP_VERSION)` (`2`) and records the verified `oracle.dgp_version()` and deterministic SHA-256 `fingerprint` on every `SeedMetric`.
- Repeating any suite with identical `(seeds, n)` produces bit-for-bit identical fingerprints and metrics.
- When `--out-dir <DIR>` is supplied, the runner writes:
  - `<DIR>/benchmark_report.json`: Strict RFC-8259 JSON containing `dgp_version`, `omopsim_version`, `total_elapsed_seconds`, and per-suite `summary`, `config`, and `per_seed` records.
  - `<DIR>/benchmark_report.md`: GitHub-Flavored Markdown tables summarizing `Mean`, `SD`, `95% CI`, and `Seeds` for every metric in each suite.
