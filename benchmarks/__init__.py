"""Reproducible ``dgp_version``-pinned benchmark suites for ``omopsim``."""

from __future__ import annotations

from benchmarks._common import (
    PINNED_DGP_VERSION,
    BenchmarkReport,
    PoissonIrrResult,
    RidgeLogisticModel,
    SeedMetric,
    SuiteSummary,
    aggregate_metric,
    auroc,
    brier,
    calibration_intercept_slope,
    eo_ratio,
    fit_iptw_poisson_log_rr,
    fit_ridge_logistic,
    render_markdown,
)
from benchmarks.suites import (
    run_causal_bench,
    run_dus_bench,
    run_phenotype_bench,
    run_plp_bench,
    run_sccs_bench,
)

__all__ = [
    "PINNED_DGP_VERSION",
    "BenchmarkReport",
    "PoissonIrrResult",
    "RidgeLogisticModel",
    "SeedMetric",
    "SuiteSummary",
    "aggregate_metric",
    "auroc",
    "brier",
    "calibration_intercept_slope",
    "eo_ratio",
    "fit_iptw_poisson_log_rr",
    "fit_ridge_logistic",
    "render_markdown",
    "run_causal_bench",
    "run_dus_bench",
    "run_phenotype_bench",
    "run_plp_bench",
    "run_sccs_bench",
]
