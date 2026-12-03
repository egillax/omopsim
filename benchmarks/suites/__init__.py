"""Reproducible ``dgp_version``-pinned OHDSI methodology benchmark suites."""

from __future__ import annotations

from benchmarks.suites.causal import run_causal_bench
from benchmarks.suites.dus import run_dus_bench
from benchmarks.suites.phenotype import run_phenotype_bench
from benchmarks.suites.plp import run_plp_bench
from benchmarks.suites.sccs import run_sccs_bench

__all__ = [
    "run_causal_bench",
    "run_dus_bench",
    "run_phenotype_bench",
    "run_plp_bench",
    "run_sccs_bench",
]
