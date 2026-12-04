"""CLI entry point for reproducible ``dgp_version=3`` omopsim benchmark suites.

Usage::

    python -m benchmarks.run_suite --suite all --seeds 1,2,3 --n 3000 --out-dir out/bench
    python -m benchmarks.run_suite --suite plp,dus --seeds 42 --n 800 --out-dir out/smoke
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import omopsim as osim
from benchmarks._common import PINNED_DGP_VERSION, BenchmarkReport, SuiteSummary, render_markdown
from benchmarks.suites import (
    run_causal_bench,
    run_dus_bench,
    run_phenotype_bench,
    run_plp_bench,
    run_sccs_bench,
)

SuiteRunner = Callable[..., SuiteSummary]

SUITE_REGISTRY: dict[str, SuiteRunner] = {
    "plp": run_plp_bench,
    "causal": run_causal_bench,
    "phenotype": run_phenotype_bench,
    "sccs": run_sccs_bench,
    "dus": run_dus_bench,
}

SUITE_ORDER: tuple[str, ...] = ("plp", "causal", "phenotype", "sccs", "dus")

__all__ = ["SUITE_ORDER", "SUITE_REGISTRY", "main", "parse_seeds", "parse_suites", "run_suites"]


def parse_suites(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated ``--suite`` argument (or ``"all"``) into suite names."""
    tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--suite must name at least one suite or 'all'")
    selected: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok == "all":
            for name in SUITE_ORDER:
                if name not in seen:
                    seen.add(name)
                    selected.append(name)
        elif tok in SUITE_REGISTRY:
            if tok not in seen:
                seen.add(tok)
                selected.append(tok)
        else:
            valid = ", ".join((*SUITE_ORDER, "all"))
            raise ValueError(f"Unknown suite {tok!r}; expected one of: {valid}")
    return tuple(selected)


def parse_seeds(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of non-negative integer seeds."""
    tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError("--seeds must contain at least one non-negative integer")
    out: list[int] = []
    for tok in tokens:
        try:
            val = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed {tok!r}") from exc
        if val < 0:
            raise ValueError(f"Seed must be non-negative, got {val}")
        out.append(val)
    return tuple(out)


def run_suites(
    suite_names: Sequence[str],
    *,
    seeds: Sequence[int],
    n: int,
) -> BenchmarkReport:
    """Execute one or more named benchmark suites and assemble a :class:`BenchmarkReport`."""
    t0 = time.perf_counter()
    summaries: list[SuiteSummary] = []
    for name in suite_names:
        runner = SUITE_REGISTRY[name]
        summaries.append(runner(seeds=seeds, n=n))
    total_elapsed = time.perf_counter() - t0
    return BenchmarkReport(
        dgp_version=PINNED_DGP_VERSION,
        omopsim_version=osim.__version__,
        suites=tuple(summaries),
        total_elapsed_seconds=total_elapsed,
    )


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``benchmarks.run_suite``."""
    parser = argparse.ArgumentParser(
        prog="python -m benchmarks.run_suite",
        description=(
            "Run reproducible dgp_version=3 pinned omopsim methodology benchmark suites "
            "(PLP, Causal, Phenotype, SCCS, DUS)."
        ),
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="all",
        help="Comma-separated suite names from {plp,causal,phenotype,sccs,dus} or 'all'.",
    )
    parser.add_argument(
        "--seeds",
        type=str,
        default="1,2,3",
        help="Comma-separated non-negative integer seeds (default: 1,2,3).",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=3_000,
        help="Synthetic population size per seed (default: 3000).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to write benchmark_report.json and benchmark_report.md.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run selected benchmark suites, print Markdown to stdout, and optionally write files."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error(f"--n must be >= 1, got {args.n}")
    try:
        suite_names = parse_suites(args.suite)
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))

    report = run_suites(suite_names, seeds=seeds, n=args.n)
    md = render_markdown(report)
    print(md, end="")

    if args.out_dir is not None:
        out_dir: Path = args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmark_report.json").write_text(report.to_json(indent=2), encoding="utf-8")
        (out_dir / "benchmark_report.md").write_text(md, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
