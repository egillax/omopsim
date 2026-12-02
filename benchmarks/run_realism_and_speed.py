#!/usr/bin/env python3
"""Reproducible realism, scaling (10k / 100k / 1M), and DuckDB materialization benchmark."""

from __future__ import annotations

import argparse
import resource
import tempfile
import time
from pathlib import Path

import omopsim as osim


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def benchmark_scaling(sizes: tuple[int, ...], work_dir: Path) -> None:
    """Measure Parquet streaming + DuckDB materialization wall time and peak RSS."""
    print("=== Scaling Benchmark (GP profile, CDM v5.5, oracle=True) ===")
    for n in sizes:
        out = work_dir / f"scale_{n}"
        sim = osim.Simulation(
            population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(),
            site=osim.SiteProfile.preset("gp"),
            cdm_version="5.5",
            seed=42,
        )
        t0 = time.perf_counter()
        run = sim.generate(out, oracle=True)
        t_pq = time.perf_counter() - t0
        total_rows = sum(run.row_counts.values())
        pq_mb = sum(p.stat().st_size for p in out.rglob("*.parquet")) / (1024 * 1024)

        t1 = time.perf_counter()
        db_path = work_dir / f"scale_{n}.duckdb"
        con = run.to_duckdb(db_path, materialize=True)
        con.close()
        t_ddb = time.perf_counter() - t1
        ddb_mb = db_path.stat().st_size / (1024 * 1024)
        run.close()
        print(
            f"N={n:>9,d} | rows={total_rows:>11,d} | Parquet={t_pq:6.2f}s ({pq_mb:6.1f} MB) | "
            f"DuckDB={t_ddb:6.2f}s ({ddb_mb:7.1f} MB) | PeakRSS={_peak_rss_mb():6.1f} MB"
        )


def benchmark_site_profiles(work_dir: Path, n: int = 10_000) -> None:
    """Print clinical realism & modality signatures across all 4 site profiles."""
    print(f"\n=== Site Profile Signatures (N={n:,d}, CDM v5.5) ===")
    for prof in ("gp", "claims", "ehr", "linked"):
        out = work_dir / f"prof_{prof}"
        sim = osim.Simulation(
            population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(),
            site=osim.SiteProfile.preset(prof),
            cdm_version="5.5",
            seed=42,
        )
        with sim.generate(out, oracle=True) as run:
            con = run.to_duckdb(":memory:", materialize=False)
            try:
                stats = con.execute(
                    """
                    SELECT
                        (SELECT COUNT(*) FROM visit_occurrence)
                            / CAST((SELECT COUNT(*) FROM person) AS DOUBLE) AS v_per_p,
                        (SELECT AVG(DATE_DIFF(
                            'day', observation_period_start_date, observation_period_end_date
                        )) / 365.25 FROM observation_period) AS mean_obs_yr,
                        (SELECT COUNT(*) FROM observation_period)
                            / CAST((SELECT COUNT(*) FROM person) AS DOUBLE) AS spells_per_p,
                        (SELECT AVG(CASE WHEN value_as_number IS NOT NULL THEN 1.0 ELSE 0.0 END)
                         FROM measurement) AS lab_comp,
                        (SELECT COUNT(*) FROM death)
                            / GREATEST(CAST((
                                SELECT COUNT(*) FROM oracle.oracle_person
                                WHERE true_death_date IS NOT NULL
                            ) AS DOUBLE), 1.0) AS death_cap,
                        (SELECT COUNT(DISTINCT condition_concept_id)
                         FROM condition_occurrence) AS uniq_conds,
                        (SELECT COUNT(*) FROM payer_plan_period) AS n_payer
                    """
                ).fetchone()
                assert stats is not None
                print(
                    f"{prof:6s} | visits/p={stats[0]:5.1f} | obs_yr={stats[1]:4.2f} | "
                    f"spells/p={stats[2]:4.2f} | lab_comp={100 * stats[3]:5.1f}% | "
                    f"death_cap={100 * stats[4]:5.1f}% | uniq_conds={stats[5]:4d} | "
                    f"payer={stats[6]:6d}"
                )
            finally:
                con.close()


def main() -> None:
    """Entry point for the scaling and site-profile realism benchmark."""
    parser = argparse.ArgumentParser(description="Run omopsim realism and scaling benchmarks.")
    parser.add_argument(
        "--sizes",
        type=int,
        nargs="+",
        default=[10_000, 100_000, 1_000_000],
        help="Population sizes for scaling benchmark.",
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="omopsim_bench_") as td:
        work = Path(td)
        benchmark_site_profiles(work)
        benchmark_scaling(tuple(args.sizes), work)


if __name__ == "__main__":
    main()
