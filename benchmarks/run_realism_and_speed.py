#!/usr/bin/env python3
"""Reproducible realism, scaling (10k / 100k / 1M), and DuckDB materialization benchmark."""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import omopsim as osim
from omopsim.io import load_parquet_into_duckdb


def _peak_rss_mb() -> float:
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports KiB
    return raw / (1024.0 * 1024.0) if sys.platform == "darwin" else raw / 1024.0


def _hardware_banner() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    mem_gb = ""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                mem_gb = f", {kb / (1024 * 1024):.1f} GB RAM"
                break
    except OSError:
        pass
    return f"{platform.system()} {platform.release()} | {cpu} ({os.cpu_count()} vCPUs{mem_gb})"


def _run_worker_parquet(n: int, out_dir: Path) -> None:
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(),
        site=osim.SiteProfile.preset("gp"),
        cdm_version="5.5",
        seed=42,
    )
    t0 = time.perf_counter()
    run = sim.generate(out_dir, oracle=True)
    t_pq = time.perf_counter() - t0
    total_rows = sum(run.row_counts.values())
    pq_mb = sum(p.stat().st_size for p in out_dir.rglob("*.parquet")) / (1024 * 1024)
    run.close()
    print(
        json.dumps(
            {
                "rows": total_rows,
                "t_pq": t_pq,
                "pq_mb": pq_mb,
                "pq_rss_mb": _peak_rss_mb(),
            }
        )
    )


def _run_worker_duckdb(pq_dir: Path, db_path: Path) -> None:
    t0 = time.perf_counter()
    con = load_parquet_into_duckdb(pq_dir, db_path, materialize=True)
    con.close()
    t_ddb = time.perf_counter() - t0
    ddb_mb = db_path.stat().st_size / (1024 * 1024)
    print(
        json.dumps(
            {
                "t_ddb": t_ddb,
                "ddb_mb": ddb_mb,
                "ddb_rss_mb": _peak_rss_mb(),
            }
        )
    )


def benchmark_scaling(sizes: tuple[int, ...], work_dir: Path) -> None:
    """Measure isolated-process Parquet streaming & DuckDB materialization time and peak RSS."""
    print(
        f"=== Scaling Benchmark (GP profile, CDM v5.5, oracle=True) ===\nHost: {_hardware_banner()}"
    )
    for n in sizes:
        out = work_dir / f"scale_{n}"
        db_path = work_dir / f"scale_{n}.duckdb"
        p1 = subprocess.run(
            [sys.executable, __file__, "--worker-parquet", str(n), str(out)],
            check=True,
            capture_output=True,
            text=True,
        )
        m1 = json.loads(p1.stdout.strip().splitlines()[-1])
        p2 = subprocess.run(
            [sys.executable, __file__, "--worker-duckdb", str(out), str(db_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        m2 = json.loads(p2.stdout.strip().splitlines()[-1])
        print(
            f"N={n:>9,d} | rows={m1['rows']:>11,d} | "
            f"Parquet={m1['t_pq']:6.2f}s ({m1['pq_mb']:6.1f} MB, RSS={m1['pq_rss_mb']:6.1f} MB) | "
            f"DuckDB={m2['t_ddb']:6.2f}s ({m2['ddb_mb']:7.1f} MB, RSS={m2['ddb_rss_mb']:6.1f} MB)"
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
    parser.add_argument("--worker-parquet", nargs=2, metavar=("N", "OUT_DIR"))
    parser.add_argument("--worker-duckdb", nargs=2, metavar=("PQ_DIR", "DB_PATH"))
    args = parser.parse_args()
    if args.worker_parquet is not None:
        _run_worker_parquet(int(args.worker_parquet[0]), Path(args.worker_parquet[1]))
        return
    if args.worker_duckdb is not None:
        _run_worker_duckdb(Path(args.worker_duckdb[0]), Path(args.worker_duckdb[1]))
        return
    with tempfile.TemporaryDirectory(prefix="omopsim_bench_") as td:
        work = Path(td)
        benchmark_site_profiles(work)
        benchmark_scaling(tuple(args.sizes), work)


if __name__ == "__main__":
    main()
