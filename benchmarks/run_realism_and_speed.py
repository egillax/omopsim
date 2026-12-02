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
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow as pa

import omopsim as osim
from omopsim.io import load_parquet_into_duckdb


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty_like(order, dtype=np.float64)
    n = len(ss)
    i = 0
    while i < n:
        j = i + 1
        while j < n and ss[j] == ss[i]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    n1 = float((y == 1).sum())
    n0 = float((y == 0).sum())
    return (float(ranks[y == 1].sum()) - n1 * (n1 + 1.0) / 2.0) / (n1 * n0)


def benchmark_oracle_and_mnar(work_dir: Path) -> None:
    """Measure exact (t0, t0+H] Oracle calibration (N=25k) and prospective EHR MNAR AUROC (N=5k)."""
    print("\n=== Oracle Calibration (N=25,000, window=(2016-01-01, 2017-12-31]) ===")
    n = 25_000
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=2026,
    )
    with sim.generate(work_dir / "oracle_25k", oracle=True) as run:
        assert run.oracle is not None
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            cohort = pa.table(
                {
                    "person_id": pa.array(range(1, n + 1), type=pa.int64()),
                    "cohort_start_date": pa.array([date(2016, 1, 1)] * n, type=pa.date32()),
                }
            )
            targets = [
                (
                    "death",
                    "SELECT CASE WHEN true_death_date IS NOT NULL "
                    "AND true_death_date > DATE '2016-01-01' "
                    "AND true_death_date <= DATE '2017-12-31' THEN 1 ELSE 0 END AS y "
                    "FROM oracle.oracle_person ORDER BY person_id",
                ),
                (
                    "gi_bleed",
                    "WITH f AS (SELECT person_id, MIN(true_onset_date) AS d "
                    "FROM oracle.oracle_disease_onset "
                    "WHERE condition_concept_id=192671 AND true_onset_date > DATE '2016-01-01' "
                    "GROUP BY 1) "
                    "SELECT CASE WHEN f.d IS NOT NULL AND f.d <= DATE '2017-12-31' "
                    "AND (p.true_death_date IS NULL OR f.d <= p.true_death_date) "
                    "THEN 1 ELSE 0 END AS y "
                    "FROM oracle.oracle_person p LEFT JOIN f ON f.person_id=p.person_id "
                    "ORDER BY p.person_id",
                ),
                (
                    "stroke",
                    "WITH f AS (SELECT person_id, MIN(true_onset_date) AS d "
                    "FROM oracle.oracle_disease_onset "
                    "WHERE condition_concept_id=443454 AND true_onset_date > DATE '2016-01-01' "
                    "GROUP BY 1) "
                    "SELECT CASE WHEN f.d IS NOT NULL AND f.d <= DATE '2017-12-31' "
                    "AND (p.true_death_date IS NULL OR f.d <= p.true_death_date) "
                    "THEN 1 ELSE 0 END AS y "
                    "FROM oracle.oracle_person p LEFT JOIN f ON f.person_id=p.person_id "
                    "ORDER BY p.person_id",
                ),
                (
                    "ami",
                    "WITH f AS (SELECT person_id, MIN(true_onset_date) AS d "
                    "FROM oracle.oracle_disease_onset "
                    "WHERE condition_concept_id=312327 AND true_onset_date > DATE '2016-01-01' "
                    "GROUP BY 1) "
                    "SELECT CASE WHEN f.d IS NOT NULL AND f.d <= DATE '2017-12-31' "
                    "AND (p.true_death_date IS NULL OR f.d <= p.true_death_date) "
                    "THEN 1 ELSE 0 END AS y "
                    "FROM oracle.oracle_person p LEFT JOIN f ON f.person_id=p.person_id "
                    "ORDER BY p.person_id",
                ),
                (
                    "139099",
                    "WITH f AS (SELECT person_id, MIN(true_onset_date) AS d "
                    "FROM oracle.oracle_disease_onset "
                    "WHERE condition_concept_id=139099 AND true_onset_date > DATE '2016-01-01' "
                    "GROUP BY 1) "
                    "SELECT CASE WHEN f.d IS NOT NULL AND f.d <= DATE '2017-12-31' "
                    "AND (p.true_death_date IS NULL OR f.d <= p.true_death_date) "
                    "THEN 1 ELSE 0 END AS y "
                    "FROM oracle.oracle_person p LEFT JOIN f ON f.person_id=p.person_id "
                    "ORDER BY p.person_id",
                ),
            ]
            for name, sql in targets:
                pr = run.oracle.predict_risk(cohort, name, horizon_days=730.0)
                p = pr["true_risk"].to_numpy()
                se_mc = pr["true_risk_se"].to_numpy()
                y = con.execute(sql).fetchnumpy()["y"].astype(np.int64)
                eo = float(p.sum()) / max(int(y.sum()), 1)
                se = float(np.sqrt(p.mean() * (1.0 - p.mean()) / n))
                z = (float(y.mean()) - float(p.mean())) / se
                print(
                    f"  2016 {name:10s} | O={int(y.sum()):4d} | E={float(p.sum()):6.1f} | "
                    f"E/O={eo:.4f} | z={z:+.2f} | AUROC={_binary_auroc(y, p):.4f} | "
                    f"mean_mc_se={float(se_mc.mean()):.5f}"
                )
        finally:
            con.close()

    print("\n=== Prospective EHR MNAR Lab Ordering (N=5,000, yr-1 landmark) ===")
    sim_e = osim.Simulation(
        population=osim.Population(n=5_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=200),
        site=osim.SiteProfile.preset("ehr"),
        seed=555,
    )
    with sim_e.generate(work_dir / "ehr_mnar_5k", oracle=True) as run_e:
        assert run_e.oracle is not None
        con_e = run_e.to_duckdb(":memory:", materialize=False)
        try:
            rows = con_e.execute(
                """
                WITH obs AS (
                    SELECT person_id, observation_period_start_date AS s0
                    FROM observation_period
                ),
                l1 AS (
                    SELECT m.person_id,
                           COUNT(*) AS n1,
                           SUM(CASE
                               WHEN CAST(SUBSTR(m.measurement_time, 1, 2) AS INT) < 7
                                 OR CAST(SUBSTR(m.measurement_time, 1, 2) AS INT) >= 19
                               THEN 1 ELSE 0 END) AS noff1
                    FROM measurement m
                    JOIN obs o ON o.person_id = m.person_id
                    WHERE m.measurement_date <= o.s0 + INTERVAL 365 DAY
                    GROUP BY m.person_id
                )
                SELECT p.person_id,
                       (o.s0 + INTERVAL 365 DAY)::DATE AS idx_d,
                       COALESCE(l1.n1, 0) AS labs_yr1,
                       COALESCE(l1.noff1, 0) / GREATEST(COALESCE(l1.n1, 0), 1.0) AS off_yr1,
                       CASE WHEN p.true_death_date IS NOT NULL
                                 AND p.true_death_date > o.s0 + INTERVAL 365 DAY
                            THEN 1 ELSE 0 END AS died_after_yr1,
                       CASE WHEN p.true_death_date IS NULL
                                 OR p.true_death_date > o.s0 + INTERVAL 365 DAY
                            THEN 1 ELSE 0 END AS alive_yr1
                FROM oracle.oracle_person p
                JOIN obs o ON o.person_id = p.person_id
                LEFT JOIN l1 ON l1.person_id = p.person_id
                ORDER BY p.person_id
                """
            ).fetchnumpy()
            m = rows["alive_yr1"] == 1
            po = run_e.oracle.predict_risk(
                {
                    "person_id": rows["person_id"][m],
                    "cohort_start_date": pa.array(rows["idx_d"][m]).cast(pa.date32()),
                },
                "death",
                horizon_days=365.25 * 8.0,
            )
            a_yr1 = _binary_auroc(rows["died_after_yr1"][m], rows["labs_yr1"][m])
            a_off1 = _binary_auroc(rows["died_after_yr1"][m], rows["off_yr1"][m])
            a_bayes = _binary_auroc(rows["died_after_yr1"][m], po["true_risk"].to_numpy())
            print(
                f"  Prospective yr-1 landmark (n={int(m.sum()):,d}): "
                f"yr1_lab_count AUROC={a_yr1:.4f} | yr1_offhours_frac AUROC={a_off1:.4f} | "
                f"Oracle Bayes ceiling={a_bayes:.4f}"
            )
        finally:
            con_e.close()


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
            f"N={n:>9,d} | clinical_rows={m1['rows']:>11,d} | "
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
    parser.add_argument("--worker-sites", metavar="WORK_DIR")
    parser.add_argument("--worker-oracle", metavar="WORK_DIR")
    args = parser.parse_args()
    if args.worker_parquet is not None:
        _run_worker_parquet(int(args.worker_parquet[0]), Path(args.worker_parquet[1]))
        return
    if args.worker_duckdb is not None:
        _run_worker_duckdb(Path(args.worker_duckdb[0]), Path(args.worker_duckdb[1]))
        return
    if args.worker_sites is not None:
        benchmark_site_profiles(Path(args.worker_sites))
        return
    if args.worker_oracle is not None:
        benchmark_oracle_and_mnar(Path(args.worker_oracle))
        return
    with tempfile.TemporaryDirectory(prefix="omopsim_bench_") as td:
        work = Path(td)
        # Run each heavy stage in its own fresh child process so Linux fork() never inflates
        # worker ru_maxrss floors from earlier parent allocations.
        subprocess.run([sys.executable, __file__, "--worker-sites", str(work)], check=True)
        subprocess.run([sys.executable, __file__, "--worker-oracle", str(work)], check=True)
        benchmark_scaling(tuple(args.sizes), work)


if __name__ == "__main__":
    main()
