"""Pillar 3 — Study-Agnostic Structural Database Fingerprinting & Phenotype Audit.

Runs directly over the 4 generated Parquet site directories from ``export_network.py``
(zero duplicated simulation) using streaming DuckDB SQL + ``omopsim.OracleHandle`` +
``NetworkOracleHandle`` to diagnose structural realism across four dimensions:

1. **Demographics, observation-period churn & death capture** vs. Oracle truth.
2. **Utilization, polypharmacy, drug persistence/switching & Agniel lab-order acuity**.
3. **High-dimensional concept Zipf spectrum & co-occurrence correlation geometry**
   (off-diagonal ``|r|`` quantiles and spectral effective rank across top-300 codes).
4. **Multi-definition phenotype validity curves** (1-code vs. 2-code-30d vs. inpatient/ER)
   scored via ``OracleHandle.evaluate_phenotype()`` across 5 clinical outcomes, plus
   ``NetworkOracleHandle`` exact ground-truth incidence and marginal causal effects.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa

import omopsim as osim
from omopsim.oracle.network import NetworkOracleHandle

PHENOTYPE_OUTCOMES: tuple[tuple[str, int], ...] = (
    ("ami", 312_327),
    ("stroke", 443_454),
    ("gi_bleed", 192_671),
    ("t2dm", 201_826),
    ("chf", 316_139),
)

PERSISTENCE_DRUGS: tuple[tuple[str, int], ...] = (
    ("metformin", 1_503_297),
    ("lisinopril", 1_308_216),
    ("warfarin", 1_310_149),
    ("celecoxib", 1_118_084),
)

AGE_BANDS: tuple[tuple[str, int, int], ...] = (
    ("<45", 0, 44),
    ("45-64", 45, 64),
    ("65-79", 65, 79),
    ("80+", 80, 150),
)


def _pq(site_dir: Path, subdir: str, table: str) -> str:
    """Return SQL ``read_parquet(...)`` expression for a site table."""
    path = site_dir / subdir / f"{table}.parquet"
    return f"read_parquet('{path.as_posix()}')"


def _round_opt(val: Any, digits: int = 4) -> float | None:  # noqa: ANN401
    if val is None:
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _feature_geometry_metrics(
    con: duckdb.DuckDBPyConnection,
    site_dir: Path,
    *,
    sample_n: int = 10_000,
    top_k: int = 300,
) -> dict[str, Any]:
    """Compute concept spectrum, pairwise correlation, and spectral effective rank."""
    cond_pq = _pq(site_dir, "cdm", "condition_occurrence")
    drug_pq = _pq(site_dir, "cdm", "drug_exposure")
    meas_pq = _pq(site_dir, "cdm", "measurement")
    proc_pq = _pq(site_dir, "cdm", "procedure_occurrence")
    person_pq = _pq(site_dir, "cdm", "person")

    counts_row = con.execute(
        f"""
        SELECT
            (SELECT COUNT(DISTINCT condition_concept_id) FROM {cond_pq}) AS n_cond_codes,
            (SELECT COUNT(DISTINCT drug_concept_id) FROM {drug_pq}) AS n_drug_codes,
            (SELECT COUNT(DISTINCT measurement_concept_id) FROM {meas_pq}) AS n_meas_codes,
            (SELECT COUNT(DISTINCT procedure_concept_id) FROM {proc_pq}) AS n_proc_codes,
            (SELECT COUNT(*) FROM {cond_pq}) AS n_cond_rows,
            (SELECT COUNT(*) FROM {drug_pq}) AS n_drug_rows,
            (SELECT COUNT(*) FROM {meas_pq}) AS n_meas_rows,
            (SELECT COUNT(*) FROM {proc_pq}) AS n_proc_rows
        """
    ).fetchone()
    assert counts_row is not None

    per_person_row = con.execute(
        f"""
        WITH pc AS (
            SELECT p.person_id, COUNT(DISTINCT c.condition_concept_id) AS n_dist_cond
            FROM {person_pq} p
            LEFT JOIN {cond_pq} c ON c.person_id = p.person_id
            GROUP BY p.person_id
        )
        SELECT
            AVG(n_dist_cond),
            QUANTILE_CONT(n_dist_cond, 0.50),
            QUANTILE_CONT(n_dist_cond, 0.90)
        FROM pc
        """
    ).fetchone()
    assert per_person_row is not None

    # Zipf spectrum of condition concept prevalences
    zipf_rows = con.execute(
        f"""
        WITH tot AS (SELECT COUNT(*)::DOUBLE AS n FROM {person_pq})
        SELECT condition_concept_id, COUNT(DISTINCT person_id) / (SELECT n FROM tot) AS prev
        FROM {cond_pq}
        GROUP BY condition_concept_id
        ORDER BY prev DESC
        """
    ).fetchall()
    prevs = [float(r[1]) for r in zipf_rows]
    zipf_summary = {
        "n_distinct_conditions": len(prevs),
        "top1_prevalence": _round_opt(prevs[0] if prevs else None, 5),
        "top10_prevalence": _round_opt(prevs[min(9, len(prevs) - 1)] if prevs else None, 5),
        "top100_prevalence": _round_opt(prevs[min(99, len(prevs) - 1)] if prevs else None, 5),
        "median_prevalence": _round_opt(float(np.median(prevs)) if prevs else None, 6),
    }

    # Deterministic subsample of persons for dense top-K binary co-occurrence matrix
    sample_ids = [
        int(r[0])
        for r in con.execute(
            f"""
            SELECT person_id FROM {person_pq}
            ORDER BY hash(person_id)
            LIMIT {sample_n}
            """
        ).fetchall()
    ]
    n_sub = len(sample_ids)
    id_to_row = {pid: idx for idx, pid in enumerate(sample_ids)}

    con.execute("CREATE OR REPLACE TEMP TABLE _fp_sub(person_id BIGINT)")
    con.register("_fp_sub_df", pa.table({"person_id": pa.array(sample_ids, type=pa.int64())}))
    con.execute("INSERT INTO _fp_sub SELECT person_id FROM _fp_sub_df")

    # Top-K distinct condition + drug concepts by patient prevalence in subsample
    top_codes = con.execute(
        f"""
        WITH feats AS (
            SELECT DISTINCT person_id, 'C_' || CAST(condition_concept_id AS VARCHAR) AS fid
            FROM {cond_pq} SEMI JOIN _fp_sub USING (person_id)
            UNION ALL
            SELECT DISTINCT person_id, 'D_' || CAST(drug_concept_id AS VARCHAR) AS fid
            FROM {drug_pq} SEMI JOIN _fp_sub USING (person_id)
        )
        SELECT fid, COUNT(*) AS cnt
        FROM feats
        GROUP BY fid
        HAVING COUNT(*) >= 10 AND COUNT(*) <= {int(0.99 * n_sub)}
        ORDER BY cnt DESC
        LIMIT {top_k}
        """
    ).fetchall()

    geom: dict[str, Any] = {
        "sample_n": n_sub,
        "n_features_evaluated": len(top_codes),
    }
    if len(top_codes) >= 5 and n_sub >= 50:
        fids = [str(r[0]) for r in top_codes]
        fid_to_col = {fid: j for j, fid in enumerate(fids)}
        con.execute("CREATE OR REPLACE TEMP TABLE _fp_top(fid VARCHAR)")
        con.register("_fp_top_df", pa.table({"fid": pa.array(fids, type=pa.string())}))
        con.execute("INSERT INTO _fp_top SELECT fid FROM _fp_top_df")

        edges = con.execute(
            f"""
            WITH feats AS (
                SELECT DISTINCT person_id, 'C_' || CAST(condition_concept_id AS VARCHAR) AS fid
                FROM {cond_pq} SEMI JOIN _fp_sub USING (person_id)
                UNION ALL
                SELECT DISTINCT person_id, 'D_' || CAST(drug_concept_id AS VARCHAR) AS fid
                FROM {drug_pq} SEMI JOIN _fp_sub USING (person_id)
            )
            SELECT f.person_id, f.fid
            FROM feats f SEMI JOIN _fp_top t ON f.fid = t.fid
            """
        ).fetchall()

        mat = np.zeros((n_sub, len(fids)), dtype=np.float32)
        for pid, fid in edges:
            mat[id_to_row[int(pid)], fid_to_col[str(fid)]] = 1.0

        # Standardize columns and compute correlation matrix R = Z^T Z / (n - 1)
        means = mat.mean(axis=0, dtype=np.float64)
        stds = mat.std(axis=0, ddof=1, dtype=np.float64)
        keep = stds > 1e-12
        z = (mat[:, keep].astype(np.float64) - means[keep]) / stds[keep]
        p_dim = z.shape[1]
        corr = (z.T @ z) / max(n_sub - 1, 1)
        np.clip(corr, -1.0, 1.0, out=corr)
        iu = np.triu_indices(p_dim, k=1)
        abs_r = np.abs(corr[iu])

        eigvals = np.linalg.eigvalsh(corr)
        eigvals = np.clip(eigvals, 0.0, None)
        eig_sum = float(eigvals.sum())
        if eig_sum > 0.0:
            probs = eigvals / eig_sum
            nz = probs[probs > 1e-12]
            eff_rank = float(np.exp(-np.sum(nz * np.log(nz))))
            top10_var = float(np.sort(eigvals)[::-1][:10].sum() / eig_sum)
            top50_var = float(np.sort(eigvals)[::-1][:50].sum() / eig_sum)
        else:
            eff_rank, top10_var, top50_var = 0.0, 0.0, 0.0

        geom.update(
            {
                "matrix_density": _round_opt(float(mat.mean()), 5),
                "mean_abs_corr": _round_opt(float(abs_r.mean()), 5),
                "p95_abs_corr": _round_opt(float(np.quantile(abs_r, 0.95)), 5),
                "p99_abs_corr": _round_opt(float(np.quantile(abs_r, 0.99)), 5),
                "frac_pairs_gt_0p05": _round_opt(float(np.mean(abs_r > 0.05)), 5),
                "frac_pairs_gt_0p10": _round_opt(float(np.mean(abs_r > 0.10)), 5),
                "frac_pairs_gt_0p20": _round_opt(float(np.mean(abs_r > 0.20)), 5),
                "effective_rank": _round_opt(eff_rank, 2),
                "effective_rank_ratio": _round_opt(eff_rank / p_dim, 4),
                "top10_eig_var_share": _round_opt(top10_var, 4),
                "top50_eig_var_share": _round_opt(top50_var, 4),
            }
        )

    return {
        "n_distinct_condition_concepts": int(counts_row[0]),
        "n_distinct_drug_concepts": int(counts_row[1]),
        "n_distinct_measurement_concepts": int(counts_row[2]),
        "n_distinct_procedure_concepts": int(counts_row[3]),
        "n_condition_rows": int(counts_row[4]),
        "n_drug_rows": int(counts_row[5]),
        "n_measurement_rows": int(counts_row[6]),
        "n_procedure_rows": int(counts_row[7]),
        "distinct_conditions_per_person_mean": _round_opt(per_person_row[0], 2),
        "distinct_conditions_per_person_median": _round_opt(per_person_row[1], 2),
        "distinct_conditions_per_person_p90": _round_opt(per_person_row[2], 2),
        "zipf_condition_spectrum": zipf_summary,
        "cooccurrence_geometry": geom,
    }


def _evaluate_site_phenotypes(
    con: duckdb.DuckDBPyConnection,
    site_dir: Path,
    oracle: osim.OracleHandle,
) -> dict[str, Any]:
    """Evaluate 3 ATLAS-style phenotype definitions across 5 outcomes via Oracle."""
    cond_pq = _pq(site_dir, "cdm", "condition_occurrence")
    visit_pq = _pq(site_dir, "cdm", "visit_occurrence")
    anc_pq = _pq(site_dir, "cdm", "concept_ancestor")

    out: dict[str, Any] = {}
    for name, cid in PHENOTYPE_OUTCOMES:
        # 1. Any 1 descendant code
        q_any1 = f"""
            WITH desc_ids AS (
                SELECT descendant_concept_id AS cid FROM {anc_pq} WHERE ancestor_concept_id = {cid}
                UNION SELECT {cid}
            )
            SELECT person_id, MIN(condition_start_date) AS cohort_start_date
            FROM {cond_pq}
            WHERE condition_concept_id IN (SELECT cid FROM desc_ids)
            GROUP BY person_id
        """
        # 2. >=2 codes separated by >=30 days (chronic-style specificity filter)
        q_two30 = f"""
            WITH desc_ids AS (
                SELECT descendant_concept_id AS cid FROM {anc_pq} WHERE ancestor_concept_id = {cid}
                UNION SELECT {cid}
            ),
            hits AS (
                SELECT person_id, condition_start_date AS dt
                FROM {cond_pq}
                WHERE condition_concept_id IN (SELECT cid FROM desc_ids)
            ),
            bounds AS (
                SELECT person_id, MIN(dt) AS first_dt, MAX(dt) AS last_dt, COUNT(*) AS n_hits
                FROM hits GROUP BY person_id
            )
            SELECT person_id, first_dt AS cohort_start_date
            FROM bounds
            WHERE n_hits >= 2 AND DATE_DIFF('day', first_dt, last_dt) >= 30
        """
        # 3. Inpatient or ER visit-linked code (visit_concept_id IN (9201, 9203, 262))
        q_ip_er = f"""
            WITH desc_ids AS (
                SELECT descendant_concept_id AS cid FROM {anc_pq} WHERE ancestor_concept_id = {cid}
                UNION SELECT {cid}
            )
            SELECT c.person_id, MIN(c.condition_start_date) AS cohort_start_date
            FROM {cond_pq} c
            JOIN {visit_pq} v ON v.visit_occurrence_id = c.visit_occurrence_id
            WHERE c.condition_concept_id IN (SELECT cid FROM desc_ids)
              AND v.visit_concept_id IN (9201, 9203, 262)
            GROUP BY c.person_id
        """
        defs = (
            ("def1_any_1code", q_any1),
            ("def2_two_codes_30d", q_two30),
            ("def3_inpatient_or_er", q_ip_er),
        )
        per_def: dict[str, Any] = {}
        for def_name, sql in defs:
            tbl = con.sql(sql).to_arrow_table()
            rep = oracle.evaluate_phenotype(
                tbl,
                name,
                mode="person_prevalent",
                bootstrap_samples=0,
            )
            ov = rep.overall
            per_def[def_name] = {
                "n_cohort": int(tbl.num_rows),
                "tp": int(ov.tp),
                "fp": int(ov.fp),
                "fn": int(ov.fn),
                "sensitivity": _round_opt(ov.sensitivity, 4),
                "specificity": _round_opt(ov.specificity, 4),
                "ppv": _round_opt(ov.ppv, 4),
                "f1": _round_opt(ov.f1, 4),
                "unobserved_true_cases": int(ov.unobserved_true_cases),
                "median_lag_days": _round_opt(
                    getattr(ov.lag, "median_days", None) if ov.lag is not None else None,
                    1,
                ),
            }
        out[name] = per_def
    return out


def fingerprint_site(site_id: str, site_dir: Path) -> dict[str, Any]:
    """Compute the full Pillar 3 structural fingerprint for one generated site."""
    t0 = time.perf_counter()
    con = duckdb.connect(":memory:")
    try:
        person_pq = _pq(site_dir, "cdm", "person")
        op_pq = _pq(site_dir, "cdm", "observation_period")
        visit_pq = _pq(site_dir, "cdm", "visit_occurrence")
        death_pq = _pq(site_dir, "cdm", "death")
        era_pq = _pq(site_dir, "cdm", "drug_era")
        meas_pq = _pq(site_dir, "cdm", "measurement")
        cond_pq = _pq(site_dir, "cdm", "condition_occurrence")
        anc_pq = _pq(site_dir, "cdm", "concept_ancestor")
        orc_person_pq = _pq(site_dir, "oracle", "oracle_person")

        # 1. Demographics & observation-period distribution & death capture
        demo = con.execute(
            f"""
            SELECT
                COUNT(*) AS n_persons,
                AVG(CASE WHEN gender_concept_id = 8532 THEN 1.0 ELSE 0.0 END) AS frac_female,
                AVG(2020 - year_of_birth) AS mean_age_2020,
                QUANTILE_CONT(2020 - year_of_birth, 0.10) AS age_p10,
                QUANTILE_CONT(2020 - year_of_birth, 0.25) AS age_p25,
                QUANTILE_CONT(2020 - year_of_birth, 0.50) AS age_p50,
                QUANTILE_CONT(2020 - year_of_birth, 0.75) AS age_p75,
                QUANTILE_CONT(2020 - year_of_birth, 0.90) AS age_p90,
                AVG(CASE WHEN race_concept_id > 0 THEN 1.0 ELSE 0.0 END) AS frac_known_race
            FROM {person_pq}
            """
        ).fetchone()
        assert demo is not None

        obs_stats = con.execute(
            f"""
            WITH spells AS (
                SELECT
                    person_id,
                    COUNT(*) AS n_spells,
                    MIN(observation_period_start_date) AS first_start,
                    SUM(
                        DATE_DIFF(
                            'day',
                            observation_period_start_date,
                            observation_period_end_date
                        ) + 1
                    ) / 365.25 AS total_obs_yr
                FROM {op_pq}
                GROUP BY person_id
            )
            SELECT
                AVG(total_obs_yr),
                QUANTILE_CONT(total_obs_yr, 0.10),
                QUANTILE_CONT(total_obs_yr, 0.25),
                QUANTILE_CONT(total_obs_yr, 0.50),
                QUANTILE_CONT(total_obs_yr, 0.75),
                QUANTILE_CONT(total_obs_yr, 0.90),
                AVG(CASE WHEN n_spells > 1 THEN 1.0 ELSE 0.0 END),
                AVG(CASE WHEN first_start > DATE '2016-01-01' THEN 1.0 ELSE 0.0 END),
                SUM(total_obs_yr)
            FROM spells
            """
        ).fetchone()
        assert obs_stats is not None

        death_stats = con.execute(
            f"""
            SELECT
                (
                    SELECT COUNT(*) FROM {orc_person_pq} WHERE true_death_date IS NOT NULL
                ) AS true_deaths,
                (SELECT COUNT(*) FROM {death_pq}) AS cdm_deaths,
                (SELECT COUNT(*) FROM {orc_person_pq} o
                 JOIN {death_pq} d ON d.person_id = o.person_id
                 WHERE o.true_death_date IS NOT NULL) AS captured_true_deaths
            """
        ).fetchone()
        assert death_stats is not None
        true_deaths, cdm_deaths, captured_deaths = (
            int(death_stats[0]),
            int(death_stats[1]),
            int(death_stats[2]),
        )

        # 2. Age-stratified OP/ER/IP visit rates per person-year
        visit_by_age: dict[str, Any] = {}
        age_visit_rows = con.execute(
            f"""
            WITH p_obs AS (
                SELECT
                    p.person_id,
                    2020 - p.year_of_birth AS age,
                    SUM(
                        DATE_DIFF(
                            'day',
                            op.observation_period_start_date,
                            op.observation_period_end_date
                        ) + 1
                    ) / 365.25 AS py
                FROM {person_pq} p
                JOIN {op_pq} op ON op.person_id = p.person_id
                GROUP BY p.person_id, p.year_of_birth
            ),
            v_cnt AS (
                SELECT
                    person_id,
                    SUM(CASE WHEN visit_concept_id = 9202 THEN 1 ELSE 0 END) AS n_op,
                    SUM(CASE WHEN visit_concept_id IN (9203, 262) THEN 1 ELSE 0 END) AS n_er,
                    SUM(CASE WHEN visit_concept_id IN (9201, 262) THEN 1 ELSE 0 END) AS n_ip
                FROM {visit_pq}
                GROUP BY person_id
            )
            SELECT
                CASE
                    WHEN p.age < 45 THEN '<45'
                    WHEN p.age < 65 THEN '45-64'
                    WHEN p.age < 80 THEN '65-79'
                    ELSE '80+'
                END AS band,
                COUNT(*) AS n_p,
                SUM(p.py) AS sum_py,
                SUM(COALESCE(v.n_op, 0)) / NULLIF(SUM(p.py), 0) AS op_per_py,
                SUM(COALESCE(v.n_er, 0)) / NULLIF(SUM(p.py), 0) AS er_per_py,
                SUM(COALESCE(v.n_ip, 0)) / NULLIF(SUM(p.py), 0) AS ip_per_py
            FROM p_obs p
            LEFT JOIN v_cnt v ON v.person_id = p.person_id
            GROUP BY band
            """
        ).fetchall()
        for band, n_p, sum_py, op_r, er_r, ip_r in age_visit_rows:
            visit_by_age[str(band)] = {
                "n_persons": int(n_p),
                "person_years": _round_opt(sum_py, 1),
                "op_per_py": _round_opt(op_r, 3),
                "er_per_py": _round_opt(er_r, 3),
                "ip_per_py": _round_opt(ip_r, 3),
            }

        # 3. Polypharmacy, persistence & lab-order acuity (Agniel 2018 signal)
        poly = con.execute(
            f"""
            WITH p20 AS (
                SELECT DISTINCT p.person_id
                FROM {person_pq} p
                JOIN {op_pq} op ON op.person_id = p.person_id
                WHERE op.observation_period_start_date <= DATE '2020-01-01'
                  AND op.observation_period_end_date >= DATE '2020-12-31'
            ),
            d20 AS (
                SELECT person_id, COUNT(DISTINCT drug_concept_id) AS n_ing
                FROM {era_pq}
                WHERE drug_era_start_date <= DATE '2020-12-31'
                  AND drug_era_end_date >= DATE '2020-01-01'
                GROUP BY person_id
            )
            SELECT
                COUNT(*),
                AVG(COALESCE(d.n_ing, 0)),
                QUANTILE_CONT(COALESCE(d.n_ing, 0), 0.50),
                QUANTILE_CONT(COALESCE(d.n_ing, 0), 0.90),
                AVG(CASE WHEN COALESCE(d.n_ing, 0) >= 5 THEN 1.0 ELSE 0.0 END)
            FROM p20 LEFT JOIN d20 d ON d.person_id = p20.person_id
            """
        ).fetchone()
        assert poly is not None

        persistence: dict[str, Any] = {}
        for drug_name, ing_id in PERSISTENCE_DRUGS:
            row = con.execute(
                f"""
                WITH first_era AS (
                    SELECT person_id,
                           drug_era_start_date AS s,
                           drug_era_end_date AS e,
                           ROW_NUMBER() OVER (
                               PARTITION BY person_id ORDER BY drug_era_start_date
                           ) AS rn
                    FROM {era_pq}
                    WHERE drug_concept_id = {ing_id}
                ),
                f AS (
                    SELECT fe.person_id, DATE_DIFF('day', fe.s, fe.e) + 1 AS dur_days
                    FROM first_era fe
                    JOIN {op_pq} op ON op.person_id = fe.person_id
                     AND fe.s BETWEEN op.observation_period_start_date
                                  AND op.observation_period_end_date
                    WHERE fe.rn = 1
                      AND op.observation_period_end_date >= fe.s + INTERVAL '365 DAY'
                )
                SELECT
                    COUNT(*),
                    QUANTILE_CONT(dur_days, 0.50),
                    AVG(CASE WHEN dur_days >= 180 THEN 1.0 ELSE 0.0 END),
                    AVG(CASE WHEN dur_days >= 365 THEN 1.0 ELSE 0.0 END)
                FROM f
                """
            ).fetchone()
            assert row is not None
            persistence[drug_name] = {
                "n_eligible_365d": int(row[0]),
                "median_first_era_days": _round_opt(row[1], 1),
                "persist_180d": _round_opt(row[2], 4),
                "persist_365d": _round_opt(row[3], 4),
            }

        lab_stats = con.execute(
            f"""
            SELECT
                COUNT(*) AS total_meas,
                AVG(CASE WHEN value_as_number IS NOT NULL THEN 1.0 ELSE 0.0 END) AS frac_numeric,
                AVG(
                    CASE WHEN unit_concept_id IS NOT NULL AND unit_concept_id > 0
                    THEN 1.0 ELSE 0.0 END
                ) AS frac_with_unit,
                (
                    SELECT COUNT(DISTINCT person_id)::DOUBLE
                    FROM {meas_pq}
                    WHERE measurement_concept_id IN (
                        3038553, 3004249, 3012888, 3025315, 3036277, 3027018
                    )
                ) / NULLIF((SELECT COUNT(*)::DOUBLE FROM {person_pq}), 0) AS frac_persons_vitals
            FROM {meas_pq}
            """
        ).fetchone()
        assert lab_stats is not None

        # Agniel 2018 acuity signal: prior-year lab count for future 1y AMI cases vs controls
        agniel = con.execute(
            f"""
            WITH base AS (
                SELECT DISTINCT person_id
                FROM {op_pq}
                WHERE observation_period_start_date <= DATE '2019-01-01'
                  AND observation_period_end_date >= DATE '2019-01-01'
            ),
            ami_desc AS (
                SELECT descendant_concept_id AS cid FROM {anc_pq} WHERE ancestor_concept_id = 312327
                UNION SELECT 312327
            ),
            future_ami AS (
                SELECT DISTINCT person_id
                FROM {cond_pq}
                WHERE condition_concept_id IN (SELECT cid FROM ami_desc)
                  AND condition_start_date > DATE '2019-01-01'
                  AND condition_start_date <= DATE '2020-01-01'
            ),
            prior_labs AS (
                SELECT person_id, COUNT(*) AS n_labs
                FROM {meas_pq}
                WHERE measurement_date >= DATE '2018-01-01'
                  AND measurement_date <= DATE '2019-01-01'
                GROUP BY person_id
            )
            SELECT
                AVG(
                    CASE WHEN fa.person_id IS NOT NULL THEN COALESCE(pl.n_labs, 0) END
                ) AS mean_labs_ami,
                AVG(
                    CASE WHEN fa.person_id IS NULL THEN COALESCE(pl.n_labs, 0) END
                ) AS mean_labs_ctrl,
                AVG(
                    CASE WHEN fa.person_id IS NOT NULL
                    THEN CASE WHEN COALESCE(pl.n_labs, 0) > 0 THEN 1.0 ELSE 0.0 END END
                ) AS any_lab_ami,
                AVG(
                    CASE WHEN fa.person_id IS NULL
                    THEN CASE WHEN COALESCE(pl.n_labs, 0) > 0 THEN 1.0 ELSE 0.0 END END
                ) AS any_lab_ctrl
            FROM base b
            LEFT JOIN future_ami fa ON fa.person_id = b.person_id
            LEFT JOIN prior_labs pl ON pl.person_id = b.person_id
            """
        ).fetchone()
        assert agniel is not None
        labs_ami = float(agniel[0]) if agniel[0] is not None else 0.0
        labs_ctrl = float(agniel[1]) if agniel[1] is not None else 0.0

        # 4. Feature geometry + Phenotype evaluation via OracleHandle
        geom = _feature_geometry_metrics(con, site_dir)
        oracle = osim.OracleHandle.open(site_dir / "oracle")
        pheno = _evaluate_site_phenotypes(con, site_dir, oracle)

        # True drug utilization switching truth from Oracle
        dus_truth = oracle.true_drug_utilization()

        return {
            "site_id": site_id,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "demographics": {
                "n_persons": int(demo[0]),
                "frac_female": _round_opt(demo[1], 4),
                "frac_known_race": _round_opt(demo[8], 4),
                "mean_age_2020": _round_opt(demo[2], 2),
                "age_quantiles_2020": {
                    "p10": _round_opt(demo[3], 1),
                    "p25": _round_opt(demo[4], 1),
                    "p50": _round_opt(demo[5], 1),
                    "p75": _round_opt(demo[6], 1),
                    "p90": _round_opt(demo[7], 1),
                },
            },
            "observation_periods": {
                "mean_years": _round_opt(obs_stats[0], 3),
                "quantiles_years": {
                    "p10": _round_opt(obs_stats[1], 3),
                    "p25": _round_opt(obs_stats[2], 3),
                    "p50": _round_opt(obs_stats[3], 3),
                    "p75": _round_opt(obs_stats[4], 3),
                    "p90": _round_opt(obs_stats[5], 3),
                },
                "multi_spell_fraction": _round_opt(obs_stats[6], 4),
                "staggered_entry_fraction": _round_opt(obs_stats[7], 4),
                "total_person_years": _round_opt(obs_stats[8], 1),
            },
            "death_capture": {
                "oracle_true_deaths": true_deaths,
                "cdm_deaths": cdm_deaths,
                "captured_true_deaths": captured_deaths,
                "capture_sensitivity": _round_opt(
                    captured_deaths / true_deaths if true_deaths > 0 else None, 4
                ),
            },
            "visit_rates_by_age": visit_by_age,
            "polypharmacy_2020": {
                "n_full_year_2020": int(poly[0]),
                "mean_distinct_ingredients": _round_opt(poly[1], 2),
                "median_distinct_ingredients": _round_opt(poly[2], 1),
                "p90_distinct_ingredients": _round_opt(poly[3], 1),
                "frac_ge5_ingredients": _round_opt(poly[4], 4),
            },
            "drug_persistence": persistence,
            "oracle_switching_truth": {
                sw.name: {
                    "n_eligible": int(sw.n_eligible),
                    "n_switched": int(sw.n_switched),
                    "switch_rate": _round_opt(sw.switch_rate, 4),
                    "median_days_to_switch": _round_opt(sw.median_days_to_switch, 1),
                }
                for sw in dus_truth.switches
            },
            "measurements": {
                "total_rows": int(lab_stats[0]),
                "frac_numeric_value": _round_opt(lab_stats[1], 4),
                "frac_with_unit": _round_opt(lab_stats[2], 4),
                "frac_persons_with_vitals": _round_opt(lab_stats[3], 4),
                "agniel_prior_1y_labs_future_ami": _round_opt(labs_ami, 3),
                "agniel_prior_1y_labs_controls": _round_opt(labs_ctrl, 3),
                "agniel_lab_count_ratio_ami_vs_ctrl": _round_opt(
                    labs_ami / labs_ctrl if labs_ctrl > 0 else None, 3
                ),
                "agniel_any_lab_ami": _round_opt(agniel[2], 4),
                "agniel_any_lab_ctrl": _round_opt(agniel[3], 4),
            },
            "feature_geometry": geom,
            "phenotype_validity": pheno,
        }
    finally:
        con.close()


def run_network_fingerprint(
    network_dir: Path,
    manifest_path: Path,
    out_path: Path,
) -> dict[str, Any]:
    """Run Pillar 3 fingerprinting across all sites plus NetworkOracle reference truth."""
    t_all = time.perf_counter()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    site_order: list[str] = list(manifest["site_order"])

    per_site: dict[str, Any] = {}
    for site_id in site_order:
        site_dir = network_dir / site_id
        print(f"[Pillar 3] Fingerprinting {site_id} ({site_dir})...", flush=True)
        res = fingerprint_site(site_id, site_dir)
        per_site[site_id] = res
        fg = res["feature_geometry"]["cooccurrence_geometry"]
        print(
            f"  {site_id}: obs_med={res['observation_periods']['quantiles_years']['p50']}y | "
            f"death_sens={res['death_capture']['capture_sensitivity']} | "
            f"lab_num={res['measurements']['frac_numeric_value']} | "
            f"cond_codes={res['feature_geometry']['n_distinct_condition_concepts']} | "
            f"mean|r|={fg.get('mean_abs_corr')} eff_rank_ratio={fg.get('effective_rank_ratio')} "
            f"({res['elapsed_seconds']}s)",
            flush=True,
        )

    # NetworkOracle ground-truth incidence & cross-site causal truth
    net_oracle = NetworkOracleHandle.from_directory(network_dir)
    oracle_inc: dict[str, dict[str, float]] = {}
    for cond_name, _ in PHENOTYPE_OUTCOMES:
        inc_tables = net_oracle.network_true_incidence(
            cond_name, calendar=("2016-01-01", "2024-12-31"), by_year=False
        )
        oracle_inc[cond_name] = {}
        for sid, tbl in inc_tables.items():
            if tbl.num_rows > 0 and "incidence_rate_per_1000_py" in tbl.column_names:
                val = tbl.column("incidence_rate_per_1000_py").to_pylist()[0]
                if val is not None and math.isfinite(float(val)):
                    oracle_inc[cond_name][sid] = round(float(val) * 100.0, 1)

    net_effects: dict[str, Any] = {}
    for label, outcome, target, comp in (
        ("oa_nsaid_gibleed", "gi_bleed", "celecoxib", "non_selective_nsaid"),
        ("afib_doac_warfarin", "stroke", "doac", "warfarin"),
    ):
        rep = net_oracle.network_true_effect(
            outcome=outcome,
            target=target,
            comparator=comp,
            horizon_days=365.0,
            scale="log_hr",
        )
        net_effects[label] = {
            "finite_weighted_mean": _round_opt(rep.finite_weighted_mean, 5),
            "finite_weighted_dispersion": _round_opt(rep.finite_weighted_dispersion, 5),
            "der_simonian_laird_tau2": _round_opt(rep.der_simonian_laird_tau2, 6),
            "total_cohort_n": int(rep.total_cohort_n),
            "per_site": {
                sr.site_id: {
                    "n_cohort": int(sr.n_cohort),
                    "effect": _round_opt(sr.effect, 5),
                    "structural_log_hr": _round_opt(sr.structural_log_hr, 5),
                }
                for sr in rep.per_site
            },
        }

    payload: dict[str, Any] = {
        "pillar": "pillar3_structural_fingerprint",
        "dgp_version": manifest.get("dgp_version", 3),
        "elapsed_seconds": round(time.perf_counter() - t_all, 2),
        "n_per_site": manifest["n_per_site"],
        "vocab_tier": manifest["vocab_tier"],
        "sites": per_site,
        "network_oracle_incidence_per_100k_py": oracle_inc,
        "network_oracle_true_effects": net_effects,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[Pillar 3] Completed in {payload['elapsed_seconds']}s -> {out_path}", flush=True)
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Pillar 3 structural database fingerprinting."""
    parser = argparse.ArgumentParser(
        description="Run Pillar 3 structural database fingerprinting across the 4-site network."
    )
    parser.add_argument("--network-dir", type=Path, required=True, help="Generated network dir.")
    parser.add_argument("--manifest", type=Path, required=True, help="audit_manifest.json path.")
    parser.add_argument("--out", type=Path, required=True, help="Output pillar3_fingerprint.json.")
    args = parser.parse_args(argv)
    run_network_fingerprint(args.network_dir, args.manifest, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
