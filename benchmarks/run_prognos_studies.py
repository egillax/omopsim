#!/usr/bin/env python3
"""Reproducible `prognos` + classic OHDSI PredictionTaskCatalogue benchmark on omopsim."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import duckdb

import omopsim as osim


def main() -> None:
    """Run classic OHDSI prediction cohort summaries and verify prognos connectivity."""
    parser = argparse.ArgumentParser(description="Run classic OHDSI prediction tasks on omopsim.")
    parser.add_argument("--n", type=int, default=20_000, help="Synthetic population size.")
    parser.add_argument("--cdm-version", choices=("5.4", "5.5"), default="5.5")
    args = parser.parse_args()

    try:
        import prognos  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "This benchmark requires `prognos` installed in the active environment."
        ) from exc

    with tempfile.TemporaryDirectory(prefix="omopsim_prognos_") as td:
        root = Path(td)
        db_path = root / "omopsim_gp.duckdb"
        sim = osim.Simulation(
            population=osim.Population(n=args.n, calendar=("2016-01-01", "2024-12-31")),
            clinical=osim.ClinicalModel.general_population(),
            site=osim.SiteProfile.preset("gp"),
            cdm_version=args.cdm_version,
            seed=42,
        )
        with sim.generate(root / "pq", oracle=True) as run:
            con = run.to_duckdb(db_path, materialize=True)
            con.close()

        con = duckdb.connect(str(db_path))
        try:
            # Populate a landmark target cohort (1) and 1-yr mortality outcome (2) in results.cohort
            con.execute("DELETE FROM results.cohort")
            con.execute(
                """
                INSERT INTO results.cohort
                SELECT 1, op.person_id, DATE '2018-01-01', op.observation_period_end_date
                FROM main.observation_period op
                LEFT JOIN main.death d ON d.person_id = op.person_id
                WHERE op.observation_period_start_date <= DATE '2017-01-01'
                  AND op.observation_period_end_date >= DATE '2018-01-01'
                  AND (d.death_date IS NULL OR d.death_date > DATE '2018-01-01')
                """
            )
            con.execute(
                """
                INSERT INTO results.cohort
                SELECT 2, person_id, death_date, death_date
                FROM main.death
                """
            )
            # Genuine person-level incident time-at-risk cohort summaries (excluding prior
            # prevalent outcome <= index_date so repeated chronic visit codes are never counted).
            tar_queries = {
                "T2DM -> Diabetic complications (3y)": """
                    WITH t AS (
                        SELECT person_id, MIN(condition_start_date) AS idx
                        FROM condition_occurrence WHERE condition_concept_id = 201826
                        GROUP BY person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id IN (443731, 4226121, 37016354)
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id IN (443731, 4226121, 37016354)
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 1095 DAY
                           )) AS n_o
                    FROM elig
                """,
                "AFib -> Ischemic Stroke (2y)": """
                    WITH t AS (
                        SELECT person_id, MIN(condition_start_date) AS idx
                        FROM condition_occurrence WHERE condition_concept_id = 313217
                        GROUP BY person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id = 443454
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id = 443454
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 730 DAY
                           )) AS n_o
                    FROM elig
                """,
                "OA/NSAID -> GI Hemorrhage (1y)": """
                    WITH t AS (
                        SELECT person_id, MIN(drug_era_start_date) AS idx
                        FROM drug_era
                        WHERE drug_concept_id IN (1118084, 1124300, 1115008, 1177480)
                        GROUP BY person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id = 192671
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id = 192671
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 365 DAY
                           )) AS n_o
                    FROM elig
                """,
                "Depression/SSRI -> Nausea (1y)": """
                    WITH t AS (
                        SELECT person_id, MIN(drug_era_start_date) AS idx
                        FROM drug_era
                        WHERE drug_concept_id IN (739138, 755695, 797617, 743670)
                        GROUP BY person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id = 31967
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id = 31967
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 365 DAY
                           )) AS n_o
                    FROM elig
                """,
                "COVID-19 -> Pneumonia (30d)": """
                    WITH t AS (
                        SELECT person_id, MIN(condition_start_date) AS idx
                        FROM condition_occurrence WHERE condition_concept_id = 37311061
                        GROUP BY person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id = 255848
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id = 255848
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 30 DAY
                           )) AS n_o
                    FROM elig
                """,
                "Elderly (65+) -> Dementia (5y)": """
                    WITH t AS (
                        SELECT p.person_id, MIN(op.observation_period_start_date) AS idx
                        FROM person p
                        JOIN observation_period op ON op.person_id = p.person_id
                        WHERE 2016 - p.year_of_birth >= 65
                        GROUP BY p.person_id
                    ),
                    elig AS (
                        SELECT t.person_id, t.idx FROM t
                        WHERE NOT EXISTS (
                            SELECT 1 FROM condition_occurrence p
                            WHERE p.person_id = t.person_id
                              AND p.condition_concept_id = 4182210
                              AND p.condition_start_date <= t.idx
                        )
                    )
                    SELECT COUNT(*) AS n_t,
                           COUNT(*) FILTER (WHERE EXISTS (
                               SELECT 1 FROM condition_occurrence o
                               WHERE o.person_id = elig.person_id
                                 AND o.condition_concept_id = 4182210
                                 AND o.condition_start_date > elig.idx
                                 AND o.condition_start_date <= elig.idx + INTERVAL 1825 DAY
                           )) AS n_o
                    FROM elig
                """,
            }
            for study, sql in tar_queries.items():
                row = con.execute(sql).fetchone()
                nt = 0 if row is None else int(row[0])
                no = 0 if row is None else int(row[1])
                pct = 100.0 * no / max(nt, 1)
                print(f"  {study:36s} | target_n={nt:6,d} | incident_n={no:5,d} ({pct:4.2f}%)")
        finally:
            con.close()

        db = prognos.connect(
            str(db_path), cdm_schema="main", cohort_schema="results", cohort_table="cohort"
        )
        print(f"Connected prognos to {db_path} (CDM v{args.cdm_version}, N={args.n:,d})")

        # Verify full prognos SQL extraction (RiskScore dcsi/charlson/chads2/cha2ds2_vasc,
        # MeasurementValues range groups, condition & drug ancestors)
        covs = prognos.Covariates(
            [
                prognos.covariates.Demographics(),
                prognos.covariates.Concepts("condition", ancestors=True),
                prognos.covariates.Concepts("drug", ancestors=True),
                prognos.covariates.RiskScore("charlson"),
                prognos.covariates.RiskScore("chads2"),
                prognos.covariates.RiskScore("cha2ds2_vasc"),
                prognos.covariates.RiskScore("dcsi"),
                prognos.covariates.MeasurementValues(as_range_groups=True),
            ]
        )
        problem = prognos.Problem(
            target=prognos.Cohort(1),
            outcome=prognos.Cohort(2),
            time_at_risk=prognos.TimeAtRisk(1, 365),
        )
        data = prognos.extract(problem, db, covariates=covs)
        csr = data.to_csr()
        cov_ref = data.covariate_data.reference
        cov_names = cov_ref.column("name").to_pylist() if "name" in cov_ref.column_names else []
        dcsi_rows = [n for n in cov_names if "dcsi" in str(n).lower()]
        charlson_rows = [n for n in cov_names if "charlson" in str(n).lower()]
        chads_rows = [n for n in cov_names if "chads" in str(n).lower()]
        print(
            f"prognos.extract OK: n={data.n:,d}, n_outcomes={data.n_outcomes:,d}, "
            f"n_covariates={csr.shape[1]:,d}, nnz={csr.nnz:,d} "
            f"(dcsi={len(dcsi_rows)}, charlson={len(charlson_rows)}, chads={len(chads_rows)})"
        )
        if hasattr(db, "close"):
            db.close()


if __name__ == "__main__":
    main()
