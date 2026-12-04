from __future__ import annotations

from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa

import omopsim as osim


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney AUROC without external ML dependencies."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    pos = s[y == 1]
    neg = s[y == 0]
    assert len(pos) > 0 and len(neg) > 0
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    n = len(sorted_s)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos_ranks = float(ranks[y == 1].sum())
    return (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)


def test_oracle_monte_carlo_convergence_and_discrimination(tmp_path: Path) -> None:
    n = 25_000
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0),
        site=osim.SiteProfile.preset("gp"),
        seed=2026,
    )
    run = sim.generate(tmp_path / "mc_25k", oracle=True)
    oracle = run.oracle
    assert oracle is not None

    # Re-open from disk to test OracleHandle.open() as well
    reopened = osim.OracleHandle.open(tmp_path / "mc_25k")
    assert reopened.spec_sha256 == oracle.spec_sha256

    cohort = pa.table(
        {
            "subject_id": pa.array(range(1, n + 1), type=pa.int64()),
            "cohort_start_date": pa.array([date(2016, 1, 1)] * n, type=pa.date32()),
        }
    )
    horizon = 730.0
    cutoff = date(2017, 12, 31)

    con = run.to_duckdb(":memory:", materialize=False)
    try:
        # 1. Exact Gompertz all-cause death convergence (+ finite Monte Carlo SE column)
        pred_death = reopened.predict_risk(cohort, "death", horizon_days=horizon)
        p_star_death = pred_death["true_risk"].to_numpy()
        se_mc_death = pred_death["true_risk_se"].to_numpy()
        assert np.all(np.isfinite(se_mc_death)) and np.all(se_mc_death >= 0.0)
        y_death = (
            con.execute(
                f"""
                SELECT CASE WHEN true_death_date IS NOT NULL
                             AND true_death_date <= DATE '{cutoff}' THEN 1 ELSE 0 END AS y
                FROM oracle.oracle_person
                ORDER BY person_id
                """
            )
            .fetchnumpy()["y"]
            .astype(np.int64)
        )
        mean_star = float(p_star_death.mean())
        mean_emp = float(y_death.mean())
        se = float(np.sqrt(mean_star * (1.0 - mean_star) / n))
        assert abs(mean_emp - mean_star) < 3.5 * se, (
            f"death CIF drift: emp={mean_emp:.5f}, oracle={mean_star:.5f}, se={se:.5f}"
        )
        assert _binary_auroc(y_death, p_star_death) > 0.78

        # 2. Exact GI bleed competing-risk convergence
        pred_gi = reopened.predict_risk(cohort, "gi_bleed", horizon_days=horizon)
        p_star_gi = pred_gi["true_risk"].to_numpy()
        s_star_gi = pred_gi["true_survival"].to_numpy()
        d_star_gi = pred_gi["true_competing_death_risk"].to_numpy()
        assert np.allclose(p_star_gi + s_star_gi + d_star_gi, 1.0, atol=1e-11)

        y_gi = (
            con.execute(
                f"""
                WITH first_gi AS (
                    SELECT person_id, MIN(true_onset_date) AS onset
                    FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = 192671
                      AND true_onset_date > DATE '2016-01-01'
                    GROUP BY person_id
                )
                SELECT CASE
                    WHEN g.onset IS NOT NULL
                     AND g.onset <= DATE '{cutoff}'
                     AND (p.true_death_date IS NULL OR g.onset <= p.true_death_date)
                    THEN 1 ELSE 0 END AS y
                FROM oracle.oracle_person p
                LEFT JOIN first_gi g ON g.person_id = p.person_id
                ORDER BY p.person_id
                """
            )
            .fetchnumpy()["y"]
            .astype(np.int64)
        )
        mean_star_gi = float(p_star_gi.mean())
        mean_emp_gi = float(y_gi.mean())
        se_gi = float(np.sqrt(mean_star_gi * (1.0 - mean_star_gi) / n))
        assert abs(mean_emp_gi - mean_star_gi) < 3.5 * se_gi, (
            f"gi_bleed CIF drift: emp={mean_emp_gi:.5f}, oracle={mean_star_gi:.5f}, se={se_gi:.5f}"
        )
        assert _binary_auroc(y_gi, p_star_gi) > 0.70

        # 3. Exact negative-control convergence (concept 139099 = negative_control:0)
        pred_nc = reopened.predict_risk(cohort, "139099", horizon_days=horizon)
        p_star_nc = pred_nc["true_risk"].to_numpy()
        y_nc = (
            con.execute(
                f"""
                WITH first_nc AS (
                    SELECT person_id, MIN(true_onset_date) AS onset
                    FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = 139099
                      AND true_onset_date > DATE '2016-01-01'
                    GROUP BY person_id
                )
                SELECT CASE
                    WHEN g.onset IS NOT NULL
                     AND g.onset <= DATE '{cutoff}'
                     AND (p.true_death_date IS NULL OR g.onset <= p.true_death_date)
                    THEN 1 ELSE 0 END AS y
                FROM oracle.oracle_person p
                LEFT JOIN first_nc g ON g.person_id = p.person_id
                ORDER BY p.person_id
                """
            )
            .fetchnumpy()["y"]
            .astype(np.int64)
        )
        mean_star_nc = float(p_star_nc.mean())
        mean_emp_nc = float(y_nc.mean())
        se_nc = float(np.sqrt(mean_star_nc * (1.0 - mean_star_nc) / n))
        assert abs(mean_emp_nc - mean_star_nc) < 3.5 * se_nc, (
            f"NC0 CIF drift: emp={mean_emp_nc:.5f}, oracle={mean_star_nc:.5f}, se={se_nc:.5f}"
        )
    finally:
        con.close()


def test_oracle_counterfactuals_and_negative_control_exact_null(tmp_path: Path) -> None:
    custom_log_hr = -0.55
    sim = osim.Simulation(
        population=osim.Population(n=500, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=0).with_override(
            "oa_nsaid_gibleed",
            true_log_hr=custom_log_hr,
        ),
        site=osim.SiteProfile.preset("gp"),
        seed=77,
    )
    run = sim.generate(tmp_path / "cf_test", oracle=True)
    oracle = run.oracle
    assert oracle is not None

    cohort = {
        "person_id": list(range(1, 501)),
        "cohort_start_date": ["2017-01-01"] * 500,
    }

    # Celecoxib vs non-selective NSAID on GI bleed: strictly protective CATE < 0 for alive subjects,
    # exact 0.0 for subjects already dead before index_date (2017-01-01), and exact structural HR
    cf_gi = oracle.counterfactuals(
        cohort, "gi_bleed", "celecoxib", "non_selective_nsaid", horizon_days=365
    )
    assert np.allclose(cf_gi["true_hr"].to_numpy(), np.exp(custom_log_hr), rtol=1e-12)
    op = oracle.person_table()
    dead_dates = op["true_death_date"].to_pylist()
    alive_mask = np.array([d is None or d > date(2017, 1, 1) for d in dead_dates], dtype=bool)
    cate = cf_gi["cate"].to_numpy()
    assert alive_mask.sum() > 450
    assert np.all(cate[alive_mask] < 0.0)
    assert np.all(cate[~alive_mask] == 0.0)
    assert np.isclose(
        oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid"),
        np.exp(custom_log_hr),
        rtol=1e-12,
    )

    # Exact cause-specific null on negative controls: HR === 1.0 to machine precision,
    # and indirect competing-risk CATE (from prevented fatal GI bleeds) is negligible
    cf_nc = oracle.counterfactuals(
        cohort, "negative_control:3", "celecoxib", "non_selective_nsaid", horizon_days=365
    )
    assert np.allclose(cf_nc["true_hr"].to_numpy(), 1.0, atol=1e-15)
    assert abs(float(cf_nc["cate"].to_numpy().mean())) < 1e-5
    assert np.max(np.abs(cf_nc["cate"].to_numpy())) < 5e-4


def test_longitudinal_ou_autocorrelation_and_zipf_background_cloud(tmp_path: Path) -> None:
    sim = osim.Simulation(
        population=osim.Population(n=4_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population(background_cloud_size=1_200),
        site=osim.SiteProfile.preset("gp"),
        seed=123,
    )
    run = sim.generate(tmp_path / "ou_zipf", oracle=True)
    con = run.to_duckdb(":memory:", materialize=False)
    try:
        # 1. Verify OU within-person consecutive-visit autocorrelation for BMI (3038553) & eGFR
        for cid, min_r in ((3038553, 0.70), (1619025, 0.65), (3004249, 0.45)):
            pairs = con.execute(
                f"""
                WITH ordered AS (
                    SELECT
                        person_id,
                        value_as_number AS v,
                        LAG(value_as_number) OVER (
                            PARTITION BY person_id ORDER BY measurement_date, measurement_id
                        ) AS v_prev
                    FROM measurement
                    WHERE measurement_concept_id = {cid}
                      AND value_as_number IS NOT NULL
                )
                SELECT CORR(v, v_prev) FROM ordered WHERE v_prev IS NOT NULL
                """
            ).fetchone()
            assert pairs is not None and pairs[0] is not None
            assert float(pairs[0]) > min_r, f"OU autocorrelation too low for {cid}: {pairs[0]:.3f}"

        # 2. Verify Zipf background condition cloud richness & power-law frequency slope
        counts = (
            con.execute(
                """
                SELECT COUNT(*) AS cnt
                FROM condition_occurrence
                WHERE condition_concept_id >= 2000001000
                GROUP BY condition_concept_id
                ORDER BY cnt DESC
                """
            )
            .fetchnumpy()["cnt"]
            .astype(np.float64)
        )
        assert len(counts) >= 300, f"Expected rich Zipf tail (>=300 codes), got {len(counts)}"
        ranks = np.arange(1, len(counts) + 1, dtype=np.float64)
        top_k = min(200, len(counts))
        slope, _ = np.polyfit(np.log(ranks[:top_k]), np.log(counts[:top_k]), 1)
        assert -1.6 <= slope <= -0.7, f"Zipf log-log slope out of realistic range: {slope:.3f}"
    finally:
        con.close()


def test_site_profile_signatures_ehr_mnar_claims_churn_gp_lag(tmp_path: Path) -> None:
    pop = osim.Population(n=3_000, calendar=("2016-01-01", "2024-12-31"))
    clin = osim.ClinicalModel.general_population(background_cloud_size=200)

    dirs: dict[str, Path] = {}
    for prof in ("gp", "claims", "ehr", "linked"):
        d = tmp_path / f"site_{prof}"
        osim.Simulation(
            population=pop, clinical=clin, site=osim.SiteProfile.preset(prof), seed=555
        ).generate(d, oracle=True)
        dirs[prof] = d

    # 1. Causal Agniel (2018) MNAR lab ordering rate & off-hours timing predict mortality
    #    STRICTLY WITHOUT leaking future death dates (AUROC > 0.70 and <= Bayes-optimal oracle!)
    con_ehr = duckdb.connect(":memory:")
    try:
        m_path = str((dirs["ehr"] / "cdm" / "measurement.parquet").resolve()).replace("'", "''")
        ob_path = str((dirs["ehr"] / "cdm" / "observation_period.parquet").resolve()).replace(
            "'", "''"
        )
        op_path = str((dirs["ehr"] / "oracle" / "oracle_person.parquet").resolve()).replace(
            "'", "''"
        )
        d_path = str((dirs["ehr"] / "cdm" / "death.parquet").resolve()).replace("'", "''")
        rows = con_ehr.execute(
            f"""
            WITH obs AS (
                SELECT person_id,
                       GREATEST(
                           DATE_DIFF(
                               'day',
                               observation_period_start_date,
                               observation_period_end_date
                           ),
                           1
                       ) / 365.25 AS yrs,
                       observation_period_start_date AS s0
                FROM read_parquet('{ob_path}')
            ),
            lab_yr1 AS (
                SELECT m.person_id, COUNT(*) AS n_yr1
                FROM read_parquet('{m_path}') m
                JOIN obs o ON o.person_id = m.person_id
                WHERE m.measurement_date <= o.s0 + INTERVAL 365 DAY
                GROUP BY m.person_id
            ),
            lab_all AS (
                SELECT person_id,
                       COUNT(*) AS n_labs,
                       SUM(CASE
                           WHEN CAST(SUBSTR(measurement_time, 1, 2) AS INT) < 7
                             OR CAST(SUBSTR(measurement_time, 1, 2) AS INT) >= 19
                           THEN 1 ELSE 0 END) AS n_off
                FROM read_parquet('{m_path}')
                GROUP BY person_id
            )
            SELECT
                p.person_id,
                (o.s0 + INTERVAL 365 DAY)::DATE AS idx_d,
                CASE WHEN p.true_death_date IS NOT NULL THEN 1 ELSE 0 END AS died,
                COALESCE(la.n_labs, 0) / o.yrs AS lab_rate,
                COALESCE(la.n_off, 0) / GREATEST(COALESCE(la.n_labs, 0), 1.0) AS off_frac,
                COALESCE(l1.n_yr1, 0) AS labs_yr1,
                CASE WHEN p.true_death_date IS NOT NULL
                          AND p.true_death_date > o.s0 + INTERVAL 365 DAY
                     THEN 1 ELSE 0 END AS died_after_yr1,
                CASE WHEN p.true_death_date IS NULL
                          OR p.true_death_date > o.s0 + INTERVAL 365 DAY
                     THEN 1 ELSE 0 END AS alive_yr1
            FROM read_parquet('{op_path}') p
            JOIN obs o ON o.person_id = p.person_id
            LEFT JOIN lab_all la ON la.person_id = p.person_id
            LEFT JOIN lab_yr1 l1 ON l1.person_id = p.person_id
            ORDER BY p.person_id
            """
        ).fetchnumpy()
        auroc_rate = _binary_auroc(rows["died"], rows["lab_rate"])
        auroc_off = _binary_auroc(rows["died"], rows["off_frac"])
        mask = rows["alive_yr1"] == 1
        auroc_landmark = _binary_auroc(rows["died_after_yr1"][mask], rows["labs_yr1"][mask])
        ehr_oracle = osim.OracleHandle.open(dirs["ehr"])
        pred_o = ehr_oracle.predict_risk(
            {
                "person_id": rows["person_id"][mask],
                "cohort_start_date": pa.array(rows["idx_d"][mask]).cast(pa.date32()),
            },
            "death",
            horizon_days=365.25 * 8.0,
        )
        auroc_bayes = _binary_auroc(rows["died_after_yr1"][mask], pred_o["true_risk"].to_numpy())
        assert auroc_rate > 0.70, f"EHR Agniel MNAR lab-rate AUROC too weak: {auroc_rate:.3f}"
        assert auroc_off > 0.57, f"EHR off-hours lab AUROC too weak: {auroc_off:.3f}"
        assert auroc_landmark > 0.65, f"EHR landmark yr-1 lab AUROC too weak: {auroc_landmark:.3f}"
        assert auroc_landmark < auroc_bayes, (
            f"EHR lab signal ({auroc_landmark:.4f}) exceeded Bayes-optimal oracle "
            f"({auroc_bayes:.4f}) — potential future-death leakage!"
        )

        # EHR captures only a fraction of all true deaths (silent out-of-hospital death)
        death_counts = con_ehr.execute(
            f"""
            SELECT
                (SELECT COUNT(*) FROM read_parquet('{d_path}')) AS obs_d,
                (
                    SELECT COUNT(*) FROM read_parquet('{op_path}')
                    WHERE true_death_date IS NOT NULL
                ) AS true_d
            """
        ).fetchone()
        assert death_counts is not None
        ehr_capture = death_counts[0] / max(death_counts[1], 1)
        assert ehr_capture < 0.65
    finally:
        con_ehr.close()

    # 2. Claims has multi-spell churn (>1 obs_period per person on avg) & order-only labs (~18%)
    con_cl = duckdb.connect(":memory:")
    try:
        op_cl = str((dirs["claims"] / "cdm" / "observation_period.parquet").resolve()).replace(
            "'", "''"
        )
        m_cl = str((dirs["claims"] / "cdm" / "measurement.parquet").resolve()).replace("'", "''")
        n_spells = con_cl.execute(f"SELECT COUNT(*) FROM read_parquet('{op_cl}')").fetchone()
        assert n_spells is not None and n_spells[0] > 3_150
        comp = con_cl.execute(
            f"""
            SELECT AVG(CASE WHEN value_as_number IS NOT NULL THEN 1.0 ELSE 0.0 END)
            FROM read_parquet('{m_cl}')
            """
        ).fetchone()
        assert comp is not None and 0.10 <= float(comp[0]) <= 0.28
    finally:
        con_cl.close()

    # 3. GP exhibits positive inpatient hospital discharge coding lag
    con_gp = duckdb.connect(":memory:")
    try:
        oo_gp = str((dirs["gp"] / "oracle" / "oracle_disease_onset.parquet").resolve()).replace(
            "'", "''"
        )
        lag = con_gp.execute(
            f"""
            SELECT AVG(DATE_DIFF('day', true_onset_date, first_observed_date))
            FROM read_parquet('{oo_gp}')
            WHERE condition_concept_id IN (192671, 443454, 312327)
              AND first_observed_date IS NOT NULL
            """
        ).fetchone()
        assert lag is not None and float(lag[0]) > 5.0
    finally:
        con_gp.close()

    # 4. Linked has highest death capture & highest numeric lab completeness
    con_lk = duckdb.connect(":memory:")
    try:
        d_lk = str((dirs["linked"] / "cdm" / "death.parquet").resolve()).replace("'", "''")
        d_gp = str((dirs["gp"] / "cdm" / "death.parquet").resolve()).replace("'", "''")
        m_lk = str((dirs["linked"] / "cdm" / "measurement.parquet").resolve()).replace("'", "''")
        lk_d = con_lk.execute(f"SELECT COUNT(*) FROM read_parquet('{d_lk}')").fetchone()
        gp_d = con_lk.execute(f"SELECT COUNT(*) FROM read_parquet('{d_gp}')").fetchone()
        assert lk_d is not None and gp_d is not None and lk_d[0] >= gp_d[0]
        lk_comp = con_lk.execute(
            f"""
            SELECT AVG(CASE WHEN value_as_number IS NOT NULL THEN 1.0 ELSE 0.0 END)
            FROM read_parquet('{m_lk}')
            """
        ).fetchone()
        assert lk_comp is not None and float(lk_comp[0]) > 0.90
    finally:
        con_lk.close()
