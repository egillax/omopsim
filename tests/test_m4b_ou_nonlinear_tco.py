"""M4b-C calibration and verification suite.

Covers:
1. Disabled-by-default zero regression for M4b clinical knobs.
2. Adapted left-knot Layer-1 OU smooth relaxation, site invariance, and off-knot landmark
   Oracle calibration (AMI, Stroke, Death).
3. Nonlinear lab-coupled hazard elevation, subgroup enrichment, and 100% OHDSI DQD compliance.
4. Non-PH piecewise changepoint and HTE causal scenarios (OA/NSAID/GI bleed and AFib/Stroke)
   with empirical recovery and exact Oracle calibration.
5. Declarative ``CustomTcoPathway`` positive controls (HR = 1.25, 1.5, 2.0, 4.0), substream
   isolation, DQD compliance, and JSON/TOML config round-trip preservation.
"""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from omopsim import (
    CausalScenarioConfig,
    ClinicalModel,
    CustomTcoPathway,
    MarginalEffectReport,
    NonlinearHazardConfig,
    Population,
    Simulation,
    SiteProfile,
    SpecificationError,
    validate_parquet,
)


def _sql_path(path: Path) -> str:
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def _one_row(con: duckdb.DuckDBPyConnection, sql: str) -> tuple[object, ...]:
    rows = con.sql(sql).fetchall()
    assert len(rows) == 1
    return tuple(rows[0])


def _assert_eo_calibrated(
    p_star: np.ndarray,
    y_obs: np.ndarray,
    *,
    label: str,
    z_limit: float = 3.5,
    eo_bounds: tuple[float, float] = (0.85, 1.15),
) -> tuple[float, float, float, float]:
    """Assert binomial E/O calibration between Oracle predicted risk and realized events."""
    n = len(p_star)
    assert n == len(y_obs) and n > 0
    e_mean = float(np.mean(p_star))
    o_mean = float(np.mean(y_obs))
    assert o_mean > 0.0, f"{label}: zero observed events in cohort (n={n})"
    se = math.sqrt(e_mean * (1.0 - e_mean) / n)
    z = (e_mean - o_mean) / max(se, 1e-12)
    eo = e_mean / o_mean
    assert abs(e_mean - o_mean) <= z_limit * se, (
        f"{label} calibration drift: E={e_mean:.5f}, O={o_mean:.5f}, E/O={eo:.4f}, "
        f"SE={se:.5f}, |z|={abs(z):.2f} > {z_limit}"
    )
    assert eo_bounds[0] <= eo <= eo_bounds[1], (
        f"{label} E/O out of bounds {eo_bounds}: E={e_mean:.5f}, O={o_mean:.5f}, E/O={eo:.4f}"
    )
    return e_mean, o_mean, eo, z


def _realized_landmark_outcome(
    con: duckdb.DuckDBPyConnection,
    *,
    outcome_cid: int | None,
    t0: date,
    horizon_days: int,
    person_ids: np.ndarray,
    recurrent: bool = False,
) -> np.ndarray:
    """Compute realized Layer-1 competing-risk outcome indicator in (t0, t0 + horizon_days]."""
    cutoff = t0 + timedelta(days=horizon_days)
    coh_tbl = pa.table(
        {
            "row_idx": pa.array(range(len(person_ids)), type=pa.int64()),
            "person_id": pa.array(person_ids, type=pa.int64()),
        }
    )
    con.register("_cal_coh", coh_tbl)
    try:
        if outcome_cid is None:
            # All-cause death in (t0, cutoff]
            arr = con.sql(
                f"""
                SELECT CASE
                    WHEN p.true_death_date IS NOT NULL
                     AND p.true_death_date > DATE '{t0.isoformat()}'
                     AND p.true_death_date <= DATE '{cutoff.isoformat()}'
                    THEN 1 ELSE 0 END AS y
                FROM _cal_coh c
                JOIN oracle.oracle_person p ON p.person_id = c.person_id
                ORDER BY c.row_idx
                """
            ).fetchnumpy()["y"]
            return np.asarray(arr, dtype=np.int64)

        if recurrent:
            # Recurrent event (e.g. GI bleed): any onset in (t0, cutoff] before death
            arr = con.sql(
                f"""
                WITH first_post AS (
                    SELECT person_id, MIN(true_onset_date) AS onset
                    FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = {outcome_cid}
                      AND true_onset_date > DATE '{t0.isoformat()}'
                    GROUP BY person_id
                )
                SELECT CASE
                    WHEN (p.true_death_date IS NULL
                          OR p.true_death_date > DATE '{t0.isoformat()}')
                     AND f.onset IS NOT NULL
                     AND f.onset <= DATE '{cutoff.isoformat()}'
                     AND (p.true_death_date IS NULL OR f.onset <= p.true_death_date)
                    THEN 1 ELSE 0 END AS y
                FROM _cal_coh c
                JOIN oracle.oracle_person p ON p.person_id = c.person_id
                LEFT JOIN first_post f ON f.person_id = c.person_id
                ORDER BY c.row_idx
                """
            ).fetchnumpy()["y"]
            return np.asarray(arr, dtype=np.int64)

        # First-ever single-event outcome (AMI, Stroke, Custom TCO): no prior onset <= t0
        arr = con.sql(
            f"""
            WITH first_ever AS (
                SELECT person_id, MIN(true_onset_date) AS onset
                FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = {outcome_cid}
                GROUP BY person_id
            )
            SELECT CASE
                WHEN (p.true_death_date IS NULL
                      OR p.true_death_date > DATE '{t0.isoformat()}')
                 AND f.onset IS NOT NULL
                 AND f.onset > DATE '{t0.isoformat()}'
                 AND f.onset <= DATE '{cutoff.isoformat()}'
                 AND (p.true_death_date IS NULL OR f.onset <= p.true_death_date)
                THEN 1 ELSE 0 END AS y
            FROM _cal_coh c
            JOIN oracle.oracle_person p ON p.person_id = c.person_id
            LEFT JOIN first_ever f ON f.person_id = c.person_id
            ORDER BY c.row_idx
            """
        ).fetchnumpy()["y"]
        return np.asarray(arr, dtype=np.int64)
    finally:
        con.unregister("_cal_coh")


def _compute_iptw_window_irr(
    con: duckdb.DuckDBPyConnection,
    *,
    win_start_days: int,
    win_end_days: int,
    cal_end: date,
    extra_where: str = "",
) -> tuple[float, float, float, float, float, float]:
    """Compute IPTW-weighted and crude on-treatment GI bleed IRR in [win_start, win_end).

    Returns ``(iptw_irr, crude_irr, cel_events, ns_events, cel_py, ns_py)``.
    """
    where_clause = f"AND ({extra_where})" if extra_where else ""
    row = _one_row(
        con,
        f"""
        WITH nsaid_tx AS (
            SELECT
                t.person_id,
                CASE WHEN t.ingredient_concept_id = 1118084 THEN 1 ELSE 0 END AS is_cel,
                t.index_date,
                LEAST(
                    t.stop_date,
                    COALESCE(p.true_death_date, DATE '{cal_end.isoformat()}'),
                    DATE '{cal_end.isoformat()}'
                ) AS follow_end,
                1.0 / GREATEST(t.true_propensity, 1e-6) AS iptw,
                DATE_DIFF('day', p.true_birth_date, t.index_date) / 365.25 AS age_at_tx,
                CASE WHEN p.gender_concept_id = 8532 THEN 1 ELSE 0 END AS is_female
            FROM oracle.oracle_treatment t
            JOIN oracle.oracle_person p ON p.person_id = t.person_id
            WHERE t.pathway = 'oa_nsaid_gibleed'
              AND t.ingredient_concept_id IN (1118084, 1124300, 1115008, 1177480)
              AND (p.true_death_date IS NULL OR p.true_death_date > t.index_date)
        ),
        filtered AS (
            SELECT * FROM nsaid_tx
            WHERE 1 = 1 {where_clause}
        ),
        win_pt AS (
            SELECT
                person_id,
                is_cel,
                iptw,
                index_date,
                GREATEST(
                    0,
                    DATE_DIFF(
                        'day',
                        index_date + INTERVAL '{win_start_days} DAY',
                        LEAST(follow_end, index_date + INTERVAL '{win_end_days} DAY')
                    )
                ) / 365.25 AS py
            FROM filtered
        ),
        win_ev AS (
            SELECT
                f.person_id,
                COUNT(*) AS ev
            FROM filtered f
            JOIN oracle.oracle_disease_onset d
              ON d.person_id = f.person_id
             AND d.condition_concept_id = 192671
             AND d.true_onset_date >= f.index_date + INTERVAL '{win_start_days} DAY'
             AND d.true_onset_date < LEAST(
                 f.follow_end + INTERVAL '1 DAY',
                 f.index_date + INTERVAL '{win_end_days} DAY'
             )
            GROUP BY f.person_id
        ),
        joined AS (
            SELECT
                w.is_cel,
                w.iptw,
                w.py,
                COALESCE(e.ev, 0) AS ev
            FROM win_pt w
            LEFT JOIN win_ev e ON e.person_id = w.person_id
            WHERE w.py > 0.0
        )
        SELECT
            SUM(CASE WHEN is_cel = 1 THEN ev * iptw ELSE 0.0 END) AS w_ev_cel,
            SUM(CASE WHEN is_cel = 1 THEN py * iptw ELSE 0.0 END) AS w_py_cel,
            SUM(CASE WHEN is_cel = 0 THEN ev * iptw ELSE 0.0 END) AS w_ev_ns,
            SUM(CASE WHEN is_cel = 0 THEN py * iptw ELSE 0.0 END) AS w_py_ns,
            SUM(CASE WHEN is_cel = 1 THEN ev ELSE 0 END) AS raw_ev_cel,
            SUM(CASE WHEN is_cel = 0 THEN ev ELSE 0 END) AS raw_ev_ns,
            SUM(CASE WHEN is_cel = 1 THEN py ELSE 0.0 END) AS raw_py_cel,
            SUM(CASE WHEN is_cel = 0 THEN py ELSE 0.0 END) AS raw_py_ns
        FROM joined
        """,
    )
    w_ev_cel, w_py_cel, w_ev_ns, w_py_ns, raw_ev_cel, raw_ev_ns, raw_py_cel, raw_py_ns = (
        float(x)  # type: ignore[arg-type]
        for x in row
    )
    assert w_py_cel > 0.0 and w_py_ns > 0.0
    assert raw_ev_cel > 0.0 and raw_ev_ns > 0.0
    iptw_irr = (w_ev_cel / w_py_cel) / (w_ev_ns / w_py_ns)
    crude_irr = (raw_ev_cel / raw_py_cel) / (raw_ev_ns / raw_py_ns)
    return iptw_irr, crude_irr, raw_ev_cel, raw_ev_ns, raw_py_cel, raw_py_ns


# ---------------------------------------------------------------------------
# 1. Disabled-by-Default Zero Regression
# ---------------------------------------------------------------------------


def test_disabled_by_default_zero_regression(tmp_path: Path) -> None:
    pop = Population(n=1_000, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("gp")

    sim_default = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(),
        site=site,
        seed=42,
    )
    sim_explicit = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            nonlinear_hazards=NonlinearHazardConfig.disabled(),
            causal_scenario=CausalScenarioConfig.disabled(),
            custom_tcos=(),
        ),
        site=site,
        seed=42,
    )
    sim_fluent = Simulation(
        population=pop,
        clinical=(
            ClinicalModel.general_population()
            .with_nonlinear_hazards(NonlinearHazardConfig.disabled())
            .with_causal_scenario(CausalScenarioConfig.disabled())
        ),
        site=site,
        seed=42,
    )

    assert sim_default.fingerprint() == sim_explicit.fingerprint() == sim_fluent.fingerprint()
    assert (
        sim_default.bio_spec_sha256()
        == sim_explicit.bio_spec_sha256()
        == sim_fluent.bio_spec_sha256()
    )

    run_default = sim_default.generate(tmp_path / "default", oracle=True)
    run_explicit = sim_explicit.generate(tmp_path / "explicit", oracle=True)
    assert run_default.oracle is not None and run_explicit.oracle is not None
    assert run_default.fingerprint == run_explicit.fingerprint
    assert run_default.oracle.spec_sha256 == run_explicit.oracle.spec_sha256
    assert run_default.oracle.bio_spec_sha256() == run_explicit.oracle.bio_spec_sha256()

    for rel in (
        "cdm/condition_occurrence.parquet",
        "cdm/measurement.parquet",
        "cdm/drug_exposure.parquet",
        "oracle/oracle_disease_onset.parquet",
    ):
        t1 = pq.read_table(run_default.parquet_dir / rel)
        t2 = pq.read_table(run_explicit.parquet_dir / rel)
        assert t1.equals(t2), f"Disabled M4b configs regressed {rel}"


# ---------------------------------------------------------------------------
# 2. Adapted Left-Knot OU Smooth Relaxation, Site Invariance & Off-Knot Calibration
# ---------------------------------------------------------------------------


def test_adapted_ou_smooth_relaxation_and_site_invariance(tmp_path: Path) -> None:
    pop = Population(n=6_000, calendar=("2016-01-01", "2024-12-31"))
    clin = ClinicalModel.general_population(
        background_cloud_size=0,
        nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
    )
    site_gp = replace(SiteProfile.preset("gp"), lab_value_completeness=1.0)
    site_ehr = replace(SiteProfile.preset("ehr"), lab_value_completeness=1.0)

    run_gp = Simulation(population=pop, clinical=clin, site=site_gp, seed=2026).generate(
        tmp_path / "ou_gp", oracle=True
    )
    run_ehr = Simulation(population=pop, clinical=clin, site=site_ehr, seed=2026).generate(
        tmp_path / "ou_ehr", oracle=True
    )
    assert run_gp.oracle is not None and run_ehr.oracle is not None
    assert run_gp.oracle.bio_spec_sha256() == run_ehr.oracle.bio_spec_sha256()

    con = run_gp.to_duckdb(":memory:", materialize=False)
    try:
        # 2a. Smooth HbA1c (3004410) exponential relaxation (tau=90d) after incident T2DM onset
        # (Rather than jumping immediately to full plateau on day 0)
        a1c_stats = _one_row(
            con,
            """
            WITH inc_t2dm AS (
                SELECT person_id, MIN(true_onset_date) AS onset_date
                FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = 201826
                  AND true_onset_date > DATE '2016-01-01'
                GROUP BY person_id
            ),
            rel AS (
                SELECT
                    m.value_as_number AS val,
                    DATE_DIFF('day', t.onset_date, m.measurement_date) AS dt
                FROM measurement m
                JOIN inc_t2dm t ON t.person_id = m.person_id
                WHERE m.measurement_concept_id = 3004410
                  AND m.value_as_number IS NOT NULL
            )
            SELECT
                AVG(CASE WHEN dt BETWEEN -365 AND -1 THEN val END) AS pre_mean,
                COUNT(CASE WHEN dt BETWEEN -365 AND -1 THEN 1 END) AS pre_n,
                AVG(CASE WHEN dt BETWEEN 0 AND 30 THEN val END) AS early_mean,
                COUNT(CASE WHEN dt BETWEEN 0 AND 30 THEN 1 END) AS early_n,
                AVG(CASE WHEN dt BETWEEN 180 AND 730 THEN val END) AS plateau_mean,
                COUNT(CASE WHEN dt BETWEEN 180 AND 730 THEN 1 END) AS plateau_n
            FROM rel
            """,
        )
        pre_a1c, pre_n, early_a1c, early_n, plat_a1c, plat_n = a1c_stats
        assert int(pre_n) >= 60 and int(early_n) >= 25 and int(plat_n) >= 400  # type: ignore[arg-type]
        pre_a1c_f = float(pre_a1c)  # type: ignore[arg-type]
        early_a1c_f = float(early_a1c)  # type: ignore[arg-type]
        plat_a1c_f = float(plat_a1c)  # type: ignore[arg-type]
        # Smooth relaxation: early [0, 30]d rises gently above pre-T2DM and stays well below
        # the [180, 730]d plateau (tau=90d exponential response vs instant day-0 jump)
        assert early_a1c_f - pre_a1c_f < 0.60, (
            f"HbA1c jumped too sharply in [0, 30]d post-T2DM: "
            f"pre={pre_a1c_f:.3f}, early={early_a1c_f:.3f}, plateau={plat_a1c_f:.3f}"
        )
        assert plat_a1c_f - early_a1c_f > 0.50, (
            f"HbA1c did not relax smoothly upward from [0, 30]d to [180, 730]d: "
            f"pre={pre_a1c_f:.3f}, early={early_a1c_f:.3f}, plateau={plat_a1c_f:.3f}"
        )
        assert pre_a1c_f < early_a1c_f < plat_a1c_f

        # 2b. Smooth SBP (3004249) shift across incident HTN onset (tau=21d)
        sbp_stats = _one_row(
            con,
            """
            WITH inc_htn AS (
                SELECT person_id, MIN(true_onset_date) AS onset_date
                FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = 320128
                  AND true_onset_date > DATE '2016-01-01'
                GROUP BY person_id
            ),
            rel AS (
                SELECT
                    m.value_as_number AS val,
                    DATE_DIFF('day', h.onset_date, m.measurement_date) AS dt
                FROM measurement m
                JOIN inc_htn h ON h.person_id = m.person_id
                WHERE m.measurement_concept_id = 3004249
                  AND m.value_as_number IS NOT NULL
            )
            SELECT
                AVG(CASE WHEN dt BETWEEN -365 AND -1 THEN val END) AS pre_mean,
                COUNT(CASE WHEN dt BETWEEN -365 AND -1 THEN 1 END) AS pre_n,
                AVG(CASE WHEN dt BETWEEN 0 AND 21 THEN val END) AS early_mean,
                COUNT(CASE WHEN dt BETWEEN 0 AND 21 THEN 1 END) AS early_n,
                AVG(CASE WHEN dt BETWEEN 60 AND 365 THEN val END) AS plateau_mean,
                COUNT(CASE WHEN dt BETWEEN 60 AND 365 THEN 1 END) AS plateau_n
            FROM rel
            """,
        )
        pre_sbp, pre_sn, early_sbp, early_sn, plat_sbp, plat_sn = sbp_stats
        assert int(pre_sn) >= 400 and int(early_sn) >= 40 and int(plat_sn) >= 500  # type: ignore[arg-type]
        pre_sbp_f = float(pre_sbp)  # type: ignore[arg-type]
        early_sbp_f = float(early_sbp)  # type: ignore[arg-type]
        plat_sbp_f = float(plat_sbp)  # type: ignore[arg-type]
        # On [0, 21]d post-HTN, exp_relax(dt, tau=21) is still relaxing smoothly (vs instant +18
        # mmHg jump); by [60, 365]d, treated net shift approaches +6 mmHg (+18 HTN - 12 BP drug).
        assert early_sbp_f - pre_sbp_f < 6.5, (
            f"SBP jumped too sharply in [0, 21]d post-HTN: "
            f"pre={pre_sbp_f:.2f}, early={early_sbp_f:.2f}, plateau={plat_sbp_f:.2f}"
        )
        assert plat_sbp_f - pre_sbp_f > 4.0, (
            f"SBP failed to show expected physiological post-HTN shift: "
            f"pre={pre_sbp_f:.2f}, plateau={plat_sbp_f:.2f}"
        )
        assert pre_sbp_f < early_sbp_f < plat_sbp_f
    finally:
        con.close()

    # 2c. Also verify smooth SBP drop after antihypertensive initiation when recognition lags HTN
    clin_lag = ClinicalModel.general_population(
        background_cloud_size=0,
        chronic_recognition_lag_days=90.0,
        nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
    )
    run_lag = Simulation(
        population=Population(n=2_500, calendar=("2016-01-01", "2024-12-31")),
        clinical=clin_lag,
        site=site_gp,
        seed=2027,
    ).generate(tmp_path / "ou_htn_lag", oracle=True)
    con_lag = run_lag.to_duckdb(":memory:", materialize=False)
    try:
        tx_sbp = _one_row(
            con_lag,
            """
            WITH htn_tx AS (
                SELECT
                    h.person_id,
                    h.onset_date,
                    MIN(t.index_date) AS bp_start
                FROM (
                    SELECT person_id, MIN(true_onset_date) AS onset_date
                    FROM oracle.oracle_disease_onset
                    WHERE condition_concept_id = 320128
                      AND true_onset_date > DATE '2016-01-01'
                    GROUP BY person_id
                ) h
                JOIN oracle.oracle_treatment t
                  ON t.person_id = h.person_id
                 AND t.ingredient_concept_id IN (1308216, 1332418, 1367500)
                WHERE DATE_DIFF('day', h.onset_date, t.index_date) >= 60
                GROUP BY h.person_id, h.onset_date
            ),
            rel AS (
                SELECT
                    m.value_as_number AS val,
                    DATE_DIFF('day', x.onset_date, m.measurement_date) AS dt_htn,
                    DATE_DIFF('day', x.bp_start, m.measurement_date) AS dt_tx
                FROM measurement m
                JOIN htn_tx x ON x.person_id = m.person_id
                WHERE m.measurement_concept_id = 3004249
                  AND m.value_as_number IS NOT NULL
            )
            SELECT
                AVG(CASE WHEN dt_htn >= 45 AND dt_tx < 0 THEN val END) AS untreated_htn,
                COUNT(CASE WHEN dt_htn >= 45 AND dt_tx < 0 THEN 1 END) AS n_untreated,
                AVG(CASE WHEN dt_tx BETWEEN 60 AND 365 THEN val END) AS treated_htn,
                COUNT(CASE WHEN dt_tx BETWEEN 60 AND 365 THEN 1 END) AS n_treated
            FROM rel
            """,
        )
        untreated_sbp, n_untr, treated_sbp, n_tr = tx_sbp
        assert int(n_untr) >= 30 and int(n_tr) >= 100  # type: ignore[arg-type]
        # Antihypertensive therapy lowers SBP by ~12 mmHg once relaxed
        assert float(untreated_sbp) - float(treated_sbp) > 6.0, (  # type: ignore[arg-type]
            f"Expected antihypertensive SBP drop > 6 mmHg: "
            f"untreated={float(untreated_sbp):.2f}, treated={float(treated_sbp):.2f}"  # type: ignore[arg-type]
        )
    finally:
        con_lag.close()

    # 2d. Site invariance of underlying biological lab values on shared (person, concept, date)
    con_inv = duckdb.connect(":memory:")
    try:
        gp_m = _sql_path(run_gp.parquet_dir / "cdm" / "measurement.parquet")
        ehr_m = _sql_path(run_ehr.parquet_dir / "cdm" / "measurement.parquet")
        inv_res = _one_row(
            con_inv,
            f"""
            WITH gp_vals AS (
                SELECT DISTINCT person_id, measurement_concept_id, measurement_date,
                       value_as_number
                FROM read_parquet({gp_m})
                WHERE value_as_number IS NOT NULL
            ),
            ehr_vals AS (
                SELECT DISTINCT person_id, measurement_concept_id, measurement_date,
                       value_as_number
                FROM read_parquet({ehr_m})
                WHERE value_as_number IS NOT NULL
            )
            SELECT
                COUNT(*) AS n_shared,
                COUNT(DISTINCT g.measurement_concept_id) AS n_concepts,
                MAX(ABS(g.value_as_number - e.value_as_number)) AS max_abs_diff,
                SUM(CASE WHEN g.value_as_number <> e.value_as_number THEN 1 ELSE 0 END) AS n_diff
            FROM gp_vals g
            JOIN ehr_vals e
              ON e.person_id = g.person_id
             AND e.measurement_concept_id = g.measurement_concept_id
             AND e.measurement_date = g.measurement_date
            """,
        )
        n_shared, n_concepts, max_abs_diff, n_diff = inv_res
        assert int(n_shared) >= 5_000, f"Expected >= 5000 shared lab observations, got {n_shared}"  # type: ignore[arg-type]
        assert int(n_concepts) >= 5  # type: ignore[arg-type]
        assert int(n_diff) == 0 and float(max_abs_diff) == 0.0, (  # type: ignore[arg-type]
            f"Adapted OU biological labs violated site invariance: "
            f"n_diff={n_diff}, max_abs_diff={max_abs_diff}"
        )
    finally:
        con_inv.close()


def test_adapted_ou_off_knot_landmark_oracle_calibration(tmp_path: Path) -> None:
    n = 10_000
    cal_start = date(2016, 1, 1)
    landmark = date(2018, 5, 17)
    # Confirm landmark is strictly off the 30-day OU knot grid starting at cal_start - 365d
    grid_start = cal_start - timedelta(days=365)
    assert (landmark - grid_start).days % 30 != 0

    sim = Simulation(
        population=Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=0,
            nonlinear_hazards=NonlinearHazardConfig.default_coupled(),
        ),
        site=SiteProfile.preset("gp"),
        seed=4201,
    )
    run = sim.generate(tmp_path / "ou_landmark_10k", oracle=True)
    assert run.oracle is not None

    person_ids = np.arange(1, n + 1, dtype=np.int64)
    cohort = pa.table(
        {
            "person_id": pa.array(person_ids, type=pa.int64()),
            "cohort_start_date": pa.array([landmark] * n, type=pa.date32()),
        }
    )
    horizon_days = 730

    con = run.to_duckdb(":memory:", materialize=False)
    try:
        alive_mask = (
            con.execute(
                f"""
                SELECT CASE
                    WHEN true_death_date IS NULL OR true_death_date > DATE '{landmark.isoformat()}'
                    THEN 1 ELSE 0 END AS alive
                FROM oracle.oracle_person
                ORDER BY person_id
                """
            )
            .fetchnumpy()["alive"]
            .astype(bool)
        )
        assert int(alive_mask.sum()) > 9_000

        for outcome_name, cid in (("ami", 312327), ("stroke", 443454), ("death", None)):
            pred = run.oracle.predict_risk(cohort, outcome_name, horizon_days=float(horizon_days))
            p_star = pred["true_risk"].to_numpy()
            se_mc = pred["true_risk_se"].to_numpy()
            s_star = pred["true_survival"].to_numpy()
            d_star = pred["true_competing_death_risk"].to_numpy()

            assert np.all(np.isfinite(se_mc)) and np.all(se_mc >= 0.0)
            assert np.all(p_star[~alive_mask] == 0.0)
            if outcome_name != "death":
                assert np.allclose(
                    p_star[alive_mask] + s_star[alive_mask] + d_star[alive_mask],
                    1.0,
                    atol=1e-10,
                )

            y_obs = _realized_landmark_outcome(
                con,
                outcome_cid=cid,
                t0=landmark,
                horizon_days=horizon_days,
                person_ids=person_ids,
                recurrent=False,
            )
            _assert_eo_calibrated(
                p_star[alive_mask],
                y_obs[alive_mask],
                label=f"OU off-knot landmark {outcome_name}",
                z_limit=3.5,
                eo_bounds=(0.85, 1.15),
            )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 3. Nonlinear Lab-Coupled Hazard Coupling & DQD
# ---------------------------------------------------------------------------


def test_nonlinear_lab_hazard_coupling_and_dqd(tmp_path: Path) -> None:
    pop = Population(n=6_000, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("gp")
    nl_cfg = NonlinearHazardConfig(
        enabled=True,
        hba1c_hinge_coef=0.55,
        sbp_hinge_coef=0.25,
        egfr_hinge_coef=0.40,
        interaction_coef=0.15,
    )

    run_off = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            background_cloud_size=200,
            nonlinear_hazards=NonlinearHazardConfig.disabled(),
        ),
        site=site,
        seed=303,
    ).generate(tmp_path / "nl_off", oracle=True)

    run_on = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            background_cloud_size=200,
            nonlinear_hazards=nl_cfg,
        ),
        site=site,
        seed=303,
    ).generate(tmp_path / "nl_on", oracle=True)

    # 100% OHDSI DQD compliance on nonlinear lab-coupled CDM v5.4
    dqd_report = validate_parquet(run_on.parquet_dir, cdm_version="5.4")
    assert dqd_report.passed, f"DQD failed: {dqd_report.failed_checks()}"

    con = duckdb.connect(":memory:")
    try:
        d_off = _sql_path(run_off.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        d_on = _sql_path(run_on.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        p_on = _sql_path(run_on.parquet_dir / "oracle" / "oracle_person.parquet")
        m_on = _sql_path(run_on.parquet_dir / "cdm" / "measurement.parquet")

        # Overall AMI, Stroke, CKD, and Diabetic Nephropathy counts increase substantially when
        # nonlinear lab hazards are active (Cardiovascular uses HbA1c+SBP+eGFR+interaction;
        # RenalMicro uses HbA1c+SBP hinges).
        for name, cid, min_ratio in (
            ("AMI", 312327, 1.50),
            ("Stroke", 443454, 1.50),
            ("CKD", 46271022, 1.06),
            ("Diabetic nephropathy", 443731, 1.15),
        ):
            res = _one_row(
                con,
                f"""
                SELECT
                    (SELECT COUNT(*) FROM read_parquet({d_off})
                     WHERE condition_concept_id = {cid}) AS n_off,
                    (SELECT COUNT(*) FROM read_parquet({d_on})
                     WHERE condition_concept_id = {cid}) AS n_on
                """,
            )
            n_off, n_on = int(res[0]), int(res[1])  # type: ignore[arg-type]
            ratio = n_on / max(n_off, 1)
            assert ratio >= min_ratio, (
                f"{name} nonlinear hazard lift too weak: n_off={n_off}, n_on={n_on}, "
                f"ratio={ratio:.3f} < {min_ratio}"
            )

        # Diabetic CKD lift (where HbA1c hinge > 0 is concentrated) exceeds overall CKD lift
        dm_ckd = _one_row(
            con,
            f"""
            WITH t2dm AS (
                SELECT DISTINCT person_id FROM read_parquet({d_on})
                WHERE condition_concept_id = 201826
            )
            SELECT
                (SELECT COUNT(*) FROM read_parquet({d_off}) d
                 JOIN t2dm t ON t.person_id = d.person_id
                 WHERE d.condition_concept_id = 46271022) AS n_off,
                (SELECT COUNT(*) FROM read_parquet({d_on}) d
                 JOIN t2dm t ON t.person_id = d.person_id
                 WHERE d.condition_concept_id = 46271022) AS n_on
            """,
        )
        # Pre-grid OU look-ahead clamping (OU_PRE_HISTORY_DAYS = 1_825) removed ~0.6%
        # artificial pre-study inflation on diabetic CKD (~1.13 -> ~1.124).
        dm_ckd_ratio = int(dm_ckd[1]) / max(int(dm_ckd[0]), 1)  # type: ignore[arg-type]
        assert dm_ckd_ratio >= 1.11, (
            f"Diabetic CKD lift too weak: n_off={dm_ckd[0]}, n_on={dm_ckd[1]}, "
            f"ratio={dm_ckd_ratio:.3f}"
        )

        # Verify nonlinear hinge concentration: lift is dramatically larger in patients with
        # elevated HbA1c/SBP (above hinge thresholds 6.5% / 130 mmHg) vs normal labs
        sub = con.execute(
            f"""
            WITH person_labs AS (
                SELECT
                    person_id,
                    AVG(CASE WHEN measurement_concept_id = 3004410 THEN value_as_number END)
                        AS mean_a1c,
                    AVG(CASE WHEN measurement_concept_id = 3004249 THEN value_as_number END)
                        AS mean_sbp
                FROM read_parquet({m_on})
                WHERE value_as_number IS NOT NULL
                GROUP BY person_id
            ),
            strata AS (
                SELECT
                    p.person_id,
                    CASE
                        WHEN l.mean_a1c >= 6.8 AND l.mean_sbp >= 135.0 THEN 'elevated'
                        WHEN l.mean_a1c <= 5.8 AND l.mean_sbp <= 125.0 THEN 'normal'
                        ELSE 'mid'
                    END AS grp
                FROM read_parquet({p_on}) p
                JOIN person_labs l ON l.person_id = p.person_id
            ),
            ev_off AS (
                SELECT DISTINCT person_id, condition_concept_id
                FROM read_parquet({d_off})
                WHERE condition_concept_id IN (312327, 443454, 46271022)
            ),
            ev_on AS (
                SELECT DISTINCT person_id, condition_concept_id
                FROM read_parquet({d_on})
                WHERE condition_concept_id IN (312327, 443454, 46271022)
            )
            SELECT
                s.grp,
                COUNT(DISTINCT s.person_id) AS n_pat,
                COUNT(DISTINCT eo.person_id || ':' || eo.condition_concept_id) AS n_off,
                COUNT(DISTINCT en.person_id || ':' || en.condition_concept_id) AS n_on
            FROM strata s
            LEFT JOIN ev_off eo ON eo.person_id = s.person_id
            LEFT JOIN ev_on en ON en.person_id = s.person_id
            WHERE s.grp IN ('elevated', 'normal')
            GROUP BY s.grp
            """
        ).fetchall()
        by_grp = {str(r[0]): (int(r[1]), int(r[2]), int(r[3])) for r in sub}
        assert "elevated" in by_grp and "normal" in by_grp
        n_pat_hi, hi_off, hi_on = by_grp["elevated"]
        n_pat_lo, lo_off, lo_on = by_grp["normal"]
        assert n_pat_hi >= 300 and n_pat_lo >= 500
        ratio_hi = hi_on / max(hi_off, 1)
        ratio_lo = lo_on / max(lo_off, 1)
        assert ratio_hi > 1.50, f"Elevated HbA1c/SBP lift too weak: {ratio_hi:.3f}"
        assert ratio_hi > ratio_lo * 1.15, (
            f"Expected stronger lift in elevated HbA1c/SBP ({ratio_hi:.3f}) "
            f"vs normal labs ({ratio_lo:.3f})"
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 4. Non-PH & HTE Causal Scenarios (OA/NSAID/GI Bleed and AFib/Stroke)
# ---------------------------------------------------------------------------


def test_causal_non_ph_oa_nsaid_gibleed_empirical_and_oracle(tmp_path: Path) -> None:
    early_lhr = -1.2
    late_lhr = 0.35
    cp_days = 90
    cal_end = date(2024, 12, 31)

    sim = Simulation(
        population=Population(n=20_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=(
            ClinicalModel.general_population(
                unmeasured_confounding=0.0,
                background_cloud_size=0,
                baseline_hazard_multiplier=4.0,
                causal_scenario=CausalScenarioConfig(
                    enabled=True,
                    pathway="oa_nsaid_gibleed",
                    early_log_hr=early_lhr,
                    late_log_hr=late_lhr,
                    changepoint_days=cp_days,
                ),
            ).with_override("oa_nsaid_gibleed", prevalence_multiplier=3.5)
        ),
        site=SiteProfile.preset("gp"),
        seed=404,
    )
    run = sim.generate(tmp_path / "non_ph_gi", oracle=True)
    assert run.oracle is not None

    # Constant true_hr MUST fail loudly under non-PH
    with pytest.raises(SpecificationError, match="non-proportional hazards"):
        run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")

    con = run.to_duckdb(":memory:", materialize=False)
    try:
        # 4a. Empirical early (0, 90) vs late [90, 365] on-treatment IRRs
        early_iptw, early_crude, ev_c_e, ev_n_e, _, _ = _compute_iptw_window_irr(
            con, win_start_days=0, win_end_days=cp_days, cal_end=cal_end
        )
        late_iptw, late_crude, ev_c_l, ev_n_l, _, _ = _compute_iptw_window_irr(
            con, win_start_days=cp_days, win_end_days=365, cal_end=cal_end
        )
        assert ev_c_e >= 15 and ev_n_e >= 40
        assert ev_c_l >= 100 and ev_n_l >= 70
        assert early_iptw < 0.50 and early_crude < 0.60, (
            f"Expected protective early IRR: iptw={early_iptw:.3f}, crude={early_crude:.3f}"
        )
        assert late_iptw > 1.05 and late_crude > 0.95, (
            f"Expected elevated late IRR: iptw={late_iptw:.3f}, crude={late_crude:.3f}"
        )
        assert late_iptw > early_iptw * 2.5, (
            f"Insufficient early-to-late non-PH reversal: "
            f"early_iptw={early_iptw:.3f}, late_iptw={late_iptw:.3f}"
        )

        # 4b. New-user cohort for Oracle conditional_hr, marginal_effect, and predict_risk
        nu = con.sql(
            """
            SELECT
                t.person_id,
                t.index_date AS cohort_start_date,
                CASE WHEN EXISTS (
                    SELECT 1 FROM oracle.oracle_disease_onset d
                    WHERE d.person_id = t.person_id
                      AND d.condition_concept_id = 192671
                      AND d.true_onset_date > t.index_date
                      AND d.true_onset_date <= t.index_date + INTERVAL '365 DAY'
                      AND (p.true_death_date IS NULL
                           OR d.true_onset_date <= p.true_death_date)
                ) THEN 1 ELSE 0 END AS y_gi_365
            FROM oracle.oracle_treatment t
            JOIN oracle.oracle_person p ON p.person_id = t.person_id
            WHERE t.pathway = 'oa_nsaid_gibleed'
              AND t.ingredient_concept_id IN (1118084, 1124300, 1115008, 1177480)
              AND (p.true_death_date IS NULL OR p.true_death_date > t.index_date)
              AND t.index_date <= DATE '2023-12-31'
            ORDER BY t.person_id
            """
        ).to_arrow_table()
        assert nu.num_rows >= 3_000
        nu_coh = pa.table(
            {
                "person_id": nu["person_id"],
                "cohort_start_date": nu["cohort_start_date"],
            }
        )

        # Exact piecewise conditional_hr before and after changepoint
        chr_early = run.oracle.conditional_hr(
            nu_coh.slice(0, 200), "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=30.0
        )
        chr_late = run.oracle.conditional_hr(
            nu_coh.slice(0, 200), "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=180.0
        )
        assert np.allclose(chr_early["conditional_hr"].to_numpy(), math.exp(early_lhr), rtol=1e-12)
        assert np.allclose(chr_late["conditional_hr"].to_numpy(), math.exp(late_lhr), rtol=1e-12)

        # Marginal effect lies strictly between early and late structural HRs
        me = run.oracle.marginal_effect(
            nu_coh.slice(0, 500),
            "gi_bleed",
            "celecoxib",
            "non_selective_nsaid",
            horizon_days=365.0,
        )
        assert isinstance(me, MarginalEffectReport)
        assert math.exp(early_lhr) < me.pseudo_true_marginal_cox_hr < math.exp(late_lhr)

        # Exact Oracle predict_risk calibration at horizon_days=365
        pred = run.oracle.predict_risk(nu_coh, "gi_bleed", horizon_days=365.0)
        p_star = pred["true_risk"].to_numpy()
        y_obs = nu["y_gi_365"].to_numpy().astype(np.int64)
        _assert_eo_calibrated(
            p_star,
            y_obs,
            label="Non-PH OA/NSAID GI bleed (365d)",
            z_limit=3.5,
            eo_bounds=(0.85, 1.15),
        )
    finally:
        con.close()


def test_causal_hte_oa_nsaid_gibleed_empirical_and_oracle(tmp_path: Path) -> None:
    hte_age = 0.50
    hte_female = -0.60
    base_cel_lhr = -0.35
    cal_end = date(2024, 12, 31)

    sim = Simulation(
        population=Population(n=20_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=(
            ClinicalModel.general_population(
                unmeasured_confounding=0.0,
                background_cloud_size=0,
                baseline_hazard_multiplier=4.0,
                causal_scenario=CausalScenarioConfig(
                    enabled=True,
                    pathway="oa_nsaid_gibleed",
                    hte_age_slope=hte_age,
                    hte_female_shift=hte_female,
                ),
            ).with_override("oa_nsaid_gibleed", prevalence_multiplier=3.5)
        ),
        site=SiteProfile.preset("gp"),
        seed=505,
    )
    run = sim.generate(tmp_path / "hte_gi", oracle=True)
    assert run.oracle is not None

    with pytest.raises(SpecificationError, match="heterogeneous treatment effects"):
        run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")

    con = run.to_duckdb(":memory:", materialize=False)
    try:
        # 4c. Empirical subgroup IPTW IRRs: older > younger and female < male
        irr_old, _, ev_c_old, ev_n_old, _, _ = _compute_iptw_window_irr(
            con,
            win_start_days=0,
            win_end_days=730,
            cal_end=cal_end,
            extra_where="age_at_tx >= 65.0",
        )
        irr_young, _, ev_c_yng, ev_n_yng, _, _ = _compute_iptw_window_irr(
            con,
            win_start_days=0,
            win_end_days=730,
            cal_end=cal_end,
            extra_where="age_at_tx < 65.0",
        )
        irr_fem, _, ev_c_f, ev_n_f, _, _ = _compute_iptw_window_irr(
            con,
            win_start_days=0,
            win_end_days=730,
            cal_end=cal_end,
            extra_where="is_female = 1",
        )
        irr_male, _, ev_c_m, ev_n_m, _, _ = _compute_iptw_window_irr(
            con,
            win_start_days=0,
            win_end_days=730,
            cal_end=cal_end,
            extra_where="is_female = 0",
        )
        assert min(ev_c_old, ev_n_old, ev_c_yng, ev_n_yng, ev_c_f, ev_n_f, ev_c_m, ev_n_m) >= 40
        assert irr_old > irr_young * 1.65, (
            f"Expected higher Celecoxib IRR in older (>=65) vs younger (<65): "
            f"old={irr_old:.3f}, young={irr_young:.3f}"
        )
        assert irr_male > irr_fem * 1.25, (
            f"Expected lower (more protective) Celecoxib IRR in females vs males: "
            f"female={irr_fem:.3f}, male={irr_male:.3f}"
        )

        # 4d. Exact analytical match of Oracle conditional_hr across age & sex
        nu = con.sql(
            """
            SELECT
                t.person_id,
                t.index_date AS cohort_start_date,
                GREATEST(DATE_DIFF('day', p.true_birth_date, t.index_date) / 365.25, 18.0)
                    AS age_at_tx,
                CASE WHEN p.gender_concept_id = 8532 THEN 1 ELSE 0 END AS is_female,
                CASE WHEN EXISTS (
                    SELECT 1 FROM oracle.oracle_disease_onset d
                    WHERE d.person_id = t.person_id
                      AND d.condition_concept_id = 192671
                      AND d.true_onset_date > t.index_date
                      AND d.true_onset_date <= t.index_date + INTERVAL '365 DAY'
                      AND (p.true_death_date IS NULL
                           OR d.true_onset_date <= p.true_death_date)
                ) THEN 1 ELSE 0 END AS y_gi_365
            FROM oracle.oracle_treatment t
            JOIN oracle.oracle_person p ON p.person_id = t.person_id
            WHERE t.pathway = 'oa_nsaid_gibleed'
              AND t.ingredient_concept_id IN (1118084, 1124300, 1115008, 1177480)
              AND (p.true_death_date IS NULL OR p.true_death_date > t.index_date)
              AND t.index_date <= DATE '2023-12-31'
            ORDER BY t.person_id
            """
        ).to_arrow_table()
        nu_coh = pa.table(
            {
                "person_id": nu["person_id"],
                "cohort_start_date": nu["cohort_start_date"],
            }
        )
        chr_tbl = run.oracle.conditional_hr(
            nu_coh, "gi_bleed", "celecoxib", "non_selective_nsaid", at_days=30.0
        )
        ages = nu["age_at_tx"].to_numpy()
        females = nu["is_female"].to_numpy().astype(bool)
        expected_lhr = (
            base_cel_lhr + hte_age * ((ages - 65.0) / 10.0) + np.where(females, hte_female, 0.0)
        )
        got_hr = chr_tbl["conditional_hr"].to_numpy()
        assert np.allclose(got_hr, np.exp(expected_lhr), rtol=1e-11)

        # Subgroup Oracle conditional_hr ordering matches empirical HTE direction
        assert float(got_hr[ages >= 70.0].mean()) > float(got_hr[ages < 60.0].mean()) * 2.0
        assert float(got_hr[~females].mean()) > float(got_hr[females].mean()) * 1.5

        # Oracle predict_risk calibration under HTE
        pred = run.oracle.predict_risk(nu_coh, "gi_bleed", horizon_days=365.0)
        _assert_eo_calibrated(
            pred["true_risk"].to_numpy(),
            nu["y_gi_365"].to_numpy().astype(np.int64),
            label="HTE OA/NSAID GI bleed (365d)",
            z_limit=3.5,
            eo_bounds=(0.85, 1.15),
        )
    finally:
        con.close()


def test_causal_non_ph_afib_stroke_dqd_and_calibration(tmp_path: Path) -> None:
    n = 8_000
    early_lhr = -0.9
    late_lhr = 0.2
    cp_days = 120

    sim = Simulation(
        population=Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=ClinicalModel.general_population(
            background_cloud_size=200,
            causal_scenario=CausalScenarioConfig(
                enabled=True,
                pathway="afib_stroke",
                early_log_hr=early_lhr,
                late_log_hr=late_lhr,
                changepoint_days=cp_days,
            ),
        ),
        site=SiteProfile.preset("gp"),
        seed=606,
    )
    run = sim.generate(tmp_path / "non_ph_afib", oracle=True)
    assert run.oracle is not None

    dqd_report = validate_parquet(run.parquet_dir, cdm_version="5.4")
    assert dqd_report.passed, f"AFib non-PH DQD failed: {dqd_report.failed_checks()}"

    with pytest.raises(SpecificationError, match="non-proportional hazards"):
        run.oracle.true_hr("stroke", "doac", "warfarin")

    person_ids = np.arange(1, n + 1, dtype=np.int64)
    t0 = date(2016, 1, 1)
    cohort = pa.table(
        {
            "person_id": pa.array(person_ids, type=pa.int64()),
            "cohort_start_date": pa.array([t0] * n, type=pa.date32()),
        }
    )

    chr_early = run.oracle.conditional_hr(
        cohort.slice(0, 100), "stroke", "doac", "warfarin", at_days=60.0
    )
    chr_late = run.oracle.conditional_hr(
        cohort.slice(0, 100), "stroke", "doac", "warfarin", at_days=180.0
    )
    assert np.allclose(chr_early["conditional_hr"].to_numpy(), math.exp(early_lhr), rtol=1e-12)
    assert np.allclose(chr_late["conditional_hr"].to_numpy(), math.exp(late_lhr), rtol=1e-12)

    con = run.to_duckdb(":memory:", materialize=False)
    try:
        # Baseline 3-year stroke Oracle calibration across the full population
        horizon = 1095
        pred = run.oracle.predict_risk(cohort, "stroke", horizon_days=float(horizon))
        y_stroke = _realized_landmark_outcome(
            con,
            outcome_cid=443454,
            t0=t0,
            horizon_days=horizon,
            person_ids=person_ids,
            recurrent=False,
        )
        _assert_eo_calibrated(
            pred["true_risk"].to_numpy(),
            y_stroke,
            label="Non-PH AFib/Stroke full pop (1095d)",
            z_limit=3.5,
            eo_bounds=(0.85, 1.15),
        )

        # Also calibrate specifically on AFib anticoagulant initiators where DOAC non-PH is active
        afib_nu = con.sql(
            """
            WITH first_ac AS (
                SELECT person_id, MIN(index_date) AS cohort_start_date
                FROM oracle.oracle_treatment
                WHERE pathway = 'afib_stroke'
                  AND ingredient_concept_id IN (43013024, 40241331, 1310149)
                GROUP BY person_id
            ),
            first_st AS (
                SELECT person_id, MIN(true_onset_date) AS stroke_date
                FROM oracle.oracle_disease_onset
                WHERE condition_concept_id = 443454
                GROUP BY person_id
            )
            SELECT
                a.person_id,
                a.cohort_start_date,
                CASE
                    WHEN (p.true_death_date IS NULL OR p.true_death_date > a.cohort_start_date)
                     AND s.stroke_date IS NOT NULL
                     AND s.stroke_date > a.cohort_start_date
                     AND s.stroke_date <= a.cohort_start_date + INTERVAL '730 DAY'
                     AND (p.true_death_date IS NULL OR s.stroke_date <= p.true_death_date)
                    THEN 1 ELSE 0
                END AS y_stroke_730
            FROM first_ac a
            JOIN oracle.oracle_person p ON p.person_id = a.person_id
            LEFT JOIN first_st s ON s.person_id = a.person_id
            WHERE (p.true_death_date IS NULL OR p.true_death_date > a.cohort_start_date)
              AND (s.stroke_date IS NULL OR s.stroke_date > a.cohort_start_date)
              AND a.cohort_start_date <= DATE '2022-12-31'
            ORDER BY a.person_id
            """
        ).to_arrow_table()
        assert afib_nu.num_rows >= 300
        afib_coh = pa.table(
            {
                "person_id": afib_nu["person_id"],
                "cohort_start_date": afib_nu["cohort_start_date"],
            }
        )
        pred_afib = run.oracle.predict_risk(afib_coh, "stroke", horizon_days=730.0)
        _assert_eo_calibrated(
            pred_afib["true_risk"].to_numpy(),
            afib_nu["y_stroke_730"].to_numpy().astype(np.int64),
            label="Non-PH AFib anticoag initiators (730d)",
            z_limit=3.5,
            eo_bounds=(0.75, 1.25),
        )
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 5. Declarative CustomTcoPathway Positive Controls, Isolation, DQD & Roundtrip
# ---------------------------------------------------------------------------


def test_custom_tco_positive_controls_isolation_dqd_and_config_roundtrip(
    tmp_path: Path,
) -> None:
    # Four simultaneous positive controls with distinct Tier-0 RxNorm drug/ingredient pairs
    # (disjoint from BP/DM/statin/NSAID/anticoag/PPI pathways) and 4 disjoint Tier-0 SNOMED
    # standard outcomes never emitted by built-in pathways.
    pc_specs = (
        (
            "pc_hr_125",
            1.25,
            1_551_170,  # prednisone 20 MG
            1_551_099,  # prednisone
            19_073_187,  # amoxicillin 500 MG
            1_713_332,  # amoxicillin
            4_245_975,  # hepatic failure (Tier-0 standard SNOMED)
        ),
        (
            "pc_hr_150",
            1.50,
            19_073_777,  # azithromycin 250 MG
            1_734_104,  # azithromycin
            19_020_053,  # acetaminophen 500 MG
            1_125_315,  # acetaminophen
            439_727,  # HIV infection (Tier-0 standard SNOMED)
        ),
        (
            "pc_hr_200",
            2.00,
            40_175_210,  # levothyroxine 0.05 MG
            1_501_700,  # levothyroxine
            19_077_548,  # gabapentin 300 MG
            797_399,  # gabapentin
            374_022,  # hemiplegia (Tier-0 standard SNOMED)
        ),
        (
            "pc_hr_400",
            4.00,
            40_223_778,  # donepezil 5 MG
            715_997,  # donepezil
            19_080_217,  # pantoprazole 40 MG
            948_078,  # pantoprazole
            434_056,  # cerebrovascular sequela (Tier-0 standard SNOMED)
        ),
    )

    custom_tcos = tuple(
        CustomTcoPathway.positive_control(
            name,
            true_hr=hr,
            target_drug_concept_id=t_drug,
            target_ingredient_concept_id=t_ing,
            comparator_drug_concept_id=c_drug,
            comparator_ingredient_concept_id=c_ing,
            outcome_concept_id=out_cid,
            initiation_annual_rate=0.25,
            baseline_outcome_annual_rate=0.045,
            treatment_stop_annual_rate=0.25,
        )
        for name, hr, t_drug, t_ing, c_drug, c_ing, out_cid in pc_specs
    )

    n = 10_000
    pop = Population(n=n, calendar=("2016-01-01", "2024-12-31"))
    site = SiteProfile.preset("gp")

    sim_base = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(background_cloud_size=200),
        site=site,
        seed=707,
    )
    sim_tco = Simulation(
        population=pop,
        clinical=ClinicalModel.general_population(
            background_cloud_size=200,
            custom_tcos=custom_tcos,
        ),
        site=site,
        seed=707,
    )

    run_base = sim_base.generate(tmp_path / "tco_base", oracle=True)
    run_tco = sim_tco.generate(tmp_path / "tco_4pc", oracle=True)
    assert run_base.oracle is not None and run_tco.oracle is not None

    # 5a. 100% OHDSI DQD compliance with all 4 custom positive controls active
    dqd_report = validate_parquet(run_tco.parquet_dir, cdm_version="5.4")
    assert dqd_report.passed, f"Custom TCO DQD failed: {dqd_report.failed_checks()}"

    # 5b. Substream isolation: built-in GI bleed, AMI, Stroke (and all non-custom_tco rows)
    #     in oracle_disease_onset.parquet are bit-for-bit identical!
    con_iso = duckdb.connect(":memory:")
    try:
        base_d = _sql_path(run_base.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        tco_d = _sql_path(run_tco.parquet_dir / "oracle" / "oracle_disease_onset.parquet")
        for label, filt in (
            (
                "primary outcomes (GI bleed, AMI, Stroke)",
                "condition_concept_id IN (192671, 312327, 443454)",
            ),
            ("all non-custom_tco rows", "pathway NOT LIKE 'custom_tco%'"),
        ):
            t_base = con_iso.sql(
                f"SELECT * FROM read_parquet({base_d}) WHERE {filt} "
                f"ORDER BY person_id, condition_concept_id, true_onset_date, pathway"
            ).to_arrow_table()
            t_tco = con_iso.sql(
                f"SELECT * FROM read_parquet({tco_d}) WHERE {filt} "
                f"ORDER BY person_id, condition_concept_id, true_onset_date, pathway"
            ).to_arrow_table()
            assert t_base.num_rows > 0
            assert t_base.equals(t_tco), f"Custom TCO violated substream isolation on {label}"
    finally:
        con_iso.close()

    # 5c. Exact Oracle true_hr (named arms AND ingredient concept IDs), empirical active-exposure
    #     IRRs, and exact predict_risk E/O calibration across all 4 positive controls
    person_ids = np.arange(1, n + 1, dtype=np.int64)
    t0 = date(2016, 1, 1)
    cal_end = date(2024, 12, 31)
    cohort = pa.table(
        {
            "person_id": pa.array(person_ids, type=pa.int64()),
            "cohort_start_date": pa.array([t0] * n, type=pa.date32()),
        }
    )

    empirical_irrs: list[float] = []
    con = run_tco.to_duckdb(":memory:", materialize=False)
    try:
        for name, true_hr, _t_drug, t_ing, _c_drug, c_ing, out_cid in pc_specs:
            outcome_key = f"custom_tco:{name}"

            # Exact structural true_hr via named arms, ingredient concept IDs, and outcome CID
            hr_named = run_tco.oracle.true_hr(outcome_key, "target", "comparator")
            hr_ings = run_tco.oracle.true_hr(outcome_key, str(t_ing), str(c_ing))
            hr_cid = run_tco.oracle.true_hr(out_cid, str(t_ing), str(c_ing))
            assert abs(hr_named - true_hr) < 1e-12
            assert abs(hr_ings - true_hr) < 1e-12
            assert abs(hr_cid - true_hr) < 1e-12

            # Empirical active-exposure IRR strictly from Layer-1 custom_tco treatments
            irr_row = _one_row(
                con,
                f"""
                WITH tx AS (
                    SELECT
                        t.person_id,
                        CASE WHEN t.ingredient_concept_id = {t_ing} THEN 1 ELSE 0 END AS is_target,
                        t.index_date,
                        LEAST(
                            t.stop_date,
                            COALESCE(p.true_death_date, DATE '{cal_end.isoformat()}'),
                            DATE '{cal_end.isoformat()}'
                        ) AS tx_end
                    FROM oracle.oracle_treatment t
                    JOIN oracle.oracle_person p ON p.person_id = t.person_id
                    WHERE t.pathway = 'custom_tco:{name}'
                      AND t.ingredient_concept_id IN ({t_ing}, {c_ing})
                      AND (p.true_death_date IS NULL OR p.true_death_date > t.index_date)
                ),
                ev AS (
                    SELECT person_id, MIN(true_onset_date) AS onset_date
                    FROM oracle.oracle_disease_onset
                    WHERE pathway = 'custom_tco:{name}'
                      AND condition_concept_id = {out_cid}
                    GROUP BY person_id
                ),
                at_risk AS (
                    SELECT
                        tx.is_target,
                        CASE
                            WHEN ev.onset_date IS NOT NULL
                             AND ev.onset_date >= tx.index_date
                             AND ev.onset_date <= tx.tx_end
                            THEN 1 ELSE 0
                        END AS had_event,
                        GREATEST(
                            0,
                            DATE_DIFF(
                                'day',
                                tx.index_date,
                                CASE
                                    WHEN ev.onset_date IS NOT NULL
                                     AND ev.onset_date >= tx.index_date
                                     AND ev.onset_date <= tx.tx_end
                                    THEN ev.onset_date
                                    ELSE tx.tx_end
                                END
                            )
                        ) / 365.25 AS py
                    FROM tx
                    LEFT JOIN ev ON ev.person_id = tx.person_id
                    WHERE ev.onset_date IS NULL OR ev.onset_date >= tx.index_date
                )
                SELECT
                    SUM(CASE WHEN is_target = 1 THEN had_event ELSE 0 END) AS ev_t,
                    SUM(CASE WHEN is_target = 1 THEN py ELSE 0.0 END) AS py_t,
                    SUM(CASE WHEN is_target = 0 THEN had_event ELSE 0 END) AS ev_c,
                    SUM(CASE WHEN is_target = 0 THEN py ELSE 0.0 END) AS py_c
                FROM at_risk
                """,
            )
            ev_t, py_t, ev_c, py_c = (float(x) for x in irr_row)  # type: ignore[arg-type]
            assert ev_t >= 400 and ev_c >= 350 and py_t > 0.0 and py_c > 0.0
            emp_irr = (ev_t / py_t) / (ev_c / py_c)
            se_log_irr = math.sqrt(1.0 / ev_t + 1.0 / ev_c)
            z_irr = (math.log(emp_irr) - math.log(true_hr)) / se_log_irr
            assert abs(z_irr) <= 3.5, (
                f"{name} empirical IRR drift: emp={emp_irr:.3f}, true={true_hr:.2f}, z={z_irr:.2f}"
            )
            empirical_irrs.append(emp_irr)

            # Exact Oracle predict_risk E/O calibration (horizon = 730d)
            pred = run_tco.oracle.predict_risk(cohort, outcome_key, horizon_days=730.0)
            y_out = _realized_landmark_outcome(
                con,
                outcome_cid=out_cid,
                t0=t0,
                horizon_days=730,
                person_ids=person_ids,
                recurrent=False,
            )
            _assert_eo_calibrated(
                pred["true_risk"].to_numpy(),
                y_out,
                label=f"Custom TCO {name} (730d)",
                z_limit=3.5,
                eo_bounds=(0.88, 1.12),
            )

        # Strictly monotonic empirical IRRs across HR = 1.25 < 1.50 < 2.00 < 4.00
        assert empirical_irrs[0] < empirical_irrs[1] < empirical_irrs[2] < empirical_irrs[3], (
            f"Positive control empirical IRRs not strictly monotonic: {empirical_irrs}"
        )

        # Quick counterfactual & marginal_effect sanity check on HR=2.0 positive control
        cf = run_tco.oracle.counterfactuals(
            cohort.slice(0, 300), "custom_tco:pc_hr_200", "target", "comparator", horizon_days=365.0
        )
        assert np.allclose(cf["true_hr"].to_numpy(), 2.0, rtol=1e-12)
        assert float(cf["cate"].to_numpy().mean()) > 0.02
        me = run_tco.oracle.marginal_effect(
            cohort.slice(0, 300), "custom_tco:pc_hr_200", "target", "comparator", horizon_days=365.0
        )
        assert isinstance(me, MarginalEffectReport)
        assert 1.80 <= me.pseudo_true_marginal_cox_hr <= 2.20
    finally:
        con.close()

    # 5d. JSON & TOML config round-trip preserves NonlinearHazardConfig, CausalScenarioConfig,
    #     and CustomTcoPathway (both PH and non-PH/HTE) with identical spec_sha256!
    tco_non_ph = CustomTcoPathway(
        name="pc_non_ph_hte",
        target_drug_concept_id=1_551_170,
        target_ingredient_concept_id=1_551_099,
        comparator_drug_concept_id=19_073_187,
        comparator_ingredient_concept_id=1_713_332,
        outcome_concept_id=4_245_975,
        true_log_hr=0.5,
        early_log_hr=-0.4,
        late_log_hr=0.7,
        changepoint_days=120,
        hte_age_slope=0.25,
        hte_female_shift=-0.35,
    )
    sim_rich = Simulation(
        population=Population(n=500, calendar=("2016-01-01", "2024-12-31")),
        clinical=(
            ClinicalModel.general_population()
            .with_nonlinear_hazards(
                NonlinearHazardConfig(
                    enabled=True,
                    hba1c_hinge_coef=0.42,
                    sbp_hinge_coef=0.19,
                    egfr_hinge_coef=0.31,
                    interaction_coef=0.11,
                )
            )
            .with_causal_scenario(
                CausalScenarioConfig(
                    enabled=True,
                    pathway="oa_nsaid_gibleed",
                    early_log_hr=-1.1,
                    late_log_hr=0.3,
                    changepoint_days=90,
                    hte_age_slope=0.4,
                    hte_female_shift=-0.5,
                    hte_u1_slope=0.15,
                    hte_ulcer_shift=0.25,
                )
            )
            .with_custom_tco(custom_tcos[1])
            .with_custom_tco(tco_non_ph)
        ),
        site=SiteProfile.preset("ehr"),
        seed=909,
    )

    json_cfg = sim_rich.to_config(tmp_path / "m4b_config.json")
    toml_cfg = sim_rich.to_config(tmp_path / "m4b_config.toml")
    sim_from_json = Simulation.from_config(json_cfg)
    sim_from_toml = Simulation.from_config(toml_cfg)

    assert sim_from_json == sim_rich
    assert sim_from_toml == sim_rich
    assert sim_from_json.fingerprint() == sim_rich.fingerprint()
    assert sim_from_toml.fingerprint() == sim_rich.fingerprint()
    assert sim_from_json.bio_spec_sha256() == sim_rich.bio_spec_sha256()
    assert sim_from_toml.bio_spec_sha256() == sim_rich.bio_spec_sha256()
