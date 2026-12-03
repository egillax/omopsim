"""Patient-Level Prediction (PLP) benchmark suite with exact Oracle regret.

Evaluates split-sample (50/50) IPCW L2-regularized logistic regression (linear baseline)
and IPCW second-order histogram GBDT (nonlinear tree-booster baseline) trained strictly
on observed EHR OMOP CDM baseline covariates and observed 2-year outcomes against the
exact Rao-Blackwellized Layer-1 Oracle risk ceiling/floor
(``OracleHandle.predict_risk(..., horizon_days=730)``) for 2-year AMI and Stroke risk
under adapted-OU nonlinear biomarker-coupled hazards.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from datetime import date, timedelta
from typing import Any

import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

import omopsim as osim
from benchmarks._common import (
    PINNED_DGP_VERSION,
    SeedMetric,
    SuiteSummary,
    auroc,
    brier,
    calibration_intercept_slope,
    eo_ratio,
    fit_gbdt_logistic,
    fit_ridge_logistic,
    normalize_seeds,
    summarize_seed_metrics,
)

_CALENDAR: tuple[str, str] = ("2016-01-01", "2024-12-31")
_OUTCOMES: tuple[tuple[str, int], ...] = (
    ("ami", 312_327),
    ("stroke", 443_454),
)

__all__ = ["run_plp_bench"]


def _ipcw_censoring_weights(
    obs_days: NDArray[np.int64],
    death_days: NDArray[np.float64],
    *,
    horizon_days: int,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Compute Kaplan-Meier IPCW weights on complete-TAR training subjects.

    Complete TAR (strictly outcome-independent) holds iff a subject either remains under
    observation through ``horizon_days`` or has an observed CDM death in ``(0, horizon_days]``.
    Censoring survival ``G(t) = P(C > t)`` is estimated via Kaplan-Meier where non-death
    disenrollment before ``horizon_days`` is the censoring event and observed death /
    administrative horizon completion are right-censored for the censoring process.
    """
    h = float(horizon_days)
    has_death_in_h = np.isfinite(death_days) & (death_days <= h)
    complete_tar = (obs_days >= horizon_days) | has_death_in_h
    cens_event = ~complete_tar

    # Follow-up time for the censoring process
    tau_obs = np.minimum(obs_days.astype(np.float64), h)
    tau = np.where(has_death_in_h, np.minimum(tau_obs, death_days), tau_obs)

    # Kaplan-Meier estimate of G(t) = P(C > t) at unique censoring times t < h
    cens_times = np.unique(tau[cens_event])
    km_times: list[float] = []
    km_surv: list[float] = []
    surv = 1.0
    for ct in cens_times:
        at_risk = int(np.count_nonzero(tau >= ct))
        n_cens = int(np.count_nonzero(cens_event & (tau == ct)))
        if at_risk > 0 and n_cens > 0:
            surv *= max(0.0, 1.0 - float(n_cens) / float(at_risk))
            km_times.append(float(ct))
            km_surv.append(surv)

    km_t_arr = np.asarray(km_times, dtype=np.float64)
    km_g_arr = np.asarray(km_surv, dtype=np.float64)

    # Evaluate G(tau_i^-) = P(C >= tau_i) for each complete-TAR subject
    tau_complete = tau[complete_tar]
    if km_t_arr.size == 0:
        g_vals = np.ones(tau_complete.size, dtype=np.float64)
    else:
        idx = np.searchsorted(km_t_arr, tau_complete, side="left") - 1
        g_vals = np.where(idx >= 0, km_g_arr[np.maximum(idx, 0)], 1.0)
    g_vals = np.clip(g_vals, 0.05, 1.0)
    raw_w = 1.0 / g_vals
    # Preserve effective sample size for L2 penalty invariance while keeping exact IPCW balance
    if raw_w.size > 0 and float(np.sum(raw_w)) > 0.0:
        raw_w = raw_w * (float(raw_w.size) / float(np.sum(raw_w)))
    return complete_tar, raw_w


def _stratified_half_split(
    y: NDArray[np.int64],
    seed: int,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Deterministically split indices 50/50 stratified on binary CDM labels ``y``."""
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y > 0)
    neg_idx = np.flatnonzero(y <= 0)
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)
    p_cut = len(pos_idx) // 2
    n_cut = len(neg_idx) // 2
    train_idx = np.concatenate([pos_idx[:p_cut], neg_idx[:n_cut]])
    test_idx = np.concatenate([pos_idx[p_cut:], neg_idx[n_cut:]])
    train_idx.sort()
    test_idx.sort()
    return train_idx, test_idx


def _build_design_matrix(
    tbl: pa.Table,
    train_idx: NDArray[np.int64],
    test_idx: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build train/test feature matrices with train-only median imputation for labs."""
    base_cols = ("age", "female", "has_htn", "has_t2dm", "has_cad", "has_afib", "has_ckd")
    lab_cols = ("latest_hba1c", "latest_sbp", "latest_egfr")

    train_parts: list[NDArray[np.float64]] = []
    test_parts: list[NDArray[np.float64]] = []

    for col in base_cols:
        arr = np.asarray(tbl[col].to_numpy(zero_copy_only=False), dtype=np.float64)
        train_parts.append(arr[train_idx])
        test_parts.append(arr[test_idx])

    for col in lab_cols:
        arr = np.asarray(tbl[col].to_numpy(zero_copy_only=False), dtype=np.float64)
        tr_vals = arr[train_idx]
        te_vals = arr[test_idx]
        tr_miss = np.isnan(tr_vals).astype(np.float64)
        te_miss = np.isnan(te_vals).astype(np.float64)
        valid_tr = tr_vals[~np.isnan(tr_vals)]
        fill_val = float(np.median(valid_tr)) if valid_tr.size > 0 else 0.0
        train_parts.append(np.where(np.isnan(tr_vals), fill_val, tr_vals))
        train_parts.append(tr_miss)
        test_parts.append(np.where(np.isnan(te_vals), fill_val, te_vals))
        test_parts.append(te_miss)

    x_train = np.column_stack(train_parts)
    x_test = np.column_stack(test_parts)
    return x_train, x_test


def _run_single_seed(
    seed: int,
    n: int,
    *,
    landmark: str,
    horizon_days: int,
    l2: float,
) -> SeedMetric:
    lm_date = date.fromisoformat(landmark)
    cal_end_date = date.fromisoformat(_CALENDAR[1])
    if lm_date + timedelta(days=horizon_days) > cal_end_date:
        raise ValueError(
            f"Administrative TAR violated: landmark ({landmark}) + horizon_days ({horizon_days}) "
            f"exceeds simulation calendar_end ({_CALENDAR[1]})"
        )

    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=_CALENDAR),
        clinical=osim.ClinicalModel.general_population(
            nonlinear_hazards=osim.NonlinearHazardConfig.default_coupled(),
        ),
        site=osim.SiteProfile.preset("ehr"),
        dgp_version=PINNED_DGP_VERSION,
        seed=seed,
    )

    metrics: dict[str, float] = {}
    meta: dict[str, Any] = {}

    with sim.generate(oracle=True) as run:
        assert run.oracle is not None
        dgp_ver = run.oracle.dgp_version()
        fingerprint = run.fingerprint
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            # Extract baseline CDM covariates once at landmark for all eligible persons
            base_sql = f"""
            WITH eligible AS (
                SELECT
                    op.person_id,
                    MAX(op.observation_period_end_date) AS obs_end
                FROM observation_period op
                LEFT JOIN death d ON d.person_id = op.person_id
                WHERE op.observation_period_start_date <= DATE '{landmark}'
                  AND op.observation_period_end_date >= DATE '{landmark}'
                  AND (d.death_date IS NULL OR d.death_date > DATE '{landmark}')
                GROUP BY op.person_id
            ),
            prior_cond AS (
                SELECT
                    e.person_id,
                    MAX(CASE WHEN c.condition_concept_id = 320128 THEN 1.0 ELSE 0.0 END)
                        AS has_htn,
                    MAX(CASE WHEN c.condition_concept_id = 201826 THEN 1.0 ELSE 0.0 END)
                        AS has_t2dm,
                    MAX(CASE WHEN c.condition_concept_id = 317576 THEN 1.0 ELSE 0.0 END)
                        AS has_cad,
                    MAX(CASE WHEN c.condition_concept_id = 313217 THEN 1.0 ELSE 0.0 END)
                        AS has_afib,
                    MAX(CASE WHEN c.condition_concept_id = 46271022 THEN 1.0 ELSE 0.0 END)
                        AS has_ckd,
                    MAX(CASE WHEN c.condition_concept_id = 312327 THEN 1 ELSE 0 END)
                        AS prior_cdm_ami,
                    MAX(CASE WHEN c.condition_concept_id = 443454 THEN 1 ELSE 0 END)
                        AS prior_cdm_stroke
                FROM eligible e
                LEFT JOIN condition_occurrence c
                  ON c.person_id = e.person_id
                 AND c.condition_start_date <= DATE '{landmark}'
                 AND c.condition_concept_id IN (
                     320128, 201826, 317576, 313217, 46271022, 312327, 443454
                 )
                GROUP BY e.person_id
            ),
            ranked_labs AS (
                SELECT
                    m.person_id,
                    m.measurement_concept_id,
                    m.value_as_number::DOUBLE AS val,
                    ROW_NUMBER() OVER (
                        PARTITION BY m.person_id, m.measurement_concept_id
                        ORDER BY m.measurement_date DESC, m.measurement_id DESC
                    ) AS rn
                FROM measurement m
                JOIN eligible e ON e.person_id = m.person_id
                WHERE m.measurement_concept_id IN (3004410, 3004249, 1619025)
                  AND m.measurement_date <= DATE '{landmark}'
                  AND m.value_as_number IS NOT NULL
            ),
            latest_labs AS (
                SELECT
                    person_id,
                    MAX(CASE WHEN measurement_concept_id = 3004410 THEN val END) AS latest_hba1c,
                    MAX(CASE WHEN measurement_concept_id = 3004249 THEN val END) AS latest_sbp,
                    MAX(CASE WHEN measurement_concept_id = 1619025 THEN val END) AS latest_egfr
                FROM ranked_labs
                WHERE rn = 1
                GROUP BY person_id
            )
            SELECT
                e.person_id,
                DATE '{landmark}' AS cohort_start_date,
                e.obs_end,
                d.death_date AS cdm_death_date,
                DATE_DIFF(
                    'day',
                    MAKE_DATE(
                        p.year_of_birth,
                        COALESCE(p.month_of_birth, 6),
                        COALESCE(p.day_of_birth, 15)
                    ),
                    DATE '{landmark}'
                )::DOUBLE / 365.25 AS age,
                CASE WHEN p.gender_concept_id = 8532 THEN 1.0 ELSE 0.0 END AS female,
                COALESCE(pc.has_htn, 0.0) AS has_htn,
                COALESCE(pc.has_t2dm, 0.0) AS has_t2dm,
                COALESCE(pc.has_cad, 0.0) AS has_cad,
                COALESCE(pc.has_afib, 0.0) AS has_afib,
                COALESCE(pc.has_ckd, 0.0) AS has_ckd,
                COALESCE(pc.prior_cdm_ami, 0) AS prior_cdm_ami,
                COALESCE(pc.prior_cdm_stroke, 0) AS prior_cdm_stroke,
                ll.latest_hba1c,
                ll.latest_sbp,
                ll.latest_egfr
            FROM eligible e
            JOIN person p ON p.person_id = e.person_id
            LEFT JOIN death d ON d.person_id = e.person_id
            LEFT JOIN prior_cond pc ON pc.person_id = e.person_id
            LEFT JOIN latest_labs ll ON ll.person_id = e.person_id
            ORDER BY e.person_id
            """
            con.execute(f"CREATE TEMP TABLE _plp_base AS {base_sql}")

            model_aurocs: list[float] = []
            gbdt_aurocs: list[float] = []
            oracle_aurocs: list[float] = []
            auroc_regrets: list[float] = []
            gbdt_auroc_regrets: list[float] = []
            gbdt_auroc_gains: list[float] = []
            model_briers: list[float] = []
            gbdt_briers: list[float] = []
            oracle_briers: list[float] = []
            brier_regrets: list[float] = []
            gbdt_brier_regrets: list[float] = []

            for out_idx, (out_name, cid) in enumerate(_OUTCOMES):
                prior_col = f"prior_cdm_{out_name}"
                ds_tbl = con.sql(
                    f"""
                    WITH first_true AS (
                        SELECT person_id, MIN(true_onset_date) AS onset
                        FROM oracle.oracle_disease_onset
                        WHERE condition_concept_id = {cid}
                        GROUP BY person_id
                    )
                    SELECT
                        b.person_id,
                        b.cohort_start_date,
                        b.age,
                        b.female,
                        b.has_htn,
                        b.has_t2dm,
                        b.has_cad,
                        b.has_afib,
                        b.has_ckd,
                        b.latest_hba1c,
                        b.latest_sbp,
                        b.latest_egfr,
                        DATE_DIFF('day', DATE '{landmark}', b.obs_end)::BIGINT AS obs_days,
                        CASE
                            WHEN b.cdm_death_date IS NOT NULL
                            THEN DATE_DIFF('day', DATE '{landmark}', b.cdm_death_date)::DOUBLE
                            ELSE NULL
                        END AS death_days,
                        CASE
                            WHEN EXISTS (
                                SELECT 1 FROM condition_occurrence co
                                WHERE co.person_id = b.person_id
                                  AND co.condition_concept_id = {cid}
                                  AND co.condition_start_date > DATE '{landmark}'
                                  AND co.condition_start_date
                                      <= DATE '{landmark}' + INTERVAL '{horizon_days} DAY'
                            ) THEN 1 ELSE 0
                        END AS y_cdm,
                        CASE
                            WHEN (op.true_death_date IS NULL
                                  OR op.true_death_date > DATE '{landmark}')
                             AND ft.onset IS NOT NULL
                             AND ft.onset > DATE '{landmark}'
                             AND ft.onset <= DATE '{landmark}' + INTERVAL '{horizon_days} DAY'
                             AND (op.true_death_date IS NULL OR ft.onset <= op.true_death_date)
                            THEN 1 ELSE 0
                        END AS y_true
                    FROM _plp_base b
                    JOIN oracle.oracle_person op ON op.person_id = b.person_id
                    LEFT JOIN first_true ft ON ft.person_id = b.person_id
                    WHERE b.{prior_col} = 0
                    ORDER BY b.person_id
                    """
                ).to_arrow_table()

                y_cdm = np.asarray(ds_tbl["y_cdm"].to_numpy(), dtype=np.int64)
                y_true = np.asarray(ds_tbl["y_true"].to_numpy(), dtype=np.int64)
                obs_days = np.asarray(ds_tbl["obs_days"].to_numpy(), dtype=np.int64)
                death_days = np.asarray(
                    ds_tbl["death_days"].to_numpy(zero_copy_only=False), dtype=np.float64
                )

                train_idx, test_idx = _stratified_half_split(
                    y_cdm, seed=seed * 31 + 10_000 + out_idx
                )
                x_train_all, x_test = _build_design_matrix(ds_tbl, train_idx, test_idx)

                # Outcome-independent complete TAR + Kaplan-Meier IPCW training weights
                tar_mask, ipcw_w = _ipcw_censoring_weights(
                    obs_days[train_idx],
                    death_days[train_idx],
                    horizon_days=horizon_days,
                )
                if int(np.sum(y_cdm[train_idx][tar_mask])) >= 3:
                    x_fit = x_train_all[tar_mask]
                    y_fit = y_cdm[train_idx][tar_mask].astype(np.float64)
                    w_fit: NDArray[np.float64] | None = ipcw_w
                else:
                    x_fit = x_train_all
                    y_fit = y_cdm[train_idx].astype(np.float64)
                    w_fit = None

                model = fit_ridge_logistic(x_fit, y_fit, l2=l2, sample_weight=w_fit)
                p_model = model.predict_proba(x_test)

                gbdt = fit_gbdt_logistic(
                    x_fit,
                    y_fit,
                    sample_weight=w_fit,
                    max_estimators=160,
                    learning_rate=0.05,
                    max_depth=3,
                    reg_lambda=10.0,
                    min_child_weight=1.0,
                    seed=seed * 53 + 700 + out_idx,
                )
                p_gbdt = gbdt.predict_proba(x_test)

                test_cohort = pa.table(
                    {
                        "person_id": ds_tbl["person_id"].take(test_idx),
                        "cohort_start_date": ds_tbl["cohort_start_date"].take(test_idx),
                    }
                )
                oracle_pred = run.oracle.predict_risk(
                    test_cohort,
                    out_name,
                    horizon_days=float(horizon_days),
                )
                p_oracle = np.asarray(oracle_pred["true_risk"].to_numpy(), dtype=np.float64)
                y_eval = y_true[test_idx].astype(np.float64)

                m_auc = auroc(y_eval, p_model)
                g_auc = auroc(y_eval, p_gbdt)
                o_auc = auroc(y_eval, p_oracle)
                auc_reg = o_auc - m_auc
                g_auc_reg = o_auc - g_auc
                g_auc_gain = g_auc - m_auc

                m_br = brier(y_eval, p_model)
                g_br = brier(y_eval, p_gbdt)
                o_br = brier(y_eval, p_oracle)
                br_reg = m_br - o_br
                g_br_reg = g_br - o_br

                m_eo = eo_ratio(y_eval, p_model)
                g_eo = eo_ratio(y_eval, p_gbdt)
                o_eo = eo_ratio(y_eval, p_oracle)
                m_int, m_slope = calibration_intercept_slope(y_eval, p_model)
                g_int, g_slope = calibration_intercept_slope(y_eval, p_gbdt)

                metrics[f"{out_name}_model_auroc"] = m_auc
                metrics[f"{out_name}_gbdt_auroc"] = g_auc
                metrics[f"{out_name}_oracle_auroc"] = o_auc
                metrics[f"{out_name}_auroc_regret"] = auc_reg
                metrics[f"{out_name}_gbdt_auroc_regret"] = g_auc_reg
                metrics[f"{out_name}_gbdt_auroc_gain_vs_ridge"] = g_auc_gain
                metrics[f"{out_name}_model_brier"] = m_br
                metrics[f"{out_name}_gbdt_brier"] = g_br
                metrics[f"{out_name}_oracle_brier"] = o_br
                metrics[f"{out_name}_brier_regret"] = br_reg
                metrics[f"{out_name}_gbdt_brier_regret"] = g_br_reg
                metrics[f"{out_name}_model_eo_ratio"] = m_eo
                metrics[f"{out_name}_model_cal_intercept"] = m_int
                metrics[f"{out_name}_model_cal_slope"] = m_slope
                metrics[f"{out_name}_gbdt_eo_ratio"] = g_eo
                metrics[f"{out_name}_gbdt_cal_intercept"] = g_int
                metrics[f"{out_name}_gbdt_cal_slope"] = g_slope
                metrics[f"{out_name}_oracle_eo_ratio"] = o_eo

                model_aurocs.append(m_auc)
                gbdt_aurocs.append(g_auc)
                oracle_aurocs.append(o_auc)
                auroc_regrets.append(auc_reg)
                gbdt_auroc_regrets.append(g_auc_reg)
                gbdt_auroc_gains.append(g_auc_gain)
                model_briers.append(m_br)
                gbdt_briers.append(g_br)
                oracle_briers.append(o_br)
                brier_regrets.append(br_reg)
                gbdt_brier_regrets.append(g_br_reg)

                meta[f"{out_name}_n_train"] = int(x_fit.shape[0])
                meta[f"{out_name}_n_test"] = int(x_test.shape[0])
                meta[f"{out_name}_test_true_events"] = int(np.sum(y_eval))
                meta[f"{out_name}_gbdt_n_trees"] = gbdt.n_estimators

            metrics["mean_model_auroc"] = float(np.nanmean(model_aurocs))
            metrics["mean_gbdt_auroc"] = float(np.nanmean(gbdt_aurocs))
            metrics["mean_oracle_auroc"] = float(np.nanmean(oracle_aurocs))
            metrics["mean_auroc_regret"] = float(np.nanmean(auroc_regrets))
            metrics["mean_gbdt_auroc_regret"] = float(np.nanmean(gbdt_auroc_regrets))
            metrics["mean_gbdt_auroc_gain_vs_ridge"] = float(np.nanmean(gbdt_auroc_gains))
            metrics["mean_model_brier"] = float(np.nanmean(model_briers))
            metrics["mean_gbdt_brier"] = float(np.nanmean(gbdt_briers))
            metrics["mean_oracle_brier"] = float(np.nanmean(oracle_briers))
            metrics["mean_brier_regret"] = float(np.nanmean(brier_regrets))
            metrics["mean_gbdt_brier_regret"] = float(np.nanmean(gbdt_brier_regrets))
        finally:
            con.close()

    return SeedMetric(
        seed=seed,
        n=n,
        fingerprint=fingerprint,
        dgp_version=dgp_ver,
        metrics=metrics,
        metadata=meta,
    )


def run_plp_bench(
    seeds: Sequence[int] = (1, 2, 3),
    n: int = 3_000,
    *,
    landmark: str = "2019-01-01",
    horizon_days: int = 730,
    l2: float = 2.0,
) -> SuiteSummary:
    """Run the Patient-Level Prediction (PLP) benchmark suite across repeated seeds.

    Args:
        seeds: Non-empty sequence of deterministic simulation seeds.
        n: Synthetic EHR population size per seed.
        landmark: ISO-8601 landmark index date (default ``"2019-01-01"``).
        horizon_days: Prediction horizon in days (default ``730``).
        l2: L2 ridge penalty for the logistic regression model (default ``2.0``).

    Returns:
        Aggregated :class:`SuiteSummary` pinned to ``dgp_version = 2``.
    """
    norm_seeds = normalize_seeds(seeds)
    t0 = time.perf_counter()
    per_seed = tuple(
        _run_single_seed(s, n, landmark=landmark, horizon_days=horizon_days, l2=l2)
        for s in norm_seeds
    )
    elapsed = time.perf_counter() - t0
    return SuiteSummary(
        suite="plp",
        description=(
            "2-year AMI & Stroke landmark prediction (EHR site, nonlinear OU lab hazards): "
            "CDM-trained IPCW ridge logistic regression and IPCW histogram GBDT vs exact "
            "Oracle risk ceiling/floor."
        ),
        dgp_version=PINNED_DGP_VERSION,
        n=n,
        seeds=norm_seeds,
        summary=summarize_seed_metrics(per_seed),
        per_seed=per_seed,
        elapsed_seconds=elapsed,
        config={
            "site": "ehr",
            "landmark": landmark,
            "horizon_days": horizon_days,
            "l2": l2,
            "nonlinear_hazards": "default_coupled",
        },
    )
