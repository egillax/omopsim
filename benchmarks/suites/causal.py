"""Active-comparator causal inference benchmark suite with positive & negative controls.

Evaluates OHDSI ``CohortMethod``-aligned active-comparator estimators built strictly from
OMOP CDM tables on:

1. ``oa_nsaid_gibleed``: Celecoxib vs Non-Selective NSAIDs for GI hemorrhage
   (``unmeasured_confounding=0.0``),
2. ``pc_2x``: Declarative ``CustomTcoPathway`` positive control (``true_hr=2.0``), and
3. 15 exact-null negative controls (``true_hr=1.0``) characterizing empirical null
   distribution drift, dispersion, and ``EmpiricalCalibration::fitNull`` calibration.

Estimators compared against exact ``OracleHandle.true_hr()`` and
``OracleHandle.marginal_effect()`` ground truth:

- Crude Poisson IRR & unstratified Crude Cox PH,
- Stabilized PS-IPTW Poisson IRR,
- 1:1 standardized-logit caliper PS matching + Cox PH
  (``CohortMethod::matchOnPs(maxRatio=1)`` + ``fitOutcomeModel(stratified=FALSE)``),
- 10-stratum PS stratification + stratified Cox PH
  (``CohortMethod::stratifyByPs(numberOfStrata=10)`` + ``fitOutcomeModel(stratified=TRUE)``), and
- Empirically calibrated estimates via marginal normal null MLE over the 15 negative
  controls (``EmpiricalCalibration::fitNull``).
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import duckdb
import numpy as np
import pyarrow as pa
from numpy.typing import NDArray

import omopsim as osim
from benchmarks._common import (
    PINNED_DGP_VERSION,
    CalibratedEffectResult,
    EmpiricalNullResult,
    PoissonIrrResult,
    SeedMetric,
    StratifiedCoxResult,
    SuiteSummary,
    auroc,
    calibrate_log_effect,
    covariate_balance_smd,
    fit_empirical_null,
    fit_iptw_poisson_log_rr,
    fit_ridge_logistic,
    fit_stratified_cox_log_hr,
    match_propensity_scores,
    normalize_seeds,
    preference_score_equipoise,
    stratify_propensity_scores,
    summarize_seed_metrics,
)

_CELECOXIB_ING: int = 1_118_084
_NON_SELECTIVE_NSAID_INGS: tuple[int, ...] = (1_124_300, 1_115_008, 1_177_480)
_GI_BLEED_CID: int = 192_671
_PC_NAME: str = "pc_2x"
_PC_TRUE_HR: float = 2.0
# Clean, disjoint RxNorm concepts for pc_2x that do NOT collide with any built-in clinical
# pathway or SCCS exposure: Loratadine 10 MG Oral Tablet (1107882 / 1107830) vs
# Cetirizine hydrochloride 10 MG Oral Tablet (40228214 / 1149196), outcome Hemiplegia (374022).
_PC_TARGET_DRUG: int = 1_107_882
_PC_TARGET_ING: int = 1_107_830
_PC_COMPARATOR_DRUG: int = 40_228_214
_PC_COMPARATOR_ING: int = 1_149_196
_PC_OUTCOME_CID: int = 374_022

__all__ = ["run_causal_bench"]


def _fit_propensity_scores(
    x: NDArray[np.float64],
    treated: NDArray[np.float64],
    *,
    l2: float,
) -> NDArray[np.float64]:
    """Fit ridge logistic propensity scores ``P(A = 1 | X)``."""
    model = fit_ridge_logistic(x, treated, l2=l2)
    return model.predict_proba(x)


def _stabilized_iptw_from_ps(
    ps: NDArray[np.float64],
    treated: NDArray[np.float64],
    *,
    ps_clip: tuple[float, float] = (0.05, 0.95),
) -> NDArray[np.float64]:
    """Return clipped stabilized IPTW weights from estimated propensity scores."""
    ps_c = np.clip(ps, ps_clip[0], ps_clip[1])
    p_bar = float(np.mean(treated))
    return np.where(treated > 0.5, p_bar / ps_c, (1.0 - p_bar) / (1.0 - ps_c))


def _coverage_from_bounds(
    log_est: float,
    se_log_est: float,
    ci_95_low: float,
    ci_95_high: float,
    true_log_hr: float,
) -> float:
    """Return 1.0 if ``true_log_hr`` lies inside the 95% CI, 0.0 if outside, else NaN."""
    if not (math.isfinite(log_est) and math.isfinite(se_log_est)):
        return float("nan")
    lo = math.log(ci_95_low) if ci_95_low > 0.0 else float("-inf")
    hi = math.log(ci_95_high) if ci_95_high > 0.0 else float("inf")
    return 1.0 if lo <= true_log_hr <= hi else 0.0


def _coverage_indicator(est: PoissonIrrResult, true_log_hr: float) -> float:
    """Return 1.0 if ``true_log_hr`` lies inside the 95% CI, 0.0 if outside, else NaN."""
    return _coverage_from_bounds(
        est.log_rr, est.se_log_rr, est.ci_95_low, est.ci_95_high, true_log_hr
    )


def _cox_coverage_indicator(est: StratifiedCoxResult, true_log_hr: float) -> float:
    """Return 1.0 if ``true_log_hr`` lies inside the Cox 95% CI, 0.0 if outside, else NaN."""
    return _coverage_from_bounds(
        est.log_hr, est.se_log_hr, est.ci_95_low, est.ci_95_high, true_log_hr
    )


def _cal_coverage_indicator(est: CalibratedEffectResult, true_log_hr: float) -> float:
    """Return 1.0 if ``true_log_hr`` lies inside the calibrated 95% CI, 0.0 if outside."""
    return _coverage_from_bounds(
        est.log_effect, est.se_log_effect, est.ci_95_low, est.ci_95_high, true_log_hr
    )


def _max_abs_smd(
    x: NDArray[np.float64],
    treated: NDArray[np.float64],
    weights: NDArray[np.float64] | None = None,
) -> float:
    smds = covariate_balance_smd(x, treated, weights=weights)
    finite = np.abs(smds[np.isfinite(smds)])
    return float(np.max(finite)) if finite.size > 0 else float("nan")


def _extract_tco_table(
    con: duckdb.DuckDBPyConnection,
    *,
    target_ings: tuple[int, ...],
    comparator_ings: tuple[int, ...],
    outcome_cid: int,
    recurrent: bool,
) -> pa.Table:
    """Extract an active-comparator new-user CDM cohort with baseline covariates."""
    all_ings_sql = ", ".join(str(c) for c in (*target_ings, *comparator_ings))
    target_ings_sql = ", ".join(str(c) for c in target_ings)

    prior_exclude_sql = (
        ""
        if recurrent
        else f"""
          AND NOT EXISTS (
              SELECT 1 FROM condition_occurrence po
              WHERE po.person_id = f.person_id
                AND po.condition_concept_id = {outcome_cid}
                AND po.condition_start_date <= f.idx_date
          )
        """
    )

    if recurrent:
        outcome_cte = f"""
        ev AS (
            SELECT
                c.person_id,
                COUNT(*)::DOUBLE AS events,
                c.follow_end AS censor_date
            FROM coh c
            JOIN condition_occurrence co
              ON co.person_id = c.person_id
             AND co.condition_concept_id = {outcome_cid}
             AND co.condition_start_date > c.idx_date
             AND co.condition_start_date <= c.follow_end
            GROUP BY c.person_id, c.follow_end
        )
        """
    else:
        outcome_cte = f"""
        ev AS (
            SELECT
                c.person_id,
                1.0::DOUBLE AS events,
                MIN(co.condition_start_date) AS censor_date
            FROM coh c
            JOIN condition_occurrence co
              ON co.person_id = c.person_id
             AND co.condition_concept_id = {outcome_cid}
             AND co.condition_start_date > c.idx_date
             AND co.condition_start_date <= c.follow_end
            GROUP BY c.person_id
        )
        """

    sql = f"""
    WITH arm_eras AS (
        SELECT
            person_id,
            CASE WHEN drug_concept_id IN ({target_ings_sql}) THEN 1.0 ELSE 0.0 END AS treated,
            drug_era_start_date AS idx_date,
            drug_era_end_date AS span_end,
            ROW_NUMBER() OVER (
                PARTITION BY
                    person_id,
                    CASE WHEN drug_concept_id IN ({target_ings_sql}) THEN 1.0 ELSE 0.0 END
                ORDER BY drug_era_start_date ASC, drug_era_end_date DESC
            ) AS arm_rn
        FROM drug_era
        WHERE drug_concept_id IN ({all_ings_sql})
    ),
    by_arm AS (
        SELECT person_id, treated, idx_date, span_end
        FROM arm_eras
        WHERE arm_rn = 1
    ),
    ranked_arm AS (
        SELECT
            person_id,
            treated,
            idx_date,
            span_end,
            ROW_NUMBER() OVER (
                PARTITION BY person_id
                ORDER BY idx_date ASC, treated DESC
            ) AS rn
        FROM by_arm
    ),
    other_arm AS (
        SELECT
            person_id,
            idx_date AS switch_date
        FROM ranked_arm
        WHERE rn = 2
    ),
    coh_raw AS (
        SELECT
            f.person_id,
            f.treated,
            f.idx_date,
            LEAST(
                f.span_end,
                op.observation_period_end_date,
                COALESCE(d.death_date, op.observation_period_end_date),
                COALESCE(oa.switch_date - INTERVAL '1 DAY', op.observation_period_end_date)
            ) AS follow_end,
            op.observation_period_end_date AS obs_end
        FROM ranked_arm f
        JOIN observation_period op
          ON op.person_id = f.person_id
         AND f.idx_date BETWEEN op.observation_period_start_date
                            AND op.observation_period_end_date
        LEFT JOIN other_arm oa ON oa.person_id = f.person_id
        LEFT JOIN death d ON d.person_id = f.person_id
        WHERE f.rn = 1
          AND (oa.switch_date IS NULL OR oa.switch_date > f.idx_date)
          AND (d.death_date IS NULL OR d.death_date > f.idx_date)
          {prior_exclude_sql}
    ),
    coh AS (
        SELECT person_id, treated, idx_date, follow_end, obs_end
        FROM coh_raw
        WHERE follow_end > idx_date
    ),
    cov_cond AS (
        SELECT
            c.person_id,
            MAX(CASE WHEN co.condition_concept_id = 4027663 THEN 1.0 ELSE 0.0 END) AS prior_ulcer,
            MAX(CASE WHEN co.condition_concept_id = 192671 THEN 1.0 ELSE 0.0 END) AS prior_gibleed,
            MAX(CASE WHEN co.condition_concept_id = 320128 THEN 1.0 ELSE 0.0 END) AS prior_htn,
            MAX(CASE WHEN co.condition_concept_id = 201826 THEN 1.0 ELSE 0.0 END) AS prior_t2dm,
            MAX(CASE WHEN co.condition_concept_id = 317576 THEN 1.0 ELSE 0.0 END) AS prior_cad,
            MAX(CASE WHEN co.condition_concept_id = 313217 THEN 1.0 ELSE 0.0 END) AS prior_afib,
            MAX(CASE WHEN co.condition_concept_id = 46271022 THEN 1.0 ELSE 0.0 END) AS prior_ckd,
            MAX(CASE WHEN co.condition_concept_id = 80180 THEN 1.0 ELSE 0.0 END) AS prior_oa
        FROM coh c
        LEFT JOIN condition_occurrence co
          ON co.person_id = c.person_id
         AND co.condition_start_date <= c.idx_date
         AND co.condition_concept_id IN (
             4027663, 192671, 320128, 201826, 317576, 313217, 46271022, 80180
         )
        GROUP BY c.person_id
    ),
    cov_ppi AS (
        SELECT
            c.person_id,
            1.0::DOUBLE AS prior_ppi
        FROM coh c
        JOIN drug_era de
          ON de.person_id = c.person_id
         AND de.drug_concept_id = 923645
         AND de.drug_era_start_date <= c.idx_date
        GROUP BY c.person_id
    ),
    {outcome_cte}
    SELECT
        c.person_id,
        c.idx_date AS cohort_start_date,
        c.follow_end,
        c.obs_end,
        c.treated,
        COALESCE(ev.events, 0.0)::DOUBLE AS events,
        DATE_DIFF('day', c.idx_date, COALESCE(ev.censor_date, c.follow_end))::DOUBLE / 365.25
            AS py,
        DATE_DIFF(
            'day',
            MAKE_DATE(
                p.year_of_birth,
                COALESCE(p.month_of_birth, 6),
                COALESCE(p.day_of_birth, 15)
            ),
            c.idx_date
        )::DOUBLE / 365.25 AS age,
        CASE WHEN p.gender_concept_id = 8532 THEN 1.0 ELSE 0.0 END AS female,
        COALESCE(cc.prior_ulcer, 0.0) AS prior_ulcer,
        COALESCE(cc.prior_gibleed, 0.0) AS prior_gibleed,
        COALESCE(cc.prior_htn, 0.0) AS prior_htn,
        COALESCE(cc.prior_t2dm, 0.0) AS prior_t2dm,
        COALESCE(cc.prior_cad, 0.0) AS prior_cad,
        COALESCE(cc.prior_afib, 0.0) AS prior_afib,
        COALESCE(cc.prior_ckd, 0.0) AS prior_ckd,
        COALESCE(cc.prior_oa, 0.0) AS prior_oa,
        COALESCE(cp.prior_ppi, 0.0) AS prior_ppi
    FROM coh c
    JOIN person p ON p.person_id = c.person_id
    LEFT JOIN cov_cond cc ON cc.person_id = c.person_id
    LEFT JOIN cov_ppi cp ON cp.person_id = c.person_id
    LEFT JOIN ev ON ev.person_id = c.person_id
    ORDER BY c.person_id
    """
    return con.sql(sql).to_arrow_table()


def _extract_covariate_matrix(tbl: pa.Table) -> NDArray[np.float64]:
    cov_cols = (
        "age",
        "female",
        "prior_ulcer",
        "prior_gibleed",
        "prior_htn",
        "prior_t2dm",
        "prior_cad",
        "prior_afib",
        "prior_ckd",
        "prior_oa",
        "prior_ppi",
    )
    return np.column_stack(
        [np.asarray(tbl[col].to_numpy(zero_copy_only=False), dtype=np.float64) for col in cov_cols]
    )


def _record_tco_metrics(
    metrics: dict[str, float],
    meta: dict[str, Any],
    *,
    prefix: str,
    crude: PoissonIrrResult,
    iptw: PoissonIrrResult,
    crude_cox: StratifiedCoxResult,
    ps_match_cox: StratifiedCoxResult,
    ps_strat_cox: StratifiedCoxResult,
    ps_auc_val: float,
    ps_equipoise_val: float,
    crude_max_smd: float,
    iptw_max_smd: float,
    ps_match_max_smd: float,
    ps_match_fraction: float,
    true_log_hr: float,
    marginal_log_hr: float,
) -> None:
    metrics[f"{prefix}_true_log_hr"] = true_log_hr
    metrics[f"{prefix}_marginal_log_hr"] = marginal_log_hr

    # Propensity-score and balance diagnostics
    metrics[f"{prefix}_ps_auc"] = ps_auc_val
    metrics[f"{prefix}_ps_equipoise"] = ps_equipoise_val
    metrics[f"{prefix}_crude_max_smd"] = crude_max_smd
    metrics[f"{prefix}_iptw_max_smd"] = iptw_max_smd
    metrics[f"{prefix}_ps_match_max_smd"] = ps_match_max_smd
    metrics[f"{prefix}_ps_match_fraction"] = ps_match_fraction

    # Crude & Stabilized IPTW Poisson IRR
    metrics[f"{prefix}_crude_log_rr"] = crude.log_rr
    metrics[f"{prefix}_crude_log_hr_bias"] = crude.log_rr - true_log_hr
    metrics[f"{prefix}_crude_abs_error"] = abs(crude.log_rr - true_log_hr)
    metrics[f"{prefix}_crude_ci_95_coverage"] = _coverage_indicator(crude, true_log_hr)

    metrics[f"{prefix}_iptw_log_rr"] = iptw.log_rr
    metrics[f"{prefix}_iptw_log_hr_bias"] = iptw.log_rr - true_log_hr
    metrics[f"{prefix}_iptw_abs_error"] = abs(iptw.log_rr - true_log_hr)
    metrics[f"{prefix}_iptw_ci_95_coverage"] = _coverage_indicator(iptw, true_log_hr)
    metrics[f"{prefix}_iptw_marginal_bias"] = iptw.log_rr - marginal_log_hr

    # Crude Cox, PS-matched stratified Cox (CohortMethod matchOnPs), and PS-stratified Cox
    metrics[f"{prefix}_crude_cox_log_hr"] = crude_cox.log_hr
    metrics[f"{prefix}_crude_cox_log_hr_bias"] = crude_cox.log_hr - true_log_hr
    metrics[f"{prefix}_crude_cox_ci_95_coverage"] = _cox_coverage_indicator(crude_cox, true_log_hr)

    metrics[f"{prefix}_ps_match_log_hr"] = ps_match_cox.log_hr
    metrics[f"{prefix}_ps_match_log_hr_bias"] = ps_match_cox.log_hr - true_log_hr
    metrics[f"{prefix}_ps_match_abs_error"] = abs(ps_match_cox.log_hr - true_log_hr)
    metrics[f"{prefix}_ps_match_ci_95_coverage"] = _cox_coverage_indicator(
        ps_match_cox, true_log_hr
    )

    metrics[f"{prefix}_ps_strat_log_hr"] = ps_strat_cox.log_hr
    metrics[f"{prefix}_ps_strat_log_hr_bias"] = ps_strat_cox.log_hr - true_log_hr
    metrics[f"{prefix}_ps_strat_abs_error"] = abs(ps_strat_cox.log_hr - true_log_hr)
    metrics[f"{prefix}_ps_strat_ci_95_coverage"] = _cox_coverage_indicator(
        ps_strat_cox, true_log_hr
    )

    meta[f"{prefix}_events_treated"] = round(crude.events_treated)
    meta[f"{prefix}_events_comparator"] = round(crude.events_comparator)
    meta[f"{prefix}_ps_match_n_pairs"] = ps_match_cox.n_treated
    meta[f"{prefix}_ps_match_informative_strata"] = ps_match_cox.n_informative_strata


def _fit_cohortmethod_estimators(
    x: NDArray[np.float64],
    a: NDArray[np.float64],
    ev: NDArray[np.float64],
    py: NDArray[np.float64],
    *,
    l2: float,
    caliper: float,
    n_strata: int,
    match_seed: int,
) -> tuple[
    NDArray[np.float64],
    PoissonIrrResult,
    PoissonIrrResult,
    StratifiedCoxResult,
    StratifiedCoxResult,
    StratifiedCoxResult,
    float,
    float,
    float,
    float,
    float,
    float,
]:
    """Fit PS model and evaluate Crude/IPTW Poisson plus Crude/Matched/Stratified Cox."""
    ps = _fit_propensity_scores(x, a, l2=l2)
    w = _stabilized_iptw_from_ps(ps, a)

    crude = fit_iptw_poisson_log_rr(a, ev, py, weights=None)
    iptw = fit_iptw_poisson_log_rr(a, ev, py, weights=w)
    crude_cox = fit_stratified_cox_log_hr(a, py, ev, strata=None)

    matched_idx, _matched_strata = match_propensity_scores(
        ps, a, caliper=caliper, seed=match_seed
    )
    if matched_idx.size >= 4:
        # CohortMethod 1:1 PS matching uses unstratified Cox (`stratified = FALSE`), preserving
        # all matched-cohort events rather than discarding events after partner censoring.
        ps_match_cox = fit_stratified_cox_log_hr(
            a[matched_idx], py[matched_idx], ev[matched_idx], strata=None
        )
        ps_match_max_smd = _max_abs_smd(x[matched_idx], a[matched_idx])
    else:
        ps_match_cox = fit_stratified_cox_log_hr(
            np.empty(0), np.empty(0), np.empty(0), strata=np.empty(0, dtype=np.int64)
        )
        ps_match_max_smd = float("nan")

    n_target = int(np.sum(a > 0.5))
    ps_match_fraction = (
        float(matched_idx.size // 2) / float(n_target) if n_target > 0 else float("nan")
    )

    ps_strata = stratify_propensity_scores(ps, n_strata=n_strata)
    ps_strat_cox = fit_stratified_cox_log_hr(a, py, ev, strata=ps_strata)

    ps_auc_val = auroc(a, ps)
    ps_eq_val = preference_score_equipoise(ps, a)
    crude_smd = _max_abs_smd(x, a)
    iptw_smd = _max_abs_smd(x, a, weights=w)

    return (
        ps,
        crude,
        iptw,
        crude_cox,
        ps_match_cox,
        ps_strat_cox,
        ps_auc_val,
        ps_eq_val,
        crude_smd,
        iptw_smd,
        ps_match_max_smd,
        ps_match_fraction,
    )


def _record_nc_and_calibration(
    metrics: dict[str, float],
    *,
    est_tag: str,
    nc_logs: list[float],
    nc_ses: list[float],
    nc_covs: list[float],
    target_log_est: float,
    target_se_est: float,
    true_log_hr: float,
    is_legacy_iptw: bool = False,
) -> EmpiricalNullResult:
    """Record negative-control dispersion, empirical null MLE, and calibrated target metrics."""
    null = fit_empirical_null(nc_logs, nc_ses)
    cal = calibrate_log_effect(target_log_est, target_se_est, null)

    mean_val = float(np.mean(nc_logs)) if nc_logs else float("nan")
    if len(nc_logs) >= 2:
        sd_val = float(np.std(nc_logs, ddof=1))
    elif nc_logs:
        sd_val = 0.0
    else:
        sd_val = float("nan")
    cov_val = float(np.nanmean(nc_covs)) if nc_covs else float("nan")

    if is_legacy_iptw:
        metrics["nc_mean_log_rr"] = mean_val
        metrics["nc_sd_log_rr"] = sd_val
        metrics["nc_ci_95_coverage"] = cov_val
        metrics["nc_n_evaluated"] = float(len(nc_logs))
    else:
        metrics[f"nc_{est_tag}_mean_log_hr"] = mean_val
        metrics[f"nc_{est_tag}_sd_log_hr"] = sd_val
        metrics[f"nc_{est_tag}_ci_95_coverage"] = cov_val
        metrics[f"nc_{est_tag}_n_evaluated"] = float(len(nc_logs))

    metrics[f"nc_{est_tag}_null_mean"] = null.mean
    metrics[f"nc_{est_tag}_null_sd"] = null.sd
    metrics[f"nsaid_gibleed_{est_tag}_cal_log_hr"] = cal.log_effect
    metrics[f"nsaid_gibleed_{est_tag}_cal_log_hr_bias"] = cal.log_effect - true_log_hr
    metrics[f"nsaid_gibleed_{est_tag}_cal_ci_95_coverage"] = _cal_coverage_indicator(
        cal, true_log_hr
    )
    return null


def _run_single_seed(
    seed: int,
    n: int,
    *,
    l2: float,
    n_negative_controls: int,
    ps_caliper: float,
    ps_strata: int,
) -> SeedMetric:
    pc_tco = osim.CustomTcoPathway.positive_control(
        _PC_NAME,
        true_hr=_PC_TRUE_HR,
        target_drug_concept_id=_PC_TARGET_DRUG,
        target_ingredient_concept_id=_PC_TARGET_ING,
        comparator_drug_concept_id=_PC_COMPARATOR_DRUG,
        comparator_ingredient_concept_id=_PC_COMPARATOR_ING,
        outcome_concept_id=_PC_OUTCOME_CID,
    )
    sim = osim.Simulation(
        population=osim.Population(n=n, calendar=("2016-01-01", "2024-12-31")),
        clinical=(
            osim.ClinicalModel.general_population(
                unmeasured_confounding=0.0,
                baseline_hazard_multiplier=2.5,
                negative_control_count=n_negative_controls,
                negative_control_rate_scale=6.0,
                custom_tcos=(pc_tco,),
            ).with_override("oa_nsaid_gibleed", prevalence_multiplier=3.0)
        ),
        site=osim.SiteProfile.preset("gp"),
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
            # 1. OA/NSAID GI bleed (Celecoxib vs Non-Selective NSAIDs, time-to-first-event)
            nsaid_tbl = _extract_tco_table(
                con,
                target_ings=(_CELECOXIB_ING,),
                comparator_ings=_NON_SELECTIVE_NSAID_INGS,
                outcome_cid=_GI_BLEED_CID,
                recurrent=False,
            )
            nsaid_x = _extract_covariate_matrix(nsaid_tbl)
            nsaid_a = np.asarray(nsaid_tbl["treated"].to_numpy(), dtype=np.float64)
            nsaid_ev = np.asarray(nsaid_tbl["events"].to_numpy(), dtype=np.float64)
            nsaid_py = np.asarray(nsaid_tbl["py"].to_numpy(), dtype=np.float64)
            (
                _nsaid_ps,
                nsaid_crude,
                nsaid_iptw,
                nsaid_crude_cox,
                nsaid_ps_match,
                nsaid_ps_strat,
                nsaid_ps_auc,
                nsaid_ps_eq,
                nsaid_crude_smd,
                nsaid_iptw_smd,
                nsaid_match_smd,
                nsaid_match_frac,
            ) = _fit_cohortmethod_estimators(
                nsaid_x,
                nsaid_a,
                nsaid_ev,
                nsaid_py,
                l2=l2,
                caliper=ps_caliper,
                n_strata=ps_strata,
                match_seed=seed * 101 + 17,
            )

            nsaid_true_hr = run.oracle.true_hr("gi_bleed", "celecoxib", "non_selective_nsaid")
            nsaid_true_log_hr = math.log(nsaid_true_hr)
            nsaid_coh = pa.table(
                {
                    "person_id": nsaid_tbl["person_id"],
                    "cohort_start_date": nsaid_tbl["cohort_start_date"],
                }
            )
            nsaid_me = run.oracle.marginal_effect(
                nsaid_coh,
                "gi_bleed",
                "celecoxib",
                "non_selective_nsaid",
                horizon_days=365.0,
            )
            _record_tco_metrics(
                metrics,
                meta,
                prefix="nsaid_gibleed",
                crude=nsaid_crude,
                iptw=nsaid_iptw,
                crude_cox=nsaid_crude_cox,
                ps_match_cox=nsaid_ps_match,
                ps_strat_cox=nsaid_ps_strat,
                ps_auc_val=nsaid_ps_auc,
                ps_equipoise_val=nsaid_ps_eq,
                crude_max_smd=nsaid_crude_smd,
                iptw_max_smd=nsaid_iptw_smd,
                ps_match_max_smd=nsaid_match_smd,
                ps_match_fraction=nsaid_match_frac,
                true_log_hr=nsaid_true_log_hr,
                marginal_log_hr=nsaid_me.pseudo_true_marginal_log_hr,
            )

            # 2. CustomTcoPathway positive control (pc_2x, true_hr=2.0)
            pc_tbl = _extract_tco_table(
                con,
                target_ings=(pc_tco.target_ingredient_concept_id,),
                comparator_ings=(pc_tco.comparator_ingredient_concept_id,),
                outcome_cid=pc_tco.outcome_concept_id,
                recurrent=False,
            )
            pc_x = _extract_covariate_matrix(pc_tbl)
            pc_a = np.asarray(pc_tbl["treated"].to_numpy(), dtype=np.float64)
            pc_ev = np.asarray(pc_tbl["events"].to_numpy(), dtype=np.float64)
            pc_py = np.asarray(pc_tbl["py"].to_numpy(), dtype=np.float64)
            (
                _pc_ps,
                pc_crude,
                pc_iptw,
                pc_crude_cox,
                pc_ps_match,
                pc_ps_strat,
                pc_ps_auc,
                pc_ps_eq,
                pc_crude_smd,
                pc_iptw_smd,
                pc_match_smd,
                pc_match_frac,
            ) = _fit_cohortmethod_estimators(
                pc_x,
                pc_a,
                pc_ev,
                pc_py,
                l2=l2,
                caliper=ps_caliper,
                n_strata=ps_strata,
                match_seed=seed * 101 + 31,
            )

            pc_key = f"custom_tco:{_PC_NAME}"
            pc_true_hr = run.oracle.true_hr(pc_key, "target", "comparator")
            pc_coh = pa.table(
                {
                    "person_id": pc_tbl["person_id"],
                    "cohort_start_date": pc_tbl["cohort_start_date"],
                }
            )
            pc_me = run.oracle.marginal_effect(
                pc_coh,
                pc_key,
                "target",
                "comparator",
                horizon_days=365.0,
            )
            _record_tco_metrics(
                metrics,
                meta,
                prefix="pc_2x",
                crude=pc_crude,
                iptw=pc_iptw,
                crude_cox=pc_crude_cox,
                ps_match_cox=pc_ps_match,
                ps_strat_cox=pc_ps_strat,
                ps_auc_val=pc_ps_auc,
                ps_equipoise_val=pc_ps_eq,
                crude_max_smd=pc_crude_smd,
                iptw_max_smd=pc_iptw_smd,
                ps_match_max_smd=pc_match_smd,
                ps_match_fraction=pc_match_frac,
                true_log_hr=math.log(pc_true_hr),
                marginal_log_hr=pc_me.pseudo_true_marginal_log_hr,
            )

            # 3. Empirical negative-control null distribution & calibration on the NSAID
            #    new-user cohort across IPTW, 1:1 PS-matched Cox, and PS-stratified Cox.
            nc_ids = run.oracle.negative_control_concepts()
            nc_cohort_tbl = pa.table(
                {
                    "row_idx": pa.array(range(nsaid_tbl.num_rows), type=pa.int64()),
                    "person_id": nsaid_tbl["person_id"],
                    "cohort_start_date": nsaid_tbl["cohort_start_date"],
                    "follow_end": nsaid_tbl["follow_end"],
                    "treated": nsaid_tbl["treated"],
                }
            )
            con.register("_nc_coh", nc_cohort_tbl)
            try:
                nc_iptw_logs: list[float] = []
                nc_iptw_ses: list[float] = []
                nc_iptw_covs: list[float] = []

                nc_match_logs: list[float] = []
                nc_match_ses: list[float] = []
                nc_match_covs: list[float] = []

                nc_strat_logs: list[float] = []
                nc_strat_ses: list[float] = []
                nc_strat_covs: list[float] = []

                for nc_idx, nc_cid in enumerate(nc_ids):
                    nc_rows = con.sql(
                        f"""
                        WITH first_nc AS (
                            SELECT person_id, MIN(condition_start_date) AS onset
                            FROM condition_occurrence
                            WHERE condition_concept_id = {nc_cid}
                            GROUP BY person_id
                        )
                        SELECT
                            c.row_idx,
                            c.treated,
                            CASE
                                WHEN f.onset IS NOT NULL
                                 AND f.onset > c.cohort_start_date
                                 AND f.onset <= c.follow_end
                                THEN 1.0 ELSE 0.0
                            END AS ev,
                            DATE_DIFF(
                                'day',
                                c.cohort_start_date,
                                CASE
                                    WHEN f.onset IS NOT NULL
                                     AND f.onset > c.cohort_start_date
                                     AND f.onset <= c.follow_end
                                    THEN f.onset
                                    ELSE c.follow_end
                                END
                            )::DOUBLE / 365.25 AS py
                        FROM _nc_coh c
                        LEFT JOIN first_nc f ON f.person_id = c.person_id
                        WHERE f.onset IS NULL OR f.onset > c.cohort_start_date
                        ORDER BY c.row_idx
                        """
                    ).to_arrow_table()
                    elig_idx = np.asarray(nc_rows["row_idx"].to_numpy(), dtype=np.int64)
                    nc_a = np.asarray(nc_rows["treated"].to_numpy(), dtype=np.float64)
                    nc_ev = np.asarray(nc_rows["ev"].to_numpy(), dtype=np.float64)
                    nc_py = np.asarray(nc_rows["py"].to_numpy(), dtype=np.float64)
                    if elig_idx.size < 4 or np.all(nc_a > 0.5) or np.all(nc_a <= 0.5):
                        continue

                    nc_ps = _fit_propensity_scores(nsaid_x[elig_idx], nc_a, l2=l2)
                    nc_w = _stabilized_iptw_from_ps(nc_ps, nc_a)
                    nc_iptw = fit_iptw_poisson_log_rr(nc_a, nc_ev, nc_py, weights=nc_w)
                    if math.isfinite(nc_iptw.log_rr) and math.isfinite(nc_iptw.se_log_rr):
                        nc_iptw_logs.append(nc_iptw.log_rr)
                        nc_iptw_ses.append(nc_iptw.se_log_rr)
                        nc_iptw_covs.append(_coverage_indicator(nc_iptw, 0.0))

                    nc_m_idx, _nc_m_str = match_propensity_scores(
                        nc_ps, nc_a, caliper=ps_caliper, seed=seed * 1009 + nc_idx + 1
                    )
                    if nc_m_idx.size >= 4:
                        nc_match = fit_stratified_cox_log_hr(
                            nc_a[nc_m_idx], nc_py[nc_m_idx], nc_ev[nc_m_idx], strata=None
                        )
                        if math.isfinite(nc_match.log_hr) and math.isfinite(nc_match.se_log_hr):
                            nc_match_logs.append(nc_match.log_hr)
                            nc_match_ses.append(nc_match.se_log_hr)
                            nc_match_covs.append(_cox_coverage_indicator(nc_match, 0.0))

                    nc_s_str = stratify_propensity_scores(nc_ps, n_strata=ps_strata)
                    nc_strat = fit_stratified_cox_log_hr(nc_a, nc_py, nc_ev, strata=nc_s_str)
                    if math.isfinite(nc_strat.log_hr) and math.isfinite(nc_strat.se_log_hr):
                        nc_strat_logs.append(nc_strat.log_hr)
                        nc_strat_ses.append(nc_strat.se_log_hr)
                        nc_strat_covs.append(_cox_coverage_indicator(nc_strat, 0.0))
            finally:
                con.unregister("_nc_coh")

            _record_nc_and_calibration(
                metrics,
                est_tag="iptw",
                nc_logs=nc_iptw_logs,
                nc_ses=nc_iptw_ses,
                nc_covs=nc_iptw_covs,
                target_log_est=nsaid_iptw.log_rr,
                target_se_est=nsaid_iptw.se_log_rr,
                true_log_hr=nsaid_true_log_hr,
                is_legacy_iptw=True,
            )
            _record_nc_and_calibration(
                metrics,
                est_tag="ps_match",
                nc_logs=nc_match_logs,
                nc_ses=nc_match_ses,
                nc_covs=nc_match_covs,
                target_log_est=nsaid_ps_match.log_hr,
                target_se_est=nsaid_ps_match.se_log_hr,
                true_log_hr=nsaid_true_log_hr,
            )
            _record_nc_and_calibration(
                metrics,
                est_tag="ps_strat",
                nc_logs=nc_strat_logs,
                nc_ses=nc_strat_ses,
                nc_covs=nc_strat_covs,
                target_log_est=nsaid_ps_strat.log_hr,
                target_se_est=nsaid_ps_strat.se_log_hr,
                true_log_hr=nsaid_true_log_hr,
            )
            meta["n_negative_controls_configured"] = len(nc_ids)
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


def run_causal_bench(
    seeds: Sequence[int] = (1, 2, 3),
    n: int = 4_000,
    *,
    l2: float = 1.0,
    n_negative_controls: int = 15,
    ps_caliper: float = 0.2,
    ps_strata: int = 10,
) -> SuiteSummary:
    """Run the active-comparator causal inference benchmark suite across repeated seeds.

    Args:
        seeds: Non-empty sequence of deterministic simulation seeds.
        n: Synthetic GP population size per seed.
        l2: L2 ridge penalty for the propensity-score logistic regression (default ``1.0``).
        n_negative_controls: Number of negative-control outcomes (default ``15``).
        ps_caliper: Standardized logit-PS caliper for 1:1 ``matchOnPs`` matching
            (default ``0.2``).
        ps_strata: Number of PS quantile strata for ``stratifyByPs`` Cox PH (default ``10``).

    Returns:
        Aggregated :class:`SuiteSummary` pinned to ``dgp_version = 2``.
    """
    norm_seeds = normalize_seeds(seeds)
    t0 = time.perf_counter()
    per_seed = tuple(
        _run_single_seed(
            s,
            n,
            l2=l2,
            n_negative_controls=n_negative_controls,
            ps_caliper=ps_caliper,
            ps_strata=ps_strata,
        )
        for s in norm_seeds
    )
    elapsed = time.perf_counter() - t0
    return SuiteSummary(
        suite="causal",
        description=(
            "Active-comparator causal inference (GP site, unmeasured_confounding=0.0): "
            "Crude/IPTW Poisson IRR, Crude Cox, 1:1 PS-matched Cox (CohortMethod matchOnPs), "
            "and PS-stratified Cox (stratifyByPs) with EmpiricalCalibration on OA/NSAID GI "
            "bleed, pc_2x (HR=2.0), and 15 negative controls."
        ),
        dgp_version=PINNED_DGP_VERSION,
        n=n,
        seeds=norm_seeds,
        summary=summarize_seed_metrics(per_seed),
        per_seed=per_seed,
        elapsed_seconds=elapsed,
        config={
            "site": "gp",
            "unmeasured_confounding": 0.0,
            "positive_control": {"name": _PC_NAME, "true_hr": _PC_TRUE_HR},
            "n_negative_controls": n_negative_controls,
            "l2": l2,
            "ps_caliper": ps_caliper,
            "ps_strata": ps_strata,
        },
    )
