"""M5-B smoke, reproducibility, serialization, and CLI tests for benchmark suites."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pytest

import omopsim as osim
from omopsim._errors import SpecificationError
from omopsim.oracle.network import _extract_superpopulation
from omopsim.oracle.phenotype import evaluate_phenotype
from omopsim.oracle.sccs import _solve_conditional_poisson_irr, compute_true_irr
from omopsim.validate import validate_duckdb

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from benchmarks import (  # noqa: E402
    PINNED_DGP_VERSION,
    BenchmarkReport,
    SuiteSummary,
    aggregate_metric,
    auroc,
    brier,
    calibrate_log_effect,
    calibration_intercept_slope,
    covariate_balance_smd,
    fit_empirical_null,
    fit_gbdt_logistic,
    fit_iptw_poisson_log_rr,
    fit_ridge_logistic,
    fit_stratified_cox_log_hr,
    match_propensity_scores,
    preference_score_equipoise,
    render_markdown,
    run_causal_bench,
    run_dus_bench,
    run_phenotype_bench,
    run_plp_bench,
    run_sccs_bench,
    stratify_propensity_scores,
)
from benchmarks.suites.sccs import fit_conditional_poisson_sccs  # noqa: E402


def _assert_suite_structure(summary: SuiteSummary, *, expected_suite: str, n: int) -> None:
    assert summary.suite == expected_suite
    assert summary.dgp_version == PINNED_DGP_VERSION == 3
    assert summary.n == n
    assert len(summary.per_seed) == len(summary.seeds) >= 1
    assert summary.elapsed_seconds >= 0.0
    assert len(summary.summary) > 0

    for row in summary.per_seed:
        assert row.dgp_version == 3
        assert row.n == n
        assert len(row.fingerprint) == 64
        for metric_name, val in row.metrics.items():
            assert math.isfinite(val), (
                f"Non-finite metric {metric_name!r} in suite {expected_suite!r} "
                f"(seed={row.seed}): {val!r}"
            )

    for metric_name, stats in summary.summary.items():
        assert set(stats) == {"mean", "sd", "ci_95_low", "ci_95_high", "n_seeds"}
        for k, v in stats.items():
            assert math.isfinite(v), f"Non-finite summary {metric_name}.{k}: {v!r}"
        assert stats["ci_95_low"] <= stats["mean"] <= stats["ci_95_high"]
        assert stats["sd"] >= 0.0
        assert stats["n_seeds"] == float(len(summary.seeds))


def test_common_statistical_helpers_and_report_serialization() -> None:
    # aggregate_metric: single seed vs multi-seed
    agg1 = aggregate_metric([0.75])
    assert agg1 == {
        "mean": 0.75,
        "sd": 0.0,
        "ci_95_low": 0.75,
        "ci_95_high": 0.75,
        "n_seeds": 1.0,
    }
    agg3 = aggregate_metric([1.0, 2.0, 3.0])
    assert agg3["mean"] == pytest.approx(2.0)
    assert agg3["sd"] == pytest.approx(1.0)
    assert agg3["ci_95_low"] < 2.0 < agg3["ci_95_high"]
    assert agg3["n_seeds"] == 3.0

    # auroc & brier exact identities
    y = np.array([0, 0, 1, 1], dtype=np.float64)
    p_perf = np.array([0.1, 0.2, 0.8, 0.9], dtype=np.float64)
    p_tie = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float64)
    assert auroc(y, p_perf) == pytest.approx(1.0)
    assert auroc(y, p_tie) == pytest.approx(0.5)
    assert brier(y, p_perf) == pytest.approx(0.025)

    # fit_ridge_logistic + calibration_intercept_slope on synthetic calibrated data
    rng = np.random.default_rng(7)
    x = rng.normal(size=(400, 3))
    logits = -0.5 + 1.2 * x[:, 0] - 0.8 * x[:, 1]
    probs = 1.0 / (1.0 + np.exp(-logits))
    y_sim = (rng.uniform(size=400) < probs).astype(np.float64)
    model = fit_ridge_logistic(x, y_sim, l2=1.0)
    p_hat = model.predict_proba(x)
    assert np.all((p_hat > 0.0) & (p_hat < 1.0))
    assert auroc(y_sim, p_hat) > 0.75
    c_int, c_slope = calibration_intercept_slope(y_sim, probs)
    assert math.isfinite(c_int) and math.isfinite(c_slope)
    assert 0.5 <= c_slope <= 1.6

    # fit_iptw_poisson_log_rr exact rate ratio recovery
    treated = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    events = np.array([2, 2, 2, 1, 1, 1], dtype=np.float64)
    pt = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float64)
    res = fit_iptw_poisson_log_rr(treated, events, pt)
    assert res.irr == pytest.approx(2.0)
    assert res.log_rr == pytest.approx(math.log(2.0))
    assert res.se_log_rr >= 0.0

    # fit_stratified_cox_log_hr: exact matched-pair closed form (k1 treated wins vs k0 comp wins)
    # 6 pairs where treated fails first at t=1 (comp censored at t=2),
    # 3 pairs where comp fails first at t=1 (treated censored at t=2) => exact HR = 6/3 = 2.0,
    # Fisher info = 9 * (2/3)*(1/3) = 2.0 => SE = 1/sqrt(2)
    pair_a = np.tile([1.0, 0.0], 9)
    pair_t = np.array([1.0, 2.0] * 6 + [2.0, 1.0] * 3, dtype=np.float64)
    pair_e = np.array([1.0, 0.0] * 6 + [0.0, 1.0] * 3, dtype=np.float64)
    pair_s = np.repeat(np.arange(9, dtype=np.int64), 2)
    cox_pair = fit_stratified_cox_log_hr(pair_a, pair_t, pair_e, strata=pair_s, ties="breslow")
    assert cox_pair.log_hr == pytest.approx(math.log(2.0), abs=1e-10)
    assert cox_pair.se_log_hr == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-10)
    assert cox_pair.n_informative_strata == 9

    # Ties: Efron and Breslow both finite and distinct when ties exist
    tie_a = np.array([1, 1, 1, 0, 0, 0, 1, 0], dtype=np.float64)
    tie_t = np.array([1, 1, 3, 1, 2, 4, 5, 5], dtype=np.float64)
    tie_e = np.array([1, 1, 1, 1, 1, 0, 1, 0], dtype=np.float64)
    cox_b = fit_stratified_cox_log_hr(tie_a, tie_t, tie_e, ties="breslow")
    cox_e = fit_stratified_cox_log_hr(tie_a, tie_t, tie_e, ties="efron")
    assert math.isfinite(cox_b.log_hr) and math.isfinite(cox_e.log_hr)
    assert cox_b.log_hr != cox_e.log_hr

    # match_propensity_scores: 1:1 without replacement, caliper enforcement, balance reduction
    ps_rng = np.random.default_rng(19)
    x_conf = ps_rng.normal(size=(400, 2))
    true_ps = 1.0 / (1.0 + np.exp(-(0.9 * x_conf[:, 0] - 0.5 * x_conf[:, 1])))
    arm = (ps_rng.uniform(size=400) < true_ps).astype(np.float64)
    m_idx, m_str = match_propensity_scores(true_ps, arm, caliper=0.2, seed=5)
    assert m_idx.size > 0 and m_idx.size % 2 == 0
    assert np.unique(m_idx).size == m_idx.size  # strictly without replacement
    assert np.sum(arm[m_idx] > 0.5) == np.sum(arm[m_idx] <= 0.5)
    assert np.all(m_str[0::2] == m_str[1::2])
    crude_smd = np.max(np.abs(covariate_balance_smd(x_conf, arm)))
    matched_smd = np.max(np.abs(covariate_balance_smd(x_conf[m_idx], arm[m_idx])))
    assert matched_smd < crude_smd
    assert 0.0 <= preference_score_equipoise(true_ps, arm) <= 1.0
    strata10 = stratify_propensity_scores(true_ps, n_strata=10)
    assert strata10.shape == true_ps.shape
    assert int(np.min(strata10)) == 0 and int(np.max(strata10)) == 9

    # fit_empirical_null & calibrate_log_effect: unbiased zero-dispersion vs shifted+overdispersed
    nc_se = np.full(15, 0.10, dtype=np.float64)
    null_zero = fit_empirical_null(np.zeros(15, dtype=np.float64), nc_se)
    assert null_zero.mean == pytest.approx(0.0, abs=1e-8)
    assert null_zero.sd == pytest.approx(0.0, abs=1e-8)
    shifted = np.linspace(-0.2, 0.6, 15)  # mean=+0.2, sample sd ~ 0.25 > se=0.10
    null_disp = fit_empirical_null(shifted, nc_se)
    assert null_disp.mean == pytest.approx(0.2, abs=1e-5)
    assert null_disp.sd > 0.15
    cal = calibrate_log_effect(-0.35, 0.10, null_disp)
    assert cal.log_effect == pytest.approx(-0.35 - null_disp.mean, abs=1e-8)
    assert cal.se_log_effect == pytest.approx(math.hypot(0.10, null_disp.sd), abs=1e-8)
    assert 0.0 <= cal.p_value <= 1.0

    # fit_gbdt_logistic captures nonlinear quadratic + interaction signal missed by linear Ridge
    nl_rng = np.random.default_rng(29)
    x_nl = nl_rng.normal(size=(1_000, 2))
    eta_nl = 1.6 * (x_nl[:, 0] ** 2 - 1.0) + 1.8 * (x_nl[:, 0] * x_nl[:, 1]) - 0.2
    y_nl = (nl_rng.uniform(size=1_000) < (1.0 / (1.0 + np.exp(-eta_nl)))).astype(np.float64)
    x_nl_tr, y_nl_tr = x_nl[:650], y_nl[:650]
    x_nl_te, y_nl_te = x_nl[650:], y_nl[650:]
    ridge_nl = fit_ridge_logistic(x_nl_tr, y_nl_tr, l2=1.0)
    gbdt_nl = fit_gbdt_logistic(x_nl_tr, y_nl_tr, max_estimators=100, max_depth=3, seed=7)
    auc_ridge_nl = auroc(y_nl_te, ridge_nl.predict_proba(x_nl_te))
    auc_gbdt_nl = auroc(y_nl_te, gbdt_nl.predict_proba(x_nl_te))
    assert auc_gbdt_nl > 0.78
    assert auc_gbdt_nl > auc_ridge_nl + 0.20


def test_plp_bench_smoke() -> None:
    summary = run_plp_bench(seeds=(42,), n=1_000)
    _assert_suite_structure(summary, expected_suite="plp", n=1_000)

    for prefix in ("ami", "stroke", "mean"):
        m_auc = summary.summary[f"{prefix}_model_auroc"]["mean"]
        g_auc = summary.summary[f"{prefix}_gbdt_auroc"]["mean"]
        o_auc = summary.summary[f"{prefix}_oracle_auroc"]["mean"]
        m_br = summary.summary[f"{prefix}_model_brier"]["mean"]
        g_br = summary.summary[f"{prefix}_gbdt_brier"]["mean"]
        o_br = summary.summary[f"{prefix}_oracle_brier"]["mean"]
        assert 0.0 <= m_auc <= 1.0
        assert 0.0 <= g_auc <= 1.0
        assert 0.0 <= o_auc <= 1.0
        assert 0.0 <= m_br <= 1.0
        assert 0.0 <= g_br <= 1.0
        assert 0.0 <= o_br <= 1.0
        assert summary.summary[f"{prefix}_auroc_regret"]["mean"] == pytest.approx(o_auc - m_auc)
        assert summary.summary[f"{prefix}_gbdt_auroc_regret"]["mean"] == pytest.approx(
            o_auc - g_auc
        )
        assert summary.summary[f"{prefix}_gbdt_auroc_gain_vs_ridge"]["mean"] == pytest.approx(
            g_auc - m_auc
        )
        assert summary.summary[f"{prefix}_brier_regret"]["mean"] == pytest.approx(m_br - o_br)
        assert summary.summary[f"{prefix}_gbdt_brier_regret"]["mean"] == pytest.approx(g_br - o_br)

    assert summary.summary["ami_oracle_eo_ratio"]["mean"] > 0.0
    assert summary.summary["stroke_oracle_eo_ratio"]["mean"] > 0.0
    # Unbiased IPCW / outcome-independent TAR training keeps model E/O well-calibrated
    assert 0.5 <= summary.summary["ami_model_eo_ratio"]["mean"] <= 1.5
    assert 0.4 <= summary.summary["stroke_model_eo_ratio"]["mean"] <= 1.6
    assert 0.4 <= summary.summary["ami_gbdt_eo_ratio"]["mean"] <= 1.6
    assert 0.3 <= summary.summary["stroke_gbdt_eo_ratio"]["mean"] <= 1.7
    assert summary.summary["ami_model_auroc"]["mean"] > 0.55
    assert summary.summary["ami_gbdt_auroc"]["mean"] > 0.55
    assert summary.summary["ami_oracle_auroc"]["mean"] > summary.summary["ami_model_auroc"]["mean"]


def test_causal_bench_smoke() -> None:
    summary = run_causal_bench(seeds=(42,), n=1_200)
    _assert_suite_structure(summary, expected_suite="causal", n=1_200)

    assert summary.summary["nsaid_gibleed_true_log_hr"]["mean"] == pytest.approx(-0.35, abs=1e-9)
    assert summary.summary["pc_2x_true_log_hr"]["mean"] == pytest.approx(math.log(2.0), abs=1e-9)
    # Clean RxNorm positive control recovers log(2) without Pneumonia Amoxicillin collision
    pc_iptw = summary.summary["pc_2x_iptw_log_rr"]["mean"]
    assert abs(pc_iptw - math.log(2.0)) < 0.35
    assert summary.summary["pc_2x_iptw_ci_95_coverage"]["mean"] == 1.0
    assert summary.summary["nc_n_evaluated"]["mean"] >= 10.0
    assert summary.summary["nc_sd_log_rr"]["mean"] >= 0.0
    assert abs(summary.summary["nc_mean_log_rr"]["mean"]) < 0.45
    for key in (
        "nsaid_gibleed_crude_ci_95_coverage",
        "nsaid_gibleed_iptw_ci_95_coverage",
        "nsaid_gibleed_crude_cox_ci_95_coverage",
        "nsaid_gibleed_ps_match_ci_95_coverage",
        "nsaid_gibleed_ps_strat_ci_95_coverage",
        "nsaid_gibleed_iptw_cal_ci_95_coverage",
        "nsaid_gibleed_ps_match_cal_ci_95_coverage",
        "nsaid_gibleed_ps_strat_cal_ci_95_coverage",
        "pc_2x_crude_ci_95_coverage",
        "pc_2x_iptw_ci_95_coverage",
        "pc_2x_ps_match_ci_95_coverage",
        "pc_2x_ps_strat_ci_95_coverage",
        "nc_ci_95_coverage",
        "nc_ps_match_ci_95_coverage",
        "nc_ps_strat_ci_95_coverage",
    ):
        cov = summary.summary[key]["mean"]
        assert 0.0 <= cov <= 1.0
    assert 0.5 <= summary.summary["nsaid_gibleed_ps_auc"]["mean"] <= 1.0
    assert 0.0 <= summary.summary["nsaid_gibleed_ps_equipoise"]["mean"] <= 1.0
    assert 0.0 < summary.summary["nsaid_gibleed_ps_match_fraction"]["mean"] <= 1.0
    assert (
        summary.summary["nsaid_gibleed_ps_match_max_smd"]["mean"]
        < summary.summary["nsaid_gibleed_crude_max_smd"]["mean"]
    )
    assert summary.summary["nc_ps_match_n_evaluated"]["mean"] >= 10.0
    assert summary.summary["nc_ps_strat_n_evaluated"]["mean"] >= 10.0


def test_phenotype_bench_smoke() -> None:
    summary = run_phenotype_bench(seeds=(42,), n=1_000)
    _assert_suite_structure(summary, expected_suite="phenotype", n=1_000)

    for prefix, has_spec in (
        ("t2dm_broad_prevalent", True),
        ("t2dm_specific_prevalent", True),
        ("t2dm_broad_incident", True),
        ("t2dm_specific_incident", True),
        ("ami_any_prevalent", True),
        ("ami_inpatient_prevalent", True),
        ("ami_any_episode", False),
        ("ami_inpatient_episode", False),
    ):
        for stat in ("sensitivity", "ppv", "f1"):
            val = summary.summary[f"{prefix}_{stat}"]["mean"]
            assert 0.0 <= val <= 1.0
        if has_spec:
            spec = summary.summary[f"{prefix}_specificity"]["mean"]
            assert 0.0 <= spec <= 1.0
        assert summary.summary[f"{prefix}_unobserved_true_cases"]["mean"] >= 0.0


def test_sccs_bench_smoke() -> None:
    summary = run_sccs_bench(seeds=(42,), n=1_200)
    _assert_suite_structure(summary, expected_suite="sccs", n=1_200)

    for scenario in ("clean", "event_deferral"):
        assert summary.summary[f"{scenario}_true_irr"]["mean"] == pytest.approx(2.5)
        assert summary.summary[f"{scenario}_est_irr"]["mean"] > 0.0
        assert summary.summary[f"{scenario}_pre_exposure_true_irr"]["mean"] == pytest.approx(1.0)
        assert summary.summary[f"{scenario}_pre_exposure_est_irr"]["mean"] >= 0.0
        assert summary.summary[f"{scenario}_n_informative_cases"]["mean"] >= 10.0
        cov = summary.summary[f"{scenario}_ci_95_coverage"]["mean"]
        assert 0.0 <= cov <= 1.0


def test_dus_bench_smoke_and_deterministic_reproducibility() -> None:
    rep_a = run_dus_bench(seeds=(42,), n=1_000)
    rep_b = run_dus_bench(seeds=(42,), n=1_000)
    _assert_suite_structure(rep_a, expected_suite="dus", n=1_000)

    # Exact deterministic reproducibility across repeated runs with identical seed
    assert rep_a.per_seed[0].fingerprint == rep_b.per_seed[0].fingerprint
    assert rep_a.per_seed[0].metrics == rep_b.per_seed[0].metrics
    assert rep_a.summary == rep_b.summary

    for drug in ("lisinopril", "metformin"):
        for horizon in ("180d", "365d"):
            t_p = rep_a.summary[f"{drug}_true_persist_{horizon}"]["mean"]
            g30 = rep_a.summary[f"{drug}_obs_gap30_persist_{horizon}"]["mean"]
            g90 = rep_a.summary[f"{drug}_obs_gap90_persist_{horizon}"]["mean"]
            assert 0.0 <= t_p <= 1.0
            assert 0.0 <= g30 <= 1.0
            assert 0.0 <= g90 <= 1.0
            assert g90 >= g30

    for sw in ("acei_to_arb", "warfarin_to_doac"):
        t_sw = rep_a.summary[f"{sw}_true_switch_rate"]["mean"]
        o_sw = rep_a.summary[f"{sw}_obs_switch_rate"]["mean"]
        assert 0.0 <= t_sw <= 1.0
        assert 0.0 <= o_sw <= 1.0
        # Switch window [from_stop - 30d, from_stop + 90d] prevents background inflation
        assert o_sw <= t_sw + 1e-9

    # BenchmarkReport strict JSON and Markdown serialization
    report = BenchmarkReport(
        dgp_version=PINNED_DGP_VERSION,
        omopsim_version=osim.__version__,
        suites=(rep_a,),
        total_elapsed_seconds=rep_a.elapsed_seconds,
    )
    payload = json.loads(report.to_json())
    assert payload["dgp_version"] == 3
    assert payload["omopsim_version"] == osim.__version__
    assert len(payload["suites"]) == 1
    assert payload["suites"][0]["suite"] == "dus"

    md = render_markdown(report)
    assert "## Suite: `dus`" in md
    assert "| Metric | Mean | SD | 95% CI | Seeds |" in md
    assert "`acei_to_arb_switch_rate_bias`" in md


def test_run_suite_cli_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "bench_out"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.run_suite",
            "--suite",
            "plp,dus",
            "--seeds",
            "42",
            "--n",
            "800",
            "--out-dir",
            str(out_dir),
        ],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "dgp_version=3" in proc.stdout
    assert "## Suite: `plp`" in proc.stdout
    assert "## Suite: `dus`" in proc.stdout

    json_path = out_dir / "benchmark_report.json"
    md_path = out_dir / "benchmark_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dgp_version"] == 3
    assert [s["suite"] for s in payload["suites"]] == ["plp", "dus"]
    for suite_payload in payload["suites"]:
        assert suite_payload["dgp_version"] == 3
        assert suite_payload["n"] == 800
        assert suite_payload["seeds"] == [42]

    md_text = md_path.read_text(encoding="utf-8")
    assert md_text == proc.stdout


def test_sccs_short_gap_not_merged_excl_subtraction_and_dynamic_bracket() -> None:
    # 1. Real simulation with exposure_min_gap_days=14 (< 30d drug_era persistence window):
    #    drug_exposure preserves all distinct exposures while drug_era merges them.
    sccs_cfg = osim.SccsScenarioConfig(
        enabled=True,
        true_irr=3.0,
        exposure_annual_rate=2.0,
        baseline_outcome_annual_rate=0.015,
        exposure_duration_days=10,
        exposure_min_gap_days=14,
        risk_window_start_days=1,
        risk_window_end_days=14,
    )
    sim = osim.Simulation(
        population=osim.Population(n=1_200, calendar=("2019-01-01", "2022-12-31")),
        clinical=osim.ClinicalModel.general_population(
            background_cloud_size=0, negative_control_count=0, sccs=sccs_cfg
        ),
        site=osim.SiteProfile.preset("linked"),
        dgp_version=3,
        seed=77,
    )
    with sim.generate(oracle=True) as run:
        assert run.oracle is not None
        truth = run.oracle.true_irr()
        con = run.to_duckdb(":memory:", materialize=False)
        try:
            n_exp = con.execute(
                f"SELECT COUNT(*) FROM drug_exposure de "
                f"JOIN concept_ancestor ca ON ca.descendant_concept_id = de.drug_concept_id "
                f"WHERE ca.ancestor_concept_id = {truth.exposure_ingredient_concept_id}"
            ).fetchone()
            n_era = con.execute(
                f"SELECT COUNT(*) FROM drug_era "
                f"WHERE drug_concept_id = {truth.exposure_ingredient_concept_id}"
            ).fetchone()
            assert n_exp is not None and n_era is not None
            assert int(n_exp[0]) > int(n_era[0])

            est = fit_conditional_poisson_sccs(
                con,
                exposure_ingredient_id=truth.exposure_ingredient_concept_id,
                outcome_concept_id=truth.outcome_concept_id,
                risk_window_days=(1, 14),
            )
            assert math.isfinite(est.irr)
            assert 1.5 <= est.irr <= 5.5
        finally:
            con.close()

    # 2. Synthetic DuckDB test: overlapping excl_merged subtracted from exp_merged
    #    so causal-window events NEVER leak into pre-exposure diagnostics.
    con = duckdb.connect(":memory:")
    try:
        con.execute(
            """
            CREATE TABLE concept_ancestor (
                ancestor_concept_id INTEGER,
                descendant_concept_id INTEGER
            );
            INSERT INTO concept_ancestor VALUES (100, 101);
            CREATE TABLE observation_period (
                person_id BIGINT,
                observation_period_start_date DATE,
                observation_period_end_date DATE
            );
            INSERT INTO observation_period VALUES (1, DATE '2020-01-01', DATE '2020-12-31');
            CREATE TABLE drug_exposure (
                person_id BIGINT,
                drug_concept_id INTEGER,
                drug_exposure_start_date DATE
            );
            -- Exposure 1 at day 100 (2020-04-10) -> causal window [101, 128]
            -- Exposure 2 at day 125 (2020-05-05) -> pre-exposure [-14, -1] = [111, 124]
            -- overlaps exposure 1's causal window completely!
            INSERT INTO drug_exposure VALUES
                (1, 101, DATE '2020-04-10'),
                (1, 101, DATE '2020-05-05');
            CREATE TABLE condition_occurrence (
                person_id BIGINT,
                condition_concept_id INTEGER,
                condition_start_date DATE
            );
            -- Event on 2020-04-25 is inside BOTH exp1 causal window AND exp2 pre-exposure!
            -- Plus 1 unexposed event on 2020-02-01.
            INSERT INTO condition_occurrence VALUES
                (1, 999, DATE '2020-04-25'),
                (1, 999, DATE '2020-02-01');
            """
        )
        res_pre = fit_conditional_poisson_sccs(
            con,
            exposure_ingredient_id=100,
            outcome_concept_id=999,
            risk_window_days=(-14, -1),
            exclude_window_days=(1, 28),
        )
        # Causal-window event on 2020-04-25 must be excluded, NOT counted as exposed!
        assert res_pre.events_exposed == 0
        assert res_pre.events_unexposed == 1
        assert res_pre.irr == 0.0

        # 3. Dynamic bracket expansion when log(d1/d0) is tiny and root lies outside [-20, 20]
        con.execute(
            "DELETE FROM observation_period; "
            "DELETE FROM drug_exposure; "
            "DELETE FROM condition_occurrence;"
        )
        con.execute(
            """
            INSERT INTO observation_period VALUES
                (1, DATE '1900-01-01', DATE '2020-12-31'),
                (2, DATE '1900-01-01', DATE '2020-12-31');
            INSERT INTO drug_exposure VALUES
                (1, 101, DATE '2020-06-01'),
                (2, 101, DATE '2020-06-01');
            INSERT INTO condition_occurrence VALUES
                (1, 999, DATE '2020-06-02'),
                (2, 999, DATE '2020-06-02'),
                (2, 999, DATE '2020-01-01');
            """
        )
        # With risk_window=(1,1) -> d1=1, d0~44194 -> log(d1/d0) ~ -10.7; verify finite MLE
        res_ext = fit_conditional_poisson_sccs(
            con,
            exposure_ingredient_id=100,
            outcome_concept_id=999,
            risk_window_days=(1, 1),
        )
        assert math.isfinite(res_ext.log_irr)
        assert res_ext.irr > 10_000.0
    finally:
        con.close()


def test_audit_regressions_sccs_network_phenotype_dus_and_dqd(tmp_path: Path) -> None:
    # 1. P0-6: Exact 1D conditional Poisson MLE eliminates Simpson's paradox in pooled rate ratio
    # Case 1: T_in=10, T_out=100, y_in=1, y_out=10 (true theta=1.0, low rate)
    # Case 2: T_in=100, T_out=10, y_in=100, y_out=10 (true theta=1.0, 10x higher rate)
    # Pooled RR = (101/110) / (20/110) = 5.05 (severely biased!), exact conditional MLE == 1.0!
    mle_theta = _solve_conditional_poisson_irr(
        [(11, math.log(10.0 / 100.0)), (110, math.log(100.0 / 10.0))],
        total_y_in=101,
        total_n=121,
    )
    assert mle_theta == pytest.approx(1.0, rel=1e-9)
    assert _solve_conditional_poisson_irr([], 0, 0) is None
    assert _solve_conditional_poisson_irr([(5, 0.0)], 0, 5) == 0.0
    assert _solve_conditional_poisson_irr([(5, 0.0)], 5, 5) == math.inf

    # 2. P1-9: Disjoint/sub-interval oracle SCCS excludes remaining active causal risk days
    sccs_dir = tmp_path / "sccs_p19"
    sccs_cfg = osim.SccsScenarioConfig.clean(
        true_irr=4.0,
        exposure_annual_rate=1.0,
        baseline_outcome_annual_rate=0.02,
        risk_window_days=(1, 28),
    )
    with osim.Simulation(
        population=osim.Population(n=800, calendar=("2019-01-01", "2022-12-31")),
        clinical=osim.ClinicalModel.general_population(
            background_cloud_size=0, negative_control_count=0, sccs=sccs_cfg
        ),
        site=osim.SiteProfile.preset("linked"),
        dgp_version=3,
        seed=13,
    ).generate(sccs_dir, oracle=True) as run:
        rep_sub = compute_true_irr(run.parquet_dir / "oracle", risk_window_days=(1, 14))
        rep_pre = compute_true_irr(run.parquet_dir / "oracle", risk_window_days=(-14, -1))
        assert rep_sub.true_irr == 4.0
        assert rep_sub.empirical_biological_irr is not None
        assert rep_sub.empirical_biological_irr > 1.8
        assert rep_pre.true_irr == 1.0
        assert rep_pre.empirical_biological_irr is not None
        assert 0.2 <= rep_pre.empirical_biological_irr <= 2.5

    # 3. P0-9, P2-9, P2-16: NetworkSimulation random_effects, offsets, strict bools, superpop
    net_afib = osim.NetworkSimulation.random_effects(
        k=3, pathway="afib_stroke", mu=-0.55, tau2=0.04, n_per_site=50, seed=5
    )
    sp = net_afib.superpopulation_params
    assert sp is not None
    assert sp["scale"] == "log_hr"
    assert sp["target"] == "warfarin"
    assert sp["comparator"] == "no_anticoag"
    assert _extract_superpopulation(sp, "stroke", "risk_difference", "warfarin", "no_anticoag") == (
        None,
        None,
    )
    assert _extract_superpopulation(sp, "stroke", "log_hr", "warfarin", "none") == (-0.55, 0.04)
    assert _extract_superpopulation(sp, "stroke", "log_hr", "no_anticoag", "warfarin") == (
        0.55,
        0.04,
    )
    mu_dn, tau2_dn = _extract_superpopulation(sp, "stroke", "log_hr", "apixaban", "unexposed")
    assert mu_dn == pytest.approx(-0.65) and tau2_dn == pytest.approx(0.04)
    assert _extract_superpopulation(sp, "stroke", "log_hr", "doac", "warfarin") == (-0.10, 0.0)
    assert _extract_superpopulation(sp, "stroke", "log_hr", "omeprazole", "no_ppi") == (None, None)

    net_gi = osim.NetworkSimulation.random_effects(
        k=3, pathway="oa_nsaid_gibleed", mu=-0.35, tau2=0.02, n_per_site=50, seed=6
    )
    sp_gi = net_gi.superpopulation_params
    assert sp_gi is not None
    assert sp_gi["target"] == "celecoxib" and sp_gi["comparator"] == "non_selective_nsaid"
    assert _extract_superpopulation(sp_gi, "gi_bleed", "log_hr", "celecoxib", "diclofenac") == (
        -0.35,
        0.02,
    )
    mu_cn, tau2_cn = _extract_superpopulation(sp_gi, "gi_bleed", "log_hr", "celecoxib", "no_nsaid")
    assert mu_cn == pytest.approx(0.40) and tau2_cn == pytest.approx(0.02)
    assert _extract_superpopulation(sp_gi, "gi_bleed", "log_hr", "omeprazole", "no_ppi") == (
        None,
        None,
    )

    # P2-9: Preserve population.person_id_offset when site.person_id_offset is None; reject conflict
    base_site = osim.NetworkSite.archetype("eu_gp", n=40, background_cloud_size=0)
    pop_with_offset = replace(base_site.population, person_id_offset=5_000)
    preserved_site = replace(base_site, site_id="s_pres", population=pop_with_offset)
    net_pres = osim.NetworkSimulation(sites=(preserved_site,), population_mode="independent")
    assert net_pres.build_simulations()["s_pres"].population.person_id_offset == 5_000
    with pytest.raises(SpecificationError, match="conflicting"):
        osim.NetworkSite(
            site_id="s_bad",
            population=pop_with_offset,
            clinical=base_site.clinical,
            site=base_site.site,
            person_id_offset=9_000,
        )

    # P2-16: Strict boolean parsing rejects "false" string coercion
    bad_cfg = net_pres.to_config_dict()
    bad_cfg["allow_int64_keys"] = "false"
    with pytest.raises(SpecificationError, match="bool"):
        osim.NetworkSimulation.from_config(bad_cfg)

    # 4. P1-8 & P2-5: Non-PH/HTE sites work on RD, dead-at-index filtered, zero-SE site guarded
    hte_clin = osim.ClinicalModel.general_population(
        background_cloud_size=0,
        negative_control_count=0,
        causal_scenario=osim.CausalScenarioConfig(
            enabled=True,
            pathway="oa_nsaid_gibleed",
            early_log_hr=-0.5,
            late_log_hr=-0.1,
            changepoint_days=90,
            hte_age_slope=0.1,
        ),
    )
    hte_s1 = replace(base_site, site_id="s1", clinical=hte_clin)
    hte_s2 = replace(base_site, site_id="s2", clinical=hte_clin)
    hte_net = osim.NetworkSimulation(sites=(hte_s1, hte_s2), seed=19)
    with hte_net.generate(tmp_path / "hte_net", oracle=True) as nrun:
        assert nrun.oracle is not None
        p1 = nrun["s1"].oracle.person_table()  # type: ignore[union-attr]
        p2 = nrun["s2"].oracle.person_table()  # type: ignore[union-attr]
        pids1 = p1["person_id"].to_pylist()
        deaths1 = p1["true_death_date"].to_pylist()
        alive1 = [int(p) for p, d in zip(pids1, deaths1, strict=True) if d is None][:10]
        dead1 = [
            (int(p), d)
            for p, d in zip(pids1, deaths1, strict=True)
            if d is not None and d < date(2024, 1, 1)
        ]
        pids2 = p2["person_id"].to_pylist()
        deaths2 = p2["true_death_date"].to_pylist()
        alive2 = [int(p) for p, d in zip(pids2, deaths2, strict=True) if d is None][:1]

        # Test dead-at-index invariance & 1-patient site inverse_variance guard (P2-5)
        coh_clean = {
            "s1": {"person_id": alive1, "cohort_start_date": ["2024-01-01"] * len(alive1)},
            "s2": {"person_id": alive2, "cohort_start_date": ["2024-01-01"]},
        }
        rep_clean = nrun.oracle.network_true_effect(
            outcome="gi_bleed",
            target="celecoxib",
            comparator="non_selective_nsaid",
            cohorts_by_site=coh_clean,
            scale="risk_difference",
            weighting="inverse_variance",
        )
        assert all(s.structural_log_hr is None for s in rep_clean.per_site)
        # s2 has n=1 (se=0.0): must fall back to cohort_size (10/11 vs 1/11), NOT 1e12 weight!
        w_by_site = {s.site_id: s.weight for s in rep_clean.per_site}
        assert w_by_site["s1"] == pytest.approx(len(alive1) / (len(alive1) + 1.0))
        assert w_by_site["s2"] == pytest.approx(1.0 / (len(alive1) + 1.0))

        if dead1:
            coh_with_dead = {
                "s1": {
                    "person_id": [*alive1, dead1[0][0]],
                    "cohort_start_date": ["2024-01-01"] * (len(alive1) + 1),
                },
                "s2": coh_clean["s2"],
            }
            rep_dead = nrun.oracle.network_true_effect(
                outcome="gi_bleed",
                target="celecoxib",
                comparator="non_selective_nsaid",
                cohorts_by_site=coh_with_dead,
                scale="risk_difference",
                weighting="cohort_size",
            )
            assert rep_dead.per_site[0].n_cohort == len(alive1)
            assert rep_dead.per_site[0].effect == pytest.approx(rep_clean.per_site[0].effect)

    # 5. P2-4 & P3-1: Direct evaluate_phenotype with negative_control:30, unobserved death,
    #    and DUS by_ingredient excluding background Losartan
    sim_nc = osim.Simulation(
        population=osim.Population(n=400, calendar=("2018-01-01", "2023-12-31")),
        clinical=osim.ClinicalModel.general_population(
            background_cloud_size=0,
            negative_control_count=35,
            drug_utilization=osim.DrugUtilizationConfig.none(),
        ),
        site=osim.SiteProfile.preset("claims"),
        dgp_version=3,
        seed=31,
    )
    with sim_nc.generate(tmp_path / "nc_dus", oracle=True) as run:
        assert run.oracle is not None
        oracle_dir = run.parquet_dir / "oracle"
        rep_nc30 = evaluate_phenotype(
            oracle_dir,
            run.oracle.spec_json(),
            {"person_id": [1], "cohort_start_date": ["2020-01-01"]},
            "negative_control:30",
            bootstrap_samples=0,
        )
        assert rep_nc30.condition_name == "negative_control:30"
        assert rep_nc30.condition_concept_id == run.oracle.negative_control_concepts()[30]

        # Claims misses outpatient deaths -> unobserved_true_cases > 0 when cdm/death exists
        rep_death = evaluate_phenotype(
            oracle_dir,
            run.oracle.spec_json(),
            {"person_id": [], "cohort_start_date": []},
            "death",
            mode="person_prevalent",
            bootstrap_samples=0,
        )
        assert rep_death.overall.unobserved_true_cases > 0

        # DUS disabled -> zero background/background_drug leakage and zero DUS switch rate
        dus_rep = run.oracle.true_drug_utilization()
        tx_tbl = run.oracle.treatment_table()
        non_bg_ings = {
            int(ing)
            for pw, ing in zip(
                tx_tbl["pathway"].to_pylist(),
                tx_tbl["ingredient_concept_id"].to_pylist(),
                strict=True,
            )
            if pw not in ("background", "background_drug")
        }
        ing_ids = {r.ingredient_concept_id for r in dus_rep.by_ingredient}
        assert ing_ids == non_bg_ings
        assert all(
            s.switch_rate == 0.0 for s in dus_rep.switches if s.name != "t2dm_second_line_addon"
        )

    # 6. P2-11: validate_duckdb catches newly added DQD checks
    sim_val = osim.Simulation(
        population=osim.Population(n=120, calendar=("2018-01-01", "2021-12-31")),
        clinical=osim.ClinicalModel.general_population(
            background_cloud_size=0, negative_control_count=0
        ),
        site=osim.SiteProfile.preset("ehr").with_inpatient(osim.InpatientConfig.realistic()),
        dgp_version=3,
        seed=44,
    )
    with sim_val.generate(tmp_path / "dqd_chk", oracle=False) as run:
        con = run.to_duckdb(":memory:", materialize=True)
        try:
            rep_ok = validate_duckdb(con)
            check_names = {c.name for c in rep_ok.checks}
            assert "plausible_after_death" in check_names
            assert "standard_concepts_valid" in check_names

            # Inject >60d post-death drug_exposure_end_date -> plausible_after_death fails
            d_row = con.execute("SELECT person_id, death_date FROM death LIMIT 1").fetchone()
            if d_row is not None:
                dpid, ddate = d_row
                con.execute(
                    "UPDATE drug_exposure SET drug_exposure_end_date = ?::DATE + INTERVAL '90 DAY' "
                    "WHERE person_id = ?",
                    [ddate, dpid],
                )
                rep_bad = validate_duckdb(con)
                pad = next(c for c in rep_bad.checks if c.name == "plausible_after_death")
                assert not pad.passed
                assert pad.violations >= 1
        finally:
            con.close()
