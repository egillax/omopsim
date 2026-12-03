"""M5-B smoke, reproducibility, serialization, and CLI tests for benchmark suites."""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import omopsim as osim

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
    calibration_intercept_slope,
    fit_iptw_poisson_log_rr,
    fit_ridge_logistic,
    render_markdown,
    run_causal_bench,
    run_dus_bench,
    run_phenotype_bench,
    run_plp_bench,
    run_sccs_bench,
)


def _assert_suite_structure(summary: SuiteSummary, *, expected_suite: str, n: int) -> None:
    assert summary.suite == expected_suite
    assert summary.dgp_version == PINNED_DGP_VERSION == 2
    assert summary.n == n
    assert len(summary.per_seed) == len(summary.seeds) >= 1
    assert summary.elapsed_seconds >= 0.0
    assert len(summary.summary) > 0

    for row in summary.per_seed:
        assert row.dgp_version == 2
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


def test_plp_bench_smoke() -> None:
    summary = run_plp_bench(seeds=(42,), n=1_000)
    _assert_suite_structure(summary, expected_suite="plp", n=1_000)

    for prefix in ("ami", "stroke", "mean"):
        m_auc = summary.summary[f"{prefix}_model_auroc"]["mean"]
        o_auc = summary.summary[f"{prefix}_oracle_auroc"]["mean"]
        m_br = summary.summary[f"{prefix}_model_brier"]["mean"]
        o_br = summary.summary[f"{prefix}_oracle_brier"]["mean"]
        assert 0.0 <= m_auc <= 1.0
        assert 0.0 <= o_auc <= 1.0
        assert 0.0 <= m_br <= 1.0
        assert 0.0 <= o_br <= 1.0
        assert summary.summary[f"{prefix}_auroc_regret"]["mean"] == pytest.approx(o_auc - m_auc)
        assert summary.summary[f"{prefix}_brier_regret"]["mean"] == pytest.approx(m_br - o_br)

    assert summary.summary["ami_oracle_eo_ratio"]["mean"] > 0.0
    assert summary.summary["stroke_oracle_eo_ratio"]["mean"] > 0.0


def test_causal_bench_smoke() -> None:
    summary = run_causal_bench(seeds=(42,), n=1_200)
    _assert_suite_structure(summary, expected_suite="causal", n=1_200)

    assert summary.summary["nsaid_gibleed_true_log_hr"]["mean"] == pytest.approx(-0.35, abs=1e-9)
    assert summary.summary["pc_2x_true_log_hr"]["mean"] == pytest.approx(math.log(2.0), abs=1e-9)
    assert summary.summary["nc_n_evaluated"]["mean"] >= 10.0
    assert summary.summary["nc_sd_log_rr"]["mean"] >= 0.0
    for key in (
        "nsaid_gibleed_crude_ci_95_coverage",
        "nsaid_gibleed_iptw_ci_95_coverage",
        "pc_2x_crude_ci_95_coverage",
        "pc_2x_iptw_ci_95_coverage",
        "nc_ci_95_coverage",
    ):
        cov = summary.summary[key]["mean"]
        assert 0.0 <= cov <= 1.0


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

    # BenchmarkReport strict JSON and Markdown serialization
    report = BenchmarkReport(
        dgp_version=PINNED_DGP_VERSION,
        omopsim_version=osim.__version__,
        suites=(rep_a,),
        total_elapsed_seconds=rep_a.elapsed_seconds,
    )
    payload = json.loads(report.to_json())
    assert payload["dgp_version"] == 2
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
    assert "dgp_version=2" in proc.stdout
    assert "## Suite: `plp`" in proc.stdout
    assert "## Suite: `dus`" in proc.stdout

    json_path = out_dir / "benchmark_report.json"
    md_path = out_dir / "benchmark_report.md"
    assert json_path.is_file()
    assert md_path.is_file()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["dgp_version"] == 2
    assert [s["suite"] for s in payload["suites"]] == ["plp", "dus"]
    for suite_payload in payload["suites"]:
        assert suite_payload["dgp_version"] == 2
        assert suite_payload["n"] == 800
        assert suite_payload["seeds"] == [42]

    md_text = md_path.read_text(encoding="utf-8")
    assert md_text == proc.stdout
