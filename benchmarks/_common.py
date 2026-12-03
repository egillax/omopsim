"""Shared statistical helpers, report dataclasses, and renderers for M5-B benchmarks.

All benchmark suites are pinned to ``PINNED_DGP_VERSION = 2`` (keyed per-feature RNG
substreams) and report repeated-seed point estimates, 95% confidence intervals,
calibration diagnostics, and Oracle regret using pure ``numpy`` and ``scipy``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

PINNED_DGP_VERSION: Literal[2] = 2
_Z_95: float = float(norm.ppf(0.975))

__all__ = [
    "PINNED_DGP_VERSION",
    "BenchmarkReport",
    "PoissonIrrResult",
    "RidgeLogisticModel",
    "SeedMetric",
    "SuiteSummary",
    "aggregate_metric",
    "auroc",
    "brier",
    "calibration_intercept_slope",
    "eo_ratio",
    "fit_iptw_poisson_log_rr",
    "fit_ridge_logistic",
    "normalize_seeds",
    "render_markdown",
    "summarize_seed_metrics",
]


def _json_safe_float(value: float) -> float | None:
    """Return ``value`` as a JSON-safe float, or ``None`` if non-finite."""
    f = float(value)
    return f if math.isfinite(f) else None


def _json_safe_mapping(mapping: dict[str, float]) -> dict[str, float | None]:
    return {k: _json_safe_float(v) for k, v in mapping.items()}


def normalize_seeds(seeds: Sequence[int]) -> tuple[int, ...]:
    """Validate and normalize a non-empty sequence of non-negative integer seeds."""
    if not seeds:
        raise ValueError("seeds must be a non-empty sequence of non-negative integers")
    out: list[int] = []
    for raw in seeds:
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(f"Each seed must be a non-negative integer, got {raw!r}")
        out.append(int(raw))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class SeedMetric:
    """Single-seed benchmark result for one simulation realization."""

    seed: int
    n: int
    fingerprint: str
    dgp_version: int
    metrics: dict[str, float]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this per-seed result to a strict JSON-compatible dictionary."""
        return {
            "seed": self.seed,
            "n": self.n,
            "fingerprint": self.fingerprint,
            "dgp_version": self.dgp_version,
            "metrics": _json_safe_mapping(self.metrics),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class SuiteSummary:
    """Aggregated repeated-seed summary for a single benchmark suite."""

    suite: str
    description: str
    dgp_version: int
    n: int
    seeds: tuple[int, ...]
    summary: dict[str, dict[str, float]]
    per_seed: tuple[SeedMetric, ...]
    elapsed_seconds: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this suite summary to a strict JSON-compatible dictionary."""
        return {
            "suite": self.suite,
            "description": self.description,
            "dgp_version": self.dgp_version,
            "n": self.n,
            "seeds": list(self.seeds),
            "elapsed_seconds": _json_safe_float(self.elapsed_seconds),
            "config": dict(self.config),
            "summary": {k: _json_safe_mapping(v) for k, v in self.summary.items()},
            "per_seed": [row.to_dict() for row in self.per_seed],
        }


@dataclass(frozen=True, slots=True)
class BenchmarkReport:
    """Top-level benchmark report across one or more ``dgp_version``-pinned suites."""

    dgp_version: int
    omopsim_version: str
    suites: tuple[SuiteSummary, ...]
    total_elapsed_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete benchmark report to a strict JSON-compatible dictionary."""
        return {
            "dgp_version": self.dgp_version,
            "omopsim_version": self.omopsim_version,
            "total_elapsed_seconds": _json_safe_float(self.total_elapsed_seconds),
            "suites": [s.to_dict() for s in self.suites],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render the complete report as strict RFC-8259 JSON (no ``NaN``/``Infinity``)."""
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False) + "\n"

    def to_markdown(self) -> str:
        """Render the complete report as GitHub-Flavored Markdown tables."""
        return render_markdown(self)


def aggregate_metric(values: Sequence[float]) -> dict[str, float]:
    """Compute mean, sample SD, and 95% Student-t CI across repeated seeds.

    Non-finite values are excluded before aggregation. When only one finite seed is
    available, ``sd`` is ``0.0`` and the 95% CI collapses to ``[mean, mean]``.

    Args:
        values: Sequence of per-seed scalar metric values.

    Returns:
        Dictionary with keys ``mean``, ``sd``, ``ci_95_low``, ``ci_95_high``, and
        ``n_seeds``.
    """
    finite = [float(v) for v in values if math.isfinite(float(v))]
    k = len(finite)
    if k == 0:
        nan = float("nan")
        return {
            "mean": nan,
            "sd": nan,
            "ci_95_low": nan,
            "ci_95_high": nan,
            "n_seeds": 0.0,
        }
    arr = np.asarray(finite, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if k == 1:
        return {
            "mean": mean_val,
            "sd": 0.0,
            "ci_95_low": mean_val,
            "ci_95_high": mean_val,
            "n_seeds": 1.0,
        }
    sd_val = float(np.std(arr, ddof=1))
    se_val = sd_val / math.sqrt(k)
    t_crit = float(student_t.ppf(0.975, df=k - 1))
    half_width = t_crit * se_val
    return {
        "mean": mean_val,
        "sd": sd_val,
        "ci_95_low": mean_val - half_width,
        "ci_95_high": mean_val + half_width,
        "n_seeds": float(k),
    }


def summarize_seed_metrics(per_seed: Sequence[SeedMetric]) -> dict[str, dict[str, float]]:
    """Aggregate every metric key observed across ``per_seed`` results."""
    keys: list[str] = []
    seen: set[str] = set()
    for row in per_seed:
        for k in row.metrics:
            if k not in seen:
                seen.add(k)
                keys.append(k)
    return {
        key: aggregate_metric([row.metrics.get(key, float("nan")) for row in per_seed])
        for key in keys
    }


def _fmt_num(val: float) -> str:
    if not math.isfinite(val):
        return "n/a"
    return f"{val:.4f}"


def render_markdown(report: BenchmarkReport) -> str:
    """Render a :class:`BenchmarkReport` as readable GitHub-Flavored Markdown tables."""
    lines: list[str] = [
        f"# omopsim Benchmark Report (`dgp_version={report.dgp_version}`)",
        "",
        f"- **omopsim version**: `{report.omopsim_version}`",
        f"- **Pinned DGP version**: `{report.dgp_version}`",
        f"- **Suites**: {', '.join(s.suite for s in report.suites)}",
        f"- **Total runtime**: `{report.total_elapsed_seconds:.2f}s`",
        "",
    ]

    for suite in report.suites:
        seeds_str = ", ".join(str(s) for s in suite.seeds)
        lines.extend(
            [
                f"## Suite: `{suite.suite}`",
                "",
                suite.description,
                "",
                f"- **n**: `{suite.n:,d}` | **seeds**: `[{seeds_str}]` | "
                f"**dgp_version**: `{suite.dgp_version}` | "
                f"**elapsed**: `{suite.elapsed_seconds:.2f}s`",
                "",
                "| Metric | Mean | SD | 95% CI | Seeds |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for metric_name, stats in suite.summary.items():
            ci_str = f"[{_fmt_num(stats['ci_95_low'])}, {_fmt_num(stats['ci_95_high'])}]"
            n_seeds_int = round(stats["n_seeds"])
            lines.append(
                f"| `{metric_name}` | {_fmt_num(stats['mean'])} | "
                f"{_fmt_num(stats['sd'])} | {ci_str} | {n_seeds_int} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def auroc(
    y: Sequence[float] | NDArray[Any],
    p: Sequence[float] | NDArray[Any],
) -> float:
    """Compute exact tie-aware AUROC via the Mann-Whitney U rank statistic."""
    y_arr = np.asarray(y, dtype=np.float64) > 0.5
    p_arr = np.asarray(p, dtype=np.float64)
    if y_arr.shape != p_arr.shape or y_arr.size == 0:
        return float("nan")
    n_pos = int(np.sum(y_arr))
    n_neg = int(y_arr.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = np.asarray(rankdata(p_arr, method="average"), dtype=np.float64)
    u_stat = float(np.sum(ranks[y_arr])) - n_pos * (n_pos + 1) / 2.0
    return u_stat / float(n_pos * n_neg)


def brier(
    y: Sequence[float] | NDArray[Any],
    p: Sequence[float] | NDArray[Any],
) -> float:
    """Compute the mean squared probability error (Brier score)."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if y_arr.shape != p_arr.shape or y_arr.size == 0:
        return float("nan")
    return float(np.mean((y_arr - p_arr) ** 2))


def eo_ratio(
    y: Sequence[float] | NDArray[Any],
    p: Sequence[float] | NDArray[Any],
) -> float:
    """Compute Expected-to-Observed event ratio ``mean(p) / mean(y)``."""
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if y_arr.shape != p_arr.shape or y_arr.size == 0:
        return float("nan")
    obs_mean = float(np.mean(y_arr))
    if obs_mean <= 0.0:
        return float("nan")
    return float(np.mean(p_arr)) / obs_mean


def calibration_intercept_slope(
    y: Sequence[float] | NDArray[Any],
    p: Sequence[float] | NDArray[Any],
) -> tuple[float, float]:
    """Fit Cox logistic recalibration ``logit(P(Y=1)) = intercept + slope * logit(p)``.

    Args:
        y: Binary realized outcomes (``0``/``1``).
        p: Predicted event probabilities in ``(0, 1)``.

    Returns:
        Tuple ``(intercept, slope)`` where ideal calibration corresponds to ``(0.0, 1.0)``.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    p_arr = np.asarray(p, dtype=np.float64)
    if y_arr.shape != p_arr.shape or y_arr.size == 0:
        return (float("nan"), float("nan"))
    n_pos = int(np.sum(y_arr > 0.5))
    if n_pos == 0 or n_pos == y_arr.size:
        return (float("nan"), float("nan"))

    p_clip = np.clip(p_arr, 1e-6, 1.0 - 1e-6)
    lp = np.log(p_clip / (1.0 - p_clip))
    if float(np.std(lp)) < 1e-12:
        return (float("nan"), float("nan"))

    def obj_and_grad(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        alpha = float(params[0])
        beta = float(params[1])
        eta = alpha + beta * lp
        loss = float(np.sum(np.logaddexp(0.0, eta) - y_arr * eta)) + 1e-8 * (
            alpha * alpha + (beta - 1.0) ** 2
        )
        prob = expit(eta)
        diff = prob - y_arr
        g_alpha = float(np.sum(diff)) + 2e-8 * alpha
        g_beta = float(np.sum(diff * lp)) + 2e-8 * (beta - 1.0)
        return loss, np.array([g_alpha, g_beta], dtype=np.float64)

    res = minimize(
        obj_and_grad,
        x0=np.array([0.0, 1.0], dtype=np.float64),
        method="BFGS",
        jac=True,
    )
    if not np.all(np.isfinite(res.x)):
        return (float("nan"), float("nan"))
    return (float(res.x[0]), float(res.x[1]))


@dataclass(frozen=True, slots=True)
class RidgeLogisticModel:
    """Standardized L2-regularized logistic regression model (pure numpy/scipy)."""

    coef: NDArray[np.float64]
    intercept: float
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]

    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict event probabilities ``P(Y=1 | X)`` on a 2D feature matrix."""
        x_arr = np.asarray(x, dtype=np.float64)
        x_std = (x_arr - self.mean) / self.scale
        eta = x_std @ self.coef + self.intercept
        return np.asarray(expit(eta), dtype=np.float64)


def fit_ridge_logistic(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    l2: float = 1.0,
    sample_weight: NDArray[np.float64] | None = None,
) -> RidgeLogisticModel:
    """Fit an L2-penalized logistic regression model using ``scipy.optimize.minimize``.

    Features are standardized on the training matrix; the intercept is unpenalized and
    feature weights carry penalty ``0.5 * l2 * ||w||_2^2``.

    Args:
        x: 2D training design matrix of shape ``(n_samples, n_features)``.
        y: 1D binary target vector of shape ``(n_samples,)``.
        l2: Non-negative L2 regularization strength (default ``1.0``).
        sample_weight: Optional non-negative 1D sample weights of shape ``(n_samples,)``.

    Returns:
        Fitted :class:`RidgeLogisticModel`.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix x, got shape {x_arr.shape}")
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(f"Shape mismatch: x={x_arr.shape}, y={y_arr.shape}")
    if not math.isfinite(l2) or l2 < 0.0:
        raise ValueError(f"l2 must be finite and >= 0, got {l2}")

    if sample_weight is None:
        w_s = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_s = np.asarray(sample_weight, dtype=np.float64)
        if w_s.ndim != 1 or w_s.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Shape mismatch: sample_weight={w_s.shape}, y={y_arr.shape}")
        if np.any(~np.isfinite(w_s)) or np.any(w_s < 0.0):
            raise ValueError("sample_weight must be finite and non-negative")

    w_total = float(np.sum(w_s))
    if w_total <= 0.0:
        raise ValueError("Sum of sample_weight must be strictly positive")

    n_features = x_arr.shape[1]
    mean = np.mean(x_arr, axis=0)
    raw_scale = np.std(x_arr, axis=0)
    scale = np.where(raw_scale > 1e-12, raw_scale, 1.0)
    x_std = (x_arr - mean) / scale

    p_bar = float(np.clip(float(np.sum(w_s * y_arr)) / w_total, 1e-5, 1.0 - 1e-5))
    init_b = math.log(p_bar / (1.0 - p_bar))
    x0 = np.zeros(n_features + 1, dtype=np.float64)
    x0[-1] = init_b

    def obj_and_grad(params: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        w = params[:-1]
        b = float(params[-1])
        eta = x_std @ w + b
        loss = float(np.sum(w_s * (np.logaddexp(0.0, eta) - y_arr * eta))) + 0.5 * l2 * float(
            np.dot(w, w)
        )
        diff = w_s * (expit(eta) - y_arr)
        grad = np.empty_like(params)
        grad[:-1] = x_std.T @ diff + l2 * w
        grad[-1] = float(np.sum(diff))
        return loss, grad

    res = minimize(obj_and_grad, x0=x0, method="L-BFGS-B", jac=True)
    w_hat = np.asarray(res.x[:-1], dtype=np.float64)
    b_hat = float(res.x[-1])
    return RidgeLogisticModel(coef=w_hat, intercept=b_hat, mean=mean, scale=scale)


@dataclass(frozen=True, slots=True)
class PoissonIrrResult:
    """Weighted Poisson incidence-rate-ratio estimate with Huber-White sandwich SE."""

    log_rr: float
    se_log_rr: float
    irr: float
    ci_95_low: float
    ci_95_high: float
    events_treated: float
    events_comparator: float
    pt_treated: float
    pt_comparator: float


def fit_iptw_poisson_log_rr(
    treated: Sequence[float] | NDArray[Any],
    events: Sequence[float] | NDArray[Any],
    person_time: Sequence[float] | NDArray[Any],
    weights: Sequence[float] | NDArray[Any] | None = None,
) -> PoissonIrrResult:
    """Estimate a weighted Poisson log-IRR and robust Huber-White sandwich 95% CI.

    For the saturated two-arm log-linear Poisson model
    ``log E[Y_i] = log(PT_i) + beta_0 + beta_1 * A_i`` with weights ``w_i``, the weighted
    MLE has the exact closed-form rate ratio and exact per-arm Huber-White sandwich
    variance ``Var(log rate_a) = sum_{A=a} w_i^2 (Y_i - rate_a * PT_i)^2 / (sum_{A=a} w_i Y_i)^2``.

    Args:
        treated: Binary arm indicator (``1`` = target/treated, ``0`` = comparator).
        events: Non-negative event counts per person.
        person_time: Strictly positive person-time at risk per person.
        weights: Optional non-negative IPTW weights (defaults to unweighted ``1.0``).

    Returns:
        :class:`PoissonIrrResult` with log-IRR, sandwich SE, IRR, and 95% CI.
    """
    a = np.asarray(treated, dtype=np.float64) > 0.5
    y = np.asarray(events, dtype=np.float64)
    pt = np.asarray(person_time, dtype=np.float64)
    if weights is None:
        w = np.ones_like(y, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    mask = (pt > 0.0) & np.isfinite(pt) & np.isfinite(y) & np.isfinite(w) & (w > 0.0)
    a = a[mask]
    y = y[mask]
    pt = pt[mask]
    w = w[mask]

    m1 = a
    m0 = ~a
    ev1 = float(np.sum(y[m1]))
    ev0 = float(np.sum(y[m0]))
    pt1 = float(np.sum(pt[m1]))
    pt0 = float(np.sum(pt[m0]))

    w_ev1 = float(np.sum(w[m1] * y[m1]))
    w_pt1 = float(np.sum(w[m1] * pt[m1]))
    w_ev0 = float(np.sum(w[m0] * y[m0]))
    w_pt0 = float(np.sum(w[m0] * pt[m0]))

    if w_ev1 <= 0.0 or w_ev0 <= 0.0 or w_pt1 <= 0.0 or w_pt0 <= 0.0:
        nan = float("nan")
        return PoissonIrrResult(
            log_rr=nan,
            se_log_rr=nan,
            irr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            events_treated=ev1,
            events_comparator=ev0,
            pt_treated=pt1,
            pt_comparator=pt0,
        )

    rate1 = w_ev1 / w_pt1
    rate0 = w_ev0 / w_pt0
    log_rr = math.log(rate1 / rate0)

    resid1 = y[m1] - rate1 * pt[m1]
    resid0 = y[m0] - rate0 * pt[m0]
    var1 = float(np.sum((w[m1] * resid1) ** 2)) / (w_ev1 * w_ev1)
    var0 = float(np.sum((w[m0] * resid0) ** 2)) / (w_ev0 * w_ev0)
    se_log_rr = math.sqrt(max(var1 + var0, 0.0))

    ci_lo = math.exp(log_rr - _Z_95 * se_log_rr)
    ci_hi = math.exp(log_rr + _Z_95 * se_log_rr)
    return PoissonIrrResult(
        log_rr=log_rr,
        se_log_rr=se_log_rr,
        irr=math.exp(log_rr),
        ci_95_low=ci_lo,
        ci_95_high=ci_hi,
        events_treated=ev1,
        events_comparator=ev0,
        pt_treated=pt1,
        pt_comparator=pt0,
    )
