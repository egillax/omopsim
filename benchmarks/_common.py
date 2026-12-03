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
from scipy.optimize import brentq, minimize, minimize_scalar
from scipy.special import expit
from scipy.stats import norm, rankdata
from scipy.stats import t as student_t

PINNED_DGP_VERSION: Literal[2] = 2
_Z_95: float = float(norm.ppf(0.975))

__all__ = [
    "PINNED_DGP_VERSION",
    "BenchmarkReport",
    "CalibratedEffectResult",
    "EmpiricalNullResult",
    "GbdtLogisticModel",
    "PoissonIrrResult",
    "RidgeLogisticModel",
    "SeedMetric",
    "StratifiedCoxResult",
    "SuiteSummary",
    "aggregate_metric",
    "auroc",
    "brier",
    "calibrate_log_effect",
    "calibration_intercept_slope",
    "covariate_balance_smd",
    "eo_ratio",
    "fit_empirical_null",
    "fit_gbdt_logistic",
    "fit_iptw_poisson_log_rr",
    "fit_ridge_logistic",
    "fit_stratified_cox_log_hr",
    "match_propensity_scores",
    "normalize_seeds",
    "preference_score_equipoise",
    "render_markdown",
    "stratify_propensity_scores",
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


@dataclass(frozen=True, slots=True)
class StratifiedCoxResult:
    """Binary-treatment (stratified) Cox proportional hazards estimate."""

    log_hr: float
    se_log_hr: float
    hr: float
    ci_95_low: float
    ci_95_high: float
    events_treated: int
    events_comparator: int
    n_treated: int
    n_comparator: int
    n_informative_strata: int


def fit_stratified_cox_log_hr(
    treated: Sequence[float] | NDArray[Any],
    time: Sequence[float] | NDArray[Any],
    event: Sequence[float] | NDArray[Any],
    strata: Sequence[int] | NDArray[Any] | None = None,
    *,
    ties: Literal["breslow", "efron"] = "breslow",
) -> StratifiedCoxResult:
    """Fit a binary-treatment (optionally stratified) Cox PH model via exact partial MLE.

    Uses a vectorized ``O(N log N)`` risk-set reduction across arbitrary numbers of strata
    (from unstratified crude Cox and PS-decile stratification up to tens of thousands of
    1:1 PS-matched pairs). Default ``ties="breslow"`` matches ``Cyclops`` / ``CohortMethod``;
    ``ties="efron"`` matches R ``survival::coxph``.

    Args:
        treated: Binary arm indicator (``1`` = target/treated, ``0`` = comparator).
        time: Strictly positive event or censoring times.
        event: Binary event indicator (``1`` = event occurred, ``0`` = right-censored).
        strata: Optional integer stratum identifiers. If ``None``, all subjects share one stratum.
        ties: Tie-handling method (``"breslow"`` or ``"efron"``).

    Returns:
        :class:`StratifiedCoxResult` with log-HR, model-based Fisher SE, HR, and 95% CI.
    """
    if ties not in ("breslow", "efron"):
        raise ValueError(f"Unsupported ties={ties!r}; expected 'breslow' or 'efron'")

    a_raw = np.asarray(treated, dtype=np.float64)
    t_raw = np.asarray(time, dtype=np.float64)
    e_raw = np.asarray(event, dtype=np.float64)
    if strata is None:
        s_raw = np.zeros(a_raw.shape, dtype=np.int64)
        s_valid = np.ones(a_raw.shape, dtype=np.bool_)
    else:
        s_flt = np.asarray(strata, dtype=np.float64)
        s_valid = np.isfinite(s_flt)
        s_raw = np.where(s_valid, s_flt, 0.0).astype(np.int64)

    mask = (
        np.isfinite(a_raw)
        & np.isfinite(t_raw)
        & (t_raw > 0.0)
        & np.isfinite(e_raw)
        & s_valid
    )
    a = (a_raw[mask] > 0.5).astype(np.int64)
    t = t_raw[mask]
    e = (e_raw[mask] > 0.5).astype(np.int64)
    s = s_raw[mask]

    n = int(a.size)
    n1_tot = int(np.sum(a))
    n0_tot = n - n1_tot
    ev1_tot = int(np.sum(e * a))
    ev0_tot = int(np.sum(e * (1 - a)))

    nan = float("nan")
    if n < 2 or ev1_tot == 0 or ev0_tot == 0:
        return StratifiedCoxResult(
            log_hr=nan,
            se_log_hr=nan,
            hr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            events_treated=ev1_tot,
            events_comparator=ev0_tot,
            n_treated=n1_tot,
            n_comparator=n0_tot,
            n_informative_strata=0,
        )

    # Sort by (stratum asc, time desc) so every risk set R(t) is a contiguous prefix within
    # its stratum.
    order = np.lexsort((-t, s))
    s_ord = s[order]
    t_ord = t[order]
    a_ord = a[order]
    e_ord = e[order]

    # Stratum start index for every sorted row
    new_stratum = np.empty(n, dtype=np.bool_)
    new_stratum[0] = True
    new_stratum[1:] = s_ord[1:] != s_ord[:-1]
    stratum_id_per_row = np.cumsum(new_stratum) - 1
    stratum_starts = np.flatnonzero(new_stratum)

    # Unique (stratum, time) group spans
    new_group = np.empty(n, dtype=np.bool_)
    new_group[0] = True
    new_group[1:] = new_stratum[1:] | (t_ord[1:] != t_ord[:-1])
    group_starts = np.flatnonzero(new_group)
    group_ends = np.empty_like(group_starts)
    group_ends[:-1] = group_starts[1:] - 1
    group_ends[-1] = n - 1
    group_stratum_starts = stratum_starts[stratum_id_per_row[group_starts]]

    # Branchless prefix sums (length n + 1 with leading 0)
    cs_a = np.empty(n + 1, dtype=np.int64)
    cs_a[0] = 0
    np.cumsum(a_ord, out=cs_a[1:])
    cs_c = np.empty(n + 1, dtype=np.int64)
    cs_c[0] = 0
    np.cumsum(1 - a_ord, out=cs_c[1:])
    cs_e1 = np.empty(n + 1, dtype=np.int64)
    cs_e1[0] = 0
    np.cumsum(e_ord * a_ord, out=cs_e1[1:])
    cs_e0 = np.empty(n + 1, dtype=np.int64)
    cs_e0[0] = 0
    np.cumsum(e_ord * (1 - a_ord), out=cs_e0[1:])

    d1_g = cs_e1[group_ends + 1] - cs_e1[group_starts]
    d0_g = cs_e0[group_ends + 1] - cs_e0[group_starts]
    d_g = d1_g + d0_g
    n1_g = cs_a[group_ends + 1] - cs_a[group_stratum_starts]
    n0_g = cs_c[group_ends + 1] - cs_c[group_stratum_starts]

    info_mask = (d_g > 0) & (n1_g > 0) & (n0_g > 0)
    if not np.any(info_mask):
        return StratifiedCoxResult(
            log_hr=nan,
            se_log_hr=nan,
            hr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            events_treated=ev1_tot,
            events_comparator=ev0_tot,
            n_treated=n1_tot,
            n_comparator=n0_tot,
            n_informative_strata=0,
        )

    d1_i = d1_g[info_mask].astype(np.float64)
    d0_i = d0_g[info_mask].astype(np.float64)
    d_i = d_g[info_mask].astype(np.int64)
    n1_i = n1_g[info_mask].astype(np.float64)
    n0_i = n0_g[info_mask].astype(np.float64)
    n_info_strata = int(np.unique(stratum_id_per_row[group_starts[info_mask]]).size)

    total_d1 = float(np.sum(d1_i))
    total_d = float(np.sum(d_i))
    if total_d1 <= 0.0 or total_d1 >= total_d:
        return StratifiedCoxResult(
            log_hr=nan,
            se_log_hr=nan,
            hr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            events_treated=ev1_tot,
            events_comparator=ev0_tot,
            n_treated=n1_tot,
            n_comparator=n0_tot,
            n_informative_strata=n_info_strata,
        )

    if ties == "breslow":
        log_ratio = np.log(n1_i / n0_i)
        weights = d_i.astype(np.float64)
    else:
        # Efron: expand tied groups (d_k > 1) into d_k sub-terms with weights = 1.0
        single = d_i == 1
        lr_parts: list[NDArray[np.float64]] = []
        w_parts: list[NDArray[np.float64]] = []
        if np.any(single):
            lr_parts.append(np.log(n1_i[single] / n0_i[single]))
            w_parts.append(np.ones(int(np.sum(single)), dtype=np.float64))
        tied_idx = np.flatnonzero(~single)
        if tied_idx.size > 0:
            t_d = d_i[tied_idx]
            t_n1 = np.repeat(n1_i[tied_idx], t_d)
            t_n0 = np.repeat(n0_i[tied_idx], t_d)
            t_d1 = np.repeat(d1_i[tied_idx], t_d)
            t_d0 = np.repeat(d0_i[tied_idx], t_d)
            t_denom = np.repeat(t_d.astype(np.float64), t_d)
            m_seq = np.concatenate([np.arange(int(dk), dtype=np.float64) for dk in t_d])
            frac = m_seq / t_denom
            eff_n1 = t_n1 - frac * t_d1
            eff_n0 = t_n0 - frac * t_d0
            lr_parts.append(np.log(eff_n1 / eff_n0))
            w_parts.append(np.ones(eff_n1.size, dtype=np.float64))
        log_ratio = np.concatenate(lr_parts)
        weights = np.concatenate(w_parts)

    def score(beta: float) -> float:
        p = expit(beta + log_ratio)
        return total_d1 - float(np.dot(weights, p))

    lo = -10.0
    hi = 10.0
    while score(lo) <= 0.0 and lo > -200.0:
        lo *= 2.0
    while score(hi) >= 0.0 and hi < 200.0:
        hi *= 2.0
    if score(lo) <= 0.0 or score(hi) >= 0.0:
        return StratifiedCoxResult(
            log_hr=nan,
            se_log_hr=nan,
            hr=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            events_treated=ev1_tot,
            events_comparator=ev0_tot,
            n_treated=n1_tot,
            n_comparator=n0_tot,
            n_informative_strata=n_info_strata,
        )

    beta_hat = float(brentq(score, lo, hi, xtol=1e-12, rtol=1e-12))
    p_hat = expit(beta_hat + log_ratio)
    fisher_info = float(np.dot(weights, p_hat * (1.0 - p_hat)))
    if fisher_info <= 0.0 or not math.isfinite(fisher_info):
        se_hat = nan
        ci_lo = nan
        ci_hi = nan
    else:
        se_hat = 1.0 / math.sqrt(fisher_info)
        ci_lo = math.exp(beta_hat - _Z_95 * se_hat)
        ci_hi = math.exp(beta_hat + _Z_95 * se_hat)

    return StratifiedCoxResult(
        log_hr=beta_hat,
        se_log_hr=se_hat,
        hr=math.exp(beta_hat),
        ci_95_low=ci_lo,
        ci_95_high=ci_hi,
        events_treated=ev1_tot,
        events_comparator=ev0_tot,
        n_treated=n1_tot,
        n_comparator=n0_tot,
        n_informative_strata=n_info_strata,
    )


def match_propensity_scores(
    ps: Sequence[float] | NDArray[Any],
    treated: Sequence[float] | NDArray[Any],
    *,
    caliper: float | None = 0.2,
    seed: int = 0,
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """1:1 nearest-neighbor PS matching without replacement on standardized logit-PS.

    Mirrors ``CohortMethod::matchOnPs(maxRatio = 1, caliper = 0.2, caliperScale =
    "standardized logit")``. Uses sorted comparator lookup with path-compressed disjoint-set
    skip arrays for ``O((N_T + N_C) log N_C)`` matching time.

    Args:
        ps: Estimated propensity scores in ``(0, 1)``.
        treated: Binary arm indicator (``1`` = target/treated, ``0`` = comparator).
        caliper: Maximum allowed distance in units of ``SD(logit(ps))`` (default ``0.2``).
            Pass ``None`` to disable the caliper.
        seed: Deterministic seed controlling target processing order.

    Returns:
        Tuple ``(matched_indices, stratum_ids)`` of equal length ``2 * n_pairs``, where
        each matched pair shares a distinct non-negative integer stratum ID.
    """
    ps_arr = np.clip(np.asarray(ps, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    a_arr = np.asarray(treated, dtype=np.float64) > 0.5
    if ps_arr.ndim != 1 or ps_arr.shape != a_arr.shape:
        raise ValueError(f"Shape mismatch: ps={ps_arr.shape}, treated={a_arr.shape}")

    t_idx = np.flatnonzero(a_arr)
    c_idx = np.flatnonzero(~a_arr)
    if t_idx.size == 0 or c_idx.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty

    logit_ps = np.log(ps_arr / (1.0 - ps_arr))
    if caliper is None:
        max_dist = float("inf")
    else:
        sd_logit = float(np.std(logit_ps, ddof=1)) if logit_ps.size >= 2 else 0.0
        max_dist = float(caliper) * sd_logit if sd_logit > 1e-12 else float("inf")

    c_order = np.argsort(logit_ps[c_idx], kind="mergesort")
    c_sorted_idx = c_idx[c_order]
    c_sorted_val = logit_ps[c_sorted_idx]
    n_c = int(c_sorted_idx.size)

    rng = np.random.default_rng(seed)
    t_proc = t_idx.copy()
    rng.shuffle(t_proc)

    # Path-compressed skip arrays for nearest available comparator left/right of searchsorted pos
    left_avail = list(range(n_c))
    right_avail = list(range(n_c))

    def find_left(k: int) -> int:
        if k < 0:
            return -1
        r = k
        while r >= 0 and left_avail[r] != r:
            r = left_avail[r]
        while k >= 0 and k != r:
            nxt = left_avail[k]
            left_avail[k] = r
            k = nxt
        return r

    def find_right(k: int) -> int:
        if k >= n_c:
            return n_c
        r = k
        while r < n_c and right_avail[r] != r:
            r = right_avail[r]
        while k < n_c and k != r:
            nxt = right_avail[k]
            right_avail[k] = r
            k = nxt
        return r

    matched_idx_list: list[int] = []
    stratum_list: list[int] = []
    pair_id = 0

    for ti in t_proc:
        tv = float(logit_ps[ti])
        pos = int(np.searchsorted(c_sorted_val, tv))
        right_k = find_right(pos)
        left_k = find_left(pos - 1)

        best_k = -1
        best_dist = float("inf")
        if left_k >= 0:
            d_l = abs(float(c_sorted_val[left_k]) - tv)
            if d_l <= max_dist:
                best_k = left_k
                best_dist = d_l
        if right_k < n_c:
            d_r = abs(float(c_sorted_val[right_k]) - tv)
            if d_r <= max_dist and d_r < best_dist:
                best_k = right_k
                best_dist = d_r

        if best_k >= 0:
            left_avail[best_k] = best_k - 1
            right_avail[best_k] = best_k + 1
            matched_idx_list.append(int(ti))
            matched_idx_list.append(int(c_sorted_idx[best_k]))
            stratum_list.append(pair_id)
            stratum_list.append(pair_id)
            pair_id += 1

    return (
        np.asarray(matched_idx_list, dtype=np.int64),
        np.asarray(stratum_list, dtype=np.int64),
    )


def stratify_propensity_scores(
    ps: Sequence[float] | NDArray[Any],
    *,
    n_strata: int = 10,
) -> NDArray[np.int64]:
    """Assign subjects to equal-frequency propensity-score quantile strata (``stratifyByPs``)."""
    if n_strata < 2:
        raise ValueError(f"n_strata must be >= 2, got {n_strata}")
    ps_arr = np.asarray(ps, dtype=np.float64)
    if ps_arr.size == 0:
        return np.empty(0, dtype=np.int64)
    probs = np.linspace(0.0, 1.0, n_strata + 1)[1:-1]
    cuts = np.unique(np.quantile(ps_arr, probs))
    return np.asarray(np.searchsorted(cuts, ps_arr, side="right"), dtype=np.int64)


def preference_score_equipoise(
    ps: Sequence[float] | NDArray[Any],
    treated: Sequence[float] | NDArray[Any],
    *,
    bounds: tuple[float, float] = (0.3, 0.7),
) -> float:
    """Compute fraction of subjects in clinical equipoise on Walker preference-score scale."""
    ps_arr = np.clip(np.asarray(ps, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    a_arr = np.asarray(treated, dtype=np.float64) > 0.5
    if ps_arr.size == 0:
        return float("nan")
    p_bar = float(np.clip(np.mean(a_arr), 1e-6, 1.0 - 1e-6))
    logit_ps = np.log(ps_arr / (1.0 - ps_arr))
    logit_p_bar = math.log(p_bar / (1.0 - p_bar))
    pref = expit(logit_ps - logit_p_bar)
    return float(np.mean((pref >= bounds[0]) & (pref <= bounds[1])))


def covariate_balance_smd(
    x: NDArray[np.float64],
    treated: Sequence[float] | NDArray[Any],
    weights: Sequence[float] | NDArray[Any] | None = None,
) -> NDArray[np.float64]:
    """Compute per-feature standardized mean differences (``CohortMethod`` convention)."""
    x_arr = np.asarray(x, dtype=np.float64)
    a_arr = np.asarray(treated, dtype=np.float64) > 0.5
    if x_arr.ndim != 2 or x_arr.shape[0] != a_arr.shape[0]:
        raise ValueError(f"Shape mismatch: x={x_arr.shape}, treated={a_arr.shape}")
    if weights is None:
        w = np.ones(x_arr.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)

    m1 = a_arr & (w > 0.0) & np.isfinite(w)
    m0 = (~a_arr) & (w > 0.0) & np.isfinite(w)
    if not np.any(m1) or not np.any(m0):
        return np.full(x_arr.shape[1], float("nan"), dtype=np.float64)

    w1 = w[m1]
    w0 = w[m0]
    w1_sum = float(np.sum(w1))
    w0_sum = float(np.sum(w0))
    mu1 = (w1[:, None] * x_arr[m1]).sum(axis=0) / w1_sum
    mu0 = (w0[:, None] * x_arr[m0]).sum(axis=0) / w0_sum
    var1 = (w1[:, None] * (x_arr[m1] - mu1) ** 2).sum(axis=0) / w1_sum
    var0 = (w0[:, None] * (x_arr[m0] - mu0) ** 2).sum(axis=0) / w0_sum
    pooled_sd = np.sqrt(0.5 * (var1 + var0))
    diff = mu1 - mu0
    out = np.zeros_like(diff, dtype=np.float64)
    np.divide(diff, pooled_sd, out=out, where=pooled_sd > 1e-12)
    return out


@dataclass(frozen=True, slots=True)
class EmpiricalNullResult:
    """Empirical null distribution ``N(mean, sd^2)`` fitted from negative controls."""

    mean: float
    sd: float
    n_controls: int


@dataclass(frozen=True, slots=True)
class CalibratedEffectResult:
    """Empirically calibrated log-effect, SE, 95% CI, and two-sided p-value."""

    log_effect: float
    se_log_effect: float
    effect: float
    ci_95_low: float
    ci_95_high: float
    p_value: float


def fit_empirical_null(
    log_effects: Sequence[float] | NDArray[Any],
    se_log_effects: Sequence[float] | NDArray[Any],
) -> EmpiricalNullResult:
    """Fit ``EmpiricalCalibration::fitNull`` normal empirical null via profile marginal MLE.

    Models observed negative-control estimates as
    ``theta_j ~ Normal(mu, sigma^2 + se_j^2)`` and maximizes the exact marginal likelihood
    by profiling out ``mu(sigma)`` in closed form and optimizing over ``sigma >= 0``.
    """
    est = np.asarray(log_effects, dtype=np.float64)
    se = np.asarray(se_log_effects, dtype=np.float64)
    mask = np.isfinite(est) & np.isfinite(se) & (se > 0.0)
    est = est[mask]
    se = se[mask]
    m = int(est.size)
    if m == 0:
        return EmpiricalNullResult(mean=float("nan"), sd=float("nan"), n_controls=0)
    if m == 1:
        return EmpiricalNullResult(mean=float(est[0]), sd=0.0, n_controls=1)

    se2 = se * se

    def profile_nll(sigma: float) -> tuple[float, float]:
        var = sigma * sigma + se2
        inv_var = 1.0 / var
        mu = float(np.dot(inv_var, est) / np.sum(inv_var))
        nll = 0.5 * float(np.sum(np.log(var) + ((est - mu) ** 2) * inv_var))
        return nll, mu

    nll0, mu0 = profile_nll(0.0)
    upper_sigma = max(5.0, 5.0 * float(np.std(est, ddof=1)))
    res = minimize_scalar(
        lambda s: profile_nll(float(s))[0],
        bounds=(0.0, upper_sigma),
        method="bounded",
        options={"xatol": 1e-8},
    )
    sigma_opt = float(res.x)
    nll_opt, mu_opt = profile_nll(sigma_opt)
    if nll0 <= nll_opt:
        return EmpiricalNullResult(mean=mu0, sd=0.0, n_controls=m)
    return EmpiricalNullResult(mean=mu_opt, sd=sigma_opt, n_controls=m)


def calibrate_log_effect(
    log_effect: float,
    se_log_effect: float,
    null: EmpiricalNullResult,
) -> CalibratedEffectResult:
    """Calibrate an estimated log-HR / log-RR against an :class:`EmpiricalNullResult`."""
    nan = float("nan")
    if not (
        math.isfinite(log_effect)
        and math.isfinite(se_log_effect)
        and se_log_effect >= 0.0
        and math.isfinite(null.mean)
        and math.isfinite(null.sd)
        and null.sd >= 0.0
    ):
        return CalibratedEffectResult(
            log_effect=nan,
            se_log_effect=nan,
            effect=nan,
            ci_95_low=nan,
            ci_95_high=nan,
            p_value=nan,
        )
    cal_log = log_effect - null.mean
    cal_se = math.sqrt(se_log_effect * se_log_effect + null.sd * null.sd)
    ci_lo = math.exp(cal_log - _Z_95 * cal_se)
    ci_hi = math.exp(cal_log + _Z_95 * cal_se)
    p_val = float(2.0 * norm.sf(abs(cal_log) / cal_se)) if cal_se > 0.0 else nan
    return CalibratedEffectResult(
        log_effect=cal_log,
        se_log_effect=cal_se,
        effect=math.exp(cal_log),
        ci_95_low=ci_lo,
        ci_95_high=ci_hi,
        p_value=p_val,
    )


@dataclass(frozen=True, slots=True)
class _HistTree:
    """Compact flat-array histogram decision tree for vectorized prediction."""

    feat: NDArray[np.int32]
    thresh_bin: NDArray[np.int32]
    left: NDArray[np.int32]
    right: NDArray[np.int32]
    leaf_val: NDArray[np.float64]
    max_depth: int


@dataclass(frozen=True, slots=True)
class GbdtLogisticModel:
    """Deterministic second-order histogram GBDT classifier (pure numpy/scipy)."""

    init_log_odds: float
    learning_rate: float
    bin_edges: tuple[NDArray[np.float64], ...]
    trees: tuple[_HistTree, ...]

    @property
    def n_estimators(self) -> int:
        """Number of boosting trees retained after early stopping."""
        return len(self.trees)

    def predict_proba(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict event probabilities ``P(Y=1 | X)`` on a 2D feature matrix."""
        x_arr = np.asarray(x, dtype=np.float64)
        n_rows, n_feats = x_arr.shape
        if n_feats != len(self.bin_edges):
            raise ValueError(
                f"Expected {len(self.bin_edges)} features, got {n_feats}"
            )
        bins = _apply_bin_edges(x_arr, self.bin_edges)
        eta = np.full(n_rows, self.init_log_odds, dtype=np.float64)
        row_idx = np.arange(n_rows, dtype=np.int64)
        lr = self.learning_rate
        for tree in self.trees:
            eta += lr * _predict_hist_tree(tree, bins, row_idx)
        return np.asarray(expit(eta), dtype=np.float64)


def _fit_bin_edges(
    x: NDArray[np.float64],
    *,
    max_bins: int,
) -> tuple[NDArray[np.float64], ...]:
    edges: list[NDArray[np.float64]] = []
    q_grid = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
    for j in range(x.shape[1]):
        col = x[:, j]
        uniq = np.unique(col)
        if uniq.size <= 1:
            edges.append(np.empty(0, dtype=np.float64))
        elif uniq.size <= max_bins:
            edges.append(0.5 * (uniq[:-1] + uniq[1:]))
        else:
            edges.append(np.unique(np.quantile(col, q_grid)))
    return tuple(edges)


def _apply_bin_edges(
    x: NDArray[np.float64],
    bin_edges: tuple[NDArray[np.float64], ...],
) -> NDArray[np.int32]:
    n_rows, n_feats = x.shape
    out = np.zeros((n_rows, n_feats), dtype=np.int32)
    for j, edges in enumerate(bin_edges):
        if edges.size > 0:
            out[:, j] = np.searchsorted(edges, x[:, j], side="right").astype(np.int32)
    return out


def _predict_hist_tree(
    tree: _HistTree,
    bins: NDArray[np.int32],
    row_idx: NDArray[np.int64],
) -> NDArray[np.float64]:
    nodes = np.zeros(bins.shape[0], dtype=np.int32)
    for _ in range(tree.max_depth):
        f = tree.feat[nodes]
        internal = f >= 0
        if not np.any(internal):
            break
        int_rows = row_idx[internal]
        int_nodes = nodes[internal]
        go_left = bins[int_rows, f[internal]] <= tree.thresh_bin[int_nodes]
        nodes[internal] = np.where(go_left, tree.left[int_nodes], tree.right[int_nodes])
    return tree.leaf_val[nodes]


def _fit_single_hist_tree(
    bins: NDArray[np.int32],
    n_bins_per_feat: NDArray[np.int32],
    grad: NDArray[np.float64],
    hess: NDArray[np.float64],
    *,
    max_depth: int,
    reg_lambda: float,
    min_child_weight: float,
    min_gain: float,
) -> _HistTree:
    n_feats = bins.shape[1]
    feat_list: list[int] = [-1]
    thresh_list: list[int] = [-1]
    left_list: list[int] = [-1]
    right_list: list[int] = [-1]
    leaf_list: list[float] = [0.0]

    # Breadth-first queue of (node_id, depth, row_indices)
    queue: list[tuple[int, int, NDArray[np.int64]]] = [
        (0, 0, np.arange(bins.shape[0], dtype=np.int64))
    ]
    q_pos = 0
    while q_pos < len(queue):
        node_id, depth, idx = queue[q_pos]
        q_pos += 1

        g_sub = grad[idx]
        h_sub = hess[idx]
        g_tot = float(np.sum(g_sub))
        h_tot = float(np.sum(h_sub))
        leaf_list[node_id] = -g_tot / (h_tot + reg_lambda)

        if depth >= max_depth or idx.size < 2 or h_tot < 2.0 * min_child_weight:
            continue

        parent_score = (g_tot * g_tot) / (h_tot + reg_lambda)
        best_gain = min_gain
        best_feat = -1
        best_bin = -1

        for j in range(n_feats):
            k_bins = int(n_bins_per_feat[j])
            if k_bins < 2:
                continue
            b_col = bins[idx, j]
            g_hist = np.bincount(b_col, weights=g_sub, minlength=k_bins)
            h_hist = np.bincount(b_col, weights=h_sub, minlength=k_bins)
            g_left = np.cumsum(g_hist[:-1])
            h_left = np.cumsum(h_hist[:-1])
            g_right = g_tot - g_left
            h_right = h_tot - h_left

            valid = (h_left >= min_child_weight) & (h_right >= min_child_weight)
            if not np.any(valid):
                continue
            gains = 0.5 * (
                (g_left * g_left) / (h_left + reg_lambda)
                + (g_right * g_right) / (h_right + reg_lambda)
                - parent_score
            )
            gains = np.where(valid, gains, -1.0)
            cand_bin = int(np.argmax(gains))
            cand_gain = float(gains[cand_bin])
            if cand_gain > best_gain:
                best_gain = cand_gain
                best_feat = j
                best_bin = cand_bin

        if best_feat < 0:
            continue

        go_left = bins[idx, best_feat] <= best_bin
        idx_l = idx[go_left]
        idx_r = idx[~go_left]
        if idx_l.size == 0 or idx_r.size == 0:
            continue

        left_id = len(feat_list)
        right_id = left_id + 1
        feat_list[node_id] = best_feat
        thresh_list[node_id] = best_bin
        left_list[node_id] = left_id
        right_list[node_id] = right_id

        feat_list.extend([-1, -1])
        thresh_list.extend([-1, -1])
        left_list.extend([-1, -1])
        right_list.extend([-1, -1])
        leaf_list.extend([0.0, 0.0])

        queue.append((left_id, depth + 1, idx_l))
        queue.append((right_id, depth + 1, idx_r))

    return _HistTree(
        feat=np.asarray(feat_list, dtype=np.int32),
        thresh_bin=np.asarray(thresh_list, dtype=np.int32),
        left=np.asarray(left_list, dtype=np.int32),
        right=np.asarray(right_list, dtype=np.int32),
        leaf_val=np.asarray(leaf_list, dtype=np.float64),
        max_depth=max_depth,
    )


def _weighted_log_loss(
    y: NDArray[np.float64],
    eta: NDArray[np.float64],
    w: NDArray[np.float64],
) -> float:
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return float("inf")
    return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta))) / w_sum


def fit_gbdt_logistic(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    *,
    sample_weight: NDArray[np.float64] | None = None,
    max_estimators: int = 160,
    learning_rate: float = 0.05,
    max_depth: int = 3,
    max_bins: int = 64,
    reg_lambda: float = 10.0,
    min_child_weight: float = 1.0,
    min_gain: float = 1e-4,
    val_fraction: float = 0.2,
    early_stopping_rounds: int = 15,
    seed: int = 0,
) -> GbdtLogisticModel:
    """Fit a deterministic, weighted second-order histogram GBDT binary classifier.

    Uses exact XGBoost/LightGBM Newton-Raphson split gain on quantile-binned features,
    supports IPCW ``sample_weight``, and selects the optimal boosting round via internal
    stratified validation early stopping before refitting on 100% of ``x`` for
    ``best_n_trees`` rounds.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix x, got shape {x_arr.shape}")
    if y_arr.ndim != 1 or y_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(f"Shape mismatch: x={x_arr.shape}, y={y_arr.shape}")

    if sample_weight is None:
        w_arr = np.ones_like(y_arr, dtype=np.float64)
    else:
        w_arr = np.asarray(sample_weight, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != y_arr.shape[0]:
            raise ValueError(f"Shape mismatch: sample_weight={w_arr.shape}, y={y_arr.shape}")
        if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("sample_weight must be finite and non-negative")

    w_total = float(np.sum(w_arr))
    if w_total <= 0.0:
        raise ValueError("Sum of sample_weight must be strictly positive")

    bin_edges = _fit_bin_edges(x_arr, max_bins=max_bins)
    bins_all = _apply_bin_edges(x_arr, bin_edges)
    n_bins_per_feat = np.asarray([e.size + 1 for e in bin_edges], dtype=np.int32)

    # Determine optimal boosting rounds via internal stratified validation split
    n_pos = int(np.sum(y_arr > 0.5))
    n_neg = int(y_arr.size - n_pos)
    best_rounds = max_estimators
    if val_fraction > 0.0 and n_pos >= 10 and n_neg >= 10:
        rng = np.random.default_rng(seed)
        pos_idx = np.flatnonzero(y_arr > 0.5)
        neg_idx = np.flatnonzero(y_arr <= 0.5)
        rng.shuffle(pos_idx)
        rng.shuffle(neg_idx)
        vp = max(2, round(val_fraction * pos_idx.size))
        vn = max(2, round(val_fraction * neg_idx.size))
        val_idx = np.concatenate([pos_idx[:vp], neg_idx[:vn]])
        fit_idx = np.concatenate([pos_idx[vp:], neg_idx[vn:]])

        b_fit = bins_all[fit_idx]
        y_fit = y_arr[fit_idx]
        w_fit = w_arr[fit_idx]
        b_val = bins_all[val_idx]
        y_val = y_arr[val_idx]
        w_val = w_arr[val_idx]

        p0_tr = float(np.clip(np.sum(w_fit * y_fit) / np.sum(w_fit), 1e-5, 1.0 - 1e-5))
        f0_tr = math.log(p0_tr / (1.0 - p0_tr))
        eta_fit = np.full(fit_idx.size, f0_tr, dtype=np.float64)
        eta_val = np.full(val_idx.size, f0_tr, dtype=np.float64)
        fit_rows = np.arange(fit_idx.size, dtype=np.int64)
        val_rows = np.arange(val_idx.size, dtype=np.int64)

        best_loss = _weighted_log_loss(y_val, eta_val, w_val)
        best_rounds = 0
        no_improve = 0
        for t in range(1, max_estimators + 1):
            p_fit = expit(eta_fit)
            g_fit = w_fit * (p_fit - y_fit)
            h_fit = w_fit * np.maximum(p_fit * (1.0 - p_fit), 1e-6)
            tree = _fit_single_hist_tree(
                b_fit,
                n_bins_per_feat,
                g_fit,
                h_fit,
                max_depth=max_depth,
                reg_lambda=reg_lambda,
                min_child_weight=min_child_weight,
                min_gain=min_gain,
            )
            if tree.feat[0] < 0:
                break
            eta_fit += learning_rate * _predict_hist_tree(tree, b_fit, fit_rows)
            eta_val += learning_rate * _predict_hist_tree(tree, b_val, val_rows)
            val_loss = _weighted_log_loss(y_val, eta_val, w_val)
            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_rounds = t
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= early_stopping_rounds:
                    break
        best_rounds = max(1, best_rounds)

    # Final refit on 100% of training rows for best_rounds trees
    p_bar = float(np.clip(float(np.sum(w_arr * y_arr)) / w_total, 1e-5, 1.0 - 1e-5))
    init_f = math.log(p_bar / (1.0 - p_bar))
    eta = np.full(y_arr.size, init_f, dtype=np.float64)
    all_rows = np.arange(y_arr.size, dtype=np.int64)
    trees: list[_HistTree] = []
    for _ in range(best_rounds):
        p = expit(eta)
        g = w_arr * (p - y_arr)
        h = w_arr * np.maximum(p * (1.0 - p), 1e-6)
        tree = _fit_single_hist_tree(
            bins_all,
            n_bins_per_feat,
            g,
            h,
            max_depth=max_depth,
            reg_lambda=reg_lambda,
            min_child_weight=min_child_weight,
            min_gain=min_gain,
        )
        if tree.feat[0] < 0:
            break
        trees.append(tree)
        eta += learning_rate * _predict_hist_tree(tree, bins_all, all_rows)

    return GbdtLogisticModel(
        init_log_odds=init_f,
        learning_rate=learning_rate,
        bin_edges=bin_edges,
        trees=tuple(trees),
    )
