"""Multi-site network oracle for counterfactual, finite-dispersion, and random-effects truth.

Aggregates per-site Layer-1 analytical ground truth across a heterogeneous multi-site
OHDSI network without conflating finite-network weighted dispersion with super-population
random-effects heterogeneity (``tau^2``).
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray

from omopsim._errors import SpecificationError

if TYPE_CHECKING:
    from omopsim.oracle import OracleHandle

EffectScale = Literal[
    "risk_difference", "risk_ratio", "log_risk_ratio", "log_hr", "marginal_log_hr"
]
WeightingMode = Literal["cohort_size", "equal", "inverse_variance", "custom"]

_VALID_SCALES: frozenset[str] = frozenset(
    {"risk_difference", "risk_ratio", "log_risk_ratio", "log_hr", "marginal_log_hr"}
)
_VALID_WEIGHTINGS: frozenset[str] = frozenset(
    {"cohort_size", "equal", "inverse_variance", "custom"}
)
_DEATH_ALIASES: frozenset[str] = frozenset({"death", "all_cause_death", "mortality"})

_OUTCOME_CANONICAL: dict[str, str] = {
    "gi_bleed": "gi_bleed",
    "gibleed": "gi_bleed",
    "gi_hemorrhage": "gi_bleed",
    "192671": "gi_bleed",
    "stroke": "stroke",
    "ischemic_stroke": "stroke",
    "443454": "stroke",
    "ami": "ami",
    "mi": "ami",
    "acute_myocardial_infarction": "ami",
    "312327": "ami",
    "chf": "chf",
    "heart_failure": "chf",
    "congestive_heart_failure": "chf",
    "316139": "chf",
    "ckd": "ckd",
    "chronic_kidney_disease": "ckd",
    "46271022": "ckd",
    "dementia": "dementia",
    "4182210": "dementia",
    "pneumonia": "pneumonia",
    "255848": "pneumonia",
    "sepsis": "sepsis",
    "132797": "sepsis",
    "nausea": "nausea",
    "31967": "nausea",
    "death": "death",
    "all_cause_death": "death",
    "mortality": "death",
    "0": "death",
    "hypokalemia": "hypokalemia",
    "437833": "hypokalemia",
    "hyponatremia": "hyponatremia",
    "435515": "hyponatremia",
    "hyperkalemia": "hyperkalemia",
    "434610": "hyperkalemia",
    "cough": "cough",
    "254761": "cough",
    "angioedema": "angioedema",
    "432791": "angioedema",
    "aki": "aki",
    "acute_kidney_injury": "aki",
    "197320": "aki",
    "gout": "gout",
    "440674": "gout",
    "hypotension": "hypotension",
    "317002": "hypotension",
    "syncope": "syncope",
    "4206148": "syncope",
}
_OUTCOME_TO_PATHWAY: dict[str, str] = {
    "gi_bleed": "oa_nsaid_gibleed",
    "stroke": "afib_stroke",
    "ami": "cardiometabolic_renal",
}
_PATHWAY_DEFAULT_CONTRAST: dict[str, tuple[str, str]] = {
    "oa_nsaid_gibleed": ("celecoxib", "non_selective_nsaid"),
    "afib_stroke": ("warfarin", "no_anticoag"),
}
_TREATMENT_EXPLICIT_CANON: dict[str, tuple[str, str]] = {
    "no_nsaid": ("nsaid", "no_nsaid"),
    "non_selective_nsaid": ("nsaid", "non_selective_nsaid"),
    "nsaid": ("nsaid", "non_selective_nsaid"),
    "diclofenac": ("nsaid", "non_selective_nsaid"),
    "naproxen": ("nsaid", "non_selective_nsaid"),
    "ibuprofen": ("nsaid", "non_selective_nsaid"),
    "celecoxib": ("nsaid", "celecoxib"),
    "1118084": ("nsaid", "celecoxib"),
    "no_anticoag": ("anticoag", "no_anticoag"),
    "warfarin": ("anticoag", "warfarin"),
    "1310149": ("anticoag", "warfarin"),
    "doac": ("anticoag", "doac"),
    "apixaban": ("anticoag", "doac"),
    "rivaroxaban": ("anticoag", "doac"),
    "43013024": ("anticoag", "doac"),
    "40241331": ("anticoag", "doac"),
    "no_ppi": ("ppi", "no_ppi"),
    "omeprazole": ("ppi", "omeprazole"),
    "ppi": ("ppi", "omeprazole"),
    "923645": ("ppi", "omeprazole"),
    "no_drug": ("ingredient", "no_drug"),
    "no_htn": ("ingredient", "no_drug"),
    "no_dm2": ("ingredient", "no_drug"),
    "hydrochlorothiazide": ("ingredient", "hydrochlorothiazide"),
    "hctz": ("ingredient", "hydrochlorothiazide"),
    "thz": ("ingredient", "hydrochlorothiazide"),
    "974166": ("ingredient", "hydrochlorothiazide"),
    "lisinopril": ("ingredient", "lisinopril"),
    "acei": ("ingredient", "lisinopril"),
    "1308216": ("ingredient", "lisinopril"),
    "losartan": ("ingredient", "losartan"),
    "arb": ("ingredient", "losartan"),
    "1367500": ("ingredient", "losartan"),
    "amlodipine": ("ingredient", "amlodipine"),
    "ccb": ("ingredient", "amlodipine"),
    "1332418": ("ingredient", "amlodipine"),
    "empagliflozin": ("ingredient", "empagliflozin"),
    "sglt2i": ("ingredient", "empagliflozin"),
    "45774751": ("ingredient", "empagliflozin"),
    "semaglutide": ("ingredient", "semaglutide"),
    "glp1ra": ("ingredient", "semaglutide"),
    "793143": ("ingredient", "semaglutide"),
    "sitagliptin": ("ingredient", "sitagliptin"),
    "dpp4i": ("ingredient", "sitagliptin"),
    "1580747": ("ingredient", "sitagliptin"),
    "glipizide": ("ingredient", "glipizide"),
    "su": ("ingredient", "glipizide"),
    "1560171": ("ingredient", "glipizide"),
    "metformin": ("ingredient", "metformin"),
    "1503297": ("ingredient", "metformin"),
    "atorvastatin": ("ingredient", "atorvastatin"),
    "statin": ("ingredient", "atorvastatin"),
    "1545958": ("ingredient", "atorvastatin"),
}
_UNEXPOSED_ALIASES: frozenset[str] = frozenset({"none", "unexposed"})
_CLASS_TO_UNEXPOSED: dict[str, str] = {
    "nsaid": "no_nsaid",
    "anticoag": "no_anticoag",
    "ppi": "no_ppi",
    "ingredient": "no_drug",
}
_GI_BLEED_NONSELECTIVE_LOG_HR: float = 0.75
_AFIB_DOAC_VS_WARFARIN_LOG_HR: float = -0.10

__all__ = [
    "EffectScale",
    "NetworkEffectReport",
    "NetworkOracleHandle",
    "SiteEffectSummary",
    "WeightingMode",
]


@dataclass(frozen=True, slots=True)
class SiteEffectSummary:
    """Exact ground-truth causal effect summary for a single site in a network."""

    site_id: str
    n_cohort: int
    effect: float
    se_mc: float
    mean_risk_treated: float | None
    mean_risk_comparator: float | None
    structural_log_hr: float | None
    weight: float
    bio_spec_sha256: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this per-site summary to a plain JSON-friendly dictionary."""
        return {
            "site_id": self.site_id,
            "n_cohort": self.n_cohort,
            "effect": self.effect,
            "se_mc": self.se_mc,
            "mean_risk_treated": self.mean_risk_treated,
            "mean_risk_comparator": self.mean_risk_comparator,
            "structural_log_hr": self.structural_log_hr,
            "weight": self.weight,
            "bio_spec_sha256": self.bio_spec_sha256,
        }


@dataclass(frozen=True, slots=True)
class NetworkEffectReport:
    """Network-level causal effect aggregation with explicit finite vs super-population metrics.

    Distinguishes three distinct heterogeneity quantities:

    - ``finite_weighted_dispersion``: Weighted variance across the realized sites
      ``sum_s w_s * (theta_s - mu_w)^2``.
    - ``sample_variance``: Unweighted Bessel-corrected variance across realized sites
      ``(1 / (K - 1)) * sum_s (theta_s - theta_bar)^2`` when ``K >= 2``.
    - ``der_simonian_laird_tau2``: DerSimonian-Laird random-effects heterogeneity estimate
      across sites when ``K >= 2`` and strictly positive within-site variances exist.
    - ``superpopulation_mu`` / ``superpopulation_tau2``: Known super-population generative
      parameters when the network was sampled from a random-effects distribution.
    """

    outcome: str
    target: str
    comparator: str
    scale: EffectScale
    horizon_days: float
    weighting: WeightingMode
    n_sites: int
    total_cohort_n: int
    finite_weighted_mean: float
    finite_weighted_dispersion: float
    sample_variance: float | None
    der_simonian_laird_tau2: float | None
    superpopulation_mu: float | None
    superpopulation_tau2: float | None
    per_site: tuple[SiteEffectSummary, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this network effect report to a plain JSON-friendly dictionary."""
        return {
            "outcome": self.outcome,
            "target": self.target,
            "comparator": self.comparator,
            "scale": self.scale,
            "horizon_days": self.horizon_days,
            "weighting": self.weighting,
            "n_sites": self.n_sites,
            "total_cohort_n": self.total_cohort_n,
            "finite_weighted_mean": self.finite_weighted_mean,
            "finite_weighted_dispersion": self.finite_weighted_dispersion,
            "sample_variance": self.sample_variance,
            "der_simonian_laird_tau2": self.der_simonian_laird_tau2,
            "superpopulation_mu": self.superpopulation_mu,
            "superpopulation_tau2": self.superpopulation_tau2,
            "per_site": [s.to_dict() for s in self.per_site],
        }


def _oracle_person_count(handle: OracleHandle) -> int:
    person_path = handle.path / "oracle_person.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {handle.path}")
    return int(pq.read_metadata(person_path).num_rows)


def _alive_at_index_mask(handle: OracleHandle, norm_cohort: pa.Table) -> NDArray[np.bool_]:
    """Return boolean mask of cohort rows strictly alive at ``cohort_start_date``."""
    person_path = handle.path / "oracle_person.parquet"
    if not person_path.is_file():
        raise FileNotFoundError(f"oracle_person.parquet not found in {handle.path}")
    p_tbl = pq.read_table(person_path, columns=["person_id", "true_death_date"])
    pids_p = p_tbl["person_id"].to_pylist()
    deaths_p = p_tbl["true_death_date"].cast(pa.int32()).to_pylist()
    death_by_pid: dict[int, int] = {
        int(pid): int(dday)
        for pid, dday in zip(pids_p, deaths_p, strict=True)
        if pid is not None and dday is not None
    }
    if not death_by_pid:
        return np.ones(norm_cohort.num_rows, dtype=np.bool_)
    c_pids = norm_cohort["person_id"].to_pylist()
    c_days = norm_cohort["cohort_start_date"].cast(pa.int32()).to_pylist()
    alive = np.empty(len(c_pids), dtype=np.bool_)
    for idx, (pid, cday) in enumerate(zip(c_pids, c_days, strict=True)):
        assert pid is not None and cday is not None
        dday = death_by_pid.get(int(pid))
        alive[idx] = dday is None or dday > int(cday)
    return alive


def _canonicalize_treatment_pair(
    target: str,
    comparator: str,
    canon_outcome: str,
) -> tuple[str, str]:
    """Canonicalize a ``(target, comparator)`` contrast matching Rust oracle aliases."""
    low_t = target.strip().lower()
    low_c = comparator.strip().lower()
    exp_t = _TREATMENT_EXPLICIT_CANON.get(low_t)
    exp_c = _TREATMENT_EXPLICIT_CANON.get(low_c)

    def resolve_unexposed(peer: tuple[str, str] | None) -> str:
        if peer is not None:
            return _CLASS_TO_UNEXPOSED[peer[0]]
        return "no_anticoag" if canon_outcome == "stroke" else "no_nsaid"

    if low_t in _UNEXPOSED_ALIASES:
        t_canon = resolve_unexposed(exp_c)
    else:
        t_canon = exp_t[1] if exp_t is not None else low_t

    if low_c in _UNEXPOSED_ALIASES:
        peer_for_c = exp_t
        if peer_for_c is None and t_canon in _TREATMENT_EXPLICIT_CANON:
            peer_for_c = _TREATMENT_EXPLICIT_CANON[t_canon]
        c_canon = resolve_unexposed(peer_for_c)
    else:
        c_canon = exp_c[1] if exp_c is not None else low_c

    return t_canon, c_canon


def _resolve_site_oracle_dir(base_dir: Path) -> Path | None:
    """Resolve a site directory to a path accepted by ``OracleHandle.open``."""
    if (base_dir / "oracle" / "oracle_metadata.parquet").is_file():
        return base_dir
    if (base_dir / "parquet" / "oracle" / "oracle_metadata.parquet").is_file():
        return base_dir / "parquet"
    if (base_dir / "oracle_metadata.parquet").is_file():
        return base_dir
    return None


def _resolve_manifest_site_path(root: Path, site_id: str, entry: Any) -> Path:  # noqa: ANN401
    """Resolve a manifest site entry into a filesystem path containing oracle metadata."""
    candidates: list[Path] = []
    if isinstance(entry, str):
        p = Path(entry)
        candidates.append(p if p.is_absolute() else root / p)
    elif isinstance(entry, Mapping):
        for key in ("oracle_dir", "parquet_dir", "path", "dir", "site_dir", "out_dir"):
            raw = entry.get(key)
            if isinstance(raw, str) and raw.strip():
                p = Path(raw)
                candidates.append(p if p.is_absolute() else root / p)
    candidates.append(root / site_id)

    for cand in candidates:
        resolved = _resolve_site_oracle_dir(cand)
        if resolved is not None:
            return resolved
    raise FileNotFoundError(
        f"Could not find oracle/oracle_metadata.parquet for manifest site {site_id!r} under {root}"
    )


def _extract_superpopulation(
    params: Mapping[str, Any] | None,
    outcome: str,
    scale: EffectScale,
    target: str,
    comparator: str,
) -> tuple[float | None, float | None]:
    """Extract matching ``(superpopulation_mu, superpopulation_tau2)`` if applicable."""
    if not params or scale != "log_hr":
        return None, None

    norm_out = outcome.strip().lower()
    canon_out = _OUTCOME_CANONICAL.get(norm_out, norm_out)
    outcome_pathway = _OUTCOME_TO_PATHWAY.get(canon_out)

    entry: Mapping[str, Any] | None = None
    if any(k in params for k in ("mu", "tau2", "tau")):
        entry = params
    elif outcome_pathway is not None and isinstance(params.get(outcome_pathway), Mapping):
        entry = params[outcome_pathway]
    elif isinstance(params.get(canon_out), Mapping):
        entry = params[canon_out]

    if entry is None:
        return None, None

    raw_pathway = entry.get("pathway")
    entry_pathway = None if raw_pathway is None else str(raw_pathway).strip().lower()
    if entry_pathway is not None:
        if outcome_pathway is None or entry_pathway != outcome_pathway:
            return None, None

    raw_outcome = entry.get("outcome")
    if raw_outcome is not None:
        norm_entry_out = str(raw_outcome).strip().lower()
        canon_entry_out = _OUTCOME_CANONICAL.get(norm_entry_out, norm_entry_out)
        if canon_entry_out != canon_out:
            return None, None

    raw_scale = entry.get("scale")
    if raw_scale is not None and str(raw_scale).strip().lower() != scale:
        return None, None

    raw_mu = entry.get("mu")
    mu = None if raw_mu is None else float(raw_mu)
    if mu is not None and not math.isfinite(mu):
        raise SpecificationError(f"superpopulation_params['mu'] must be finite, got {raw_mu!r}")

    raw_tau2 = entry.get("tau2")
    raw_tau = entry.get("tau")
    if raw_tau2 is not None:
        tau2: float | None = float(raw_tau2)
    elif raw_tau is not None:
        tau_val = float(raw_tau)
        tau2 = tau_val * tau_val
    else:
        tau2 = None

    if tau2 is not None and (not math.isfinite(tau2) or tau2 < 0.0):
        raise SpecificationError(
            f"superpopulation_params['tau2'] must be finite and >= 0, got {tau2!r}"
        )

    raw_target = entry.get("target")
    raw_comp = entry.get("comparator")
    if raw_target is not None and raw_comp is not None:
        entry_t, entry_c = _canonicalize_treatment_pair(str(raw_target), str(raw_comp), canon_out)
    else:
        resolved_pw = entry_pathway or outcome_pathway
        if resolved_pw is None or resolved_pw not in _PATHWAY_DEFAULT_CONTRAST:
            return None, None
        entry_t, entry_c = _PATHWAY_DEFAULT_CONTRAST[resolved_pw]

    q_t, q_c = _canonicalize_treatment_pair(target, comparator, canon_out)
    if (q_t, q_c) == (entry_t, entry_c):
        return mu, tau2
    if (q_t, q_c) == (entry_c, entry_t):
        return (None if mu is None else -mu), tau2

    if outcome_pathway == "afib_stroke" and (entry_t, entry_c) == ("warfarin", "no_anticoag"):
        if (q_t, q_c) == ("doac", "no_anticoag"):
            return (None if mu is None else mu + _AFIB_DOAC_VS_WARFARIN_LOG_HR), tau2
        if (q_t, q_c) == ("no_anticoag", "doac"):
            return (None if mu is None else -(mu + _AFIB_DOAC_VS_WARFARIN_LOG_HR)), tau2
        if (q_t, q_c) == ("doac", "warfarin"):
            return _AFIB_DOAC_VS_WARFARIN_LOG_HR, 0.0
        if (q_t, q_c) == ("warfarin", "doac"):
            return -_AFIB_DOAC_VS_WARFARIN_LOG_HR, 0.0

    if outcome_pathway == "oa_nsaid_gibleed" and (entry_t, entry_c) == (
        "celecoxib",
        "non_selective_nsaid",
    ):
        if (q_t, q_c) == ("celecoxib", "no_nsaid"):
            return (None if mu is None else _GI_BLEED_NONSELECTIVE_LOG_HR + mu), tau2
        if (q_t, q_c) == ("no_nsaid", "celecoxib"):
            return (None if mu is None else -(_GI_BLEED_NONSELECTIVE_LOG_HR + mu)), tau2

    return None, None


def _der_simonian_laird_tau2(effects: list[float], ses: list[float]) -> float | None:
    """Compute standard DerSimonian-Laird random-effects ``tau^2`` when well-defined."""
    k = len(effects)
    if k < 2:
        return None
    if any(not math.isfinite(se) or se <= 1e-150 for se in ses):
        return None

    inv_vars = [1.0 / (se * se) for se in ses]
    sum_w = sum(inv_vars)
    sum_w2 = sum(w * w for w in inv_vars)
    if sum_w <= 0.0 or not math.isfinite(sum_w):
        return None

    c_denom = sum_w - (sum_w2 / sum_w)
    if c_denom <= 0.0 or not math.isfinite(c_denom):
        return None

    theta_fe = sum(w * theta for w, theta in zip(inv_vars, effects, strict=True)) / sum_w
    q_stat = sum(w * (theta - theta_fe) ** 2 for w, theta in zip(inv_vars, effects, strict=True))
    return float(max(0.0, (q_stat - float(k - 1)) / c_denom))


class NetworkOracleHandle:
    """Multi-site analytical ground-truth oracle spanning a network of ``OracleHandle``s.

    Computes exact counterfactual risks, structural log-hazard ratios, finite-network
    weighted means and dispersions, unweighted sample variances, DerSimonian-Laird
    random-effects heterogeneity estimates, and Layer-1 incidence/prevalence tables
    across all sites in a simulated federated network.
    """

    def __init__(
        self,
        handles: Mapping[str, OracleHandle],
        *,
        superpopulation_params: Mapping[str, Any] | None = None,
    ) -> None:
        from omopsim.oracle import OracleHandle as _OracleHandle

        if not isinstance(handles, Mapping) or len(handles) == 0:
            raise SpecificationError(
                "handles must be a non-empty mapping of site_id -> OracleHandle"
            )
        validated: dict[str, OracleHandle] = {}
        for site_id, handle in handles.items():
            if not isinstance(site_id, str) or not site_id.strip():
                raise SpecificationError(
                    f"Every site_id must be a non-empty string, got {site_id!r}"
                )
            if not isinstance(handle, _OracleHandle):
                raise SpecificationError(
                    f"Expected OracleHandle for site {site_id!r}, got {type(handle).__name__}"
                )
            validated[site_id] = handle

        if superpopulation_params is not None and not isinstance(superpopulation_params, Mapping):
            raise SpecificationError(
                "superpopulation_params must be a mapping or None, "
                f"got {type(superpopulation_params).__name__}"
            )

        self._handles: dict[str, OracleHandle] = validated
        self._superpopulation_params: dict[str, Any] | None = (
            None if superpopulation_params is None else dict(superpopulation_params)
        )

    @classmethod
    def from_directory(cls, network_dir: str | Path) -> NetworkOracleHandle:
        """Open a multi-site network oracle from a network root directory.

        Reads ``network_manifest.json`` when present (loading per-site paths and any
        recorded ``superpopulation_params``); otherwise auto-discovers child directories
        containing ``oracle/oracle_metadata.parquet`` (or
        ``parquet/oracle/oracle_metadata.parquet``).
        """
        from omopsim.oracle import OracleHandle as _OracleHandle

        root = Path(network_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Network directory not found: {root}")

        manifest_path = root / "network_manifest.json"
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise SpecificationError(
                    f"Failed to parse network_manifest.json in {root}: {exc}"
                ) from exc
            if not isinstance(manifest, Mapping):
                raise SpecificationError(f"network_manifest.json in {root} must be a JSON object")

            raw_sites = manifest.get("sites")
            handles: dict[str, OracleHandle] = {}
            if isinstance(raw_sites, Mapping):
                for site_id, entry in raw_sites.items():
                    if not isinstance(site_id, str) or not site_id.strip():
                        raise SpecificationError(
                            f"Invalid site_id {site_id!r} in network_manifest.json"
                        )
                    resolved = _resolve_manifest_site_path(root, site_id, entry)
                    handles[site_id] = _OracleHandle.open(resolved)
            elif isinstance(raw_sites, list):
                for idx, entry in enumerate(raw_sites):
                    if not isinstance(entry, Mapping):
                        raise SpecificationError(
                            f"Invalid site entry at index {idx} in network_manifest.json"
                        )
                    sid = entry.get("site_id") or entry.get("id") or entry.get("name")
                    if not isinstance(sid, str) or not sid.strip():
                        raise SpecificationError(
                            f"Site entry at index {idx} in network_manifest.json missing site_id"
                        )
                    resolved = _resolve_manifest_site_path(root, sid, entry)
                    handles[sid] = _OracleHandle.open(resolved)
            else:
                raise SpecificationError(
                    f"network_manifest.json in {root} must define a 'sites' mapping or list"
                )

            if not handles:
                raise SpecificationError(f"network_manifest.json in {root} contains no sites")

            raw_sp = (
                manifest.get("superpopulation_params")
                or manifest.get("superpopulation")
                or manifest.get("random_effects")
            )
            if raw_sp is not None and not isinstance(raw_sp, Mapping):
                raise SpecificationError(
                    "superpopulation_params in network_manifest.json must be a JSON object or null"
                )
            return cls(handles, superpopulation_params=raw_sp)

        discovered: dict[str, OracleHandle] = {}
        for child in sorted(p for p in root.iterdir() if p.is_dir()):
            resolved = _resolve_site_oracle_dir(child)
            if resolved is not None:
                discovered[child.name] = _OracleHandle.open(resolved)

        if not discovered:
            raise FileNotFoundError(
                f"No site oracle directories containing oracle/oracle_metadata.parquet "
                f"found under {root}"
            )
        return cls(discovered)

    @property
    def site_ids(self) -> tuple[str, ...]:
        """Return the ordered tuple of site identifiers in this network."""
        return tuple(self._handles.keys())

    @property
    def handles(self) -> dict[str, OracleHandle]:
        """Return a shallow copy of the ``site_id -> OracleHandle`` mapping."""
        return dict(self._handles)

    @property
    def superpopulation_params(self) -> dict[str, Any] | None:
        """Return a copy of the recorded super-population parameters, if any."""
        if self._superpopulation_params is None:
            return None
        return dict(self._superpopulation_params)

    def __getitem__(self, site_id: str) -> OracleHandle:
        return self._handles[site_id]

    def __len__(self) -> int:
        return len(self._handles)

    def __contains__(self, site_id: object) -> bool:
        return site_id in self._handles

    def __iter__(self) -> Iterator[str]:
        return iter(self._handles)

    def __repr__(self) -> str:
        return f"NetworkOracleHandle(sites={list(self._handles)})"

    def network_true_effect(
        self,
        *,
        outcome: str,
        target: str,
        comparator: str,
        cohorts_by_site: Mapping[str, Any] | None = None,
        horizon_days: float = 365.0,
        scale: EffectScale = "risk_difference",
        weighting: WeightingMode = "cohort_size",
        weights: Mapping[str, float] | None = None,
    ) -> NetworkEffectReport:
        """Compute exact per-site and aggregated network causal effects.

        Args:
            outcome: Target outcome (e.g., ``"gi_bleed"``, ``"stroke"``, ``"ami"``,
                ``"death"``, or ``"negative_control:<0..24>"``).
            target: Counterfactual treated arm (e.g., ``"celecoxib"`` or ``"doac"``).
            comparator: Counterfactual comparator arm (e.g., ``"non_selective_nsaid"``
                or ``"warfarin"``).
            cohorts_by_site: Optional mapping of ``site_id -> cohort`` (each a
                PyArrow table or dict accepted by ``OracleHandle.counterfactuals``).
                Required for ``"risk_difference"``, ``"risk_ratio"``, and
                ``"log_risk_ratio"``; optional for ``"log_hr"`` (when omitted,
                evaluates structural ``log(true_hr)`` across all sites).
            horizon_days: Positive prediction horizon in days (default ``365.0``).
            scale: Effect estimand scale (``"risk_difference"``, ``"risk_ratio"``,
                ``"log_risk_ratio"``, or ``"log_hr"``).
            weighting: Site aggregation scheme (``"cohort_size"``, ``"equal"``,
                ``"inverse_variance"``, or ``"custom"`` when ``weights`` is provided).
            weights: Optional explicit positive finite site weights (normalized to sum
                to ``1.0`` across included sites; overrides ``weighting`` to ``"custom"``).

        Returns:
            A :class:`NetworkEffectReport` containing per-site summaries, finite-network
            weighted mean and dispersion, unweighted sample variance, DerSimonian-Laird
            ``tau^2``, and any matching super-population ``(mu, tau^2)``.
        """
        from omopsim.oracle import _normalize_cohort_table

        if not isinstance(outcome, str) or not outcome.strip():
            raise SpecificationError("outcome must be a non-empty string")
        if not isinstance(target, str) or not target.strip():
            raise SpecificationError("target must be a non-empty string")
        if not isinstance(comparator, str) or not comparator.strip():
            raise SpecificationError("comparator must be a non-empty string")
        if scale not in _VALID_SCALES:
            raise SpecificationError(
                f"Invalid scale {scale!r}; expected one of {sorted(_VALID_SCALES)}"
            )
        if weighting not in _VALID_WEIGHTINGS:
            raise SpecificationError(
                f"Invalid weighting {weighting!r}; expected one of {sorted(_VALID_WEIGHTINGS)}"
            )
        if weighting == "custom" and weights is None:
            raise SpecificationError("weighting='custom' requires an explicit weights mapping")
        if (
            isinstance(horizon_days, bool)
            or not isinstance(horizon_days, (int, float))
            or not math.isfinite(horizon_days)
            or horizon_days <= 0.0
        ):
            raise SpecificationError(f"horizon_days must be finite and > 0, got {horizon_days!r}")
        horizon_f = float(horizon_days)

        if cohorts_by_site is None:
            if scale != "log_hr":
                raise SpecificationError(
                    f"cohorts_by_site is required when scale={scale!r}; "
                    "only scale='log_hr' can be evaluated structurally without cohorts"
                )
        else:
            if not isinstance(cohorts_by_site, Mapping) or len(cohorts_by_site) == 0:
                raise SpecificationError(
                    "cohorts_by_site must be a non-empty mapping when provided"
                )
            for sid in cohorts_by_site:
                if sid not in self._handles:
                    raise SpecificationError(
                        f"Unknown site_id {sid!r} in cohorts_by_site; "
                        f"available sites: {sorted(self._handles)}"
                    )

        if weights is not None:
            if not isinstance(weights, Mapping) or len(weights) == 0:
                raise SpecificationError("weights must be a non-empty mapping when provided")
            for sid, w_val in weights.items():
                if sid not in self._handles:
                    raise SpecificationError(
                        f"Unknown site_id {sid!r} in weights; "
                        f"available sites: {sorted(self._handles)}"
                    )
                if (
                    isinstance(w_val, bool)
                    or not isinstance(w_val, (int, float))
                    or not math.isfinite(w_val)
                    or float(w_val) <= 0.0
                ):
                    raise SpecificationError(
                        f"Weight for site {sid!r} must be finite and > 0, got {w_val!r}"
                    )

        is_death = outcome.strip().lower() in _DEATH_ALIASES
        raw_records: list[
            tuple[str, int, float, float, float | None, float | None, float | None, str | None]
        ] = []

        if cohorts_by_site is None:
            for sid, handle in self._handles.items():
                hr = handle.true_hr(outcome, target, comparator)
                if not math.isfinite(hr) or hr <= 0.0:
                    raise SpecificationError(
                        f"Site {sid!r} returned non-positive structural HR ({hr}) for {outcome!r}"
                    )
                log_hr = float(math.log(hr))
                n_site = _oracle_person_count(handle)
                if n_site <= 0:
                    raise SpecificationError(
                        f"Site {sid!r} has empty oracle_person.parquet (n={n_site})"
                    )
                raw_records.append(
                    (sid, n_site, log_hr, 0.0, None, None, log_hr, handle.bio_spec_sha256())
                )
        else:
            for sid, cohort in cohorts_by_site.items():
                handle = self._handles[sid]
                norm_cohort = _normalize_cohort_table(cohort)
                n_site = int(norm_cohort.num_rows)
                if n_site == 0:
                    continue

                if scale == "marginal_log_hr":
                    me = handle.marginal_effect(
                        norm_cohort,
                        outcome,
                        target,
                        comparator,
                        horizon_days=horizon_f,
                    )
                    n_site = int(me.n_alive_at_index)
                    if n_site == 0:
                        continue
                    r1_bar = float(me.mean_risk_treated)
                    r0_bar = float(me.mean_risk_comparator)
                    if not math.isfinite(me.pseudo_true_marginal_log_hr):
                        raise SpecificationError(
                            f"Site {sid!r} returned non-finite marginal log-HR "
                            f"({me.pseudo_true_marginal_log_hr}) for {outcome!r}"
                        )
                    effect = float(me.pseudo_true_marginal_log_hr)
                    se_mc = 0.0
                    if is_death:
                        structural_log_hr = None
                    else:
                        try:
                            hr_val = handle.true_hr(outcome, target, comparator)
                        except SpecificationError:
                            structural_log_hr = None
                        else:
                            structural_log_hr = (
                                float(math.log(hr_val))
                                if math.isfinite(hr_val) and hr_val > 0.0
                                else None
                            )
                    raw_records.append(
                        (
                            sid,
                            n_site,
                            effect,
                            se_mc,
                            r1_bar,
                            r0_bar,
                            structural_log_hr,
                            handle.bio_spec_sha256(),
                        )
                    )
                    continue

                cf = handle.counterfactuals(
                    norm_cohort,
                    outcome,
                    target,
                    comparator,
                    horizon_days=horizon_f,
                )
                alive_mask = _alive_at_index_mask(handle, norm_cohort)
                r1 = np.asarray(cf["risk_1"].to_numpy(), dtype=np.float64)[alive_mask]
                r0 = np.asarray(cf["risk_0"].to_numpy(), dtype=np.float64)[alive_mask]
                n_site = int(r1.size)
                if n_site == 0:
                    continue
                r1_bar = float(np.mean(r1))
                r0_bar = float(np.mean(r0))

                if scale == "log_hr":
                    hr = handle.true_hr(outcome, target, comparator)
                    if not math.isfinite(hr) or hr <= 0.0:
                        raise SpecificationError(
                            f"Site {sid!r} returned non-positive structural HR ({hr})"
                        )
                    structural_log_hr: float | None = float(math.log(hr))
                    effect = structural_log_hr
                    se_mc = 0.0
                else:
                    if is_death:
                        structural_log_hr = None
                    else:
                        try:
                            hr_val = handle.true_hr(outcome, target, comparator)
                        except SpecificationError:
                            structural_log_hr = None
                        else:
                            structural_log_hr = (
                                float(math.log(hr_val))
                                if math.isfinite(hr_val) and hr_val > 0.0
                                else None
                            )

                    if scale == "risk_difference":
                        diff = r1 - r0
                        effect = float(r1_bar - r0_bar)
                        se_mc = (
                            float(np.std(diff, ddof=1) / math.sqrt(n_site)) if n_site >= 2 else 0.0
                        )
                    elif scale == "risk_ratio":
                        if not math.isfinite(r1_bar) or not math.isfinite(r0_bar) or r0_bar <= 0.0:
                            raise SpecificationError(
                                f"Site {sid!r} has non-positive comparator risk ({r0_bar}); "
                                "risk_ratio is undefined"
                            )
                        rr = r1_bar / r0_bar
                        effect = float(rr)
                        if n_site >= 2:
                            psi = (r1 - rr * r0) / r0_bar
                            se_mc = float(np.std(psi, ddof=1) / math.sqrt(n_site))
                        else:
                            se_mc = 0.0
                    else:  # log_risk_ratio
                        if (
                            not math.isfinite(r1_bar)
                            or not math.isfinite(r0_bar)
                            or r1_bar <= 0.0
                            or r0_bar <= 0.0
                        ):
                            raise SpecificationError(
                                f"Site {sid!r} has non-positive mean risk "
                                f"(treated={r1_bar}, comparator={r0_bar}); "
                                "log_risk_ratio is undefined"
                            )
                        effect = float(math.log(r1_bar / r0_bar))
                        if n_site >= 2:
                            phi = (r1 / r1_bar) - (r0 / r0_bar)
                            se_mc = float(np.std(phi, ddof=1) / math.sqrt(n_site))
                        else:
                            se_mc = 0.0

                raw_records.append(
                    (
                        sid,
                        n_site,
                        effect,
                        se_mc,
                        r1_bar,
                        r0_bar,
                        structural_log_hr,
                        handle.bio_spec_sha256(),
                    )
                )

        if not raw_records:
            raise SpecificationError("All site cohorts are empty; cannot compute network effect")

        effective_weighting: WeightingMode = "custom" if weights is not None else weighting
        raw_weights: list[float]
        if weights is not None:
            raw_weights = []
            for rec in raw_records:
                sid = rec[0]
                if sid not in weights:
                    raise SpecificationError(
                        f"Missing weight for included site {sid!r} in weights mapping"
                    )
                raw_weights.append(float(weights[sid]))
        elif effective_weighting == "cohort_size":
            raw_weights = [float(rec[1]) for rec in raw_records]
        elif effective_weighting == "equal":
            raw_weights = [1.0 for _ in raw_records]
        else:  # inverse_variance
            if all(
                rec[1] >= 2 and math.isfinite(rec[3]) and rec[3] > 1e-150 for rec in raw_records
            ):
                raw_weights = [1.0 / (rec[3] * rec[3]) for rec in raw_records]
            else:
                raw_weights = [float(rec[1]) for rec in raw_records]

        weight_sum = sum(raw_weights)
        if weight_sum <= 0.0 or not math.isfinite(weight_sum):
            raise SpecificationError(f"Invalid total aggregation weight: {weight_sum}")
        norm_weights = [w / weight_sum for w in raw_weights]

        per_site: list[SiteEffectSummary] = []
        for rec, w_norm in zip(raw_records, norm_weights, strict=True):
            per_site.append(
                SiteEffectSummary(
                    site_id=rec[0],
                    n_cohort=rec[1],
                    effect=rec[2],
                    se_mc=rec[3],
                    mean_risk_treated=rec[4],
                    mean_risk_comparator=rec[5],
                    structural_log_hr=rec[6],
                    weight=float(w_norm),
                    bio_spec_sha256=rec[7],
                )
            )

        effects = [s.effect for s in per_site]
        ses = [s.se_mc for s in per_site]
        k = len(per_site)
        total_n = sum(s.n_cohort for s in per_site)

        mu_w = float(sum(s.weight * s.effect for s in per_site))
        disp_w = float(sum(s.weight * (s.effect - mu_w) ** 2 for s in per_site))

        if k >= 2:
            unweighted_mean = sum(effects) / float(k)
            sample_var: float | None = float(
                sum((theta - unweighted_mean) ** 2 for theta in effects) / float(k - 1)
            )
        else:
            sample_var = None

        dl_tau2 = _der_simonian_laird_tau2(effects, ses)
        sp_mu, sp_tau2 = _extract_superpopulation(
            self._superpopulation_params,
            outcome,
            scale,
            target,
            comparator,
        )

        return NetworkEffectReport(
            outcome=outcome,
            target=target,
            comparator=comparator,
            scale=scale,
            horizon_days=horizon_f,
            weighting=effective_weighting,
            n_sites=k,
            total_cohort_n=total_n,
            finite_weighted_mean=mu_w,
            finite_weighted_dispersion=disp_w,
            sample_variance=sample_var,
            der_simonian_laird_tau2=dl_tau2,
            superpopulation_mu=sp_mu,
            superpopulation_tau2=sp_tau2,
            per_site=tuple(per_site),
        )

    def network_true_incidence(
        self,
        condition: int | str,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, pa.Table]:
        """Compute exact Layer-1 biological incidence tables for every site in the network."""
        return {
            sid: handle.true_incidence(condition, **kwargs) for sid, handle in self._handles.items()
        }

    def network_true_prevalence(
        self,
        condition: int | str,
        **kwargs: Any,  # noqa: ANN401
    ) -> dict[str, pa.Table]:
        """Compute exact Layer-1 biological point prevalence tables for every site."""
        return {
            sid: handle.true_prevalence(condition, **kwargs)
            for sid, handle in self._handles.items()
        }
