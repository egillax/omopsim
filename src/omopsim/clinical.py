"""Declarative Layer-1 clinical and biological DGP specification."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from omopsim._errors import SpecificationError

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _validate_iso_date(raw: str, label: str) -> date:
    if not isinstance(raw, str) or not _ISO_DATE_RE.match(raw):
        raise SpecificationError(f"{label} must be YYYY-MM-DD, got {raw!r}")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise SpecificationError(f"Invalid date for {label}: {raw!r}") from exc
    if not (1900 <= parsed.year <= 2100):
        raise SpecificationError(f"{label} year must be in 1900..=2100, got {raw!r}")
    return parsed


KNOWN_PATHWAYS: frozenset[str] = frozenset(
    {
        "cardiometabolic_renal",
        "afib_stroke",
        "oa_nsaid_gibleed",
        "depression_mental_health",
        "respiratory_infection",
        "aging_dementia",
    }
)


@dataclass(frozen=True, slots=True)
class PathwayOverride:
    """Optional parameter override for a pathway inside the general-population DGP.

    Attributes:
        pathway: Canonical pathway identifier (e.g. ``"oa_nsaid_gibleed"``).
        prevalence_multiplier: Positive multiplier on baseline incidence/prevalence.
        true_log_hr: Optional override for the primary treatment log-hazard ratio.
        confounding_strength: Optional override for unmeasured confounding weight ``gamma_u``.
    """

    pathway: str
    prevalence_multiplier: float = 1.0
    true_log_hr: float | None = None
    confounding_strength: float | None = None

    def __post_init__(self) -> None:
        if self.pathway not in KNOWN_PATHWAYS:
            raise SpecificationError(
                f"Unknown pathway {self.pathway!r}; expected one of {sorted(KNOWN_PATHWAYS)}"
            )
        if (
            not math.isfinite(self.prevalence_multiplier)
            or self.prevalence_multiplier <= 0.0
            or self.prevalence_multiplier > 100.0
        ):
            raise SpecificationError(
                f"prevalence_multiplier must be finite and in (0, 100], "
                f"got {self.prevalence_multiplier}"
            )
        supports_causal = self.pathway in {"oa_nsaid_gibleed", "afib_stroke"}
        if self.true_log_hr is not None:
            if not supports_causal:
                raise SpecificationError(
                    f"true_log_hr is only supported for causal pathways "
                    f"'oa_nsaid_gibleed' and 'afib_stroke', got {self.pathway!r}"
                )
            if not math.isfinite(self.true_log_hr) or not -15.0 <= self.true_log_hr <= 15.0:
                raise SpecificationError(
                    f"true_log_hr must be finite and in [-15, 15], got {self.true_log_hr}"
                )
        if self.confounding_strength is not None:
            if not supports_causal:
                raise SpecificationError(
                    f"confounding_strength is only supported for causal pathways "
                    f"'oa_nsaid_gibleed' and 'afib_stroke', got {self.pathway!r}"
                )
            if (
                not math.isfinite(self.confounding_strength)
                or not 0.0 <= self.confounding_strength <= 15.0
            ):
                raise SpecificationError(
                    f"confounding_strength must be finite and in [0, 15], "
                    f"got {self.confounding_strength}"
                )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> PathwayOverride:
        """Reconstruct a validated ``PathwayOverride`` from a spec or config dictionary."""
        if "pathway" not in data:
            raise SpecificationError("PathwayOverride config requires 'pathway'")
        raw_hr = data.get("true_log_hr")
        raw_cs = data.get("confounding_strength")
        return cls(
            pathway=str(data["pathway"]),
            prevalence_multiplier=float(data.get("prevalence_multiplier", 1.0)),
            true_log_hr=None if raw_hr is None else float(raw_hr),
            confounding_strength=None if raw_cs is None else float(raw_cs),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``PathwayOverrideSpec`` dictionary."""
        return {
            "pathway": self.pathway,
            "prevalence_multiplier": float(self.prevalence_multiplier),
            "true_log_hr": None if self.true_log_hr is None else float(self.true_log_hr),
            "confounding_strength": (
                None if self.confounding_strength is None else float(self.confounding_strength)
            ),
        }


@dataclass(frozen=True, slots=True)
class ClinicalCalendarShock:
    """Layer-1 calendar-time hazard shift on a clinical pathway (e.g. pathogen surge)."""

    start_date: str
    end_date: str
    pathway: str
    hazard_multiplier: float = 1.0

    def __post_init__(self) -> None:
        s = _validate_iso_date(self.start_date, "ClinicalCalendarShock.start_date")
        e = _validate_iso_date(self.end_date, "ClinicalCalendarShock.end_date")
        if s > e:
            raise SpecificationError(
                f"ClinicalCalendarShock start_date ({self.start_date}) "
                f"must be <= end_date ({self.end_date})"
            )
        if self.pathway not in KNOWN_PATHWAYS:
            raise SpecificationError(
                f"Unknown ClinicalCalendarShock pathway {self.pathway!r}; "
                f"expected one of {sorted(KNOWN_PATHWAYS)}"
            )
        if (
            not math.isfinite(self.hazard_multiplier)
            or self.hazard_multiplier <= 0.0
            or self.hazard_multiplier > 20.0
        ):
            raise SpecificationError(
                f"hazard_multiplier must be finite and in (0, 20], got {self.hazard_multiplier}"
            )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> ClinicalCalendarShock:
        """Reconstruct a validated ``ClinicalCalendarShock`` from a dictionary."""
        return cls(
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            pathway=str(data["pathway"]),
            hazard_multiplier=float(data.get("hazard_multiplier", 1.0)),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``ClinicalCalendarShockSpec`` dictionary."""
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "pathway": self.pathway,
            "hazard_multiplier": float(self.hazard_multiplier),
        }


MAX_NEGATIVE_CONTROLS: int = 60
DEFAULT_SCCS_EXPOSURE_DRUG: int = 1_551_170
DEFAULT_SCCS_EXPOSURE_INGREDIENT: int = 1_551_099
DEFAULT_SCCS_OUTCOME_CONCEPT: int = 4_245_975


@dataclass(frozen=True, slots=True)
class DrugUtilizationConfig:
    """Longitudinal drug-utilization dynamics (class switching, dose titration, stockpiling).

    All nominal refills strictly preserve ``days_supply <= 60`` (14/30/60d) for OHDSI DQD
    ``plausibleAfterDeath`` compliance without peeking at future death.
    """

    enabled: bool = False
    acei_to_arb_switch_prob: float = 0.0
    warfarin_to_doac_switch_prob: float = 0.0
    metformin_titration_prob: float = 0.0
    statin_titration_prob: float = 0.0
    stockpiling_prob: float = 0.0
    gap_noise_scale: float = 1.0

    def __post_init__(self) -> None:
        for lbl, val in (
            ("acei_to_arb_switch_prob", self.acei_to_arb_switch_prob),
            ("warfarin_to_doac_switch_prob", self.warfarin_to_doac_switch_prob),
            ("metformin_titration_prob", self.metformin_titration_prob),
            ("statin_titration_prob", self.statin_titration_prob),
            ("stockpiling_prob", self.stockpiling_prob),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise SpecificationError(
                    f"DrugUtilizationConfig.{lbl} must be finite and in [0, 1], got {val}"
                )
        if not math.isfinite(self.gap_noise_scale) or not 0.1 <= self.gap_noise_scale <= 5.0:
            raise SpecificationError(
                f"DrugUtilizationConfig.gap_noise_scale must be finite and in [0.1, 5.0], "
                f"got {self.gap_noise_scale}"
            )

    @classmethod
    def none(cls) -> DrugUtilizationConfig:
        """Return a disabled drug-utilization dynamics config."""
        return cls()

    @classmethod
    def realistic(cls) -> DrugUtilizationConfig:
        """Return a realistic chronic-disease switching, titration, and stockpiling config."""
        return cls(
            enabled=True,
            acei_to_arb_switch_prob=0.18,
            warfarin_to_doac_switch_prob=0.22,
            metformin_titration_prob=0.45,
            statin_titration_prob=0.30,
            stockpiling_prob=0.15,
            gap_noise_scale=1.25,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> DrugUtilizationConfig:
        """Reconstruct a validated ``DrugUtilizationConfig`` from a dictionary."""
        return cls(
            enabled=bool(data.get("enabled", False)),
            acei_to_arb_switch_prob=float(data.get("acei_to_arb_switch_prob", 0.0)),
            warfarin_to_doac_switch_prob=float(data.get("warfarin_to_doac_switch_prob", 0.0)),
            metformin_titration_prob=float(data.get("metformin_titration_prob", 0.0)),
            statin_titration_prob=float(data.get("statin_titration_prob", 0.0)),
            stockpiling_prob=float(data.get("stockpiling_prob", 0.0)),
            gap_noise_scale=float(data.get("gap_noise_scale", 1.0)),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``DrugUtilizationSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "acei_to_arb_switch_prob": float(self.acei_to_arb_switch_prob),
            "warfarin_to_doac_switch_prob": float(self.warfarin_to_doac_switch_prob),
            "metformin_titration_prob": float(self.metformin_titration_prob),
            "statin_titration_prob": float(self.statin_titration_prob),
            "stockpiling_prob": float(self.stockpiling_prob),
            "gap_noise_scale": float(self.gap_noise_scale),
        }


@dataclass(frozen=True, slots=True)
class SccsScenarioConfig:
    """Strictly forward-in-time Self-Controlled Case Series (SCCS) benchmark scenario."""

    enabled: bool = False
    true_irr: float = 1.0
    exposure_annual_rate: float = 0.30
    baseline_outcome_annual_rate: float = 0.0025
    exposure_duration_days: int = 14
    exposure_min_gap_days: int = 30
    risk_window_start_days: int = 1
    risk_window_end_days: int = 28
    refractory_days: int = 7
    seasonality_amp_exposure: float = 0.0
    seasonality_amp_outcome: float = 0.0
    seasonality_peak_day: float = 15.0
    event_exposure_deferral_days: int = 0
    event_exposure_deferral_rr: float = 1.0
    post_event_contraindication_rr: float = 1.0
    post_event_mortality_log_hr: float = 0.0
    post_event_mortality_days: int = 30
    exposure_drug_concept_id: int = DEFAULT_SCCS_EXPOSURE_DRUG
    exposure_ingredient_concept_id: int = DEFAULT_SCCS_EXPOSURE_INGREDIENT
    outcome_concept_id: int = DEFAULT_SCCS_OUTCOME_CONCEPT

    def __post_init__(self) -> None:
        if not math.isfinite(self.true_irr) or not 0.05 <= self.true_irr <= 50.0:
            raise SpecificationError(
                f"true_irr must be finite and in [0.05, 50], got {self.true_irr}"
            )
        if (
            not math.isfinite(self.exposure_annual_rate)
            or not 0.0 <= self.exposure_annual_rate <= 10.0
        ):
            raise SpecificationError(
                f"exposure_annual_rate must be finite and in [0, 10], "
                f"got {self.exposure_annual_rate}"
            )
        if (
            not math.isfinite(self.baseline_outcome_annual_rate)
            or not 0.0 <= self.baseline_outcome_annual_rate <= 2.0
        ):
            raise SpecificationError(
                f"baseline_outcome_annual_rate must be finite and in [0, 2], "
                f"got {self.baseline_outcome_annual_rate}"
            )
        if (
            isinstance(self.exposure_duration_days, bool)
            or not 1 <= self.exposure_duration_days <= 60
        ):
            raise SpecificationError(
                f"exposure_duration_days must be in 1..=60 (DQD safe), "
                f"got {self.exposure_duration_days}"
            )
        if (
            isinstance(self.exposure_min_gap_days, bool)
            or not 0 <= self.exposure_min_gap_days <= 365
        ):
            raise SpecificationError(
                f"exposure_min_gap_days must be in 0..=365, got {self.exposure_min_gap_days}"
            )
        if (
            isinstance(self.risk_window_start_days, bool)
            or isinstance(self.risk_window_end_days, bool)
            or self.risk_window_start_days < 0
            or self.risk_window_end_days < self.risk_window_start_days
            or self.risk_window_end_days > 365
        ):
            raise SpecificationError(
                "risk_window_start_days..=risk_window_end_days must satisfy "
                "0 <= start <= end <= 365"
            )
        if isinstance(self.refractory_days, bool) or not 0 <= self.refractory_days <= 90:
            raise SpecificationError(
                f"refractory_days must be in 0..=90, got {self.refractory_days}"
            )
        for lbl, amp in (
            ("seasonality_amp_exposure", self.seasonality_amp_exposure),
            ("seasonality_amp_outcome", self.seasonality_amp_outcome),
        ):
            if not math.isfinite(amp) or not -2.5 <= amp <= 2.5:
                raise SpecificationError(f"{lbl} must be finite and in [-2.5, 2.5], got {amp}")
        if (
            isinstance(self.event_exposure_deferral_days, bool)
            or not 0 <= self.event_exposure_deferral_days <= 180
        ):
            raise SpecificationError(
                f"event_exposure_deferral_days must be in 0..=180, "
                f"got {self.event_exposure_deferral_days}"
            )
        for lbl, rr in (
            ("event_exposure_deferral_rr", self.event_exposure_deferral_rr),
            ("post_event_contraindication_rr", self.post_event_contraindication_rr),
        ):
            if not math.isfinite(rr) or not 0.0 <= rr <= 5.0:
                raise SpecificationError(f"{lbl} must be finite and in [0, 5], got {rr}")
        if (
            not math.isfinite(self.post_event_mortality_log_hr)
            or not -5.0 <= self.post_event_mortality_log_hr <= 8.0
        ):
            raise SpecificationError(
                f"post_event_mortality_log_hr must be finite and in [-5, 8], "
                f"got {self.post_event_mortality_log_hr}"
            )
        if (
            isinstance(self.post_event_mortality_days, bool)
            or not 0 <= self.post_event_mortality_days <= 365
        ):
            raise SpecificationError(
                f"post_event_mortality_days must be in 0..=365, "
                f"got {self.post_event_mortality_days}"
            )
        for lbl, cid in (
            ("exposure_drug_concept_id", self.exposure_drug_concept_id),
            ("exposure_ingredient_concept_id", self.exposure_ingredient_concept_id),
            ("outcome_concept_id", self.outcome_concept_id),
        ):
            if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
                raise SpecificationError(f"{lbl} must be a positive integer, got {cid!r}")

    @classmethod
    def disabled(cls) -> SccsScenarioConfig:
        """Return a disabled SCCS config."""
        return cls()

    @classmethod
    def clean(
        cls,
        *,
        true_irr: float = 2.5,
        exposure_annual_rate: float = 0.35,
        baseline_outcome_annual_rate: float = 0.0025,
        risk_window_days: tuple[int, int] = (1, 28),
        seasonality_amp_exposure: float = 0.0,
        seasonality_amp_outcome: float = 0.0,
    ) -> SccsScenarioConfig:
        """Return a clean baseline SCCS scenario satisfying all standard SCCS assumptions."""
        return cls(
            enabled=True,
            true_irr=true_irr,
            exposure_annual_rate=exposure_annual_rate,
            baseline_outcome_annual_rate=baseline_outcome_annual_rate,
            risk_window_start_days=risk_window_days[0],
            risk_window_end_days=risk_window_days[1],
            seasonality_amp_exposure=seasonality_amp_exposure,
            seasonality_amp_outcome=seasonality_amp_outcome,
        )

    def with_event_deferral(self, *, days: int = 14, rr: float = 0.15) -> SccsScenarioConfig:
        """Enable strictly forward-in-time event->exposure deferral (pre-exposure dip)."""
        return replace(self, event_exposure_deferral_days=days, event_exposure_deferral_rr=rr)

    def with_contraindication(self, *, rr: float = 0.05) -> SccsScenarioConfig:
        """Enable forward-in-time post-event exposure contraindication."""
        return replace(self, post_event_contraindication_rr=rr)

    def with_event_dependent_observation(
        self, *, mortality_log_hr: float = 3.5, days: int = 30
    ) -> SccsScenarioConfig:
        """Enable forward-in-time post-event mortality spike (event-dependent observation)."""
        return replace(
            self,
            post_event_mortality_log_hr=mortality_log_hr,
            post_event_mortality_days=days,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> SccsScenarioConfig:
        """Reconstruct a validated ``SccsScenarioConfig`` from a dictionary."""
        return cls(
            enabled=bool(data.get("enabled", False)),
            true_irr=float(data.get("true_irr", 1.0)),
            exposure_annual_rate=float(data.get("exposure_annual_rate", 0.30)),
            baseline_outcome_annual_rate=float(data.get("baseline_outcome_annual_rate", 0.0025)),
            exposure_duration_days=int(data.get("exposure_duration_days", 14)),
            exposure_min_gap_days=int(data.get("exposure_min_gap_days", 30)),
            risk_window_start_days=int(data.get("risk_window_start_days", 1)),
            risk_window_end_days=int(data.get("risk_window_end_days", 28)),
            refractory_days=int(data.get("refractory_days", 7)),
            seasonality_amp_exposure=float(data.get("seasonality_amp_exposure", 0.0)),
            seasonality_amp_outcome=float(data.get("seasonality_amp_outcome", 0.0)),
            seasonality_peak_day=float(data.get("seasonality_peak_day", 15.0)),
            event_exposure_deferral_days=int(data.get("event_exposure_deferral_days", 0)),
            event_exposure_deferral_rr=float(data.get("event_exposure_deferral_rr", 1.0)),
            post_event_contraindication_rr=float(data.get("post_event_contraindication_rr", 1.0)),
            post_event_mortality_log_hr=float(data.get("post_event_mortality_log_hr", 0.0)),
            post_event_mortality_days=int(data.get("post_event_mortality_days", 30)),
            exposure_drug_concept_id=int(
                data.get("exposure_drug_concept_id", DEFAULT_SCCS_EXPOSURE_DRUG)
            ),
            exposure_ingredient_concept_id=int(
                data.get("exposure_ingredient_concept_id", DEFAULT_SCCS_EXPOSURE_INGREDIENT)
            ),
            outcome_concept_id=int(data.get("outcome_concept_id", DEFAULT_SCCS_OUTCOME_CONCEPT)),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``SccsScenarioSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "true_irr": float(self.true_irr),
            "exposure_annual_rate": float(self.exposure_annual_rate),
            "baseline_outcome_annual_rate": float(self.baseline_outcome_annual_rate),
            "exposure_duration_days": self.exposure_duration_days,
            "exposure_min_gap_days": self.exposure_min_gap_days,
            "risk_window_start_days": self.risk_window_start_days,
            "risk_window_end_days": self.risk_window_end_days,
            "refractory_days": self.refractory_days,
            "seasonality_amp_exposure": float(self.seasonality_amp_exposure),
            "seasonality_amp_outcome": float(self.seasonality_amp_outcome),
            "seasonality_peak_day": float(self.seasonality_peak_day),
            "event_exposure_deferral_days": self.event_exposure_deferral_days,
            "event_exposure_deferral_rr": float(self.event_exposure_deferral_rr),
            "post_event_contraindication_rr": float(self.post_event_contraindication_rr),
            "post_event_mortality_log_hr": float(self.post_event_mortality_log_hr),
            "post_event_mortality_days": self.post_event_mortality_days,
            "exposure_drug_concept_id": self.exposure_drug_concept_id,
            "exposure_ingredient_concept_id": self.exposure_ingredient_concept_id,
            "outcome_concept_id": self.outcome_concept_id,
        }


@dataclass(frozen=True, slots=True)
class ClinicalModel:
    """Unified general-population Layer-1 clinical biology model.

    Generates a single coherent population where all clinical pathways, coupled
    longitudinal biomarkers, negative controls, and a Zipf background code cloud
    coexist inside the same patients so arbitrary OHDSI cohorts can query the
    resulting CDM.

    Attributes:
        model: Clinical model preset name (default ``"general_population"``).
        unmeasured_confounding: Global scale of unobserved confounder ``U_unobs``.
        negative_control_count: Number of exact-null (``HR == 1.0``) outcomes.
        background_cloud_size: Target size of the Zipf background concept universe.
        baseline_hazard_multiplier: Layer-1 baseline risk shift multiplier across primary
            acute/mortality outcomes (default ``1.0``).
        chronic_recognition_lag_days: Mean exponential lag in days between latent chronic
            disease onset and clinical recognition / treatment initiation (default ``0.0``).
        overrides: Optional per-pathway parameter overrides.
    """

    model: str = "general_population"
    unmeasured_confounding: float = 0.5
    negative_control_count: int = 25
    negative_control_concepts: tuple[int, ...] | None = None
    negative_control_rate_scale: float = 1.0
    background_cloud_size: int = 1_500
    baseline_hazard_multiplier: float = 1.0
    chronic_recognition_lag_days: float = 0.0
    calendar_shocks: tuple[ClinicalCalendarShock, ...] = ()
    drug_utilization: DrugUtilizationConfig = DrugUtilizationConfig()
    sccs: SccsScenarioConfig = SccsScenarioConfig()
    overrides: tuple[PathwayOverride, ...] = ()

    def __post_init__(self) -> None:
        if self.model != "general_population":
            raise SpecificationError(
                f"Unknown clinical model {self.model!r}; expected 'general_population'"
            )
        if (
            not math.isfinite(self.unmeasured_confounding)
            or not 0.0 <= self.unmeasured_confounding <= 15.0
        ):
            raise SpecificationError(
                f"unmeasured_confounding must be finite and in [0, 15], "
                f"got {self.unmeasured_confounding}"
            )
        if (
            isinstance(self.negative_control_count, bool)
            or not isinstance(self.negative_control_count, int)
            or not 0 <= self.negative_control_count <= MAX_NEGATIVE_CONTROLS
        ):
            raise SpecificationError(
                f"negative_control_count must be an integer in 0..={MAX_NEGATIVE_CONTROLS}, "
                f"got {self.negative_control_count}"
            )
        if self.negative_control_concepts is not None:
            if len(self.negative_control_concepts) > MAX_NEGATIVE_CONTROLS:
                raise SpecificationError(
                    f"negative_control_concepts length exceeds {MAX_NEGATIVE_CONTROLS}"
                )
            seen_nc: set[int] = set()
            for cid in self.negative_control_concepts:
                if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
                    raise SpecificationError(
                        f"negative_control_concepts must contain positive ints, got {cid!r}"
                    )
                if cid in seen_nc:
                    raise SpecificationError(
                        f"Duplicate concept_id {cid} in negative_control_concepts"
                    )
                seen_nc.add(cid)
        if (
            not math.isfinite(self.negative_control_rate_scale)
            or not 0.1 <= self.negative_control_rate_scale <= 10.0
        ):
            raise SpecificationError(
                f"negative_control_rate_scale must be finite and in [0.1, 10.0], "
                f"got {self.negative_control_rate_scale}"
            )
        if (
            isinstance(self.background_cloud_size, bool)
            or not isinstance(self.background_cloud_size, int)
            or self.background_cloud_size < 0
        ):
            raise SpecificationError(
                f"background_cloud_size must be an integer >= 0, got {self.background_cloud_size}"
            )
        if (
            not math.isfinite(self.baseline_hazard_multiplier)
            or self.baseline_hazard_multiplier <= 0.0
            or self.baseline_hazard_multiplier > 100.0
        ):
            raise SpecificationError(
                f"baseline_hazard_multiplier must be finite and in (0, 100], "
                f"got {self.baseline_hazard_multiplier}"
            )
        if (
            not math.isfinite(self.chronic_recognition_lag_days)
            or not 0.0 <= self.chronic_recognition_lag_days <= 730.0
        ):
            raise SpecificationError(
                f"chronic_recognition_lag_days must be finite and in [0, 730], "
                f"got {self.chronic_recognition_lag_days}"
            )
        seen: set[str] = set()
        for ov in self.overrides:
            if ov.pathway in seen:
                raise SpecificationError(f"Duplicate PathwayOverride for pathway {ov.pathway!r}")
            seen.add(ov.pathway)

    @classmethod
    def general_population(
        cls,
        *,
        unmeasured_confounding: float = 0.5,
        negative_control_count: int = 25,
        negative_control_concepts: tuple[int, ...] | None = None,
        negative_control_rate_scale: float = 1.0,
        background_cloud_size: int = 1_500,
        baseline_hazard_multiplier: float = 1.0,
        chronic_recognition_lag_days: float = 0.0,
        calendar_shocks: tuple[ClinicalCalendarShock, ...] = (),
        drug_utilization: DrugUtilizationConfig = DrugUtilizationConfig(),
        sccs: SccsScenarioConfig = SccsScenarioConfig(),
    ) -> ClinicalModel:
        """Return the default unified general-population clinical model."""
        return cls(
            model="general_population",
            unmeasured_confounding=unmeasured_confounding,
            negative_control_count=negative_control_count,
            negative_control_concepts=negative_control_concepts,
            negative_control_rate_scale=negative_control_rate_scale,
            background_cloud_size=background_cloud_size,
            baseline_hazard_multiplier=baseline_hazard_multiplier,
            chronic_recognition_lag_days=chronic_recognition_lag_days,
            calendar_shocks=calendar_shocks,
            drug_utilization=drug_utilization,
            sccs=sccs,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> ClinicalModel:
        """Reconstruct a validated ``ClinicalModel`` from a spec or config dictionary."""
        raw_ovs = data.get("overrides", ())
        if not isinstance(raw_ovs, (list, tuple)):
            raise SpecificationError("clinical.overrides must be a list of PathwayOverride dicts")
        overrides = tuple(PathwayOverride.from_spec_dict(ov) for ov in raw_ovs)
        raw_shocks = data.get("calendar_shocks", ())
        if not isinstance(raw_shocks, (list, tuple)):
            raise SpecificationError(
                "clinical.calendar_shocks must be a list of ClinicalCalendarShock dicts"
            )
        calendar_shocks = tuple(ClinicalCalendarShock.from_spec_dict(sh) for sh in raw_shocks)
        raw_nc_cids = data.get("negative_control_concepts")
        nc_cids: tuple[int, ...] | None = None
        if raw_nc_cids is not None:
            if not isinstance(raw_nc_cids, (list, tuple)):
                raise SpecificationError(
                    "clinical.negative_control_concepts must be a list of ints"
                )
            nc_cids = tuple(int(x) for x in raw_nc_cids)
        raw_dus = data.get("drug_utilization") or {}
        if not isinstance(raw_dus, dict):
            raise SpecificationError("clinical.drug_utilization must be a mapping")
        raw_sccs = data.get("sccs") or {}
        if not isinstance(raw_sccs, dict):
            raise SpecificationError("clinical.sccs must be a mapping")
        return cls(
            model=str(data.get("model", "general_population")),
            unmeasured_confounding=float(data.get("unmeasured_confounding", 0.5)),
            negative_control_count=data.get("negative_control_count", 25),
            negative_control_concepts=nc_cids,
            negative_control_rate_scale=float(data.get("negative_control_rate_scale", 1.0)),
            background_cloud_size=data.get("background_cloud_size", 1_500),
            baseline_hazard_multiplier=float(data.get("baseline_hazard_multiplier", 1.0)),
            chronic_recognition_lag_days=float(data.get("chronic_recognition_lag_days", 0.0)),
            calendar_shocks=calendar_shocks,
            drug_utilization=DrugUtilizationConfig.from_spec_dict(raw_dus),
            sccs=SccsScenarioConfig.from_spec_dict(raw_sccs),
            overrides=overrides,
        )

    def with_override(
        self,
        pathway: str,
        *,
        prevalence_multiplier: float = 1.0,
        true_log_hr: float | None = None,
        confounding_strength: float | None = None,
    ) -> ClinicalModel:
        """Return a new ``ClinicalModel`` with an updated override for ``pathway``."""
        override = PathwayOverride(
            pathway=pathway,
            prevalence_multiplier=prevalence_multiplier,
            true_log_hr=true_log_hr,
            confounding_strength=confounding_strength,
        )
        kept = tuple(ov for ov in self.overrides if ov.pathway != pathway)
        return replace(self, overrides=(*kept, override))

    def with_drug_utilization(self, config: DrugUtilizationConfig) -> ClinicalModel:
        """Return a new ``ClinicalModel`` with updated drug-utilization dynamics."""
        return replace(self, drug_utilization=config)

    def with_sccs(self, config: SccsScenarioConfig) -> ClinicalModel:
        """Return a new ``ClinicalModel`` with updated SCCS benchmark scenario settings."""
        return replace(self, sccs=config)

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``ClinicalSpec`` dictionary."""
        return {
            "model": self.model,
            "unmeasured_confounding": float(self.unmeasured_confounding),
            "negative_control_count": self.negative_control_count,
            "negative_control_concepts": (
                None
                if self.negative_control_concepts is None
                else list(self.negative_control_concepts)
            ),
            "negative_control_rate_scale": float(self.negative_control_rate_scale),
            "background_cloud_size": self.background_cloud_size,
            "baseline_hazard_multiplier": float(self.baseline_hazard_multiplier),
            "chronic_recognition_lag_days": float(self.chronic_recognition_lag_days),
            "calendar_shocks": [sh.to_spec_dict() for sh in self.calendar_shocks],
            "drug_utilization": self.drug_utilization.to_spec_dict(),
            "sccs": self.sccs.to_spec_dict(),
            "overrides": [ov.to_spec_dict() for ov in self.overrides],
        }
