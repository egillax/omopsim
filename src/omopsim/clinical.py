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
    background_cloud_size: int = 1_500
    baseline_hazard_multiplier: float = 1.0
    chronic_recognition_lag_days: float = 0.0
    calendar_shocks: tuple[ClinicalCalendarShock, ...] = ()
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
            or not 0 <= self.negative_control_count <= 25
        ):
            raise SpecificationError(
                f"negative_control_count must be an integer in 0..=25, "
                f"got {self.negative_control_count}"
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
        background_cloud_size: int = 1_500,
        baseline_hazard_multiplier: float = 1.0,
        chronic_recognition_lag_days: float = 0.0,
        calendar_shocks: tuple[ClinicalCalendarShock, ...] = (),
    ) -> ClinicalModel:
        """Return the default unified general-population clinical model."""
        return cls(
            model="general_population",
            unmeasured_confounding=unmeasured_confounding,
            negative_control_count=negative_control_count,
            background_cloud_size=background_cloud_size,
            baseline_hazard_multiplier=baseline_hazard_multiplier,
            chronic_recognition_lag_days=chronic_recognition_lag_days,
            calendar_shocks=calendar_shocks,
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
        return cls(
            model=str(data.get("model", "general_population")),
            unmeasured_confounding=float(data.get("unmeasured_confounding", 0.5)),
            negative_control_count=data.get("negative_control_count", 25),
            background_cloud_size=data.get("background_cloud_size", 1_500),
            baseline_hazard_multiplier=float(data.get("baseline_hazard_multiplier", 1.0)),
            chronic_recognition_lag_days=float(data.get("chronic_recognition_lag_days", 0.0)),
            calendar_shocks=calendar_shocks,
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

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``ClinicalSpec`` dictionary."""
        return {
            "model": self.model,
            "unmeasured_confounding": float(self.unmeasured_confounding),
            "negative_control_count": self.negative_control_count,
            "background_cloud_size": self.background_cloud_size,
            "baseline_hazard_multiplier": float(self.baseline_hazard_multiplier),
            "chronic_recognition_lag_days": float(self.chronic_recognition_lag_days),
            "calendar_shocks": [sh.to_spec_dict() for sh in self.calendar_shocks],
            "overrides": [ov.to_spec_dict() for ov in self.overrides],
        }
