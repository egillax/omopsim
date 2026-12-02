"""Declarative Layer-2 healthcare-system observation lens (``SiteProfile``)."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, replace
from typing import Any, Literal

from omopsim import _rust
from omopsim._errors import SpecificationError

SitePresetName = Literal["gp", "claims", "ehr", "linked"]
ObservationMode = Literal["registration", "enrollment", "open_world_encounter", "linked_registry"]

_VALID_OBS_MODES: frozenset[str] = frozenset(
    {"registration", "enrollment", "open_world_encounter", "linked_registry"}
)
_MAX_U32 = (1 << 32) - 1


@dataclass(frozen=True, slots=True)
class EtlQuirks:
    """Deliberate ETL defect toggles for downstream pipeline robustness testing."""

    drop_unit_concept_id: bool = False
    drop_reference_ranges: bool = False
    drop_death_table: bool = False
    truncate_lookback_days: int | None = None
    day0_outcome_leakage_prob: float = 0.0

    def __post_init__(self) -> None:
        if self.truncate_lookback_days is not None:
            if (
                isinstance(self.truncate_lookback_days, bool)
                or not isinstance(self.truncate_lookback_days, int)
                or self.truncate_lookback_days < 0
                or self.truncate_lookback_days > _MAX_U32
            ):
                raise SpecificationError(
                    f"truncate_lookback_days must be an integer in 0..={_MAX_U32}, "
                    f"got {self.truncate_lookback_days!r}"
                )
        if (
            not math.isfinite(self.day0_outcome_leakage_prob)
            or not 0.0 <= self.day0_outcome_leakage_prob <= 1.0
        ):
            raise SpecificationError(
                f"day0_outcome_leakage_prob must be finite and in [0, 1], "
                f"got {self.day0_outcome_leakage_prob}"
            )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> EtlQuirks:
        """Reconstruct a validated ``EtlQuirks`` from a spec or config dictionary."""
        return cls(
            drop_unit_concept_id=bool(data.get("drop_unit_concept_id", False)),
            drop_reference_ranges=bool(data.get("drop_reference_ranges", False)),
            drop_death_table=bool(data.get("drop_death_table", False)),
            truncate_lookback_days=data.get("truncate_lookback_days"),
            day0_outcome_leakage_prob=float(data.get("day0_outcome_leakage_prob", 0.0)),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``EtlQuirksSpec`` dictionary."""
        return {
            "drop_unit_concept_id": self.drop_unit_concept_id,
            "drop_reference_ranges": self.drop_reference_ranges,
            "drop_death_table": self.drop_death_table,
            "truncate_lookback_days": self.truncate_lookback_days,
            "day0_outcome_leakage_prob": float(self.day0_outcome_leakage_prob),
        }


@dataclass(frozen=True, slots=True)
class SiteProfile:
    """Healthcare-system observation lens projecting Layer-1 biology into OMOP CDM v5.4/v5.5.

    Attributes:
        name: Profile identifier (e.g. ``"gp"``, ``"claims"``, ``"ehr"``, ``"linked"``).
        cdm_source_name: Distinct ``cdm_source.cdm_source_name`` value for provenance.
        observation_mode: How ``observation_period`` spells are generated.
        median_obs_years: Target median observation duration per patient in years.
        lab_value_completeness: Probability a lab order carries a non-null numeric value.
        inpatient_death_capture: Probability an in-hospital death appears in ``death``.
        outpatient_death_capture: Probability an out-of-hospital death appears in ``death``.
        discharge_coding_lag_days: Mean hospital-to-primary-care diagnosis lag in days.
        ltfu_frailty_slope: MNAR loss-to-follow-up log-hazard slope on frailty.
        baseline_hazard_multiplier: Site-level baseline risk shift multiplier.
        quirks: Optional deliberate ETL defects.
    """

    name: str
    cdm_source_name: str
    observation_mode: ObservationMode
    median_obs_years: float
    lab_value_completeness: float
    inpatient_death_capture: float
    outpatient_death_capture: float
    discharge_coding_lag_days: float = 0.0
    ltfu_frailty_slope: float = 0.15
    baseline_hazard_multiplier: float = 1.0
    quirks: EtlQuirks = EtlQuirks()

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise SpecificationError("SiteProfile.name must be non-empty")
        if not self.cdm_source_name.strip():
            raise SpecificationError("SiteProfile.cdm_source_name must be non-empty")
        if self.observation_mode not in _VALID_OBS_MODES:
            raise SpecificationError(
                f"Unknown observation_mode {self.observation_mode!r}; "
                f"expected one of {sorted(_VALID_OBS_MODES)}"
            )
        if not math.isfinite(self.median_obs_years) or not 0.05 <= self.median_obs_years <= 200.0:
            raise SpecificationError(
                f"SiteProfile.median_obs_years must be finite and in [0.05, 200], "
                f"got {self.median_obs_years}"
            )
        for field_name, val in (
            ("lab_value_completeness", self.lab_value_completeness),
            ("inpatient_death_capture", self.inpatient_death_capture),
            ("outpatient_death_capture", self.outpatient_death_capture),
        ):
            if not math.isfinite(val) or not 0.0 <= val <= 1.0:
                raise SpecificationError(
                    f"SiteProfile.{field_name} must be finite and in [0, 1], got {val}"
                )
        if (
            not math.isfinite(self.discharge_coding_lag_days)
            or self.discharge_coding_lag_days < 0.0
        ):
            raise SpecificationError(
                f"discharge_coding_lag_days must be finite and >= 0, "
                f"got {self.discharge_coding_lag_days}"
            )
        if (
            not math.isfinite(self.ltfu_frailty_slope)
            or not -15.0 <= self.ltfu_frailty_slope <= 15.0
        ):
            raise SpecificationError(
                f"ltfu_frailty_slope must be finite and in [-15, 15], got {self.ltfu_frailty_slope}"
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
        if abs(self.baseline_hazard_multiplier - 1.0) > 1e-12:
            warnings.warn(
                "SiteProfile.baseline_hazard_multiplier is deprecated because baseline hazard "
                "shifts belong to Layer-1 biology; set "
                "ClinicalModel(baseline_hazard_multiplier=...) instead.",
                DeprecationWarning,
                stacklevel=2,
            )

    @classmethod
    def preset(
        cls,
        name: SitePresetName,
        *,
        cdm_source_name: str | None = None,
    ) -> SiteProfile:
        """Instantiate one of the built-in healthcare-system observation profiles from Rust."""
        try:
            raw = _rust.site_preset_json(name, cdm_source_name)
        except ValueError as exc:
            raise SpecificationError(str(exc)) from exc
        return cls.from_spec_dict(json.loads(raw))

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> SiteProfile:
        """Reconstruct a validated ``SiteProfile`` from a spec or config dictionary."""
        if "preset" in data and "observation_mode" not in data:
            base = cls.preset(
                data["preset"],
                cdm_source_name=data.get("cdm_source_name"),
            )
            overrides: dict[str, Any] = {}
            for key in (
                "name",
                "cdm_source_name",
                "median_obs_years",
                "lab_value_completeness",
                "inpatient_death_capture",
                "outpatient_death_capture",
                "discharge_coding_lag_days",
                "ltfu_frailty_slope",
                "baseline_hazard_multiplier",
            ):
                if key in data and data[key] is not None:
                    overrides[key] = data[key]
            if "quirks" in data and data["quirks"] is not None:
                overrides["quirks"] = EtlQuirks.from_spec_dict(data["quirks"])
            return replace(base, **overrides)

        raw_quirks = data.get("quirks") or {}
        if not isinstance(raw_quirks, dict):
            raise SpecificationError("site.quirks must be a mapping")
        return cls(
            name=str(data["name"]),
            cdm_source_name=str(data["cdm_source_name"]),
            observation_mode=data["observation_mode"],
            median_obs_years=float(data["median_obs_years"]),
            lab_value_completeness=float(data["lab_value_completeness"]),
            inpatient_death_capture=float(data["inpatient_death_capture"]),
            outpatient_death_capture=float(data["outpatient_death_capture"]),
            discharge_coding_lag_days=float(data.get("discharge_coding_lag_days", 0.0)),
            ltfu_frailty_slope=float(data.get("ltfu_frailty_slope", 0.15)),
            baseline_hazard_multiplier=float(data.get("baseline_hazard_multiplier", 1.0)),
            quirks=EtlQuirks.from_spec_dict(raw_quirks),
        )

    def with_quirks(self, quirks: EtlQuirks) -> SiteProfile:
        """Return a copy of this site profile with updated ETL quirk toggles."""
        return replace(self, quirks=quirks)

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``SiteProfileSpec`` dictionary."""
        return {
            "name": self.name,
            "cdm_source_name": self.cdm_source_name,
            "observation_mode": self.observation_mode,
            "median_obs_years": float(self.median_obs_years),
            "lab_value_completeness": float(self.lab_value_completeness),
            "inpatient_death_capture": float(self.inpatient_death_capture),
            "outpatient_death_capture": float(self.outpatient_death_capture),
            "discharge_coding_lag_days": float(self.discharge_coding_lag_days),
            "ltfu_frailty_slope": float(self.ltfu_frailty_slope),
            "baseline_hazard_multiplier": float(self.baseline_hazard_multiplier),
            "quirks": self.quirks.to_spec_dict(),
        }
