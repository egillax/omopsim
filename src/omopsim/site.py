"""Declarative Layer-2 healthcare-system observation lens (``SiteProfile``)."""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal

from omopsim import _rust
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


def _require_bool(val: Any, label: str) -> bool:  # noqa: ANN401
    if not isinstance(val, bool):
        raise SpecificationError(f"{label} must be a boolean, got {val!r}")
    return val


def _require_float(val: Any, label: str) -> float:  # noqa: ANN401
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SpecificationError(f"{label} must be a number, got {val!r}")
    return float(val)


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
        _require_bool(self.drop_unit_concept_id, "EtlQuirks.drop_unit_concept_id")
        _require_bool(self.drop_reference_ranges, "EtlQuirks.drop_reference_ranges")
        _require_bool(self.drop_death_table, "EtlQuirks.drop_death_table")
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
            drop_unit_concept_id=_require_bool(
                data.get("drop_unit_concept_id", False), "site.quirks.drop_unit_concept_id"
            ),
            drop_reference_ranges=_require_bool(
                data.get("drop_reference_ranges", False), "site.quirks.drop_reference_ranges"
            ),
            drop_death_table=_require_bool(
                data.get("drop_death_table", False), "site.quirks.drop_death_table"
            ),
            truncate_lookback_days=data.get("truncate_lookback_days"),
            day0_outcome_leakage_prob=_require_float(
                data.get("day0_outcome_leakage_prob", 0.0), "site.quirks.day0_outcome_leakage_prob"
            ),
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
class MisclassificationProfile:
    """Strictly causal Layer-2 phenotype coding noise & misclassification lens.

    Controls outpatient/ER rule-out false positives, reverse miscoding of acute events
    into non-negative-control mimic codes, and ascertainment scaling while leaving
    Layer-1 biological truth (``bio_spec_sha256``), visits, observation periods, drugs,
    and labs invariant.

    Attributes:
        enabled: Master toggle (default ``False`` so baseline sites are unaffected).
        rule_out_fp_per_visit_prob: Per-visit probability of emitting an outpatient/ER
            rule-out / diagnostic-workup false-positive condition code.
        reverse_miscode_prob: Probability a true acute event (GI bleed, AMI, stroke,
            pneumonia) is miscoded as a non-NC mimic code (Layer-2 false negative).
        ascertainment_scale: Positive multiplier on condition ascertainment probability
            in ``[0.05, 2.0]`` (default ``1.0``).
    """

    enabled: bool = False
    rule_out_fp_per_visit_prob: float = 0.0
    reverse_miscode_prob: float = 0.0
    ascertainment_scale: float = 1.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "MisclassificationProfile.enabled")
        if (
            not math.isfinite(self.rule_out_fp_per_visit_prob)
            or not 0.0 <= self.rule_out_fp_per_visit_prob <= 0.5
        ):
            raise SpecificationError(
                f"rule_out_fp_per_visit_prob must be finite and in [0, 0.5], "
                f"got {self.rule_out_fp_per_visit_prob}"
            )
        if (
            not math.isfinite(self.reverse_miscode_prob)
            or not 0.0 <= self.reverse_miscode_prob <= 0.5
        ):
            raise SpecificationError(
                f"reverse_miscode_prob must be finite and in [0, 0.5], "
                f"got {self.reverse_miscode_prob}"
            )
        if (
            not math.isfinite(self.ascertainment_scale)
            or not 0.05 <= self.ascertainment_scale <= 2.0
        ):
            raise SpecificationError(
                f"ascertainment_scale must be finite and in [0.05, 2.0], "
                f"got {self.ascertainment_scale}"
            )

    @classmethod
    def none(cls) -> MisclassificationProfile:
        """Return a disabled misclassification profile (zero coding noise)."""
        return cls()

    @classmethod
    def realistic(cls, site: SitePresetName = "claims") -> MisclassificationProfile:
        """Return a realistic site-calibrated phenotype misclassification profile."""
        presets: dict[str, tuple[float, float, float]] = {
            "claims": (0.045, 0.14, 0.92),
            "ehr": (0.035, 0.10, 0.95),
            "gp": (0.025, 0.18, 0.88),
            "linked": (0.015, 0.05, 0.98),
        }
        if site not in presets:
            raise SpecificationError(
                f"Unknown site preset {site!r} for MisclassificationProfile.realistic(); "
                f"expected one of {sorted(presets)}"
            )
        fp, rev, asc = presets[site]
        return cls(
            enabled=True,
            rule_out_fp_per_visit_prob=fp,
            reverse_miscode_prob=rev,
            ascertainment_scale=asc,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> MisclassificationProfile:
        """Reconstruct a validated ``MisclassificationProfile`` from a spec or config dict."""
        return cls(
            enabled=_require_bool(data.get("enabled", False), "site.misclassification.enabled"),
            rule_out_fp_per_visit_prob=_require_float(
                data.get("rule_out_fp_per_visit_prob", 0.0),
                "site.misclassification.rule_out_fp_per_visit_prob",
            ),
            reverse_miscode_prob=_require_float(
                data.get("reverse_miscode_prob", 0.0),
                "site.misclassification.reverse_miscode_prob",
            ),
            ascertainment_scale=_require_float(
                data.get("ascertainment_scale", 1.0),
                "site.misclassification.ascertainment_scale",
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``MisclassificationSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "rule_out_fp_per_visit_prob": float(self.rule_out_fp_per_visit_prob),
            "reverse_miscode_prob": float(self.reverse_miscode_prob),
            "ascertainment_scale": float(self.ascertainment_scale),
        }


@dataclass(frozen=True, slots=True)
class SiteCalendarShock:
    """Layer-2 calendar-time care-utilization or ascertainment shock (e.g. lockdown)."""

    start_date: str
    end_date: str
    visit_rate_multiplier: float = 1.0
    ascertainment_multiplier: float = 1.0

    def __post_init__(self) -> None:
        s = _validate_iso_date(self.start_date, "SiteCalendarShock.start_date")
        e = _validate_iso_date(self.end_date, "SiteCalendarShock.end_date")
        if s > e:
            raise SpecificationError(
                f"SiteCalendarShock start_date ({self.start_date}) "
                f"must be <= end_date ({self.end_date})"
            )
        if (
            not math.isfinite(self.visit_rate_multiplier)
            or not 0.0 <= self.visit_rate_multiplier <= 5.0
        ):
            raise SpecificationError(
                f"visit_rate_multiplier must be finite and in [0, 5], "
                f"got {self.visit_rate_multiplier}"
            )
        if (
            not math.isfinite(self.ascertainment_multiplier)
            or not 0.05 <= self.ascertainment_multiplier <= 2.0
        ):
            raise SpecificationError(
                f"ascertainment_multiplier must be finite and in [0.05, 2.0], "
                f"got {self.ascertainment_multiplier}"
            )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> SiteCalendarShock:
        """Reconstruct a validated ``SiteCalendarShock`` from a dictionary."""
        return cls(
            start_date=str(data["start_date"]),
            end_date=str(data["end_date"]),
            visit_rate_multiplier=float(data.get("visit_rate_multiplier", 1.0)),
            ascertainment_multiplier=float(data.get("ascertainment_multiplier", 1.0)),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``SiteCalendarShockSpec`` dictionary."""
        return {
            "start_date": self.start_date,
            "end_date": self.end_date,
            "visit_rate_multiplier": float(self.visit_rate_multiplier),
            "ascertainment_multiplier": float(self.ascertainment_multiplier),
        }


@dataclass(frozen=True, slots=True)
class InpatientConfig:
    """Opt-in lean inpatient EHR enrichment (MAR 32818, daily IP labs, 30-day readmissions).

    Builds directly on inpatient/ICU ``visit_detail`` stays while keeping ~1.1-1.25x row
    overhead and 100% ``int32`` PK & OHDSI DQD compliance.
    """

    enabled: bool = False
    inpatient_mar_enabled: bool = True
    daily_ip_labs_enabled: bool = True
    readmission_30d_enabled: bool = True
    readmission_30d_rate_multiplier: float = 1.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "InpatientConfig.enabled")
        _require_bool(self.inpatient_mar_enabled, "InpatientConfig.inpatient_mar_enabled")
        _require_bool(self.daily_ip_labs_enabled, "InpatientConfig.daily_ip_labs_enabled")
        _require_bool(self.readmission_30d_enabled, "InpatientConfig.readmission_30d_enabled")
        if (
            not math.isfinite(self.readmission_30d_rate_multiplier)
            or not 0.0 <= self.readmission_30d_rate_multiplier <= 5.0
        ):
            raise SpecificationError(
                f"InpatientConfig.readmission_30d_rate_multiplier must be finite and in [0, 5], "
                f"got {self.readmission_30d_rate_multiplier}"
            )

    @classmethod
    def disabled(cls) -> InpatientConfig:
        """Return a disabled inpatient enrichment configuration."""
        return cls()

    @classmethod
    def realistic(cls, *, readmission_30d_rate_multiplier: float = 1.0) -> InpatientConfig:
        """Return realistic opt-in inpatient MAR, daily IP labs, and 30-day readmission settings."""
        return cls(
            enabled=True,
            inpatient_mar_enabled=True,
            daily_ip_labs_enabled=True,
            readmission_30d_enabled=True,
            readmission_30d_rate_multiplier=readmission_30d_rate_multiplier,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> InpatientConfig:
        """Reconstruct a validated ``InpatientConfig`` from a dictionary."""
        return cls(
            enabled=_require_bool(data.get("enabled", False), "site.inpatient.enabled"),
            inpatient_mar_enabled=_require_bool(
                data.get("inpatient_mar_enabled", True), "site.inpatient.inpatient_mar_enabled"
            ),
            daily_ip_labs_enabled=_require_bool(
                data.get("daily_ip_labs_enabled", True), "site.inpatient.daily_ip_labs_enabled"
            ),
            readmission_30d_enabled=_require_bool(
                data.get("readmission_30d_enabled", True), "site.inpatient.readmission_30d_enabled"
            ),
            readmission_30d_rate_multiplier=_require_float(
                data.get("readmission_30d_rate_multiplier", 1.0),
                "site.inpatient.readmission_30d_rate_multiplier",
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``InpatientSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "inpatient_mar_enabled": self.inpatient_mar_enabled,
            "daily_ip_labs_enabled": self.daily_ip_labs_enabled,
            "readmission_30d_enabled": self.readmission_30d_enabled,
            "readmission_30d_rate_multiplier": float(self.readmission_30d_rate_multiplier),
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
        misclassification: Optional strictly causal Layer-2 phenotype coding noise lens.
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
    staggered_entry_fraction: float = 0.0
    icd_transition_date: str | None = None
    coding_granularity: float = 1.0
    calendar_shocks: tuple[SiteCalendarShock, ...] = ()
    quirks: EtlQuirks = EtlQuirks()
    misclassification: MisclassificationProfile = MisclassificationProfile()
    inpatient: InpatientConfig = InpatientConfig()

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
        if (
            not math.isfinite(self.staggered_entry_fraction)
            or not 0.0 <= self.staggered_entry_fraction <= 0.95
        ):
            raise SpecificationError(
                f"staggered_entry_fraction must be finite and in [0, 0.95], "
                f"got {self.staggered_entry_fraction}"
            )
        if self.icd_transition_date is not None:
            _validate_iso_date(self.icd_transition_date, "SiteProfile.icd_transition_date")
        if not math.isfinite(self.coding_granularity) or not 0.0 <= self.coding_granularity <= 2.0:
            raise SpecificationError(
                f"coding_granularity must be finite and in [0, 2], got {self.coding_granularity}"
            )
        for sh in self.calendar_shocks:
            if not isinstance(sh, SiteCalendarShock):
                raise SpecificationError(
                    f"SiteProfile.calendar_shocks elements must be SiteCalendarShock, "
                    f"got {type(sh).__name__}"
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
                "staggered_entry_fraction",
                "icd_transition_date",
                "coding_granularity",
            ):
                if key in data and data[key] is not None:
                    overrides[key] = data[key]
            if "calendar_shocks" in data and data["calendar_shocks"] is not None:
                raw_shocks = data["calendar_shocks"]
                if not isinstance(raw_shocks, (list, tuple)):
                    raise SpecificationError("site.calendar_shocks must be a list")
                overrides["calendar_shocks"] = tuple(
                    SiteCalendarShock.from_spec_dict(sh) for sh in raw_shocks
                )
            if "quirks" in data and data["quirks"] is not None:
                overrides["quirks"] = EtlQuirks.from_spec_dict(data["quirks"])
            if "misclassification" in data and data["misclassification"] is not None:
                overrides["misclassification"] = MisclassificationProfile.from_spec_dict(
                    data["misclassification"]
                )
            if "inpatient" in data and data["inpatient"] is not None:
                overrides["inpatient"] = InpatientConfig.from_spec_dict(data["inpatient"])
            return replace(base, **overrides)

        raw_quirks = data.get("quirks") or {}
        if not isinstance(raw_quirks, dict):
            raise SpecificationError("site.quirks must be a mapping")
        raw_mc = data.get("misclassification") or {}
        if not isinstance(raw_mc, dict):
            raise SpecificationError("site.misclassification must be a mapping")
        raw_ip = data.get("inpatient") or {}
        if not isinstance(raw_ip, dict):
            raise SpecificationError("site.inpatient must be a mapping")
        raw_shocks = data.get("calendar_shocks") or ()
        if not isinstance(raw_shocks, (list, tuple)):
            raise SpecificationError("site.calendar_shocks must be a list")
        raw_icd = data.get("icd_transition_date")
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
            staggered_entry_fraction=float(data.get("staggered_entry_fraction", 0.0)),
            icd_transition_date=None if raw_icd is None else str(raw_icd),
            coding_granularity=float(data.get("coding_granularity", 1.0)),
            calendar_shocks=tuple(SiteCalendarShock.from_spec_dict(sh) for sh in raw_shocks),
            quirks=EtlQuirks.from_spec_dict(raw_quirks),
            misclassification=MisclassificationProfile.from_spec_dict(raw_mc),
            inpatient=InpatientConfig.from_spec_dict(raw_ip),
        )

    def with_quirks(self, quirks: EtlQuirks) -> SiteProfile:
        """Return a copy of this site profile with updated ETL quirk toggles."""
        return replace(self, quirks=quirks)

    def with_misclassification(self, misclassification: MisclassificationProfile) -> SiteProfile:
        """Return a copy of this site profile with updated phenotype misclassification settings."""
        return replace(self, misclassification=misclassification)

    def with_inpatient(self, inpatient: InpatientConfig) -> SiteProfile:
        """Return a copy of this site profile with updated opt-in inpatient EHR enrichment."""
        return replace(self, inpatient=inpatient)

    def with_calendar_shocks(self, *shocks: SiteCalendarShock) -> SiteProfile:
        """Return a copy of this site profile with updated Layer-2 calendar shocks."""
        for sh in shocks:
            if not isinstance(sh, SiteCalendarShock):
                raise SpecificationError(
                    f"SiteProfile.with_calendar_shocks expects SiteCalendarShock instances, "
                    f"got {type(sh).__name__}"
                )
        return replace(self, calendar_shocks=tuple(shocks))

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
            "staggered_entry_fraction": float(self.staggered_entry_fraction),
            "icd_transition_date": self.icd_transition_date,
            "coding_granularity": float(self.coding_granularity),
            "calendar_shocks": [sh.to_spec_dict() for sh in self.calendar_shocks],
            "quirks": self.quirks.to_spec_dict(),
            "misclassification": self.misclassification.to_spec_dict(),
            "inpatient": self.inpatient.to_spec_dict(),
        }
