"""Declarative Layer-2 healthcare-system observation lens (``SiteProfile``)."""

from __future__ import annotations

import json
import math
import re
import warnings
from dataclasses import dataclass, replace
from datetime import date
from typing import Any, Literal, cast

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


def _require_str(val: Any, label: str) -> str:  # noqa: ANN401
    if not isinstance(val, str):
        raise SpecificationError(f"{label} must be a string, got {val!r}")
    return val


def _require_mapping(val: Any, label: str) -> dict[str, Any]:  # noqa: ANN401
    if not isinstance(val, dict):
        raise SpecificationError(f"{label} must be a mapping, got {type(val).__name__}")
    return val


def _require_optional_mapping(data: dict[str, Any], key: str, label: str) -> dict[str, Any]:
    raw = data.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SpecificationError(f"{label} must be a mapping, got {type(raw).__name__}")
    return raw


def _require_key(data: dict[str, Any], key: str, ctx: str) -> Any:  # noqa: ANN401
    if key not in data:
        raise SpecificationError(f"{ctx} requires {key!r}")
    return data[key]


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
        data = _require_mapping(data, "site.quirks")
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
    rule_out_repeat_prob: float | None = None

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
        if self.rule_out_repeat_prob is not None:
            rp = self.rule_out_repeat_prob
            if (
                isinstance(rp, bool)
                or not isinstance(rp, (int, float))
                or not math.isfinite(rp)
                or not 0.0 <= rp <= 0.8
            ):
                raise SpecificationError(
                    f"rule_out_repeat_prob must be finite and in [0, 0.8], got {rp!r}"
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
        data = _require_mapping(data, "site.misclassification")
        raw_rp = data.get("rule_out_repeat_prob")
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
            rule_out_repeat_prob=(
                None
                if raw_rp is None
                else _require_float(raw_rp, "site.misclassification.rule_out_repeat_prob")
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``MisclassificationSpec`` dictionary."""
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "rule_out_fp_per_visit_prob": float(self.rule_out_fp_per_visit_prob),
            "reverse_miscode_prob": float(self.reverse_miscode_prob),
            "ascertainment_scale": float(self.ascertainment_scale),
        }
        if self.rule_out_repeat_prob is not None:
            out["rule_out_repeat_prob"] = float(self.rule_out_repeat_prob)
        return out


@dataclass(frozen=True, slots=True)
class ObservationWeights:
    """Optional 10-element Layer-2 observation-process log-hazard / log-rate weights.

    Weight order matches ``[age_z, u1, u2, u3, u4, u5, deprivation, care_seeking,
    comorbidity_z, u_unobs]`` with each element finite and in ``[-5.0, 5.0]``.
    """

    ltfu: tuple[float, ...] | None = None
    visit: tuple[float, ...] | None = None
    lab_order: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        for lbl, vec in (
            ("ltfu", self.ltfu),
            ("visit", self.visit),
            ("lab_order", self.lab_order),
        ):
            if vec is None:
                continue
            if len(vec) != 10:
                raise SpecificationError(
                    f"ObservationWeights.{lbl} must have length 10, got {len(vec)}"
                )
            for idx, w in enumerate(vec):
                if (
                    isinstance(w, bool)
                    or not isinstance(w, (int, float))
                    or not math.isfinite(w)
                    or not -5.0 <= w <= 5.0
                ):
                    raise SpecificationError(
                        f"ObservationWeights.{lbl}[{idx}] must be finite and in [-5, 5], got {w!r}"
                    )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> ObservationWeights:
        """Reconstruct a validated ``ObservationWeights`` from a dictionary."""
        mapping = _require_mapping(data, "site.observation_weights")

        def _parse_vec(key: str) -> tuple[float, ...] | None:
            raw = mapping.get(key)
            if raw is None:
                return None
            if not isinstance(raw, (list, tuple)) or len(raw) != 10:
                raise SpecificationError(
                    f"site.observation_weights.{key} must be a 10-element sequence"
                )
            return tuple(
                _require_float(v, f"site.observation_weights.{key}[{i}]") for i, v in enumerate(raw)
            )

        return cls(
            ltfu=_parse_vec("ltfu"),
            visit=_parse_vec("visit"),
            lab_order=_parse_vec("lab_order"),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``ObservationWeightsSpec`` dictionary (omitting ``None``)."""
        out: dict[str, Any] = {}
        if self.ltfu is not None:
            out["ltfu"] = [float(v) for v in self.ltfu]
        if self.visit is not None:
            out["visit"] = [float(v) for v in self.visit]
        if self.lab_order is not None:
            out["lab_order"] = [float(v) for v in self.lab_order]
        return out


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
        mapping = _require_mapping(data, "SiteCalendarShock config")
        return cls(
            start_date=_require_str(
                _require_key(mapping, "start_date", "SiteCalendarShock config"),
                "site_calendar_shock.start_date",
            ),
            end_date=_require_str(
                _require_key(mapping, "end_date", "SiteCalendarShock config"),
                "site_calendar_shock.end_date",
            ),
            visit_rate_multiplier=_require_float(
                mapping.get("visit_rate_multiplier", 1.0),
                "site_calendar_shock.visit_rate_multiplier",
            ),
            ascertainment_multiplier=_require_float(
                mapping.get("ascertainment_multiplier", 1.0),
                "site_calendar_shock.ascertainment_multiplier",
            ),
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
        data = _require_mapping(data, "site.inpatient")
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
    observation_weights: ObservationWeights | None = None
    er_visit_rate_scale: float | None = None
    capture_race_ethnicity: bool | None = None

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
        if self.observation_weights is not None and not isinstance(
            self.observation_weights, ObservationWeights
        ):
            raise SpecificationError(
                f"SiteProfile.observation_weights must be ObservationWeights or None, "
                f"got {type(self.observation_weights).__name__}"
            )
        if self.er_visit_rate_scale is not None:
            er_s = self.er_visit_rate_scale
            if (
                isinstance(er_s, bool)
                or not isinstance(er_s, (int, float))
                or not math.isfinite(er_s)
                or not 0.0 <= er_s <= 5.0
            ):
                raise SpecificationError(
                    f"SiteProfile.er_visit_rate_scale must be finite and in [0, 5], got {er_s!r}"
                )
        if self.capture_race_ethnicity is not None:
            _require_bool(self.capture_race_ethnicity, "SiteProfile.capture_race_ethnicity")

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
        mapping = _require_mapping(data, "site")
        if "preset" in mapping and "observation_mode" not in mapping:
            raw_preset = _require_str(mapping["preset"], "site.preset")
            raw_cdm_src = mapping.get("cdm_source_name")
            if raw_cdm_src is not None:
                _require_str(raw_cdm_src, "site.cdm_source_name")
            base = cls.preset(
                cast(SitePresetName, raw_preset),
                cdm_source_name=raw_cdm_src,
            )
            overrides: dict[str, Any] = {}
            for key in ("name", "cdm_source_name", "icd_transition_date"):
                if key in mapping and mapping[key] is not None:
                    overrides[key] = _require_str(mapping[key], f"site.{key}")
            for key in (
                "median_obs_years",
                "lab_value_completeness",
                "inpatient_death_capture",
                "outpatient_death_capture",
                "discharge_coding_lag_days",
                "ltfu_frailty_slope",
                "baseline_hazard_multiplier",
                "staggered_entry_fraction",
                "coding_granularity",
                "er_visit_rate_scale",
            ):
                if key in mapping and mapping[key] is not None:
                    overrides[key] = _require_float(mapping[key], f"site.{key}")
            if (
                "capture_race_ethnicity" in mapping
                and mapping["capture_race_ethnicity"] is not None
            ):
                overrides["capture_race_ethnicity"] = _require_bool(
                    mapping["capture_race_ethnicity"], "site.capture_race_ethnicity"
                )
            if "observation_weights" in mapping and mapping["observation_weights"] is not None:
                raw_ow = _require_mapping(
                    mapping["observation_weights"], "site.observation_weights"
                )
                overrides["observation_weights"] = ObservationWeights.from_spec_dict(raw_ow)
            if "calendar_shocks" in mapping and mapping["calendar_shocks"] is not None:
                raw_shocks = mapping["calendar_shocks"]
                if not isinstance(raw_shocks, (list, tuple)):
                    raise SpecificationError("site.calendar_shocks must be a list")
                overrides["calendar_shocks"] = tuple(
                    SiteCalendarShock.from_spec_dict(sh) for sh in raw_shocks
                )
            if "quirks" in mapping and mapping["quirks"] is not None:
                raw_q = _require_mapping(mapping["quirks"], "site.quirks")
                overrides["quirks"] = EtlQuirks.from_spec_dict(raw_q)
            if "misclassification" in mapping and mapping["misclassification"] is not None:
                raw_m = _require_mapping(mapping["misclassification"], "site.misclassification")
                overrides["misclassification"] = MisclassificationProfile.from_spec_dict(raw_m)
            if "inpatient" in mapping and mapping["inpatient"] is not None:
                raw_i = _require_mapping(mapping["inpatient"], "site.inpatient")
                overrides["inpatient"] = InpatientConfig.from_spec_dict(raw_i)
            return replace(base, **overrides)

        raw_quirks = _require_optional_mapping(mapping, "quirks", "site.quirks")
        raw_mc = _require_optional_mapping(mapping, "misclassification", "site.misclassification")
        raw_ip = _require_optional_mapping(mapping, "inpatient", "site.inpatient")
        raw_shocks = mapping.get("calendar_shocks")
        if raw_shocks is None:
            raw_shocks = ()
        if not isinstance(raw_shocks, (list, tuple)):
            raise SpecificationError("site.calendar_shocks must be a list")
        raw_icd = mapping.get("icd_transition_date")
        if raw_icd is not None:
            _require_str(raw_icd, "site.icd_transition_date")
        raw_ow_full = mapping.get("observation_weights")
        obs_weights = (
            None
            if raw_ow_full is None
            else ObservationWeights.from_spec_dict(
                _require_mapping(raw_ow_full, "site.observation_weights")
            )
        )
        raw_er_s = mapping.get("er_visit_rate_scale")
        er_scale = (
            None if raw_er_s is None else _require_float(raw_er_s, "site.er_visit_rate_scale")
        )
        raw_cap_re = mapping.get("capture_race_ethnicity")
        cap_re = (
            None if raw_cap_re is None else _require_bool(raw_cap_re, "site.capture_race_ethnicity")
        )
        return cls(
            name=_require_str(_require_key(mapping, "name", "SiteProfile config"), "site.name"),
            cdm_source_name=_require_str(
                _require_key(mapping, "cdm_source_name", "SiteProfile config"),
                "site.cdm_source_name",
            ),
            observation_mode=cast(
                ObservationMode,
                _require_str(
                    _require_key(mapping, "observation_mode", "SiteProfile config"),
                    "site.observation_mode",
                ),
            ),
            median_obs_years=_require_float(
                _require_key(mapping, "median_obs_years", "SiteProfile config"),
                "site.median_obs_years",
            ),
            lab_value_completeness=_require_float(
                _require_key(mapping, "lab_value_completeness", "SiteProfile config"),
                "site.lab_value_completeness",
            ),
            inpatient_death_capture=_require_float(
                _require_key(mapping, "inpatient_death_capture", "SiteProfile config"),
                "site.inpatient_death_capture",
            ),
            outpatient_death_capture=_require_float(
                _require_key(mapping, "outpatient_death_capture", "SiteProfile config"),
                "site.outpatient_death_capture",
            ),
            discharge_coding_lag_days=_require_float(
                mapping.get("discharge_coding_lag_days", 0.0), "site.discharge_coding_lag_days"
            ),
            ltfu_frailty_slope=_require_float(
                mapping.get("ltfu_frailty_slope", 0.15), "site.ltfu_frailty_slope"
            ),
            baseline_hazard_multiplier=_require_float(
                mapping.get("baseline_hazard_multiplier", 1.0), "site.baseline_hazard_multiplier"
            ),
            staggered_entry_fraction=_require_float(
                mapping.get("staggered_entry_fraction", 0.0), "site.staggered_entry_fraction"
            ),
            icd_transition_date=raw_icd,
            coding_granularity=_require_float(
                mapping.get("coding_granularity", 1.0), "site.coding_granularity"
            ),
            calendar_shocks=tuple(SiteCalendarShock.from_spec_dict(sh) for sh in raw_shocks),
            quirks=EtlQuirks.from_spec_dict(raw_quirks),
            misclassification=MisclassificationProfile.from_spec_dict(raw_mc),
            inpatient=InpatientConfig.from_spec_dict(raw_ip),
            observation_weights=obs_weights,
            er_visit_rate_scale=er_scale,
            capture_race_ethnicity=cap_re,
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

    def with_observation_weights(
        self, observation_weights: ObservationWeights | None
    ) -> SiteProfile:
        """Return a copy of this site profile with updated orthogonal observation weights."""
        return replace(self, observation_weights=observation_weights)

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
        out: dict[str, Any] = {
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
        if self.observation_weights is not None:
            out["observation_weights"] = self.observation_weights.to_spec_dict()
        if self.er_visit_rate_scale is not None:
            out["er_visit_rate_scale"] = float(self.er_visit_rate_scale)
        if self.capture_race_ethnicity is not None:
            out["capture_race_ethnicity"] = self.capture_race_ethnicity
        return out
