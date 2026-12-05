"""Declarative Layer-1 clinical and biological DGP specification."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Any

from omopsim._errors import SpecificationError
from omopsim._spec import (
    parse_strict_iso_date as _validate_iso_date,
)
from omopsim._spec import (
    require_bool as _require_bool,
)
from omopsim._spec import (
    require_float as _require_float,
)
from omopsim._spec import (
    require_int as _require_int,
)
from omopsim._spec import (
    require_key as _require_key,
)
from omopsim._spec import (
    require_mapping as _require_mapping,
)
from omopsim._spec import (
    require_optional_mapping as _require_optional_mapping,
)
from omopsim._spec import (
    require_str as _require_str,
)

_MAX_INT32: int = (1 << 31) - 1
_PRIMARY_OUTCOME_CONCEPT_IDS: frozenset[int] = frozenset({192_671, 443_454, 312_327})
MAX_DRUG_EFFECTS: int = 64

# Core hazard-modeled Layer-1 endpoints (0 = all-cause mortality) that support exact
# multiplicative hazard scaling for both protective (hr < 1) and harmful (hr > 1) effects.
CORE_EFFECT_OUTCOME_IDS: frozenset[int] = frozenset(
    {
        0,  # death
        312_327,  # Acute myocardial infarction
        316_139,  # Heart failure
        443_454,  # Cerebral infarction (stroke)
        46_271_022,  # Chronic kidney disease
        192_671,  # Gastrointestinal hemorrhage
        255_848,  # Pneumonia
        4_182_210,  # Dementia
        31_967,  # Nausea
    }
)

DRUG_INGREDIENT_ALIASES: dict[str, int] = {
    # 4-class antihypertensives (LEGEND-HTN)
    "lisinopril": 1_308_216,
    "acei": 1_308_216,
    "losartan": 1_367_500,
    "arb": 1_367_500,
    "amlodipine": 1_332_418,
    "ccb": 1_332_418,
    "hydrochlorothiazide": 974_166,
    "hctz": 974_166,
    "thz": 974_166,
    # T2DM 1st- and 2nd-line agents (LEGEND-T2DM)
    "metformin": 1_503_297,
    "glipizide": 1_560_171,
    "su": 1_560_171,
    "empagliflozin": 45_774_751,
    "sglt2i": 45_774_751,
    "sitagliptin": 1_580_747,
    "dpp4i": 1_580_747,
    "semaglutide": 793_143,
    "glp1ra": 793_143,
    # Cardiovascular / Anticoagulation / NSAIDs / PPI
    "atorvastatin": 1_545_958,
    "statin": 1_545_958,
    "metoprolol": 1_307_046,
    "furosemide": 956_874,
    "aspirin": 1_112_807,
    "warfarin": 1_310_149,
    "apixaban": 43_013_024,
    "rivaroxaban": 40_241_331,
    "celecoxib": 1_118_084,
    "diclofenac": 1_124_300,
    "naproxen": 1_115_008,
    "ibuprofen": 1_177_480,
    "omeprazole": 923_645,
    "ppi": 923_645,
    # Mental health / Respiratory / Aging
    "sertraline": 739_138,
    "fluoxetine": 755_695,
    "citalopram": 797_617,
    "venlafaxine": 743_670,
    "albuterol": 1_154_343,
    "tiotropium": 1_106_776,
    "prednisone": 1_551_099,
    "amoxicillin": 1_713_332,
    "azithromycin": 1_734_104,
    "donepezil": 715_997,
    "memantine": 701_322,
}

OUTCOME_CONCEPT_ALIASES: dict[str, int] = {
    # Core hazard-modeled endpoints
    "death": 0,
    "all_cause_death": 0,
    "mortality": 0,
    "ami": 312_327,
    "mi": 312_327,
    "acute_myocardial_infarction": 312_327,
    "chf": 316_139,
    "hf": 316_139,
    "heart_failure": 316_139,
    "stroke": 443_454,
    "ischemic_stroke": 443_454,
    "ckd": 46_271_022,
    "chronic_kidney_disease": 46_271_022,
    "gibleed": 192_671,
    "gi_bleed": 192_671,
    "gastrointestinal_hemorrhage": 192_671,
    "pneumonia": 255_848,
    "dementia": 4_182_210,
    "nausea": 31_967,
    # Verified Athena SNOMED safety endpoints (e.g., LEGEND-HTN safety outcomes)
    "hypokalemia": 437_833,
    "hyponatremia": 435_515,
    "hyperkalemia": 434_610,
    "cough": 254_761,
    "angioedema": 432_791,
    "aki": 197_320,
    "acute_kidney_injury": 197_320,
    "gout": 440_674,
    "hypotension": 317_002,
    "syncope": 4_206_148,
}


def resolve_drug_ingredient(drug: str | int) -> int:
    """Resolve a human-readable drug/class name or OMOP RxNorm ingredient ID."""
    if isinstance(drug, int) and not isinstance(drug, bool):
        if 1 <= drug <= _MAX_INT32:
            return drug
        raise SpecificationError(
            f"drug ingredient_concept_id must be in 1..={_MAX_INT32}, got {drug!r}"
        )
    if isinstance(drug, str):
        key = drug.strip().lower().replace("-", "_").replace(" ", "_")
        if key in DRUG_INGREDIENT_ALIASES:
            return DRUG_INGREDIENT_ALIASES[key]
        if key.isdigit():
            val = int(key)
            if 1 <= val <= _MAX_INT32:
                return val
    raise SpecificationError(
        f"Unknown drug {drug!r}; pass a positive RxNorm ingredient_concept_id or one of: "
        f"{', '.join(sorted(DRUG_INGREDIENT_ALIASES))}"
    )


def resolve_outcome_concept(outcome: str | int) -> int:
    """Resolve a human-readable outcome name or OMOP condition concept ID (0 = death)."""
    if isinstance(outcome, int) and not isinstance(outcome, bool):
        if 0 <= outcome <= _MAX_INT32:
            return outcome
        raise SpecificationError(f"outcome_concept_id must be in 0..={_MAX_INT32}, got {outcome!r}")
    if isinstance(outcome, str):
        key = outcome.strip().lower().replace("-", "_").replace(" ", "_")
        if key in OUTCOME_CONCEPT_ALIASES:
            return OUTCOME_CONCEPT_ALIASES[key]
        if key.isdigit():
            val = int(key)
            if 0 <= val <= _MAX_INT32:
                return val
    raise SpecificationError(
        f"Unknown outcome {outcome!r}; pass an OMOP condition_concept_id (0 = death) or one of: "
        f"{', '.join(sorted(OUTCOME_CONCEPT_ALIASES))}"
    )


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
        mapping = _require_mapping(data, "PathwayOverride config")
        raw_pathway = _require_str(
            _require_key(mapping, "pathway", "PathwayOverride config"),
            "pathway_override.pathway",
        )
        raw_hr = mapping.get("true_log_hr")
        raw_cs = mapping.get("confounding_strength")
        return cls(
            pathway=raw_pathway,
            prevalence_multiplier=_require_float(
                mapping.get("prevalence_multiplier", 1.0),
                "pathway_override.prevalence_multiplier",
            ),
            true_log_hr=(
                None if raw_hr is None else _require_float(raw_hr, "pathway_override.true_log_hr")
            ),
            confounding_strength=(
                None
                if raw_cs is None
                else _require_float(raw_cs, "pathway_override.confounding_strength")
            ),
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
        mapping = _require_mapping(data, "ClinicalCalendarShock config")
        return cls(
            start_date=_require_str(
                _require_key(mapping, "start_date", "ClinicalCalendarShock config"),
                "clinical_calendar_shock.start_date",
            ),
            end_date=_require_str(
                _require_key(mapping, "end_date", "ClinicalCalendarShock config"),
                "clinical_calendar_shock.end_date",
            ),
            pathway=_require_str(
                _require_key(mapping, "pathway", "ClinicalCalendarShock config"),
                "clinical_calendar_shock.pathway",
            ),
            hazard_multiplier=_require_float(
                mapping.get("hazard_multiplier", 1.0),
                "clinical_calendar_shock.hazard_multiplier",
            ),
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
    htn_discontinuation_annual_rate: float = 0.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "DrugUtilizationConfig.enabled")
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
        if (
            not math.isfinite(self.htn_discontinuation_annual_rate)
            or not 0.0 <= self.htn_discontinuation_annual_rate <= 5.0
        ):
            raise SpecificationError(
                "DrugUtilizationConfig.htn_discontinuation_annual_rate must be finite and "
                f"in [0, 5], got {self.htn_discontinuation_annual_rate}"
            )

    @classmethod
    def none(cls) -> DrugUtilizationConfig:
        """Return a disabled drug-utilization dynamics config."""
        return cls()

    @classmethod
    def realistic(cls, *, htn_discontinuation_annual_rate: float = 0.0) -> DrugUtilizationConfig:
        """Return a realistic chronic-disease switching, titration, and stockpiling config."""
        return cls(
            enabled=True,
            acei_to_arb_switch_prob=0.18,
            warfarin_to_doac_switch_prob=0.22,
            metformin_titration_prob=0.45,
            statin_titration_prob=0.30,
            stockpiling_prob=0.15,
            gap_noise_scale=1.25,
            htn_discontinuation_annual_rate=htn_discontinuation_annual_rate,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> DrugUtilizationConfig:
        """Reconstruct a validated ``DrugUtilizationConfig`` from a dictionary."""
        mapping = _require_mapping(data, "clinical.drug_utilization")
        return cls(
            enabled=_require_bool(mapping.get("enabled", False), "drug_utilization.enabled"),
            acei_to_arb_switch_prob=_require_float(
                mapping.get("acei_to_arb_switch_prob", 0.0),
                "drug_utilization.acei_to_arb_switch_prob",
            ),
            warfarin_to_doac_switch_prob=_require_float(
                mapping.get("warfarin_to_doac_switch_prob", 0.0),
                "drug_utilization.warfarin_to_doac_switch_prob",
            ),
            metformin_titration_prob=_require_float(
                mapping.get("metformin_titration_prob", 0.0),
                "drug_utilization.metformin_titration_prob",
            ),
            statin_titration_prob=_require_float(
                mapping.get("statin_titration_prob", 0.0),
                "drug_utilization.statin_titration_prob",
            ),
            stockpiling_prob=_require_float(
                mapping.get("stockpiling_prob", 0.0),
                "drug_utilization.stockpiling_prob",
            ),
            gap_noise_scale=_require_float(
                mapping.get("gap_noise_scale", 1.0),
                "drug_utilization.gap_noise_scale",
            ),
            htn_discontinuation_annual_rate=_require_float(
                mapping.get("htn_discontinuation_annual_rate", 0.0),
                "drug_utilization.htn_discontinuation_annual_rate",
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``DrugUtilizationSpec`` dictionary."""
        out: dict[str, Any] = {
            "enabled": self.enabled,
            "acei_to_arb_switch_prob": float(self.acei_to_arb_switch_prob),
            "warfarin_to_doac_switch_prob": float(self.warfarin_to_doac_switch_prob),
            "metformin_titration_prob": float(self.metformin_titration_prob),
            "statin_titration_prob": float(self.statin_titration_prob),
            "stockpiling_prob": float(self.stockpiling_prob),
            "gap_noise_scale": float(self.gap_noise_scale),
        }
        if self.htn_discontinuation_annual_rate != 0.0:
            out["htn_discontinuation_annual_rate"] = float(self.htn_discontinuation_annual_rate)
        return out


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
        _require_bool(self.enabled, "SccsScenarioConfig.enabled")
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
            or not isinstance(self.exposure_duration_days, int)
            or not 1 <= self.exposure_duration_days <= 60
        ):
            raise SpecificationError(
                f"exposure_duration_days must be an integer in 1..=60 (DQD safe), "
                f"got {self.exposure_duration_days!r}"
            )
        if (
            isinstance(self.exposure_min_gap_days, bool)
            or not isinstance(self.exposure_min_gap_days, int)
            or not 0 <= self.exposure_min_gap_days <= 365
        ):
            raise SpecificationError(
                f"exposure_min_gap_days must be an integer in 0..=365, "
                f"got {self.exposure_min_gap_days!r}"
            )
        if (
            isinstance(self.risk_window_start_days, bool)
            or not isinstance(self.risk_window_start_days, int)
            or isinstance(self.risk_window_end_days, bool)
            or not isinstance(self.risk_window_end_days, int)
            or self.risk_window_start_days < 0
            or self.risk_window_end_days < self.risk_window_start_days
            or self.risk_window_end_days > 365
        ):
            raise SpecificationError(
                "risk_window_start_days..=risk_window_end_days must be integers satisfying "
                "0 <= start <= end <= 365"
            )
        if (
            isinstance(self.refractory_days, bool)
            or not isinstance(self.refractory_days, int)
            or not 0 <= self.refractory_days <= 90
        ):
            raise SpecificationError(
                f"refractory_days must be an integer in 0..=90, got {self.refractory_days!r}"
            )
        for lbl, amp in (
            ("seasonality_amp_exposure", self.seasonality_amp_exposure),
            ("seasonality_amp_outcome", self.seasonality_amp_outcome),
        ):
            if not math.isfinite(amp) or not -2.5 <= amp <= 2.5:
                raise SpecificationError(f"{lbl} must be finite and in [-2.5, 2.5], got {amp}")
        if (
            not math.isfinite(self.seasonality_peak_day)
            or not 0.0 <= self.seasonality_peak_day <= 366.0
        ):
            raise SpecificationError(
                f"seasonality_peak_day must be finite and in [0, 366], "
                f"got {self.seasonality_peak_day}"
            )
        if (
            isinstance(self.event_exposure_deferral_days, bool)
            or not isinstance(self.event_exposure_deferral_days, int)
            or not 0 <= self.event_exposure_deferral_days <= 180
        ):
            raise SpecificationError(
                f"event_exposure_deferral_days must be an integer in 0..=180, "
                f"got {self.event_exposure_deferral_days!r}"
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
            or not isinstance(self.post_event_mortality_days, int)
            or not 0 <= self.post_event_mortality_days <= 365
        ):
            raise SpecificationError(
                f"post_event_mortality_days must be an integer in 0..=365, "
                f"got {self.post_event_mortality_days!r}"
            )
        for lbl, cid in (
            ("exposure_drug_concept_id", self.exposure_drug_concept_id),
            ("exposure_ingredient_concept_id", self.exposure_ingredient_concept_id),
            ("outcome_concept_id", self.outcome_concept_id),
        ):
            if isinstance(cid, bool) or not isinstance(cid, int) or not 1 <= cid <= _MAX_INT32:
                raise SpecificationError(
                    f"{lbl} must be an integer in 1..={_MAX_INT32}, got {cid!r}"
                )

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
        data = _require_mapping(data, "clinical.sccs")
        return cls(
            enabled=_require_bool(data.get("enabled", False), "sccs.enabled"),
            true_irr=_require_float(data.get("true_irr", 1.0), "sccs.true_irr"),
            exposure_annual_rate=_require_float(
                data.get("exposure_annual_rate", 0.30), "sccs.exposure_annual_rate"
            ),
            baseline_outcome_annual_rate=_require_float(
                data.get("baseline_outcome_annual_rate", 0.0025),
                "sccs.baseline_outcome_annual_rate",
            ),
            exposure_duration_days=_require_int(
                data.get("exposure_duration_days", 14), "sccs.exposure_duration_days"
            ),
            exposure_min_gap_days=_require_int(
                data.get("exposure_min_gap_days", 30), "sccs.exposure_min_gap_days"
            ),
            risk_window_start_days=_require_int(
                data.get("risk_window_start_days", 1), "sccs.risk_window_start_days"
            ),
            risk_window_end_days=_require_int(
                data.get("risk_window_end_days", 28), "sccs.risk_window_end_days"
            ),
            refractory_days=_require_int(data.get("refractory_days", 7), "sccs.refractory_days"),
            seasonality_amp_exposure=_require_float(
                data.get("seasonality_amp_exposure", 0.0), "sccs.seasonality_amp_exposure"
            ),
            seasonality_amp_outcome=_require_float(
                data.get("seasonality_amp_outcome", 0.0), "sccs.seasonality_amp_outcome"
            ),
            seasonality_peak_day=_require_float(
                data.get("seasonality_peak_day", 15.0), "sccs.seasonality_peak_day"
            ),
            event_exposure_deferral_days=_require_int(
                data.get("event_exposure_deferral_days", 0), "sccs.event_exposure_deferral_days"
            ),
            event_exposure_deferral_rr=_require_float(
                data.get("event_exposure_deferral_rr", 1.0), "sccs.event_exposure_deferral_rr"
            ),
            post_event_contraindication_rr=_require_float(
                data.get("post_event_contraindication_rr", 1.0),
                "sccs.post_event_contraindication_rr",
            ),
            post_event_mortality_log_hr=_require_float(
                data.get("post_event_mortality_log_hr", 0.0), "sccs.post_event_mortality_log_hr"
            ),
            post_event_mortality_days=_require_int(
                data.get("post_event_mortality_days", 30), "sccs.post_event_mortality_days"
            ),
            exposure_drug_concept_id=_require_int(
                data.get("exposure_drug_concept_id", DEFAULT_SCCS_EXPOSURE_DRUG),
                "sccs.exposure_drug_concept_id",
            ),
            exposure_ingredient_concept_id=_require_int(
                data.get("exposure_ingredient_concept_id", DEFAULT_SCCS_EXPOSURE_INGREDIENT),
                "sccs.exposure_ingredient_concept_id",
            ),
            outcome_concept_id=_require_int(
                data.get("outcome_concept_id", DEFAULT_SCCS_OUTCOME_CONCEPT),
                "sccs.outcome_concept_id",
            ),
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


MAX_CUSTOM_TCOS: int = 16
_CUSTOM_TCO_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


@dataclass(frozen=True, slots=True)
class NonlinearHazardConfig:
    """Adapted left-knot OU biomarker-coupled nonlinear hinge + interaction hazards."""

    enabled: bool = False
    hba1c_hinge_coef: float = 0.28
    sbp_hinge_coef: float = 0.14
    egfr_hinge_coef: float = 0.25
    interaction_coef: float = 0.08

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "NonlinearHazardConfig.enabled")
        for lbl, val, lo, hi in (
            ("hba1c_hinge_coef", self.hba1c_hinge_coef, 0.0, 2.0),
            ("sbp_hinge_coef", self.sbp_hinge_coef, 0.0, 2.0),
            ("egfr_hinge_coef", self.egfr_hinge_coef, 0.0, 2.0),
            ("interaction_coef", self.interaction_coef, -2.0, 2.0),
        ):
            if not math.isfinite(val) or not lo <= val <= hi:
                raise SpecificationError(
                    f"NonlinearHazardConfig.{lbl} must be finite and in [{lo}, {hi}], got {val}"
                )

    @classmethod
    def disabled(cls) -> NonlinearHazardConfig:
        """Return a disabled nonlinear lab-hazard config."""
        return cls()

    @classmethod
    def default_coupled(cls) -> NonlinearHazardConfig:
        """Return calibrated nonlinear lab-coupled hazards (HbA1c, SBP, eGFR + interaction)."""
        return cls(enabled=True)

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> NonlinearHazardConfig:
        """Reconstruct a validated ``NonlinearHazardConfig`` from a dictionary."""
        data = _require_mapping(data, "clinical.nonlinear_hazards")
        return cls(
            enabled=_require_bool(data.get("enabled", False), "nonlinear_hazards.enabled"),
            hba1c_hinge_coef=_require_float(
                data.get("hba1c_hinge_coef", 0.28), "nonlinear_hazards.hba1c_hinge_coef"
            ),
            sbp_hinge_coef=_require_float(
                data.get("sbp_hinge_coef", 0.14), "nonlinear_hazards.sbp_hinge_coef"
            ),
            egfr_hinge_coef=_require_float(
                data.get("egfr_hinge_coef", 0.25), "nonlinear_hazards.egfr_hinge_coef"
            ),
            interaction_coef=_require_float(
                data.get("interaction_coef", 0.08), "nonlinear_hazards.interaction_coef"
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``NonlinearHazardSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "hba1c_hinge_coef": float(self.hba1c_hinge_coef),
            "sbp_hinge_coef": float(self.sbp_hinge_coef),
            "egfr_hinge_coef": float(self.egfr_hinge_coef),
            "interaction_coef": float(self.interaction_coef),
        }


@dataclass(frozen=True, slots=True)
class CausalScenarioConfig:
    """Non-proportional hazards (piecewise changepoint) and HTE treatment-effect modifiers."""

    enabled: bool = False
    pathway: str = "oa_nsaid_gibleed"
    early_log_hr: float | None = None
    late_log_hr: float | None = None
    changepoint_days: int = 90
    hte_age_slope: float = 0.0
    hte_female_shift: float = 0.0
    hte_u1_slope: float = 0.0
    hte_ulcer_shift: float = 0.0

    def __post_init__(self) -> None:
        _require_bool(self.enabled, "CausalScenarioConfig.enabled")
        if self.pathway not in {"oa_nsaid_gibleed", "afib_stroke"}:
            raise SpecificationError(
                f"CausalScenarioConfig.pathway must be 'oa_nsaid_gibleed' or 'afib_stroke', "
                f"got {self.pathway!r}"
            )
        if (
            isinstance(self.changepoint_days, bool)
            or not isinstance(self.changepoint_days, int)
            or not 1 <= self.changepoint_days <= 3650
        ):
            raise SpecificationError(
                f"CausalScenarioConfig.changepoint_days must be an integer in 1..=3650, "
                f"got {self.changepoint_days!r}"
            )
        for lbl, opt in (("early_log_hr", self.early_log_hr), ("late_log_hr", self.late_log_hr)):
            if opt is not None and (not math.isfinite(opt) or not -10.0 <= opt <= 10.0):
                raise SpecificationError(
                    f"CausalScenarioConfig.{lbl} must be finite and in [-10, 10], got {opt}"
                )
        for lbl, val in (
            ("hte_age_slope", self.hte_age_slope),
            ("hte_female_shift", self.hte_female_shift),
            ("hte_u1_slope", self.hte_u1_slope),
            ("hte_ulcer_shift", self.hte_ulcer_shift),
        ):
            if not math.isfinite(val) or not -5.0 <= val <= 5.0:
                raise SpecificationError(
                    f"CausalScenarioConfig.{lbl} must be finite and in [-5, 5], got {val}"
                )

    @classmethod
    def disabled(cls) -> CausalScenarioConfig:
        """Return a disabled non-PH / HTE causal scenario config."""
        return cls()

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> CausalScenarioConfig:
        """Reconstruct a validated ``CausalScenarioConfig`` from a dictionary."""
        data = _require_mapping(data, "clinical.causal_scenario")
        raw_early = data.get("early_log_hr")
        raw_late = data.get("late_log_hr")
        return cls(
            enabled=_require_bool(data.get("enabled", False), "causal_scenario.enabled"),
            pathway=_require_str(
                data.get("pathway", "oa_nsaid_gibleed"), "causal_scenario.pathway"
            ),
            early_log_hr=(
                None
                if raw_early is None
                else _require_float(raw_early, "causal_scenario.early_log_hr")
            ),
            late_log_hr=(
                None
                if raw_late is None
                else _require_float(raw_late, "causal_scenario.late_log_hr")
            ),
            changepoint_days=_require_int(
                data.get("changepoint_days", 90), "causal_scenario.changepoint_days"
            ),
            hte_age_slope=_require_float(
                data.get("hte_age_slope", 0.0), "causal_scenario.hte_age_slope"
            ),
            hte_female_shift=_require_float(
                data.get("hte_female_shift", 0.0), "causal_scenario.hte_female_shift"
            ),
            hte_u1_slope=_require_float(
                data.get("hte_u1_slope", 0.0), "causal_scenario.hte_u1_slope"
            ),
            hte_ulcer_shift=_require_float(
                data.get("hte_ulcer_shift", 0.0), "causal_scenario.hte_ulcer_shift"
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``CausalScenarioSpec`` dictionary."""
        return {
            "enabled": self.enabled,
            "pathway": self.pathway,
            "early_log_hr": None if self.early_log_hr is None else float(self.early_log_hr),
            "late_log_hr": None if self.late_log_hr is None else float(self.late_log_hr),
            "changepoint_days": self.changepoint_days,
            "hte_age_slope": float(self.hte_age_slope),
            "hte_female_shift": float(self.hte_female_shift),
            "hte_u1_slope": float(self.hte_u1_slope),
            "hte_ulcer_shift": float(self.hte_ulcer_shift),
        }


@dataclass(frozen=True, slots=True)
class CustomTcoPathway:
    """Declarative custom Target-Comparator-Outcome (TCO) pathway with exact Oracle support."""

    name: str
    target_drug_concept_id: int
    target_ingredient_concept_id: int
    comparator_drug_concept_id: int
    comparator_ingredient_concept_id: int
    outcome_concept_id: int
    initiation_annual_rate: float = 0.12
    propensity_intercept: float = 0.0
    propensity_age_coef: float = 0.0
    propensity_u1_coef: float = 0.0
    propensity_u_unobs_coef: float = 0.0
    baseline_outcome_annual_rate: float = 0.02
    outcome_age_coef: float = 0.0
    outcome_u1_coef: float = 0.0
    outcome_u_unobs_coef: float = 0.0
    true_log_hr: float = 0.0
    early_log_hr: float | None = None
    late_log_hr: float | None = None
    changepoint_days: int = 90
    hte_age_slope: float = 0.0
    hte_female_shift: float = 0.0
    treatment_stop_annual_rate: float = 0.50

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _CUSTOM_TCO_NAME_RE.match(self.name):
            raise SpecificationError(
                f"CustomTcoPathway.name must match ^[a-z][a-z0-9_]{{0,47}}$, got {self.name!r}"
            )
        for lbl, cid in (
            ("target_drug_concept_id", self.target_drug_concept_id),
            ("target_ingredient_concept_id", self.target_ingredient_concept_id),
            ("comparator_drug_concept_id", self.comparator_drug_concept_id),
            ("comparator_ingredient_concept_id", self.comparator_ingredient_concept_id),
            ("outcome_concept_id", self.outcome_concept_id),
        ):
            if isinstance(cid, bool) or not isinstance(cid, int) or not 1 <= cid <= _MAX_INT32:
                raise SpecificationError(
                    f"CustomTcoPathway.{lbl} must be an integer in 1..={_MAX_INT32}, got {cid!r}"
                )
        if self.target_ingredient_concept_id == self.comparator_ingredient_concept_id:
            raise SpecificationError(
                "CustomTcoPathway target and comparator ingredient_concept_id must differ"
            )
        if (
            not math.isfinite(self.initiation_annual_rate)
            or not 0.0 <= self.initiation_annual_rate <= 5.0
        ):
            raise SpecificationError(
                f"initiation_annual_rate must be finite and in [0, 5], "
                f"got {self.initiation_annual_rate}"
            )
        if (
            not math.isfinite(self.baseline_outcome_annual_rate)
            or not 0.0 <= self.baseline_outcome_annual_rate <= 5.0
        ):
            raise SpecificationError(
                f"baseline_outcome_annual_rate must be finite and in [0, 5], "
                f"got {self.baseline_outcome_annual_rate}"
            )
        if (
            not math.isfinite(self.treatment_stop_annual_rate)
            or not 0.0 <= self.treatment_stop_annual_rate <= 10.0
        ):
            raise SpecificationError(
                f"treatment_stop_annual_rate must be finite and in [0, 10], "
                f"got {self.treatment_stop_annual_rate}"
            )
        if not math.isfinite(self.true_log_hr) or not -10.0 <= self.true_log_hr <= 10.0:
            raise SpecificationError(
                f"true_log_hr must be finite and in [-10, 10], got {self.true_log_hr}"
            )
        for lbl, opt in (("early_log_hr", self.early_log_hr), ("late_log_hr", self.late_log_hr)):
            if opt is not None and (not math.isfinite(opt) or not -10.0 <= opt <= 10.0):
                raise SpecificationError(f"{lbl} must be finite and in [-10, 10], got {opt}")
        if (
            isinstance(self.changepoint_days, bool)
            or not isinstance(self.changepoint_days, int)
            or not 1 <= self.changepoint_days <= 3650
        ):
            raise SpecificationError(
                f"changepoint_days must be an integer in 1..=3650, got {self.changepoint_days!r}"
            )
        for lbl, val in (
            ("propensity_intercept", self.propensity_intercept),
            ("propensity_age_coef", self.propensity_age_coef),
            ("propensity_u1_coef", self.propensity_u1_coef),
            ("propensity_u_unobs_coef", self.propensity_u_unobs_coef),
            ("outcome_age_coef", self.outcome_age_coef),
            ("outcome_u1_coef", self.outcome_u1_coef),
            ("outcome_u_unobs_coef", self.outcome_u_unobs_coef),
            ("hte_age_slope", self.hte_age_slope),
            ("hte_female_shift", self.hte_female_shift),
        ):
            if not math.isfinite(val) or not -5.0 <= val <= 5.0:
                raise SpecificationError(f"{lbl} must be finite and in [-5, 5], got {val}")

    @classmethod
    def positive_control(
        cls,
        name: str,
        *,
        true_hr: float,
        target_drug_concept_id: int = 1_107_882,
        target_ingredient_concept_id: int = 1_107_830,
        comparator_drug_concept_id: int = 40_228_214,
        comparator_ingredient_concept_id: int = 1_149_196,
        outcome_concept_id: int = 374_022,
        initiation_annual_rate: float = 0.18,
        baseline_outcome_annual_rate: float = 0.03,
        treatment_stop_annual_rate: float = 0.35,
    ) -> CustomTcoPathway:
        """Build a declarative positive-control TCO pathway with known exact ``true_hr``."""
        hr = _require_float(true_hr, "positive_control.true_hr")
        if not math.isfinite(hr) or hr <= 0.0:
            raise SpecificationError(f"true_hr must be finite and > 0, got {true_hr}")
        return cls(
            name=name,
            target_drug_concept_id=target_drug_concept_id,
            target_ingredient_concept_id=target_ingredient_concept_id,
            comparator_drug_concept_id=comparator_drug_concept_id,
            comparator_ingredient_concept_id=comparator_ingredient_concept_id,
            outcome_concept_id=outcome_concept_id,
            initiation_annual_rate=initiation_annual_rate,
            baseline_outcome_annual_rate=baseline_outcome_annual_rate,
            true_log_hr=math.log(hr),
            treatment_stop_annual_rate=treatment_stop_annual_rate,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> CustomTcoPathway:
        """Reconstruct a validated ``CustomTcoPathway`` from a dictionary."""
        mapping = _require_mapping(data, "CustomTcoPathway config")
        raw_early = mapping.get("early_log_hr")
        raw_late = mapping.get("late_log_hr")
        return cls(
            name=_require_str(
                _require_key(mapping, "name", "CustomTcoPathway config"),
                "custom_tco.name",
            ),
            target_drug_concept_id=_require_int(
                _require_key(mapping, "target_drug_concept_id", "CustomTcoPathway config"),
                "custom_tco.target_drug_concept_id",
            ),
            target_ingredient_concept_id=_require_int(
                _require_key(mapping, "target_ingredient_concept_id", "CustomTcoPathway config"),
                "custom_tco.target_ingredient_concept_id",
            ),
            comparator_drug_concept_id=_require_int(
                _require_key(mapping, "comparator_drug_concept_id", "CustomTcoPathway config"),
                "custom_tco.comparator_drug_concept_id",
            ),
            comparator_ingredient_concept_id=_require_int(
                _require_key(
                    mapping, "comparator_ingredient_concept_id", "CustomTcoPathway config"
                ),
                "custom_tco.comparator_ingredient_concept_id",
            ),
            outcome_concept_id=_require_int(
                _require_key(mapping, "outcome_concept_id", "CustomTcoPathway config"),
                "custom_tco.outcome_concept_id",
            ),
            initiation_annual_rate=_require_float(
                mapping.get("initiation_annual_rate", 0.12), "custom_tco.initiation_annual_rate"
            ),
            propensity_intercept=_require_float(
                mapping.get("propensity_intercept", 0.0), "custom_tco.propensity_intercept"
            ),
            propensity_age_coef=_require_float(
                mapping.get("propensity_age_coef", 0.0), "custom_tco.propensity_age_coef"
            ),
            propensity_u1_coef=_require_float(
                mapping.get("propensity_u1_coef", 0.0), "custom_tco.propensity_u1_coef"
            ),
            propensity_u_unobs_coef=_require_float(
                mapping.get("propensity_u_unobs_coef", 0.0), "custom_tco.propensity_u_unobs_coef"
            ),
            baseline_outcome_annual_rate=_require_float(
                mapping.get("baseline_outcome_annual_rate", 0.02),
                "custom_tco.baseline_outcome_annual_rate",
            ),
            outcome_age_coef=_require_float(
                mapping.get("outcome_age_coef", 0.0), "custom_tco.outcome_age_coef"
            ),
            outcome_u1_coef=_require_float(
                mapping.get("outcome_u1_coef", 0.0), "custom_tco.outcome_u1_coef"
            ),
            outcome_u_unobs_coef=_require_float(
                mapping.get("outcome_u_unobs_coef", 0.0), "custom_tco.outcome_u_unobs_coef"
            ),
            true_log_hr=_require_float(mapping.get("true_log_hr", 0.0), "custom_tco.true_log_hr"),
            early_log_hr=(
                None if raw_early is None else _require_float(raw_early, "custom_tco.early_log_hr")
            ),
            late_log_hr=(
                None if raw_late is None else _require_float(raw_late, "custom_tco.late_log_hr")
            ),
            changepoint_days=_require_int(
                mapping.get("changepoint_days", 90), "custom_tco.changepoint_days"
            ),
            hte_age_slope=_require_float(
                mapping.get("hte_age_slope", 0.0), "custom_tco.hte_age_slope"
            ),
            hte_female_shift=_require_float(
                mapping.get("hte_female_shift", 0.0), "custom_tco.hte_female_shift"
            ),
            treatment_stop_annual_rate=_require_float(
                mapping.get("treatment_stop_annual_rate", 0.50),
                "custom_tco.treatment_stop_annual_rate",
            ),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``CustomTcoSpec`` dictionary."""
        return {
            "name": self.name,
            "target_drug_concept_id": self.target_drug_concept_id,
            "target_ingredient_concept_id": self.target_ingredient_concept_id,
            "comparator_drug_concept_id": self.comparator_drug_concept_id,
            "comparator_ingredient_concept_id": self.comparator_ingredient_concept_id,
            "outcome_concept_id": self.outcome_concept_id,
            "initiation_annual_rate": float(self.initiation_annual_rate),
            "propensity_intercept": float(self.propensity_intercept),
            "propensity_age_coef": float(self.propensity_age_coef),
            "propensity_u1_coef": float(self.propensity_u1_coef),
            "propensity_u_unobs_coef": float(self.propensity_u_unobs_coef),
            "baseline_outcome_annual_rate": float(self.baseline_outcome_annual_rate),
            "outcome_age_coef": float(self.outcome_age_coef),
            "outcome_u1_coef": float(self.outcome_u1_coef),
            "outcome_u_unobs_coef": float(self.outcome_u_unobs_coef),
            "true_log_hr": float(self.true_log_hr),
            "early_log_hr": None if self.early_log_hr is None else float(self.early_log_hr),
            "late_log_hr": None if self.late_log_hr is None else float(self.late_log_hr),
            "changepoint_days": self.changepoint_days,
            "hte_age_slope": float(self.hte_age_slope),
            "hte_female_shift": float(self.hte_female_shift),
            "treatment_stop_annual_rate": float(self.treatment_stop_annual_rate),
        }


@dataclass(frozen=True, slots=True)
class DrugOutcomeEffect:
    """Declarative drug-to-outcome causal effect multiplying active hazard by ``exp(log_hr)``.

    Applies to any modeled drug ingredient (e.g., ``"hydrochlorothiazide"``, ``"lisinopril"``,
    ``"empagliflozin"``) acting on either a core hazard-modeled endpoint (``"ami"``, ``"chf"``,
    ``"stroke"``, ``"ckd"``, ``"gibleed"``, ``"pneumonia"``, ``"dementia"``, ``"nausea"``,
    ``"death"``) or any non-core safety condition (e.g., ``"hypokalemia"``, ``"cough"``,
    ``"angioedema"`` with explicit Layer-1 baseline hazard and exact multiplicative HR).
    """

    ingredient_concept_id: int
    outcome_concept_id: int
    log_hr: float
    baseline_annual_rate: float | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.ingredient_concept_id, bool)
            or not isinstance(self.ingredient_concept_id, int)
            or not 1 <= self.ingredient_concept_id <= _MAX_INT32
        ):
            raise SpecificationError(
                f"DrugOutcomeEffect.ingredient_concept_id must be in 1..={_MAX_INT32}, "
                f"got {self.ingredient_concept_id!r}"
            )
        if (
            isinstance(self.outcome_concept_id, bool)
            or not isinstance(self.outcome_concept_id, int)
            or not 0 <= self.outcome_concept_id <= _MAX_INT32
        ):
            raise SpecificationError(
                f"DrugOutcomeEffect.outcome_concept_id must be in 0..={_MAX_INT32}, "
                f"got {self.outcome_concept_id!r}"
            )
        if (
            isinstance(self.log_hr, bool)
            or not isinstance(self.log_hr, (int, float))
            or not math.isfinite(self.log_hr)
            or not -10.0 <= float(self.log_hr) <= 10.0
        ):
            raise SpecificationError(
                f"DrugOutcomeEffect.log_hr must be finite and in [-10, 10], got {self.log_hr!r}"
            )
        if self.baseline_annual_rate is not None:
            r = self.baseline_annual_rate
            if (
                isinstance(r, bool)
                or not isinstance(r, (int, float))
                or not math.isfinite(r)
                or float(r) <= 0.0
                or float(r) > 5.0
            ):
                raise SpecificationError(
                    f"DrugOutcomeEffect.baseline_annual_rate must be finite and in (0, 5], "
                    f"got {r!r}"
                )

    @classmethod
    def from_hr(
        cls,
        drug: str | int,
        outcome: str | int,
        *,
        hr: float | None = None,
        log_hr: float | None = None,
        baseline_annual_rate: float | None = None,
    ) -> DrugOutcomeEffect:
        """Build a ``DrugOutcomeEffect`` from friendly drug/outcome names or concept IDs."""
        if (hr is None) == (log_hr is None):
            raise SpecificationError("Provide exactly one of `hr` or `log_hr`")
        if hr is not None:
            hr_f = _require_float(hr, "DrugOutcomeEffect.hr")
            if not math.isfinite(hr_f) or hr_f <= 0.0:
                raise SpecificationError(f"DrugOutcomeEffect.hr must be finite and > 0, got {hr!r}")
            resolved_lhr = math.log(hr_f)
        else:
            assert log_hr is not None
            resolved_lhr = _require_float(log_hr, "DrugOutcomeEffect.log_hr")
        return cls(
            ingredient_concept_id=resolve_drug_ingredient(drug),
            outcome_concept_id=resolve_outcome_concept(outcome),
            log_hr=resolved_lhr,
            baseline_annual_rate=(
                None
                if baseline_annual_rate is None
                else _require_float(baseline_annual_rate, "DrugOutcomeEffect.baseline_annual_rate")
            ),
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> DrugOutcomeEffect:
        """Reconstruct from either canonical JSON or human-friendly TOML/JSON dict."""
        mapping = _require_mapping(data, "DrugOutcomeEffect config")
        raw_drug = (
            mapping["ingredient_concept_id"]
            if "ingredient_concept_id" in mapping
            else _require_key(mapping, "drug", "DrugOutcomeEffect config")
        )
        raw_outcome = (
            mapping["outcome_concept_id"]
            if "outcome_concept_id" in mapping
            else _require_key(mapping, "outcome", "DrugOutcomeEffect config")
        )
        raw_rate = mapping.get("baseline_annual_rate")
        if "log_hr" in mapping and "hr" in mapping:
            raise SpecificationError("DrugOutcomeEffect config cannot set both 'hr' and 'log_hr'")
        if "hr" in mapping:
            return cls.from_hr(
                raw_drug,
                raw_outcome,
                hr=mapping["hr"],
                baseline_annual_rate=raw_rate,
            )
        raw_lhr = _require_key(mapping, "log_hr", "DrugOutcomeEffect config")
        return cls.from_hr(
            raw_drug,
            raw_outcome,
            log_hr=raw_lhr,
            baseline_annual_rate=raw_rate,
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to canonical Rust ``DrugOutcomeEffectSpec`` dictionary."""
        out: dict[str, Any] = {
            "ingredient_concept_id": self.ingredient_concept_id,
            "outcome_concept_id": self.outcome_concept_id,
            "log_hr": float(self.log_hr),
        }
        if self.baseline_annual_rate is not None:
            out["baseline_annual_rate"] = float(self.baseline_annual_rate)
        return out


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
    nonlinear_hazards: NonlinearHazardConfig = NonlinearHazardConfig()
    causal_scenario: CausalScenarioConfig = CausalScenarioConfig()
    custom_tcos: tuple[CustomTcoPathway, ...] = ()
    effects: tuple[DrugOutcomeEffect, ...] = ()
    overrides: tuple[PathwayOverride, ...] = ()
    background_cluster_strength: float | None = None
    prescribing_shift: tuple[float, float, float, float] | None = None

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
                if isinstance(cid, bool) or not isinstance(cid, int) or not 1 <= cid <= _MAX_INT32:
                    raise SpecificationError(
                        f"negative_control_concepts must contain integers in 1..={_MAX_INT32}, "
                        f"got {cid!r}"
                    )
                if cid in _PRIMARY_OUTCOME_CONCEPT_IDS:
                    raise SpecificationError(
                        f"Primary outcome concept_id {cid} cannot be used as a negative control"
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
        if not math.isfinite(self.chronic_recognition_lag_days) or not (
            0.0 <= self.chronic_recognition_lag_days <= 730.0
        ):
            raise SpecificationError(
                f"chronic_recognition_lag_days must be finite and in [0, 730], "
                f"got {self.chronic_recognition_lag_days}"
            )
        for sh in self.calendar_shocks:
            if not isinstance(sh, ClinicalCalendarShock):
                raise SpecificationError(
                    f"ClinicalModel.calendar_shocks elements must be ClinicalCalendarShock, "
                    f"got {type(sh).__name__}"
                )
        seen: set[str] = set()
        for ov in self.overrides:
            if ov.pathway in seen:
                raise SpecificationError(f"Duplicate PathwayOverride for pathway {ov.pathway!r}")
            seen.add(ov.pathway)
        if len(self.custom_tcos) > MAX_CUSTOM_TCOS:
            raise SpecificationError(
                f"custom_tcos length ({len(self.custom_tcos)}) exceeds maximum {MAX_CUSTOM_TCOS}"
            )
        seen_tco: set[str] = set()
        for tco in self.custom_tcos:
            if tco.name in seen_tco:
                raise SpecificationError(f"Duplicate CustomTcoPathway name {tco.name!r}")
            seen_tco.add(tco.name)
        if len(self.effects) > MAX_DRUG_EFFECTS:
            raise SpecificationError(
                f"effects length ({len(self.effects)}) exceeds maximum {MAX_DRUG_EFFECTS}"
            )
        seen_eff: set[tuple[int, int]] = set()
        for eff in self.effects:
            if not isinstance(eff, DrugOutcomeEffect):
                raise SpecificationError(
                    f"ClinicalModel.effects elements must be DrugOutcomeEffect, "
                    f"got {type(eff).__name__}"
                )
            pair = (eff.ingredient_concept_id, eff.outcome_concept_id)
            if pair in seen_eff:
                raise SpecificationError(f"Duplicate DrugOutcomeEffect for pair {pair}")
            seen_eff.add(pair)
        if self.background_cluster_strength is not None:
            bcs = self.background_cluster_strength
            if (
                isinstance(bcs, bool)
                or not isinstance(bcs, (int, float))
                or not math.isfinite(bcs)
                or not 0.0 <= bcs <= 2.0
            ):
                raise SpecificationError(
                    f"background_cluster_strength must be finite and in [0, 2], got {bcs!r}"
                )
        if self.prescribing_shift is not None:
            if len(self.prescribing_shift) != 4:
                raise SpecificationError(
                    f"prescribing_shift must have length 4, got {len(self.prescribing_shift)}"
                )
            for idx, val in enumerate(self.prescribing_shift):
                if (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(val)
                    or not -5.0 <= val <= 5.0
                ):
                    raise SpecificationError(
                        f"prescribing_shift[{idx}] must be finite and in [-5, 5], got {val!r}"
                    )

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
        nonlinear_hazards: NonlinearHazardConfig = NonlinearHazardConfig(),
        causal_scenario: CausalScenarioConfig = CausalScenarioConfig(),
        custom_tcos: tuple[CustomTcoPathway, ...] = (),
        effects: tuple[DrugOutcomeEffect, ...] = (),
        background_cluster_strength: float | None = None,
        prescribing_shift: tuple[float, float, float, float] | None = None,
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
            nonlinear_hazards=nonlinear_hazards,
            causal_scenario=causal_scenario,
            custom_tcos=custom_tcos,
            effects=effects,
            background_cluster_strength=background_cluster_strength,
            prescribing_shift=prescribing_shift,
        )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> ClinicalModel:
        """Reconstruct a validated ``ClinicalModel`` from a spec or config dictionary."""
        mapping = _require_mapping(data, "clinical")
        raw_ovs = mapping.get("overrides", ())
        if not isinstance(raw_ovs, (list, tuple)):
            raise SpecificationError("clinical.overrides must be a list of PathwayOverride dicts")
        overrides = tuple(PathwayOverride.from_spec_dict(ov) for ov in raw_ovs)
        raw_shocks = mapping.get("calendar_shocks", ())
        if not isinstance(raw_shocks, (list, tuple)):
            raise SpecificationError(
                "clinical.calendar_shocks must be a list of ClinicalCalendarShock dicts"
            )
        calendar_shocks = tuple(ClinicalCalendarShock.from_spec_dict(sh) for sh in raw_shocks)
        raw_nc_cids = mapping.get("negative_control_concepts")
        nc_cids: tuple[int, ...] | None = None
        if raw_nc_cids is not None:
            if not isinstance(raw_nc_cids, (list, tuple)):
                raise SpecificationError(
                    "clinical.negative_control_concepts must be a list of ints"
                )
            nc_cids = tuple(
                _require_int(x, "clinical.negative_control_concepts[]") for x in raw_nc_cids
            )
        raw_dus = _require_optional_mapping(
            mapping, "drug_utilization", "clinical.drug_utilization"
        )
        raw_sccs = _require_optional_mapping(mapping, "sccs", "clinical.sccs")
        raw_nl = _require_optional_mapping(
            mapping, "nonlinear_hazards", "clinical.nonlinear_hazards"
        )
        raw_cs = _require_optional_mapping(mapping, "causal_scenario", "clinical.causal_scenario")
        raw_tcos = mapping.get("custom_tcos", ())
        if not isinstance(raw_tcos, (list, tuple)):
            raise SpecificationError(
                "clinical.custom_tcos must be a list of CustomTcoPathway dicts"
            )
        custom_tcos = tuple(CustomTcoPathway.from_spec_dict(t) for t in raw_tcos)
        raw_effects = mapping.get("effects", ())
        if not isinstance(raw_effects, (list, tuple)):
            raise SpecificationError("clinical.effects must be a list of DrugOutcomeEffect dicts")
        effects = tuple(DrugOutcomeEffect.from_spec_dict(e) for e in raw_effects)
        raw_bcs = mapping.get("background_cluster_strength")
        bcs_val = (
            None
            if raw_bcs is None
            else _require_float(raw_bcs, "clinical.background_cluster_strength")
        )
        raw_ps = mapping.get("prescribing_shift")
        ps_val: tuple[float, float, float, float] | None = None
        if raw_ps is not None:
            if not isinstance(raw_ps, (list, tuple)) or len(raw_ps) != 4:
                raise SpecificationError("clinical.prescribing_shift must be a 4-element sequence")
            ps_val = (
                _require_float(raw_ps[0], "clinical.prescribing_shift[0]"),
                _require_float(raw_ps[1], "clinical.prescribing_shift[1]"),
                _require_float(raw_ps[2], "clinical.prescribing_shift[2]"),
                _require_float(raw_ps[3], "clinical.prescribing_shift[3]"),
            )
        return cls(
            model=_require_str(mapping.get("model", "general_population"), "clinical.model"),
            unmeasured_confounding=_require_float(
                mapping.get("unmeasured_confounding", 0.5), "clinical.unmeasured_confounding"
            ),
            negative_control_count=_require_int(
                mapping.get("negative_control_count", 25), "clinical.negative_control_count"
            ),
            negative_control_concepts=nc_cids,
            negative_control_rate_scale=_require_float(
                mapping.get("negative_control_rate_scale", 1.0),
                "clinical.negative_control_rate_scale",
            ),
            background_cloud_size=_require_int(
                mapping.get("background_cloud_size", 1_500), "clinical.background_cloud_size"
            ),
            baseline_hazard_multiplier=_require_float(
                mapping.get("baseline_hazard_multiplier", 1.0),
                "clinical.baseline_hazard_multiplier",
            ),
            chronic_recognition_lag_days=_require_float(
                mapping.get("chronic_recognition_lag_days", 0.0),
                "clinical.chronic_recognition_lag_days",
            ),
            calendar_shocks=calendar_shocks,
            drug_utilization=DrugUtilizationConfig.from_spec_dict(raw_dus),
            sccs=SccsScenarioConfig.from_spec_dict(raw_sccs),
            nonlinear_hazards=NonlinearHazardConfig.from_spec_dict(raw_nl),
            causal_scenario=CausalScenarioConfig.from_spec_dict(raw_cs),
            custom_tcos=custom_tcos,
            effects=effects,
            overrides=overrides,
            background_cluster_strength=bcs_val,
            prescribing_shift=ps_val,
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

    def with_nonlinear_hazards(self, config: NonlinearHazardConfig) -> ClinicalModel:
        """Return a new ``ClinicalModel`` with updated adapted-OU nonlinear hazard settings."""
        return replace(self, nonlinear_hazards=config)

    def with_causal_scenario(self, config: CausalScenarioConfig) -> ClinicalModel:
        """Return a new ``ClinicalModel`` with updated non-PH / HTE causal scenario settings."""
        return replace(self, causal_scenario=config)

    def with_custom_tco(self, pathway: CustomTcoPathway) -> ClinicalModel:
        """Return a new ``ClinicalModel`` adding or replacing a declarative ``CustomTcoPathway``."""
        kept = tuple(t for t in self.custom_tcos if t.name != pathway.name)
        return replace(self, custom_tcos=(*kept, pathway))

    def with_effect(
        self,
        drug: str | int,
        outcome: str | int,
        *,
        hr: float | None = None,
        log_hr: float | None = None,
        baseline_annual_rate: float | None = None,
    ) -> ClinicalModel:
        """Return a new ``ClinicalModel`` adding or replacing a declarative drug-outcome effect.

        Example::

            clinical = (
                ClinicalModel.general_population(unmeasured_confounding=0.0)
                .with_effect("hydrochlorothiazide", "ami", hr=0.84)
                .with_effect("hydrochlorothiazide", "chf", hr=0.83)
                .with_effect("hydrochlorothiazide", "stroke", hr=0.83)
            )
        """
        eff = DrugOutcomeEffect.from_hr(
            drug,
            outcome,
            hr=hr,
            log_hr=log_hr,
            baseline_annual_rate=baseline_annual_rate,
        )
        kept = tuple(
            e
            for e in self.effects
            if (e.ingredient_concept_id, e.outcome_concept_id)
            != (eff.ingredient_concept_id, eff.outcome_concept_id)
        )
        return replace(self, effects=(*kept, eff))

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``ClinicalSpec`` dictionary."""
        out: dict[str, Any] = {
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
            "nonlinear_hazards": self.nonlinear_hazards.to_spec_dict(),
            "causal_scenario": self.causal_scenario.to_spec_dict(),
            "custom_tcos": [t.to_spec_dict() for t in self.custom_tcos],
            "overrides": [ov.to_spec_dict() for ov in self.overrides],
        }
        if self.effects:
            out["effects"] = [eff.to_spec_dict() for eff in self.effects]
        if self.background_cluster_strength is not None:
            out["background_cluster_strength"] = float(self.background_cluster_strength)
        if self.prescribing_shift is not None:
            out["prescribing_shift"] = [float(v) for v in self.prescribing_shift]
        return out
