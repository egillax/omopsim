"""Curated OHDSI ATLAS CIRCE JSON cohort definitions bundled with ``omopsim``.

Every concept ID referenced across these definitions is verified present as a standard
concept in both Tier-0 (``Vocab.core()``) and Tier-1 (``Vocab.athena()``), and every
JSON expression compiles cleanly through OHDSI ``CirceR``, ``CohortGenerator``, and
``CDMConnector``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from omopsim._errors import SpecificationError

CohortRole = Literal["target", "comparator", "outcome"]
CohortDomain = Literal["Drug", "Condition", "Death"]


@dataclass(frozen=True, slots=True)
class CohortDefinitionMeta:
    """Metadata describing a bundled OHDSI ATLAS CIRCE JSON cohort definition.

    Attributes:
        cohort_id: Stable deterministic 1-based cohort ID for ``CohortGenerator`` manifests.
        name: Canonical cohort slug (stem of the JSON file, e.g. ``"nsaid_new_users"``).
        title: Human-readable cohort title.
        role: Primary analytical role (``"target"``, ``"comparator"``, or ``"outcome"``).
        domain: Primary OMOP clinical domain (``"Drug"``, ``"Condition"``, or ``"Death"``).
        concept_ids: Standard OMOP concept IDs referenced in the definition's concept sets.
        prior_observation_days: Required prior continuous observation window in days.
        description: Concise summary of the entry criteria and exit strategy.
        filename: JSON filename under :func:`cohorts_dir`.
    """

    cohort_id: int
    name: str
    title: str
    role: CohortRole
    domain: CohortDomain
    concept_ids: tuple[int, ...]
    prior_observation_days: int
    description: str
    filename: str


_COHORT_MANIFEST: tuple[CohortDefinitionMeta, ...] = (
    CohortDefinitionMeta(
        cohort_id=1,
        name="nsaid_new_users",
        title="NSAID New Users (365d Washout)",
        role="target",
        domain="Drug",
        concept_ids=(1118084, 1124300, 1115008, 1177480),
        prior_observation_days=365,
        description=(
            "First-ever exposure to celecoxib, diclofenac, naproxen, or ibuprofen "
            "(including descendants) with >=365 days prior observation; "
            "30-day custom drug era exit."
        ),
        filename="nsaid_new_users.json",
    ),
    CohortDefinitionMeta(
        cohort_id=2,
        name="celecoxib_new_users",
        title="Celecoxib New Users (365d Washout)",
        role="target",
        domain="Drug",
        concept_ids=(1118084,),
        prior_observation_days=365,
        description=(
            "First-ever exposure to celecoxib (including descendants) with >=365 days "
            "prior observation; 30-day custom drug era exit."
        ),
        filename="celecoxib_new_users.json",
    ),
    CohortDefinitionMeta(
        cohort_id=3,
        name="non_selective_nsaid_new_users",
        title="Non-Selective NSAID New Users (365d Washout)",
        role="comparator",
        domain="Drug",
        concept_ids=(1124300, 1115008, 1177480),
        prior_observation_days=365,
        description=(
            "First-ever exposure to diclofenac, naproxen, or ibuprofen (including descendants) "
            "with >=365 days prior observation; 30-day custom drug era exit."
        ),
        filename="non_selective_nsaid_new_users.json",
    ),
    CohortDefinitionMeta(
        cohort_id=4,
        name="afib_new_diagnosis",
        title="Atrial Fibrillation Incident Diagnosis (365d Prior Obs)",
        role="target",
        domain="Condition",
        concept_ids=(313217,),
        prior_observation_days=365,
        description=(
            "First-ever atrial fibrillation diagnosis (including descendants) with >=365 days "
            "prior observation; persists to end of observation period."
        ),
        filename="afib_new_diagnosis.json",
    ),
    CohortDefinitionMeta(
        cohort_id=5,
        name="t2dm_new_diagnosis",
        title="Type 2 Diabetes Mellitus Incident Diagnosis (365d Prior Obs)",
        role="target",
        domain="Condition",
        concept_ids=(201826,),
        prior_observation_days=365,
        description=(
            "First-ever type 2 diabetes mellitus diagnosis (including descendants) with >=365 "
            "days prior observation; persists to end of observation period."
        ),
        filename="t2dm_new_diagnosis.json",
    ),
    CohortDefinitionMeta(
        cohort_id=6,
        name="gi_bleed_all",
        title="Gastrointestinal Hemorrhage (All Events)",
        role="outcome",
        domain="Condition",
        concept_ids=(192671,),
        prior_observation_days=0,
        description=(
            "All occurrences of gastrointestinal hemorrhage (including descendants) across any "
            "care setting; 1-day fixed duration."
        ),
        filename="gi_bleed_all.json",
    ),
    CohortDefinitionMeta(
        cohort_id=7,
        name="gi_bleed_inpatient",
        title="Gastrointestinal Hemorrhage (Inpatient / ER)",
        role="outcome",
        domain="Condition",
        concept_ids=(192671, 9201, 9203, 262),
        prior_observation_days=0,
        description=(
            "Occurrences of gastrointestinal hemorrhage (including descendants) linked to an "
            "inpatient or emergency room visit (including descendants); 1-day fixed duration."
        ),
        filename="gi_bleed_inpatient.json",
    ),
    CohortDefinitionMeta(
        cohort_id=8,
        name="ami_all",
        title="Acute Myocardial Infarction (All Events)",
        role="outcome",
        domain="Condition",
        concept_ids=(312327,),
        prior_observation_days=0,
        description=(
            "All occurrences of acute myocardial infarction (including descendants); "
            "1-day fixed duration."
        ),
        filename="ami_all.json",
    ),
    CohortDefinitionMeta(
        cohort_id=9,
        name="ischemic_stroke_all",
        title="Ischemic Stroke / Cerebral Infarction (All Events)",
        role="outcome",
        domain="Condition",
        concept_ids=(443454,),
        prior_observation_days=0,
        description=(
            "All occurrences of cerebral infarction (including descendants); 1-day fixed duration."
        ),
        filename="ischemic_stroke_all.json",
    ),
    CohortDefinitionMeta(
        cohort_id=10,
        name="all_cause_death",
        title="All-Cause Mortality",
        role="outcome",
        domain="Death",
        concept_ids=(),
        prior_observation_days=0,
        description="First recorded death event in the OMOP death domain.",
        filename="all_cause_death.json",
    ),
)

_MANIFEST_BY_NAME: dict[str, CohortDefinitionMeta] = {m.name: m for m in _COHORT_MANIFEST}


def cohorts_dir() -> Path:
    """Return the filesystem directory containing the bundled ATLAS CIRCE JSON files."""
    return Path(__file__).resolve().parent / "_definitions"


def cohort_manifest() -> tuple[CohortDefinitionMeta, ...]:
    """Return metadata for all curated OHDSI ATLAS CIRCE cohort definitions."""
    return _COHORT_MANIFEST


def list_cohorts() -> tuple[str, ...]:
    """Return the ordered tuple of bundled cohort names."""
    return tuple(m.name for m in _COHORT_MANIFEST)


def _resolve_cohort_meta(name: str) -> CohortDefinitionMeta:
    if not isinstance(name, str) or not name:
        raise SpecificationError(f"Cohort name must be a non-empty string, got {name!r}")
    key = name[:-5] if name.endswith(".json") else name
    meta = _MANIFEST_BY_NAME.get(key)
    if meta is None:
        valid = ", ".join(list_cohorts())
        raise SpecificationError(f"Unknown cohort definition {name!r}; expected one of: {valid}")
    return meta


def load_cohort_json(name: str) -> str:
    """Return the raw OHDSI ATLAS CIRCE JSON string for cohort ``name``."""
    meta = _resolve_cohort_meta(name)
    path = cohorts_dir() / meta.filename
    if not path.is_file():
        raise FileNotFoundError(f"Bundled cohort JSON file missing: {path}")
    return path.read_text(encoding="utf-8")


def load_cohort_dict(name: str) -> dict[str, Any]:
    """Return the parsed OHDSI ATLAS CIRCE JSON dictionary for cohort ``name``."""
    loaded = json.loads(load_cohort_json(name))
    if not isinstance(loaded, dict):
        raise SpecificationError(f"Cohort definition {name!r} is not a JSON object")
    return loaded


__all__ = [
    "CohortDefinitionMeta",
    "CohortDomain",
    "CohortRole",
    "cohort_manifest",
    "cohorts_dir",
    "list_cohorts",
    "load_cohort_dict",
    "load_cohort_json",
]
