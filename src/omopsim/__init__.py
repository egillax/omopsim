"""Fast, deterministic multi-modality synthetic OMOP CDM v5.4 generator."""

from __future__ import annotations

from omopsim import _native, cohorts
from omopsim._errors import OmopsimError, SpecificationError, ValidationError, VocabularyError
from omopsim.clinical import KNOWN_PATHWAYS, ClinicalModel, PathwayOverride
from omopsim.cohorts import (
    CohortDefinitionMeta,
    cohort_manifest,
    cohorts_dir,
    list_cohorts,
    load_cohort_dict,
    load_cohort_json,
)
from omopsim.io import load_parquet_into_duckdb, load_parquet_into_sqlite
from omopsim.oracle import OracleHandle
from omopsim.population import Population
from omopsim.simulation import Simulation, SimulationRun
from omopsim.site import EtlQuirks, MisclassificationProfile, SiteProfile
from omopsim.validate import ValidationCheck, ValidationReport, validate_duckdb, validate_parquet
from omopsim.vocab import CompiledAthenaSummary, Vocab, compile_athena

__version__: str = _native.native_version()

__all__ = [
    "KNOWN_PATHWAYS",
    "ClinicalModel",
    "CohortDefinitionMeta",
    "CompiledAthenaSummary",
    "EtlQuirks",
    "MisclassificationProfile",
    "OmopsimError",
    "OracleHandle",
    "PathwayOverride",
    "Population",
    "Simulation",
    "SimulationRun",
    "SiteProfile",
    "SpecificationError",
    "ValidationCheck",
    "ValidationError",
    "ValidationReport",
    "Vocab",
    "VocabularyError",
    "__version__",
    "cohort_manifest",
    "cohorts",
    "cohorts_dir",
    "compile_athena",
    "list_cohorts",
    "load_cohort_dict",
    "load_cohort_json",
    "load_parquet_into_duckdb",
    "load_parquet_into_sqlite",
    "validate_duckdb",
    "validate_parquet",
]
