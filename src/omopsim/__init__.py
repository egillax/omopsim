"""Fast, deterministic multi-modality synthetic OMOP CDM v5.4 / v5.5 generator."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from omopsim import _rust, cohorts
from omopsim._errors import OmopsimError, SpecificationError, ValidationError, VocabularyError
from omopsim.clinical import (
    KNOWN_PATHWAYS,
    CausalScenarioConfig,
    ClinicalCalendarShock,
    ClinicalModel,
    CustomTcoPathway,
    DrugUtilizationConfig,
    NonlinearHazardConfig,
    PathwayOverride,
    SccsScenarioConfig,
)
from omopsim.cohorts import (
    CohortDefinitionMeta,
    cohort_manifest,
    cohorts_dir,
    list_cohorts,
    load_cohort_dict,
    load_cohort_json,
)
from omopsim.io import (
    load_parquet_into_duckdb,
    load_parquet_into_postgresql,
    load_parquet_into_sqlite,
)
from omopsim.oracle import (
    DrugUtilizationTruthReport,
    MarginalEffectReport,
    NetworkEffectReport,
    NetworkOracleHandle,
    OracleHandle,
    PhenotypeEvaluationReport,
    PhenotypeMetrics,
    SccsTruthReport,
    SiteEffectSummary,
)
from omopsim.population import Population
from omopsim.simulation import Simulation, SimulationRun
from omopsim.site import (
    EtlQuirks,
    InpatientConfig,
    MisclassificationProfile,
    ObservationWeights,
    SiteCalendarShock,
    SiteProfile,
)
from omopsim.validate import ValidationCheck, ValidationReport, validate_duckdb, validate_parquet
from omopsim.vocab import CompiledAthenaSummary, Vocab, compile_athena

if TYPE_CHECKING:
    from omopsim.network import (
        SITE_ARCHETYPES,
        NetworkRun,
        NetworkSimulation,
        NetworkSite,
        ShapleyDecomposition,
        TransportabilityReport,
    )

__version__: str = _rust.native_version()

_NETWORK_EXPORTS: frozenset[str] = frozenset(
    {
        "SITE_ARCHETYPES",
        "NetworkRun",
        "NetworkSimulation",
        "NetworkSite",
        "ShapleyDecomposition",
        "TransportabilityReport",
    }
)


def __getattr__(name: str) -> Any:  # noqa: ANN401
    """Lazily resolve Layer-4 ``omopsim.network`` re-exports (PEP 562)."""
    if name in _NETWORK_EXPORTS:
        mod = importlib.import_module("omopsim.network")
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "KNOWN_PATHWAYS",
    "SITE_ARCHETYPES",
    "CausalScenarioConfig",
    "ClinicalCalendarShock",
    "ClinicalModel",
    "CohortDefinitionMeta",
    "CompiledAthenaSummary",
    "CustomTcoPathway",
    "DrugUtilizationConfig",
    "DrugUtilizationTruthReport",
    "EtlQuirks",
    "InpatientConfig",
    "MarginalEffectReport",
    "MisclassificationProfile",
    "NetworkEffectReport",
    "NetworkOracleHandle",
    "NetworkRun",
    "NetworkSimulation",
    "NetworkSite",
    "NonlinearHazardConfig",
    "ObservationWeights",
    "OmopsimError",
    "OracleHandle",
    "PathwayOverride",
    "PhenotypeEvaluationReport",
    "PhenotypeMetrics",
    "Population",
    "SccsScenarioConfig",
    "SccsTruthReport",
    "ShapleyDecomposition",
    "Simulation",
    "SimulationRun",
    "SiteCalendarShock",
    "SiteEffectSummary",
    "SiteProfile",
    "SpecificationError",
    "TransportabilityReport",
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
    "load_parquet_into_postgresql",
    "load_parquet_into_sqlite",
    "validate_duckdb",
    "validate_parquet",
]
