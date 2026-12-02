"""Fast, deterministic multi-modality synthetic OMOP CDM v5.4 generator."""

from __future__ import annotations

from omopsim import _native
from omopsim._errors import OmopsimError, SpecificationError, ValidationError, VocabularyError
from omopsim.clinical import KNOWN_PATHWAYS, ClinicalModel, PathwayOverride
from omopsim.oracle import OracleHandle
from omopsim.population import Population
from omopsim.simulation import Simulation, SimulationRun
from omopsim.site import EtlQuirks, SiteProfile
from omopsim.validate import ValidationCheck, ValidationReport, validate_duckdb, validate_parquet
from omopsim.vocab import CompiledAthenaSummary, Vocab, compile_athena

__version__: str = _native.native_version()

__all__ = [
    "KNOWN_PATHWAYS",
    "ClinicalModel",
    "CompiledAthenaSummary",
    "EtlQuirks",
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
    "compile_athena",
    "validate_duckdb",
    "validate_parquet",
]
