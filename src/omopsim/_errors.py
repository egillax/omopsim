"""Custom exception hierarchy for omopsim."""

from __future__ import annotations


class OmopsimError(Exception):
    """Base exception for all omopsim errors."""


class SpecificationError(OmopsimError, ValueError):
    """Raised when a simulation, population, clinical, or site specification is invalid."""


class VocabularyError(OmopsimError):
    """Raised when a vocabulary bundle cannot be loaded, compiled, or validated."""


class ValidationError(OmopsimError):
    """Raised when a generated OMOP CDM fails structural or temporal contract checks."""
