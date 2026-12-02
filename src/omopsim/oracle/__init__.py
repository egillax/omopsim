"""Analytical ground-truth oracle handle (implemented in Milestone 2)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class OracleHandle:
    """Reference to an isolated ``oracle/`` Parquet directory or schema."""

    path: Path
    spec_sha256: str
