"""Canonical simulation specification serialization and fingerprinting."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from omopsim._errors import SpecificationError

SPEC_SCHEMA_VERSION: int = 1
DEFAULT_DGP_VERSION: Literal[1, 2] = 2
DgpVersion = Literal[1, 2]


def canonical_spec_json(payload: dict[str, Any]) -> str:
    """Serialize a simulation specification dictionary to canonical compact JSON."""
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
    except ValueError as exc:
        raise SpecificationError(f"SimulationSpec contains non-JSON-finite value: {exc}") from exc


def spec_sha256(canonical_json: str) -> str:
    """Return the lowercase SHA-256 hex digest of a canonical JSON spec."""
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
