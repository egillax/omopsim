"""Canonical simulation specification serialization and fingerprinting."""

from __future__ import annotations

import hashlib
import json
from typing import Any

SPEC_SCHEMA_VERSION: int = 1


def canonical_spec_json(payload: dict[str, Any]) -> str:
    """Serialize a simulation specification dictionary to canonical compact JSON."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def spec_sha256(canonical_json: str) -> str:
    """Return the lowercase SHA-256 hex digest of a canonical JSON spec."""
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
