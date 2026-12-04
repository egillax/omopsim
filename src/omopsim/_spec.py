"""Canonical simulation specification serialization, TOML dumping, and fingerprinting."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any, Literal

from omopsim._errors import SpecificationError

SPEC_SCHEMA_VERSION: int = 1
DEFAULT_DGP_VERSION: Literal[1, 2, 3] = 3
DgpVersion = Literal[1, 2, 3]

_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")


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


def _toml_key(key: str) -> str:
    return key if _TOML_BARE_KEY_RE.match(key) else json.dumps(key)


def _toml_scalar(val: Any) -> str:  # noqa: ANN401
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            raise SpecificationError(f"Cannot serialize non-finite float to TOML: {val!r}")
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_toml_scalar(item) for item in val) + "]"
    raise SpecificationError(f"Unsupported TOML scalar type: {type(val).__name__}")


def dump_toml(data: Mapping[str, Any]) -> str:
    """Serialize a validated configuration mapping to clean, readable TOML."""
    lines: list[str] = []

    def emit_table(prefix: str, mapping: Mapping[str, Any]) -> None:
        nested_tables: list[tuple[str, Mapping[str, Any]]] = []
        array_tables: list[tuple[str, list[Mapping[str, Any]]]] = []
        for raw_key, val in mapping.items():
            if val is None:
                continue
            key = _toml_key(str(raw_key))
            if isinstance(val, Mapping):
                nested_tables.append((key, val))
            elif isinstance(val, list) and val and all(isinstance(item, Mapping) for item in val):
                array_tables.append((key, val))
            else:
                lines.append(f"{key} = {_toml_scalar(val)}")
        for key, sub in nested_tables:
            sec = f"{prefix}.{key}" if prefix else key
            lines.append("")
            lines.append(f"[{sec}]")
            emit_table(sec, sub)
        for key, items in array_tables:
            sec = f"{prefix}.{key}" if prefix else key
            for item in items:
                lines.append("")
                lines.append(f"[[{sec}]]")
                emit_table(sec, item)

    emit_table("", data)
    return "\n".join(lines).lstrip() + "\n"
