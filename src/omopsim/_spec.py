"""Canonical simulation specification serialization, config I/O, and shared validators."""

from __future__ import annotations

import importlib
import json
import math
import re
import tomllib
from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from omopsim._errors import SpecificationError

if TYPE_CHECKING:
    from omopsim import _native as native
else:
    native = importlib.import_module("omopsim._native")

SPEC_SCHEMA_VERSION: int = 1
DgpVersion = Literal[3]
DEFAULT_DGP_VERSION: DgpVersion = 3

_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")


def parse_strict_iso_date(raw: str, label: str = "date") -> date:
    """Parse and validate a strict ``YYYY-MM-DD`` calendar date in ``1900..=2100``."""
    if not isinstance(raw, str) or not _ISO_DATE_RE.match(raw):
        raise SpecificationError(f"{label} must be a strict YYYY-MM-DD date string, got {raw!r}")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise SpecificationError(f"Invalid date for {label}: {raw!r}: {exc}") from exc
    if not (1900 <= parsed.year <= 2100):
        raise SpecificationError(f"{label} year must be in 1900..=2100, got {parsed.isoformat()}")
    return parsed


def require_bool(val: Any, label: str) -> bool:  # noqa: ANN401
    """Validate that ``val`` is strictly a ``bool``."""
    if not isinstance(val, bool):
        raise SpecificationError(f"{label} must be a boolean, got {val!r}")
    return val


def require_int(val: Any, label: str) -> int:  # noqa: ANN401
    """Validate that ``val`` is an ``int`` (rejecting ``bool``)."""
    if isinstance(val, bool) or not isinstance(val, int):
        raise SpecificationError(f"{label} must be an integer, got {val!r}")
    return val


def require_float(val: Any, label: str) -> float:  # noqa: ANN401
    """Validate that ``val`` is a numeric ``int`` or ``float`` (rejecting ``bool``)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise SpecificationError(f"{label} must be a number, got {val!r}")
    return float(val)


def require_str(val: Any, label: str) -> str:  # noqa: ANN401
    """Validate that ``val`` is a ``str``."""
    if not isinstance(val, str):
        raise SpecificationError(f"{label} must be a string, got {val!r}")
    return val


def require_mapping(val: Any, label: str) -> dict[str, Any]:  # noqa: ANN401
    """Validate that ``val`` is a ``dict`` mapping."""
    if not isinstance(val, dict):
        raise SpecificationError(f"{label} must be a mapping, got {type(val).__name__}")
    return val


def require_optional_mapping(data: Mapping[str, Any], key: str, label: str) -> dict[str, Any]:
    """Return ``data[key]`` as a ``dict`` mapping, defaulting ``None``/absent to ``{}``."""
    raw = data.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise SpecificationError(f"{label} must be a mapping, got {type(raw).__name__}")
    return raw


def require_key(data: Mapping[str, Any], key: str, ctx: str) -> Any:  # noqa: ANN401
    """Return required key ``key`` from mapping ``data`` or raise ``SpecificationError``."""
    if key not in data:
        raise SpecificationError(f"{ctx} requires {key!r}")
    return data[key]


def validate_u64_seed(seed: Any, label: str) -> int:  # noqa: ANN401
    """Validate an unsigned 64-bit integer seed in ``0..2^64-1``."""
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (1 << 64):
        raise SpecificationError(f"{label} must be a u64 integer in 0..2^64-1, got {seed!r}")
    return seed


def validate_dgp_version(dgp_version: Any, label: str) -> DgpVersion:  # noqa: ANN401
    """Validate that ``dgp_version`` equals the sole supported version (``3``)."""
    if isinstance(dgp_version, bool) or not isinstance(dgp_version, int) or dgp_version != 3:
        raise SpecificationError(
            f"Unsupported {label} {dgp_version!r}; only dgp_version=3 is supported"
        )
    return 3


def sql_path(path: Path) -> str:
    """Return a resolved single-quoted SQL path literal for DuckDB ``read_parquet``/``COPY``."""
    return "'" + str(path.resolve()).replace("'", "''") + "'"


def validate_sql_ident(name: str, label: str) -> str:
    """Validate a strict ASCII SQL identifier matching ``^[A-Za-z_][A-Za-z0-9_]*$``."""
    if not _SQL_IDENT_RE.match(name):
        raise SpecificationError(f"Invalid SQL identifier for {label}: {name!r}")
    return name


def quote_sql_ident(name: str, label: str = "identifier") -> str:
    """Validate and double-quote an ASCII SQL identifier."""
    return f'"{validate_sql_ident(name, label)}"'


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


def write_config_file(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a configuration mapping to a ``.json`` or ``.toml`` file."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    suffix = dst.suffix.lower()
    if suffix == ".json":
        dst.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    elif suffix == ".toml":
        dst.write_text(dump_toml(payload), encoding="utf-8")
    else:
        raise SpecificationError(
            f"Unsupported config file extension {dst.suffix!r}; expected '.json' or '.toml'"
        )
    return dst


def read_config_file(
    source: str | Path | Mapping[str, Any],
    *,
    kind: str = "Simulation",
) -> dict[str, Any]:
    """Load a configuration mapping from a ``dict``, ``.json`` file, or ``.toml`` file."""
    if isinstance(source, Mapping):
        return dict(source)
    src_path = Path(source)
    if not src_path.is_file():
        raise FileNotFoundError(f"{kind} config file not found: {src_path}")
    suffix = src_path.suffix.lower()
    raw_bytes = src_path.read_bytes()
    if suffix == ".json":
        try:
            loaded = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise SpecificationError(
                f"Invalid JSON {kind.lower()} config {src_path}: {exc}"
            ) from exc
    elif suffix == ".toml":
        try:
            loaded = tomllib.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise SpecificationError(
                f"Invalid TOML {kind.lower()} config {src_path}: {exc}"
            ) from exc
    else:
        raise SpecificationError(
            f"Unsupported config file extension {src_path.suffix!r}; expected '.json' or '.toml'"
        )
    if not isinstance(loaded, dict):
        raise SpecificationError(f"{kind} config in {src_path} must be a mapping")
    return loaded
