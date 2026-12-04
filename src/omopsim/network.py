"""Multi-site federated OMOP CDM network orchestration, archetypes, and transportability."""

from __future__ import annotations

import json
import math
import re
import tempfile
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Literal, Self, cast

import numpy as np

from omopsim._errors import SpecificationError
from omopsim._spec import DEFAULT_DGP_VERSION, DgpVersion
from omopsim.clinical import ClinicalModel
from omopsim.io import CdmVersion
from omopsim.population import AgeDistribution, Population
from omopsim.simulation import Simulation, SimulationRun
from omopsim.site import MisclassificationProfile, SitePresetName, SiteProfile
from omopsim.vocab import Vocab

if TYPE_CHECKING:
    from omopsim.oracle.network import NetworkOracleHandle

SiteArchetypeName = Literal[
    "eu_gp",
    "us_commercial_claims",
    "us_medicare_claims",
    "hospital_ehr",
    "nordic_linked",
]
SITE_ARCHETYPES: tuple[SiteArchetypeName, ...] = (
    "eu_gp",
    "us_commercial_claims",
    "us_medicare_claims",
    "hospital_ehr",
    "nordic_linked",
)
PopulationMode = Literal["independent", "coupled"]
CausalPathwayName = Literal["oa_nsaid_gibleed", "afib_stroke"]

NETWORK_CONFIG_SCHEMA_VERSION: int = 1

_VALID_SITE_ARCHETYPES: frozenset[str] = frozenset(SITE_ARCHETYPES)
_VALID_POPULATION_MODES: frozenset[str] = frozenset({"independent", "coupled"})
_VALID_CAUSAL_PATHWAYS: frozenset[str] = frozenset({"oa_nsaid_gibleed", "afib_stroke"})
_SITE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_TOML_BARE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_U64_MASK = (1 << 64) - 1
_MAX_CHUNK_SIZE = 10_000_000
_DEFAULT_VOCAB = Vocab.core()

_ARCHETYPE_SPECS: dict[SiteArchetypeName, dict[str, Any]] = {
    "eu_gp": {
        "age_dist": "eu_gp",
        "latent_shift": (0.0, 0.0, 0.0, 0.0, 0.0),
        "preset": "gp",
        "site_overrides": {
            "median_obs_years": 7.5,
            "lab_value_completeness": 0.82,
            "discharge_coding_lag_days": 14.0,
            "staggered_entry_fraction": 0.25,
            "coding_granularity": 0.55,
        },
        "default_icd_transition_date": None,
    },
    "us_commercial_claims": {
        "age_dist": "us_adult",
        "latent_shift": (-0.20, -0.15, 0.0, 0.0, -0.25),
        "preset": "claims",
        "site_overrides": {
            "median_obs_years": 2.8,
            "lab_value_completeness": 0.25,
            "inpatient_death_capture": 0.72,
            "outpatient_death_capture": 0.12,
            "staggered_entry_fraction": 0.40,
            "coding_granularity": 0.85,
        },
        "default_icd_transition_date": "2015-10-01",
    },
    "us_medicare_claims": {
        "age_dist": "elderly_medicare",
        "latent_shift": (0.20, 0.25, 0.05, 0.10, 0.30),
        "preset": "claims",
        "site_overrides": {
            "median_obs_years": 4.5,
            "lab_value_completeness": 0.30,
            "inpatient_death_capture": 0.92,
            "outpatient_death_capture": 0.88,
            "staggered_entry_fraction": 0.20,
            "coding_granularity": 0.90,
        },
        "default_icd_transition_date": "2015-10-01",
    },
    "hospital_ehr": {
        "age_dist": "general_adult",
        "latent_shift": (0.30, 0.35, 0.15, 0.20, 0.40),
        "preset": "ehr",
        "site_overrides": {
            "median_obs_years": 4.0,
            "lab_value_completeness": 0.96,
            "inpatient_death_capture": 0.96,
            "outpatient_death_capture": 0.22,
            "staggered_entry_fraction": 0.30,
            "coding_granularity": 1.40,
        },
        "default_icd_transition_date": None,
    },
    "nordic_linked": {
        "age_dist": "eu_gp",
        "latent_shift": (-0.05, -0.05, -0.05, -0.05, -0.05),
        "preset": "linked",
        "site_overrides": {
            "median_obs_years": 8.5,
            "lab_value_completeness": 0.94,
            "inpatient_death_capture": 0.99,
            "outpatient_death_capture": 0.99,
            "staggered_entry_fraction": 0.15,
            "coding_granularity": 1.10,
        },
        "default_icd_transition_date": None,
    },
}

_ARCHETYPE_V3_OVERRIDES: dict[SiteArchetypeName, dict[str, Any]] = {
    "eu_gp": {
        "age_dist": "eu_gp",
        "prescribing_shift": (-0.25, -0.35, -0.20, -0.45),
        "unmeasured_confounding": 0.45,
        "capture_race_ethnicity": False,
    },
    "us_commercial_claims": {
        "age_dist": "us_commercial",
        "prescribing_shift": (0.35, 0.45, 0.15, 0.50),
        "unmeasured_confounding": 0.65,
        "capture_race_ethnicity": True,
    },
    "us_medicare_claims": {
        "age_dist": "elderly_medicare",
        "prescribing_shift": (0.20, 0.25, 0.25, 0.10),
        "unmeasured_confounding": 0.55,
        "capture_race_ethnicity": True,
    },
    "hospital_ehr": {
        "age_dist": "general_adult",
        "prescribing_shift": (0.10, 0.30, 0.35, 0.25),
        "unmeasured_confounding": 0.70,
        "capture_race_ethnicity": True,
    },
    "nordic_linked": {
        "age_dist": "eu_gp",
        "prescribing_shift": (-0.15, -0.10, -0.30, -0.20),
        "unmeasured_confounding": 0.35,
        "capture_race_ethnicity": False,
    },
}

_CORNER_ORDER: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, 0, 1),
    (0, 1, 1),
    (1, 1, 1),
)
_SEQUENTIAL_CORNERS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (1, 1, 1),
)


def _fnv1a_64(data: bytes) -> int:
    """Compute the deterministic 64-bit FNV-1a hash of ``data``."""
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & _U64_MASK
    return h


def _splitmix64(value: int) -> int:
    """Apply one SplitMix64 mixing step on an unsigned 64-bit integer."""
    z = (value + 0x9E3779B97F4A7C15) & _U64_MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _U64_MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _U64_MASK
    return (z ^ (z >> 31)) & _U64_MASK


def _derive_site_seed(network_seed: int, site_id: str) -> int:
    """Derive a deterministic 64-bit per-site seed from ``network_seed`` and ``site_id``.

    Uses deterministic FNV-1a 64-bit hashing over UTF-8 ``site_id`` bytes mixed with
    ``network_seed`` through SplitMix64 so reordering sites in a network never changes
    any site's RNG stream.
    """
    site_hash = _fnv1a_64(site_id.encode("utf-8"))
    mixed = (_splitmix64(network_seed & _U64_MASK) ^ site_hash) & _U64_MASK
    return _splitmix64(mixed)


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


def _dump_network_toml(data: dict[str, Any]) -> str:
    """Serialize a validated ``NetworkSimulation`` config dict to readable TOML."""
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


def _validate_u64_seed(seed: Any, label: str) -> int:  # noqa: ANN401
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0 or seed >= (1 << 64):
        raise SpecificationError(f"{label} must be a u64 integer in 0..2^64-1, got {seed!r}")
    return seed


def _require_bool(value: Any, label: str) -> bool:  # noqa: ANN401
    if not isinstance(value, bool):
        raise SpecificationError(f"{label} must be a bool, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class NetworkSite:
    """Declarative specification for one site inside a multi-site ``NetworkSimulation``.

    Attributes:
        site_id: Stable identifier matching ``^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$``.
        population: Target site population demographics and calendar window.
        clinical: Layer-1 clinical biology model for this site.
        site: Layer-2 healthcare-system observation lens for this site.
        person_id_offset: Optional explicit non-negative writer-only ``person_id`` offset.
            When ``None``, ``NetworkSimulation`` computes deterministic non-overlapping
            offsets in independent mode (or ``0`` in coupled mode).
    """

    site_id: str
    population: Population
    clinical: ClinicalModel
    site: SiteProfile
    person_id_offset: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.site_id, str) or not _SITE_ID_RE.match(self.site_id):
            raise SpecificationError(
                f"NetworkSite.site_id must match ^[A-Za-z0-9][A-Za-z0-9_-]{{0,63}}$, "
                f"got {self.site_id!r}"
            )
        if not isinstance(self.population, Population):
            raise SpecificationError(
                f"NetworkSite.population must be a Population, got {type(self.population).__name__}"
            )
        if not isinstance(self.clinical, ClinicalModel):
            raise SpecificationError(
                f"NetworkSite.clinical must be a ClinicalModel, got {type(self.clinical).__name__}"
            )
        if not isinstance(self.site, SiteProfile):
            raise SpecificationError(
                f"NetworkSite.site must be a SiteProfile, got {type(self.site).__name__}"
            )
        if self.person_id_offset is not None and (
            isinstance(self.person_id_offset, bool)
            or not isinstance(self.person_id_offset, int)
            or self.person_id_offset < 0
        ):
            raise SpecificationError(
                f"NetworkSite.person_id_offset must be a non-negative integer or None, "
                f"got {self.person_id_offset!r}"
            )
        if (
            self.person_id_offset is not None
            and self.population.person_id_offset != 0
            and self.person_id_offset != self.population.person_id_offset
        ):
            raise SpecificationError(
                f"NetworkSite {self.site_id!r} has conflicting person_id_offset="
                f"{self.person_id_offset} and population.person_id_offset="
                f"{self.population.person_id_offset}"
            )

    @classmethod
    def archetype(
        cls,
        archetype: SiteArchetypeName,
        *,
        site_id: str | None = None,
        n: int = 10_000,
        calendar: tuple[str, str] = ("2016-01-01", "2024-12-31"),
        misclassification: bool = False,
        icd_transition_date: str | None = None,
        person_id_offset: int | None = None,
        background_cloud_size: int = 1_500,
        negative_control_count: int = 25,
        dgp_version: DgpVersion = DEFAULT_DGP_VERSION,
    ) -> NetworkSite:
        """Instantiate one of the five canonical federated healthcare-system archetypes."""
        if archetype not in _VALID_SITE_ARCHETYPES:
            raise SpecificationError(
                f"Unknown site archetype {archetype!r}; expected one of {list(SITE_ARCHETYPES)}"
            )
        if not isinstance(misclassification, bool):
            raise SpecificationError(f"misclassification must be a bool, got {misclassification!r}")

        spec = _ARCHETYPE_SPECS[archetype]
        v3_ov = _ARCHETYPE_V3_OVERRIDES[archetype] if dgp_version >= 3 else None
        age_dist: AgeDistribution = v3_ov["age_dist"] if v3_ov is not None else spec["age_dist"]
        latent_shift: tuple[float, float, float, float, float] = spec["latent_shift"]
        preset: SitePresetName = spec["preset"]
        default_icd: str | None = spec["default_icd_transition_date"]
        resolved_icd = default_icd if icd_transition_date is None else icd_transition_date

        base_site = SiteProfile.preset(preset, cdm_source_name=f"omopsim_{archetype}")
        site_kwargs: dict[str, Any] = dict(spec["site_overrides"])
        site_kwargs["icd_transition_date"] = resolved_icd
        if v3_ov is not None:
            site_kwargs["capture_race_ethnicity"] = v3_ov["capture_race_ethnicity"]
        if misclassification:
            site_kwargs["misclassification"] = MisclassificationProfile.realistic(preset)
        resolved_site = replace(base_site, **site_kwargs)

        population = Population(
            n=n,
            calendar=calendar,
            age_dist=age_dist,
            latent_shift=latent_shift,
        )
        if v3_ov is not None:
            clinical = ClinicalModel.general_population(
                unmeasured_confounding=v3_ov["unmeasured_confounding"],
                background_cloud_size=background_cloud_size,
                negative_control_count=negative_control_count,
                prescribing_shift=v3_ov["prescribing_shift"],
            )
        else:
            clinical = ClinicalModel.general_population(
                background_cloud_size=background_cloud_size,
                negative_control_count=negative_control_count,
            )
        return cls(
            site_id=archetype if site_id is None else site_id,
            population=population,
            clinical=clinical,
            site=resolved_site,
            person_id_offset=person_id_offset,
        )

    def to_config_dict(self) -> dict[str, Any]:
        """Serialize this ``NetworkSite`` into a JSON/TOML-compatible dictionary."""
        payload: dict[str, Any] = {
            "site_id": self.site_id,
            "population": self.population.to_spec_dict(),
            "clinical": self.clinical.to_spec_dict(),
            "site": self.site.to_spec_dict(),
        }
        if self.person_id_offset is not None:
            payload["person_id_offset"] = self.person_id_offset
        return payload

    @classmethod
    def from_config_dict(cls, data: Mapping[str, Any]) -> NetworkSite:
        """Reconstruct a validated ``NetworkSite`` from a config dictionary."""
        if not isinstance(data, Mapping):
            raise SpecificationError("NetworkSite config entry must be a mapping")
        if "archetype" in data and "population" not in data and "site" not in data:
            raw_arch = str(data["archetype"])
            if raw_arch not in _VALID_SITE_ARCHETYPES:
                raise SpecificationError(
                    f"Unknown site archetype {raw_arch!r}; expected one of {list(SITE_ARCHETYPES)}"
                )
            arch_name = cast(SiteArchetypeName, raw_arch)
            raw_cal = data.get("calendar")
            if raw_cal is None:
                cal = ("2016-01-01", "2024-12-31")
            elif isinstance(raw_cal, (list, tuple)) and len(raw_cal) == 2:
                cal = (str(raw_cal[0]), str(raw_cal[1]))
            else:
                raise SpecificationError("NetworkSite archetype calendar must be [start, end]")
            return cls.archetype(
                arch_name,
                site_id=None if data.get("site_id") is None else str(data["site_id"]),
                n=data.get("n", 10_000),
                calendar=cal,
                misclassification=_require_bool(
                    data.get("misclassification", False),
                    "NetworkSite.misclassification",
                ),
                icd_transition_date=(
                    None
                    if data.get("icd_transition_date") is None
                    else str(data["icd_transition_date"])
                ),
                person_id_offset=data.get("person_id_offset"),
                background_cloud_size=data.get("background_cloud_size", 1_500),
                negative_control_count=data.get("negative_control_count", 25),
            )

        if "site_id" not in data:
            raise SpecificationError("NetworkSite config entry requires 'site_id'")
        raw_pop = data.get("population")
        if not isinstance(raw_pop, Mapping):
            raise SpecificationError("NetworkSite config 'population' must be a mapping")
        raw_clin = data.get("clinical")
        if not isinstance(raw_clin, Mapping):
            raise SpecificationError("NetworkSite config 'clinical' must be a mapping")
        raw_site = data.get("site")
        if isinstance(raw_site, str):
            site_profile = SiteProfile.preset(cast(SitePresetName, raw_site))
        elif isinstance(raw_site, Mapping):
            site_profile = SiteProfile.from_spec_dict(dict(raw_site))
        else:
            raise SpecificationError("NetworkSite config 'site' must be a preset string or mapping")

        return cls(
            site_id=str(data["site_id"]),
            population=Population.from_spec_dict(dict(raw_pop)),
            clinical=ClinicalModel.from_spec_dict(dict(raw_clin)),
            site=site_profile,
            person_id_offset=data.get("person_id_offset"),
        )


@dataclass(frozen=True, slots=True)
class ShapleyDecomposition:
    """Exact 3-player Shapley decomposition of a metric across Population, Biology, and Lens.

    Attributes:
        metric: Metric name returned by ``evaluate_fn``.
        source_value: Metric value at corner ``(0, 0, 0)`` (source site).
        target_value: Metric value at corner ``(1, 1, 1)`` (target site).
        total_shift: Exact difference ``target_value - source_value``.
        phi_population: Shapley attribution to population case-mix shift.
        phi_biology: Shapley attribution to Layer-1 clinical biology shift.
        phi_lens: Shapley attribution to Layer-2 site observation lens shift.
        sequential_population: Telescoping increment ``v(1, 0, 0) - v(0, 0, 0)``.
        sequential_biology: Telescoping increment ``v(1, 1, 0) - v(1, 0, 0)``.
        sequential_lens: Telescoping increment ``v(1, 1, 1) - v(1, 1, 0)``.
    """

    metric: str
    source_value: float
    target_value: float
    total_shift: float
    phi_population: float
    phi_biology: float
    phi_lens: float
    sequential_population: float
    sequential_biology: float
    sequential_lens: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this metric's Shapley decomposition to a JSON-compatible dictionary."""
        return {
            "metric": self.metric,
            "source_value": self.source_value,
            "target_value": self.target_value,
            "total_shift": self.total_shift,
            "phi_population": self.phi_population,
            "phi_biology": self.phi_biology,
            "phi_lens": self.phi_lens,
            "sequential_population": self.sequential_population,
            "sequential_biology": self.sequential_biology,
            "sequential_lens": self.sequential_lens,
        }


@dataclass(frozen=True, slots=True)
class TransportabilityReport:
    """Complete ``2^3`` factorial transportability decomposition between two network sites.

    Attributes:
        source_site: Source ``site_id`` corresponding to factorial corner ``(0, 0, 0)``.
        target_site: Target ``site_id`` corresponding to factorial corner ``(1, 1, 1)``.
        seed: Shared deterministic seed used across all eight factorial corners.
        metrics: Per-metric ``ShapleyDecomposition`` keyed by metric name.
        corners: Mapping from ``(p, b, l)`` corner tuples to evaluated metric dictionaries.
        sequential_path: Ordered telescoping path ``((0,0,0), (1,0,0), (1,1,0), (1,1,1))``
            paired with each corner's metric dictionary.
    """

    source_site: str
    target_site: str
    seed: int
    metrics: dict[str, ShapleyDecomposition]
    corners: dict[tuple[int, int, int], dict[str, float]]
    sequential_path: tuple[tuple[tuple[int, int, int], dict[str, float]], ...]

    def __getitem__(self, metric: str) -> ShapleyDecomposition:
        return self.metrics[metric]

    def to_dict(self) -> dict[str, Any]:
        """Serialize this transportability report to a JSON-compatible dictionary."""
        return {
            "source_site": self.source_site,
            "target_site": self.target_site,
            "seed": self.seed,
            "metrics": {name: dec.to_dict() for name, dec in self.metrics.items()},
            "corners": {
                f"{p_bit}{b_bit}{l_bit}": dict(vals)
                for (p_bit, b_bit, l_bit), vals in self.corners.items()
            },
            "sequential_path": [
                {"corner": [p_bit, b_bit, l_bit], "metrics": dict(vals)}
                for (p_bit, b_bit, l_bit), vals in self.sequential_path
            ],
        }


@dataclass(slots=True)
class NetworkRun:
    """Materialized result of a multi-site ``NetworkSimulation`` run."""

    root_dir: Path
    runs: dict[str, SimulationRun]
    manifest: dict[str, Any]
    duckdb_paths: dict[str, Path] = field(default_factory=dict)
    sqlite_paths: dict[str, Path] = field(default_factory=dict)
    oracle_sqlite_paths: dict[str, Path] = field(default_factory=dict)
    _temp_dir: tempfile.TemporaryDirectory[str] | None = field(default=None, repr=False)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __getitem__(self, site_id: str) -> SimulationRun:
        return self.runs[site_id]

    def __len__(self) -> int:
        return len(self.runs)

    def __iter__(self) -> Iterator[str]:
        return iter(self.runs)

    @property
    def site_ids(self) -> tuple[str, ...]:
        """Return the ordered tuple of generated ``site_id`` values."""
        return tuple(self.runs.keys())

    @property
    def manifest_path(self) -> Path:
        """Return the path to ``network_manifest.json`` under ``root_dir``."""
        return self.root_dir / "network_manifest.json"

    @property
    def oracle(self) -> NetworkOracleHandle | None:
        """Return a ``NetworkOracleHandle`` across all generated sites, or ``None`` if disabled."""
        if not self.runs or any(run.oracle is None for run in self.runs.values()):
            return None
        from omopsim.oracle.network import NetworkOracleHandle

        site_oracles = {sid: run.oracle for sid, run in self.runs.items() if run.oracle is not None}
        return NetworkOracleHandle(
            site_oracles,
            superpopulation_params=self.manifest.get("superpopulation_params"),
        )

    def close(self) -> None:
        """Close all per-site handles and clean up any managed temporary root directory."""
        for run in self.runs.values():
            run.close()
        if self._temp_dir is not None:
            self._temp_dir.cleanup()
            self._temp_dir = None


@dataclass(frozen=True, slots=True)
class NetworkSimulation:
    """Declarative multi-site federated OMOP CDM network simulation specification.

    Attributes:
        sites: Non-empty tuple of ``NetworkSite`` definitions with unique ``site_id``s.
        population_mode: ``"independent"`` (distinct populations with deterministic
            ``site_id``-derived seeds and non-overlapping ``person_id`` ranges) or
            ``"coupled"`` (shared seed and identical Layer-1 ``bio_spec_sha256`` viewed
            through distinct Layer-2 ``SiteProfile`` lenses).
        vocab: Shared vocabulary descriptor across all sites (defaults to ``Vocab.core()``).
        cdm_version: Target OMOP CDM version (``"5.4"`` or ``"5.5"``).
        dgp_version: DGP reproducibility version (``1`` or ``2``).
        seed: Master deterministic 64-bit network seed.
        chunk_size: Persons per deterministic Rayon worker chunk.
        allow_int64_keys: Whether to opt into 64-bit primary keys / ``person_id``s.
        superpopulation_params: Optional metadata recording random-effects superpopulation
            truth (e.g. ``mu``, ``tau2``, ``pathway``, and per-site ``site_log_hrs``).
    """

    sites: tuple[NetworkSite, ...]
    population_mode: PopulationMode = "independent"
    vocab: Vocab = field(default_factory=Vocab.core)
    cdm_version: CdmVersion = "5.4"
    dgp_version: DgpVersion = DEFAULT_DGP_VERSION
    seed: int = 42
    chunk_size: int = 8_192
    allow_int64_keys: bool = False
    superpopulation_params: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.sites, list):
            object.__setattr__(self, "sites", tuple(self.sites))
        elif not isinstance(self.sites, tuple):
            raise SpecificationError(
                f"NetworkSimulation.sites must be a tuple of NetworkSite, "
                f"got {type(self.sites).__name__}"
            )
        if not self.sites:
            raise SpecificationError("NetworkSimulation.sites must be non-empty")

        seen_ids: set[str] = set()
        for site in self.sites:
            if not isinstance(site, NetworkSite):
                raise SpecificationError(
                    f"Every element of NetworkSimulation.sites must be a NetworkSite, "
                    f"got {type(site).__name__}"
                )
            if site.site_id in seen_ids:
                raise SpecificationError(
                    f"Duplicate site_id {site.site_id!r} in NetworkSimulation.sites"
                )
            seen_ids.add(site.site_id)

        if self.population_mode not in _VALID_POPULATION_MODES:
            raise SpecificationError(
                f"Unknown population_mode {self.population_mode!r}; "
                f"expected one of {sorted(_VALID_POPULATION_MODES)}"
            )
        if not isinstance(self.vocab, Vocab):
            raise SpecificationError(
                f"NetworkSimulation.vocab must be a Vocab, got {type(self.vocab).__name__}"
            )
        if self.cdm_version not in ("5.4", "5.5"):
            raise SpecificationError(
                f"NetworkSimulation.cdm_version must be '5.4' or '5.5', got {self.cdm_version!r}"
            )
        if (
            isinstance(self.dgp_version, bool)
            or not isinstance(self.dgp_version, int)
            or self.dgp_version not in (1, 2, 3)
        ):
            raise SpecificationError(
                f"NetworkSimulation.dgp_version must be 1, 2, or 3, got {self.dgp_version!r}"
            )
        _validate_u64_seed(self.seed, "NetworkSimulation.seed")
        if (
            isinstance(self.chunk_size, bool)
            or not isinstance(self.chunk_size, int)
            or self.chunk_size < 1
            or self.chunk_size > _MAX_CHUNK_SIZE
        ):
            raise SpecificationError(
                f"NetworkSimulation.chunk_size must be in 1..={_MAX_CHUNK_SIZE}, "
                f"got {self.chunk_size!r}"
            )
        if not isinstance(self.allow_int64_keys, bool):
            raise SpecificationError(
                f"NetworkSimulation.allow_int64_keys must be a bool, got {self.allow_int64_keys!r}"
            )
        if self.superpopulation_params is not None and not isinstance(
            self.superpopulation_params, dict
        ):
            raise SpecificationError(
                "NetworkSimulation.superpopulation_params must be a dict or None"
            )

        # Eagerly validate per-site specs, ID ranges, and coupled bio_spec_sha256 invariants.
        self.build_simulations()

    def build_simulations(self) -> dict[str, Simulation]:
        """Resolve every ``NetworkSite`` into a validated ``Simulation`` object."""
        if self.population_mode == "independent":
            max_n = max(site.population.n for site in self.sites)
            stride = max(1_000_000, 10 ** math.ceil(math.log10(max_n + 1)))
            sorted_sites = sorted(self.sites, key=lambda s: s.site_id)
            resolved_offsets: dict[str, int] = {}
            intervals: list[tuple[int, int, str]] = []
            for idx, site in enumerate(sorted_sites):
                if site.person_id_offset is not None:
                    offset = site.person_id_offset
                elif site.population.person_id_offset != 0:
                    offset = site.population.person_id_offset
                else:
                    offset = idx * stride
                resolved_offsets[site.site_id] = offset
                intervals.append((offset + 1, offset + site.population.n, site.site_id))

            intervals.sort(key=lambda item: (item[0], item[1], item[2]))
            for i in range(1, len(intervals)):
                prev_start, prev_end, prev_id = intervals[i - 1]
                cur_start, cur_end, cur_id = intervals[i]
                if cur_start <= prev_end:
                    raise SpecificationError(
                        f"Overlapping person_id ranges in independent mode: site {prev_id!r} "
                        f"[{prev_start}, {prev_end}] overlaps site {cur_id!r} "
                        f"[{cur_start}, {cur_end}]"
                    )

            sims: dict[str, Simulation] = {}
            for site in self.sites:
                pop = replace(site.population, person_id_offset=resolved_offsets[site.site_id])
                sims[site.site_id] = Simulation(
                    population=pop,
                    clinical=site.clinical,
                    site=site.site,
                    vocab=self.vocab,
                    cdm_version=self.cdm_version,
                    dgp_version=self.dgp_version,
                    seed=_derive_site_seed(self.seed, site.site_id),
                    chunk_size=self.chunk_size,
                    allow_int64_keys=self.allow_int64_keys,
                )
            return sims

        # Coupled mode: shared seed, identical Layer-1 bio_spec_sha256 across all sites.
        sims = {}
        for site in self.sites:
            if site.person_id_offset is not None:
                offset = site.person_id_offset
            elif site.population.person_id_offset != 0:
                offset = site.population.person_id_offset
            else:
                offset = 0
            pop = replace(site.population, person_id_offset=offset)
            sims[site.site_id] = Simulation(
                population=pop,
                clinical=site.clinical,
                site=site.site,
                vocab=self.vocab,
                cdm_version=self.cdm_version,
                dgp_version=self.dgp_version,
                seed=self.seed,
                chunk_size=self.chunk_size,
                allow_int64_keys=self.allow_int64_keys,
            )

        ref_id = self.sites[0].site_id
        ref_bio = sims[ref_id].bio_spec_sha256()
        mismatched = [
            site.site_id
            for site in self.sites[1:]
            if sims[site.site_id].bio_spec_sha256() != ref_bio
        ]
        if mismatched:
            raise SpecificationError(
                f"NetworkSimulation(population_mode='coupled') requires identical Layer-1 "
                f"biological specification (bio_spec_sha256) across all sites; reference site "
                f"{ref_id!r} ({ref_bio[:12]}...) disagrees with site(s): "
                f"{', '.join(repr(sid) for sid in mismatched)}"
            )
        return sims

    @classmethod
    def default_network(
        cls,
        *,
        n_per_site: int = 10_000,
        population_mode: PopulationMode = "independent",
        archetypes: Sequence[SiteArchetypeName] = SITE_ARCHETYPES,
        calendar: tuple[str, str] = ("2016-01-01", "2024-12-31"),
        misclassification: bool = False,
        icd_transition_date: str | None = None,
        background_cloud_size: int = 1_500,
        negative_control_count: int = 25,
        vocab: Vocab = _DEFAULT_VOCAB,
        cdm_version: CdmVersion = "5.4",
        dgp_version: DgpVersion = DEFAULT_DGP_VERSION,
        seed: int = 42,
        chunk_size: int = 8_192,
        allow_int64_keys: bool = False,
    ) -> NetworkSimulation:
        """Build a 5-site (or archetype-subset) federated network specification.

        When ``population_mode="coupled"``, all sites share one common ``Population``
        (``age_dist="general_adult"``) and one common ``ClinicalModel`` while preserving
        each archetype's distinct Layer-2 ``SiteProfile`` observation lens.
        """
        arch_tuple = tuple(archetypes)
        if not arch_tuple:
            raise SpecificationError("archetypes must be non-empty")
        for arch in arch_tuple:
            if arch not in _VALID_SITE_ARCHETYPES:
                raise SpecificationError(
                    f"Unknown site archetype {arch!r}; expected one of {list(SITE_ARCHETYPES)}"
                )

        built = [
            NetworkSite.archetype(
                arch,
                n=n_per_site,
                calendar=calendar,
                misclassification=misclassification,
                icd_transition_date=icd_transition_date,
                background_cloud_size=background_cloud_size,
                negative_control_count=negative_control_count,
                dgp_version=dgp_version,
            )
            for arch in arch_tuple
        ]
        if population_mode == "coupled":
            shared_pop = Population(n=n_per_site, calendar=calendar, age_dist="general_adult")
            shared_clin = ClinicalModel.general_population(
                background_cloud_size=background_cloud_size,
                negative_control_count=negative_control_count,
            )
            built = [replace(site, population=shared_pop, clinical=shared_clin) for site in built]

        return cls(
            sites=tuple(built),
            population_mode=population_mode,
            vocab=vocab,
            cdm_version=cdm_version,
            dgp_version=dgp_version,
            seed=seed,
            chunk_size=chunk_size,
            allow_int64_keys=allow_int64_keys,
        )

    @classmethod
    def random_effects(
        cls,
        *,
        k: int = 10,
        pathway: CausalPathwayName = "oa_nsaid_gibleed",
        mu: float = -0.35,
        tau2: float = 0.04,
        n_per_site: int = 2_000,
        site_archetypes: Sequence[SiteArchetypeName] | None = None,
        calendar: tuple[str, str] = ("2016-01-01", "2024-12-31"),
        background_cloud_size: int = 200,
        negative_control_count: int = 10,
        vocab: Vocab = _DEFAULT_VOCAB,
        cdm_version: CdmVersion = "5.4",
        dgp_version: DgpVersion = DEFAULT_DGP_VERSION,
        seed: int = 42,
        misclassification: bool = False,
        chunk_size: int = 8_192,
        allow_int64_keys: bool = False,
    ) -> NetworkSimulation:
        """Build a ``K``-site random-effects meta-analysis network with known ``(mu, tau2)``.

        Draws site-specific structural log-hazard ratios ``theta_s ~ Normal(mu, sqrt(tau2))``
        deterministically from ``seed`` (clamped to ``[-14.0, 14.0]``), assigns them to
        ``site_01..site_{k:02d}`` cycling over ``site_archetypes``, and records the
        superpopulation truth in ``superpopulation_params``.
        """
        if isinstance(k, bool) or not isinstance(k, int) or k < 2:
            raise SpecificationError(f"random_effects k must be an integer >= 2, got {k!r}")
        if pathway not in _VALID_CAUSAL_PATHWAYS:
            raise SpecificationError(
                f"random_effects pathway must be one of {sorted(_VALID_CAUSAL_PATHWAYS)}, "
                f"got {pathway!r}"
            )
        if isinstance(mu, bool) or not math.isfinite(mu) or not -10.0 <= mu <= 10.0:
            raise SpecificationError(
                f"random_effects mu must be finite and in [-10, 10], got {mu!r}"
            )
        if isinstance(tau2, bool) or not math.isfinite(tau2) or tau2 < 0.0:
            raise SpecificationError(f"random_effects tau2 must be finite and >= 0, got {tau2!r}")
        _validate_u64_seed(seed, "random_effects seed")

        arch_pool = tuple(SITE_ARCHETYPES) if site_archetypes is None else tuple(site_archetypes)
        if not arch_pool:
            raise SpecificationError("random_effects site_archetypes must be non-empty")
        for arch in arch_pool:
            if arch not in _VALID_SITE_ARCHETYPES:
                raise SpecificationError(
                    f"Unknown site archetype {arch!r}; expected one of {list(SITE_ARCHETYPES)}"
                )

        rng = np.random.default_rng(seed)
        if tau2 == 0.0:
            raw_thetas = np.full(k, float(mu), dtype=np.float64)
        else:
            raw_thetas = rng.normal(loc=float(mu), scale=math.sqrt(float(tau2)), size=k)
        thetas = np.clip(raw_thetas, -14.0, 14.0)

        sites: list[NetworkSite] = []
        site_log_hrs: dict[str, float] = {}
        for idx in range(k):
            sid = f"site_{idx + 1:02d}"
            arch = arch_pool[idx % len(arch_pool)]
            theta_s = float(thetas[idx])
            base = NetworkSite.archetype(
                arch,
                site_id=sid,
                n=n_per_site,
                calendar=calendar,
                misclassification=misclassification,
                background_cloud_size=background_cloud_size,
                negative_control_count=negative_control_count,
                dgp_version=dgp_version,
            )
            sites.append(
                replace(base, clinical=base.clinical.with_override(pathway, true_log_hr=theta_s))
            )
            site_log_hrs[sid] = theta_s

        if pathway == "oa_nsaid_gibleed":
            sp_target, sp_comparator = "celecoxib", "non_selective_nsaid"
        else:
            sp_target, sp_comparator = "warfarin", "no_anticoag"

        superpop: dict[str, Any] = {
            "pathway": pathway,
            "scale": "log_hr",
            "target": sp_target,
            "comparator": sp_comparator,
            "mu": float(mu),
            "tau2": float(tau2),
            "k": int(k),
            "site_log_hrs": site_log_hrs,
        }
        return cls(
            sites=tuple(sites),
            population_mode="independent",
            vocab=vocab,
            cdm_version=cdm_version,
            dgp_version=dgp_version,
            seed=seed,
            chunk_size=chunk_size,
            allow_int64_keys=allow_int64_keys,
            superpopulation_params=superpop,
        )

    def _site_lookup(self) -> dict[str, NetworkSite]:
        return {site.site_id: site for site in self.sites}

    def hybrid(
        self,
        *,
        population: str | Population,
        biology: str | ClinicalModel,
        lens: str | SiteProfile,
        seed: int | None = None,
        person_id_offset: int = 0,
    ) -> Simulation:
        """Assemble a counterfactual hybrid ``Simulation`` mixing Population, Biology, and Lens.

        Each of ``population``, ``biology``, and ``lens`` may be passed either as a
        ``site_id`` belonging to this network or as an explicit specification object.
        """
        site_map = self._site_lookup()

        if isinstance(population, str):
            if population not in site_map:
                raise SpecificationError(
                    f"Unknown population site_id {population!r}; available: {sorted(site_map)}"
                )
            resolved_pop = site_map[population].population
        elif isinstance(population, Population):
            resolved_pop = population
        else:
            raise SpecificationError(
                f"hybrid population must be a site_id or Population, "
                f"got {type(population).__name__}"
            )

        if isinstance(biology, str):
            if biology not in site_map:
                raise SpecificationError(
                    f"Unknown biology site_id {biology!r}; available: {sorted(site_map)}"
                )
            resolved_clin = site_map[biology].clinical
        elif isinstance(biology, ClinicalModel):
            resolved_clin = biology
        else:
            raise SpecificationError(
                f"hybrid biology must be a site_id or ClinicalModel, got {type(biology).__name__}"
            )

        if isinstance(lens, str):
            if lens not in site_map:
                raise SpecificationError(
                    f"Unknown lens site_id {lens!r}; available: {sorted(site_map)}"
                )
            resolved_site = site_map[lens].site
        elif isinstance(lens, SiteProfile):
            resolved_site = lens
        else:
            raise SpecificationError(
                f"hybrid lens must be a site_id or SiteProfile, got {type(lens).__name__}"
            )

        resolved_seed = self.seed if seed is None else _validate_u64_seed(seed, "hybrid seed")
        return Simulation(
            population=replace(resolved_pop, person_id_offset=person_id_offset),
            clinical=resolved_clin,
            site=resolved_site,
            vocab=self.vocab,
            cdm_version=self.cdm_version,
            dgp_version=self.dgp_version,
            seed=resolved_seed,
            chunk_size=self.chunk_size,
            allow_int64_keys=self.allow_int64_keys,
        )

    def decompose_transportability(
        self,
        source_site: str,
        target_site: str,
        evaluate_fn: Callable[[SimulationRun], Mapping[str, float]],
        *,
        seed: int | None = None,
        out_dir: str | Path | None = None,
        oracle: bool = True,
        num_threads: int | None = None,
    ) -> TransportabilityReport:
        """Compute an exact ``2^3`` Shapley transportability decomposition across P, B, and L.

        Evaluates ``evaluate_fn(run)`` on all 8 corners ``(p, b, l) in {0, 1}^3`` where
        ``0 = source_site`` and ``1 = target_site`` under a single shared ``seed`` (so
        lens-only contrasts couple identical latent patients), then computes exact
        3-player Shapley values ``(phi_population, phi_biology, phi_lens)`` for every
        numeric metric returned by ``evaluate_fn``.
        """
        site_map = self._site_lookup()
        if source_site not in site_map:
            raise SpecificationError(
                f"Unknown source_site {source_site!r}; available: {sorted(site_map)}"
            )
        if target_site not in site_map:
            raise SpecificationError(
                f"Unknown target_site {target_site!r}; available: {sorted(site_map)}"
            )
        resolved_seed = (
            self.seed
            if seed is None
            else _validate_u64_seed(seed, "decompose_transportability seed")
        )
        base_out = None if out_dir is None else Path(out_dir)

        corners: dict[tuple[int, int, int], dict[str, float]] = {}
        expected_keys: tuple[str, ...] | None = None

        for corner in _CORNER_ORDER:
            p_bit, b_bit, l_bit = corner
            sim = self.hybrid(
                population=target_site if p_bit else source_site,
                biology=target_site if b_bit else source_site,
                lens=target_site if l_bit else source_site,
                seed=resolved_seed,
                person_id_offset=0,
            )
            corner_dir = None if base_out is None else base_out / f"corner_{p_bit}{b_bit}{l_bit}"
            with sim.generate(
                corner_dir,
                oracle=oracle,
                overwrite=True,
                num_threads=num_threads,
            ) as run:
                raw_metrics = evaluate_fn(run)

            if not isinstance(raw_metrics, Mapping):
                raise SpecificationError(
                    f"evaluate_fn must return a Mapping[str, float], "
                    f"got {type(raw_metrics).__name__} at corner {corner}"
                )

            numeric_metrics: dict[str, float] = {}
            for key, val in raw_metrics.items():
                if isinstance(val, (bool, np.bool_)):
                    continue
                if isinstance(val, (int, float, np.integer, np.floating)):
                    fval = float(val)
                    if not math.isfinite(fval):
                        raise SpecificationError(
                            f"Non-finite metric {key!r}={val!r} returned at corner {corner}"
                        )
                    numeric_metrics[str(key)] = fval

            if not numeric_metrics:
                raise SpecificationError(
                    f"evaluate_fn returned no numeric metrics at corner {corner}"
                )
            cur_keys = tuple(sorted(numeric_metrics.keys()))
            if expected_keys is None:
                expected_keys = cur_keys
            elif cur_keys != expected_keys:
                raise SpecificationError(
                    f"evaluate_fn returned inconsistent metric keys at corner {corner}: "
                    f"expected {list(expected_keys)}, got {list(cur_keys)}"
                )
            corners[corner] = numeric_metrics

        assert expected_keys is not None
        decompositions: dict[str, ShapleyDecomposition] = {}
        for metric_name in expected_keys:
            v000 = corners[(0, 0, 0)][metric_name]
            v100 = corners[(1, 0, 0)][metric_name]
            v010 = corners[(0, 1, 0)][metric_name]
            v001 = corners[(0, 0, 1)][metric_name]
            v110 = corners[(1, 1, 0)][metric_name]
            v101 = corners[(1, 0, 1)][metric_name]
            v011 = corners[(0, 1, 1)][metric_name]
            v111 = corners[(1, 1, 1)][metric_name]

            phi_p = (
                (1.0 / 3.0) * (v100 - v000)
                + (1.0 / 6.0) * (v110 - v010)
                + (1.0 / 6.0) * (v101 - v001)
                + (1.0 / 3.0) * (v111 - v011)
            )
            phi_b = (
                (1.0 / 3.0) * (v010 - v000)
                + (1.0 / 6.0) * (v110 - v100)
                + (1.0 / 6.0) * (v011 - v001)
                + (1.0 / 3.0) * (v111 - v101)
            )
            phi_l = (
                (1.0 / 3.0) * (v001 - v000)
                + (1.0 / 6.0) * (v101 - v100)
                + (1.0 / 6.0) * (v011 - v010)
                + (1.0 / 3.0) * (v111 - v110)
            )
            decompositions[metric_name] = ShapleyDecomposition(
                metric=metric_name,
                source_value=v000,
                target_value=v111,
                total_shift=v111 - v000,
                phi_population=phi_p,
                phi_biology=phi_b,
                phi_lens=phi_l,
                sequential_population=v100 - v000,
                sequential_biology=v110 - v100,
                sequential_lens=v111 - v110,
            )

        seq_path = tuple((c, dict(corners[c])) for c in _SEQUENTIAL_CORNERS)
        return TransportabilityReport(
            source_site=source_site,
            target_site=target_site,
            seed=resolved_seed,
            metrics=decompositions,
            corners=corners,
            sequential_path=seq_path,
        )

    def generate(
        self,
        out_dir: str | Path | None = None,
        *,
        oracle: bool = True,
        duckdb: bool = False,
        sqlite: bool = False,
        init_achilles_tables: bool = False,
        overwrite: bool = True,
        num_threads: int | None = None,
    ) -> NetworkRun:
        """Generate all network sites into ``root/<site_id>`` and write ``network_manifest.json``.

        Args:
            out_dir: Optional root directory for per-site outputs and ``network_manifest.json``.
                When ``None``, creates a managed temporary root directory.
            oracle: Whether to generate isolated ``oracle/`` sidecar tables for every site.
            duckdb: Whether to materialize ``<root>/<site_id>/<site_id>.duckdb`` per site.
            sqlite: Whether to materialize ``<root>/<site_id>/<site_id>.sqlite`` (and
                ``<site_id>_oracle.sqlite`` when ``oracle=True``) per site.
            init_achilles_tables: Whether to create empty Achilles 1.7.2 tables inside
                materialized DuckDB/SQLite databases.
            overwrite: If ``False`` and target outputs already exist, raise ``FileExistsError``.
            num_threads: Optional explicit Rayon thread count per site generation.

        Returns:
            ``NetworkRun`` handle (supports ``with net.generate(...) as nrun:``).
        """
        sims = self.build_simulations()

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        if out_dir is None:
            temp_dir = tempfile.TemporaryDirectory(prefix="omopsim_network_")
            root_dir = Path(temp_dir.name)
        else:
            raw_root = Path(out_dir)
            if raw_root.is_symlink():
                raise SpecificationError(
                    f"Refusing to generate network into symlink path {raw_root}; "
                    "pass a real directory path."
                )
            if raw_root.exists():
                if not raw_root.is_dir():
                    raise SpecificationError(f"Refusing to overwrite non-directory path {raw_root}")
                if not overwrite:
                    manifest_exists = (raw_root / "network_manifest.json").exists()
                    any_site_exists = any(
                        (raw_root / sid / "cdm").exists() or (raw_root / sid / "oracle").exists()
                        for sid in sims
                    )
                    if manifest_exists or any_site_exists:
                        raise FileExistsError(
                            f"Network output directory {raw_root} already contains outputs; "
                            "pass overwrite=True to replace."
                        )
            raw_root.mkdir(parents=True, exist_ok=True)
            root_dir = raw_root

        runs: dict[str, SimulationRun] = {}
        duckdb_paths: dict[str, Path] = {}
        sqlite_paths: dict[str, Path] = {}
        oracle_sqlite_paths: dict[str, Path] = {}
        site_manifests: dict[str, dict[str, Any]] = {}

        try:
            for site_id, sim in sims.items():
                site_dir = root_dir / site_id
                run = sim.generate(
                    site_dir,
                    oracle=oracle,
                    overwrite=overwrite,
                    num_threads=num_threads,
                )
                runs[site_id] = run

                ddb_path: Path | None = None
                if duckdb:
                    ddb_path = site_dir / f"{site_id}.duckdb"
                    con_ddb = run.to_duckdb(
                        ddb_path,
                        materialize=True,
                        init_achilles_tables=init_achilles_tables,
                        overwrite=True,
                    )
                    con_ddb.close()
                    duckdb_paths[site_id] = ddb_path

                sq_path: Path | None = None
                orc_sq_path: Path | None = None
                if sqlite:
                    sq_path = site_dir / f"{site_id}.sqlite"
                    orc_sq_path = site_dir / f"{site_id}_oracle.sqlite" if oracle else None
                    con_sq = run.to_sqlite(
                        sq_path,
                        oracle_path=orc_sq_path,
                        init_achilles_tables=init_achilles_tables,
                        overwrite=True,
                    )
                    con_sq.close()
                    sqlite_paths[site_id] = sq_path
                    if orc_sq_path is not None:
                        oracle_sqlite_paths[site_id] = orc_sq_path

                site_manifests[site_id] = {
                    "site_id": site_id,
                    "spec_sha256": run.fingerprint,
                    "bio_spec_sha256": sim.bio_spec_sha256(),
                    "seed": sim.seed,
                    "person_id_offset": sim.population.person_id_offset,
                    "n_persons": sim.population.n,
                    "row_counts": dict(sorted(run.row_counts.items())),
                    "parquet_dir": str(run.parquet_dir.resolve()),
                    "duckdb_path": None if ddb_path is None else str(ddb_path.resolve()),
                    "sqlite_path": None if sq_path is None else str(sq_path.resolve()),
                    "oracle_sqlite_path": (
                        None if orc_sq_path is None else str(orc_sq_path.resolve())
                    ),
                }

            manifest: dict[str, Any] = {
                "manifest_version": 1,
                "seed": self.seed,
                "population_mode": self.population_mode,
                "cdm_version": self.cdm_version,
                "dgp_version": self.dgp_version,
                "oracle_included": oracle,
                "superpopulation_params": self.superpopulation_params,
                "sites": site_manifests,
            }
            manifest_path = root_dir / "network_manifest.json"
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=False) + "\n",
                encoding="utf-8",
            )
        except Exception:
            for run in runs.values():
                run.close()
            if temp_dir is not None:
                temp_dir.cleanup()
            raise

        return NetworkRun(
            root_dir=root_dir,
            runs=runs,
            manifest=manifest,
            duckdb_paths=duckdb_paths,
            sqlite_paths=sqlite_paths,
            oracle_sqlite_paths=oracle_sqlite_paths,
            _temp_dir=temp_dir,
        )

    def to_config_dict(self) -> dict[str, Any]:
        """Return a validated, JSON/TOML-serializable network configuration dictionary."""
        payload: dict[str, Any] = {
            "schema_version": NETWORK_CONFIG_SCHEMA_VERSION,
            "population_mode": self.population_mode,
            "cdm_version": self.cdm_version,
            "dgp_version": self.dgp_version,
            "seed": self.seed,
            "chunk_size": self.chunk_size,
            "allow_int64_keys": self.allow_int64_keys,
            "vocab": self.vocab.to_spec_dict(),
            "sites": [site.to_config_dict() for site in self.sites],
        }
        if self.superpopulation_params is not None:
            payload["superpopulation_params"] = self.superpopulation_params
        return payload

    def to_config(self, path: str | Path) -> Path:
        """Write this ``NetworkSimulation`` configuration to a ``.json`` or ``.toml`` file."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_config_dict()
        suffix = dst.suffix.lower()
        if suffix == ".json":
            dst.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        elif suffix == ".toml":
            dst.write_text(_dump_network_toml(payload), encoding="utf-8")
        else:
            raise SpecificationError(
                f"Unsupported config file extension {dst.suffix!r}; expected '.json' or '.toml'"
            )
        return dst

    @classmethod
    def from_config(cls, source: str | Path | dict[str, Any]) -> NetworkSimulation:
        """Load and validate a ``NetworkSimulation`` from a ``.json``/``.toml`` file or dict."""
        if isinstance(source, dict):
            data = source
        else:
            src_path = Path(source)
            if not src_path.is_file():
                raise FileNotFoundError(f"Network config file not found: {src_path}")
            suffix = src_path.suffix.lower()
            raw_bytes = src_path.read_bytes()
            if suffix == ".json":
                try:
                    loaded = json.loads(raw_bytes.decode("utf-8"))
                except Exception as exc:
                    raise SpecificationError(
                        f"Invalid JSON network config {src_path}: {exc}"
                    ) from exc
            elif suffix == ".toml":
                try:
                    loaded = tomllib.loads(raw_bytes.decode("utf-8"))
                except Exception as exc:
                    raise SpecificationError(
                        f"Invalid TOML network config {src_path}: {exc}"
                    ) from exc
            else:
                raise SpecificationError(
                    f"Unsupported config file extension {src_path.suffix!r}; "
                    "expected '.json' or '.toml'"
                )
            if not isinstance(loaded, dict):
                raise SpecificationError(f"Network config in {src_path} must be a mapping")
            data = loaded

        if "schema_version" in data:
            sv = data["schema_version"]
            if (
                isinstance(sv, bool)
                or not isinstance(sv, int)
                or sv != NETWORK_CONFIG_SCHEMA_VERSION
            ):
                raise SpecificationError(
                    f"Unsupported network schema_version {sv!r} "
                    f"(expected {NETWORK_CONFIG_SCHEMA_VERSION})"
                )

        raw_sites = data.get("sites")
        if not isinstance(raw_sites, (list, tuple)) or not raw_sites:
            raise SpecificationError("Network config requires a non-empty 'sites' list")
        sites = tuple(NetworkSite.from_config_dict(entry) for entry in raw_sites)

        raw_vocab = data.get("vocab")
        if raw_vocab is None:
            vocab = Vocab.core()
        elif isinstance(raw_vocab, dict):
            vocab = Vocab.from_spec_dict(raw_vocab)
        else:
            raise SpecificationError("Network config 'vocab' must be a mapping")

        raw_superpop = data.get("superpopulation_params")
        if raw_superpop is not None and not isinstance(raw_superpop, dict):
            raise SpecificationError("Network config 'superpopulation_params' must be a mapping")

        return cls(
            sites=sites,
            population_mode=data.get("population_mode", "independent"),
            vocab=vocab,
            cdm_version=data.get("cdm_version", "5.4"),
            dgp_version=data.get("dgp_version", DEFAULT_DGP_VERSION),
            seed=data.get("seed", 42),
            chunk_size=data.get("chunk_size", 8_192),
            allow_int64_keys=_require_bool(
                data.get("allow_int64_keys", False),
                "NetworkSimulation.allow_int64_keys",
            ),
            superpopulation_params=raw_superpop,
        )
