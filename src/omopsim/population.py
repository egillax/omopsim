"""Declarative population specification for omopsim."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from omopsim._errors import SpecificationError

AgeDistribution = Literal[
    "general_adult", "us_adult", "us_commercial", "eu_gp", "elderly_medicare", "all_ages"
]
_VALID_AGE_DISTS: frozenset[str] = frozenset(
    {"general_adult", "us_adult", "us_commercial", "eu_gp", "elderly_medicare", "all_ages"}
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_MAX_POPULATION_N = 100_000_000
_MAX_INT64 = (1 << 63) - 1


def _parse_strict_iso_date(raw: str) -> date:
    if not isinstance(raw, str) or not _ISO_DATE_RE.match(raw):
        raise SpecificationError(f"Expected strict YYYY-MM-DD date string, got {raw!r}")
    try:
        parsed = date.fromisoformat(raw)
    except ValueError as exc:
        raise SpecificationError(f"Invalid calendar date {raw!r}: {exc}") from exc
    if not (1900 <= parsed.year <= 2100):
        raise SpecificationError(
            f"Calendar date year must be in 1900..=2100, got {parsed.isoformat()}"
        )
    return parsed


@dataclass(frozen=True, slots=True)
class Population:
    """Target synthetic population demographics and study calendar window.

    Attributes:
        n: Number of distinct persons to simulate (``person_id`` in ``offset+1..=offset+n``).
        calendar: Inclusive ``(start_date, end_date)`` ISO-8601 strings ``YYYY-MM-DD``.
        age_dist: Named baseline age pyramid.
        female_fraction: Marginal female proportion (OMOP ``8532`` vs ``8507``).
        deprivation_std: Standard deviation of latent socioeconomic deprivation ``S_i``.
        age_shift_years: Optional site-level mean age shift in years (for case-mix shift).
        latent_shift: Optional 5-element shift added to the Layer-1 5-factor Gaussian copula
            means (cardiometabolic, renal-vascular, neuro-psych, respiratory, gi-onco-frailty).
        person_id_offset: Optional non-negative writer-only additive offset on emitted
            ``person_id`` values (RNG stays keyed on local ``1..=n`` for prefix stability).
    """

    n: int = 10_000
    calendar: tuple[str, str] = ("2016-01-01", "2024-12-31")
    age_dist: AgeDistribution = "general_adult"
    female_fraction: float = 0.51
    deprivation_std: float = 1.0
    age_shift_years: float = 0.0
    latent_shift: tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)
    person_id_offset: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.n, bool)
            or not isinstance(self.n, int)
            or self.n < 1
            or self.n > _MAX_POPULATION_N
        ):
            raise SpecificationError(
                f"Population.n must be an integer in 1..={_MAX_POPULATION_N}, got {self.n!r}"
            )
        if len(self.calendar) != 2:
            raise SpecificationError("Population.calendar must be a (start, end) pair")
        start = _parse_strict_iso_date(self.calendar[0])
        end = _parse_strict_iso_date(self.calendar[1])
        if start >= end:
            raise SpecificationError(
                f"Population.calendar start ({start}) must precede end ({end})"
            )
        if self.age_dist not in _VALID_AGE_DISTS:
            raise SpecificationError(
                f"Unknown age_dist {self.age_dist!r}; expected one of {sorted(_VALID_AGE_DISTS)}"
            )
        if not math.isfinite(self.female_fraction) or not 0.0 <= self.female_fraction <= 1.0:
            raise SpecificationError(
                f"Population.female_fraction must be finite and in [0, 1], "
                f"got {self.female_fraction}"
            )
        if not math.isfinite(self.deprivation_std) or not 0.0 <= self.deprivation_std <= 10.0:
            raise SpecificationError(
                f"Population.deprivation_std must be finite and in [0, 10], "
                f"got {self.deprivation_std}"
            )
        if not math.isfinite(self.age_shift_years) or not -50.0 <= self.age_shift_years <= 50.0:
            raise SpecificationError(
                f"Population.age_shift_years must be finite and in [-50, 50], "
                f"got {self.age_shift_years}"
            )
        if len(self.latent_shift) != 5:
            raise SpecificationError(
                f"Population.latent_shift must have length 5, got {len(self.latent_shift)}"
            )
        for idx, val in enumerate(self.latent_shift):
            if not math.isfinite(val) or not -5.0 <= val <= 5.0:
                raise SpecificationError(
                    f"Population.latent_shift[{idx}] must be finite and in [-5, 5], got {val}"
                )
        if (
            isinstance(self.person_id_offset, bool)
            or not isinstance(self.person_id_offset, int)
            or self.person_id_offset < 0
        ):
            raise SpecificationError(
                f"Population.person_id_offset must be a non-negative integer, "
                f"got {self.person_id_offset!r}"
            )
        if self.person_id_offset + self.n > _MAX_INT64:
            raise SpecificationError(
                f"Population.person_id_offset ({self.person_id_offset}) + n ({self.n}) "
                f"exceeds int64 limit ({_MAX_INT64})"
            )

    @classmethod
    def from_spec_dict(cls, data: dict[str, Any]) -> Population:
        """Reconstruct a validated ``Population`` from a spec or config dictionary."""
        if not isinstance(data, dict):
            raise SpecificationError(f"population must be a mapping, got {type(data).__name__}")
        if "calendar" in data:
            raw_cal = data["calendar"]
            if not isinstance(raw_cal, (list, tuple)) or len(raw_cal) != 2:
                raise SpecificationError("population.calendar must be a 2-element [start, end]")
            cal = (str(raw_cal[0]), str(raw_cal[1]))
        else:
            cal = (
                str(data.get("calendar_start", "2016-01-01")),
                str(data.get("calendar_end", "2024-12-31")),
            )
        raw_ls = data.get("latent_shift", (0.0, 0.0, 0.0, 0.0, 0.0))
        if not isinstance(raw_ls, (list, tuple)) or len(raw_ls) != 5:
            raise SpecificationError("population.latent_shift must be a 5-element sequence")
        for idx, val in enumerate(raw_ls):
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise SpecificationError(
                    f"population.latent_shift[{idx}] must be a number, got {val!r}"
                )
        latent_shift = (
            float(raw_ls[0]),
            float(raw_ls[1]),
            float(raw_ls[2]),
            float(raw_ls[3]),
            float(raw_ls[4]),
        )
        for lbl in ("female_fraction", "deprivation_std", "age_shift_years"):
            if lbl in data and (
                isinstance(data[lbl], bool) or not isinstance(data[lbl], (int, float))
            ):
                raise SpecificationError(f"population.{lbl} must be a number, got {data[lbl]!r}")
        return cls(
            n=data.get("n", 10_000),
            calendar=cal,
            age_dist=data.get("age_dist", "general_adult"),
            female_fraction=float(data.get("female_fraction", 0.51)),
            deprivation_std=float(data.get("deprivation_std", 1.0)),
            age_shift_years=float(data.get("age_shift_years", 0.0)),
            latent_shift=latent_shift,
            person_id_offset=data.get("person_id_offset", 0),
        )

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``PopulationSpec`` dictionary."""
        return {
            "n": self.n,
            "calendar_start": self.calendar[0],
            "calendar_end": self.calendar[1],
            "age_dist": self.age_dist,
            "female_fraction": float(self.female_fraction),
            "deprivation_std": float(self.deprivation_std),
            "age_shift_years": float(self.age_shift_years),
            "latent_shift": [float(v) for v in self.latent_shift],
            "person_id_offset": self.person_id_offset,
        }
