"""Declarative population specification for omopsim."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from omopsim._errors import SpecificationError

AgeDistribution = Literal["general_adult", "us_adult", "eu_gp", "elderly_medicare", "all_ages"]
_VALID_AGE_DISTS: frozenset[str] = frozenset(
    {"general_adult", "us_adult", "eu_gp", "elderly_medicare", "all_ages"}
)


@dataclass(frozen=True, slots=True)
class Population:
    """Target synthetic population demographics and study calendar window.

    Attributes:
        n: Number of distinct persons to simulate (``person_id`` in ``1..=n``).
        calendar: Inclusive ``(start_date, end_date)`` ISO-8601 strings ``YYYY-MM-DD``.
        age_dist: Named baseline age pyramid.
        female_fraction: Marginal female proportion (OMOP ``8532`` vs ``8507``).
        deprivation_std: Standard deviation of latent socioeconomic deprivation ``S_i``.
        age_shift_years: Optional site-level mean age shift in years (for case-mix shift).
    """

    n: int = 10_000
    calendar: tuple[str, str] = ("2016-01-01", "2024-12-31")
    age_dist: AgeDistribution = "general_adult"
    female_fraction: float = 0.51
    deprivation_std: float = 1.0
    age_shift_years: float = 0.0

    def __post_init__(self) -> None:
        if self.n < 1:
            raise SpecificationError(f"Population.n must be >= 1, got {self.n}")
        if len(self.calendar) != 2:
            raise SpecificationError("Population.calendar must be a (start, end) pair")
        try:
            start = date.fromisoformat(self.calendar[0])
            end = date.fromisoformat(self.calendar[1])
        except ValueError as exc:
            raise SpecificationError(
                f"Population.calendar must use ISO YYYY-MM-DD dates, got {self.calendar!r}"
            ) from exc
        if start >= end:
            raise SpecificationError(
                f"Population.calendar start ({start}) must precede end ({end})"
            )
        if self.age_dist not in _VALID_AGE_DISTS:
            raise SpecificationError(
                f"Unknown age_dist {self.age_dist!r}; expected one of {sorted(_VALID_AGE_DISTS)}"
            )
        if not 0.0 <= self.female_fraction <= 1.0:
            raise SpecificationError(
                f"Population.female_fraction must be in [0, 1], got {self.female_fraction}"
            )
        if self.deprivation_std < 0.0:
            raise SpecificationError(
                f"Population.deprivation_std must be >= 0, got {self.deprivation_std}"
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
        }
