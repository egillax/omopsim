"""3-tier OMOP vocabulary descriptors and compilers (core / Athena / Eunomia)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from omopsim._errors import SpecificationError, VocabularyError
from omopsim.vocab._athena import CompiledAthenaSummary, compile_athena

__all__ = ["CompiledAthenaSummary", "Vocab", "VocabTier", "compile_athena", "core_vocab_dir"]

VocabTier = Literal["core", "athena", "eunomia"]

_CORE_VOCAB_DIR: Path = Path(__file__).resolve().parent / "_core"


def core_vocab_dir() -> Path:
    """Return the path to the bundled Tier-0 clean-room OMOP vocabulary directory."""
    if not (_CORE_VOCAB_DIR / "concept.parquet").is_file():
        raise VocabularyError(
            f"Bundled Tier-0 vocabulary missing at {_CORE_VOCAB_DIR}. "
            "Run `python -m omopsim.vocab._core_data` to rebuild it."
        )
    return _CORE_VOCAB_DIR


@dataclass(frozen=True, slots=True)
class Vocab:
    """Vocabulary source descriptor for an ``omopsim`` simulation.

    Attributes:
        tier: Vocabulary tier (``"core"``, ``"athena"``, or ``"eunomia"``).
        path: Local directory or archive path for ``"athena"`` / ``"eunomia"`` tiers.
    """

    tier: VocabTier = "core"
    path: Path | None = None

    def __post_init__(self) -> None:
        if self.tier == "core":
            if self.path is not None:
                raise SpecificationError("Vocab(tier='core') does not take a custom path")
        elif self.tier in ("athena", "eunomia"):
            if self.path is None or not str(self.path).strip():
                raise SpecificationError(f"Vocab(tier={self.tier!r}) requires a path")
        else:
            raise SpecificationError(
                f"Unknown Vocab tier {self.tier!r}; expected 'core', 'athena', or 'eunomia'"
            )

    @classmethod
    def core(cls) -> Vocab:
        """Use the built-in zero-download clean-room OMOP standard vocabulary."""
        return cls(tier="core", path=None)

    @classmethod
    def athena(cls, path: str | Path) -> Vocab:
        """Use a user-compiled local Athena Parquet vocabulary cache."""
        if isinstance(path, str) and not path.strip():
            raise SpecificationError("Vocab.athena() requires a non-empty path")
        return cls(tier="athena", path=Path(path))

    @classmethod
    def eunomia(cls, path: str | Path) -> Vocab:
        """Use a local ``EUNOMIA_DATA_FOLDER`` directory (compatibility mode)."""
        if isinstance(path, str) and not path.strip():
            raise SpecificationError("Vocab.eunomia() requires a non-empty path")
        return cls(tier="eunomia", path=Path(path))

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``VocabSpec`` dictionary."""
        return {
            "tier": self.tier,
            "path": None if self.path is None else str(self.path),
        }
