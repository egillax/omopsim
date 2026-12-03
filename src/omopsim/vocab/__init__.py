"""Two-tier OMOP vocabulary descriptors and compilers (bundled core / compiled Athena)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from omopsim import _rust
from omopsim._errors import SpecificationError, VocabularyError
from omopsim.vocab._athena import (
    BACKGROUND_CLOUD_FILENAME,
    DRUG_LEAF_INDEX_FILENAME,
    LEAF_INDEX_FILENAME,
    NC_INDEX_FILENAME,
    PATHWAY_ANCHOR_CONDITIONS,
    PATHWAY_DRUG_INGREDIENTS,
    CompiledAthenaSummary,
    compile_athena,
    export_athena_compile_sql,
)

__all__ = [
    "BACKGROUND_CLOUD_FILENAME",
    "DRUG_LEAF_INDEX_FILENAME",
    "LEAF_INDEX_FILENAME",
    "NC_INDEX_FILENAME",
    "PATHWAY_ANCHOR_CONDITIONS",
    "PATHWAY_DRUG_INGREDIENTS",
    "CompiledAthenaSummary",
    "Vocab",
    "VocabTier",
    "compile_athena",
    "core_vocab_dir",
    "export_athena_compile_sql",
]

VocabTier = Literal["core", "athena"]

_CORE_VOCAB_DIR: Path = Path(__file__).resolve().parent / "_core"
# Previously shipped Tier-0 core vocabulary digests accepted when loading legacy study.json configs
LEGACY_CORE_VOCAB_SHA256S: frozenset[str] = frozenset(
    {
        "5c730930c584c55bbabc1b6e27e8df60734fe346e1c91544e6aad029fb9cbc94",
    }
)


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
        tier: Vocabulary tier (``"core"`` or ``"athena"``).
        path: Local compiled Parquet cache directory for ``"athena"``.
    """

    tier: VocabTier = "core"
    path: Path | None = None

    def __post_init__(self) -> None:
        if self.tier == "core":
            if self.path is not None:
                raise SpecificationError("Vocab(tier='core') does not take a custom path")
        elif self.tier == "athena":
            if self.path is None or not str(self.path).strip():
                raise SpecificationError("Vocab(tier='athena') requires a path")
        else:
            raise SpecificationError(
                f"Unknown Vocab tier {self.tier!r}; expected 'core' or 'athena'"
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
    def from_spec_dict(cls, data: dict[str, Any]) -> Vocab:
        """Reconstruct a validated ``Vocab`` from a spec or config dictionary."""
        if not isinstance(data, dict):
            raise SpecificationError(f"vocab must be a mapping, got {type(data).__name__}")
        raw_tier = data.get("tier", "core")
        if not isinstance(raw_tier, str):
            raise SpecificationError(
                f"Unknown Vocab tier {raw_tier!r}; expected 'core' or 'athena'"
            )
        if raw_tier == "core":
            if data.get("path") is not None:
                raise SpecificationError("vocab.tier='core' does not accept a non-null 'path'")
            vocab = cls.core()
        elif raw_tier == "athena":
            raw_path = data.get("path")
            if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
                raise SpecificationError("vocab.tier='athena' requires a non-empty 'path'")
            vocab = cls.athena(raw_path)
        else:
            raise SpecificationError(
                f"Unknown Vocab tier {raw_tier!r}; expected 'core' or 'athena'"
            )

        raw_sha = data.get("content_sha256")
        if raw_sha is not None:
            if not isinstance(raw_sha, str) or not raw_sha.strip():
                raise SpecificationError(
                    f"vocab.content_sha256 must be a non-empty string, got {raw_sha!r}"
                )
            try:
                actual = vocab.content_sha256()
            except Exception as exc:
                raise VocabularyError(
                    f"Failed to compute vocab.content_sha256 for {vocab.tier!r}: {exc}"
                ) from exc
            if actual is None:
                raise VocabularyError(
                    f"Cannot verify vocab.content_sha256={raw_sha!r}: vocabulary directory "
                    f"missing or unreadable at {vocab.path!r}"
                )
            if raw_sha != actual and not (
                vocab.tier == "core" and raw_sha in LEGACY_CORE_VOCAB_SHA256S
            ):
                raise VocabularyError(
                    f"vocab.content_sha256 mismatch: expected {raw_sha!r}, got {actual!r}"
                )
        return vocab

    def content_sha256(self) -> str | None:
        """Return a content-based SHA-256 digest of this vocabulary's Parquet indices."""
        if self.tier == "core":
            return _rust.core_vocab_sha256()
        if self.path is None or not self.path.is_dir():
            return None
        try:
            return _rust.athena_vocab_sha256(str(self.path))
        except ValueError:
            return None

    def to_spec_dict(self) -> dict[str, Any]:
        """Convert to the canonical Rust ``VocabSpec`` dictionary."""
        return {
            "tier": self.tier,
            "path": None if self.path is None else str(self.path),
            "content_sha256": self.content_sha256(),
        }
