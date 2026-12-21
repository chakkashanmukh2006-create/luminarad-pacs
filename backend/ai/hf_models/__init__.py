"""Optional lazy-loaded Hugging Face model adapters (disabled by default)."""

from .adapter import (
    BiomedicalEntitySummary,
    BiomedicalNERAdapter,
    extract_entities_deterministic,
)

__all__ = [
    "BiomedicalEntitySummary",
    "BiomedicalNERAdapter",
    "extract_entities_deterministic",
]
