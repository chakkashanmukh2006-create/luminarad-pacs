"""Lazy-loaded optional Hugging Face biomedical NER adapter.

Design principles:
- Disabled by default (`ENABLE_HF_NER=false`) so startup stays fast and memory-safe.
- Lazy-loads model weights ONLY on first invocation when explicitly enabled.
- Supplementary only: enriches entity extraction for anatomy, laterality,
  measurements, and clinical terminology — NEVER overrides explicit study
  metadata or supplied findings.
- Always gracefully falls back to deterministic regex/lexicon extraction.
"""

from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from backend.ai.guardrails.anatomy_lock import detect_mentioned_organs

logger = logging.getLogger("luminarad.hf_models.ner")


@dataclass
class BiomedicalEntitySummary:
    """Supplementary extracted entities (never authoritative over DICOM/study metadata)."""

    source: str  # "deterministic_lexicon" | "hf_biomedical_ner+lexicon"
    model_name: Optional[str]
    anatomy_mentions: Dict[str, List[str]] = field(default_factory=dict)
    laterality_mentions: List[str] = field(default_factory=list)
    measurement_mentions: List[str] = field(default_factory=list)
    clinical_terms: List[str] = field(default_factory=list)
    fallback_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_CLINICAL_TERMS_REGEX = re.compile(
    r"\b(nodule|mass|lesion|consolidation|effusion|pneumothorax|cardiomegaly|"
    r"fracture|osteophyte|osteoarthritis|sclerosis|herniation|protrusion|"
    r"extrusion|sequestration|stenosis|midline shift|glioblastoma|glioma|"
    r"edema|hemorrhage|infarct|ulcer|cirrhosis|washout|aphe|lymphadenopathy)\b",
    re.IGNORECASE,
)


def extract_entities_deterministic(text: str) -> BiomedicalEntitySummary:
    """Deterministic lexicon + regex entity extraction (always available offline)."""
    low = (text or "").lower()
    anatomy = detect_mentioned_organs(text)
    laterality = sorted(set(re.findall(r"\b(left|right|bilateral(?:ly)?)\b", low)))
    measurements = [
        f"{m.group(1)} {m.group(2)}"
        for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(mm|cm|hu|degrees|deg)\b", low)
    ]
    clinical = sorted({m.group(1).lower() for m in _CLINICAL_TERMS_REGEX.finditer(low)})
    return BiomedicalEntitySummary(
        source="deterministic_lexicon",
        model_name=None,
        anatomy_mentions=anatomy,
        laterality_mentions=laterality,
        measurement_mentions=measurements,
        clinical_terms=clinical,
    )


class BiomedicalNERAdapter:
    """Optional lazy-loaded Hugging Face NER wrapper with deterministic fallback."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        model_name: str = "d4data/biomedical-ner-all",
        pipeline_factory: Optional[Any] = None,
    ) -> None:
        self.enabled = bool(enabled)
        self.model_name = model_name
        self._pipeline_factory = pipeline_factory
        self._pipeline: Optional[Any] = None
        self._load_attempted = False
        self._load_error: Optional[str] = None

    def _ensure_loaded(self) -> Optional[Any]:
        if not self.enabled:
            return None
        if self._load_attempted:
            return self._pipeline

        self._load_attempted = True
        try:
            if self._pipeline_factory is not None:
                self._pipeline = self._pipeline_factory(self.model_name)
            else:
                from transformers import pipeline

                logger.info("Lazy-loading optional Hugging Face NER model: %s", self.model_name)
                self._pipeline = pipeline(
                    "token-classification",
                    model=self.model_name,
                    aggregation_strategy="simple",
                )
            return self._pipeline
        except Exception as exc:
            self._load_error = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Optional HF NER model '%s' unavailable (%s); falling back to deterministic lexicon.",
                self.model_name,
                self._load_error,
            )
            self._pipeline = None
            return None

    def extract(self, text: str) -> BiomedicalEntitySummary:
        """Extract supplementary clinical entities; never overrides explicit metadata."""
        base = extract_entities_deterministic(text)
        if not self.enabled:
            return base

        ner_pipe = self._ensure_loaded()
        if ner_pipe is None:
            base.fallback_reason = self._load_error or "HF NER model unavailable."
            return base

        try:
            preds = ner_pipe(text) or []
            hf_terms: List[str] = []
            hf_anatomy: List[str] = []
            for ent in preds:
                label = str(ent.get("entity_group", ent.get("entity", ""))).upper()
                word = str(ent.get("word", "")).strip()
                if not word or len(word) < 2:
                    continue
                if any(k in label for k in ("BIOLOGICAL_STRUCTURE", "ANATOMY")):
                    hf_anatomy.append(word.lower())
                elif any(k in label for k in ("SIGN_SYMPTOM", "DISEASE_DISORDER", "DIAGNOSTIC_PROCEDURE", "DISTANCE", "AREA")):
                    hf_terms.append(word.lower())

            merged_terms = sorted(set(base.clinical_terms) | set(hf_terms))
            merged_anatomy = {k: list(v) for k, v in base.anatomy_mentions.items()}
            if hf_anatomy:
                merged_anatomy.setdefault("HF_SUPPLEMENTARY", [])
                merged_anatomy["HF_SUPPLEMENTARY"] = sorted(
                    set(merged_anatomy["HF_SUPPLEMENTARY"]) | set(hf_anatomy)
                )

            return BiomedicalEntitySummary(
                source="hf_biomedical_ner+lexicon",
                model_name=self.model_name,
                anatomy_mentions=merged_anatomy,
                laterality_mentions=base.laterality_mentions,
                measurement_mentions=base.measurement_mentions,
                clinical_terms=merged_terms,
            )
        except Exception as exc:
            logger.warning("HF NER inference failed (%s); returning deterministic lexicon output.", exc)
            base.fallback_reason = f"{type(exc).__name__}: {exc}"
            return base
