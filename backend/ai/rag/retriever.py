"""Metadata-filtered Medical RAG Retriever preventing cross-organ leakage.

All queries run locally against the configured VectorStoreBase (default: ChromaDB).
No patient data is transmitted to external services.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from .embeddings import EmbeddingProviderBase
from .vectorstore import SearchResult, VectorStoreBase

# Empirically calibrated cosine-similarity floors per embedding provider
# (measured against the 8-doc LuminaRad KB: BGE in-domain 0.747-0.879 vs off-organ <=0.617;
#  TF-IDF in-domain 0.278-0.529 vs off-organ <=0.032).
DEFAULT_MIN_SCORE_BY_PROVIDER: Dict[str, float] = {
    "huggingface": 0.66,
    "tfidf_fallback": 0.15,
}


def get_calibrated_min_score(provider_name: str) -> float:
    """Return the calibrated similarity floor for the given embedding provider."""
    return DEFAULT_MIN_SCORE_BY_PROVIDER.get(provider_name, 0.0)


@dataclass
class RetrievalCitation:
    """Structured citation returned to downstream drafting / UI / QA layers."""

    chunk_id: str
    guideline_id: str
    title: str
    version: str
    publication_date: str
    source_name: str
    source_url: str
    content_type: str
    review_status: str
    modalities: List[str]
    body_parts: List[str]
    score: float
    vector_store_type: str
    embedding_provider: str
    snippet: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _to_citation(result: SearchResult, embedding_provider: str) -> RetrievalCitation:
    meta = result.chunk.metadata
    modalities = [m for m in str(meta.get("modalities_csv", "")).split(",") if m]
    body_parts = [b for b in str(meta.get("body_parts_csv", "")).split(",") if b]
    return RetrievalCitation(
        chunk_id=result.chunk.id,
        guideline_id=str(meta.get("guideline_id", "")),
        title=str(meta.get("title", "")),
        version=str(meta.get("version", "")),
        publication_date=str(meta.get("publication_date", "")),
        source_name=str(meta.get("source_name", "")),
        source_url=str(meta.get("source_url", "")),
        content_type=str(meta.get("content_type", "")),
        review_status=str(meta.get("review_status", "")),
        modalities=modalities,
        body_parts=body_parts,
        score=result.score,
        vector_store_type=result.vector_store_type,
        embedding_provider=embedding_provider,
        snippet=result.chunk.text,
    )


class MedicalRAGRetriever:
    """High-precision retriever enforcing modality and anatomy metadata isolation."""

    def __init__(self, vector_store: VectorStoreBase, embedder: EmbeddingProviderBase) -> None:
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 4,
        modality: Optional[str] = None,
        body_part: Optional[str] = None,
        guideline_id: Optional[str] = None,
        version: Optional[str] = None,
        source_name: Optional[str] = None,
        content_type: Optional[str] = None,
        include_safety_standards: bool = False,
        min_score: Optional[float] = None,
    ) -> List[RetrievalCitation]:
        """Retrieve relevant reference chunks strictly scoped to the given filters."""
        if not query or not query.strip():
            return []

        effective_min_score = (
            get_calibrated_min_score(self.embedder.provider_name)
            if min_score is None
            else float(min_score)
        )

        filters: Dict[str, Any] = {}
        if modality:
            filters["modality"] = modality.upper().strip()
        if body_part:
            filters["body_part"] = body_part.upper().strip()
        if guideline_id:
            filters["guideline_id"] = guideline_id.strip()
        if version:
            filters["version"] = version.strip()
        if source_name:
            filters["source_name"] = source_name.strip()
        if content_type:
            filters["content_type"] = content_type.strip()

        q_vec = self.embedder.embed_query(query.strip())
        results = self.vector_store.query(
            q_vec,
            top_k=max(top_k * 2 if not include_safety_standards else top_k, top_k),
            filters=filters or None,
        )

        citations: List[RetrievalCitation] = []
        for res in results:
            if res.score < effective_min_score:
                continue
            gid = str(res.chunk.metadata.get("guideline_id", ""))
            # When scoped to a specific body_part, exclude the cross-organ safety doc
            # unless the caller explicitly requests it (or queries acr_reporting_safety directly).
            if (
                body_part
                and not include_safety_standards
                and guideline_id != "acr_reporting_safety"
                and gid == "acr_reporting_safety"
            ):
                continue
            citations.append(_to_citation(res, self.embedder.provider_name))
            if len(citations) >= top_k:
                break

        return citations
