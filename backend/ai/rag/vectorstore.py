"""Modular Vector Store abstraction with ChromaDB default and future pgvector adapter.

Metadata filtering uses exact boolean flag keys for list-valued fields such as
`modalities` (`mod_CT: True`) and `body_parts` (`bp_CHEST: True`) so ChromaDB
performs exact filtering with zero substring ambiguity or cross-organ leakage.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

logger = logging.getLogger("luminarad.rag.vectorstore")


@dataclass
class DocumentChunk:
    """Single indexed knowledge-base chunk with structured provenance metadata."""

    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    """Ranked chunk returned from vector similarity search."""

    chunk: DocumentChunk
    score: float  # higher is better (0.0 to 1.0 approx for cosine similarity)
    distance: float  # lower is better
    vector_store_type: str = "chroma"


class VectorStoreBase(ABC):
    """Abstract vector database contract enabling pluggable backends (ChromaDB / pgvector)."""

    store_type: str

    @abstractmethod
    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[List[float]]) -> int:
        """Idempotently insert or update document chunks and their embeddings."""

    @abstractmethod
    def query(
        self,
        query_embedding: List[float],
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve top_k matching chunks obeying strict metadata filters."""

    @abstractmethod
    def list_ids_by_guideline(self, guideline_id: str) -> List[str]:
        """Return all stored chunk IDs belonging to a guideline."""

    @abstractmethod
    def get_hashes_by_guideline(self, guideline_id: str) -> Dict[str, str]:
        """Return mapping of chunk_id -> content_hash for idempotent ingestion."""

    @abstractmethod
    def delete_ids(self, ids: Sequence[str]) -> int:
        """Delete chunks by exact ID list."""

    @abstractmethod
    def count(self) -> int:
        """Return total number of stored chunks."""


def _build_chroma_where(filters: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Translate high-level filter dict into exact ChromaDB `where` expression."""
    if not filters:
        return None

    clauses: List[Dict[str, Any]] = []
    for key, value in filters.items():
        if value is None or value == "":
            continue
        if key == "modality":
            clauses.append({f"mod_{str(value).upper()}": {"$eq": True}})
        elif key == "body_part":
            clauses.append({f"bp_{str(value).upper()}": {"$eq": True}})
        elif key in ("guideline_id", "version", "source_name", "content_type"):
            clauses.append({key: {"$eq": str(value)}})
        else:
            clauses.append({key: {"$eq": value}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaVectorStore(VectorStoreBase):
    """Persistent embedded ChromaDB vector store (default backend)."""

    store_type = "chroma"

    def __init__(
        self,
        persist_dir: Path | str,
        collection_name: str = "luminarad_medical_kb",
    ) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name

        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[List[float]]) -> int:
        if not chunks:
            return 0
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings lengths must match.")

        self._collection.upsert(
            ids=[c.id for c in chunks],
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
            embeddings=[list(e) for e in embeddings],
        )
        return len(chunks)

    def query(
        self,
        query_embedding: List[float],
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        total = self.count()
        if total == 0:
            return []

        where_clause = _build_chroma_where(filters)
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=min(max(top_k, 1), total),
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        items: List[SearchResult] = []
        for chunk_id, doc_text, meta, dist in zip(ids, docs, metas, dists):
            distance = float(dist)
            # Cosine distance in ChromaDB is 1 - cosine_similarity
            similarity = max(0.0, min(1.0, 1.0 - distance))
            items.append(
                SearchResult(
                    chunk=DocumentChunk(id=chunk_id, text=doc_text, metadata=dict(meta or {})),
                    score=round(similarity, 4),
                    distance=round(distance, 4),
                    vector_store_type=self.store_type,
                )
            )
        return items

    def list_ids_by_guideline(self, guideline_id: str) -> List[str]:
        data = self._collection.get(where={"guideline_id": {"$eq": guideline_id}}, include=[])
        return list(data.get("ids") or [])

    def get_hashes_by_guideline(self, guideline_id: str) -> Dict[str, str]:
        data = self._collection.get(
            where={"guideline_id": {"$eq": guideline_id}},
            include=["metadatas"],
        )
        ids = data.get("ids") or []
        metas = data.get("metadatas") or []
        return {
            cid: str((meta or {}).get("content_hash", ""))
            for cid, meta in zip(ids, metas)
        }

    def delete_ids(self, ids: Sequence[str]) -> int:
        if not ids:
            return 0
        self._collection.delete(ids=list(ids))
        return len(ids)

    def count(self) -> int:
        return int(self._collection.count())


class PgVectorStoreAdapter(VectorStoreBase):
    """Future PostgreSQL + pgvector adapter interface (not enabled in Phase 2).

    Keeps the application decoupled from ChromaDB so production deployments can
    switch via `VECTOR_STORE=pgvector` and `DATABASE_URL=postgresql://...` once
    `psycopg[binary]` and `pgvector` are installed.
    """

    store_type = "pgvector"

    REQUIRED_DDL = """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS medical_kb_chunks (
        id TEXT PRIMARY KEY,
        text TEXT NOT NULL,
        embedding vector(384) NOT NULL,
        guideline_id TEXT NOT NULL,
        version TEXT NOT NULL,
        source_name TEXT NOT NULL,
        source_url TEXT,
        content_type TEXT NOT NULL,
        modalities TEXT[] NOT NULL,
        body_parts TEXT[] NOT NULL,
        metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
        content_hash TEXT NOT NULL
    );
    CREATE INDEX IF NOT EXISTS idx_kb_modalities ON medical_kb_chunks USING GIN (modalities);
    CREATE INDEX IF NOT EXISTS idx_kb_body_parts ON medical_kb_chunks USING GIN (body_parts);
    """

    def __init__(self, database_url: Optional[str] = None, collection_name: str = "medical_kb_chunks") -> None:
        self.database_url = database_url
        self.collection_name = collection_name

    def _not_enabled(self) -> None:
        raise NotImplementedError(
            "PgVectorStoreAdapter is a future production interface. "
            "Install `psycopg[binary]` and `pgvector`, provision PostgreSQL with `DATABASE_URL`, "
            "and implement the SQL operations using PgVectorStoreAdapter.REQUIRED_DDL. "
            "Use VECTOR_STORE=chroma for local embedded operation."
        )

    def upsert(self, chunks: Sequence[DocumentChunk], embeddings: Sequence[List[float]]) -> int:
        self._not_enabled()
        return 0

    def query(
        self,
        query_embedding: List[float],
        *,
        top_k: int = 5,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        self._not_enabled()
        return []

    def list_ids_by_guideline(self, guideline_id: str) -> List[str]:
        self._not_enabled()
        return []

    def get_hashes_by_guideline(self, guideline_id: str) -> Dict[str, str]:
        self._not_enabled()
        return {}

    def delete_ids(self, ids: Sequence[str]) -> int:
        self._not_enabled()
        return 0

    def count(self) -> int:
        self._not_enabled()
        return 0


def build_vector_store(
    *,
    store_type: str = "chroma",
    persist_dir: Path | str = "./backend/chroma_db",
    collection_name: str = "luminarad_medical_kb",
    database_url: Optional[str] = None,
) -> VectorStoreBase:
    """Factory returning the configured VectorStoreBase implementation."""
    normalized = (store_type or "chroma").strip().lower()
    if normalized == "chroma":
        return ChromaVectorStore(persist_dir=persist_dir, collection_name=collection_name)
    if normalized == "pgvector":
        return PgVectorStoreAdapter(database_url=database_url, collection_name=collection_name)
    raise ValueError(f"Unsupported vector store '{store_type}'. Expected 'chroma' or 'pgvector'.")
