"""Medical Knowledge Base & RAG pipeline package."""

from .embeddings import (
    EmbeddingProviderBase,
    HuggingFaceEmbeddingProvider,
    TfidfFallbackEmbeddingProvider,
    build_embedding_provider,
)
from .vectorstore import (
    ChromaVectorStore,
    DocumentChunk,
    PgVectorStoreAdapter,
    SearchResult,
    VectorStoreBase,
    build_vector_store,
)
from .ingest import IngestionSummary, KnowledgeBaseIngestor, parse_markdown_with_frontmatter
from .retriever import (
    DEFAULT_MIN_SCORE_BY_PROVIDER,
    MedicalRAGRetriever,
    RetrievalCitation,
    get_calibrated_min_score,
)

__all__ = [
    "DEFAULT_MIN_SCORE_BY_PROVIDER",
    "get_calibrated_min_score",
    "EmbeddingProviderBase",
    "HuggingFaceEmbeddingProvider",
    "TfidfFallbackEmbeddingProvider",
    "build_embedding_provider",
    "DocumentChunk",
    "SearchResult",
    "VectorStoreBase",
    "ChromaVectorStore",
    "PgVectorStoreAdapter",
    "build_vector_store",
    "IngestionSummary",
    "KnowledgeBaseIngestor",
    "parse_markdown_with_frontmatter",
    "MedicalRAGRetriever",
    "RetrievalCitation",
]
