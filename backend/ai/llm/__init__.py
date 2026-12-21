"""Impression generation, Report Assistant, and RAG Q&A LLM package."""

from .offline_engine import DraftImpressionResponse, OfflineHybridImpressionEngine
from .prompts import (
    PROMPT_VERSIONS,
    get_impression_prompt,
    get_rag_qa_prompt,
    get_report_assistant_prompt,
)
from .provider import (
    AssistantRefinementResponse,
    LLMProviderRouter,
    RagAnswerResponse,
    StructuredImpressionOutput,
)

__all__ = [
    "AssistantRefinementResponse",
    "DraftImpressionResponse",
    "LLMProviderRouter",
    "OfflineHybridImpressionEngine",
    "PROMPT_VERSIONS",
    "RagAnswerResponse",
    "StructuredImpressionOutput",
    "get_impression_prompt",
    "get_rag_qa_prompt",
    "get_report_assistant_prompt",
]
