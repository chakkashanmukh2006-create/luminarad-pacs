"""Environment-based configuration for LuminaRad PACS.

Reads settings from environment variables and an optional project-root `.env` file.
All API keys and sensitive values are kept out of logs and public health summaries.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal, List

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed application settings loaded from `.env` and process environment."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Server & Networking
    host: str = Field(default="127.0.0.1")
    port: int = Field(default=8008, ge=1, le=65535)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_format: Literal["text", "json"] = "text"
    allowed_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173"
    )

    # LLM Provider Settings
    llm_mode: Literal["auto", "gemini", "offline"] = "auto"
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str = Field(default="gemini-2.5-flash")
    llm_timeout_seconds: int = Field(default=20, ge=1, le=120)

    # RAG & Vector Store Settings
    vector_store: Literal["chroma", "pgvector"] = "chroma"
    chroma_persist_dir: str = Field(default="./backend/chroma_db")
    embedding_provider: Literal["huggingface", "tfidf", "gemini"] = "huggingface"
    hf_embedding_model: str = Field(default="BAAI/bge-small-en-v1.5")
    database_url: SecretStr | None = Field(default=None)

    # Optional Hugging Face Extras (lazy-loaded, disabled by default)
    enable_hf_ner: bool = False
    hf_ner_model: str = Field(default="d4data/biomedical-ner-all")
    enable_hf_vision: bool = False

    # Local Persistence
    sqlite_db_path: str = Field(default="./backend/data/luminarad.db")

    # Clinician Authentication Registry (fail-closed: sensitive approvals disabled if empty)
    # Semicolon-separated: "tok1:Dr. Name, MD:attending;tok2:Dr. Other, MD:resident" (or JSON list)
    clinician_auth_tokens: SecretStr | None = Field(default=None)

    @property
    def allowed_origins_list(self) -> List[str]:
        """Return explicit, trimmed CORS origins without trailing slashes."""
        origins: List[str] = []
        for raw in self.allowed_origins.split(","):
            origin = raw.strip().rstrip("/")
            if origin and origin != "*":
                origins.append(origin)
        # Safe localhost fallback if env was misconfigured to empty or '*'
        if not origins:
            return ["http://localhost:5173", "http://127.0.0.1:5173"]
        return origins

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.get_secret_value().strip())

    @property
    def effective_llm_mode(self) -> Literal["gemini", "offline"]:
        """Resolve runtime LLM mode without exposing secret values."""
        if self.llm_mode == "offline":
            return "offline"
        if self.llm_mode in ("auto", "gemini") and self.has_gemini_key:
            return "gemini"
        return "offline"

    def resolve_path(self, raw_path: str) -> Path:
        p = Path(raw_path)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def resolved_sqlite_path(self) -> Path:
        return self.resolve_path(self.sqlite_db_path)

    @property
    def resolved_chroma_dir(self) -> Path:
        return self.resolve_path(self.chroma_persist_dir)

    def public_summary(self) -> dict:
        """Non-sensitive configuration summary safe for `/api/health`."""
        return {
            "port": self.port,
            "llmModeConfigured": self.llm_mode,
            "effectiveLlmMode": self.effective_llm_mode,
            "geminiKeyConfigured": self.has_gemini_key,
            "geminiModel": self.gemini_model,
            "vectorStore": self.vector_store,
            "embeddingProvider": self.embedding_provider,
            "hfEmbeddingModel": self.hf_embedding_model,
            "hfNerEnabled": self.enable_hf_ner,
            "hfVisionEnabled": self.enable_hf_vision,
            "clinicianAuthConfigured": bool(
                self.clinician_auth_tokens and self.clinician_auth_tokens.get_secret_value().strip()
            ),
            "corsOrigins": self.allowed_origins_list,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
