"""Centralized, validated application configuration and structured logging."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv()


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Typed runtime settings loaded from environment variables."""

    # LLM / VLM Settings
    llm_provider: Literal["gemini", "openai_compatible", "local_hf"] = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()  # type: ignore[arg-type]
    )
    llm_model: str = Field(
        default_factory=lambda: os.getenv("LLM_MODEL", "gemini-2.5-flash")
    )
    vision_model: str = Field(
        default_factory=lambda: os.getenv("VISION_MODEL", "gemini-2.5-flash")
    )
    google_api_key: str = Field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")
    )
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_base_url: str = Field(
        default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    )
    llm_temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2")),
        ge=0.0,
        le=2.0,
    )
    llm_max_output_tokens: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024")),
        ge=128,
        le=8192,
    )
    llm_max_retries: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3")),
        ge=1,
        le=8,
    )

    # Retrieval & Knowledge Base Settings
    embedding_model: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    reranker_model: str = Field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    chunk_size: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_SIZE", "500")),
        ge=100,
        le=4000,
    )
    chunk_overlap: int = Field(
        default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "50")),
        ge=0,
        le=500,
    )
    top_k_retrieval: int = Field(
        default_factory=lambda: int(os.getenv("TOP_K_RETRIEVAL", "6")),
        ge=1,
        le=30,
    )
    top_k_rerank: int = Field(
        default_factory=lambda: int(os.getenv("TOP_K_RERANK", "4")),
        ge=1,
        le=15,
    )
    graph_max_chunks: int = Field(
        default_factory=lambda: int(os.getenv("GRAPH_MAX_CHUNKS", "15")),
        ge=1,
        le=100,
    )
    graph_max_hops: int = Field(
        default_factory=lambda: int(os.getenv("GRAPH_MAX_HOPS", "2")),
        ge=1,
        le=3,
    )

    # NLI Verification & Reflection Settings
    nli_model: str = Field(
        default_factory=lambda: os.getenv("NLI_MODEL", "microsoft/deberta-base-mnli")
    )
    enable_nli_model: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_NLI_MODEL", True)
    )
    confidence_threshold: float = Field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.65")),
        ge=0.0,
        le=1.0,
    )
    max_reflection_retries: int = Field(
        default_factory=lambda: int(os.getenv("MAX_RETRIES", "2")),
        ge=1,
        le=5,
    )

    # Web Grounding & Sandbox Settings
    enable_web_search: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_WEB_SEARCH", False)
    )
    web_cache_ttl_seconds: int = Field(
        default_factory=lambda: int(os.getenv("WEB_CACHE_TTL_SECONDS", "86400")),
        ge=60,
    )
    enable_docker_sandbox: bool = Field(
        default_factory=lambda: _env_bool("ENABLE_DOCKER_SANDBOX", False)
    )

    # Storage & Logging Paths
    history_dir: Path = Field(
        default_factory=lambda: Path(os.getenv("HISTORY_DIR", "history"))
    )
    cache_db_path: Path = Field(
        default_factory=lambda: Path(os.getenv("CACHE_DB_PATH", "search_cache.db"))
    )
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO").upper())

    # Backwards-compatible uppercase property aliases
    @property
    def LLM_PROVIDER(self) -> str:
        return self.llm_provider

    @property
    def LLM_MODEL(self) -> str:
        return self.llm_model

    @property
    def EMBEDDING_MODEL(self) -> str:
        return self.embedding_model

    @property
    def RERANKER_MODEL(self) -> str:
        return self.reranker_model

    @property
    def CHUNK_SIZE(self) -> int:
        return self.chunk_size

    @property
    def CHUNK_OVERLAP(self) -> int:
        return self.chunk_overlap

    @property
    def TOP_K_RETRIEVAL(self) -> int:
        return self.top_k_retrieval

    @property
    def TOP_K_RERANK(self) -> int:
        return self.top_k_rerank

    @property
    def NLI_MODEL(self) -> str:
        return self.nli_model

    @property
    def CONFIDENCE_THRESHOLD(self) -> float:
        return self.confidence_threshold

    @property
    def MAX_RETRIES(self) -> int:
        return self.max_reflection_retries

    @property
    def ENABLE_WEB_SEARCH(self) -> bool:
        return self.enable_web_search


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging once with clean structured output."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=numeric_level,
            format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%H:%M:%S",
        )
    else:
        root.setLevel(numeric_level)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    configure_logging(config.log_level)
    return logging.getLogger(name)


config = Settings()
configure_logging(config.log_level)
