"""
Configuration settings loaded from environment variables.
"""

from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List, Optional


class Settings(BaseSettings):
    """Application settings from .env file."""

    # ─────────────────────────────────────────────────────────────────────────
    # ENVIRONMENT
    # ─────────────────────────────────────────────────────────────────────────
    ENVIRONMENT: str = "development"
    DEBUG: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # API KEYS
    # ─────────────────────────────────────────────────────────────────────────
    GOOGLE_API_KEY: Optional[str] = None
    ANTHROPIC_API_KEY: Optional[str] = None
    XAI_API_KEY: Optional[str] = None

    # ─────────────────────────────────────────────────────────────────────────
    # VERTEX AI (Alternative to Google AI Studio)
    # ─────────────────────────────────────────────────────────────────────────
    USE_VERTEX_AI: bool = False
    VERTEX_PROJECT: Optional[str] = None
    VERTEX_LOCATION: str = "us-central1"
    VERTEX_ACCESS_TOKEN: Optional[str] = None  # Direct token auth
    GOOGLE_CLOUD_PROJECT: Optional[str] = None  # For Vertex AI reranker

    # ─────────────────────────────────────────────────────────────────────────
    # MODEL CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    GEMINI_MODEL: str = "gemini-3-flash-preview"
    GEMINI_VISION_MODEL: str = "gemini-3-flash-preview"  # For image analysis/multimodal
    GEMINI_TEMPERATURE: float = 1.0  # Gemini 3 Pro is best at temp 1
    GEMINI_THINKING_BUDGET: int = -1  # -1 for dynamic thinking
    GEMINI_TIMEOUT: int = 120  # Higher timeout for thinking models
    GEMINI_MAX_TOKENS: int = 30000

    CLAUDE_MODEL: str = "claude-opus-4-5-20251101"
    CLAUDE_TIMEOUT: int = 60
    CLAUDE_MAX_TOKENS: int = 16384

    GROK_MODEL: str = "grok-4-1-fast"
    GROK_TIMEOUT: int = 30
    GROK_MAX_TOKENS: int = 8192

    # ─────────────────────────────────────────────────────────────────────────
    # PIPELINE CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    VALIDATION_MODEL: str = "claude"  # claude or gemini
    FINAL_WRITER_MODEL: str = "claude"
    PARALLEL_SEARCH: bool = True
    ENABLE_REVIEW_STAGE: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # QUERY ANALYSIS (v2.0)
    # ─────────────────────────────────────────────────────────────────────────
    ENABLE_QUERY_ANALYSIS: bool = True
    ENABLE_CLARIFICATION: bool = True
    MAX_CLARIFICATION_QUESTIONS: int = 3
    AUTO_DETECT_JURISDICTION: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # WEB SEARCH BEHAVIOR (v2.0)
    # ─────────────────────────────────────────────────────────────────────────
    WEB_SEARCH_MODE: str = "smart"  # always, smart, never
    WEB_SEARCH_SIMPLE_QUESTIONS: bool = False
    VERIFY_RECENT_CHANGES: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # CASE CONTEXT (v2.0)
    # ─────────────────────────────────────────────────────────────────────────
    CASE_FILES_FIRST: bool = True
    AUTO_REFERENCE_CASE_FILES: bool = True
    MAX_CASE_REFERENCES: int = 5

    # ─────────────────────────────────────────────────────────────────────────
    # CHAT BEHAVIOR (v2.0)
    # ─────────────────────────────────────────────────────────────────────────
    ENABLE_CONVERSATION_MEMORY: bool = True
    CONVERSATION_CONTEXT_LENGTH: int = 10
    RESPONSE_STYLE: str = "formal"  # formal, conversational, concise

    # ─────────────────────────────────────────────────────────────────────────
    # RAG CONFIGURATION
    # ─────────────────────────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = "gemini-embedding-001"
    EMBEDDING_DIMENSIONS: int = 3072  # Full quality, indexed via halfvec cast
    VECTOR_PROVIDER: str = "local"  # local or vertex
    CHUNK_SIZE: int = 2048  # Input token limit
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_TOP_K: int = 20  # Top results for basic retrieval

    # ─────────────────────────────────────────────────────────────────────────
    # ENTERPRISE RAG (Hybrid Retrieval Pipeline)
    # ─────────────────────────────────────────────────────────────────────────
    ENABLE_ENTERPRISE_RAG: bool = True  # Use enterprise pipeline vs simple KNN
    ENABLE_HYDE: bool = True  # Hypothetical Document Embedding
    ENABLE_RERANKING: bool = True  # Cross-encoder reranking
    RRF_K: int = 60  # Reciprocal Rank Fusion constant
    SEMANTIC_K: int = 20  # Semantic search candidates
    KEYWORD_K: int = 20  # Keyword search candidates
    RERANK_CANDIDATES: int = 40  # Candidates to rerank
    FINAL_TOP_K: int = 10  # Final results returned

    # ─────────────────────────────────────────────────────────────────────────
    # AGENTIC RAG (Iterative THINK-SEARCH-VALIDATE Loop)
    # ─────────────────────────────────────────────────────────────────────────
    AGENTIC_RAG_MAX_ITERATIONS: int = 10  # Max THINK-SEARCH-VALIDATE loops
    AGENTIC_RAG_MIN_CONFIDENCE: float = 0.7  # Min confidence to stop early
    AGENTIC_RAG_SEARCH_TOP_K: int = 10  # Results per search iteration
    AGENTIC_RAG_VALIDATION_TOP_K: int = 10  # Evidence items per validation step

    # ─────────────────────────────────────────────────────────────────────────
    # CASE MANAGEMENT
    # ─────────────────────────────────────────────────────────────────────────
    CASE_FILES_DIR: Path = Path("./cases")
    AUTO_VERIFY_SOURCES: bool = True
    VERIFICATION_STRICTNESS: str = "moderate"  # strict, moderate, lenient
    AUTO_INDEX_FILES: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # DOCUMENT CREATION
    # ─────────────────────────────────────────────────────────────────────────
    DEFAULT_OUTPUT_FORMAT: str = "docx"
    CITATION_FORMAT: str = "bluebook"
    INCLUDE_TOC: bool = True
    INCLUDE_TOA: bool = True

    # ─────────────────────────────────────────────────────────────────────────
    # DATABASE (PostgreSQL)
    # ─────────────────────────────────────────────────────────────────────────
    DB_HOST: str = "localhost"
    DB_PORT: int = 5432
    DB_NAME: str = "legal_system"
    DB_USER: str = "postgres"
    DB_PASSWORD: str = "postgres"
    DB_ECHO: bool = False  # Log SQL queries
    DB_POOL_SIZE: int = 5
    DB_MAX_OVERFLOW: int = 10

    # ─────────────────────────────────────────────────────────────────────────
    # REDIS
    # ─────────────────────────────────────────────────────────────────────────
    REDIS_HOST: str = "localhost"
    REDIS_PORT: int = 6379
    REDIS_PASSWORD: Optional[str] = None

    # ─────────────────────────────────────────────────────────────────────────
    # CORS
    # ─────────────────────────────────────────────────────────────────────────
    CORS_ORIGINS: List[str] = ["http://localhost:5173", "http://localhost:3000"]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()
