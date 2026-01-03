"""
RAG (Retrieval-Augmented Generation) System.

Includes:
- Text indexing and retrieval
- Multimodal content (images, tables, charts)
- Enterprise retrieval (hybrid, RRF, reranking)
- Query planning
- Agentic RAG (iterative THINK-SEARCH-VALIDATE loop)
"""

from app.services.rag.indexer import DocumentIndexer, ChunkingStrategy
from app.services.rag.retriever import DocumentRetriever, RetrievalResult
from app.services.rag.enterprise_retriever import EnterpriseRetriever, SearchPlan
from app.services.rag.query_planner import QueryPlanner
from app.services.rag.multimodal import (
    MultimodalProcessor,
    MultimodalRetriever,
    ContentType,
    ExtractedImage,
    ProcessedImage,
)
from app.services.rag.agentic_rag import (
    AgenticRAG,
    AgentState,
    AgentAction,
    ThinkingStep,
    RetrievedEvidence,
    AgenticEventType,
    AgenticEvent,
    ThinkResult,
    ValidateResult,
)

__all__ = [
    # Indexer
    "DocumentIndexer",
    "ChunkingStrategy",
    # Basic Retriever
    "DocumentRetriever",
    "RetrievalResult",
    # Enterprise Retriever
    "EnterpriseRetriever",
    "SearchPlan",
    "QueryPlanner",
    # Multimodal
    "MultimodalProcessor",
    "MultimodalRetriever",
    "ContentType",
    "ExtractedImage",
    "ProcessedImage",
    # Agentic RAG
    "AgenticRAG",
    "AgentState",
    "AgentAction",
    "ThinkingStep",
    "RetrievedEvidence",
    "AgenticEventType",
    "AgenticEvent",
    "ThinkResult",
    "ValidateResult",
]