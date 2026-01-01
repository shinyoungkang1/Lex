"""
RAG (Retrieval-Augmented Generation) System.

Includes:
- Text indexing and retrieval
- Multimodal content (images, tables, charts)
"""

from app.services.rag.indexer import DocumentIndexer, ChunkingStrategy
from app.services.rag.retriever import DocumentRetriever, RetrievalResult
from app.services.rag.multimodal import (
    MultimodalProcessor,
    MultimodalRetriever,
    ContentType,
    ExtractedImage,
    ProcessedImage,
)

__all__ = [
    "DocumentIndexer",
    "ChunkingStrategy",
    "DocumentRetriever",
    "RetrievalResult",
    "MultimodalProcessor",
    "MultimodalRetriever",
    "ContentType",
    "ExtractedImage",
    "ProcessedImage",
]
