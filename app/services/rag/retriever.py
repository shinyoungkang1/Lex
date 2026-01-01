"""
Document Retriever - Retrieves relevant document chunks using embeddings.
"""

import logging
import json
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from uuid import UUID
import numpy as np

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, text

from app.config import settings
from app.models.database import DocumentChunk, CaseFile
from app.services.llm.gemini import GeminiClient

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A retrieved document chunk with similarity score."""
    chunk_id: UUID
    file_id: UUID
    content: str
    similarity: float
    chunk_index: int = 0
    page_number: Optional[int] = None
    section: Optional[str] = None
    file_name: Optional[str] = None
    content_type: str = "text"  # text, image, table, chart
    image_data: Optional[bytes] = None  # Binary image data for multimodal
    image_format: Optional[str] = None  # png, jpg, etc.
    caption: Optional[str] = None  # Image caption
    description: Optional[str] = None  # Detailed description
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Result from document retrieval."""
    query: str
    chunks: List[RetrievedChunk]
    total_found: int
    context: str  # Combined context for LLM

    @property
    def has_results(self) -> bool:
        return len(self.chunks) > 0


class DocumentRetriever:
    """Retrieves relevant document chunks using cosine similarity."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        top_k: int = 5,
        similarity_threshold: float = 0.3,
    ):
        """Initialize the document retriever.

        Args:
            gemini_client: Gemini client for query embeddings
            top_k: Number of top results to return
            similarity_threshold: Minimum similarity score
        """
        self.gemini = gemini_client or GeminiClient()
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    async def retrieve(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks for a query.

        Args:
            query: Search query
            case_id: ID of the case to search in
            db: Database session
            top_k: Override default top_k

        Returns:
            RetrievalResult with relevant chunks
        """
        top_k = top_k or self.top_k

        try:
            # Generate query embedding
            query_embedding = await self.gemini.embed(query)

            # Retrieve chunks with embeddings
            result = await db.execute(
                select(DocumentChunk, CaseFile.filename)
                .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
                .where(CaseFile.case_id == case_id)
                .where(DocumentChunk.embedding.isnot(None))
            )
            rows = result.all()

            if not rows:
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            # Calculate similarities
            scored_chunks = []
            for chunk, file_name in rows:
                if chunk.embedding:
                    similarity = self._cosine_similarity(
                        query_embedding,
                        chunk.embedding
                    )
                    if similarity >= self.similarity_threshold:
                        scored_chunks.append((chunk, file_name, similarity))

            # Sort by similarity
            scored_chunks.sort(key=lambda x: x[2], reverse=True)

            # Take top k
            top_chunks = scored_chunks[:top_k]

            # Build result
            retrieved_chunks = [
                RetrievedChunk(
                    chunk_id=chunk.id,
                    file_id=chunk.file_id,
                    content=chunk.content,
                    similarity=similarity,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    file_name=file_name,
                    content_type=chunk.content_type or "text",
                    image_data=chunk.image_data,
                    image_format=chunk.image_format,
                    caption=chunk.caption,
                    description=chunk.description,
                    metadata=chunk.chunk_metadata or {},
                )
                for chunk, file_name, similarity in top_chunks
            ]

            # Build context string
            context = self._build_context(retrieved_chunks)

            return RetrievalResult(
                query=query,
                chunks=retrieved_chunks,
                total_found=len(scored_chunks),
                context=context,
            )

        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            return RetrievalResult(
                query=query,
                chunks=[],
                total_found=0,
                context="",
            )

    async def retrieve_multi_query(
        self,
        queries: List[str],
        case_id: UUID,
        db: AsyncSession,
    ) -> RetrievalResult:
        """Retrieve using multiple query variations.

        Args:
            queries: List of query variations
            case_id: ID of the case
            db: Database session

        Returns:
            Combined RetrievalResult
        """
        all_chunks = {}  # chunk_id -> (chunk, max_similarity)

        for query in queries:
            result = await self.retrieve(query, case_id, db)
            for chunk in result.chunks:
                if chunk.chunk_id in all_chunks:
                    existing = all_chunks[chunk.chunk_id]
                    if chunk.similarity > existing.similarity:
                        all_chunks[chunk.chunk_id] = chunk
                else:
                    all_chunks[chunk.chunk_id] = chunk

        # Sort by similarity and take top k
        sorted_chunks = sorted(
            all_chunks.values(),
            key=lambda x: x.similarity,
            reverse=True
        )[:self.top_k]

        context = self._build_context(sorted_chunks)

        return RetrievalResult(
            query=queries[0] if queries else "",
            chunks=sorted_chunks,
            total_found=len(all_chunks),
            context=context,
        )

    async def retrieve_by_file(
        self,
        query: str,
        file_id: UUID,
        db: AsyncSession,
    ) -> RetrievalResult:
        """Retrieve from a specific file.

        Args:
            query: Search query
            file_id: ID of the file to search
            db: Database session

        Returns:
            RetrievalResult
        """
        try:
            # Generate query embedding
            query_embedding = await self.gemini.embed(query)

            # Get chunks for specific file
            result = await db.execute(
                select(DocumentChunk, CaseFile.filename)
                .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
                .where(DocumentChunk.file_id == file_id)
            )
            rows = result.all()

            scored_chunks = []
            for chunk, file_name in rows:
                if chunk.embedding:
                    similarity = self._cosine_similarity(
                        query_embedding,
                        chunk.embedding
                    )
                    if similarity >= self.similarity_threshold:
                        scored_chunks.append((chunk, file_name, similarity))

            scored_chunks.sort(key=lambda x: x[2], reverse=True)
            top_chunks = scored_chunks[:self.top_k]

            retrieved_chunks = [
                RetrievedChunk(
                    chunk_id=chunk.id,
                    file_id=chunk.file_id,
                    content=chunk.content,
                    similarity=similarity,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    file_name=file_name,
                )
                for chunk, file_name, similarity in top_chunks
            ]

            context = self._build_context(retrieved_chunks)

            return RetrievalResult(
                query=query,
                chunks=retrieved_chunks,
                total_found=len(scored_chunks),
                context=context,
            )

        except Exception as e:
            logger.error(f"File retrieval error: {e}")
            return RetrievalResult(
                query=query,
                chunks=[],
                total_found=0,
                context="",
            )

    def _parse_embedding(self, embedding: Any) -> List[float]:
        """Parse embedding from various formats.

        Args:
            embedding: Embedding as list, JSON string, or other format

        Returns:
            Parsed embedding as list of floats
        """
        if embedding is None:
            return []
        if isinstance(embedding, str):
            try:
                return json.loads(embedding)
            except json.JSONDecodeError:
                return []
        if isinstance(embedding, list):
            return embedding
        return []

    def _cosine_similarity(
        self,
        vec1: Any,
        vec2: Any
    ) -> float:
        """Calculate cosine similarity between two vectors.

        Args:
            vec1: First vector (list or JSON string)
            vec2: Second vector (list or JSON string)

        Returns:
            Similarity score between 0 and 1
        """
        try:
            # Parse embeddings if they're JSON strings
            v1 = self._parse_embedding(vec1)
            v2 = self._parse_embedding(vec2)

            if not v1 or not v2:
                return 0.0

            a = np.array(v1)
            b = np.array(v2)

            dot_product = np.dot(a, b)
            norm_a = np.linalg.norm(a)
            norm_b = np.linalg.norm(b)

            if norm_a == 0 or norm_b == 0:
                return 0.0

            return float(dot_product / (norm_a * norm_b))

        except Exception as e:
            logger.error(f"Similarity calculation error: {e}")
            return 0.0

    def _build_context(self, chunks: List[RetrievedChunk]) -> str:
        """Build context string from retrieved chunks.

        Args:
            chunks: Retrieved chunks

        Returns:
            Formatted context string
        """
        if not chunks:
            return ""

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            header = f"[Source {i}: {chunk.file_name or 'Document'}"
            if chunk.page_number:
                header += f", Page {chunk.page_number}"
            if chunk.section:
                header += f", {chunk.section}"
            header += f"] (Relevance: {chunk.similarity:.2f})"

            context_parts.append(f"{header}\n{chunk.content}")

        return "\n\n---\n\n".join(context_parts)

    async def expand_query(self, query: str) -> List[str]:
        """Expand query into multiple variations for better retrieval.

        Args:
            query: Original query

        Returns:
            List of query variations
        """
        try:
            prompt = f"""Generate 3 alternative phrasings of this legal query for document search.
Keep the same meaning but use different legal terminology.

Original query: {query}

Provide only the 3 variations, one per line, no numbering or explanation."""

            result = await self.gemini.analyze(query, prompt)

            variations = [query]  # Include original
            for line in result.split('\n'):
                line = line.strip()
                if line and len(line) > 10:
                    variations.append(line)

            return variations[:4]  # Max 4 including original

        except Exception as e:
            logger.error(f"Query expansion error: {e}")
            return [query]

    async def hybrid_retrieve(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        use_expansion: bool = True,
    ) -> RetrievalResult:
        """Hybrid retrieval with optional query expansion.

        Args:
            query: Search query
            case_id: Case ID
            db: Database session
            use_expansion: Whether to expand query

        Returns:
            RetrievalResult
        """
        if use_expansion:
            queries = await self.expand_query(query)
            return await self.retrieve_multi_query(queries, case_id, db)
        else:
            return await self.retrieve(query, case_id, db)

    async def generate_answer(
        self,
        query: str,
        context: str,
        chunks: Optional[List[RetrievedChunk]] = None,
    ) -> str:
        """Generate an answer using retrieved context, optionally with images.

        Args:
            query: User's question
            context: Retrieved document context (text)
            chunks: Optional list of retrieved chunks for multimodal support

        Returns:
            Generated answer
        """
        if not context:
            return "No relevant documents found to answer this question."

        try:
            # Check if we have image chunks
            image_chunks = []
            if chunks:
                image_chunks = [
                    c for c in chunks
                    if c.content_type in ("image", "chart", "table")
                    and c.image_data is not None
                ]

            # Use multimodal if we have images
            if image_chunks:
                images = [
                    (c.image_data, c.image_format or "png")
                    for c in image_chunks
                ]
                return await self.gemini.analyze_with_images(query, context, images)

            # Otherwise use text-only
            prompt = f"""You are a legal research assistant. Based on the following document excerpts,
answer the user's question. Cite specific sources when possible.

DOCUMENT CONTEXT:
{context}

USER QUESTION: {query}

Provide a clear, well-structured answer based only on the information in the documents above.
If the documents don't contain enough information to fully answer the question, say so."""

            answer = await self.gemini.analyze(query, prompt)
            return answer

        except Exception as e:
            logger.error(f"Answer generation error: {e}")
            return f"Error generating answer: {str(e)}"

    async def search_and_answer(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
    ) -> tuple[RetrievalResult, str]:
        """Retrieve documents and generate an answer.

        Args:
            query: Search query
            case_id: Case ID
            db: Database session
            top_k: Number of results

        Returns:
            Tuple of (RetrievalResult, answer string)
        """
        result = await self.retrieve(query, case_id, db, top_k)
        answer = await self.generate_answer(query, result.context, result.chunks)
        return result, answer
