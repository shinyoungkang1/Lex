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

# Import will be done lazily to avoid circular imports
_enterprise_retriever_module = None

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
    # Character positions for benchmark matching
    start_char: Optional[int] = None
    end_char: Optional[int] = None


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
        """Retrieve relevant chunks using pgvector KNN search.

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
            embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

            # Use pgvector's native KNN search with halfvec cast
            # Dimensions configured via EMBEDDING_DIMENSIONS setting
            # 1 - cosine_distance = cosine_similarity
            dims = settings.EMBEDDING_DIMENSIONS
            sql = text(f"""
                SELECT
                    dc.id,
                    dc.file_id,
                    dc.content,
                    dc.chunk_index,
                    dc.page_number,
                    dc.section,
                    dc.content_type,
                    dc.image_data,
                    dc.image_format,
                    dc.caption,
                    dc.description,
                    dc.chunk_metadata,
                    dc.start_char,
                    dc.end_char,
                    cf.filename,
                    1 - (CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))) as similarity
                FROM document_chunks dc
                JOIN case_files cf ON dc.file_id = cf.id
                WHERE cf.case_id = :case_id
                AND dc.embedding IS NOT NULL
                ORDER BY CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))
                LIMIT :top_k
            """)

            result = await db.execute(
                sql,
                {"case_id": str(case_id), "embedding": embedding_str, "top_k": top_k}
            )
            rows = result.fetchall()

            if not rows:
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            # Build result - filter by similarity threshold
            retrieved_chunks = []
            for row in rows:
                similarity = float(row.similarity)
                if similarity >= self.similarity_threshold:
                    retrieved_chunks.append(RetrievedChunk(
                        chunk_id=row.id,
                        file_id=row.file_id,
                        content=row.content,
                        similarity=similarity,
                        chunk_index=row.chunk_index or 0,
                        page_number=row.page_number,
                        section=row.section,
                        file_name=row.filename,
                        content_type=row.content_type or "text",
                        image_data=row.image_data,
                        image_format=row.image_format,
                        caption=row.caption,
                        description=row.description,
                        metadata=row.chunk_metadata or {},
                        start_char=row.start_char,
                        end_char=row.end_char,
                    ))

            # Build context string
            context = self._build_context(retrieved_chunks)

            return RetrievalResult(
                query=query,
                chunks=retrieved_chunks,
                total_found=len(retrieved_chunks),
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
        """Retrieve from a specific file using pgvector KNN.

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
            embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

            # Use pgvector KNN for specific file with halfvec cast
            # Dimensions configured via EMBEDDING_DIMENSIONS setting
            dims = settings.EMBEDDING_DIMENSIONS
            sql = text(f"""
                SELECT
                    dc.id,
                    dc.file_id,
                    dc.content,
                    dc.chunk_index,
                    dc.page_number,
                    dc.section,
                    dc.content_type,
                    dc.image_data,
                    dc.image_format,
                    dc.caption,
                    dc.description,
                    dc.chunk_metadata,
                    dc.start_char,
                    dc.end_char,
                    cf.filename,
                    1 - (CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))) as similarity
                FROM document_chunks dc
                JOIN case_files cf ON dc.file_id = cf.id
                WHERE dc.file_id = :file_id
                AND dc.embedding IS NOT NULL
                ORDER BY CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))
                LIMIT :top_k
            """)

            result = await db.execute(
                sql,
                {"file_id": str(file_id), "embedding": embedding_str, "top_k": self.top_k}
            )
            rows = result.fetchall()

            retrieved_chunks = []
            for row in rows:
                similarity = float(row.similarity)
                if similarity >= self.similarity_threshold:
                    retrieved_chunks.append(RetrievedChunk(
                        chunk_id=row.id,
                        file_id=row.file_id,
                        content=row.content,
                        similarity=similarity,
                        chunk_index=row.chunk_index or 0,
                        page_number=row.page_number,
                        section=row.section,
                        file_name=row.filename,
                        content_type=row.content_type or "text",
                        image_data=row.image_data,
                        image_format=row.image_format,
                        caption=row.caption,
                        description=row.description,
                        metadata=row.chunk_metadata or {},
                        start_char=row.start_char,
                        end_char=row.end_char,
                    ))

            context = self._build_context(retrieved_chunks)

            return RetrievalResult(
                query=query,
                chunks=retrieved_chunks,
                total_found=len(retrieved_chunks),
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

    async def enterprise_search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """Use enterprise pipeline for high-quality retrieval.

        This uses the full enterprise RAG pipeline with:
        - Query understanding (LLM-based planning)
        - HyDE (Hypothetical Document Embedding)
        - Hybrid search (semantic + keyword BM25)
        - RRF (Reciprocal Rank Fusion)
        - Cross-encoder reranking

        Args:
            query: Search query
            case_id: Case ID
            db: Database session
            top_k: Number of results

        Returns:
            RetrievalResult with ranked chunks
        """
        global _enterprise_retriever_module

        # Lazy import to avoid circular imports
        if _enterprise_retriever_module is None:
            from app.services.rag import enterprise_retriever
            _enterprise_retriever_module = enterprise_retriever

        enterprise = _enterprise_retriever_module.EnterpriseRetriever(
            gemini_client=self.gemini,
            rrf_k=settings.RRF_K,
            semantic_k=settings.SEMANTIC_K,
            keyword_k=settings.KEYWORD_K,
            rerank_candidates=settings.RERANK_CANDIDATES,
            final_top_k=settings.FINAL_TOP_K,
            enable_hyde=settings.ENABLE_HYDE,
            enable_reranking=settings.ENABLE_RERANKING,
        )
        return await enterprise.search(query, case_id, db, top_k)

    async def smart_search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
    ) -> RetrievalResult:
        """Smart search that uses enterprise pipeline if enabled.

        Automatically chooses between simple KNN and enterprise pipeline
        based on configuration.

        Args:
            query: Search query
            case_id: Case ID
            db: Database session
            top_k: Number of results

        Returns:
            RetrievalResult with ranked chunks
        """
        if settings.ENABLE_ENTERPRISE_RAG:
            return await self.enterprise_search(query, case_id, db, top_k)
        else:
            return await self.retrieve(query, case_id, db, top_k)
