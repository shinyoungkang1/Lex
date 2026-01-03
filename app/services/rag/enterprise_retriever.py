"""
Enterprise RAG Retriever - Production-grade hybrid retrieval pipeline.

Implements:
1. Query Understanding (LLM-based planning)
2. HyDE (Hypothetical Document Embedding)
3. Hybrid Retrieval (semantic + keyword + entity)
4. Reciprocal Rank Fusion (RRF) with entity boosting
5. Reranking (cross-encoder or Gemini fallback)
6. Self-Validation (Corrective RAG)
"""

import asyncio
import json
import logging
import re
import time
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text

from app.config import settings
from app.services.llm.gemini import GeminiClient, AnalyzeResult
from app.services.rag.retriever import RetrievedChunk, RetrievalResult
from app.services.rag.reranker import create_reranker, BaseReranker
from app.services.rag.query_planner import QueryPlanner, SearchPlan

logger = logging.getLogger(__name__)


@dataclass
class PipelineTrace:
    """Complete pipeline execution trace for detailed logging."""

    # Stage 1: Query Planning
    planning_prompt: Optional[str] = None
    planning_output: Optional[str] = None
    planning_thought: Optional[str] = None
    search_plan: Optional[Dict[str, Any]] = None
    planning_duration_ms: float = 0.0

    # Stage 2: HyDE
    hyde_prompt: Optional[str] = None
    hyde_output: Optional[str] = None
    hyde_thought: Optional[str] = None
    hyde_duration_ms: float = 0.0

    # Stage 3: Retrieval (semantic + keyword + entity + entity-file semantic results as dicts)
    multi_query_count: int = 1  # Number of query embeddings (HyDE + semantic queries)
    semantic_results: List[Dict[str, Any]] = field(default_factory=list)
    keyword_results: List[Dict[str, Any]] = field(default_factory=list)
    entity_results: List[Dict[str, Any]] = field(default_factory=list)
    entity_file_semantic_results: List[Dict[str, Any]] = field(default_factory=list)
    retrieval_duration_ms: float = 0.0

    # Stage 4: RRF Fusion
    rrf_results: List[Dict[str, Any]] = field(default_factory=list)
    rrf_k: int = 60
    rrf_duration_ms: float = 0.0

    # Stage 5: Reranking
    rerank_prompt: Optional[str] = None
    rerank_output: Optional[str] = None
    rerank_thought: Optional[str] = None
    rerank_scores: Optional[List[float]] = None
    rerank_duration_ms: float = 0.0

    # Stage 6: Context Assembly
    final_chunks: List[Dict[str, Any]] = field(default_factory=list)
    final_context: Optional[str] = None
    context_duration_ms: float = 0.0

    # Total timing
    total_duration_ms: float = 0.0


@dataclass
class RankedResult:
    """A search result with fusion and rerank scores."""
    chunk: RetrievedChunk
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


class EnterpriseRetriever:
    """
    Enterprise-grade hybrid retriever with:
    - Query understanding
    - HyDE (Hypothetical Document Embedding)
    - Hybrid search (semantic + keyword)
    - RRF fusion
    - Gemini reranking
    - Self-validation
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        rrf_k: int = 60,
        semantic_k: int = 30,
        keyword_k: int = 30,
        rerank_candidates: int = 60,
        final_top_k: int = 10,
        enable_hyde: bool = True,
        enable_reranking: bool = False,  # Disabled: rerankers demote good RRF results
        reranker_type: str = "vertex_ai",
        cross_encoder_model: str = "mixedbread-ai/mxbai-rerank-large-v2",
        cross_encoder_device: str = "cuda",
        vertex_project_id: str = None,
    ):
        """Initialize the enterprise retriever.

        Args:
            gemini_client: Gemini client for embeddings and LLM calls
            rrf_k: RRF constant (typically 60)
            semantic_k: Number of semantic search results
            keyword_k: Number of keyword search results
            rerank_candidates: Number of candidates to rerank
            final_top_k: Final number of results to return
            enable_hyde: Whether to use HyDE
            enable_reranking: Whether to use reranking
            reranker_type: Reranker type ("vertex_ai", "cross_encoder", "gemini")
            cross_encoder_model: Cross-encoder model name (default: mxbai-rerank-large-v2)
            cross_encoder_device: Device for cross-encoder ("cpu", "cuda", "mps")
            vertex_project_id: Google Cloud project ID for Vertex AI reranker
        """
        self.gemini = gemini_client or GeminiClient()
        self.query_planner = QueryPlanner(self.gemini)
        self.rrf_k = rrf_k
        self.semantic_k = semantic_k
        self.keyword_k = keyword_k
        self.rerank_candidates = rerank_candidates
        self.final_top_k = final_top_k
        self.enable_hyde = enable_hyde
        self.enable_reranking = enable_reranking

        # Initialize reranker
        self.reranker = create_reranker(
            gemini_client=self.gemini,
            reranker_type=reranker_type,
            cross_encoder_model=cross_encoder_model,
            device=cross_encoder_device,
            vertex_project_id=vertex_project_id,
        )

    async def _extract_entities_from_query(self, query: str) -> List[str]:
        """Extract entity names from a query for entity search.

        Uses LLM to identify company names, person names, and other proper nouns
        that should be matched exactly via ILIKE rather than stemmed FTS.

        Args:
            query: Search query

        Returns:
            List of entity strings
        """
        prompt = f"""Extract entity names from this legal query.
Focus on:
- Company names (e.g., "Magic AcquireCo, Inc.", "The Michaels Companies")
- Person names
- Document names/titles
- Specific legal terms that are proper nouns

Rules:
- Return ONLY the entity names, one per line
- NO explanations or numbering
- Keep the exact capitalization and punctuation
- Skip generic terms like "Acquisition Agreement" or "Merger"

Query: {query}"""

        try:
            result = await self.gemini.analyze(
                content=prompt,
                instructions="Extract entity names. Return only the names, one per line."
            )

            entities = []
            for line in result.strip().split('\n'):
                line = line.strip()
                # Remove any numbering
                line = re.sub(r'^[\d]+[\.\)]\s*', '', line)
                # Remove quotes
                line = line.strip('"\'')
                if line and len(line) >= 4:
                    entities.append(line)

            logger.info(f"[Entity Extraction] Found {len(entities)} entities: {entities}")
            return entities

        except Exception as e:
            logger.warning(f"[Entity Extraction] Failed: {e}")
            return []

    async def _generate_query_variations(self, query: str, num_variations: int = 3) -> List[str]:
        """Generate query variations for RAG-Fusion multi-query.

        Creates diverse search queries from different angles to improve recall.

        Args:
            query: Original search query
            num_variations: Number of variations to generate (default 3)

        Returns:
            List of query variations (including original)
        """
        prompt = f"""Generate {num_variations} different search queries for this question.
Each query should approach the search from a DIFFERENT angle:
- Use different entity names or synonyms
- Focus on different aspects of the question
- Use different phrasings

RULES:
- Each query should be 4-8 words
- NO quotes, NO boolean operators
- Include key entity names
- Keep queries diverse (don't repeat the same approach)

Original question: {query}

Return ONLY the queries, one per line, no numbering or explanation."""

        try:
            result = await self.gemini.analyze(
                content=prompt,
                instructions="Generate search query variations. Return only the queries, one per line."
            )

            # Parse the response - split by newlines and clean up
            variations = []
            for line in result.strip().split('\n'):
                line = line.strip()
                # Remove any numbering like "1." or "1)"
                line = re.sub(r'^[\d]+[\.\)]\s*', '', line)
                if line and len(line) > 5:
                    variations.append(line)

            # Always include original query and limit to requested count
            all_queries = [query] + variations[:num_variations]
            logger.info(f"[Multi-Query] Generated {len(all_queries)} queries: {all_queries}")
            return all_queries

        except Exception as e:
            logger.warning(f"[Multi-Query] Generation failed: {e}, using original query only")
            return [query]

    async def search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
        skip_query_planning: bool = False,
    ) -> RetrievalResult:
        """Execute the full enterprise search pipeline.

        Args:
            query: User's search query
            case_id: Case ID to search within
            db: Database session
            top_k: Override final_top_k
            skip_query_planning: If True, skip QueryPlanner and use query directly.
                                 Useful when caller already did semantic query formulation.

        Returns:
            RetrievalResult with ranked chunks and context
        """
        top_k = top_k or self.final_top_k

        # Simplified path: skip QueryPlanner, embed query directly
        if skip_query_planning:
            return await self._search_direct(query, case_id, db, top_k)

        try:
            # Stage 1: Query Understanding
            logger.info(f"Stage 1: Query understanding for: {query[:50]}...")
            plan = await self.query_planner.plan(query)
            entity_values = plan.get_entity_values()
            logger.info(f"Query intent: {plan.intent}, entities: {entity_values}, filters: {plan.filters}")

            # Stage 2: HyDE (if enabled)
            if self.enable_hyde:
                logger.info("Stage 2: Generating HyDE embedding...")
                hyde_embedding = await self._generate_hyde_embedding(plan)
            else:
                logger.info("Stage 2: Using direct query embedding...")
                hyde_embedding = await self.gemini.embed(query)

            # Stage 3: Hybrid Retrieval (parallel) - semantic + keyword + entity + entity-file semantic
            # Pass filters to narrow the search space
            logger.info("Stage 3: Hybrid retrieval...")

            # Dynamic K based on plan (default to configured values if plan is conservative)
            dynamic_k = max(plan.retrieval_k * 2, self.semantic_k)
            logger.info(f"Using dynamic k={dynamic_k} based on plan (requested {plan.retrieval_k})")

            # Convert filters to dict for internal methods
            filters_dict = plan.filters.model_dump() if hasattr(plan.filters, 'model_dump') else plan.filters

            # Run entity search first to identify target files
            entity_results = await self._entity_search(entity_values, case_id, db, k=self.keyword_k)
            entity_file_ids = list(set(r.chunk.file_id for r in entity_results))

            # Generate embeddings for all semantic queries + HyDE (multi-query retrieval)
            query_embeddings = [hyde_embedding]  # HyDE is always first
            if plan.semantic_queries:
                # Embed up to 3 additional semantic queries in parallel
                additional_embeddings = await asyncio.gather(*[
                    self.gemini.embed(q) for q in plan.semantic_queries[:3]
                ])
                query_embeddings.extend(additional_embeddings)
            logger.info(f"Multi-query semantic: {len(query_embeddings)} query embeddings")

            # Execute parallel searches for all query embeddings
            semantic_tasks = [
                self._semantic_search(emb, case_id, db, k=dynamic_k, filters=filters_dict)
                for emb in query_embeddings
            ]
            entity_file_tasks = [
                self._entity_file_semantic_search(emb, entity_file_ids, case_id, db, k=dynamic_k)
                for emb in query_embeddings
            ]

            all_results = await asyncio.gather(
                *semantic_tasks,
                self._keyword_search(plan.keyword_queries, case_id, db, k=dynamic_k, filters=filters_dict),
                *entity_file_tasks
            )

            # Split results: semantic (N queries), keyword (1), entity-file semantic (N queries)
            n_queries = len(query_embeddings)
            semantic_results_list = all_results[:n_queries]
            keyword_results = all_results[n_queries]
            entity_file_results_list = all_results[n_queries + 1:]

            # Merge semantic results (deduplicate by chunk_id, keep best rank)
            semantic_results = self._merge_multi_query_results(semantic_results_list)
            entity_file_semantic_results = self._merge_multi_query_results(entity_file_results_list)
            
            logger.info(f"Semantic: {len(semantic_results)}, Keyword: {len(keyword_results)}, "
                       f"Entity: {len(entity_results)}, EntityFileSemantic: {len(entity_file_semantic_results)}")

            # Stage 4: RRF Fusion (with entity boosting)
            logger.info("Stage 4: RRF fusion...")
            fused = self._reciprocal_rank_fusion(
                semantic_results,
                keyword_results,
                entity_results,
                entity_file_semantic_results,
                entities=entity_values,
                entity_file_ids=entity_file_ids
            )
            logger.info(f"Fused results: {len(fused)}")

            if not fused:
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            # Stage 5: Reranking (if enabled)
            if self.enable_reranking and len(fused) > 1:
                logger.info(f"Stage 5: Reranking top {min(len(fused), self.rerank_candidates)}...")
                final_chunks = await self._rerank(
                    query,
                    fused[:self.rerank_candidates],
                    top_k
                )
            else:
                logger.info("Stage 5: Skipping reranking...")
                final_chunks = [r.chunk for r in fused[:top_k]]

            # Stage 5.5: Link Traversal (expand via citations)
            logger.info("Stage 5.5: Link traversal...")
            final_chunks = await self._expand_with_citations(final_chunks, db, max_related=3)

            # Stage 6: Context Assembly (with legal reference resolution)
            logger.info("Stage 6: Assembling context...")
            legal_refs = await self._fetch_legal_references(final_chunks, db)
            context = self._build_context(final_chunks, legal_refs)

            return RetrievalResult(
                query=query,
                chunks=final_chunks,
                total_found=len(fused),
                context=context,
            )

        except Exception as e:
            logger.error(f"Enterprise search error: {e}")
            # Fallback to simple semantic search
            return await self._fallback_search(query, case_id, db, top_k)

    async def _search_direct(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: int,
    ) -> RetrievalResult:
        """Simplified search: embed query directly, skip QueryPlanner.

        Used by AgenticRAG where the THINK step already did query formulation.
        Flow: embed → semantic + keyword → RRF → rerank → results

        Args:
            query: Search query (already refined by caller)
            case_id: Case ID to search within
            db: Database session
            top_k: Number of results to return

        Returns:
            RetrievalResult with ranked chunks
        """
        try:
            logger.info(f"[Direct Search] Query: {query[:50]}...")

            # Step 1: Generate query variations AND extract entities in parallel
            query_variations_task = self._generate_query_variations(query, num_variations=3)
            entities_task = self._extract_entities_from_query(query)
            query_variations, entities = await asyncio.gather(query_variations_task, entities_task)

            # Step 2: Embed all query variations in parallel
            embeddings = await asyncio.gather(*[
                self.gemini.embed(q) for q in query_variations
            ])
            logger.info(f"[Direct Search] Embedded {len(embeddings)} query variations, extracted {len(entities)} entities")

            # Step 3: Parallel hybrid search (multi-query semantic + keyword + entity)
            from app.db.session import get_db_context

            dynamic_k = max(top_k * 3, self.semantic_k)  # Fetch more for RRF/rerank

            # Improved keyword extraction: remove punctuation, filter stopwords
            stopwords = {'the', 'and', 'between', 'about', 'with', 'for', 'this', 'that',
                         'from', 'have', 'has', 'been', 'were', 'was', 'are', 'which',
                         'what', 'when', 'where', 'who', 'how', 'inc', 'llc', 'corp',
                         'consider', 'information', 'regarding', 'related', 'following'}
            cleaned = re.sub(r'["\'\(\)\[\]\{\};:,\.]', ' ', query)
            keyword_terms = [w.lower() for w in cleaned.split() if len(w) >= 3 and w.lower() not in stopwords]

            # Create semantic search tasks for each query variation
            async def semantic_search_task(embedding, query_idx):
                async with get_db_context() as session:
                    try:
                        results = await self._semantic_search(embedding, case_id, session, k=dynamic_k)
                        logger.info(f"[Semantic Query {query_idx}] Returned {len(results)} results")
                        return results
                    except Exception as e:
                        logger.warning(f"Semantic search {query_idx} failed: {e}")
                        import traceback
                        logger.warning(traceback.format_exc())
                        return []

            async def keyword_search_task():
                async with get_db_context() as session:
                    try:
                        return await self._keyword_search(keyword_terms, case_id, session, k=dynamic_k)
                    except Exception as e:
                        logger.warning(f"Keyword search failed: {e}")
                        return []

            async def entity_search_task():
                async with get_db_context() as session:
                    try:
                        return await self._entity_search(entities, case_id, session, k=dynamic_k)
                    except Exception as e:
                        logger.warning(f"Entity search failed: {e}")
                        return []

            # Parallel: all semantic variations + keyword + entity search
            all_results = await asyncio.gather(
                *[semantic_search_task(emb, idx) for idx, emb in enumerate(embeddings)],
                keyword_search_task(),
                entity_search_task(),
            )

            # Split results: N semantic lists + 1 keyword list + 1 entity list
            semantic_results_lists = all_results[:-2]
            keyword_results = all_results[-2]
            entity_results = all_results[-1]

            # Merge multi-query semantic results (dedupe by chunk_id, keep best score)
            semantic_results = self._merge_multi_query_results(semantic_results_lists)

            logger.info(f"[Direct Search] Semantic (merged): {len(semantic_results)}, Keyword: {len(keyword_results)}, Entity: {len(entity_results)}")

            # Step 3: RRF fusion (3 lists now: semantic, keyword, entity)
            fused = self._reciprocal_rank_fusion(semantic_results, keyword_results, entity_results)
            logger.info(f"[Direct Search] Fused: {len(fused)}")

            if not fused:
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            # Step 4: Rerank (if enabled)
            if self.enable_reranking and len(fused) > 1:
                logger.info(f"[Direct Search] Reranking top {min(len(fused), self.rerank_candidates)}...")
                final_chunks = await self._rerank(
                    query,
                    fused[:self.rerank_candidates],
                    top_k
                )
            else:
                final_chunks = [r.chunk for r in fused[:top_k]]

            # Step 5: Context assembly (skip link traversal for speed)
            legal_refs = await self._fetch_legal_references(final_chunks, db)
            context = self._build_context(final_chunks, legal_refs)

            logger.info(f"[Direct Search] Returning {len(final_chunks)} chunks")

            return RetrievalResult(
                query=query,
                chunks=final_chunks,
                total_found=len(fused),
                context=context,
            )

        except Exception as e:
            logger.error(f"[Direct Search] Error: {e}")
            return await self._fallback_search(query, case_id, db, top_k)

    async def _generate_hyde_embedding(self, plan: SearchPlan) -> List[float]:
        """Generate hypothetical document and embed it.

        HyDE (Hypothetical Document Embeddings) works by:
        1. Generating a hypothetical answer to the query
        2. Embedding the answer instead of the question
        3. This often yields better retrieval because documents
           contain answers, not questions

        Args:
            plan: SearchPlan with hyde_prompt

        Returns:
            Embedding vector for the hypothetical document
        """
        try:
            # Generate hypothetical answer
            hypothetical_doc = await self.gemini.analyze(
                plan.hyde_prompt,
                """Write a detailed passage (2-3 paragraphs) that would answer this question.
Include specific facts, legal citations, and terminology as if from a real legal document.
Be authoritative and factual. Do not say "I don't know" - create a plausible answer."""
            )

            # Embed the hypothetical answer
            embedding = await self.gemini.embed(hypothetical_doc)
            return embedding

        except Exception as e:
            logger.warning(f"HyDE generation failed: {e}, using query embedding")
            return await self.gemini.embed(plan.semantic_queries[0] if plan.semantic_queries else plan.hyde_prompt)

    async def _semantic_search(
        self,
        query_embedding: List[float],
        case_id: UUID,
        db: AsyncSession,
        k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RankedResult]:
        """Semantic search using pgvector KNN with optional metadata filters.

        Filters can DRASTICALLY reduce search space:
        - Without filters: Search 10,000 chunks
        - With filters: Search 50 chunks (in matching files)

        Args:
            query_embedding: Query embedding vector
            case_id: Case ID to search within
            db: Database session
            k: Number of results
            filters: Optional metadata filters {parties, doc_type, clause_type}

        Returns:
            List of RankedResult with semantic_rank set
        """
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"
        filters = filters or {}

        # Build dynamic WHERE clause based on filters
        where_conditions = ["cf.case_id = :case_id", "dc.embedding IS NOT NULL"]
        params = {"case_id": str(case_id), "embedding": embedding_str, "k": k}

        # NOTE: Metadata filtering removed from semantic search.
        # Entity search + entity-file semantic search handles file targeting.
        # Semantic search should be broad to find relevant content across all files.
        # The case_files table doesn't have document_type/jurisdiction columns.

        # Build final WHERE clause
        where_clause = " AND ".join(where_conditions)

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
            WHERE {where_clause}
            ORDER BY CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))
            LIMIT :k
        """)

        result = await db.execute(sql, params)
        rows = result.fetchall()

        ranked_results = []
        for rank, row in enumerate(rows):
            chunk = RetrievedChunk(
                chunk_id=row.id if hasattr(row, 'id') else row[0],
                file_id=row.file_id if hasattr(row, 'file_id') else row[1],
                content=row.content if hasattr(row, 'content') else row[2],
                similarity=float(row.similarity if hasattr(row, 'similarity') else row[15]),
                chunk_index=row.chunk_index if hasattr(row, 'chunk_index') else row[3] or 0,
                page_number=row.page_number if hasattr(row, 'page_number') else row[4],
                section=row.section if hasattr(row, 'section') else row[5],
                file_name=row.filename if hasattr(row, 'filename') else row[14],
                content_type=row.content_type if hasattr(row, 'content_type') else row[6] or "text",
                image_data=row.image_data if hasattr(row, 'image_data') else row[7],
                image_format=row.image_format if hasattr(row, 'image_format') else row[8],
                caption=row.caption if hasattr(row, 'caption') else row[9],
                description=row.description if hasattr(row, 'description') else row[10],
                metadata=row.chunk_metadata if hasattr(row, 'chunk_metadata') else row[11] or {},
                start_char=row.start_char if hasattr(row, 'start_char') else row[12],
                end_char=row.end_char if hasattr(row, 'end_char') else row[13],
            )
            ranked_results.append(RankedResult(
                chunk=chunk,
                semantic_rank=rank,
            ))

        return ranked_results

    async def _keyword_search(
        self,
        queries: List[str],
        case_id: UUID,
        db: AsyncSession,
        k: int = 20,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RankedResult]:
        """BM25-style full-text search using PostgreSQL tsvector with optional filters.

        Args:
            queries: List of keyword queries
            case_id: Case ID to search within
            db: Database session
            k: Number of results
            filters: Optional metadata filters {parties, doc_type, clause_type}

        Returns:
            List of RankedResult with keyword_rank set
        """
        if not queries:
            return []

        filters = filters or {}

        # Clean words: remove quotes, punctuation, and boolean operators
        # Then OR them together for broader matching
        words = []
        for query in queries:
            # Remove quotes and boolean operators
            cleaned = re.sub(r'["\']|(\bAND\b)|(\bOR\b)|(\bNOT\b)', ' ', query, flags=re.IGNORECASE)
            for word in cleaned.split():
                # Remove punctuation and keep alphanumeric
                word = re.sub(r'[^\w]', '', word)
                if word and len(word) > 2:
                    words.append(word.lower())

        # Deduplicate while preserving order
        seen = set()
        unique_words = []
        for w in words:
            if w not in seen:
                seen.add(w)
                unique_words.append(w)

        if not unique_words:
            return []

        # Build OR query for to_tsquery (word1 | word2 | word3)
        tsquery_expr = " | ".join(unique_words)

        # Build dynamic WHERE clause based on filters
        where_conditions = [
            "cf.case_id = :case_id",
            "dc.content_tsv @@ to_tsquery('english', :query)"
        ]
        params = {"case_id": str(case_id), "query": tsquery_expr, "k": k}

        # NOTE: Metadata filtering removed from keyword search.
        # - parties: Party names aren't reliably in filenames
        # - doc_type: Column doesn't exist in case_files table
        # - jurisdiction: Not stored in metadata
        # Let semantic search + reranker handle relevance filtering.
        # Entity search handles file targeting via content/filename matching.

        where_clause = " AND ".join(where_conditions)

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
                ts_rank(dc.content_tsv, to_tsquery('english', :query)) as rank
            FROM document_chunks dc
            JOIN case_files cf ON dc.file_id = cf.id
            WHERE {where_clause}
            ORDER BY rank DESC
            LIMIT :k
        """)

        try:
            result = await db.execute(sql, params)
            rows = result.fetchall()
        except Exception as e:
            logger.warning(f"Keyword search failed: {e}")
            return []

        ranked_results = []
        for rank, row in enumerate(rows):
            chunk = RetrievedChunk(
                chunk_id=row.id if hasattr(row, 'id') else row[0],
                file_id=row.file_id if hasattr(row, 'file_id') else row[1],
                content=row.content if hasattr(row, 'content') else row[2],
                similarity=float(row.rank if hasattr(row, 'rank') else row[15]),
                chunk_index=row.chunk_index if hasattr(row, 'chunk_index') else row[3] or 0,
                page_number=row.page_number if hasattr(row, 'page_number') else row[4],
                section=row.section if hasattr(row, 'section') else row[5],
                file_name=row.filename if hasattr(row, 'filename') else row[14],
                content_type=row.content_type if hasattr(row, 'content_type') else row[6] or "text",
                image_data=row.image_data if hasattr(row, 'image_data') else row[7],
                image_format=row.image_format if hasattr(row, 'image_format') else row[8],
                caption=row.caption if hasattr(row, 'caption') else row[9],
                description=row.description if hasattr(row, 'description') else row[10],
                metadata=row.chunk_metadata if hasattr(row, 'chunk_metadata') else row[11] or {},
                start_char=row.start_char if hasattr(row, 'start_char') else row[12],
                end_char=row.end_char if hasattr(row, 'end_char') else row[13],
            )
            ranked_results.append(RankedResult(
                chunk=chunk,
                keyword_rank=rank,
            ))

        return ranked_results

    async def _entity_search(
        self,
        entities: List[str],
        case_id: UUID,
        db: AsyncSession,
        k: int = 20,
    ) -> List[RankedResult]:
        """Search for chunks containing extracted entities using exact matching.

        Unlike keyword search which uses stemmed FTS, this method uses ILIKE
        for exact entity matching. This is critical for proper names like
        "The Michaels Companies" that would otherwise match "Michael" (person names).

        Args:
            entities: List of entity strings to search for
            case_id: Case ID to search within
            db: Database session
            k: Number of results

        Returns:
            List of RankedResult with keyword_rank set (for RRF compatibility)
        """
        if not entities:
            return []

        # Generic legal terms that match too many documents
        GENERIC_TERMS = {
            "acquisition agreement", "merger agreement", "purchase agreement",
            "stock purchase agreement", "asset purchase agreement",
            "confidentiality agreement", "non-disclosure agreement", "nda",
            "employment agreement", "service agreement", "license agreement",
            "amendment", "exhibit", "schedule", "section", "article",
        }

        # Filter to meaningful entities:
        # - Skip very short ones (< 4 chars)
        # - Skip generic legal terms
        valid_entities = []
        for e in entities:
            if not e or len(e) < 4:
                continue
            if e.lower() in GENERIC_TERMS:
                continue
            valid_entities.append(e)

        if not valid_entities:
            return []

        # Build OR conditions for ILIKE matching
        # Use parameterized queries for safety
        conditions = []
        match_count_parts = []
        params = {"case_id": str(case_id), "k": k}
        for i, entity in enumerate(valid_entities):
            param_name = f"entity_{i}"
            # Search both chunk content AND filename for entity matches
            conditions.append(f"(dc.content ILIKE :{param_name} OR cf.filename ILIKE :{param_name})")
            # Count how many entities match for ranking (check both content and filename)
            match_count_parts.append(f"CASE WHEN dc.content ILIKE :{param_name} OR cf.filename ILIKE :{param_name} THEN 1 ELSE 0 END")
            params[param_name] = f"%{entity}%"

        where_clause = " OR ".join(conditions)
        match_count_expr = " + ".join(match_count_parts) if match_count_parts else "0"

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
                ({match_count_expr}) as match_count
            FROM document_chunks dc
            JOIN case_files cf ON dc.file_id = cf.id
            WHERE cf.case_id = :case_id
            AND ({where_clause})
            ORDER BY match_count DESC, dc.id
            LIMIT :k
        """)

        try:
            result = await db.execute(sql, params)
            rows = result.fetchall()
        except Exception as e:
            logger.warning(f"Entity search failed: {e}")
            return []

        ranked_results = []
        for rank, row in enumerate(rows):
            # match_count is at index 15 (after filename at 14)
            match_count = row.match_count if hasattr(row, 'match_count') else row[15]
            chunk = RetrievedChunk(
                chunk_id=row.id if hasattr(row, 'id') else row[0],
                file_id=row.file_id if hasattr(row, 'file_id') else row[1],
                content=row.content if hasattr(row, 'content') else row[2],
                similarity=float(match_count),  # Use match_count as similarity
                chunk_index=row.chunk_index if hasattr(row, 'chunk_index') else row[3] or 0,
                page_number=row.page_number if hasattr(row, 'page_number') else row[4],
                section=row.section if hasattr(row, 'section') else row[5],
                file_name=row.filename if hasattr(row, 'filename') else row[14],
                content_type=row.content_type if hasattr(row, 'content_type') else row[6] or "text",
                image_data=row.image_data if hasattr(row, 'image_data') else row[7],
                image_format=row.image_format if hasattr(row, 'image_format') else row[8],
                caption=row.caption if hasattr(row, 'caption') else row[9],
                description=row.description if hasattr(row, 'description') else row[10],
                metadata=row.chunk_metadata if hasattr(row, 'chunk_metadata') else row[11] or {},
                start_char=row.start_char if hasattr(row, 'start_char') else row[12],
                end_char=row.end_char if hasattr(row, 'end_char') else row[13],
            )
            ranked_results.append(RankedResult(
                chunk=chunk,
                keyword_rank=rank,  # Use keyword_rank for RRF compatibility
            ))

        logger.info(f"Entity search found {len(ranked_results)} chunks for entities: {valid_entities}")
        return ranked_results

    async def _entity_file_semantic_search(
        self,
        query_embedding: List[float],
        file_ids: List[UUID],
        case_id: UUID,
        db: AsyncSession,
        k: int = 20,
    ) -> List[RankedResult]:
        """Semantic search restricted to specific files identified by entity matching.

        This is a critical retrieval path that combines the strengths of:
        - Entity search: Identifies the correct FILES containing entity names
        - Semantic search: Finds semantically relevant CHUNKS within those files

        Use case: Query mentions "The Michaels Companies" - entity search finds that file,
        but the relevant clause (e.g., "Section 4.10 Absence of Changes") doesn't mention
        the company name explicitly. This method finds that clause by semantic similarity.

        Args:
            query_embedding: Query embedding vector (or HyDE embedding)
            file_ids: List of file IDs to restrict search to
            case_id: Case ID to search within
            db: Database session
            k: Number of results

        Returns:
            List of RankedResult with semantic_rank set
        """
        if not file_ids:
            return []

        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"
        dims = settings.EMBEDDING_DIMENSIONS

        # Build file_id filter
        file_id_strs = [str(fid) for fid in file_ids]
        # Create array literal for SQL
        file_id_array = "ARRAY[" + ",".join(f"'{fid}'::uuid" for fid in file_id_strs) + "]"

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
            AND dc.file_id = ANY({file_id_array})
            AND dc.embedding IS NOT NULL
            ORDER BY CAST(dc.embedding AS halfvec({dims})) <=> CAST(:embedding AS halfvec({dims}))
            LIMIT :k
        """)

        try:
            result = await db.execute(
                sql,
                {"case_id": str(case_id), "embedding": embedding_str, "k": k}
            )
            rows = result.fetchall()
        except Exception as e:
            logger.warning(f"Entity-file semantic search failed: {e}")
            return []

        ranked_results = []
        for rank, row in enumerate(rows):
            chunk = RetrievedChunk(
                chunk_id=row.id if hasattr(row, 'id') else row[0],
                file_id=row.file_id if hasattr(row, 'file_id') else row[1],
                content=row.content if hasattr(row, 'content') else row[2],
                similarity=float(row.similarity if hasattr(row, 'similarity') else row[15]),
                chunk_index=row.chunk_index if hasattr(row, 'chunk_index') else row[3] or 0,
                page_number=row.page_number if hasattr(row, 'page_number') else row[4],
                section=row.section if hasattr(row, 'section') else row[5],
                file_name=row.filename if hasattr(row, 'filename') else row[14],
                content_type=row.content_type if hasattr(row, 'content_type') else row[6] or "text",
                image_data=row.image_data if hasattr(row, 'image_data') else row[7],
                image_format=row.image_format if hasattr(row, 'image_format') else row[8],
                caption=row.caption if hasattr(row, 'caption') else row[9],
                description=row.description if hasattr(row, 'description') else row[10],
                metadata=row.chunk_metadata if hasattr(row, 'chunk_metadata') else row[11] or {},
                start_char=row.start_char if hasattr(row, 'start_char') else row[12],
                end_char=row.end_char if hasattr(row, 'end_char') else row[13],
            )
            ranked_results.append(RankedResult(
                chunk=chunk,
                semantic_rank=rank,  # Use semantic_rank since this is semantic search
            ))

        logger.info(f"Entity-file semantic search found {len(ranked_results)} chunks in {len(file_ids)} files")
        return ranked_results

    def _merge_multi_query_results(
        self,
        result_lists: List[List[RankedResult]],
    ) -> List[RankedResult]:
        """Merge results from multiple query embeddings.

        For each unique chunk, keeps the best rank across all queries.
        Uses RRF-style scoring to combine results.

        Args:
            result_lists: List of result lists from different queries

        Returns:
            Merged and deduplicated results, sorted by combined score
        """
        if not result_lists:
            return []

        # Track best rank for each chunk across all queries
        chunk_scores: Dict[str, Tuple[float, RankedResult]] = {}

        for query_idx, results in enumerate(result_lists):
            for rank, result in enumerate(results, 1):
                chunk_id = str(result.chunk.chunk_id)
                # RRF-style score: 1/(k + rank)
                score = 1.0 / (self.rrf_k + rank)

                if chunk_id not in chunk_scores:
                    chunk_scores[chunk_id] = (score, result)
                else:
                    # Add to existing score (multi-query boost)
                    existing_score, existing_result = chunk_scores[chunk_id]
                    chunk_scores[chunk_id] = (existing_score + score, existing_result)

        # Sort by combined score (descending) and return
        sorted_results = sorted(
            chunk_scores.values(),
            key=lambda x: x[0],
            reverse=True
        )

        return [result for _, result in sorted_results]

    def _reciprocal_rank_fusion(
        self,
        *result_lists: List[RankedResult],
        entities: Optional[List[str]] = None,
        entity_file_ids: Optional[List[UUID]] = None,
    ) -> List[RankedResult]:
        """Combine multiple ranked lists using Reciprocal Rank Fusion.

        RRF formula: score(d) = Σ 1/(k + rank_i(d))

        This gives higher weight to documents ranked highly across
        multiple retrieval methods.

        Args:
            *result_lists: Variable number of ranked result lists
            entities: Optional list of entities for context
            entity_file_ids: Optional list of file IDs that matched entities

        Returns:
            Fused and sorted list of RankedResult
        """
        scores: Dict[UUID, float] = defaultdict(float)
        chunks: Dict[UUID, RankedResult] = {}
        ranks: Dict[UUID, Dict[str, int]] = defaultdict(dict)

        # Entity boosting disabled - let pure RRF fusion handle ranking
        ENTITY_FILE_BOOST = 1.0   # No boost
        CHUNK_ENTITY_BOOST = 1.0  # No boost

        # Pre-lowercase entities for efficient matching
        entities_lower = [e.lower() for e in (entities or []) if e and len(e) >= 3]

        # Track boosting for logging
        file_boosted_chunks: set = set()
        entity_boosted_chunks: set = set()

        # Process each result list
        for list_idx, results in enumerate(result_lists):
            for rank, result in enumerate(results):
                chunk_id = result.chunk.chunk_id

                # Calculate base RRF score
                rrf_score = 1.0 / (self.rrf_k + rank + 1)

                # Apply file-level boost if chunk belongs to an entity-matched file
                if entity_file_ids and result.chunk.file_id in entity_file_ids:
                    rrf_score *= ENTITY_FILE_BOOST
                    file_boosted_chunks.add(chunk_id)

                # Apply chunk-level boost if chunk content contains entity mentions
                if entities_lower and result.chunk.content:
                    content_lower = result.chunk.content.lower()
                    for entity in entities_lower:
                        if entity in content_lower:
                            rrf_score *= CHUNK_ENTITY_BOOST
                            entity_boosted_chunks.add(chunk_id)
                            break  # Only boost once per chunk

                scores[chunk_id] += rrf_score

                # Track ranks
                if result.semantic_rank is not None:
                    ranks[chunk_id]["semantic"] = result.semantic_rank
                if result.keyword_rank is not None:
                    ranks[chunk_id]["keyword"] = result.keyword_rank

                # Keep the chunk (first occurrence)
                if chunk_id not in chunks:
                    chunks[chunk_id] = result

        # Sort by RRF score
        sorted_ids = sorted(scores.keys(), key=lambda x: -scores[x])

        # Log RRF fusion results with entity boosting details
        logger.info(
            f"RRF fusion: {len(scores)} unique chunks, "
            f"{len(file_boosted_chunks)} file-boosted (x{ENTITY_FILE_BOOST}), "
            f"{len(entity_boosted_chunks)} entity-boosted (x{CHUNK_ENTITY_BOOST})"
        )

        return [
            RankedResult(
                chunk=chunks[cid].chunk,
                semantic_rank=ranks[cid].get("semantic"),
                keyword_rank=ranks[cid].get("keyword"),
                rrf_score=scores[cid],
                rerank_score=None,
            )
            for cid in sorted_ids
        ]

    async def _rerank(
        self,
        query: str,
        candidates: List[RankedResult],
        top_k: int = 5,
    ) -> List[RetrievedChunk]:
        """Rerank candidates using cross-encoder or Gemini fallback.

        Scores each (query, document) pair for relevance.

        Args:
            query: Original query
            candidates: Candidates to rerank
            top_k: Number of final results

        Returns:
            Reranked list of RetrievedChunk
        """
        if not candidates:
            return []

        # Get document texts for reranking
        docs = [c.chunk.content for c in candidates[:self.rerank_candidates]]

        try:
            # Use the reranker module (cross-encoder or Gemini fallback)
            rerank_results = await self.reranker.rerank(query, docs, top_k)

            # Map back to original candidates and update scores
            reranked_chunks = []
            for result in rerank_results:
                idx = result.original_index
                if idx < len(candidates):
                    candidates[idx].rerank_score = result.score
                    # Use rerank score as final similarity (fixes keyword match_count inflation)
                    candidates[idx].chunk.similarity = result.score
                    reranked_chunks.append(candidates[idx].chunk)

            return reranked_chunks

        except Exception as e:
            logger.warning(f"Reranking failed: {e}, retrying with cross-encoder")
            # Retry with cross-encoder fallback
            try:
                from app.services.rag.reranker import CrossEncoderReranker
                fallback_reranker = CrossEncoderReranker()
                rerank_results = await fallback_reranker.rerank(query, docs, top_k)

                reranked_chunks = []
                for result in rerank_results:
                    idx = result.original_index
                    if idx < len(candidates):
                        candidates[idx].rerank_score = result.score
                        candidates[idx].chunk.similarity = result.score
                        reranked_chunks.append(candidates[idx].chunk)
                return reranked_chunks
            except Exception as e2:
                logger.error(f"Cross-encoder fallback also failed: {e2}")
                raise  # Let caller handle - don't silently degrade

    def _build_context(
        self,
        chunks: List[RetrievedChunk],
        legal_refs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Build structured context string from retrieved chunks.

        Formats each chunk with document info, section, content,
        and extracted legal references for better LLM comprehension.

        Args:
            chunks: Retrieved chunks
            legal_refs: Optional dict of normalized citation -> LegalReference data
                        (with summary, title, etc. from database)

        Returns:
            Formatted context string with structured citations
        """
        if not chunks:
            return ""

        from app.services.rag.citation_extractor import CitationExtractor, CitationType
        extractor = CitationExtractor()
        legal_refs = legal_refs or {}

        context_parts = []
        total_statutes = 0
        total_cases = 0
        total_internal = 0

        for i, chunk in enumerate(chunks, 1):
            # Build structured source header
            lines = [f"[SOURCE {i}]"]
            lines.append(f"Document: {chunk.file_name or 'Document'}")

            # Section info
            section_info = []
            if chunk.section:
                section_info.append(chunk.section)
            if chunk.page_number:
                section_info.append(f"Page {chunk.page_number}")
            if section_info:
                lines.append(f"Section: {' | '.join(section_info)}")

            # Content
            lines.append(f"Content:")
            lines.append(chunk.content)

            # Extract and display legal references from content
            citations = extractor.extract_citations(chunk.content)
            if citations:
                # Group by type
                statutes = [c for c in citations if c.citation_type in (CitationType.STATUTE, CitationType.REGULATION)]
                cases = [c for c in citations if c.citation_type == CitationType.CASE_LAW]
                internal_refs = [c for c in citations if c.citation_type == CitationType.INTERNAL]
                definitions = [c for c in citations if c.citation_type == CitationType.DEFINITION]

                # Track totals for logging
                total_statutes += len(statutes)
                total_cases += len(cases)
                total_internal += len(internal_refs)

                if statutes:
                    lines.append(f"Legal References:")
                    for s in statutes[:3]:  # Limit to 3
                        ref_info = legal_refs.get(s.normalized)
                        if ref_info and ref_info.get("summary"):
                            lines.append(f"  • {s.normalized}: {ref_info['summary']}")
                        else:
                            lines.append(f"  • {s.normalized}")

                if cases:
                    lines.append(f"Case Citations:")
                    for c in cases[:3]:
                        ref_info = legal_refs.get(c.normalized)
                        if ref_info:
                            # Display case with court/year if available
                            case_line = f"  • {c.normalized}"
                            if ref_info.get("court"):
                                case_line += f" ({ref_info['court']}"
                                if ref_info.get("year"):
                                    case_line += f", {ref_info['year']}"
                                case_line += ")"
                            if ref_info.get("summary"):
                                case_line += f" - {ref_info['summary'][:100]}..."
                            lines.append(case_line)
                        else:
                            lines.append(f"  • {c.normalized}")

                if internal_refs:
                    lines.append(f"Cross-References:")
                    seen = set()
                    for r in internal_refs:
                        if r.normalized not in seen:
                            lines.append(f"  • {r.normalized}")
                            seen.add(r.normalized)
                            if len(seen) >= 5:
                                break

                if definitions:
                    lines.append(f"Defined Terms:")
                    for d in definitions[:3]:
                        lines.append(f"  • \"{d.normalized}\"")

            context_parts.append("\n".join(lines))

        # Log context assembly summary
        if total_statutes or total_cases or total_internal:
            logger.info(
                f"Context assembled: {len(chunks)} chunks, "
                f"citations: {total_statutes} statutes, {total_cases} cases, {total_internal} internal refs"
            )

        return "\n\n---\n\n".join(context_parts)

    async def _fetch_legal_references(
        self,
        chunks: List[RetrievedChunk],
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """Fetch resolved legal references for citations in chunks.

        Queries the legal_references table for statute, case, and regulation
        citations found in the chunks, returning any available metadata
        (summaries, court info, etc.) from prior indexing or external lookup.

        Args:
            chunks: Retrieved chunks to extract citations from
            db: Database session

        Returns:
            Dict mapping normalized citation -> reference info dict
        """
        from app.services.rag.citation_extractor import CitationExtractor, CitationType

        if not chunks:
            return {}

        # Extract all citations from chunks
        extractor = CitationExtractor()
        all_citations = []
        for chunk in chunks:
            if chunk.content:
                citations = extractor.extract_citations(chunk.content)
                for c in citations:
                    if c.citation_type in (CitationType.STATUTE, CitationType.CASE_LAW, CitationType.REGULATION):
                        all_citations.append(c.normalized)

        if not all_citations:
            return {}

        # Deduplicate
        unique_citations = list(set(all_citations))

        # Query legal_references table
        try:
            sql = text("""
                SELECT citation, source_type, title, court, decision_date, summary, is_verified
                FROM legal_references
                WHERE citation = ANY(:citations)
            """)
            result = await db.execute(sql, {"citations": unique_citations})
            rows = result.fetchall()

            legal_refs = {}
            for row in rows:
                legal_refs[row.citation] = {
                    "source_type": row.source_type,
                    "title": row.title,
                    "court": row.court,
                    "year": row.decision_date.year if row.decision_date else None,
                    "summary": row.summary,
                    "is_verified": row.is_verified,
                }

            if legal_refs:
                logger.info(f"Legal references: resolved {len(legal_refs)} of {len(unique_citations)} citations")

            return legal_refs

        except Exception as e:
            logger.warning(f"Failed to fetch legal references: {e}")
            return {}

    async def _expand_with_citations(
        self,
        chunks: List[RetrievedChunk],
        db: AsyncSession,
        max_related: int = 3,
    ) -> List[RetrievedChunk]:
        """Expand chunks with related content via citation links and document hierarchy.

        For each chunk, find:
        1. Chunks it cites (outgoing citations)
        2. Chunks that cite it (incoming citations)
        3. Nearby chunks in the same file (by chunk_index)
        4. Parent/sibling sections from document structure hierarchy

        This enables multi-hop retrieval through both the citation graph
        and the document structure hierarchy.

        Args:
            chunks: Original retrieved chunks
            db: Database session
            max_related: Max related chunks to add per original chunk

        Returns:
            Expanded list of chunks including related via citations and hierarchy
        """
        if not chunks:
            return chunks

        chunk_ids = [c.chunk_id for c in chunks]
        seen_ids = set(chunk_ids)

        # Query for related chunks via citations AND document structure hierarchy
        sql = text("""
            WITH citation_links AS (
                -- Outgoing citations (chunks that this chunk cites)
                SELECT DISTINCT dc2.id as related_chunk_id,
                       cit.citation_type,
                       'outgoing' as direction
                FROM document_citations cit
                JOIN document_chunks dc1 ON cit.source_chunk_id = dc1.id
                JOIN document_chunks dc2 ON cit.target_chunk_id = dc2.id
                WHERE dc1.id = ANY(:chunk_ids)
                  AND dc2.id IS NOT NULL

                UNION

                -- Incoming citations (chunks that cite this chunk)
                SELECT DISTINCT dc1.id as related_chunk_id,
                       cit.citation_type,
                       'incoming' as direction
                FROM document_citations cit
                JOIN document_chunks dc1 ON cit.source_chunk_id = dc1.id
                JOIN document_chunks dc2 ON cit.target_chunk_id = dc2.id
                WHERE dc2.id = ANY(:chunk_ids)

                UNION

                -- Same-section chunks (nearby in document structure by chunk_index)
                SELECT DISTINCT dc2.id as related_chunk_id,
                       'same_section' as citation_type,
                       'sibling' as direction
                FROM document_chunks dc1
                JOIN document_chunks dc2 ON dc1.file_id = dc2.file_id
                WHERE dc1.id = ANY(:chunk_ids)
                  AND dc2.id != dc1.id
                  AND ABS(dc2.chunk_index - dc1.chunk_index) <= 2

                UNION

                -- Parent sections from document structure hierarchy
                -- Find chunks that are in parent sections of our chunks' sections
                SELECT DISTINCT dc2.id as related_chunk_id,
                       'parent_section' as citation_type,
                       'parent' as direction
                FROM document_chunks dc1
                JOIN document_structure ds_child ON ds_child.file_id = dc1.file_id
                    AND dc1.section ILIKE '%' || ds_child.label || '%'
                JOIN document_structure ds_parent ON ds_child.parent_id = ds_parent.id
                JOIN document_chunks dc2 ON dc2.file_id = ds_parent.file_id
                    AND dc2.section ILIKE '%' || ds_parent.label || '%'
                WHERE dc1.id = ANY(:chunk_ids)
                  AND dc2.id != dc1.id

                UNION

                -- Sibling sections from document structure hierarchy
                -- Find chunks in sibling sections (same parent, same level)
                SELECT DISTINCT dc2.id as related_chunk_id,
                       'sibling_section' as citation_type,
                       'sibling_hierarchy' as direction
                FROM document_chunks dc1
                JOIN document_structure ds1 ON ds1.file_id = dc1.file_id
                    AND dc1.section ILIKE '%' || ds1.label || '%'
                JOIN document_structure ds2 ON ds2.parent_id = ds1.parent_id
                    AND ds2.id != ds1.id
                    AND ds2.level = ds1.level
                JOIN document_chunks dc2 ON dc2.file_id = ds2.file_id
                    AND dc2.section ILIKE '%' || ds2.label || '%'
                WHERE dc1.id = ANY(:chunk_ids)
                  AND dc2.id != dc1.id
            )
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
                cl.citation_type,
                cl.direction,
                0.5 as similarity
            FROM citation_links cl
            JOIN document_chunks dc ON cl.related_chunk_id = dc.id
            JOIN case_files cf ON dc.file_id = cf.id
            WHERE dc.id != ALL(:chunk_ids)
            LIMIT :limit
        """)

        try:
            result = await db.execute(sql, {
                "chunk_ids": chunk_ids,
                "limit": max_related * len(chunks),
            })
            rows = result.fetchall()

            related_chunks = []
            direction_counts: Counter = Counter()
            for row in rows:
                if row.id not in seen_ids:
                    seen_ids.add(row.id)
                    direction_counts[row.direction] += 1
                    chunk = RetrievedChunk(
                        chunk_id=row.id,
                        file_id=row.file_id,
                        file_name=row.filename,
                        content=row.content,
                        chunk_index=row.chunk_index,
                        page_number=row.page_number,
                        section=row.section,
                        content_type=row.content_type or "text",
                        image_data=row.image_data,
                        image_format=row.image_format,
                        caption=row.caption,
                        description=row.description,
                        similarity=row.similarity,
                        start_char=row.start_char,
                        end_char=row.end_char,
                        metadata={
                            "citation_type": row.citation_type,
                            "direction": row.direction,
                            "via": "citation_link",
                        },
                    )
                    related_chunks.append(chunk)

            if related_chunks:
                # Log breakdown by traversal type
                breakdown = ", ".join(f"{k}={v}" for k, v in sorted(direction_counts.items()))
                logger.info(f"Link traversal: added {len(related_chunks)} related chunks ({breakdown})")

            # Return original chunks first, then related
            return chunks + related_chunks[:max_related * 2]

        except Exception as e:
            logger.warning(f"Citation expansion failed: {e}")
            return chunks

    async def search_in_file(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        target_file: str,
        top_k: int = 10,
    ) -> RetrievalResult:
        """Search within a specific file by filename.

        Used by agentic RAG for in-file searches after identifying
        the correct document via entity search.

        Args:
            query: Search query
            case_id: Case ID to search within
            db: Database session
            target_file: Filename or partial filename to search in
            top_k: Number of results to return

        Returns:
            RetrievalResult with chunks from the target file
        """
        try:
            logger.info(f"[In-File Search] Query: {query[:50]}... in file: {target_file}")

            # Step 1: Find file_id(s) matching the target filename
            file_sql = text("""
                SELECT id, filename
                FROM case_files
                WHERE case_id = :case_id
                AND filename ILIKE :pattern
                LIMIT 5
            """)
            result = await db.execute(file_sql, {
                "case_id": str(case_id),
                "pattern": f"%{target_file}%"
            })
            file_rows = result.fetchall()

            if not file_rows:
                logger.warning(f"[In-File Search] No files matching '{target_file}'")
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            file_ids = [row.id for row in file_rows]
            matched_filenames = [row.filename for row in file_rows]
            logger.info(f"[In-File Search] Found {len(file_ids)} matching files: {matched_filenames}")

            # Step 2: Run semantic and keyword searches in parallel
            query_embedding = await self.gemini.embed(query)

            semantic_results, keyword_results = await asyncio.gather(
                self._entity_file_semantic_search(
                    query_embedding=query_embedding,
                    file_ids=file_ids,
                    case_id=case_id,
                    db=db,
                    k=top_k * 3,  # Get more for fusion
                ),
                self._keyword_search_in_files(
                    query=query,
                    file_ids=file_ids,
                    case_id=case_id,
                    db=db,
                    k=top_k * 3,  # Get more for fusion
                ),
            )

            logger.info(f"[In-File Search] Semantic: {len(semantic_results)}, Keyword: {len(keyword_results)} chunks")

            # Step 3: Fuse results using RRF (Reciprocal Rank Fusion)
            # This ensures chunks that match keywords but not semantics still appear
            fused = self._reciprocal_rank_fusion(
                semantic_results,
                keyword_results,
            )

            logger.info(f"[In-File Search] After fusion: {len(fused)} unique chunks")

            if not fused:
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                )

            # Step 4: Skip reranking for in-file search
            # Reranking truncates chunks (4000 chars) which misses content buried deep
            # in large chunks. Since agentic RAG synthesis sees all evidence anyway,
            # reranking adds latency without benefit here.
            final_chunks = [r.chunk for r in fused[:top_k]]

            # Step 5: Context assembly
            legal_refs = await self._fetch_legal_references(final_chunks, db)
            context = self._build_context(final_chunks, legal_refs)

            logger.info(f"[In-File Search] Returning {len(final_chunks)} chunks")

            return RetrievalResult(
                query=query,
                chunks=final_chunks,
                total_found=len(semantic_results),
                context=context,
            )

        except Exception as e:
            logger.error(f"[In-File Search] Error: {e}")
            return RetrievalResult(
                query=query,
                chunks=[],
                total_found=0,
                context="",
            )

    async def _keyword_search_in_files(
        self,
        query: str,
        file_ids: List[UUID],
        case_id: UUID,
        db: AsyncSession,
        k: int = 20,
    ) -> List[RankedResult]:
        """Keyword search within specific files using PostgreSQL full-text search.

        This is critical for finding chunks where the relevant term is buried
        deep within a large chunk that semantic search misses.

        Args:
            query: Search query
            file_ids: List of file IDs to search within
            case_id: Case ID
            db: Database session
            k: Number of results

        Returns:
            List of RankedResult with keyword_rank set
        """
        if not file_ids:
            return []

        # Extract words from query, similar to _keyword_search
        words = []
        cleaned = re.sub(r'["\']|(\bAND\b)|(\bOR\b)|(\bNOT\b)', ' ', query, flags=re.IGNORECASE)
        for word in cleaned.split():
            word = re.sub(r'[^\w]', '', word)
            if word and len(word) > 2:
                words.append(word.lower())

        if not words:
            return []

        # Build OR query for to_tsquery
        tsquery_expr = " | ".join(words)

        # Build file_id IN clause
        file_id_strs = [str(fid) for fid in file_ids]
        file_id_list = ",".join(f"'{fid}'" for fid in file_id_strs)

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
                ts_rank(dc.content_tsv, to_tsquery('english', :query)) as rank
            FROM document_chunks dc
            JOIN case_files cf ON dc.file_id = cf.id
            WHERE cf.case_id = :case_id
            AND dc.file_id IN ({file_id_list})
            AND dc.content_tsv @@ to_tsquery('english', :query)
            ORDER BY rank DESC
            LIMIT :k
        """)

        try:
            result = await db.execute(sql, {
                "case_id": str(case_id),
                "query": tsquery_expr,
                "k": k
            })
            rows = result.fetchall()
        except Exception as e:
            logger.warning(f"[In-File Keyword Search] Failed: {e}")
            return []

        ranked_results = []
        for rank_idx, row in enumerate(rows):
            chunk = RetrievedChunk(
                chunk_id=row.id,
                file_id=row.file_id,
                content=row.content,
                similarity=float(row.rank),
                chunk_index=row.chunk_index or 0,
                page_number=row.page_number,
                section=row.section,
                file_name=row.filename,
                content_type=row.content_type or "text",
                image_data=row.image_data,
                image_format=row.image_format,
                caption=row.caption,
                description=row.description,
                start_char=row.start_char,
                end_char=row.end_char,
            )
            ranked_results.append(RankedResult(
                chunk=chunk,
                keyword_rank=rank_idx + 1,
                semantic_rank=None,
                rerank_score=None,
            ))

        logger.info(f"[In-File Keyword Search] Found {len(ranked_results)} chunks for '{tsquery_expr}'")
        return ranked_results

    async def _fallback_search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: int,
    ) -> RetrievalResult:
        """Fallback to simple semantic search on error.

        Args:
            query: Search query
            case_id: Case ID
            db: Database session
            top_k: Number of results

        Returns:
            RetrievalResult from basic semantic search
        """
        logger.info("Using fallback semantic search...")

        try:
            embedding = await self.gemini.embed(query)
            results = await self._semantic_search(embedding, case_id, db, k=top_k)

            chunks = [r.chunk for r in results]
            legal_refs = await self._fetch_legal_references(chunks, db)
            context = self._build_context(chunks, legal_refs)

            return RetrievalResult(
                query=query,
                chunks=chunks,
                total_found=len(chunks),
                context=context,
            )

        except Exception as e:
            logger.error(f"Fallback search failed: {e}")
            return RetrievalResult(
                query=query,
                chunks=[],
                total_found=0,
                context="",
            )

    async def generate_validated_answer(
        self,
        query: str,
        context: str,
        chunks: Optional[List[RetrievedChunk]] = None,
    ) -> Tuple[str, bool, Optional[str]]:
        """Generate answer and validate it's grounded in context.

        Implements Corrective RAG / Self-RAG pattern.

        Args:
            query: User's question
            context: Retrieved document context
            chunks: Optional chunks for multimodal support

        Returns:
            Tuple of (answer, is_grounded, reason)
        """
        if not context:
            return "No relevant documents found to answer this question.", False, "No context"

        try:
            # Generate answer
            answer_prompt = f"""Based on the following legal document excerpts, answer the question.
Cite specific sources when possible.

DOCUMENT CONTEXT:
{context}

USER QUESTION: {query}

Provide a clear, well-structured answer based only on the information in the documents above.
If the documents don't contain enough information, say so explicitly."""

            answer = await self.gemini.analyze(query, answer_prompt)

            # Validate grounding
            validation_prompt = f"""Evaluate whether this answer is fully supported by the provided context.

ANSWER:
{answer}

CONTEXT (excerpt):
{context[:3000]}...

Reply with JSON:
{{
    "grounded": true/false,
    "confidence": 0.0-1.0,
    "reason": "brief explanation"
}}

Return ONLY valid JSON."""

            validation = await self.gemini.analyze(query, validation_prompt)

            # Parse validation
            text = validation.strip()
            if text.startswith("```"):
                text = text.split("\n", 1)[1].rsplit("```", 1)[0]

            result = json.loads(text)

            is_grounded = result.get("grounded", True)
            reason = result.get("reason", "")

            return answer, is_grounded, reason

        except Exception as e:
            logger.error(f"Answer generation error: {e}")
            return f"Error generating answer: {str(e)}", False, str(e)

    async def search_and_answer(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
        validate: bool = True,
    ) -> Tuple[RetrievalResult, str, bool]:
        """Full pipeline: search, answer, and validate.

        Args:
            query: User's question
            case_id: Case ID
            db: Database session
            top_k: Number of results
            validate: Whether to validate the answer

        Returns:
            Tuple of (RetrievalResult, answer, is_grounded)
        """
        # Search
        result = await self.search(query, case_id, db, top_k)

        # Generate answer
        if validate:
            answer, is_grounded, reason = await self.generate_validated_answer(
                query, result.context, result.chunks
            )
        else:
            answer_prompt = f"Based on this context, answer: {query}\n\nContext:\n{result.context}"
            answer = await self.gemini.analyze(query, answer_prompt)
            is_grounded = True

        return result, answer, is_grounded

    def _chunk_to_dict(self, chunk: RetrievedChunk, ranked: Optional["RankedResult"] = None) -> Dict[str, Any]:
        """Convert a chunk to a dict for logging (excludes embeddings)."""
        # Convert Decimal to float for JSON serialization
        similarity = float(chunk.similarity) if chunk.similarity is not None else None
        result = {
            "chunk_id": str(chunk.chunk_id),
            "file_id": str(chunk.file_id),
            "file_name": chunk.file_name,
            "content": chunk.content,
            "chunk_index": chunk.chunk_index,
            "page_number": chunk.page_number,
            "section": chunk.section,
            "similarity": similarity,
            "content_type": chunk.content_type,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
        }
        if ranked:
            result["semantic_rank"] = ranked.semantic_rank
            result["keyword_rank"] = ranked.keyword_rank
            result["rrf_score"] = float(ranked.rrf_score) if ranked.rrf_score is not None else None
            result["rerank_score"] = float(ranked.rerank_score) if ranked.rerank_score is not None else None
        return result

    async def search_with_trace(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: Optional[int] = None,
    ) -> Tuple[RetrievalResult, PipelineTrace]:
        """Execute search pipeline with full trace for logging.

        Like search(), but also returns detailed trace of all prompts,
        outputs, and thought signatures from each stage.

        Args:
            query: User's search query
            case_id: Case ID to search within
            db: Database session
            top_k: Override final_top_k

        Returns:
            Tuple of (RetrievalResult, PipelineTrace)
        """
        top_k = top_k or self.final_top_k
        trace = PipelineTrace(rrf_k=self.rrf_k)
        total_start = time.time()

        try:
            # Stage 1: Query Understanding with trace
            stage_start = time.time()
            logger.info(f"Stage 1: Query understanding for: {query[:50]}...")

            try:
                trace_result = await self.query_planner.plan_with_trace(query)
                plan = trace_result.plan
                trace.planning_prompt = trace_result.prompt
                trace.planning_output = trace_result.response_text
                trace.planning_thought = trace_result.thought_signature
                
                # Reconstruct plan dict for logging
                trace.search_plan = plan.model_dump() if hasattr(plan, 'model_dump') else plan
            except Exception as e:
                logger.warning(f"Query planning failed: {e}, using defaults")
                plan = SearchPlan.default(query)
                trace.search_plan = {"error": str(e)}

            trace.planning_duration_ms = (time.time() - stage_start) * 1000
            logger.info(f"Query intent: {plan.intent}, entities: {plan.entities}")

            # Stage 2: HyDE with trace
            stage_start = time.time()
            if self.enable_hyde:
                logger.info("Stage 2: Generating HyDE embedding...")
                hyde_prompt = """Write a detailed passage (2-3 paragraphs) that would answer this question.
Include specific facts, legal citations, and terminology as if from a real legal document.
Be authoritative and factual. Do not say "I don't know" - create a plausible answer."""

                try:
                    hyde_result = await self.gemini.analyze_with_trace(plan.hyde_prompt, hyde_prompt)
                    trace.hyde_prompt = hyde_result.prompt
                    trace.hyde_output = hyde_result.text
                    trace.hyde_thought = hyde_result.thought_signature

                    hyde_embedding = await self.gemini.embed(hyde_result.text)
                except Exception as e:
                    logger.warning(f"HyDE generation failed: {e}, using query embedding")
                    trace.hyde_output = f"Error: {e}"
                    hyde_embedding = await self.gemini.embed(plan.semantic_queries[0] if plan.semantic_queries else query)
            else:
                logger.info("Stage 2: Using direct query embedding...")
                trace.hyde_output = "HyDE disabled, using direct query embedding"
                hyde_embedding = await self.gemini.embed(query)

            trace.hyde_duration_ms = (time.time() - stage_start) * 1000

            # Stage 3: Hybrid Retrieval - 4-way parallel search
            # Step 3a: Run entity search first to get file_ids for entity-file semantic search
            stage_start = time.time()
            logger.info("Stage 3: Hybrid retrieval (4-way)...")
            
            # Dynamic K
            dynamic_k = max(plan.retrieval_k * 2, self.semantic_k)
            filters_dict = plan.filters.model_dump() if hasattr(plan.filters, 'model_dump') else plan.filters

            # Run entity search first to identify target files
            entity_values = plan.get_entity_values()
            entity_results = await self._entity_search(entity_values, case_id, db, k=self.keyword_k)

            # Extract unique file_ids from entity results
            entity_file_ids = list(set(r.chunk.file_id for r in entity_results))
            logger.info(f"Entity search found {len(entity_results)} chunks from {len(entity_file_ids)} files")

            # Step 3b: Multi-query semantic search (4 embeddings: HyDE + 3 semantic queries)
            query_embeddings = [hyde_embedding]  # HyDE is always first
            if plan.semantic_queries:
                # Embed up to 3 additional semantic queries in parallel
                additional_embeddings = await asyncio.gather(*[
                    self.gemini.embed(q) for q in plan.semantic_queries[:3]
                ])
                query_embeddings.extend(additional_embeddings)
            logger.info(f"Multi-query semantic: {len(query_embeddings)} query embeddings")
            trace.multi_query_count = len(query_embeddings)

            # Execute parallel searches for all query embeddings
            semantic_tasks = [
                self._semantic_search(emb, case_id, db, k=dynamic_k, filters=filters_dict)
                for emb in query_embeddings
            ]
            entity_file_tasks = [
                self._entity_file_semantic_search(emb, entity_file_ids, case_id, db, k=dynamic_k)
                for emb in query_embeddings
            ]

            all_results = await asyncio.gather(
                *semantic_tasks,
                self._keyword_search(plan.keyword_queries, case_id, db, k=dynamic_k, filters=filters_dict),
                *entity_file_tasks
            )

            # Split results: semantic (N queries), keyword (1), entity-file semantic (N queries)
            n_queries = len(query_embeddings)
            semantic_results_list = all_results[:n_queries]
            keyword_results = all_results[n_queries]
            entity_file_results_list = all_results[n_queries + 1:]

            # Merge multi-query results (deduplicate by chunk_id, keep best rank via RRF)
            semantic_results = self._merge_multi_query_results(semantic_results_list)
            entity_file_semantic_results = self._merge_multi_query_results(entity_file_results_list)

            # Log results (without embeddings)
            trace.semantic_results = [
                self._chunk_to_dict(r.chunk, r) for r in semantic_results
            ]
            trace.keyword_results = [
                self._chunk_to_dict(r.chunk, r) for r in keyword_results
            ]
            trace.entity_results = [
                self._chunk_to_dict(r.chunk, r) for r in entity_results
            ]
            trace.entity_file_semantic_results = [
                self._chunk_to_dict(r.chunk, r) for r in entity_file_semantic_results
            ]
            trace.retrieval_duration_ms = (time.time() - stage_start) * 1000
            logger.info(f"Semantic: {len(semantic_results)}, Keyword: {len(keyword_results)}, "
                       f"Entity: {len(entity_results)}, EntityFileSemantic: {len(entity_file_semantic_results)}")

            # Stage 4: RRF Fusion with entity boosting (4-way fusion)
            stage_start = time.time()
            logger.info(f"Stage 4: RRF fusion (4-way) with entity boosting (entities: {entity_values}, files: {len(entity_file_ids)})...")
            fused = self._reciprocal_rank_fusion(
                semantic_results,
                keyword_results,
                entity_results,
                entity_file_semantic_results,  # Include entity-file semantic results
                entities=entity_values,
                entity_file_ids=entity_file_ids,  # Boost ALL chunks from entity-matched files
            )

            trace.rrf_results = [
                self._chunk_to_dict(r.chunk, r) for r in fused
            ]
            trace.rrf_duration_ms = (time.time() - stage_start) * 1000
            logger.info(f"Fused results: {len(fused)}")

            if not fused:
                trace.total_duration_ms = (time.time() - total_start) * 1000
                return RetrievalResult(
                    query=query,
                    chunks=[],
                    total_found=0,
                    context="",
                ), trace

            # Stage 5: Reranking with trace
            stage_start = time.time()
            if self.enable_reranking and len(fused) > 1:
                logger.info(f"Stage 5: Reranking top {min(len(fused), self.rerank_candidates)} with {type(self.reranker).__name__}...")

                try:
                    # Use the unified reranker (cross-encoder or Gemini fallback)
                    docs = [c.chunk.content for c in fused[:self.rerank_candidates]]
                    rerank_results = await self.reranker.rerank(query, docs, top_k)

                    # Trace info
                    trace.rerank_prompt = f"Reranked {len(docs)} documents using {type(self.reranker).__name__}"
                    trace.rerank_output = f"Top {len(rerank_results)} results reranked"
                    scores = [r.score for r in rerank_results]
                    trace.rerank_scores = scores

                    # Map back to candidates with scores
                    for result in rerank_results:
                        idx = result.original_index
                        if idx < len(fused):
                            fused[idx].rerank_score = result.score

                    # Get final chunks in reranked order
                    final_chunks = []
                    for result in rerank_results:
                        idx = result.original_index
                        if idx < len(fused):
                            final_chunks.append(fused[idx].chunk)

                except Exception as e:
                    logger.warning(f"Reranking failed: {e}, using RRF order")
                    trace.rerank_output = f"Error: {e}"
                    final_chunks = [r.chunk for r in fused[:top_k]]
            else:
                logger.info("Stage 5: Skipping reranking...")
                trace.rerank_output = "Reranking disabled or insufficient results"
                final_chunks = [r.chunk for r in fused[:top_k]]

            trace.rerank_duration_ms = (time.time() - stage_start) * 1000

            # Stage 5.5: Link Traversal (expand via citations)
            stage_start = time.time()
            logger.info("Stage 5.5: Link traversal...")
            final_chunks = await self._expand_with_citations(final_chunks, db, max_related=3)
            trace.link_traversal_duration_ms = (time.time() - stage_start) * 1000

            # Stage 6: Context Assembly (with legal reference resolution)
            stage_start = time.time()
            logger.info("Stage 6: Assembling context...")
            legal_refs = await self._fetch_legal_references(final_chunks, db)
            context = self._build_context(final_chunks, legal_refs)

            trace.final_chunks = [self._chunk_to_dict(c) for c in final_chunks]
            trace.final_context = context
            trace.context_duration_ms = (time.time() - stage_start) * 1000
            trace.total_duration_ms = (time.time() - total_start) * 1000

            return RetrievalResult(
                query=query,
                chunks=final_chunks,
                total_found=len(fused),
                context=context,
            ), trace

        except Exception as e:
            logger.error(f"Enterprise search with trace error: {e}")
            trace.total_duration_ms = (time.time() - total_start) * 1000
            # Fallback to simple semantic search
            fallback_result = await self._fallback_search(query, case_id, db, top_k)
            return fallback_result, trace

    def _get_planning_prompt(self, query: str) -> str:
        """Get the query planning prompt."""
        return f"""Analyze this legal research query and create a search plan.

Query: {query}

Output JSON:
{{
    "intent": "lookup|analysis|comparison|summarize|question",
    "entities": ["extracted entities like dates, names, case numbers"],
    "semantic_queries": ["3-5 semantic search query variations"],
    "keyword_queries": ["exact terms and phrases to search for"],
    "filters": {{
        "document_types": ["motion", "brief", "contract"] or null,
        "date_range": {{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}} or null
    }},
    "needs_images": true or false,
    "hyde_prompt": "Write a detailed passage that would answer: [rephrase query]"
}}

Return only valid JSON, no explanation."""