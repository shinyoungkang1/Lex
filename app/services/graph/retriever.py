"""
Graph Retriever - Hybrid retrieval combining vectors and graph traversal.

This enables more intelligent retrieval by:
1. Vector search for semantic similarity
2. Graph traversal for relationship-based expansion
3. Re-ranking based on combined signals
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from uuid import UUID
from enum import Enum

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
import numpy as np

from app.services.graph.age_client import AGEClient, GraphConfig
from app.services.graph.queries import CypherQueryBuilder
from app.models.database import DocumentChunk, CaseFile
from app.models.ontology import Contract, Clause, Party, Obligation

logger = logging.getLogger(__name__)


class RetrievalMode(str, Enum):
    """Retrieval strategy modes."""
    VECTOR_ONLY = "vector_only"          # Just vector search
    GRAPH_ONLY = "graph_only"            # Just graph traversal
    HYBRID = "hybrid"                     # Combine both
    GRAPH_ENHANCED = "graph_enhanced"     # Vector search + graph expansion


@dataclass
class GraphRetrievalResult:
    """Result from graph-enhanced retrieval."""
    chunks: List[DocumentChunk]
    graph_context: Dict[str, Any]
    entities: Dict[str, List[Any]]
    score: float = 0.0
    source: str = "hybrid"


@dataclass
class EntityContext:
    """Context from graph entities."""
    contracts: List[Dict[str, Any]] = field(default_factory=list)
    parties: List[Dict[str, Any]] = field(default_factory=list)
    clauses: List[Dict[str, Any]] = field(default_factory=list)
    obligations: List[Dict[str, Any]] = field(default_factory=list)
    legal_refs: List[Dict[str, Any]] = field(default_factory=list)
    relationships: List[Dict[str, Any]] = field(default_factory=list)


class GraphRetriever:
    """
    Retriever that combines vector search with graph traversal.

    Strategies:
    1. Vector search finds relevant document chunks
    2. Extract entities from chunks
    3. Traverse graph to find related entities
    4. Optionally retrieve additional context from related entities
    """

    def __init__(
        self,
        client: Optional[AGEClient] = None,
        vector_weight: float = 0.7,
        graph_weight: float = 0.3,
    ):
        """Initialize the graph retriever.

        Args:
            client: AGE client instance
            vector_weight: Weight for vector similarity (0-1)
            graph_weight: Weight for graph relevance (0-1)
        """
        self.client = client or AGEClient()
        self.vector_weight = vector_weight
        self.graph_weight = graph_weight
        self.query_builder = CypherQueryBuilder()

    async def retrieve(
        self,
        query: str,
        query_embedding: List[float],
        case_id: UUID,
        db: AsyncSession,
        mode: RetrievalMode = RetrievalMode.HYBRID,
        top_k: int = 10,
        expand_graph: bool = True,
    ) -> GraphRetrievalResult:
        """
        Retrieve relevant content using hybrid search.

        Args:
            query: User query text
            query_embedding: Query embedding vector
            case_id: Case to search within
            db: Database session
            mode: Retrieval strategy
            top_k: Number of results
            expand_graph: Whether to expand via graph

        Returns:
            GraphRetrievalResult with chunks and context
        """
        if mode == RetrievalMode.VECTOR_ONLY:
            return await self._vector_search(
                query_embedding, case_id, db, top_k
            )

        elif mode == RetrievalMode.GRAPH_ONLY:
            return await self._graph_search(query, case_id, db, top_k)

        elif mode == RetrievalMode.GRAPH_ENHANCED:
            # Vector search + graph expansion
            vector_result = await self._vector_search(
                query_embedding, case_id, db, top_k
            )

            if expand_graph:
                # Expand results via graph
                expanded = await self._expand_via_graph(
                    vector_result.chunks, db
                )
                vector_result.graph_context = expanded
                vector_result.source = "graph_enhanced"

            return vector_result

        else:  # HYBRID
            return await self._hybrid_search(
                query, query_embedding, case_id, db, top_k
            )

    async def _vector_search(
        self,
        query_embedding: List[float],
        case_id: UUID,
        db: AsyncSession,
        top_k: int,
    ) -> GraphRetrievalResult:
        """Perform vector-only search."""
        # Get all chunks for the case
        result = await db.execute(
            select(DocumentChunk, CaseFile)
            .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
            .where(CaseFile.case_id == case_id)
            .where(DocumentChunk.embedding.isnot(None))
        )
        rows = result.all()

        # Score chunks by similarity
        query_vec = np.array(query_embedding)
        scored_chunks = []

        for chunk, file in rows:
            if chunk.embedding:
                chunk_vec = np.array(chunk.embedding)
                similarity = self._cosine_similarity(query_vec, chunk_vec)
                scored_chunks.append((chunk, similarity))

        # Sort and take top k
        scored_chunks.sort(key=lambda x: x[1], reverse=True)
        top_chunks = [chunk for chunk, _ in scored_chunks[:top_k]]

        avg_score = np.mean([s for _, s in scored_chunks[:top_k]]) if scored_chunks else 0.0

        return GraphRetrievalResult(
            chunks=top_chunks,
            graph_context={},
            entities={},
            score=float(avg_score),
            source="vector"
        )

    async def _graph_search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        top_k: int,
    ) -> GraphRetrievalResult:
        """Perform graph-based search."""
        # Extract potential entity mentions from query
        entities = await self._extract_query_entities(query, db)

        graph_results = []
        entity_context = EntityContext()

        # Search for parties mentioned
        for party_name in entities.get("parties", []):
            query_result = CypherQueryBuilder.find_party_contracts(party_name)
            results = await self.client.execute_cypher(
                db,
                query_result.cypher,
                query_result.params,
                query_result.return_columns,
            )
            entity_context.parties.extend(results)

            # Get party obligations
            query_result = CypherQueryBuilder.find_party_obligations(party_name)
            results = await self.client.execute_cypher(
                db,
                query_result.cypher,
                query_result.params,
                query_result.return_columns,
            )
            entity_context.obligations.extend(results)

        # Search for clause types mentioned
        for clause_type in entities.get("clause_types", []):
            query_result = CypherQueryBuilder.find_contracts_by_clause_type(clause_type)
            results = await self.client.execute_cypher(
                db,
                query_result.cypher,
                query_result.params,
                query_result.return_columns,
            )
            entity_context.clauses.extend(results)

        # Get document chunks for found contracts
        contract_ids = set()
        for contract in entity_context.contracts:
            if "contract_id" in contract:
                contract_ids.add(contract["contract_id"])

        chunks = []
        if contract_ids:
            result = await db.execute(
                select(DocumentChunk, CaseFile)
                .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
                .where(CaseFile.case_id == case_id)
            )
            rows = result.all()

            # Filter to relevant contracts (simplified - would need contract->file mapping)
            chunks = [chunk for chunk, _ in rows[:top_k]]

        return GraphRetrievalResult(
            chunks=chunks,
            graph_context={
                "parties": entity_context.parties,
                "clauses": entity_context.clauses,
                "obligations": entity_context.obligations,
            },
            entities=entities,
            score=0.5,  # Graph doesn't have similarity score
            source="graph"
        )

    async def _hybrid_search(
        self,
        query: str,
        query_embedding: List[float],
        case_id: UUID,
        db: AsyncSession,
        top_k: int,
    ) -> GraphRetrievalResult:
        """Combine vector and graph search."""
        # Get vector results
        vector_result = await self._vector_search(
            query_embedding, case_id, db, top_k * 2  # Get more for re-ranking
        )

        # Get graph context
        graph_result = await self._graph_search(query, case_id, db, top_k)

        # Combine and re-rank
        # Boost chunks that are related to entities found in graph
        chunk_scores = {}
        for i, chunk in enumerate(vector_result.chunks):
            base_score = 1.0 - (i / len(vector_result.chunks))  # Position-based
            chunk_scores[chunk.id] = base_score * self.vector_weight

        # Add graph boost for related chunks
        for entity_type, entities in graph_result.graph_context.items():
            for entity in entities:
                # Boost chunks on same page as entity mentions
                # (simplified - would need better entity-to-chunk mapping)
                pass

        # Re-sort by combined score
        final_chunks = sorted(
            vector_result.chunks,
            key=lambda c: chunk_scores.get(c.id, 0),
            reverse=True
        )[:top_k]

        return GraphRetrievalResult(
            chunks=final_chunks,
            graph_context=graph_result.graph_context,
            entities=graph_result.entities,
            score=vector_result.score,
            source="hybrid"
        )

    async def _expand_via_graph(
        self,
        chunks: List[DocumentChunk],
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """Expand chunk results by traversing the graph."""
        context = {
            "related_contracts": [],
            "related_parties": [],
            "related_clauses": [],
            "related_obligations": [],
        }

        # Find contracts associated with the file
        file_ids = set(chunk.file_id for chunk in chunks)

        for file_id in file_ids:
            # Find contracts for this file
            result = await db.execute(
                select(Contract).where(Contract.file_id == file_id)
            )
            contracts = result.scalars().all()

            for contract in contracts:
                # Get full contract graph
                query_result = CypherQueryBuilder.get_contract_graph(str(contract.id))
                try:
                    graph_data = await self.client.execute_cypher(
                        db,
                        query_result.cypher,
                        query_result.params,
                        query_result.return_columns,
                    )
                    if graph_data:
                        context["related_contracts"].append(graph_data[0])
                except Exception as e:
                    logger.warning(f"Graph expansion failed: {e}")

        return context

    async def _extract_query_entities(
        self,
        query: str,
        db: AsyncSession,
    ) -> Dict[str, List[str]]:
        """Extract potential entity references from query."""
        entities = {
            "parties": [],
            "clause_types": [],
            "dates": [],
        }

        # Simple keyword matching (would use NER in production)
        query_lower = query.lower()

        # Check for party names in database
        result = await db.execute(select(Party.name))
        party_names = result.scalars().all()

        for name in party_names:
            if name.lower() in query_lower:
                entities["parties"].append(name)

        # Check for clause type keywords
        clause_keywords = {
            "indemnification": "indemnification",
            "indemnity": "indemnification",
            "liability": "limitation_of_liability",
            "limitation": "limitation_of_liability",
            "termination": "termination",
            "terminate": "termination",
            "confidential": "confidentiality",
            "nda": "confidentiality",
            "ip": "ip_assignment",
            "intellectual property": "ip_assignment",
            "non-compete": "non_compete",
            "compete": "non_compete",
            "exclusive": "exclusivity",
            "warranty": "warranty",
            "warranties": "warranty",
        }

        for keyword, clause_type in clause_keywords.items():
            if keyword in query_lower:
                if clause_type not in entities["clause_types"]:
                    entities["clause_types"].append(clause_type)

        return entities

    def _cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors."""
        dot = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a > 0 and norm_b > 0:
            return float(dot / (norm_a * norm_b))
        return 0.0

    # ─────────────────────────────────────────────────────────────────────────
    # Specialized Retrieval Methods
    # ─────────────────────────────────────────────────────────────────────────

    async def get_party_context(
        self,
        party_name: str,
        db: AsyncSession,
    ) -> EntityContext:
        """Get full context for a party."""
        context = EntityContext()

        # Get contracts
        query = CypherQueryBuilder.find_party_contracts(party_name)
        context.contracts = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        # Get obligations
        query = CypherQueryBuilder.find_party_obligations(party_name)
        context.obligations = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        # Get related parties
        query = CypherQueryBuilder.find_related_parties(party_name)
        context.parties = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        return context

    async def get_contract_context(
        self,
        contract_id: str,
        db: AsyncSession,
    ) -> EntityContext:
        """Get full context for a contract."""
        context = EntityContext()

        # Get full graph
        query = CypherQueryBuilder.get_contract_graph(contract_id)
        results = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        if results:
            data = results[0]
            context.contracts = [data.get("c", {})]
            context.parties = data.get("parties", [])
            context.clauses = data.get("clauses", [])
            context.obligations = data.get("obligations", [])
            context.legal_refs = data.get("legal_refs", [])

        # Get similar contracts
        query = CypherQueryBuilder.find_similar_contracts(contract_id)
        similar = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )
        context.relationships = similar

        return context

    async def get_clause_analysis(
        self,
        clause_category: str,
        db: AsyncSession,
    ) -> Dict[str, Any]:
        """Get analysis of a clause type across contracts."""
        # Get pattern analysis
        query = CypherQueryBuilder.compare_clause_patterns(clause_category)
        patterns = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        # Get high risk instances
        query = CypherQueryBuilder.find_high_risk_clauses("high")
        high_risk = await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )

        # Filter to this category
        category_risks = [
            r for r in high_risk
            if r.get("clause_type") == clause_category
        ]

        return {
            "patterns": patterns,
            "high_risk_instances": category_risks,
            "total_instances": sum(p.get("count", 0) for p in patterns),
        }

    async def get_upcoming_obligations(
        self,
        days: int,
        db: AsyncSession,
    ) -> List[Dict[str, Any]]:
        """Get obligations with upcoming deadlines."""
        query = CypherQueryBuilder.find_upcoming_deadlines(days)
        return await self.client.execute_cypher(
            db, query.cypher, query.params, query.return_columns
        )
