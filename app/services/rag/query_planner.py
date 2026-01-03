"""
Query Planner - Deep Dive Analysis for Legal Search.

This module implements the "Query Planning Phase - Deep Dive" pattern.
It analyzes user queries to extract structured search parameters using
Gemini's structured output capabilities (Pydantic enforcement).
"""

import logging
import re
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field

from app.services.llm.gemini import GeminiClient

logger = logging.getLogger(__name__)


class Entity(BaseModel):
    """Extracted entity from query."""
    type: str = Field(..., description="Type of entity (company, clause_type, etc.)")
    value: str = Field(..., description="The extracted value")


class DateRange(BaseModel):
    """Date range filter with explicit typing."""
    after: Optional[str] = Field(None, description="Start date (YYYY-MM-DD)")
    before: Optional[str] = Field(None, description="End date (YYYY-MM-DD)")


class Filters(BaseModel):
    """Metadata filters."""
    date_range: Optional[DateRange] = Field(None, description="Date range filter")
    doc_type: Optional[str] = Field(None, description="Document type (contract, motion, etc.)")
    parties: Optional[List[str]] = Field(None, description="List of party names")
    jurisdiction: Optional[str] = Field(None, description="Jurisdiction")
    clause_type: Optional[str] = Field(None, description="Specific clause type")


class RetrievalStrategy(BaseModel):
    """Strategy for retrieval."""
    k: int = Field(10, description="Number of chunks to retrieve")
    breadth: Literal["narrow", "broad"] = Field("narrow", description="Search breadth")


class SearchPlan(BaseModel):
    """Structured search plan derived from query analysis."""
    intent: Literal[
        "clause_lookup", "comparison", "summarization", "analysis", "definition", "precedent"
    ] = Field(..., description="User intent classification")
    
    entities: List[Entity] = Field(default_factory=list, description="Extracted entities")
    
    semantic_queries: List[str] = Field(
        ..., description="3-5 semantic query variations with synonyms"
    )
    
    keyword_queries: List[str] = Field(
        ..., description="Exact keywords for BM25 search"
    )
    
    filters: Filters = Field(default_factory=Filters, description="Metadata filters")
    
    needs_images: bool = Field(False, description="Whether query needs image/visual data")
    
    hyde_prompt: str = Field(
        ..., description="Hypothetical document passage written AS IF quoting from a contract that would answer the query"
    )
    
    retrieval_strategy: RetrievalStrategy = Field(
        default_factory=RetrievalStrategy, description="Retrieval configuration"
    )

    @property
    def retrieval_k(self) -> int:
        """Helper to get k from nested strategy."""
        return self.retrieval_strategy.k
        
    @property
    def retrieval_breadth(self) -> str:
        """Helper to get breadth from nested strategy."""
        return self.retrieval_strategy.breadth

    def get_entity_values(self) -> List[str]:
        """Extract just the entity values for entity search."""
        return [e.value for e in self.entities]

    @classmethod
    def default(cls, query: str) -> "SearchPlan":
        """Create default plan when LLM planning fails."""
        # Extract quoted entities
        quoted_entities = re.findall(r'"([^"]+)"', query)
        entities = [Entity(type="party", value=e) for e in quoted_entities if len(e) >= 4]

        return cls(
            intent="clause_lookup",
            entities=entities,
            semantic_queries=[query],
            keyword_queries=query.split()[:10],
            filters=Filters(),
            needs_images=False,
            hyde_prompt=f"A document passage that answers: {query}",
            retrieval_strategy=RetrievalStrategy(k=10, breadth="narrow"),
        )
        
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchPlan":
        """Backwards compatibility wrapper for from_dict."""
        # Handle flattened retrieval_strategy if present (legacy)
        if "retrieval_strategy" not in data and "retrieval_k" in data:
             data["retrieval_strategy"] = {
                 "k": data.get("retrieval_k", 10),
                 "breadth": data.get("retrieval_breadth", "narrow")
             }
             
        # Handle entities if they are just strings (legacy)
        if data.get("entities") and isinstance(data["entities"][0], str):
            data["entities"] = [{"type": "unknown", "value": e} for e in data["entities"]]
            
        return cls.model_validate(data)


class PlanTrace(BaseModel):
    """Trace of the planning process."""
    plan: SearchPlan
    prompt: str
    response_text: str = ""
    thought_signature: Optional[str] = None


class QueryPlanner:
    """
    Orchestrates the query planning phase of the retrieval pipeline.
    Uses LLM to "think" before searching.
    """

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        self.client = gemini_client or GeminiClient()

    # K limits by intent type
    K_LIMITS = {
        "clause_lookup": (3, 10),
        "comparison": (10, 20),
        "summarization": (10, 25),
        "analysis": (5, 15),
        "definition": (3, 8),
        "precedent": (10, 20),
    }

    # Intents that should always use broad search
    BROAD_INTENTS = {"comparison", "summarization", "precedent"}

    async def plan(self, query: str) -> SearchPlan:
        """
        Analyze the user's query and extract structured search parameters.

        Args:
            query: The raw user query string.

        Returns:
            SearchPlan object with structured parameters.
        """
        prompt = self._build_planning_prompt(query)

        try:
            # Use structured output enforcement
            plan = await self.client.analyze_structured(
                content=query,
                instructions=prompt,
                response_schema=SearchPlan
            )

            # Validate semantic_queries is not empty - fail fast
            if not plan.semantic_queries:
                raise ValueError("LLM returned empty semantic_queries")

            # Apply business rule constraints
            return self._apply_constraints(plan)

        except Exception as e:
            logger.error(f"Query planning failed: {e}")
            return SearchPlan.default(query)

    def _apply_constraints(self, plan: SearchPlan) -> SearchPlan:
        """
        Apply business rules and constraints to the plan.

        - Constrains K based on intent type
        - Auto-sets breadth to 'broad' for comparison-type intents
        """
        # Get K limits for this intent
        min_k, max_k = self.K_LIMITS.get(plan.intent, (5, 15))
        constrained_k = max(min_k, min(plan.retrieval_strategy.k, max_k))

        # Auto-set breadth for comparison intents
        breadth = plan.retrieval_strategy.breadth
        if plan.intent in self.BROAD_INTENTS and breadth == "narrow":
            breadth = "broad"

        # Only update if values changed
        if constrained_k != plan.retrieval_strategy.k or breadth != plan.retrieval_strategy.breadth:
            return plan.model_copy(update={
                "retrieval_strategy": RetrievalStrategy(k=constrained_k, breadth=breadth)
            })

        return plan

    async def plan_with_trace(self, query: str) -> PlanTrace:
        """
        Analyze query with detailed tracing for debugging/logging.

        Returns:
            PlanTrace containing the plan and raw LLM interactions.
        """
        prompt = self._build_planning_prompt(query)

        try:
            # Check if client supports analyze_structured
            if hasattr(self.client, 'analyze_structured'):
                plan = await self.client.analyze_structured(
                    content=query,
                    instructions=prompt,
                    response_schema=SearchPlan
                )

                # Validate semantic_queries is not empty - fail fast
                if not plan.semantic_queries:
                    raise ValueError("LLM returned empty semantic_queries")

                # Apply business rule constraints
                plan = self._apply_constraints(plan)

                return PlanTrace(
                    plan=plan,
                    prompt=prompt,
                    response_text="[Structured JSON Output]",
                )
            else:
                # Fallback - client doesn't support structured output
                return PlanTrace(
                    plan=SearchPlan.default(query),
                    prompt=prompt,
                    response_text="Client does not support structured output"
                )
        except Exception as e:
            logger.error(f"Query planning with trace failed: {e}")
            return PlanTrace(
                plan=SearchPlan.default(query),
                prompt=prompt,
                response_text=str(e)
            )

    def _build_planning_prompt(self, query: str) -> str:
        """
        Constructs the "Deep Dive" prompt for the LLM.
        """
        return f"""You are a legal document search planner. Your job is to analyze user queries and create an optimal search strategy for retrieving relevant legal documents.

You understand:
- Legal terminology and clause types (indemnification, termination, liability, etc.)
- Contract structure (sections, exhibits, schedules, amendments)
- How lawyers phrase questions vs how contracts are written
- When users need specific answers vs broad comparisons

IMPORTANT RULES:
1. Extract EXPLICIT filters only - don't assume metadata not mentioned
2. Generate 3-5 diverse semantic queries using different phrasings
3. HyDE prompt should describe what the ideal answer passage looks like
4. Be conservative with K - don't over-retrieve
5. Choose breadth based on whether user needs comparison or specific lookup

User Query: {query}

Extract the following:
1. Intent (clause_lookup, comparison, summarization, analysis, definition, precedent)
2. Entities (companies, concepts, dates)
3. Filters (document type, jurisdiction, parties)
4. Search Queries (semantic variations + exact keywords)
5. HyDE Prompt (description of hypothetical answer passage)
6. Retrieval Strategy (breadth and depth)

AVAILABLE METADATA FILTERS:
- date_range: {{"after": "YYYY-MM-DD", "before": "YYYY-MM-DD"}}
- doc_type: contract, agreement, amendment, exhibit, filing, memo, policy
- parties: List of company names
- jurisdiction: State or country
- clause_type: termination, indemnification, liability, confidentiality, non-compete, assignment, governing_law, force_majeure, warranty, insurance, arbitration, ip_ownership

EXAMPLES OF GOOD HYDE PROMPTS (write as if quoting actual contract text):
- For "termination notice period": "Section 8.1 Termination for Convenience. Either party may terminate this Agreement upon thirty (30) days prior written notice to the other party at the address set forth herein."
- For "liability cap": "Limitation of Liability. In no event shall either party's aggregate liability under this Agreement exceed the total fees paid by Customer during the twelve (12) months preceding the claim."
- For "governing law": "This Agreement shall be governed by and construed in accordance with the laws of the State of Delaware, without regard to its conflict of laws principles."

Output must adhere strictly to the JSON schema provided."""