## Query Planning Prompts

---

### Overview

The Query Planner analyzes user queries and creates structured search plans for the RAG pipeline. It uses Gemini's structured output capabilities with Pydantic schema enforcement.

**Implementation:** `app/services/rag/query_planner.py`

---

### Pydantic Schema

```python
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field


class Entity(BaseModel):
    """Extracted entity from query."""
    type: str = Field(..., description="Type of entity (company, clause_type, etc.)")
    value: str = Field(..., description="The extracted value")


class DateRange(BaseModel):
    """Date range filter with explicit typing."""
    after: Optional[str] = Field(None, description="Start date (YYYY-MM-DD)")
    before: Optional[str] = Field(None, description="End date (YYYY-MM-DD)")


class Filters(BaseModel):
    """Metadata filters for search."""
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
```

---

### System Prompt

```python
QUERY_PLANNER_SYSTEM_PROMPT = """
You are a legal document search planner. Your job is to analyze user queries
and create an optimal search strategy for retrieving relevant legal documents.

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
"""
```

---

### User Prompt Template

```python
QUERY_PLANNER_USER_PROMPT = """
Analyze this query and extract structured search parameters.

User Query: {query}

Extract the following:
1. Intent (clause_lookup, comparison, summarization, analysis, definition, precedent)
2. Entities (companies, concepts, dates)
3. Filters (document type, jurisdiction, parties)
4. Search Queries (semantic variations + exact keywords)
5. HyDE Prompt (description of hypothetical answer passage)
6. Retrieval Strategy (breadth and depth)

AVAILABLE METADATA FILTERS:
- date_range: {"after": "YYYY-MM-DD", "before": "YYYY-MM-DD"}
- doc_type: contract, agreement, amendment, exhibit, filing, memo, policy
- parties: List of company names
- jurisdiction: State or country
- clause_type: termination, indemnification, liability, confidentiality,
               non-compete, assignment, governing_law, force_majeure,
               warranty, insurance, arbitration, ip_ownership

EXAMPLES OF GOOD HYDE PROMPTS (write as if quoting actual contract text):
- For "termination notice period": "Section 8.1 Termination for Convenience.
  Either party may terminate this Agreement upon thirty (30) days prior
  written notice to the other party at the address set forth herein."
- For "liability cap": "Limitation of Liability. In no event shall either
  party's aggregate liability under this Agreement exceed the total fees
  paid by Customer during the twelve (12) months preceding the claim."
- For "governing law": "This Agreement shall be governed by and construed
  in accordance with the laws of the State of Delaware, without regard
  to its conflict of laws principles."

Output must adhere strictly to the JSON schema provided.
"""
```

---

### Complete Implementation

```python
import logging
import re
from typing import Optional, List

from app.config import settings
from app.services.llm.gemini import GeminiClient

logger = logging.getLogger(__name__)


class QueryPlanner:
    """
    Orchestrates the query planning phase of the retrieval pipeline.
    Uses LLM structured output to extract search parameters.
    """

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        self.client = gemini_client or GeminiClient()

    async def plan(self, query: str) -> SearchPlan:
        """
        Analyze the user's query and extract structured search parameters.

        Args:
            query: The raw user query string.

        Returns:
            SearchPlan object with structured parameters.

        Raises:
            QueryPlanningError: If planning fails and no fallback is desired.
        """
        prompt = self._build_planning_prompt(query)

        try:
            # Uses settings.GEMINI_MODEL via GeminiClient
            plan = await self.client.analyze_structured(
                content=query,
                instructions=prompt,
                response_schema=SearchPlan
            )

            # Validate semantic_queries is not empty
            if not plan.semantic_queries:
                raise ValueError("LLM returned empty semantic_queries")

            return self._apply_constraints(plan)

        except Exception as e:
            logger.error(f"Query planning failed: {e}")
            # Fallback uses original query - never empty strings
            return SearchPlan.default(query)

    def _apply_constraints(self, plan: SearchPlan) -> SearchPlan:
        """
        Apply business rules and constraints to the plan.
        """
        # Constrain K based on intent
        K_LIMITS = {
            "clause_lookup": (3, 10),
            "comparison": (10, 20),
            "summarization": (10, 25),
            "analysis": (5, 15),
            "definition": (3, 8),
            "precedent": (10, 20)
        }

        min_k, max_k = K_LIMITS.get(plan.intent, (5, 15))
        constrained_k = max(min_k, min(plan.retrieval_strategy.k, max_k))

        # Auto-set breadth for comparison intents
        BROAD_INTENTS = {"comparison", "summarization", "precedent"}
        breadth = "broad" if plan.intent in BROAD_INTENTS else plan.retrieval_strategy.breadth

        # Create new plan with constrained values
        return plan.model_copy(update={
            "retrieval_strategy": RetrievalStrategy(k=constrained_k, breadth=breadth)
        })

    def _build_planning_prompt(self, query: str) -> str:
        """Constructs the planning prompt for the LLM."""
        return f"""You are a legal document search planner. Analyze the user's query and extract structured search parameters.

User Query: {query}

Extract the following:
1. Intent (clause_lookup, comparison, etc.)
2. Entities (companies, concepts, dates)
3. Filters (document type, jurisdiction, parties)
4. Search Queries (semantic variations + exact keywords)
5. HyDE Prompt (hypothetical answer)
6. Retrieval Strategy (breadth and depth)

Output must adhere strictly to the JSON schema provided."""

    @staticmethod
    def default(query: str) -> SearchPlan:
        """
        Create default plan when LLM planning fails.
        Uses the original query - never empty strings or placeholders.
        """
        # Extract quoted entities
        quoted_entities = re.findall(r'"([^"]+)"', query)
        entities = [Entity(type="party", value=e) for e in quoted_entities if len(e) >= 4]

        return SearchPlan(
            intent="clause_lookup",
            entities=entities,
            semantic_queries=[query],  # Original query, not empty
            keyword_queries=query.split()[:10],
            filters=Filters(),
            needs_images=False,
            hyde_prompt=f"A document passage that answers: {query}",
            retrieval_strategy=RetrievalStrategy(k=10, breadth="narrow"),
        )
```

---

### Configuration

The Query Planner uses the model configured in `.env`:

```bash
# .env
GEMINI_MODEL=gemini-3-pro-preview
GEMINI_TIMEOUT=120
GEMINI_MAX_TOKENS=30000
```

The `GeminiClient` automatically reads from `settings.GEMINI_MODEL`.

---

### Example Outputs

#### Query 1: Specific Lookup

```
User: "What's the termination notice period in our AWS agreement?"

Plan:
{
  "intent": "clause_lookup",

  "entities": [
    {"type": "company", "value": "AWS"},
    {"type": "clause_type", "value": "termination"}
  ],

  "semantic_queries": [
    "termination notice period days AWS",
    "terminate agreement prior written notice",
    "cancellation notification requirement AWS contract"
  ],

  "keyword_queries": ["termination", "notice", "AWS", "30 days", "60 days"],

  "filters": {
    "parties": ["AWS"],
    "clause_type": "termination"
  },

  "needs_images": false,

  "hyde_prompt": "Section 8.1 Termination for Convenience. Either party may terminate this Agreement upon thirty (30) days prior written notice to the other party at the address set forth herein.",

  "retrieval_strategy": {
    "k": 5,
    "breadth": "narrow"
  }
}
```

#### Query 2: Comparison

```
User: "Compare the liability caps across all our cloud vendor agreements from 2024"

Plan:
{
  "intent": "comparison",

  "entities": [
    {"type": "clause_type", "value": "liability cap"},
    {"type": "term", "value": "cloud vendor"}
  ],

  "semantic_queries": [
    "liability cap limitation maximum damages cloud",
    "aggregate liability shall not exceed",
    "limitation of liability ceiling amount",
    "cap on damages vendor agreement"
  ],

  "keyword_queries": ["liability", "cap", "limit", "aggregate", "exceed"],

  "filters": {
    "date_range": {"after": "2024-01-01", "before": "2024-12-31"},
    "doc_type": "agreement",
    "clause_type": "liability"
  },

  "needs_images": false,

  "hyde_prompt": "Limitation of Liability. In no event shall Provider's aggregate liability under this Agreement exceed the total fees paid by Customer during the twelve (12) month period immediately preceding the event giving rise to such liability.",

  "retrieval_strategy": {
    "k": 15,
    "breadth": "broad"
  }
}
```

#### Query 3: Analysis

```
User: "Can we assign the Microsoft license to our subsidiary without consent?"

Plan:
{
  "intent": "analysis",

  "entities": [
    {"type": "company", "value": "Microsoft"},
    {"type": "clause_type", "value": "assignment"},
    {"type": "term", "value": "subsidiary"}
  ],

  "semantic_queries": [
    "assignment subsidiary affiliate consent Microsoft",
    "assign transfer agreement without approval",
    "anti-assignment clause affiliate exception",
    "permitted assignment to related entity"
  ],

  "keyword_queries": ["assignment", "subsidiary", "affiliate", "consent", "Microsoft"],

  "filters": {
    "parties": ["Microsoft"],
    "clause_type": "assignment"
  },

  "needs_images": false,

  "hyde_prompt": "Neither party may assign this Agreement without the prior written consent of the other party, except that either party may assign this Agreement to an affiliate or in connection with a merger, acquisition, or sale of all or substantially all of its assets.",

  "retrieval_strategy": {
    "k": 8,
    "breadth": "narrow"
  }
}
```

---

### Intent Configuration Reference

```python
INTENT_DEFAULTS = {
    "clause_lookup": {
        "k_range": (3, 10),
        "breadth": "narrow",
        "description": "Find specific clause"
    },
    "comparison": {
        "k_range": (10, 20),
        "breadth": "broad",
        "description": "Compare across documents"
    },
    "summarization": {
        "k_range": (10, 25),
        "breadth": "broad",
        "description": "Summarize topic/document"
    },
    "analysis": {
        "k_range": (5, 15),
        "breadth": "narrow",
        "description": "Legal reasoning required"
    },
    "definition": {
        "k_range": (3, 8),
        "breadth": "narrow",
        "description": "Term meaning lookup"
    },
    "precedent": {
        "k_range": (10, 20),
        "breadth": "broad",
        "description": "Find similar language"
    }
}
```

---

### Error Handling

The Query Planner follows fail-fast principles:

1. **LLM Failure**: Falls back to `SearchPlan.default(query)` which uses the original query
2. **Empty Results**: Never uses empty strings or placeholder values
3. **Invalid Schema**: Pydantic validation catches malformed responses
4. **Logging**: All failures are logged with full context

```python
# GOOD: Fallback uses real data
return SearchPlan.default(query)  # Uses original query

# BAD: Never do this
plan.semantic_queries = [""]  # Empty string fallback - WRONG
```
