# Enterprise Retriever

Production-grade hybrid retrieval pipeline with HyDE, RRF fusion, and reranking.

## Location

`app/services/rag/enterprise_retriever.py`

---

## Overview

The EnterpriseRetriever implements:
- **Query Understanding** - LLM-based search planning
- **HyDE** - Hypothetical Document Embedding
- **Hybrid Search** - Semantic + keyword (BM25) retrieval
- **RRF** - Reciprocal Rank Fusion
- **Reranking** - Gemini cross-encoder scoring
- **Self-Validation** - Corrective RAG grounding check

---

## Pipeline Stages

```
Query
  │
  ▼
┌─────────────────────────────────────┐
│ Stage 1: Query Understanding        │
│ LLM analyzes intent, extracts       │
│ entities, plans search strategies   │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│ Stage 2: HyDE                       │
│ Generate hypothetical document,     │
│ embed that instead of query         │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│ Stage 3: Hybrid Retrieval           │
│ Parallel semantic + keyword search  │
│                                     │
│  ┌───────────┐    ┌───────────┐    │
│  │ Semantic  │    │  Keyword  │    │
│  │ (pgvector)│    │   (BM25)  │    │
│  └─────┬─────┘    └─────┬─────┘    │
│        └───────┬────────┘          │
└────────────────┼────────────────────┘
                 ▼
┌─────────────────────────────────────┐
│ Stage 4: RRF Fusion                 │
│ score = Σ 1/(k + rank_i)           │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│ Stage 5: Reranking                  │
│ Gemini scores (query, doc) pairs    │
└─────────────────────────────────────┘
  │
  ▼
┌─────────────────────────────────────┐
│ Stage 6: Context Assembly           │
│ Build formatted context with cites  │
└─────────────────────────────────────┘
  │
  ▼
RetrievalResult
```

---

## Data Classes

### SearchPlan

```python
@dataclass
class SearchPlan:
    intent: str  # lookup, analysis, comparison, summarize, question
    entities: List[str]  # Dates, names, case numbers
    semantic_queries: List[str]  # Queries for embedding search
    keyword_queries: List[str]  # Keywords for BM25 search
    filters: Dict[str, Any]  # Metadata filters
    needs_images: bool  # Whether to prioritize image chunks
    hyde_prompt: str  # Prompt to generate hypothetical document

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "SearchPlan": ...

    @classmethod
    def default(cls, query: str) -> "SearchPlan": ...
```

### RankedResult

```python
@dataclass
class RankedResult:
    chunk: RetrievedChunk
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None
```

---

## EnterpriseRetriever Class

### Constructor

```python
def __init__(
    self,
    gemini_client: Optional[GeminiClient] = None,
    rrf_k: int = 60,
    semantic_k: int = 20,
    keyword_k: int = 20,
    rerank_candidates: int = 40,
    final_top_k: int = 5,
    enable_hyde: bool = True,
    enable_reranking: bool = True,
):
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gemini_client` | `None` | Gemini client for LLM calls |
| `rrf_k` | `60` | RRF constant (higher = less weight to top ranks) |
| `semantic_k` | `20` | Number of semantic search results |
| `keyword_k` | `20` | Number of keyword search results |
| `rerank_candidates` | `40` | Candidates to pass to reranker |
| `final_top_k` | `5` | Final number of results |
| `enable_hyde` | `True` | Whether to use HyDE |
| `enable_reranking` | `True` | Whether to use reranking |

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `search(query, case_id, db, top_k)` | `RetrievalResult` | Full pipeline |
| `search_and_answer(query, case_id, db, validate)` | `Tuple[RetrievalResult, str, bool]` | Search + answer + validation |
| `generate_validated_answer(query, context, chunks)` | `Tuple[str, bool, str]` | Corrective RAG |

---

## Stage Details

### Stage 1: Query Understanding

```python
async def _plan_query(self, query: str) -> SearchPlan:
```

LLM analyzes query and outputs:

```json
{
    "intent": "analysis",
    "entities": ["ABC Corp", "2024-01-15", "Section 5.2"],
    "semantic_queries": [
        "indemnification obligations in the contract",
        "liability protections for ABC Corp",
        "hold harmless provisions"
    ],
    "keyword_queries": ["indemnif", "liability", "ABC Corp"],
    "filters": {
        "document_types": ["contract"],
        "date_range": null
    },
    "needs_images": false,
    "hyde_prompt": "Write a passage that would answer: What are the indemnification obligations?"
}
```

### Stage 2: HyDE

```python
async def _generate_hyde_embedding(self, plan: SearchPlan) -> List[float]:
```

**Why HyDE works:**
1. User queries are questions
2. Documents contain answers
3. Questions and answers have different embeddings
4. Generate a hypothetical answer, embed that instead
5. The answer embedding matches document embeddings better

**Example:**
- Query: "What are the payment terms?"
- HyDE generates: "Payment shall be made within 30 days of invoice receipt. All payments are due in USD. Late payments incur 1.5% monthly interest..."
- This hypothetical answer embeds closer to actual payment term clauses

### Stage 3: Hybrid Search

```python
async def _semantic_search(embedding, case_id, db, k) -> List[RankedResult]:
async def _keyword_search(queries, case_id, db, k) -> List[RankedResult]:
```

**Semantic Search:**
- pgvector KNN with halfvec (dimension via `EMBEDDING_DIMENSIONS`)
- Cosine similarity scoring

**Keyword Search:**
- PostgreSQL full-text search with tsvector
- BM25-style ranking with `ts_rank_cd`

```sql
SELECT ...,
    ts_rank_cd(dc.content_tsv, plainto_tsquery('english', :query)) as rank
FROM document_chunks dc
WHERE dc.content_tsv @@ plainto_tsquery('english', :query)
ORDER BY rank DESC
```

### Stage 4: RRF Fusion

```python
def _reciprocal_rank_fusion(*result_lists) -> List[RankedResult]:
```

**Formula:**
```
score(doc) = Σ 1/(k + rank_i(doc))
```

**Example with k=60:**
| Doc | Semantic Rank | Keyword Rank | RRF Score |
|-----|---------------|--------------|-----------|
| A | 1 | 3 | 1/61 + 1/63 = 0.0164 + 0.0159 = 0.0323 |
| B | 2 | 1 | 1/62 + 1/61 = 0.0161 + 0.0164 = 0.0325 |
| C | 3 | - | 1/63 = 0.0159 |

Doc B wins because it ranks well in both systems.

### Stage 5: Reranking

```python
async def _rerank(query, candidates, top_k) -> List[RetrievedChunk]:
```

Gemini scores each (query, document) pair:

```
Rate relevance 0-10:
10 = perfectly answers query
5 = somewhat relevant
0 = irrelevant

Query: What are the payment terms?

[DOC 1] Payment shall be made within 30 days...
[DOC 2] The parties agree to indemnify...
[DOC 3] All invoices must include the contract number...
```

Output: `[9, 2, 7]`

### Stage 6: Context Assembly

```python
def _build_context(chunks) -> str:
```

Formats chunks with citations for LLM context.

---

## Self-Validation (Corrective RAG)

```python
async def generate_validated_answer(
    self,
    query: str,
    context: str,
    chunks: Optional[List[RetrievedChunk]] = None,
) -> Tuple[str, bool, Optional[str]]:
```

**Process:**
1. Generate answer from context
2. Validate answer is grounded in context
3. Return (answer, is_grounded, reason)

**Validation Output:**
```json
{
    "grounded": true,
    "confidence": 0.85,
    "reason": "All claims are supported by the provided contract excerpts"
}
```

---

## Usage Examples

### Basic Enterprise Search

```python
from app.services.rag.enterprise_retriever import EnterpriseRetriever

retriever = EnterpriseRetriever(
    rrf_k=60,
    enable_hyde=True,
    enable_reranking=True,
)

result = await retriever.search(
    query="What are the termination conditions?",
    case_id=case_id,
    db=db,
    top_k=5,
)

print(f"Found {result.total_found} candidates, returned {len(result.chunks)}")
print(result.context)
```

### Search with Validated Answer

```python
result, answer, is_grounded = await retriever.search_and_answer(
    query="Who is responsible for insurance?",
    case_id=case_id,
    db=db,
    validate=True,
)

if is_grounded:
    print("Answer (validated):", answer)
else:
    print("Warning: Answer may not be fully supported by documents")
    print("Answer:", answer)
```

### Custom Configuration

```python
# Fast mode - skip HyDE and reranking
fast_retriever = EnterpriseRetriever(
    enable_hyde=False,
    enable_reranking=False,
    semantic_k=10,
    keyword_k=10,
    final_top_k=5,
)

# High precision mode
precise_retriever = EnterpriseRetriever(
    semantic_k=50,
    keyword_k=50,
    rerank_candidates=100,
    final_top_k=10,
)
```

---

## Configuration

Settings in `app/config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `RRF_K` | `60` | RRF constant |
| `SEMANTIC_K` | `20` | Semantic search results |
| `KEYWORD_K` | `20` | Keyword search results |
| `RERANK_CANDIDATES` | `40` | Candidates to rerank |
| `FINAL_TOP_K` | `5` | Final results |
| `ENABLE_HYDE` | `True` | Enable HyDE |
| `ENABLE_RERANKING` | `True` | Enable reranking |
| `ENABLE_ENTERPRISE_RAG` | `True` | Use enterprise pipeline |

---

## Fallback Behavior

On error, falls back to simple semantic search:

```python
async def _fallback_search(query, case_id, db, top_k) -> RetrievalResult:
    embedding = await self.gemini.embed(query)
    results = await self._semantic_search(embedding, case_id, db, k=top_k)
    return RetrievalResult(...)
```

---

## Related

- [Retriever](./retriever.md) - Basic retriever
- [Indexer](./indexer.md) - Document indexing
- [Multimodal](./multimodal.md) - Image search
- [Agentic RAG](./agentic-rag.md) - Hypothesis-driven loop
