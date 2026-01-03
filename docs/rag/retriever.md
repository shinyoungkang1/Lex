# Document Retriever

Basic retriever for document chunks using pgvector KNN search.

## Location

`app/services/rag/retriever.py`

---

## Overview

The DocumentRetriever provides:
- **KNN Search** - pgvector cosine similarity search
- **Query Expansion** - LLM-generated query variations
- **Multi-query Retrieval** - Combine results from multiple queries
- **Answer Generation** - Generate answers from retrieved context
- **Smart Search** - Auto-selects basic or enterprise pipeline

---

## Data Classes

### RetrievedChunk

```python
@dataclass
class RetrievedChunk:
    chunk_id: UUID
    file_id: UUID
    content: str
    similarity: float
    chunk_index: int = 0
    page_number: Optional[int] = None
    section: Optional[str] = None
    file_name: Optional[str] = None
    content_type: str = "text"  # text, image, table, chart
    image_data: Optional[bytes] = None
    image_format: Optional[str] = None
    caption: Optional[str] = None
    description: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### RetrievalResult

```python
@dataclass
class RetrievalResult:
    query: str
    chunks: List[RetrievedChunk]
    total_found: int
    context: str  # Combined context for LLM

    @property
    def has_results(self) -> bool:
        return len(self.chunks) > 0
```

---

## DocumentRetriever Class

### Constructor

```python
def __init__(
    self,
    gemini_client: Optional[GeminiClient] = None,
    top_k: int = 5,
    similarity_threshold: float = 0.3,
):
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gemini_client` | `None` | Gemini client (auto-created if None) |
| `top_k` | `5` | Number of results to return |
| `similarity_threshold` | `0.3` | Minimum similarity score |

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `retrieve(query, case_id, db, top_k)` | `RetrievalResult` | Basic KNN search |
| `retrieve_by_file(query, file_id, db)` | `RetrievalResult` | Search within file |
| `retrieve_multi_query(queries, case_id, db)` | `RetrievalResult` | Search with multiple queries |
| `expand_query(query)` | `List[str]` | Generate query variations |
| `hybrid_retrieve(query, case_id, db, use_expansion)` | `RetrievalResult` | Retrieval with expansion |
| `generate_answer(query, context, chunks)` | `str` | Generate answer from context |
| `search_and_answer(query, case_id, db)` | `Tuple[RetrievalResult, str]` | Full RAG pipeline |
| `enterprise_search(query, case_id, db)` | `RetrievalResult` | Use enterprise pipeline |
| `smart_search(query, case_id, db)` | `RetrievalResult` | Auto-select pipeline |

---

## Retrieval Methods

### Basic Retrieve

```python
async def retrieve(
    self,
    query: str,
    case_id: UUID,
    db: AsyncSession,
    top_k: Optional[int] = None,
) -> RetrievalResult:
```

Uses pgvector KNN with halfvec cast (dimension via `EMBEDDING_DIMENSIONS` setting):

```sql
-- Dimension configured via settings.EMBEDDING_DIMENSIONS
SELECT
    dc.id, dc.file_id, dc.content, ...,
    1 - (CAST(dc.embedding AS halfvec({dims})) <=>
         CAST(:embedding AS halfvec({dims}))) as similarity
FROM document_chunks dc
JOIN case_files cf ON dc.file_id = cf.id
WHERE cf.case_id = :case_id
AND dc.embedding IS NOT NULL
ORDER BY ... <=> ...
LIMIT :top_k
```

### Retrieve by File

```python
async def retrieve_by_file(
    self,
    query: str,
    file_id: UUID,
    db: AsyncSession,
) -> RetrievalResult:
```

Restricts search to a specific file.

### Multi-Query Retrieve

```python
async def retrieve_multi_query(
    self,
    queries: List[str],
    case_id: UUID,
    db: AsyncSession,
) -> RetrievalResult:
```

**Process:**
1. Run separate retrieval for each query
2. Deduplicate chunks by ID
3. Keep highest similarity for duplicates
4. Sort and take top k

---

## Query Expansion

### expand_query

```python
async def expand_query(self, query: str) -> List[str]:
```

Uses Gemini to generate alternative phrasings:

```
Original query: What are the indemnification obligations?

Variations:
1. What indemnification duties exist in this contract?
2. Which party must indemnify the other?
3. What are the hold harmless provisions?
```

### hybrid_retrieve

```python
async def hybrid_retrieve(
    self,
    query: str,
    case_id: UUID,
    db: AsyncSession,
    use_expansion: bool = True,
) -> RetrievalResult:
```

Combines query expansion with multi-query retrieval.

---

## Answer Generation

### generate_answer

```python
async def generate_answer(
    self,
    query: str,
    context: str,
    chunks: Optional[List[RetrievedChunk]] = None,
) -> str:
```

**Features:**
- Uses text-only or multimodal Gemini based on chunk types
- Image chunks trigger `analyze_with_images()` for vision model
- Cites specific sources in response

### search_and_answer

```python
async def search_and_answer(
    self,
    query: str,
    case_id: UUID,
    db: AsyncSession,
    top_k: Optional[int] = None,
) -> tuple[RetrievalResult, str]:
```

Full RAG pipeline: retrieve + generate answer.

---

## Enterprise Integration

### enterprise_search

```python
async def enterprise_search(
    self,
    query: str,
    case_id: UUID,
    db: AsyncSession,
    top_k: Optional[int] = None,
) -> RetrievalResult:
```

Uses EnterpriseRetriever with full pipeline:
- Query understanding
- HyDE
- Hybrid search (semantic + BM25)
- RRF fusion
- Reranking

### smart_search

```python
async def smart_search(
    self,
    query: str,
    case_id: UUID,
    db: AsyncSession,
    top_k: Optional[int] = None,
) -> RetrievalResult:
```

Auto-selects based on `settings.ENABLE_ENTERPRISE_RAG`:
- `True` → enterprise_search()
- `False` → retrieve()

---

## Context Building

```python
def _build_context(self, chunks: List[RetrievedChunk]) -> str:
```

Formats chunks with citations:

```
[Source 1: Contract.pdf, Page 5, Section 2.3] (Relevance: 0.87)
The indemnifying party shall defend, indemnify, and hold harmless...

---

[Source 2: Contract.pdf, Page 8, Section 4.1] (Relevance: 0.72)
All indemnification obligations shall survive termination...
```

---

## Usage Examples

### Basic Retrieval

```python
from app.services.rag.retriever import DocumentRetriever

retriever = DocumentRetriever(top_k=10, similarity_threshold=0.4)

result = await retriever.retrieve(
    query="What are the payment terms?",
    case_id=case_id,
    db=db,
)

print(f"Found {result.total_found} chunks")
for chunk in result.chunks:
    print(f"- {chunk.file_name}, Page {chunk.page_number}: {chunk.similarity:.2f}")
```

### RAG Q&A

```python
result, answer = await retriever.search_and_answer(
    query="What happens if the contract is terminated early?",
    case_id=case_id,
    db=db,
    top_k=5,
)

print(f"Answer based on {result.total_found} sources:")
print(answer)
```

### Query Expansion

```python
queries = await retriever.expand_query("force majeure clause")
# ['force majeure clause',
#  'act of god provisions',
#  'unforeseeable circumstances exemption',
#  'extraordinary event liability waiver']

result = await retriever.retrieve_multi_query(queries, case_id, db)
```

### File-Specific Search

```python
result = await retriever.retrieve_by_file(
    query="payment schedule",
    file_id=file_id,
    db=db,
)
```

### Smart Search (Auto-Select Pipeline)

```python
# Uses enterprise pipeline if ENABLE_ENTERPRISE_RAG=true
result = await retriever.smart_search(
    query="Who is liable for intellectual property infringement?",
    case_id=case_id,
    db=db,
)
```

---

## Similarity Calculation

For cases where pgvector isn't available:

```python
def _cosine_similarity(self, vec1: Any, vec2: Any) -> float:
    a = np.array(vec1)
    b = np.array(vec2)

    dot_product = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    return float(dot_product / (norm_a * norm_b))
```

---

## Related

- [Indexer](./indexer.md) - Document indexing
- [Enterprise Retriever](./enterprise-retriever.md) - Advanced pipeline
- [Multimodal](./multimodal.md) - Image search
- [Clients](../llm-framework/clients.md) - GeminiClient
