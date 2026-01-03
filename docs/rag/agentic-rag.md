# Agentic RAG

Hypothesis-driven iterative retrieval system for complex legal questions.

---

## Overview

### What is Agentic RAG?

**Traditional RAG** is a single-shot pipeline:
```
Query → Retrieve → Generate Answer
```

**Agentic RAG** is an iterative reasoning loop:
```
Query → PLAN → (THINK → SEARCH → VALIDATE)* → SYNTHESIZE
```

The key difference: Agentic RAG **plans before searching** and **validates after each search**, adapting its strategy based on what it finds.

### Hypothesis-Driven Search

When the agent receives a question, it creates a **search hypothesis** - a planned path to the answer:

```
Question: "What is the Material Adverse Effect definition in the Michaels merger?"

HYPOTHESIS:
  Step A: Find Michaels merger agreement (entity search)
  Step B: Locate MAE definition section (in-file search)

STATUS:
  ✓ Step A: SUCCEEDED - Found "The Michaels Companies, Inc._Apollo..."
  🔄 Step B: IN_PROGRESS
```

The agent knows:
- Where it is in the plan (Step A, B, C...)
- What succeeded/failed
- When to adapt the hypothesis

---

## Architecture

```
Question
    │
    ▼
┌───────────────────────────────────────────────────────────────┐
│                        AgenticRAG                              │
│                                                                │
│  ┌──────────────┐                                              │
│  │     PLAN     │  Create SearchHypothesis with steps A, B... │
│  │  Hypothesis  │                                              │
│  └──────┬───────┘                                              │
│         │                                                      │
│         ▼                                                      │
│  ┌──────────────┐    ┌──────────────────┐                     │
│  │    THINK     │ →  │      SEARCH      │                     │
│  │ Decide Action│    │ Regular/In-File  │                     │
│  └──────────────┘    └────────┬─────────┘                     │
│         ▲                     │                                │
│         │                     ▼                                │
│    ┌────┴────┐       ┌──────────────────┐                     │
│    │ ANSWER? │   ←   │    VALIDATE      │                     │
│    │  Loop   │       │ Evidence Check   │                     │
│    └────┬────┘       └──────────────────┘                     │
│         │                                                      │
│    (if ready)                                                  │
│         ▼                                                      │
│  ┌──────────────┐                                              │
│  │  SYNTHESIZE  │  Generate answer with citations              │
│  │ Final Answer │                                              │
│  └──────────────┘                                              │
└───────────────────────────────────────────────────────────────┘
    │
    ▼
AgentState (answer + reasoning trace)
```

---

## Pipeline Stages

### Stage 1: PLAN (`_plan_hypothesis`)

Before any search, the agent creates a hypothesis - a multi-step search strategy.

**Input:** Original question

**Output:** `SearchHypothesis` with 2-4 steps

**Example:**
```json
{
  "steps": [
    {"id": "A", "description": "Find Michaels-AcquireCo merger agreement", "search_type": "entity"},
    {"id": "B", "description": "Locate MAE definition section", "search_type": "in_file"},
    {"id": "C", "description": "Extract specific exclusions", "search_type": "in_file"}
  ]
}
```

**Step Types:**
| Type | Description | When to Use |
|------|-------------|-------------|
| `entity` | Find documents by entity names | First step - locate the right document |
| `semantic` | Embedding-based similarity search | General conceptual search |
| `keyword` | Exact term matching | Specific legal terms |
| `in_file` | Targeted search within a document | After finding the right document |

---

### Stage 2: THINK (`_think`)

Analyzes current state and decides the next action.

**Input:** Current `AgentState` with hypothesis status

**Output:** `ThinkResult` with:
- `action`: What to do next (SEARCH, SEARCH_IN_FILE, ANSWER, CLARIFY)
- `search_query`: 3-6 key terms for search
- `target_file`: File to search in (for SEARCH_IN_FILE)
- `confidence`: How confident we can answer (0-1)
- `gaps_remaining`: What's still missing

**Actions:**
| Action | Description |
|--------|-------------|
| `SEARCH` | Execute search across all documents |
| `SEARCH_IN_FILE` | Search within a specific file |
| `ANSWER` | Have sufficient evidence to answer |
| `CLARIFY` | Question is ambiguous, need user input |

---

### Stage 3: SEARCH (`_search` or `_search_in_file`)

Executes retrieval based on the action decided in THINK.

#### Regular Search (`_search`)

Uses the full EnterpriseRetriever pipeline:
```
Query → HyDE → Semantic + Keyword → RRF Fusion → Rerank → Results
```

#### In-File Search (`_search_in_file`)

Targeted search within a specific document:
```
Query → Semantic + Keyword (parallel) → RRF Fusion → Results (no rerank)
```

**Why no reranking for in-file search?**
- Rerankers can truncate large chunks (e.g., 4000 chars)
- Legal definitions can be buried deep in 10K+ char chunks
- The synthesis step sees all evidence anyway
- Skipping rerank preserves full chunk content

**In-File Search Implementation:**
```python
# 1. Find file_id(s) matching target filename
file_sql = "SELECT id FROM case_files WHERE filename ILIKE :pattern"

# 2. Run semantic + keyword in parallel
semantic_results, keyword_results = await asyncio.gather(
    self._entity_file_semantic_search(...),
    self._keyword_search_in_files(...),
)

# 3. Fuse with RRF
fused = self._reciprocal_rank_fusion(semantic_results, keyword_results)

# 4. Return top_k (no reranking)
return fused[:top_k]
```

---

### Stage 4: VALIDATE (`_validate`)

Checks if retrieved evidence answers the subquestion.

**Input:**
- Subquestion being answered
- Retrieved evidence (documents)

**Output:** `ValidateResult` with:
- `is_sufficient`: Does evidence answer the question?
- `answers_found`: Key answers extracted (with doc citations)
- `evidence_citations`: Which docs provided each answer
- `missing_info`: What's still needed
- `confidence`: Confidence in the evidence (0-1)

**Example output:**
```json
{
  "is_sufficient": true,
  "answers_found": [
    "MAE excludes general economic conditions [Doc 3]",
    "12 specific exclusions enumerated [Doc 3]"
  ],
  "evidence_citations": [
    {"answer": "MAE definition with exclusions", "doc_numbers": [3], "reasoning": "Doc 3 contains full definition"}
  ],
  "confidence": 0.95
}
```

---

### Stage 5: SYNTHESIZE (`_synthesize`)

Generates the final answer from all gathered evidence.

**Input:** Full `AgentState` with:
- All retrieved evidence
- Reasoning trace (all THINK steps)

**Output:** Structured answer with:
- Direct answer
- Detailed analysis with citations
- Key sources
- Caveats/limitations

---

## Search Types in Detail

### Semantic Search

Embedding-based similarity using pgvector cosine distance.

**How it works:**
1. Generate query embedding via Gemini
2. Find nearest chunks: `embedding <=> query_embedding`
3. Return top-k by similarity

**Strengths:** Finds conceptually similar content
**Weaknesses:** May miss exact term matches buried in long chunks

### Keyword Search

PostgreSQL full-text search using `ts_rank`.

**How it works:**
1. Extract words from query
2. Build tsquery: `word1 | word2 | word3`
3. Match against `content_tsv` column
4. Rank by `ts_rank`

**Strengths:** Exact term matching, finds buried content
**Weaknesses:** Misses semantic relationships

### Hybrid Search (RRF Fusion)

Combines semantic + keyword with Reciprocal Rank Fusion.

**Formula:**
```
RRF_score = Σ 1/(k + rank_i)
```
where k=60 (constant)

**Why RRF works:**
- Chunk ranked #1 in keyword, #50 in semantic gets high score
- Surfaces chunks that match on either dimension
- Critical for finding legal definitions in long chunks

### In-File Hybrid Search

Same as hybrid search but restricted to a specific file.

**Flow:**
```
1. Find file_id(s) matching target filename
2. Semantic search within those files only
3. Keyword search within those files only
4. RRF fusion
5. Return without reranking
```

---

## Hypothesis Adaptation

When a step fails, the hypothesis adapts:

```
Original: A → B → C
After B fails: A → B → B' → C
                     ↑
                  Alternative approach
```

**Example:**
```
Step B failed: "closing conditions" query returned Table of Contents
Adaptation: Added B' with query "Article VII conditions"
```

The `adaptations` list tracks all changes for explainability.

---

## Data Structures

### Enums

```python
class AgentAction(str, Enum):
    SEARCH = "search"           # Search across all documents
    SEARCH_IN_FILE = "search_in_file"  # Search within specific file
    ANSWER = "answer"           # Ready to answer
    CLARIFY = "clarify"         # Need user clarification

class SearchStepStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ADAPTED = "adapted"         # Step was modified

class SearchStepType(str, Enum):
    ENTITY = "entity"           # Find document by entities
    SEMANTIC = "semantic"       # Embedding similarity
    IN_FILE = "in_file"         # Search within file
    KEYWORD = "keyword"         # Exact term match
```

### Pydantic Models (LLM Output)

```python
class ThinkResult(BaseModel):
    thought: str                    # Reasoning about what's needed
    subquestion: str                # Specific sub-question to answer
    action: AgentAction             # What to do next
    search_query: Optional[str]     # Query if action is SEARCH
    target_file: Optional[str]      # File for SEARCH_IN_FILE
    confidence: float               # Confidence we can answer (0-1)
    gaps_remaining: List[str]       # What info is still missing
    hypothesis_step: Optional[str]  # Current step (A, B, C...)
    step_result: Optional[str]      # succeeded/failed/pending
    adaptation: Optional[str]       # How to adapt if failed

class ValidateResult(BaseModel):
    is_sufficient: bool             # Does evidence answer the question?
    answers_found: List[str]        # Key answers extracted
    evidence_citations: List[EvidenceCitation]
    missing_info: List[str]         # What's still missing
    confidence: float               # Confidence in evidence

class EvidenceCitation(BaseModel):
    answer: str                     # The key finding
    doc_numbers: List[int]          # Which docs (1-indexed)
    reasoning: str                  # Why this answers the question
```

### Dataclasses (State Tracking)

```python
@dataclass
class SearchStep:
    id: str                         # "A", "B", "B'" for adaptations
    description: str                # "Find the agreement document"
    search_type: SearchStepType     # Type of search
    query_hint: Optional[str]       # Suggested search terms
    target_file: Optional[str]      # File for in_file search
    status: SearchStepStatus        # Current status
    result_summary: Optional[str]   # "Found 5 chunks from Michaels doc"
    matched_files: List[str]        # Files found by this step

@dataclass
class SearchHypothesis:
    original_question: str
    steps: List[SearchStep]
    current_step_id: str            # Which step we're on
    adaptations: List[str]          # Log of changes made

@dataclass
class ThinkingStep:
    step_number: int
    thought: str
    subquestion: str
    action: AgentAction
    search_query: Optional[str]
    retrieved: List[RetrievedEvidence]
    validation: Optional[ValidateResult]
    gaps_remaining: List[str]
    hypothesis_step_id: Optional[str]

@dataclass
class RetrievedEvidence:
    content: str
    source: str                     # file_name
    page_number: Optional[int]
    section: Optional[str]
    relevance_score: float
    answers_subquestion: Optional[str]
    chunk_id: Optional[str]

@dataclass
class AgentState:
    original_question: str
    thinking_steps: List[ThinkingStep]
    all_evidence: List[RetrievedEvidence]
    answered_subquestions: List[str]
    is_complete: bool
    final_answer: Optional[str]
    confidence: float
    total_searches: int
    processing_time_ms: int
    hypothesis: Optional[SearchHypothesis]
```

---

## Example Execution: MAUD #3 (MAE Definition)

**Question:**
> "Consider the Acquisition Agreement between Parent 'Magic AcquireCo, Inc.' and Target 'The Michaels Companies, Inc.'; What is the Definition of 'Material Adverse Effect'"

### PLAN Phase

```
Created SearchHypothesis:
  ⏳ Step A: Find Michaels-AcquireCo merger agreement (entity)
  ⏳ Step B: Locate Material Adverse Effect definition (in_file)
```

### Iteration 1 (Step A)

```
THINK:
  action: SEARCH
  search_query: "Michaels AcquireCo merger agreement"
  hypothesis_step: A

SEARCH:
  Used: EnterpriseRetriever.search()
  Found: "The Michaels Companies, Inc._Apollo Global Management, LLC.txt"

VALIDATE:
  is_sufficient: false
  answers_found: ["Found agreement document"]
  missing_info: ["Need MAE definition section"]

UPDATE HYPOTHESIS:
  ✓ Step A: SUCCEEDED - Found Michaels doc
  Set Step B target_file = "The Michaels Companies..."
```

### Iteration 2 (Step B)

```
THINK:
  action: SEARCH_IN_FILE
  search_query: "Material Adverse Effect definition"
  target_file: "The Michaels Companies, Inc._Apollo..."
  hypothesis_step: B

SEARCH_IN_FILE:
  Semantic results: 30 chunks
  Keyword results: 30 chunks
  After RRF fusion: 45 unique chunks
  MAE chunk at rank 1 (keyword boost)
  No reranking (preserves full 10K chunk)

VALIDATE:
  is_sufficient: true
  confidence: 1.00
  answers_found: [
    "MAE excludes general economic conditions",
    "12 specific exclusions enumerated",
    "Includes disproportionate impact carve-out"
  ]

DECISION: ANSWER
```

### SYNTHESIZE

Generates final answer with:
- Full MAE definition text
- All 12 exclusions listed
- Citations to source document

**Result:**
- Confidence: 1.00
- Total searches: 2
- Processing time: ~3 seconds

### Why Hybrid Search Was Critical

| Search Type | MAE Chunk Rank | Issue |
|-------------|----------------|-------|
| Semantic only | Not in top 20 | "Parent Material Adverse Effect" ranked higher |
| Keyword only | Rank 1 | Exact phrase match |
| After RRF | Rank 1 | Keyword boost surfaces it |
| After rerank | Rank 19 | Truncation at 4000 chars misses MAE at position 5376 |
| **Final (no rerank)** | **Rank 1** | Full content preserved |

---

## Configuration

| Setting | Default | Description |
|---------|---------|-------------|
| `max_iterations` | 5 | Maximum THINK-SEARCH-VALIDATE loops |
| `min_confidence_to_answer` | 0.7 | Minimum confidence to stop early |
| `search_top_k` | 10 | Results per search |
| `use_enterprise_retrieval` | true | Use enterprise vs basic retriever |

Settings in `app/config.py`:
```python
AGENTIC_RAG_MAX_ITERATIONS = 5
AGENTIC_RAG_MIN_CONFIDENCE = 0.7
AGENTIC_RAG_SEARCH_TOP_K = 10
ENABLE_ENTERPRISE_RAG = True
```

---

## API Reference

### `AgenticRAG.process()`

Non-streaming execution, returns `AgentState` with full reasoning trace.

```python
agentic = AgenticRAG(
    gemini_client=gemini,
    enterprise_retriever=retriever,
    max_iterations=5,
)

state = await agentic.process(
    question="What is the MAE definition?",
    case_id=case_id,
    db=db,
)

print(state.final_answer)
print(f"Confidence: {state.confidence}")
print(f"Searches: {state.total_searches}")
```

### `AgenticRAG.process_stream()`

Streaming execution, yields `AgenticEvent` for real-time UI updates.

```python
async for event in agentic.process_stream(question, case_id, db):
    if event.event_type == AgenticEventType.THINKING:
        print(f"Thinking: {event.data['thought']}")
    elif event.event_type == AgenticEventType.SEARCHING:
        print(f"Searching: {event.data['query']}")
    elif event.event_type == AgenticEventType.COMPLETE:
        print(f"Answer: {event.data['answer']}")
```

### `AgenticRAG.process_with_trace()`

Like `process()` but includes full `PipelineTrace` for each search step.

```python
state = await agentic.process_with_trace(question, case_id, db)

for step in state.thinking_steps:
    if step.pipeline_trace:
        print(f"Step {step.step_number} trace:")
        print(f"  Semantic results: {len(step.pipeline_trace.semantic_results)}")
        print(f"  Keyword results: {len(step.pipeline_trace.keyword_results)}")
```

---

## Files Reference

| File | Purpose |
|------|---------|
| `app/services/rag/agentic_rag.py` | Main `AgenticRAG` class, all dataclasses |
| `app/services/rag/agentic_prompts.py` | PLAN/THINK/VALIDATE/SYNTHESIZE prompts |
| `app/services/rag/enterprise_retriever.py` | `search_in_file()`, hybrid search methods |
| `app/services/rag/reranker.py` | Reranking (disabled for in-file search) |

---

## Comparison with Traditional RAG

| Aspect | Traditional RAG | Agentic RAG |
|--------|-----------------|-------------|
| Planning | None | SearchHypothesis with steps |
| Search | Single query | Multiple targeted searches |
| Validation | None | After each search |
| Adaptation | None | Hypothesis adapts on failure |
| Explainability | Limited | Full reasoning trace |
| Accuracy | Good for simple queries | Better for complex legal questions |

---

## Related

- [Enterprise Retriever](./enterprise-retriever.md) - HyDE, RRF, reranking
- [Indexer](./indexer.md) - Document chunking
- [RAG Overview](./README.md) - System overview
