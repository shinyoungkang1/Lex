# LLM Clients

Provider client implementations for Gemini, Claude, and Grok.

## Location

- `app/services/llm/base.py` - Base classes and data types
- `app/services/llm/gemini.py` - GeminiClient
- `app/services/llm/claude.py` - ClaudeClient
- `app/services/llm/grok.py` - GrokClient

---

## Base Classes

### LLMProvider Enum

```python
class LLMProvider(str, Enum):
    GEMINI = "gemini"
    CLAUDE = "claude"
    GROK = "grok"
```

### SearchResult

```python
@dataclass
class SearchResult:
    provider: LLMProvider
    query: str
    findings: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    @property
    def is_successful(self) -> bool:
        return self.error is None and bool(self.findings)
```

### ReviewResult

```python
@dataclass
class ReviewResult:
    provider: LLMProvider
    original_query: str
    review_content: str
    agreement_score: float = 0.0  # 0.0 to 1.0
    concerns: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
```

### SynthesisResult

```python
@dataclass
class SynthesisResult:
    query: str
    synthesized_content: str
    sources_used: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    error: Optional[str] = None
```

### FinalVerdictResult

```python
@dataclass
class FinalVerdictResult:
    query: str
    verdict: str
    summary: str
    key_findings: List[str] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    dissenting_opinions: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
```

---

## BaseLLMClient

Abstract base class for all LLM clients.

### Interface

```python
class BaseLLMClient(ABC):
    def __init__(self, api_key: str, model: str): ...

    @property
    @abstractmethod
    def provider(self) -> LLMProvider: ...

    @abstractmethod
    async def search(self, query: str, context: Optional[str] = None) -> SearchResult: ...

    @abstractmethod
    async def analyze(self, content: str, instructions: str) -> str: ...

    @abstractmethod
    async def review(
        self,
        query: str,
        findings: List[SearchResult],
        synthesis: Optional[str] = None
    ) -> ReviewResult: ...
```

---

## GeminiClient

Google Gemini with Search grounding and embeddings.

### Constructor

```python
def __init__(
    self,
    api_key: Optional[str] = None,      # defaults to settings.GOOGLE_API_KEY
    model: Optional[str] = None,         # defaults to settings.GEMINI_MODEL
):
```

### Methods

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `search` | `query: str, context: Optional[str]` | `SearchResult` | Search with Google Search grounding |
| `analyze` | `content: str, instructions: str` | `str` | Analyze content |
| `analyze_with_images` | `query: str, text_context: str, images: List[tuple]` | `str` | Multimodal analysis |
| `review` | `query: str, findings: List[SearchResult], synthesis: Optional[str]` | `ReviewResult` | Review findings |
| `embed` | `text: str` | `List[float]` | Generate embedding (dimension via `EMBEDDING_DIMENSIONS`) |
| `embed_batch` | `texts: List[str]` | `List[List[float]]` | Batch embeddings |

### Search with Grounding

```python
# Uses Google Search tool for grounded results
google_search_tool = types.Tool(
    google_search=types.GoogleSearch()
)

response = await self.client.aio.models.generate_content(
    model=self.model,
    contents=prompt,
    config=types.GenerateContentConfig(
        tools=[google_search_tool],
        temperature=settings.GEMINI_TEMPERATURE,
        thinking_config=types.ThinkingConfig(
            thinking_budget=settings.GEMINI_THINKING_BUDGET
        ),
    )
)
```

### Multimodal Analysis

```python
# Analyze with images
async def analyze_with_images(
    self,
    query: str,
    text_context: str,
    images: List[tuple[bytes, str]],  # (image_bytes, format)
) -> str:
    parts = []
    parts.append(types.Part.from_text(prompt))
    for image_bytes, image_format in images:
        parts.append(types.Part.from_bytes(
            data=image_bytes,
            mime_type=f"image/{image_format}"
        ))
    # Uses GEMINI_VISION_MODEL for multimodal
```

### Embeddings

```python
async def embed(self, text: str) -> List[float]:
    response = await self.client.aio.models.embed_content(
        model=settings.EMBEDDING_MODEL,
        contents=text,
        config={"output_dimensionality": settings.EMBEDDING_DIMENSIONS},
    )
    return response.embeddings[0].values  # EMBEDDING_DIMENSIONS
```

---

## ClaudeClient

Anthropic Claude with web search and synthesis capabilities.

### Constructor

```python
def __init__(
    self,
    api_key: Optional[str] = None,      # defaults to settings.CLAUDE_API_KEY
    model: Optional[str] = None,         # defaults to settings.CLAUDE_MODEL
):
```

### Methods

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `search` | `query: str, context: Optional[str]` | `SearchResult` | Search with web search tool |
| `analyze` | `content: str, instructions: str` | `str` | Analyze content |
| `review` | `query: str, findings: List[SearchResult], synthesis: Optional[str]` | `ReviewResult` | Review findings |
| `synthesize` | `query: str, findings: List[SearchResult], context: Optional[str]` | `SynthesisResult` | Synthesize multiple sources |
| `final_verdict` | `query: str, synthesis: SynthesisResult, reviews: List[ReviewResult]` | `FinalVerdictResult` | Generate final answer |

### Web Search

```python
# Uses Claude's web_search tool
response = await self.client.messages.create(
    model=self.model,
    max_tokens=16000,
    tools=[{"type": "web_search_20250305"}],
    messages=[{"role": "user", "content": prompt}],
)
```

### Synthesis

Primary synthesizer in the pipeline:

```python
async def synthesize(
    self,
    query: str,
    findings: List[SearchResult],
    context: Optional[str] = None
) -> SynthesisResult:
    # Combines findings from all providers
    # Identifies consensus and contradictions
    # Organizes by legal issue
```

### Final Verdict

```python
async def final_verdict(
    self,
    query: str,
    synthesis: SynthesisResult,
    reviews: List[ReviewResult],
) -> FinalVerdictResult:
    # Considers synthesis and all reviews
    # Addresses concerns from reviews
    # Provides authoritative final answer
```

---

## GrokClient

xAI Grok with real-time search capabilities.

### Constructor

```python
def __init__(
    self,
    api_key: Optional[str] = None,      # defaults to settings.GROK_API_KEY
    model: Optional[str] = None,         # defaults to settings.GROK_MODEL
):
```

### Methods

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `search` | `query: str, context: Optional[str]` | `SearchResult` | Real-time search |
| `analyze` | `content: str, instructions: str` | `str` | Analyze content |
| `review` | `query: str, findings: List[SearchResult], synthesis: Optional[str]` | `ReviewResult` | Review findings |
| `close` | - | - | Close HTTP client |

### Real-time Search

```python
# Uses xAI API with search enabled
payload = {
    "model": self.model,
    "messages": [{"role": "user", "content": prompt}],
    "search": True,  # Enable real-time search
    "temperature": 0.3,
    "max_tokens": 8000,
}

response = await self.http_client.post("/chat/completions", json=payload)
```

### API Configuration

```python
XAI_API_BASE = "https://api.x.ai/v1"

self.http_client = httpx.AsyncClient(
    base_url=XAI_API_BASE,
    headers={
        "Authorization": f"Bearer {self.api_key}",
        "Content-Type": "application/json",
    },
    timeout=120.0,
)
```

---

## Confidence Calculation

Each client calculates confidence scores:

### Gemini

```python
def _calculate_confidence(self, response, sources):
    confidence = 0.5
    # +0.05 per source, max 0.3
    if sources:
        confidence += min(0.3, len(sources) * 0.05)
    # Use grounding support score if available
    if grounding_support:
        confidence = avg(support.confidence_score)
    return min(1.0, confidence)
```

### Claude

```python
def _calculate_confidence(self, sources):
    if not sources:
        return 0.5
    confidence = 0.5 + len(sources) * 0.05
    # Boost for legal domains
    legal_domains = ['law.cornell.edu', 'justia.com', 'courts.', '.gov']
    if any(domain in sources):
        confidence += 0.1
    return min(0.95, confidence)
```

### Grok

```python
def _calculate_confidence(self, data, sources):
    confidence = 0.5
    if sources:
        confidence += min(0.3, len(sources) * 0.05)
    if finish_reason == "stop":
        confidence += 0.1
    return min(0.95, confidence)
```

---

## Related

- [Agentic RAG](../rag/agentic-rag.md) - Hypothesis-driven loop
- [Prompts](./prompts.md) - Extraction prompts
- [RAG](../rag/) - Retrieval system
