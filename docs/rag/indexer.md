# Document Indexer

Indexes documents for RAG retrieval using semantic chunking and Gemini embeddings.

## Location

`app/services/rag/indexer.py`

---

## Overview

The DocumentIndexer:
- Extracts text from PDFs, DOCX, TXT files
- Chunks documents using various strategies
- Generates embeddings with Gemini (dimension via `EMBEDDING_DIMENSIONS`)
- Stores chunks in PostgreSQL with pgvector

---

## ChunkingStrategy Enum

```python
class ChunkingStrategy(str, Enum):
    FIXED_SIZE = "fixed_size"       # Fixed character count
    PARAGRAPH = "paragraph"          # Split by paragraphs
    SEMANTIC = "semantic"            # Semantic boundaries
    LEGAL_SECTION = "legal_section"  # Legal document sections
```

| Strategy | Use Case |
|----------|----------|
| `fixed_size` | Consistent chunk sizes, good for general text |
| `paragraph` | Natural text boundaries, default choice |
| `semantic` | Uses Gemini structured extraction |
| `legal_section` | Recognizes ARTICLE, SECTION, WHEREAS patterns |

---

## Data Classes

### ChunkInfo

```python
@dataclass
class ChunkInfo:
    content: str
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### IndexingResult

```python
@dataclass
class IndexingResult:
    file_id: UUID
    chunks_created: int
    total_chars: int
    success: bool
    error: Optional[str] = None
```

### StructuredDocument

```python
@dataclass
class StructuredDocument:
    title: str
    pages: List[Dict[str, Any]]
    raw_json: Dict[str, Any]
```

---

## DocumentIndexer Class

### Constructor

```python
def __init__(
    self,
    gemini_client: Optional[GeminiClient] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
):
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `gemini_client` | `None` | Gemini client (auto-created if None) |
| `chunk_size` | `1000` | Target chunk size in characters |
| `chunk_overlap` | `200` | Overlap between adjacent chunks |

### Methods

| Method | Parameters | Returns | Description |
|--------|------------|---------|-------------|
| `index_document` | `file_id, content, db, strategy` | `int` | Index text content directly |
| `index_file` | `file_id, case_id, db, strategy` | `IndexingResult` | Index file from disk |
| `index_case` | `case_id, db` | `List[IndexingResult]` | Index all files in case |

---

## Indexing Methods

### index_document

Index document content directly (text already extracted).

```python
async def index_document(
    self,
    file_id: UUID,
    content: str,
    db: AsyncSession,
    strategy: ChunkingStrategy = ChunkingStrategy.PARAGRAPH,
) -> int:
```

**Process:**
1. Deletes existing chunks for file
2. Chunks text using specified strategy
3. Generates embeddings in batches of 20
4. Stores chunks with embeddings

**Returns:** Number of chunks created

### index_file

Index a file from disk with full extraction pipeline.

```python
async def index_file(
    self,
    file_id: UUID,
    case_id: UUID,
    db: AsyncSession,
    strategy: ChunkingStrategy = ChunkingStrategy.PARAGRAPH,
) -> IndexingResult:
```

**Extraction Flow:**
- **TXT/MD**: Read directly
- **PDF**: Gemini structured extraction (fallback: PyMuPDF)
- **DOCX/PPTX/XLSX**: Convert to PDF via LibreOffice, then Gemini

### index_case

Index all files in a case.

```python
async def index_case(
    self,
    case_id: UUID,
    db: AsyncSession,
) -> List[IndexingResult]:
```

**Supported Types:** `pdf`, `docx`, `doc`, `txt`, `md`, `pptx`, `xlsx`

---

## Text Extraction

### PDF Extraction with Gemini

```python
async def _extract_with_gemini(self, pdf_path: Path) -> StructuredDocument:
```

Sends entire PDF to Gemini Vision and gets structured JSON:

```json
{
  "title": "Document title",
  "pages": [
    {
      "page_number": 1,
      "sections": [
        {
          "heading": "Section heading",
          "content": "Full text content",
          "type": "text"
        }
      ],
      "tables": [
        {
          "caption": "Table caption",
          "markdown": "| col1 | col2 |..."
        }
      ],
      "images": [
        {
          "description": "Detailed image description"
        }
      ]
    }
  ]
}
```

**Features:**
- Uses `GEMINI_VISION_MODEL` for multimodal extraction
- 10-minute timeout for large PDFs
- Auto-repairs truncated JSON responses

### PyMuPDF Fallback

```python
async def _extract_pdf_text(self, file_path: Path) -> str:
```

Falls back to PyMuPDF when Gemini extraction fails.

### Office Document Conversion

```python
async def _convert_to_pdf(self, file_path: Path) -> Optional[Path]:
```

Uses LibreOffice headless mode to convert DOCX/PPTX/XLSX to PDF.

---

## Chunking Strategies

### Fixed Size

```python
def _chunk_fixed_size(self, text: str) -> List[ChunkInfo]:
```

- Chunks at `chunk_size` characters
- Tries to break at word boundaries
- Overlaps by `chunk_overlap` characters

### Paragraph

```python
def _chunk_by_paragraph(self, text: str) -> List[ChunkInfo]:
```

- Splits on double newlines (`\n\n`)
- Combines small paragraphs up to `chunk_size`
- Default strategy for most documents

### Legal Section

```python
def _chunk_legal_sections(self, text: str) -> List[ChunkInfo]:
```

Recognizes legal document patterns:

| Pattern | Example |
|---------|---------|
| `ARTICLE [N]` | ARTICLE I, Article 5 |
| `SECTION [N.N]` | Section 2.3, SECTION 10.1 |
| `N. [A-Z]` | 1. DEFINITIONS |
| `WHEREAS` | WHEREAS, the parties... |
| `WHEREFORE` | WHEREFORE, plaintiff... |

### Structured Document Chunking

```python
def _chunk_structured_document(self, doc: StructuredDocument) -> List[ChunkInfo]:
```

When using Gemini extraction:
- Each section becomes its own chunk
- Tables become separate chunks (markdown format)
- Images become chunks with descriptions
- Preserves page numbers and section headings

---

## Usage Examples

### Basic Indexing

```python
from app.services.rag.indexer import DocumentIndexer, ChunkingStrategy

indexer = DocumentIndexer(chunk_size=1500, chunk_overlap=300)

# Index from content
content = "Full document text..."
chunks = await indexer.index_document(
    file_id=file_id,
    content=content,
    db=db,
    strategy=ChunkingStrategy.PARAGRAPH,
)
print(f"Created {chunks} chunks")
```

### Index a File

```python
result = await indexer.index_file(
    file_id=file_id,
    case_id=case_id,
    db=db,
    strategy=ChunkingStrategy.LEGAL_SECTION,
)

if result.success:
    print(f"Indexed {result.chunks_created} chunks, {result.total_chars} chars")
else:
    print(f"Failed: {result.error}")
```

### Index Entire Case

```python
results = await indexer.index_case(case_id, db)

for result in results:
    status = "OK" if result.success else f"FAILED: {result.error}"
    print(f"File {result.file_id}: {result.chunks_created} chunks - {status}")
```

---

## Embedding Generation

Embeddings are generated in batches:

```python
batch_size = 20

for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    texts = [c.content for c in batch]

    embeddings = await self.gemini.embed_batch(texts)

    for chunk, embedding in zip(batch, embeddings):
        db_chunk = DocumentChunk(
            file_id=file_id,
            content=chunk.content,
            embedding=embedding,
            embedding_model=settings.EMBEDDING_MODEL,
            page_number=chunk.page_number,
            section=chunk.section,
            ...
        )
        db.add(db_chunk)
```

---

## Related

- [Retriever](./retriever.md) - Document retrieval
- [Enterprise Retriever](./enterprise-retriever.md) - Advanced pipeline
- [Multimodal](./multimodal.md) - Image processing
- [Clients](../llm-framework/clients.md) - GeminiClient
