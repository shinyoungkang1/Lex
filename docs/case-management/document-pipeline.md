# Document Pipeline

Full document processing pipeline with indexing, extraction, and graph sync.

## Location

`app/services/processing/pipeline.py`

---

## Overview

The DocumentProcessor orchestrates the full processing flow:
1. **Text Indexing** - Create chunks with embeddings
2. **Image Extraction** - Process images with vision model
3. **Entity Extraction** - Extract to ontology tables
4. **Graph Sync** - Sync to Apache AGE

---

## Pipeline Architecture

```
CaseFile
    │
    ▼
┌──────────────────────────────────────────────────────────────┐
│                    DocumentProcessor                          │
│                                                              │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Step 1: Text Indexing (DocumentIndexer)                │  │
│  │                                                        │  │
│  │   • Extract text (PDF, DOCX, TXT)                      │  │
│  │   • Chunk with semantic strategy                       │  │
│  │   • Generate embeddings (EMBEDDING_DIMENSIONS)         │  │
│  │   • Store in document_chunks                           │  │
│  └────────────────────────────────────────────────────────┘  │
│                          │                                   │
│                          ▼                                   │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Step 2: Image Extraction (MultimodalProcessor)         │  │
│  │         [PDF only]                                     │  │
│  │                                                        │  │
│  │   • Extract images with PyMuPDF                        │  │
│  │   • Classify: image, table, chart                      │  │
│  │   • Generate captions with Gemini Vision               │  │
│  │   • Create embeddings from descriptions                │  │
│  │   • Store as image chunks                              │  │
│  └────────────────────────────────────────────────────────┘  │
│                          │                                   │
│                          ▼                                   │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Step 3: Entity Extraction (EntityExtractor)            │  │
│  │                                                        │  │
│  │   • Extract contract overview                          │  │
│  │   • Extract parties                                    │  │
│  │   • Extract clauses                                    │  │
│  │   • Extract obligations                                │  │
│  │   • Extract dates                                      │  │
│  │   • Store in ontology tables                           │  │
│  └────────────────────────────────────────────────────────┘  │
│                          │                                   │
│                          ▼                                   │
│  ┌────────────────────────────────────────────────────────┐  │
│  │ Step 4: Graph Sync (GraphSync)                         │  │
│  │                                                        │  │
│  │   • Create Contract node                               │  │
│  │   • Create Party nodes                                 │  │
│  │   • Create Clause nodes                                │  │
│  │   • Create relationships                               │  │
│  │   • Store in Apache AGE                                │  │
│  └────────────────────────────────────────────────────────┘  │
│                                                              │
└──────────────────────────────────────────────────────────────┘
    │
    ▼
ProcessingResult
```

---

## ProcessingStatus Enum

```python
class ProcessingStatus(str, Enum):
    PENDING = "pending"
    INDEXING = "indexing"
    EXTRACTING_IMAGES = "extracting_images"
    EXTRACTING_ENTITIES = "extracting_entities"
    SYNCING_GRAPH = "syncing_graph"
    COMPLETED = "completed"
    FAILED = "failed"
```

---

## Data Classes

### ProcessingResult

```python
@dataclass
class ProcessingResult:
    file_id: UUID
    status: ProcessingStatus
    chunks_created: int = 0
    images_extracted: int = 0
    entities_extracted: Dict[str, int] = field(default_factory=dict)
    graph_nodes_created: int = 0
    errors: List[str] = field(default_factory=list)
    processing_time_ms: int = 0
```

---

## DocumentProcessor Class

### Constructor

```python
def __init__(
    self,
    db_session_factory: Callable[[], AsyncSession],
):
```

Uses lazy loading for dependencies:

```python
@property
def indexer(self):
    """Lazy load document indexer."""
    if self._indexer is None:
        from app.services.rag.indexer import DocumentIndexer
        self._indexer = DocumentIndexer()
    return self._indexer
```

**Lazy-loaded Components:**
- `indexer` - DocumentIndexer
- `multimodal` - MultimodalProcessor
- `extractor` - EntityExtractor
- `graph_sync` - GraphSync

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `process_file(file_id, db, ...)` | `ProcessingResult` | Process single file |
| `process_case(case_id, db, reprocess)` | `Dict` | Process all files in case |
| `get_status(file_id)` | `ProcessingStatus` | Get current status |

---

## Processing a File

### process_file

```python
async def process_file(
    self,
    file_id: UUID,
    db: AsyncSession,
    skip_indexing: bool = False,
    skip_multimodal: bool = False,
    skip_extraction: bool = False,
    skip_graph_sync: bool = False,
) -> ProcessingResult:
```

**Parameters:**

| Parameter | Default | Description |
|-----------|---------|-------------|
| `file_id` | required | File to process |
| `db` | required | Database session |
| `skip_indexing` | `False` | Skip text indexing |
| `skip_multimodal` | `False` | Skip image extraction |
| `skip_extraction` | `False` | Skip entity extraction |
| `skip_graph_sync` | `False` | Skip graph sync |

---

## Pipeline Steps

### Step 1: Text Indexing

```python
if not skip_indexing:
    _processing_status[str(file_id)] = ProcessingStatus.INDEXING
    chunks_created = await self._index_document(
        file_id=file_id,
        file_path=file_path,
        file_type=case_file.file_type,
        db=db,
    )
    result.chunks_created = chunks_created
```

**Supported File Types:**
- `pdf` - PyMuPDF extraction
- `docx`, `doc` - python-docx extraction
- `txt`, `md` - Direct read

### Step 2: Image Extraction

```python
if not skip_multimodal and case_file.file_type == "pdf":
    _processing_status[str(file_id)] = ProcessingStatus.EXTRACTING_IMAGES
    multimodal_result = await self.multimodal.process_pdf_multimodal(
        file_id=file_id,
        file_path=file_path,
        db=db,
    )
    result.images_extracted = multimodal_result.images_processed
```

**Only for PDFs** - extracts and analyzes images, tables, charts.

### Step 3: Entity Extraction

```python
if not skip_extraction:
    _processing_status[str(file_id)] = ProcessingStatus.EXTRACTING_ENTITIES
    extraction_result = await self.extractor.extract_from_file(
        file_id=file_id,
        case_id=case_file.case_id,
        db=db,
        full_extraction=True,
    )
    result.entities_extracted = {
        "parties": extraction_result.parties_extracted,
        "clauses": extraction_result.clauses_extracted,
        "obligations": extraction_result.obligations_extracted,
        "dates": extraction_result.dates_extracted,
    }
```

Extracts structured data to ontology tables:
- `contracts`
- `parties`, `contract_parties`
- `clauses`
- `obligations`
- `extracted_dates`

### Step 4: Graph Sync

```python
if not skip_graph_sync and extraction_result.contract_id:
    _processing_status[str(file_id)] = ProcessingStatus.SYNCING_GRAPH
    sync_result = await self.graph_sync.sync_contract(
        contract_id=extraction_result.contract_id,
        db=db,
    )
    result.graph_nodes_created = (
        sync_result.get("parties", 0) +
        sync_result.get("clauses", 0) +
        sync_result.get("obligations", 0)
    )
```

**Only runs if entity extraction created a contract.**

---

## Processing a Case

### process_case

```python
async def process_case(
    self,
    case_id: UUID,
    db: AsyncSession,
    reprocess: bool = False,
) -> Dict[str, Any]:
```

**Returns:**

```python
{
    "case_id": "...",
    "files_processed": 5,
    "total_chunks": 127,
    "total_images": 23,
    "errors": ["File X: extraction failed..."],
}
```

**Behavior:**
- If `reprocess=False`: Only processes files where `is_indexed=False`
- If `reprocess=True`: Processes all files

---

## Status Tracking

In-memory status tracking:

```python
_processing_status: Dict[str, ProcessingStatus] = {}

@staticmethod
def get_status(file_id: UUID) -> ProcessingStatus:
    return _processing_status.get(str(file_id), ProcessingStatus.PENDING)
```

**Note:** Use Redis in production for distributed status tracking.

---

## Background Processing

For non-blocking file upload:

```python
async def process_file_background(
    file_id: UUID,
    db_session_factory: Callable[[], AsyncSession],
):
    """Background task to process a file."""
    processor = DocumentProcessor(db_session_factory)

    async with db_session_factory() as db:
        result = await processor.process_file(file_id, db)
        logger.info(f"Background processing complete for {file_id}: {result.status}")
        return result
```

**Usage with FastAPI:**

```python
background_tasks.add_task(
    process_file_background,
    file_id=file_id,
    db_session_factory=get_db_session_factory(),
)
```

---

## Error Handling

Errors are captured but don't stop the pipeline:

```python
try:
    chunks_created = await self._index_document(...)
    result.chunks_created = chunks_created
except Exception as e:
    logger.error(f"Indexing error: {e}")
    result.errors.append(f"Indexing failed: {str(e)}")
    # Continue with other steps
```

**Partial Success:**
- Processing continues even if one step fails
- Errors are collected in `result.errors`
- Final status is `COMPLETED` if any step succeeded
- Final status is `FAILED` only on catastrophic error

---

## Usage Examples

### Process Single File

```python
from app.services.processing.pipeline import DocumentProcessor

processor = DocumentProcessor(db_session_factory)

result = await processor.process_file(
    file_id=file_id,
    db=db,
    skip_graph_sync=True,  # Skip graph if not needed
)

print(f"Status: {result.status}")
print(f"Chunks: {result.chunks_created}")
print(f"Images: {result.images_extracted}")
print(f"Entities: {result.entities_extracted}")
print(f"Time: {result.processing_time_ms}ms")

if result.errors:
    print(f"Errors: {result.errors}")
```

### Process All Files in Case

```python
summary = await processor.process_case(
    case_id=case_id,
    db=db,
    reprocess=True,  # Reprocess all, even already indexed
)

print(f"Processed {summary['files_processed']} files")
print(f"Total chunks: {summary['total_chunks']}")
print(f"Total images: {summary['total_images']}")
```

### Check Status

```python
status = DocumentProcessor.get_status(file_id)
print(f"Current status: {status.value}")

if status == ProcessingStatus.COMPLETED:
    print("Processing finished!")
elif status == ProcessingStatus.FAILED:
    print("Processing failed!")
else:
    print(f"Still processing: {status.value}...")
```

---

## Related

- [Case Manager](./case-manager.md) - File upload
- [File Processing](./file-processing.md) - Upload flow
- [RAG Indexer](../rag/indexer.md) - Text indexing
- [Multimodal](../rag/multimodal.md) - Image extraction
- [Linking](../linking/) - Entity relationships
