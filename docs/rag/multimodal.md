# Multimodal RAG

Handles images, tables, and charts extracted from documents.

## Location

`app/services/rag/multimodal.py`

---

## Overview

The Multimodal RAG system:
- **Extracts images** from PDFs using PyMuPDF
- **Classifies content** as image, table, or chart
- **Generates descriptions** with Gemini Vision
- **Creates embeddings** from descriptions for cross-modal search
- **Enables text-to-image retrieval** - text queries find relevant images

---

## Architecture

```
PDF Document
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                   Image Extraction                          │
│                     (PyMuPDF)                               │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  For each page:                                      │   │
│  │  • Extract images with bbox                          │   │
│  │  • Capture surrounding text                          │   │
│  │  • Filter by min size (50x50)                        │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                   Vision Analysis                           │
│                  (Gemini Vision)                            │
│                                                             │
│  For each image:                                            │
│  • Classify: image, table, chart                            │
│  • Generate brief caption                                   │
│  • Generate detailed description                            │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                   Embedding                                 │
│              (gemini-embedding-001)                         │
│                                                             │
│  Embed: description + surrounding_text                      │
│  → vector (EMBEDDING_DIMENSIONS)                            │
└─────────────────────────────────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│              DocumentChunk Storage                          │
│                                                             │
│  content_type: 'image' | 'table' | 'chart'                 │
│  image_data: Binary image bytes                             │
│  caption: Brief one-line description                        │
│  description: Detailed description for embedding            │
│  embedding: vector from description (EMBEDDING_DIMENSIONS)  │
└─────────────────────────────────────────────────────────────┘
```

---

## Data Classes

### ContentType Enum

```python
class ContentType(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    CHART = "chart"
```

### ExtractedImage

```python
@dataclass
class ExtractedImage:
    page_number: int
    image_index: int
    image_data: bytes
    image_format: str
    width: int
    height: int
    bbox: Optional[Tuple[float, float, float, float]] = None
    surrounding_text: Optional[str] = None
```

### ProcessedImage

```python
@dataclass
class ProcessedImage:
    image_data: bytes
    image_format: str
    width: int
    height: int
    page_number: int
    caption: str  # Brief one-line caption
    description: str  # Detailed description for embedding
    content_type: ContentType
    embedding: List[float]
    surrounding_text: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
```

### MultimodalExtractionResult

```python
@dataclass
class MultimodalExtractionResult:
    file_id: UUID
    images_extracted: int
    images_processed: int
    tables_detected: int
    charts_detected: int
    errors: List[str] = field(default_factory=list)
```

---

## MultimodalProcessor Class

### Constructor

```python
def __init__(
    self,
    min_image_size: int = 50,
    max_images_per_page: int = 10,
    api_key: Optional[str] = None,
):
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `min_image_size` | `50` | Minimum width/height in pixels |
| `max_images_per_page` | `10` | Maximum images to extract per page |
| `api_key` | `settings.GOOGLE_API_KEY` | Google API key |

### Methods

| Method | Returns | Description |
|--------|---------|-------------|
| `extract_images_from_pdf(file_path)` | `List[ExtractedImage]` | Extract images with PyMuPDF |
| `process_image(image)` | `ProcessedImage` | Analyze and embed image |
| `process_pdf_multimodal(file_id, file_path, db)` | `MultimodalExtractionResult` | Full extraction pipeline |

---

## Image Extraction

### extract_images_from_pdf

```python
async def extract_images_from_pdf(
    self,
    file_path: Path,
) -> List[ExtractedImage]:
```

**Process:**
1. Open PDF with PyMuPDF
2. For each page:
   - Get list of images (`page.get_images()`)
   - Extract image bytes (`doc.extract_image(xref)`)
   - Get bounding box for positioning
   - Capture surrounding text (first 500 chars of page)
3. Filter images smaller than `min_image_size`
4. Limit to `max_images_per_page` per page

**Filters out:**
- Small images (likely icons/artifacts)
- Corrupted/unextractable images

---

## Vision Analysis

### _analyze_image

```python
async def _analyze_image(
    self,
    image_data: bytes,
    image_format: str,
) -> Tuple[str, ContentType, str]:
```

**Returns:** (caption, content_type, detailed_description)

**Gemini Vision Prompt:**
```
Analyze this image from a legal document for semantic search indexing.

1. CLASSIFICATION: Is this a "table", "chart", "image", or "other"?

2. CAPTION: A concise one-line description (max 100 chars)

3. DESCRIPTION: Comprehensive description optimized for text embedding:

   For TABLES:
   - All column headers and row labels
   - Key data values and figures
   - What the table is measuring or comparing

   For CHARTS/GRAPHS:
   - Chart type (bar, line, pie, etc.)
   - Axis labels and units
   - All data series names and values
   - Trends, peaks, valleys, patterns

   For IMAGES/DIAGRAMS:
   - Everything visible in the image
   - All text, labels, annotations
   - People, objects, locations

   For LEGAL DOCUMENTS:
   - Signatures, stamps, seals present
   - Dates and reference numbers
   - Party names and roles
```

---

## Embedding Strategy

### Why Description-Based Embedding?

1. **Cross-modal search**: Text queries should find images
2. **Semantic richness**: Descriptions capture meaning
3. **Context integration**: Surrounding text provides document context

```python
# Combine description with surrounding text
embedding_text = description
if image.surrounding_text:
    embedding_text = f"{description}\n\nContext from document: {image.surrounding_text}"

embedding = await self._generate_embedding(embedding_text)
```

---

## Full Processing Pipeline

### process_pdf_multimodal

```python
async def process_pdf_multimodal(
    self,
    file_id: UUID,
    file_path: Path,
    db: AsyncSession,
    extract_entities: bool = True,
) -> MultimodalExtractionResult:
```

**Steps:**
1. Extract all images from PDF
2. Get current max chunk_index for file
3. For each image:
   - Analyze with vision model
   - Generate embedding from description
   - Create DocumentChunk with:
     - `content_type`: image/table/chart
     - `image_data`: Binary bytes
     - `caption`: Brief caption
     - `description`: Detailed description
     - `embedding`: vector (via `EMBEDDING_DIMENSIONS`)
4. Commit to database

---

## MultimodalRetriever Class

### search

```python
async def search(
    self,
    query: str,
    file_id: UUID,
    db: AsyncSession,
    include_images: bool = True,
    include_text: bool = True,
    top_k: int = 10,
) -> List[DocumentChunk]:
```

Searches across text and image chunks using unified embeddings.

---

## Usage Examples

### Extract and Process Images

```python
from app.services.rag.multimodal import MultimodalProcessor

processor = MultimodalProcessor(min_image_size=100)

# Extract images
images = await processor.extract_images_from_pdf(Path("/path/to/contract.pdf"))
print(f"Found {len(images)} images")

# Process each image
for img in images:
    processed = await processor.process_image(img)
    if processed:
        print(f"Page {processed.page_number}: {processed.content_type.value}")
        print(f"  Caption: {processed.caption}")
        print(f"  Description: {processed.description[:100]}...")
```

### Full PDF Processing

```python
result = await processor.process_pdf_multimodal(
    file_id=file_id,
    file_path=pdf_path,
    db=db,
)

print(f"Extracted: {result.images_extracted}")
print(f"Processed: {result.images_processed}")
print(f"Tables: {result.tables_detected}")
print(f"Charts: {result.charts_detected}")
if result.errors:
    print(f"Errors: {result.errors}")
```

### Cross-Modal Search

```python
from app.services.rag.multimodal import MultimodalRetriever

retriever = MultimodalRetriever()

# Text query finds images
chunks = await retriever.search(
    query="revenue chart for Q4 2023",
    file_id=file_id,
    db=db,
    include_images=True,
    include_text=True,
)

for chunk in chunks:
    if chunk.content_type in ("image", "chart", "table"):
        print(f"Found {chunk.content_type}: {chunk.caption}")
        # chunk.image_data contains the binary image
```

---

## Database Schema

Image chunks stored in `document_chunks`:

```sql
-- Image chunk example
INSERT INTO document_chunks (
    file_id,
    chunk_index,
    content,          -- Brief caption
    content_type,     -- 'image', 'table', 'chart'
    image_data,       -- Binary image bytes (BYTEA)
    image_format,     -- 'png', 'jpg'
    image_width,
    image_height,
    caption,          -- Brief one-line caption
    description,      -- Detailed description for embedding
    surrounding_text, -- Text near image on page
    embedding,        -- vector (EMBEDDING_DIMENSIONS) from description
    page_number,
    chunk_metadata    -- {"image_index": 0, "bbox": [...]}
) VALUES (...);
```

---

## Vision Model Configuration

```python
# Settings
self.vision_model = settings.GEMINI_VISION_MODEL  # e.g., gemini-2.0-flash
self.embedding_model = settings.EMBEDDING_MODEL   # gemini-embedding-001
```

---

## Related

- [Indexer](./indexer.md) - Text indexing
- [Retriever](./retriever.md) - Basic retrieval
- [Enterprise Retriever](./enterprise-retriever.md) - Full pipeline
- [Clients](../llm-framework/clients.md) - GeminiClient vision
