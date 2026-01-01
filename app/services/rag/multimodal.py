"""
Multimodal RAG Service - Handles images, tables, and charts in documents.

This module:
1. Extracts images from PDFs using PyMuPDF
2. Processes images with Gemini Vision for understanding
3. Generates unified embeddings using multimodalembedding@001
4. Enables cross-modal search (text query can find relevant images)
"""

import io
import base64
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from pathlib import Path
from uuid import UUID
from enum import Enum

import httpx
from PIL import Image

from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.models.database import DocumentChunk, CaseFile

logger = logging.getLogger(__name__)


class ContentType(str, Enum):
    """Types of content in documents."""
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    CHART = "chart"


@dataclass
class ExtractedImage:
    """An image extracted from a document."""
    page_number: int
    image_index: int
    image_data: bytes
    image_format: str
    width: int
    height: int
    bbox: Optional[Tuple[float, float, float, float]] = None  # x0, y0, x1, y1
    surrounding_text: Optional[str] = None  # Text near the image on the page


@dataclass
class ProcessedImage:
    """An image with caption and embedding."""
    image_data: bytes
    image_format: str
    width: int
    height: int
    page_number: int
    caption: str
    description: str
    content_type: ContentType  # image, table, chart
    embedding: List[float]
    surrounding_text: Optional[str] = None  # Text near the image on the page
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MultimodalExtractionResult:
    """Result from multimodal extraction."""
    file_id: UUID
    images_extracted: int
    images_processed: int
    tables_detected: int
    charts_detected: int
    errors: List[str] = field(default_factory=list)


class MultimodalProcessor:
    """
    Processes multimodal content from documents.

    Uses:
    - PyMuPDF for image extraction
    - Gemini Vision for image understanding
    - multimodalembedding@001 for unified embeddings
    """

    def __init__(
        self,
        min_image_size: int = 50,  # Minimum width/height in pixels
        max_images_per_page: int = 10,
        api_key: Optional[str] = None,
    ):
        """Initialize the multimodal processor.

        Args:
            min_image_size: Minimum image dimension to process
            max_images_per_page: Maximum images to extract per page
            api_key: Google API key (defaults to settings)
        """
        self.min_image_size = min_image_size
        self.max_images_per_page = max_images_per_page
        self.api_key = api_key or settings.GOOGLE_API_KEY

        # Gemini endpoints
        self.vision_model = settings.GEMINI_VISION_MODEL
        self.embedding_model = settings.EMBEDDING_MODEL  # gemini-embedding-001
        # Note: multimodalembedding@001 requires Vertex AI for true image embeddings

    async def extract_images_from_pdf(
        self,
        file_path: Path,
    ) -> List[ExtractedImage]:
        """
        Extract images from a PDF file with surrounding text context.

        Args:
            file_path: Path to PDF file

        Returns:
            List of ExtractedImage objects
        """
        try:
            import pymupdf

            images = []
            with pymupdf.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    page_images = page.get_images(full=True)

                    # Get full page text for context
                    page_text = page.get_text() or ""

                    for img_index, img_info in enumerate(page_images[:self.max_images_per_page]):
                        try:
                            xref = img_info[0]
                            base_image = doc.extract_image(xref)

                            if not base_image:
                                continue

                            image_data = base_image["image"]
                            image_format = base_image.get("ext", "png")
                            width = base_image.get("width", 0)
                            height = base_image.get("height", 0)

                            # Skip small images (likely icons/artifacts)
                            if width < self.min_image_size or height < self.min_image_size:
                                continue

                            # Try to get bounding box for the image
                            bbox = None
                            surrounding_text = None
                            try:
                                # Get image placement info
                                image_list = page.get_image_info(xrefs=True)
                                for img in image_list:
                                    if img.get("xref") == xref:
                                        bbox = img.get("bbox")
                                        break

                                # Extract surrounding text (limit to ~500 chars around)
                                if page_text:
                                    # Use first 500 chars as context for the page
                                    surrounding_text = page_text[:500].strip()
                                    if len(page_text) > 500:
                                        surrounding_text += "..."
                            except Exception:
                                pass

                            images.append(ExtractedImage(
                                page_number=page_num + 1,
                                image_index=img_index,
                                image_data=image_data,
                                image_format=image_format,
                                width=width,
                                height=height,
                                bbox=bbox,
                                surrounding_text=surrounding_text,
                            ))

                        except Exception as e:
                            logger.warning(f"Error extracting image {img_index} from page {page_num}: {e}")

            logger.info(f"Extracted {len(images)} images from PDF")
            return images

        except ImportError:
            logger.error("PyMuPDF not installed")
            return []
        except Exception as e:
            logger.error(f"PDF image extraction error: {e}")
            return []

    async def process_image(
        self,
        image: ExtractedImage,
    ) -> Optional[ProcessedImage]:
        """
        Process an image with vision model and generate embedding.

        Args:
            image: ExtractedImage to process

        Returns:
            ProcessedImage with caption and embedding
        """
        try:
            # Get image caption and classification from Gemini Vision
            caption, content_type, description = await self._analyze_image(
                image.image_data,
                image.image_format,
            )

            # Generate embedding from detailed description for better retrieval
            # Combine description with surrounding text for richer context
            embedding_text = description
            if image.surrounding_text:
                embedding_text = f"{description}\n\nContext from document: {image.surrounding_text}"

            embedding = await self._generate_embedding(embedding_text)

            return ProcessedImage(
                image_data=image.image_data,
                image_format=image.image_format,
                width=image.width,
                height=image.height,
                page_number=image.page_number,
                caption=caption,
                description=description,
                content_type=content_type,
                embedding=embedding,
                surrounding_text=image.surrounding_text,
                metadata={
                    "image_index": image.image_index,
                    "bbox": image.bbox,
                },
            )

        except Exception as e:
            logger.error(f"Image processing error: {e}")
            return None

    async def _analyze_image(
        self,
        image_data: bytes,
        image_format: str,
    ) -> Tuple[str, ContentType, str]:
        """
        Analyze image with Gemini Vision.

        Returns:
            Tuple of (caption, content_type, detailed_description)
        """
        try:
            # Convert image to base64
            image_b64 = base64.b64encode(image_data).decode('utf-8')

            # Determine MIME type
            mime_type = f"image/{image_format}"
            if image_format == "jpg":
                mime_type = "image/jpeg"

            # Build request for Gemini Vision
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.vision_model}:generateContent"

            prompt = """Analyze this image from a legal document thoroughly for semantic search indexing.

1. CLASSIFICATION: Is this a "table", "chart", "image" (photo/diagram), or "other"?

2. CAPTION: A concise one-line description (max 100 chars)

3. DESCRIPTION: Write a comprehensive description optimized for text embedding and retrieval.
   Include ALL of the following that apply:

   For TABLES:
   - All column headers and row labels
   - Key data values and figures
   - What the table is measuring or comparing
   - Any totals, averages, or summary rows
   - The purpose and context of the data

   For CHARTS/GRAPHS:
   - Chart type (bar, line, pie, scatter, etc.)
   - Axis labels and units
   - All data series names and values
   - Trends, peaks, valleys, and patterns
   - Time periods or categories shown
   - What the chart demonstrates or proves

   For IMAGES/DIAGRAMS:
   - Everything visible in the image
   - All text, labels, and annotations
   - People, objects, locations depicted
   - Relationships and connections shown
   - Purpose and relevance to the document

   For LEGAL DOCUMENTS:
   - Signatures, stamps, seals present
   - Dates and reference numbers
   - Party names and roles
   - Document type and purpose

Write the description as flowing prose that will match semantic search queries.
Be specific with numbers, names, and facts - these are what users will search for.

Respond in JSON format:
{
    "classification": "table|chart|image|other",
    "caption": "Brief one-line caption",
    "description": "Comprehensive description..."
}"""

            payload = {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": image_b64
                            }
                        }
                    ]
                }],
                "generationConfig": {
                    "temperature": settings.GEMINI_TEMPERATURE,
                    "maxOutputTokens": settings.GEMINI_MAX_TOKENS,
                    "thinkingConfig": {
                        "thinkingBudget": settings.GEMINI_THINKING_BUDGET
                    }
                }
            }

            async with httpx.AsyncClient(timeout=settings.GEMINI_TIMEOUT) as client:
                response = await client.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()

            # Parse response
            text = result["candidates"][0]["content"]["parts"][0]["text"]

            # Try to parse JSON from response
            import json
            try:
                # Find JSON in response
                start = text.find("{")
                end = text.rfind("}") + 1
                if start >= 0 and end > start:
                    data = json.loads(text[start:end])

                    classification = data.get("classification", "image").lower()
                    if classification == "table":
                        content_type = ContentType.TABLE
                    elif classification == "chart":
                        content_type = ContentType.CHART
                    else:
                        content_type = ContentType.IMAGE

                    return (
                        data.get("caption", "Image from document"),
                        content_type,
                        data.get("description", ""),
                    )
            except json.JSONDecodeError:
                pass

            # Fallback: use raw text as caption
            return (text[:100], ContentType.IMAGE, text)

        except Exception as e:
            logger.error(f"Vision analysis error: {e}")
            return ("Image from document", ContentType.IMAGE, "")

    async def _generate_embedding(
        self,
        text: str,
    ) -> List[float]:
        """
        Generate embedding for text (or image caption).

        For true multimodal embeddings, use Vertex AI's multimodalembedding@001.
        This falls back to text embedding of the caption.
        """
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.embedding_model}:embedContent"

            payload = {
                "model": f"models/{self.embedding_model}",
                "content": {
                    "parts": [{"text": text}]
                }
            }

            async with httpx.AsyncClient(timeout=settings.GEMINI_TIMEOUT) as client:
                response = await client.post(
                    url,
                    params={"key": self.api_key},
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()

            return result["embedding"]["values"]

        except Exception as e:
            logger.error(f"Embedding generation error: {e}")
            return []

    async def process_pdf_multimodal(
        self,
        file_id: UUID,
        file_path: Path,
        db: AsyncSession,
        extract_entities: bool = True,
    ) -> MultimodalExtractionResult:
        """
        Process a PDF for multimodal content.

        Args:
            file_id: ID of the CaseFile
            file_path: Path to the PDF
            db: Database session
            extract_entities: Whether to run entity extraction on found content

        Returns:
            MultimodalExtractionResult
        """
        errors = []
        images_extracted = 0
        images_processed = 0
        tables_detected = 0
        charts_detected = 0

        try:
            # Extract images
            extracted_images = await self.extract_images_from_pdf(file_path)
            images_extracted = len(extracted_images)

            # Get current max chunk index for this file
            from sqlalchemy import select, func
            result = await db.execute(
                select(func.max(DocumentChunk.chunk_index))
                .where(DocumentChunk.file_id == file_id)
            )
            max_index = result.scalar() or -1
            chunk_index = max_index + 1

            # Process each image
            for image in extracted_images:
                processed = await self.process_image(image)

                if processed:
                    # Create DocumentChunk for image
                    chunk = DocumentChunk(
                        file_id=file_id,
                        chunk_index=chunk_index,
                        content=processed.caption,  # Brief caption as main content
                        page_number=processed.page_number,
                        content_type=processed.content_type.value,
                        image_data=processed.image_data,
                        image_format=processed.image_format,
                        image_width=processed.width,
                        image_height=processed.height,
                        caption=processed.caption,  # Brief one-line caption
                        description=processed.description,  # Detailed description for embedding
                        surrounding_text=processed.surrounding_text,  # Text near image on page
                        embedding=processed.embedding,
                        embedding_model=self.embedding_model,
                        chunk_metadata=processed.metadata,
                    )
                    db.add(chunk)
                    chunk_index += 1
                    images_processed += 1

                    if processed.content_type == ContentType.TABLE:
                        tables_detected += 1
                    elif processed.content_type == ContentType.CHART:
                        charts_detected += 1

            await db.commit()

            logger.info(
                f"Processed {images_processed}/{images_extracted} images, "
                f"{tables_detected} tables, {charts_detected} charts"
            )

            return MultimodalExtractionResult(
                file_id=file_id,
                images_extracted=images_extracted,
                images_processed=images_processed,
                tables_detected=tables_detected,
                charts_detected=charts_detected,
                errors=errors,
            )

        except Exception as e:
            logger.error(f"Multimodal processing error: {e}")
            errors.append(str(e))
            return MultimodalExtractionResult(
                file_id=file_id,
                images_extracted=images_extracted,
                images_processed=images_processed,
                tables_detected=tables_detected,
                charts_detected=charts_detected,
                errors=errors,
            )


class MultimodalRetriever:
    """
    Retrieves multimodal content (text + images) using unified search.
    """

    def __init__(
        self,
        processor: Optional[MultimodalProcessor] = None,
    ):
        self.processor = processor or MultimodalProcessor()

    async def search(
        self,
        query: str,
        file_id: UUID,
        db: AsyncSession,
        include_images: bool = True,
        include_text: bool = True,
        top_k: int = 10,
    ) -> List[DocumentChunk]:
        """
        Search across text and image chunks.

        Args:
            query: Search query
            file_id: File to search in
            db: Database session
            include_images: Include image results
            include_text: Include text results
            top_k: Number of results

        Returns:
            List of matching DocumentChunks
        """
        from sqlalchemy import select
        import numpy as np

        # Generate query embedding
        query_embedding = await self.processor._generate_embedding(query)

        if not query_embedding:
            return []

        # Build content type filter
        content_types = []
        if include_text:
            content_types.append("text")
        if include_images:
            content_types.extend(["image", "table", "chart"])

        # Get chunks
        result = await db.execute(
            select(DocumentChunk)
            .where(DocumentChunk.file_id == file_id)
            .where(DocumentChunk.content_type.in_(content_types))
            .where(DocumentChunk.embedding.isnot(None))
        )
        chunks = result.scalars().all()

        # Calculate similarities
        scored_chunks = []
        query_vec = np.array(query_embedding)

        for chunk in chunks:
            if chunk.embedding:
                chunk_vec = np.array(chunk.embedding)

                # Cosine similarity
                dot = np.dot(query_vec, chunk_vec)
                norm_q = np.linalg.norm(query_vec)
                norm_c = np.linalg.norm(chunk_vec)

                if norm_q > 0 and norm_c > 0:
                    similarity = dot / (norm_q * norm_c)
                    scored_chunks.append((chunk, similarity))

        # Sort by similarity and return top k
        scored_chunks.sort(key=lambda x: x[1], reverse=True)

        return [chunk for chunk, _ in scored_chunks[:top_k]]
