"""
Document Indexer - Indexes documents for RAG retrieval.

Uses Gemini for structured extraction from PDFs with semantic chunking.
"""

import logging
import json
import base64
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, BinaryIO
from pathlib import Path
from enum import Enum
from uuid import UUID
import asyncio

import httpx
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.config import settings
from app.models.database import DocumentChunk, CaseFile, DocumentCitation, DocumentStructure
from app.models.ontology import LegalReference, LegalSourceType
from app.services.llm.gemini import GeminiClient
from app.services.rag.citation_extractor import CitationExtractor, CitationType, StructureNode, extract_citations_from_chunk
from app.services.rag.chunk_validator import ChunkValidator, ChunkDisposition

logger = logging.getLogger(__name__)


class ChunkingStrategy(str, Enum):
    """Document chunking strategies."""
    FIXED_SIZE = "fixed_size"       # Fixed character count
    PARAGRAPH = "paragraph"          # Split by paragraphs
    SEMANTIC = "semantic"            # Semantic boundaries
    LEGAL_SECTION = "legal_section"  # Legal document sections


@dataclass
class ChunkInfo:
    """Information about a document chunk."""
    content: str
    start_char: int
    end_char: int
    page_number: Optional[int] = None
    section: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IndexingResult:
    """Result from indexing a document."""
    file_id: UUID
    chunks_created: int
    total_chars: int
    success: bool
    error: Optional[str] = None


@dataclass
class StructuredDocument:
    """Structured representation of a document extracted by Gemini."""
    title: str
    pages: List[Dict[str, Any]]
    raw_json: Dict[str, Any]


class DocumentIndexer:
    """Indexes documents for RAG retrieval using Gemini embeddings."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ):
        """Initialize the document indexer.

        Args:
            gemini_client: Gemini client for embeddings
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks
        """
        self.gemini = gemini_client or GeminiClient()
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    async def index_document(
        self,
        file_id: UUID,
        content: str,
        db: AsyncSession,
        strategy: ChunkingStrategy = ChunkingStrategy.PARAGRAPH,
    ) -> int:
        """Index document content directly.

        Args:
            file_id: ID of the file
            content: Text content to index
            db: Database session
            strategy: Chunking strategy to use

        Returns:
            Number of chunks created
        """
        if not content.strip():
            return 0

        # Get case_id from file
        result = await db.execute(
            select(CaseFile).where(CaseFile.id == file_id)
        )
        case_file = result.scalar_one_or_none()
        if not case_file:
            logger.error(f"File not found: {file_id}")
            return 0

        case_id = case_file.case_id

        # Delete existing chunks for this file
        await db.execute(
            delete(DocumentChunk).where(DocumentChunk.file_id == file_id)
        )

        # Chunk the text
        chunks = self._chunk_text(content, strategy)

        if not chunks:
            return 0

        # Generate embeddings in batches
        batch_size = 20
        chunks_created = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]
            texts = [c.content for c in batch]

            try:
                embeddings = await self.gemini.embed_batch(texts)

                for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                    db_chunk = DocumentChunk(
                        file_id=file_id,
                        chunk_index=i + j,
                        content=chunk.content,
                        embedding=embedding,
                        embedding_model=settings.EMBEDDING_MODEL,
                        page_number=chunk.page_number,
                        section=chunk.section,
                        start_char=chunk.start_char,
                        end_char=chunk.end_char,
                        chunk_metadata=chunk.metadata or {},
                    )
                    db.add(db_chunk)
                    await db.flush()  # Get chunk ID for citations

                    # Extract and store citations from this chunk
                    citations = extract_citations_from_chunk(
                        chunk.content, chunk.start_char
                    )
                    for citation in citations:
                        db_citation = DocumentCitation(
                            source_chunk_id=db_chunk.id,
                            citation_text=citation["citation_text"],
                            citation_type=citation["citation_type"],
                            confidence=0.8,  # Regex-based extraction
                        )
                        db.add(db_citation)

                    # Create LegalReference records for statute/case/regulation citations
                    await self._create_legal_references(citations, db_chunk.id, db)

                    chunks_created += 1

            except Exception as e:
                logger.error(f"Error embedding batch: {e}")
                continue

        await db.flush()
        logger.info(f"Indexed {chunks_created} chunks for file {file_id}")

        return chunks_created

    async def index_file(
        self,
        file_id: UUID,
        case_id: UUID,
        db: AsyncSession,
        strategy: ChunkingStrategy = ChunkingStrategy.PARAGRAPH,
    ) -> IndexingResult:
        """Index a file for RAG retrieval.

        Args:
            file_id: ID of the file to index
            case_id: ID of the case
            db: Database session
            strategy: Chunking strategy to use

        Returns:
            IndexingResult with status
        """
        try:
            # Get file info
            result = await db.execute(
                select(CaseFile).where(CaseFile.id == file_id)
            )
            case_file = result.scalar_one_or_none()

            if not case_file:
                return IndexingResult(
                    file_id=file_id,
                    chunks_created=0,
                    total_chars=0,
                    success=False,
                    error="File not found",
                )

            # Get file path
            file_path = settings.CASE_FILES_DIR / str(case_id) / case_file.filepath

            if not file_path.exists():
                return IndexingResult(
                    file_id=file_id,
                    chunks_created=0,
                    total_chars=0,
                    success=False,
                    error="File not found on disk",
                )

            # Delete existing chunks for this file
            await db.execute(
                delete(DocumentChunk).where(DocumentChunk.file_id == file_id)
            )

            # Extract and chunk using Gemini structured extraction
            chunks = await self._extract_and_chunk(file_path, case_file.file_type)

            if not chunks:
                return IndexingResult(
                    file_id=file_id,
                    chunks_created=0,
                    total_chars=0,
                    success=False,
                    error="No chunks created",
                )

            # Generate embeddings in batches
            batch_size = 20
            chunks_created = 0

            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                texts = [c.content for c in batch]

                try:
                    embeddings = await self.gemini.embed_batch(texts)

                    for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                        db_chunk = DocumentChunk(
                            file_id=file_id,
                            chunk_index=i + j,
                            content=chunk.content,
                            embedding=embedding,
                            embedding_model=settings.EMBEDDING_MODEL,
                            page_number=chunk.page_number,
                            section=chunk.section,
                            start_char=chunk.start_char,
                            end_char=chunk.end_char,
                            chunk_metadata=chunk.metadata or {},
                        )
                        db.add(db_chunk)
                        await db.flush()  # Get chunk ID for citations

                        # Extract and store citations from this chunk
                        citations = extract_citations_from_chunk(
                            chunk.content, chunk.start_char
                        )
                        for citation in citations:
                            db_citation = DocumentCitation(
                                source_chunk_id=db_chunk.id,
                                citation_text=citation["citation_text"],
                                citation_type=citation["citation_type"],
                                confidence=0.8,  # Regex-based extraction
                            )
                            db.add(db_citation)

                        # Create LegalReference records for statute/case/regulation citations
                        await self._create_legal_references(citations, db_chunk.id, db)

                        chunks_created += 1

                except Exception as e:
                    logger.error(f"Error embedding batch: {e}")
                    continue

            # Extract and store document structure for hierarchy traversal
            try:
                structure_nodes = await self._extract_and_store_structure(file_id, chunks, db)
            except Exception as e:
                logger.warning(f"Structure extraction failed for file {file_id}: {e}")
                structure_nodes = 0

            # Mark file as indexed
            case_file.is_indexed = True

            await db.flush()

            total_chars = sum(len(c.content) for c in chunks)
            logger.info(f"Indexed file {file_id}: {chunks_created} chunks, {structure_nodes} structure nodes, {total_chars} chars")

            return IndexingResult(
                file_id=file_id,
                chunks_created=chunks_created,
                total_chars=total_chars,
                success=True,
            )

        except Exception as e:
            logger.error(f"Indexing error for file {file_id}: {e}")
            return IndexingResult(
                file_id=file_id,
                chunks_created=0,
                total_chars=0,
                success=False,
                error=str(e),
            )

    async def index_case(
        self,
        case_id: UUID,
        db: AsyncSession,
    ) -> List[IndexingResult]:
        """Index all files in a case.

        Args:
            case_id: ID of the case
            db: Database session

        Returns:
            List of IndexingResult for each file
        """
        # Get all files in case
        result = await db.execute(
            select(CaseFile).where(CaseFile.case_id == case_id)
        )
        files = result.scalars().all()

        results = []
        for case_file in files:
            if case_file.file_type in ['pdf', 'docx', 'doc', 'txt', 'md', 'pptx', 'xlsx']:
                result = await self.index_file(
                    case_file.id,
                    case_id,
                    db,
                )
                results.append(result)

        return results

    async def _extract_and_store_structure(
        self,
        file_id: UUID,
        chunks: List[ChunkInfo],
        db: AsyncSession,
    ) -> int:
        """Extract document structure from chunks and store in DocumentStructure table.

        Uses CitationExtractor to identify Article/Section headers and builds
        a hierarchical structure that can be used during retrieval for context expansion.

        Args:
            file_id: ID of the file being indexed
            chunks: List of ChunkInfo from indexing
            db: Database session

        Returns:
            Number of structure nodes created
        """
        if not chunks:
            return 0

        # Reconstruct full text from chunks for structure extraction
        # Sort by start_char to ensure correct order
        sorted_chunks = sorted(chunks, key=lambda c: c.start_char)
        full_text = "\n\n".join(c.content for c in sorted_chunks)

        # Delete existing structure for this file
        await db.execute(
            delete(DocumentStructure).where(DocumentStructure.file_id == file_id)
        )

        # Extract structure using CitationExtractor
        extractor = CitationExtractor()
        structure_nodes = extractor.extract_structure(full_text)

        if not structure_nodes:
            return 0

        # Helper to find chunk containing a character position
        def find_chunk_at_position(char_pos: int) -> Optional[ChunkInfo]:
            for chunk in sorted_chunks:
                if chunk.start_char <= char_pos < chunk.end_char:
                    return chunk
            return None

        # Store structure nodes with hierarchy
        nodes_created = 0
        parent_map: Dict[int, UUID] = {}  # level -> most recent node id at that level

        for node in structure_nodes:
            # Find chunks that this structure node spans
            start_chunk = find_chunk_at_position(node.start_char)
            end_chunk = find_chunk_at_position(node.end_char)

            # Determine parent (first node at lower level)
            parent_id = None
            for level in range(node.level - 1, -1, -1):
                if level in parent_map:
                    parent_id = parent_map[level]
                    break

            db_node = DocumentStructure(
                file_id=file_id,
                parent_id=parent_id,
                level=node.level,
                label=node.label,
                title=node.title,
                # Note: start_chunk_id and end_chunk_id would require chunk IDs
                # but chunks don't have IDs yet at this point. We'll use character positions.
                sort_order=nodes_created,
            )
            db.add(db_node)
            await db.flush()  # Get the node ID

            # Update parent map for hierarchy
            parent_map[node.level] = db_node.id

            nodes_created += 1

        if nodes_created > 0:
            logger.info(f"Created {nodes_created} structure nodes for file {file_id}")

        return nodes_created

    async def _create_legal_references(
        self,
        citations: List[Dict],
        chunk_id: UUID,
        db: AsyncSession,
    ) -> int:
        """Create LegalReference records for extracted legal citations.

        For statutes, case law, and regulations, creates entries in the legal_references
        table. These can later be resolved to fetch external content.

        Args:
            citations: List of citation dicts from extract_citations_from_chunk
            chunk_id: ID of the chunk containing these citations
            db: Database session

        Returns:
            Number of LegalReference records created
        """
        if not citations:
            return 0

        # Map citation types to LegalSourceType
        TYPE_MAP = {
            "statute": LegalSourceType.STATUTE,
            "case_law": LegalSourceType.CASE_LAW,
            "regulation": LegalSourceType.REGULATION,
        }

        refs_created = 0
        seen_in_batch: set = set()  # Track citations added in this batch

        for citation in citations:
            citation_type = citation.get("citation_type")
            if citation_type not in TYPE_MAP:
                continue  # Skip internal references, exhibits, definitions, etc.

            normalized = citation.get("normalized_citation", citation.get("citation_text", ""))
            if not normalized or len(normalized) < 5:
                continue

            # Skip if already added in this batch
            if normalized in seen_in_batch:
                continue
            seen_in_batch.add(normalized)

            # Check if this citation already exists in database
            existing = await db.execute(
                select(LegalReference).where(LegalReference.citation == normalized)
            )
            if existing.scalar_one_or_none():
                continue  # Already exists, skip

            # Create new LegalReference
            ref = LegalReference(
                citation=normalized,
                source_type=TYPE_MAP[citation_type],
                is_verified=False,  # Will be verified when external content is fetched
            )
            db.add(ref)
            refs_created += 1

        if refs_created > 0:
            await db.flush()
            logger.debug(f"Created {refs_created} legal references from chunk {chunk_id}")

        return refs_created

    async def _extract_text(self, file_path: Path, file_type: str) -> str:
        """Extract text from a file.

        Args:
            file_path: Path to the file
            file_type: Type of file

        Returns:
            Extracted text
        """
        try:
            if file_type in ['txt', 'md']:
                return file_path.read_text(encoding='utf-8')

            elif file_type == 'pdf':
                return await self._extract_pdf_text(file_path)

            elif file_type in ['docx', 'doc']:
                return await self._extract_docx_text(file_path)

            else:
                logger.warning(f"Unsupported file type: {file_type}")
                return ""

        except Exception as e:
            logger.error(f"Text extraction error: {e}")
            return ""

    async def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF.

        Args:
            file_path: Path to PDF file

        Returns:
            Extracted text
        """
        try:
            import pymupdf

            text_parts = []
            with pymupdf.open(file_path) as doc:
                for page_num, page in enumerate(doc):
                    page_text = page.get_text()
                    if page_text:
                        text_parts.append(f"[Page {page_num + 1}]\n{page_text}")

            return "\n\n".join(text_parts)

        except ImportError:
            logger.error("PyMuPDF not installed")
            return ""
        except Exception as e:
            logger.error(f"PDF extraction error: {e}")
            return ""

    async def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX.

        Args:
            file_path: Path to DOCX file

        Returns:
            Extracted text
        """
        try:
            import docx

            doc = docx.Document(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n\n".join(paragraphs)

        except ImportError:
            logger.error("python-docx not installed")
            return ""
        except Exception as e:
            logger.error(f"DOCX extraction error: {e}")
            return ""

    async def _extract_with_gemini(self, pdf_path: Path) -> StructuredDocument:
        """Extract structured content from PDF using Gemini.

        Sends entire PDF to Gemini and gets back structured JSON with:
        - Sections with headings
        - Tables as markdown
        - Image descriptions
        - Page numbers

        Args:
            pdf_path: Path to PDF file

        Returns:
            StructuredDocument with extracted content
        """
        pdf_bytes = pdf_path.read_bytes()
        pdf_b64 = base64.b64encode(pdf_bytes).decode('utf-8')

        prompt = """Extract all content from this PDF as structured JSON with block type classification.

Output format:
{
  "title": "Document title or first heading",
  "pages": [
    {
      "page_number": 1,
      "blocks": [
        {
          "type": "heading",
          "level": 1,
          "content": "ARTICLE VII - TERMINATION"
        },
        {
          "type": "paragraph",
          "content": "Full text content of this paragraph or section..."
        },
        {
          "type": "list",
          "content": "1. First item\\n2. Second item"
        },
        {
          "type": "page_marker",
          "content": "45"
        }
      ],
      "tables": [
        {
          "caption": "Table caption if any",
          "markdown": "| col1 | col2 |\\n| --- | --- |\\n| val1 | val2 |"
        }
      ],
      "images": [
        {
          "description": "Detailed description of the image/chart/diagram"
        }
      ]
    }
  ]
}

Block types:
- "heading": Section headers like "ARTICLE VII", "Section 1.1", "TERMINATION" (include level 1-6 for hierarchy)
- "paragraph": Body text content, main document text
- "list": Bulleted or numbered lists
- "page_marker": Page numbers, footers, headers (e.g., "45", "Page 12 of 50", "- 12 -", running headers)
- "signature": Signature blocks, witness lines

Rules:
- Classify EVERY text block with the appropriate type
- Page numbers and running headers/footers MUST be type "page_marker"
- Extract ALL text exactly as written
- Preserve paragraph structure
- Format tables as markdown
- Describe ALL visual elements (charts, diagrams, signatures, stamps)

Return ONLY valid JSON, no markdown code blocks."""

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_VISION_MODEL}:generateContent"

        payload = {
            "contents": [{
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "application/pdf", "data": pdf_b64}}
                ]
            }],
            "generationConfig": {
                "temperature": 1,
                "maxOutputTokens": 100000,  # Need high limit for full document extraction
            }
        }

        # Large PDFs can take a while - use 10 minute timeout for extraction
        timeout = httpx.Timeout(connect=30, read=600, write=30, pool=30)
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.post(
                url,
                params={"key": settings.GOOGLE_API_KEY},
                json=payload
            )
            response.raise_for_status()
            result = response.json()

        # Check for truncation
        candidate = result["candidates"][0]
        finish_reason = candidate.get("finishReason", "")

        if finish_reason == "MAX_TOKENS":
            logger.warning(f"Response truncated for {pdf_path.name} - response exceeded max tokens")

        text = candidate["content"]["parts"][0]["text"]

        # Parse JSON (handle potential markdown code blocks)
        text = text.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]

        # Try to repair truncated JSON
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parsing failed, attempting repair: {e}")
            # Try to close open brackets and parse partial data
            repaired = self._repair_truncated_json(text)
            data = json.loads(repaired)

        logger.info(f"Extracted {len(data.get('pages', []))} pages from {pdf_path.name}")

        return StructuredDocument(
            title=data.get("title", "Untitled"),
            pages=data.get("pages", []),
            raw_json=data
        )

    def _repair_truncated_json(self, text: str) -> str:
        """Attempt to repair truncated JSON by closing open brackets.

        Args:
            text: Truncated JSON string

        Returns:
            Repaired JSON string (may still be invalid)
        """
        # Count open brackets/braces
        open_braces = text.count('{') - text.count('}')
        open_brackets = text.count('[') - text.count(']')

        # Trim to last complete structure
        # Find the last complete element (ending with }, ], ", or a number)
        import re
        # Remove any trailing incomplete string
        text = re.sub(r'"[^"]*$', '""', text)

        # Close any open structures
        text = text.rstrip(',\n\t ')  # Remove trailing commas
        text += ']' * open_brackets
        text += '}' * open_braces

        return text

    def _chunk_structured_document(self, doc: StructuredDocument) -> List[ChunkInfo]:
        """Chunk document by semantic blocks with type-based filtering.

        Uses block type classification from Gemini extraction to:
        - Skip page_marker blocks entirely (page numbers, headers, footers)
        - Track heading hierarchy for context
        - Prepend ancestor headings to content chunks

        Falls back to ChunkValidator for edge cases or old format documents.

        Args:
            doc: StructuredDocument from Gemini extraction

        Returns:
            List of ChunkInfo with semantic chunks
        """
        chunks = []
        validator = ChunkValidator()  # Fallback for edge cases
        current_headings: List[str] = []  # Stack of ancestor headings by level

        for page in doc.pages:
            page_num = page.get("page_number", 0)

            # New format: typed blocks
            blocks = page.get("blocks", [])

            # Backward compatibility: convert old sections format to blocks
            if not blocks and page.get("sections"):
                blocks = self._convert_sections_to_blocks(page.get("sections", []))

            for block in blocks:
                block_type = block.get("type", "paragraph")
                content = block.get("content", "").strip()

                if not content:
                    continue

                # Skip page markers entirely (page numbers, running headers/footers)
                if block_type == "page_marker":
                    continue

                # Track heading hierarchy
                if block_type == "heading":
                    level = block.get("level", 1)
                    # Trim stack to parent level, then add this heading
                    current_headings = current_headings[:level - 1]
                    current_headings.append(content)
                    continue  # Don't create chunk for heading alone

                # For content blocks (paragraph, list, signature), create chunk
                if block_type in ("paragraph", "list", "signature"):
                    # Additional validation as fallback
                    disposition = validator.validate(content)
                    if disposition == ChunkDisposition.DISCARD:
                        continue

                    # Build content with ancestor heading context
                    if current_headings:
                        heading_context = "\n".join(current_headings)
                        full_content = f"{heading_context}\n\n{content}"
                        section_name = current_headings[-1]
                    else:
                        full_content = content
                        section_name = None

                    chunks.append(ChunkInfo(
                        content=full_content,
                        start_char=0,
                        end_char=len(full_content),
                        page_number=page_num,
                        section=section_name,
                        metadata={
                            "doc_title": doc.title,
                            "section_type": block_type,
                            "ancestors": current_headings.copy() if current_headings else [],
                        }
                    ))

            # Chunk tables separately
            for table in page.get("tables", []):
                caption = table.get("caption", "Table")
                markdown = table.get("markdown", "")

                if markdown:
                    chunks.append(ChunkInfo(
                        content=f"{caption}\n\n{markdown}",
                        start_char=0,
                        end_char=len(markdown),
                        page_number=page_num,
                        section=caption,
                        metadata={
                            "doc_title": doc.title,
                            "section_type": "table",
                        }
                    ))

            # Chunk image descriptions
            for img in page.get("images", []):
                description = img.get("description", "")
                if description:
                    chunks.append(ChunkInfo(
                        content=f"[Image on page {page_num}] {description}",
                        start_char=0,
                        end_char=len(description),
                        page_number=page_num,
                        section="Image",
                        metadata={
                            "doc_title": doc.title,
                            "section_type": "image",
                        }
                    ))

        return chunks

    def _convert_sections_to_blocks(self, sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert old sections format to new blocks format for backward compatibility.

        Args:
            sections: List of section dicts with heading/content/type

        Returns:
            List of block dicts with type/level/content
        """
        blocks = []
        for section in sections:
            heading = section.get("heading")
            content = section.get("content", "")

            # If there's a heading, add it as a heading block
            if heading:
                blocks.append({
                    "type": "heading",
                    "level": 1,  # Default to level 1
                    "content": heading,
                })

            # Add content as paragraph block
            if content.strip():
                blocks.append({
                    "type": "paragraph",
                    "content": content,
                })

        return blocks

    async def _convert_to_pdf(self, file_path: Path) -> Optional[Path]:
        """Convert Office document to PDF using LibreOffice headless.

        Args:
            file_path: Path to Office document (DOCX, PPTX, XLSX)

        Returns:
            Path to generated PDF, or None on failure
        """
        temp_dir = Path("/tmp/lex_convert")
        temp_dir.mkdir(exist_ok=True)

        cmd = [
            "libreoffice", "--headless", "--convert-to", "pdf",
            "--outdir", str(temp_dir),
            str(file_path)
        ]

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await process.communicate()

            pdf_path = temp_dir / f"{file_path.stem}.pdf"
            if pdf_path.exists():
                logger.info(f"Converted {file_path.name} → {pdf_path.name}")
                return pdf_path
            else:
                logger.error(f"Conversion failed for {file_path}: {stderr.decode()}")
                return None

        except Exception as e:
            logger.error(f"Conversion error: {e}")
            return None

    async def _extract_and_chunk(self, file_path: Path, file_type: str) -> List[ChunkInfo]:
        """Extract content and return semantic chunks.

        Uses Gemini for PDFs (with structured extraction) and
        converts Office docs to PDF first.

        Args:
            file_path: Path to document
            file_type: File extension (pdf, docx, pptx, xlsx, txt, md)

        Returns:
            List of ChunkInfo with semantic chunks
        """
        # Plain text - use existing paragraph chunking
        if file_type in ['txt', 'md']:
            text = file_path.read_text(encoding='utf-8')
            return self._chunk_by_paragraph(text)

        # PDF - use Gemini structured extraction
        if file_type == 'pdf':
            try:
                doc = await self._extract_with_gemini(file_path)
                return self._chunk_structured_document(doc)
            except Exception as e:
                logger.error(f"Gemini extraction failed for {file_path}: {e}")
                # Fallback to PyMuPDF text extraction
                text = await self._extract_pdf_text(file_path)
                return self._chunk_by_paragraph(text)

        # Office docs - convert to PDF first, then Gemini
        if file_type in ['docx', 'doc', 'pptx', 'xlsx']:
            pdf_path = await self._convert_to_pdf(file_path)
            if pdf_path:
                try:
                    doc = await self._extract_with_gemini(pdf_path)
                    chunks = self._chunk_structured_document(doc)
                    return chunks
                except Exception as e:
                    logger.error(f"Gemini extraction failed: {e}")
                    return []
                finally:
                    if pdf_path.exists():
                        pdf_path.unlink()  # Clean up temp file
            else:
                # Fallback for DOCX if conversion fails
                if file_type in ['docx', 'doc']:
                    text = await self._extract_docx_text(file_path)
                    return self._chunk_by_paragraph(text)
                logger.error(f"Failed to convert {file_path.name}")
                return []

        logger.warning(f"Unsupported file type: {file_type}")
        return []

    def _chunk_text(
        self,
        text: str,
        strategy: ChunkingStrategy
    ) -> List[ChunkInfo]:
        """Chunk text using the specified strategy.

        Args:
            text: Text to chunk
            strategy: Chunking strategy

        Returns:
            List of ChunkInfo
        """
        if strategy == ChunkingStrategy.FIXED_SIZE:
            return self._chunk_fixed_size(text)
        elif strategy == ChunkingStrategy.PARAGRAPH:
            return self._chunk_by_paragraph(text)
        elif strategy == ChunkingStrategy.LEGAL_SECTION:
            return self._chunk_legal_sections(text)
        else:
            return self._chunk_by_paragraph(text)

    def _chunk_fixed_size(self, text: str) -> List[ChunkInfo]:
        """Chunk text into fixed-size chunks with overlap.

        Args:
            text: Text to chunk

        Returns:
            List of ChunkInfo
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at word boundary
            if end < len(text):
                # Look for space near end
                space_pos = text.rfind(' ', start + self.chunk_size - 100, end + 100)
                if space_pos > start:
                    end = space_pos

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(ChunkInfo(
                    content=chunk_text,
                    start_char=start,
                    end_char=end,
                ))

            start = end - self.chunk_overlap
            if start <= chunks[-1].start_char if chunks else 0:
                start = end  # Avoid infinite loop

        return chunks

    def _chunk_by_paragraph(self, text: str) -> List[ChunkInfo]:
        """Chunk text by paragraphs, combining small ones.

        Validates content to filter junk (page numbers) and merge short content.

        Args:
            text: Text to chunk

        Returns:
            List of ChunkInfo
        """
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        current_start = 0
        validator = ChunkValidator()

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            # Validate paragraph content
            disposition = validator.validate(para)

            if disposition == ChunkDisposition.DISCARD:
                # Junk content - skip entirely
                continue

            # For MERGE_NEXT, MERGE_PREV, or short content, just add to current chunk
            # The validator will catch truly junk content above

            if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n\n"
                current_chunk += para
            else:
                if current_chunk:
                    # Only create chunk if it's valid content (KEEP)
                    # MERGE_PREV/MERGE_NEXT at chunk boundaries shouldn't create standalone chunks
                    chunk_disposition = validator.validate(current_chunk)
                    if chunk_disposition == ChunkDisposition.KEEP:
                        chunks.append(ChunkInfo(
                            content=current_chunk,
                            start_char=current_start,
                            end_char=current_start + len(current_chunk),
                        ))
                current_start = current_start + len(current_chunk) + 2
                current_chunk = para

        if current_chunk:
            # Final chunk - validate before adding
            # Only keep if it's actually valid content (not something that needed merging)
            chunk_disposition = validator.validate(current_chunk)
            if chunk_disposition == ChunkDisposition.KEEP:
                chunks.append(ChunkInfo(
                    content=current_chunk,
                    start_char=current_start,
                    end_char=current_start + len(current_chunk),
                ))

        return chunks

    def _chunk_legal_sections(self, text: str) -> List[ChunkInfo]:
        """Chunk text by legal document sections.

        Args:
            text: Text to chunk

        Returns:
            List of ChunkInfo
        """
        import re

        # Common legal section patterns
        section_patterns = [
            r'^(?:ARTICLE|Article)\s+[IVXLCDM\d]+',
            r'^(?:SECTION|Section)\s+[\d.]+',
            r'^\d+\.\s+[A-Z]',
            r'^(?:WHEREAS|WHEREFORE|NOW, THEREFORE)',
            r'^(?:I+|[A-Z])\.\s+',
        ]

        combined_pattern = '|'.join(f'({p})' for p in section_patterns)

        # Split by section headers
        parts = re.split(f'({combined_pattern})', text, flags=re.MULTILINE)

        chunks = []
        current_section = None
        current_chunk = ""
        current_start = 0

        for part in parts:
            if not part or not part.strip():
                continue

            # Check if this is a section header
            is_header = any(re.match(p, part.strip()) for p in section_patterns)

            if is_header:
                # Save current chunk if exists
                if current_chunk.strip():
                    chunks.append(ChunkInfo(
                        content=current_chunk.strip(),
                        start_char=current_start,
                        end_char=current_start + len(current_chunk),
                        section=current_section,
                    ))
                current_section = part.strip()
                current_chunk = part
                current_start = text.find(part, current_start)
            else:
                current_chunk += part

                # Check if chunk is too large
                if len(current_chunk) > self.chunk_size:
                    sub_chunks = self._chunk_fixed_size(current_chunk)
                    for i, sc in enumerate(sub_chunks):
                        sc.section = current_section
                        sc.start_char += current_start
                        sc.end_char += current_start
                        chunks.append(sc)
                    current_chunk = ""
                    current_start = chunks[-1].end_char if chunks else 0

        if current_chunk.strip():
            chunks.append(ChunkInfo(
                content=current_chunk.strip(),
                start_char=current_start,
                end_char=current_start + len(current_chunk),
                section=current_section,
            ))

        return chunks
