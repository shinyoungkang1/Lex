"""
Document Indexer - Indexes documents for RAG retrieval.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, BinaryIO
from pathlib import Path
from enum import Enum
from uuid import UUID
import asyncio

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete

from app.config import settings
from app.models.database import DocumentChunk, CaseFile
from app.services.llm.gemini import GeminiClient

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
                        chunk_metadata={
                            "start_char": chunk.start_char,
                            "end_char": chunk.end_char,
                            **(chunk.metadata or {}),
                        },
                    )
                    db.add(db_chunk)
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

            # Extract text based on file type
            text = await self._extract_text(file_path, case_file.file_type)

            if not text:
                return IndexingResult(
                    file_id=file_id,
                    chunks_created=0,
                    total_chars=0,
                    success=False,
                    error="Could not extract text from file",
                )

            # Delete existing chunks for this file
            await db.execute(
                delete(DocumentChunk).where(DocumentChunk.file_id == file_id)
            )

            # Chunk the text
            chunks = self._chunk_text(text, strategy)

            if not chunks:
                return IndexingResult(
                    file_id=file_id,
                    chunks_created=0,
                    total_chars=len(text),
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
                            case_id=case_id,
                            chunk_index=i + j,
                            content=chunk.content,
                            embedding=embedding,
                            start_char=chunk.start_char,
                            end_char=chunk.end_char,
                            page_number=chunk.page_number,
                            section=chunk.section,
                            metadata=chunk.metadata,
                        )
                        db.add(db_chunk)
                        chunks_created += 1

                except Exception as e:
                    logger.error(f"Error embedding batch: {e}")
                    continue

            # Mark file as indexed
            case_file.is_indexed = True

            await db.flush()

            logger.info(f"Indexed file {file_id}: {chunks_created} chunks")

            return IndexingResult(
                file_id=file_id,
                chunks_created=chunks_created,
                total_chars=len(text),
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
            if case_file.file_type in ['pdf', 'docx', 'doc', 'txt', 'md']:
                result = await self.index_file(
                    case_file.id,
                    case_id,
                    db,
                )
                results.append(result)

        return results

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

        Args:
            text: Text to chunk

        Returns:
            List of ChunkInfo
        """
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = ""
        current_start = 0

        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            if len(current_chunk) + len(para) + 2 <= self.chunk_size:
                if current_chunk:
                    current_chunk += "\n\n"
                current_chunk += para
            else:
                if current_chunk:
                    chunks.append(ChunkInfo(
                        content=current_chunk,
                        start_char=current_start,
                        end_char=current_start + len(current_chunk),
                    ))
                current_start = current_start + len(current_chunk) + 2
                current_chunk = para

        if current_chunk:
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
