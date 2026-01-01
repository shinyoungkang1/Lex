"""
Document Processing Pipeline - Orchestrates the full document processing flow.

When a document is uploaded:
1. Index text chunks with embeddings (RAG)
2. Extract images and process with vision (Multimodal)
3. Extract entities to ontology (Entity Extraction)
4. Sync entities to knowledge graph (Graph Sync)
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Callable
from uuid import UUID
from datetime import datetime
from enum import Enum
from pathlib import Path

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, update

from app.config import settings
from app.models.database import CaseFile, DocumentChunk, Case

logger = logging.getLogger(__name__)


class ProcessingStatus(str, Enum):
    """Status of document processing."""
    PENDING = "pending"
    INDEXING = "indexing"
    EXTRACTING_IMAGES = "extracting_images"
    EXTRACTING_ENTITIES = "extracting_entities"
    SYNCING_GRAPH = "syncing_graph"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class ProcessingResult:
    """Result of document processing."""
    file_id: UUID
    status: ProcessingStatus
    chunks_created: int = 0
    images_extracted: int = 0
    entities_extracted: Dict[str, int] = field(default_factory=dict)
    graph_nodes_created: int = 0
    errors: List[str] = field(default_factory=list)
    processing_time_ms: int = 0


# In-memory status tracking (use Redis in production)
_processing_status: Dict[str, ProcessingStatus] = {}


class DocumentProcessor:
    """
    Orchestrates the full document processing pipeline.

    Pipeline steps:
    1. Text indexing → DocumentChunks with embeddings
    2. Image extraction → Image chunks with captions
    3. Entity extraction → Ontology tables
    4. Graph sync → Apache AGE nodes/edges
    """

    def __init__(
        self,
        db_session_factory: Callable[[], AsyncSession],
    ):
        """Initialize the document processor.

        Args:
            db_session_factory: Factory to create database sessions
        """
        self.db_session_factory = db_session_factory

        # Lazy imports to avoid circular dependencies
        self._indexer = None
        self._multimodal = None
        self._extractor = None
        self._graph_sync = None

    @property
    def indexer(self):
        """Lazy load document indexer."""
        if self._indexer is None:
            from app.services.rag.indexer import DocumentIndexer
            self._indexer = DocumentIndexer()
        return self._indexer

    @property
    def multimodal(self):
        """Lazy load multimodal processor."""
        if self._multimodal is None:
            from app.services.rag.multimodal import MultimodalProcessor
            self._multimodal = MultimodalProcessor()
        return self._multimodal

    @property
    def extractor(self):
        """Lazy load entity extractor."""
        if self._extractor is None:
            from app.services.extraction.extractor import EntityExtractor
            self._extractor = EntityExtractor()
        return self._extractor

    @property
    def graph_sync(self):
        """Lazy load graph sync service."""
        if self._graph_sync is None:
            from app.services.graph.sync import GraphSync
            self._graph_sync = GraphSync()
        return self._graph_sync

    async def process_file(
        self,
        file_id: UUID,
        db: AsyncSession,
        skip_indexing: bool = False,
        skip_multimodal: bool = False,
        skip_extraction: bool = False,
        skip_graph_sync: bool = False,
    ) -> ProcessingResult:
        """
        Process a single file through the full pipeline.

        Args:
            file_id: ID of the CaseFile to process
            db: Database session
            skip_indexing: Skip text indexing step
            skip_multimodal: Skip image extraction step
            skip_extraction: Skip entity extraction step
            skip_graph_sync: Skip graph sync step

        Returns:
            ProcessingResult with statistics
        """
        start_time = datetime.utcnow()
        result = ProcessingResult(file_id=file_id, status=ProcessingStatus.PENDING)

        try:
            # Get file info
            file_result = await db.execute(
                select(CaseFile).where(CaseFile.id == file_id)
            )
            case_file = file_result.scalar_one_or_none()

            if not case_file:
                result.status = ProcessingStatus.FAILED
                result.errors.append(f"File not found: {file_id}")
                return result

            # Build full file path
            file_path = settings.CASE_FILES_DIR / str(case_file.case_id) / case_file.filepath

            if not file_path.exists():
                result.status = ProcessingStatus.FAILED
                result.errors.append(f"File not found on disk: {file_path}")
                return result

            # Step 1: Text Indexing
            if not skip_indexing:
                _processing_status[str(file_id)] = ProcessingStatus.INDEXING
                try:
                    chunks_created = await self._index_document(
                        file_id=file_id,
                        file_path=file_path,
                        file_type=case_file.file_type,
                        db=db,
                    )
                    result.chunks_created = chunks_created
                    logger.info(f"Indexed {chunks_created} chunks for file {file_id}")
                except Exception as e:
                    logger.error(f"Indexing error: {e}")
                    result.errors.append(f"Indexing failed: {str(e)}")

            # Step 2: Multimodal Processing (for PDFs)
            if not skip_multimodal and case_file.file_type == "pdf":
                _processing_status[str(file_id)] = ProcessingStatus.EXTRACTING_IMAGES
                try:
                    multimodal_result = await self.multimodal.process_pdf_multimodal(
                        file_id=file_id,
                        file_path=file_path,
                        db=db,
                    )
                    result.images_extracted = multimodal_result.images_processed
                    logger.info(f"Extracted {multimodal_result.images_processed} images from file {file_id}")
                except Exception as e:
                    logger.error(f"Multimodal processing error: {e}")
                    result.errors.append(f"Multimodal processing failed: {str(e)}")

            # Step 3: Entity Extraction
            if not skip_extraction:
                _processing_status[str(file_id)] = ProcessingStatus.EXTRACTING_ENTITIES
                try:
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
                    logger.info(f"Extracted entities from file {file_id}: {result.entities_extracted}")

                    # Step 4: Graph Sync (only if extraction succeeded)
                    if not skip_graph_sync and extraction_result.contract_id:
                        _processing_status[str(file_id)] = ProcessingStatus.SYNCING_GRAPH
                        try:
                            sync_result = await self.graph_sync.sync_contract(
                                contract_id=extraction_result.contract_id,
                                db=db,
                            )
                            result.graph_nodes_created = (
                                sync_result.get("parties", 0) +
                                sync_result.get("clauses", 0) +
                                sync_result.get("obligations", 0)
                            )
                            logger.info(f"Synced contract {extraction_result.contract_id} to graph")
                        except Exception as e:
                            logger.error(f"Graph sync error: {e}")
                            result.errors.append(f"Graph sync failed: {str(e)}")

                except Exception as e:
                    logger.error(f"Entity extraction error: {e}")
                    result.errors.append(f"Entity extraction failed: {str(e)}")

            # Update file status
            await db.execute(
                update(CaseFile)
                .where(CaseFile.id == file_id)
                .values(
                    is_indexed=True,
                    indexed_at=datetime.utcnow(),
                    chunk_count=result.chunks_created + result.images_extracted,
                )
            )
            await db.commit()

            # Calculate processing time
            end_time = datetime.utcnow()
            result.processing_time_ms = int((end_time - start_time).total_seconds() * 1000)

            # Set final status
            if result.errors:
                result.status = ProcessingStatus.COMPLETED  # Partial success
            else:
                result.status = ProcessingStatus.COMPLETED

            _processing_status[str(file_id)] = result.status
            return result

        except Exception as e:
            logger.error(f"Processing pipeline error: {e}")
            result.status = ProcessingStatus.FAILED
            result.errors.append(str(e))
            _processing_status[str(file_id)] = ProcessingStatus.FAILED
            return result

    async def _index_document(
        self,
        file_id: UUID,
        file_path: Path,
        file_type: str,
        db: AsyncSession,
    ) -> int:
        """Index document text into chunks with embeddings."""
        from app.services.rag.indexer import DocumentIndexer, ChunkingStrategy

        # Extract text based on file type
        text = ""
        if file_type == "pdf":
            text = await self._extract_pdf_text(file_path)
        elif file_type in ["docx", "doc"]:
            text = await self._extract_docx_text(file_path)
        elif file_type in ["txt", "md"]:
            text = file_path.read_text()
        else:
            logger.warning(f"Unsupported file type for indexing: {file_type}")
            return 0

        if not text.strip():
            logger.warning(f"No text extracted from file: {file_path}")
            return 0

        # Use indexer to chunk and embed
        indexer = DocumentIndexer()
        chunks_created = await indexer.index_document(
            file_id=file_id,
            content=text,
            db=db,
            strategy=ChunkingStrategy.SEMANTIC,
        )

        return chunks_created

    async def _extract_pdf_text(self, file_path: Path) -> str:
        """Extract text from PDF."""
        try:
            import pymupdf
            text_parts = []
            with pymupdf.open(file_path) as doc:
                for page in doc:
                    text_parts.append(page.get_text())
            return "\n\n".join(text_parts)
        except Exception as e:
            logger.error(f"PDF text extraction error: {e}")
            return ""

    async def _extract_docx_text(self, file_path: Path) -> str:
        """Extract text from DOCX."""
        try:
            import docx
            doc = docx.Document(file_path)
            return "\n\n".join([p.text for p in doc.paragraphs])
        except Exception as e:
            logger.error(f"DOCX text extraction error: {e}")
            return ""

    async def process_case(
        self,
        case_id: UUID,
        db: AsyncSession,
        reprocess: bool = False,
    ) -> Dict[str, Any]:
        """
        Process all files in a case.

        Args:
            case_id: Case to process
            db: Database session
            reprocess: Whether to reprocess already-indexed files

        Returns:
            Summary of processing results
        """
        # Get files
        query = select(CaseFile).where(CaseFile.case_id == case_id)
        if not reprocess:
            query = query.where(CaseFile.is_indexed == False)

        result = await db.execute(query)
        files = result.scalars().all()

        results = []
        for file in files:
            file_result = await self.process_file(file.id, db)
            results.append(file_result)

        return {
            "case_id": str(case_id),
            "files_processed": len(results),
            "total_chunks": sum(r.chunks_created for r in results),
            "total_images": sum(r.images_extracted for r in results),
            "errors": [e for r in results for e in r.errors],
        }

    @staticmethod
    def get_status(file_id: UUID) -> ProcessingStatus:
        """Get current processing status for a file."""
        return _processing_status.get(str(file_id), ProcessingStatus.PENDING)


async def process_file_background(
    file_id: UUID,
    db_session_factory: Callable[[], AsyncSession],
):
    """
    Background task to process a file.

    Use with FastAPI BackgroundTasks or asyncio.create_task.
    """
    processor = DocumentProcessor(db_session_factory)

    async with db_session_factory() as db:
        result = await processor.process_file(file_id, db)
        logger.info(f"Background processing complete for {file_id}: {result.status}")
        return result
