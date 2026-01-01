"""
Case Manager - Manages legal cases and their files.
"""

import logging
import shutil
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, BinaryIO
from pathlib import Path
from uuid import UUID
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, delete, func

from app.config import settings
from app.models.database import Case, CaseFile, User, DocumentChunk, ChatSession
from app.services.rag.indexer import DocumentIndexer, IndexingResult

logger = logging.getLogger(__name__)


@dataclass
class CaseStats:
    """Statistics for a case."""
    total_files: int
    indexed_files: int
    total_chunks: int
    total_size_bytes: int
    chat_sessions: int
    created_at: datetime
    last_updated: datetime


@dataclass
class FileUploadResult:
    """Result of a file upload."""
    file_id: UUID
    filename: str
    size: int
    success: bool
    indexed: bool = False
    error: Optional[str] = None


class CaseManager:
    """Manages legal cases, files, and indexing."""

    def __init__(
        self,
        indexer: Optional[DocumentIndexer] = None,
    ):
        """Initialize the case manager.

        Args:
            indexer: Document indexer for RAG
        """
        self.indexer = indexer or DocumentIndexer()

    async def create_case(
        self,
        db: AsyncSession,
        title: str,
        owner_id: Optional[UUID] = None,
        case_number: Optional[str] = None,
        court: Optional[str] = None,
        judge: Optional[str] = None,
        client: Optional[str] = None,
        matter_type: Optional[str] = None,
    ) -> Case:
        """Create a new case.

        Args:
            db: Database session
            title: Case title
            owner_id: Owner user ID
            case_number: Court case number
            court: Court name
            judge: Assigned judge
            client: Client name
            matter_type: Type of legal matter

        Returns:
            Created Case
        """
        # Get or create owner
        if not owner_id:
            result = await db.execute(select(User).limit(1))
            user = result.scalar_one_or_none()
            if not user:
                user = User(email="system@example.com", name="System")
                db.add(user)
                await db.flush()
            owner_id = user.id

        case = Case(
            owner_id=owner_id,
            title=title,
            case_number=case_number,
            court=court,
            judge=judge,
            client=client,
            matter_type=matter_type,
        )

        db.add(case)
        await db.flush()

        # Create case directory
        case_dir = settings.CASE_FILES_DIR / str(case.id)
        case_dir.mkdir(parents=True, exist_ok=True)

        # Create subdirectories
        (case_dir / "pleadings").mkdir(exist_ok=True)
        (case_dir / "discovery").mkdir(exist_ok=True)
        (case_dir / "evidence").mkdir(exist_ok=True)
        (case_dir / "correspondence").mkdir(exist_ok=True)
        (case_dir / "research").mkdir(exist_ok=True)
        (case_dir / "generated").mkdir(exist_ok=True)

        logger.info(f"Created case: {case.id} - {title}")

        return case

    async def get_case(
        self,
        db: AsyncSession,
        case_id: UUID,
    ) -> Optional[Case]:
        """Get a case by ID.

        Args:
            db: Database session
            case_id: Case ID

        Returns:
            Case or None
        """
        result = await db.execute(select(Case).where(Case.id == case_id))
        return result.scalar_one_or_none()

    async def list_cases(
        self,
        db: AsyncSession,
        owner_id: Optional[UUID] = None,
        status: Optional[str] = None,
    ) -> List[Case]:
        """List cases with optional filters.

        Args:
            db: Database session
            owner_id: Filter by owner
            status: Filter by status

        Returns:
            List of cases
        """
        query = select(Case)

        if owner_id:
            query = query.where(Case.owner_id == owner_id)
        if status:
            query = query.where(Case.status == status)

        query = query.order_by(Case.created_at.desc())

        result = await db.execute(query)
        return list(result.scalars().all())

    async def delete_case(
        self,
        db: AsyncSession,
        case_id: UUID,
    ) -> bool:
        """Delete a case and all its files.

        Args:
            db: Database session
            case_id: Case ID

        Returns:
            True if deleted
        """
        case = await self.get_case(db, case_id)
        if not case:
            return False

        # Delete case directory
        case_dir = settings.CASE_FILES_DIR / str(case_id)
        if case_dir.exists():
            shutil.rmtree(case_dir)

        # Delete from database (cascades to files, chunks, sessions)
        await db.delete(case)

        logger.info(f"Deleted case: {case_id}")
        return True

    async def get_case_stats(
        self,
        db: AsyncSession,
        case_id: UUID,
    ) -> Optional[CaseStats]:
        """Get statistics for a case.

        Args:
            db: Database session
            case_id: Case ID

        Returns:
            CaseStats or None
        """
        case = await self.get_case(db, case_id)
        if not case:
            return None

        # Get file stats
        file_result = await db.execute(
            select(
                func.count(CaseFile.id),
                func.sum(CaseFile.file_size),
                func.sum(func.cast(CaseFile.is_indexed, Integer)),
            ).where(CaseFile.case_id == case_id)
        )
        from sqlalchemy import Integer
        file_stats = file_result.one()

        # Get chunk count
        chunk_result = await db.execute(
            select(func.count(DocumentChunk.id))
            .where(DocumentChunk.case_id == case_id)
        )
        chunk_count = chunk_result.scalar() or 0

        # Get session count
        session_result = await db.execute(
            select(func.count(ChatSession.id))
            .where(ChatSession.case_id == case_id)
        )
        session_count = session_result.scalar() or 0

        return CaseStats(
            total_files=file_stats[0] or 0,
            indexed_files=file_stats[2] or 0,
            total_chunks=chunk_count,
            total_size_bytes=file_stats[1] or 0,
            chat_sessions=session_count,
            created_at=case.created_at,
            last_updated=case.updated_at,
        )

    async def upload_file(
        self,
        db: AsyncSession,
        case_id: UUID,
        filename: str,
        content: bytes,
        category: str = "uploads",
        subcategory: Optional[str] = None,
        mime_type: Optional[str] = None,
        auto_index: bool = True,
    ) -> FileUploadResult:
        """Upload a file to a case.

        Args:
            db: Database session
            case_id: Case ID
            filename: Original filename
            content: File content
            category: File category
            subcategory: Optional subcategory
            mime_type: MIME type
            auto_index: Whether to auto-index

        Returns:
            FileUploadResult
        """
        case = await self.get_case(db, case_id)
        if not case:
            return FileUploadResult(
                file_id=UUID(int=0),
                filename=filename,
                size=len(content),
                success=False,
                error="Case not found",
            )

        try:
            # Determine destination path
            if subcategory:
                dest_dir = settings.CASE_FILES_DIR / str(case_id) / category / subcategory
            else:
                dest_dir = settings.CASE_FILES_DIR / str(case_id) / category

            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / filename

            # Handle duplicate filenames
            counter = 1
            original_stem = dest_path.stem
            while dest_path.exists():
                dest_path = dest_dir / f"{original_stem}_{counter}{dest_path.suffix}"
                counter += 1

            # Write file
            dest_path.write_bytes(content)

            # Get file type
            file_type = filename.split('.')[-1].lower() if '.' in filename else 'unknown'

            # Create database record
            case_file = CaseFile(
                case_id=case_id,
                filename=dest_path.name,
                filepath=str(dest_path.relative_to(settings.CASE_FILES_DIR / str(case_id))),
                category=category,
                subcategory=subcategory,
                file_type=file_type,
                file_size=len(content),
                mime_type=mime_type,
            )

            db.add(case_file)
            await db.flush()

            # Auto-index if enabled and file type supports it
            indexed = False
            if auto_index and file_type in ['pdf', 'docx', 'doc', 'txt', 'md']:
                index_result = await self.indexer.index_file(
                    case_file.id,
                    case_id,
                    db,
                )
                indexed = index_result.success

            logger.info(f"Uploaded file to case {case_id}: {filename}")

            return FileUploadResult(
                file_id=case_file.id,
                filename=dest_path.name,
                size=len(content),
                success=True,
                indexed=indexed,
            )

        except Exception as e:
            logger.error(f"File upload error: {e}")
            return FileUploadResult(
                file_id=UUID(int=0),
                filename=filename,
                size=len(content),
                success=False,
                error=str(e),
            )

    async def delete_file(
        self,
        db: AsyncSession,
        case_id: UUID,
        file_id: UUID,
    ) -> bool:
        """Delete a file from a case.

        Args:
            db: Database session
            case_id: Case ID
            file_id: File ID

        Returns:
            True if deleted
        """
        result = await db.execute(
            select(CaseFile)
            .where(CaseFile.id == file_id)
            .where(CaseFile.case_id == case_id)
        )
        case_file = result.scalar_one_or_none()

        if not case_file:
            return False

        # Delete physical file
        file_path = settings.CASE_FILES_DIR / str(case_id) / case_file.filepath
        if file_path.exists():
            file_path.unlink()

        # Delete from database (cascades to chunks)
        await db.delete(case_file)

        logger.info(f"Deleted file from case {case_id}: {case_file.filename}")
        return True

    async def list_files(
        self,
        db: AsyncSession,
        case_id: UUID,
        category: Optional[str] = None,
    ) -> List[CaseFile]:
        """List files in a case.

        Args:
            db: Database session
            case_id: Case ID
            category: Optional category filter

        Returns:
            List of CaseFile
        """
        query = select(CaseFile).where(CaseFile.case_id == case_id)

        if category:
            query = query.where(CaseFile.category == category)

        query = query.order_by(CaseFile.created_at.desc())

        result = await db.execute(query)
        return list(result.scalars().all())

    async def reindex_case(
        self,
        db: AsyncSession,
        case_id: UUID,
    ) -> List[IndexingResult]:
        """Reindex all files in a case.

        Args:
            db: Database session
            case_id: Case ID

        Returns:
            List of IndexingResult
        """
        return await self.indexer.index_case(case_id, db)

    async def get_file_content(
        self,
        db: AsyncSession,
        case_id: UUID,
        file_id: UUID,
    ) -> Optional[tuple[bytes, str, str]]:
        """Get file content.

        Args:
            db: Database session
            case_id: Case ID
            file_id: File ID

        Returns:
            Tuple of (content, filename, mime_type) or None
        """
        result = await db.execute(
            select(CaseFile)
            .where(CaseFile.id == file_id)
            .where(CaseFile.case_id == case_id)
        )
        case_file = result.scalar_one_or_none()

        if not case_file:
            return None

        file_path = settings.CASE_FILES_DIR / str(case_id) / case_file.filepath

        if not file_path.exists():
            return None

        content = file_path.read_bytes()
        return content, case_file.filename, case_file.mime_type or "application/octet-stream"
