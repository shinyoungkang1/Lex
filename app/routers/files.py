"""
Files Router - File operations endpoints.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from uuid import UUID
from datetime import datetime
import logging

from app.config import settings
from app.db.session import get_db
from app.models.database import CaseFile
from app.schemas.schemas import FilePreviewResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/{file_id}/download")
async def download_file(file_id: UUID, db: AsyncSession = Depends(get_db)):
    """Download a file."""

    result = await db.execute(select(CaseFile).where(CaseFile.id == file_id))
    case_file = result.scalar_one_or_none()

    if not case_file:
        raise HTTPException(status_code=404, detail="File not found")

    file_path = settings.CASE_FILES_DIR / str(case_file.case_id) / case_file.filepath

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")

    return FileResponse(
        path=file_path,
        filename=case_file.filename,
        media_type=case_file.mime_type or "application/octet-stream"
    )


@router.get("/{file_id}/preview", response_model=FilePreviewResponse)
async def get_file_preview(file_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get a preview of a file."""

    result = await db.execute(select(CaseFile).where(CaseFile.id == file_id))
    case_file = result.scalar_one_or_none()

    if not case_file:
        raise HTTPException(status_code=404, detail="File not found")

    file_path = settings.CASE_FILES_DIR / str(case_file.case_id) / case_file.filepath

    content = None
    if case_file.file_type in ["txt", "md"]:
        if file_path.exists():
            content = file_path.read_text()[:5000]
    elif case_file.file_type == "pdf":
        content = _extract_pdf_preview(file_path)
    elif case_file.file_type in ["docx", "doc"]:
        content = _extract_docx_preview(file_path)

    return FilePreviewResponse(
        id=case_file.id,
        name=case_file.filename,
        path=case_file.filepath,
        type=case_file.file_type,
        size=_format_size(case_file.file_size),
        modified=case_file.updated_at,
        content=content,
        metadata={
            "category": case_file.category,
            "subcategory": case_file.subcategory,
            "indexed": case_file.is_indexed,
        }
    )


def _format_size(size: int) -> str:
    """Format file size for display."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def _extract_pdf_preview(path) -> str:
    """Extract preview from PDF."""
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            text = ""
            for page in doc[:3]:
                text += page.get_text() + "\n\n"
            return text[:5000]
    except Exception:
        return "[PDF preview not available]"


def _extract_docx_preview(path) -> str:
    """Extract preview from DOCX."""
    try:
        import docx
        doc = docx.Document(path)
        text = "\n\n".join([p.text for p in doc.paragraphs[:20]])
        return text[:5000]
    except Exception:
        return "[DOCX preview not available]"
