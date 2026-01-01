"""
Documents Router - Document generation endpoints.
"""

from fastapi import APIRouter, HTTPException, Depends
from fastapi.responses import FileResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from uuid import UUID
import logging

from app.config import settings
from app.db.session import get_db
from app.models.database import GeneratedDocument, Case
from app.schemas.schemas import DocumentGenerateRequest, GeneratedDocumentResponse, SuccessResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post("/generate", response_model=GeneratedDocumentResponse)
async def generate_document(request: DocumentGenerateRequest, db: AsyncSession = Depends(get_db)):
    """Generate a legal document."""

    # Verify case exists
    result = await db.execute(select(Case).where(Case.id == request.case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # TODO: Implement document generation with LLM
    # For now, create a placeholder

    # Create output directory
    output_dir = settings.CASE_FILES_DIR / str(request.case_id) / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate filename
    filename = f"{request.title.replace(' ', '_')}.{request.file_format}"
    filepath = output_dir / filename

    # Create placeholder file
    if request.file_format == "docx":
        _create_placeholder_docx(filepath, request.title)
    elif request.file_format == "pdf":
        _create_placeholder_pdf(filepath, request.title)
    else:
        filepath.write_text(f"[Placeholder for {request.title}]")

    # Create database record
    doc = GeneratedDocument(
        case_id=request.case_id,
        title=request.title,
        document_type=request.document_type,
        file_format=request.file_format,
        filepath=str(filepath.relative_to(settings.CASE_FILES_DIR / str(request.case_id))),
        word_count=0,
    )

    db.add(doc)
    await db.flush()

    logger.info(f"Generated document: {doc.id}")

    return GeneratedDocumentResponse.model_validate(doc)


@router.get("/{doc_id}")
async def download_document(doc_id: UUID, db: AsyncSession = Depends(get_db)):
    """Download a generated document."""

    result = await db.execute(select(GeneratedDocument).where(GeneratedDocument.id == doc_id))
    doc = result.scalar_one_or_none()

    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")

    file_path = settings.CASE_FILES_DIR / str(doc.case_id) / doc.filepath

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found on disk")

    # Determine media type
    media_types = {
        "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "pdf": "application/pdf",
        "pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
    }

    return FileResponse(
        path=file_path,
        filename=f"{doc.title}.{doc.file_format}",
        media_type=media_types.get(doc.file_format, "application/octet-stream")
    )


@router.get("/case/{case_id}")
async def list_case_documents(case_id: UUID, db: AsyncSession = Depends(get_db)):
    """List all generated documents for a case."""

    result = await db.execute(
        select(GeneratedDocument)
        .where(GeneratedDocument.case_id == case_id)
        .order_by(GeneratedDocument.created_at.desc())
    )
    docs = result.scalars().all()

    return {
        "documents": [GeneratedDocumentResponse.model_validate(d) for d in docs],
        "total": len(docs)
    }


def _create_placeholder_docx(path, title: str):
    """Create a placeholder DOCX file."""
    try:
        from docx import Document
        doc = Document()
        doc.add_heading(title, 0)
        doc.add_paragraph("[Document content will be generated here]")
        doc.save(path)
    except ImportError:
        path.write_text(f"[Placeholder DOCX: {title}]")


def _create_placeholder_pdf(path, title: str):
    """Create a placeholder PDF file."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas

        c = canvas.Canvas(str(path), pagesize=letter)
        c.setFont("Helvetica-Bold", 24)
        c.drawString(72, 720, title)
        c.setFont("Helvetica", 12)
        c.drawString(72, 680, "[Document content will be generated here]")
        c.save()
    except ImportError:
        path.write_text(f"[Placeholder PDF: {title}]")
