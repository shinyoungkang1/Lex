"""
Cases Router - Case management endpoints.
"""

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, BackgroundTasks, Response
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Optional, List
from uuid import UUID
from datetime import datetime
import shutil
import logging

from app.config import settings
from app.db.session import get_db, get_db_session_factory
from app.models.database import Case, CaseFile, User, DocumentChunk
from app.schemas.schemas import (
    CaseCreate, CaseUpdate, CaseResponse, CaseListResponse,
    CaseFileResponse, FileTreeResponse, SearchResponse, SuccessResponse,
    SearchResultSchema, SearchMatchSchema
)
from app.services.processing.pipeline import (
    DocumentProcessor, ProcessingStatus, process_file_background
)
from app.services.rag.agentic_rag import AgenticRAG
from app.services.rag.enterprise_retriever import EnterpriseRetriever

router = APIRouter()
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Case CRUD Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.post("", response_model=SuccessResponse)
async def create_case(request: CaseCreate, db: AsyncSession = Depends(get_db)):
    """Create a new case."""

    # TODO: Get user from auth
    # For now, create a default user if not exists
    result = await db.execute(select(User).limit(1))
    user = result.scalar_one_or_none()

    if not user:
        user = User(email="demo@example.com", name="Demo User")
        db.add(user)
        await db.flush()

    case = Case(
        owner_id=user.id,
        title=request.title,
        case_number=request.case_number,
        court=request.court,
        judge=request.judge,
        client=request.client,
        matter_type=request.matter_type,
    )

    db.add(case)
    await db.flush()

    # Create case directory
    case_dir = settings.CASE_FILES_DIR / str(case.id)
    case_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Created case: {case.id}")

    return SuccessResponse(message="Case created successfully", id=case.id)


@router.get("", response_model=CaseListResponse)
async def list_cases(db: AsyncSession = Depends(get_db)):
    """List all cases."""

    result = await db.execute(select(Case).order_by(Case.created_at.desc()))
    cases = result.scalars().all()

    return CaseListResponse(
        cases=[CaseResponse.model_validate(c) for c in cases],
        total=len(cases)
    )


@router.get("/{case_id}", response_model=CaseResponse)
async def get_case(case_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get a specific case."""

    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    return CaseResponse.model_validate(case)


@router.put("/{case_id}", response_model=SuccessResponse)
async def update_case(case_id: UUID, request: CaseUpdate, db: AsyncSession = Depends(get_db)):
    """Update a case."""

    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Update fields
    update_data = request.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(case, field, value)

    return SuccessResponse(message="Case updated", id=case_id)


@router.delete("/{case_id}", response_model=SuccessResponse)
async def delete_case(case_id: UUID, db: AsyncSession = Depends(get_db)):
    """Delete a case and all its files."""

    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Delete case directory
    case_dir = settings.CASE_FILES_DIR / str(case_id)
    if case_dir.exists():
        shutil.rmtree(case_dir)

    await db.delete(case)
    logger.info(f"Deleted case: {case_id}")

    return SuccessResponse(message="Case deleted", id=case_id)


# ─────────────────────────────────────────────────────────────────────────────
# File Management Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{case_id}/files", response_model=FileTreeResponse)
async def get_case_files(case_id: UUID, db: AsyncSession = Depends(get_db)):
    """Get file tree for a case."""

    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Get files
    files_result = await db.execute(
        select(CaseFile).where(CaseFile.case_id == case_id)
    )
    files = files_result.scalars().all()

    # Build tree structure (simplified)
    tree = []
    total_size = 0

    for f in files:
        total_size += f.file_size
        tree.append({
            "name": f.filename,
            "type": "file",
            "path": f.filepath,
            "size": _format_size(f.file_size),
            "modified": f.updated_at,
            "indexed": f.is_indexed,
            "file_type": f.file_type,
        })

    return FileTreeResponse(
        case_id=case_id,
        title=case.title,
        tree=tree,
        stats={
            "total_files": len(files),
            "total_size": _format_size(total_size),
            "indexed_count": sum(1 for f in files if f.is_indexed),
        }
    )


@router.post("/{case_id}/files/upload", response_model=SuccessResponse)
async def upload_file(
    case_id: UUID,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    category: str = Form("uploads"),
    subcategory: Optional[str] = Form(None),
    auto_process: bool = Form(True),
    db: AsyncSession = Depends(get_db),
):
    """Upload a file to a case.

    Args:
        case_id: Case to upload to
        file: File to upload
        category: File category (uploads, research, generated)
        subcategory: Optional subcategory
        auto_process: Whether to automatically process the file (index, extract, sync)
    """

    # Verify case exists
    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Determine destination path
    if subcategory:
        dest_dir = settings.CASE_FILES_DIR / str(case_id) / category / subcategory
    else:
        dest_dir = settings.CASE_FILES_DIR / str(case_id) / category

    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / file.filename

    # Save file
    content = await file.read()
    with open(dest_path, "wb") as f:
        f.write(content)

    # Get file type
    file_type = file.filename.split(".")[-1].lower() if "." in file.filename else "unknown"

    # Create database record
    case_file = CaseFile(
        case_id=case_id,
        filename=file.filename,
        filepath=str(dest_path.relative_to(settings.CASE_FILES_DIR / str(case_id))),
        category=category,
        subcategory=subcategory,
        file_type=file_type,
        file_size=len(content),
        mime_type=file.content_type,
    )

    db.add(case_file)
    await db.flush()  # Get the ID before committing

    file_id = case_file.id
    await db.commit()

    logger.info(f"Uploaded file to case {case_id}: {file.filename}")

    # Trigger background processing if enabled
    if auto_process and file_type in ["pdf", "docx", "doc", "txt", "md"]:
        background_tasks.add_task(
            process_file_background,
            file_id=file_id,
            db_session_factory=get_db_session_factory(),
        )
        logger.info(f"Queued file {file_id} for background processing")

    return SuccessResponse(
        message="File uploaded successfully" + (" (processing started)" if auto_process else ""),
        id=file_id
    )


@router.delete("/{case_id}/files/{file_id}", response_model=SuccessResponse)
async def delete_file(case_id: UUID, file_id: UUID, db: AsyncSession = Depends(get_db)):
    """Delete a file from a case."""

    result = await db.execute(
        select(CaseFile).where(CaseFile.id == file_id, CaseFile.case_id == case_id)
    )
    case_file = result.scalar_one_or_none()

    if not case_file:
        raise HTTPException(status_code=404, detail="File not found")

    # Delete physical file
    full_path = settings.CASE_FILES_DIR / str(case_id) / case_file.filepath
    if full_path.exists():
        full_path.unlink()

    await db.delete(case_file)
    logger.info(f"Deleted file from case {case_id}: {case_file.filename}")

    return SuccessResponse(message="File deleted", id=file_id)


# ─────────────────────────────────────────────────────────────────────────────
# Search Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{case_id}/search", response_model=SearchResponse)
async def search_case_files(
    case_id: UUID,
    q: str,
    top_k: int = 5,
    db: AsyncSession = Depends(get_db)
):
    """Search within case files using RAG.

    Returns relevant document chunks with similarity scores and a generated answer.
    """
    # Verify case exists
    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Perform Agentic RAG search
    agentic_rag = AgenticRAG(
        enterprise_retriever=EnterpriseRetriever(),
        max_iterations=settings.AGENTIC_RAG_MAX_ITERATIONS,
        use_enterprise_retrieval=settings.ENABLE_ENTERPRISE_RAG,
        min_confidence_to_answer=settings.AGENTIC_RAG_MIN_CONFIDENCE,
        search_top_k=top_k,
    )

    state = await agentic_rag.process(
        question=q,
        case_id=case_id,
        db=db,
    )
    answer = state.final_answer or "Unable to generate answer."

    chunk_ids: List[UUID] = []
    for evidence in state.all_evidence:
        if not evidence.chunk_id:
            continue
        try:
            chunk_ids.append(UUID(evidence.chunk_id))
        except ValueError:
            continue
    chunk_map: dict[str, tuple[DocumentChunk, CaseFile]] = {}
    if chunk_ids:
        chunk_rows = await db.execute(
            select(DocumentChunk, CaseFile)
            .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
            .where(DocumentChunk.id.in_(chunk_ids), CaseFile.case_id == case_id)
        )
        for chunk, case_file in chunk_rows.all():
            chunk_map[str(chunk.id)] = (chunk, case_file)

    # Group chunks by file
    file_results: dict[UUID, SearchResultSchema] = {}
    for evidence in state.all_evidence:
        if not evidence.chunk_id or evidence.chunk_id not in chunk_map:
            continue

        chunk, case_file = chunk_map[evidence.chunk_id]
        if case_file.id not in file_results:
            file_results[case_file.id] = SearchResultSchema(
                file_id=case_file.id,
                file=case_file.filename or "Unknown",
                path=case_file.filepath or case_file.filename or "",
                matches=[],
                best_score=0.0,
            )

        match = SearchMatchSchema(
            chunk_index=chunk.chunk_index,
            content=evidence.content,
            score=evidence.relevance_score,
            page_number=chunk.page_number or evidence.page_number,
        )
        file_results[case_file.id].matches.append(match)

        if evidence.relevance_score > file_results[case_file.id].best_score:
            file_results[case_file.id].best_score = evidence.relevance_score

    return SearchResponse(
        query=q,
        results=list(file_results.values()),
        total=len(state.all_evidence),
        answer=answer,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Image Serving Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{case_id}/chunks/{chunk_id}/image")
async def get_chunk_image(
    case_id: UUID,
    chunk_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Serve an image from a document chunk.

    Returns the binary image data with appropriate content type.
    """
    # Get the chunk
    result = await db.execute(
        select(DocumentChunk)
        .join(CaseFile, DocumentChunk.file_id == CaseFile.id)
        .where(DocumentChunk.id == chunk_id)
        .where(CaseFile.case_id == case_id)
    )
    chunk = result.scalar_one_or_none()

    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found")

    if not chunk.image_data:
        raise HTTPException(status_code=404, detail="Chunk does not contain image data")

    # Determine content type
    image_format = chunk.image_format or "png"
    if image_format == "jpg":
        media_type = "image/jpeg"
    else:
        media_type = f"image/{image_format}"

    return Response(
        content=chunk.image_data,
        media_type=media_type,
        headers={
            "Cache-Control": "public, max-age=86400",  # Cache for 24 hours
            "Content-Disposition": f"inline; filename=chunk_{chunk_id}.{image_format}"
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# Processing Status & Index Management
# ─────────────────────────────────────────────────────────────────────────────

@router.get("/{case_id}/files/{file_id}/status")
async def get_file_processing_status(
    case_id: UUID,
    file_id: UUID,
    db: AsyncSession = Depends(get_db),
):
    """Get processing status for a file."""

    # Verify file exists
    result = await db.execute(
        select(CaseFile).where(CaseFile.id == file_id, CaseFile.case_id == case_id)
    )
    case_file = result.scalar_one_or_none()

    if not case_file:
        raise HTTPException(status_code=404, detail="File not found")

    # Get current processing status
    status = DocumentProcessor.get_status(file_id)

    return {
        "file_id": str(file_id),
        "filename": case_file.filename,
        "status": status.value,
        "is_indexed": case_file.is_indexed,
        "indexed_at": case_file.indexed_at.isoformat() if case_file.indexed_at else None,
        "chunk_count": case_file.chunk_count,
    }


@router.post("/{case_id}/files/{file_id}/process", response_model=SuccessResponse)
async def process_file(
    case_id: UUID,
    file_id: UUID,
    background_tasks: BackgroundTasks,
    reprocess: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Manually trigger processing for a file."""

    # Verify file exists
    result = await db.execute(
        select(CaseFile).where(CaseFile.id == file_id, CaseFile.case_id == case_id)
    )
    case_file = result.scalar_one_or_none()

    if not case_file:
        raise HTTPException(status_code=404, detail="File not found")

    if case_file.is_indexed and not reprocess:
        return SuccessResponse(
            message="File already processed. Use reprocess=true to reprocess.",
            id=file_id
        )

    # Trigger background processing
    background_tasks.add_task(
        process_file_background,
        file_id=file_id,
        db_session_factory=get_db_session_factory(),
    )

    return SuccessResponse(message="Processing started", id=file_id)


@router.post("/{case_id}/index", response_model=SuccessResponse)
async def reindex_case(
    case_id: UUID,
    background_tasks: BackgroundTasks,
    reprocess: bool = False,
    db: AsyncSession = Depends(get_db),
):
    """Reindex all files in a case."""

    # Verify case exists
    result = await db.execute(select(Case).where(Case.id == case_id))
    case = result.scalar_one_or_none()

    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    # Get files to process
    query = select(CaseFile).where(CaseFile.case_id == case_id)
    if not reprocess:
        query = query.where(CaseFile.is_indexed == False)

    result = await db.execute(query)
    files = result.scalars().all()

    if not files:
        return SuccessResponse(
            message="No files to process" + (" (all already indexed)" if not reprocess else ""),
            id=case_id
        )

    # Queue each file for processing
    for file in files:
        if file.file_type in ["pdf", "docx", "doc", "txt", "md"]:
            background_tasks.add_task(
                process_file_background,
                file_id=file.id,
                db_session_factory=get_db_session_factory(),
            )

    return SuccessResponse(
        message=f"Processing started for {len(files)} files",
        id=case_id
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────

def _format_size(size: int) -> str:
    """Format file size for display."""
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"
