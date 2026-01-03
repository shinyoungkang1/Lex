"""
Pydantic Schemas for API requests/responses.

All IDs use UUID (UUIDv7 generated server-side).
All timestamps use datetime with timezone (timestamptz).
"""

from datetime import datetime
from typing import Optional, List, Any
from uuid import UUID
from pydantic import BaseModel, Field, ConfigDict


# ─────────────────────────────────────────────────────────────────────────────
# Base Schemas
# ─────────────────────────────────────────────────────────────────────────────

class TimestampSchema(BaseModel):
    """Base schema with timestamp fields."""
    created_at: datetime
    updated_at: datetime


# ─────────────────────────────────────────────────────────────────────────────
# User Schemas
# ─────────────────────────────────────────────────────────────────────────────

class UserBase(BaseModel):
    email: str
    name: str


class UserCreate(UserBase):
    password: str


class UserResponse(UserBase, TimestampSchema):
    id: UUID
    is_active: bool
    is_verified: bool

    model_config = ConfigDict(from_attributes=True)


# ─────────────────────────────────────────────────────────────────────────────
# Case Schemas
# ─────────────────────────────────────────────────────────────────────────────

class CaseBase(BaseModel):
    title: str
    case_number: Optional[str] = None
    court: Optional[str] = None
    judge: Optional[str] = None
    client: Optional[str] = None
    matter_type: Optional[str] = None


class CaseCreate(CaseBase):
    pass


class CaseUpdate(BaseModel):
    title: Optional[str] = None
    case_number: Optional[str] = None
    court: Optional[str] = None
    judge: Optional[str] = None
    client: Optional[str] = None
    matter_type: Optional[str] = None
    status: Optional[str] = None
    notes: Optional[str] = None
    tags: Optional[List[str]] = None
    parties: Optional[dict] = None
    key_dates: Optional[dict] = None


class CaseResponse(CaseBase, TimestampSchema):
    id: UUID
    owner_id: UUID
    status: str
    parties: Optional[dict] = None
    key_dates: Optional[dict] = None
    tags: Optional[List[str]] = None
    notes: Optional[str] = None
    last_indexed_at: Optional[datetime] = None
    chunk_count: int = 0

    model_config = ConfigDict(from_attributes=True)


class CaseListResponse(BaseModel):
    cases: List[CaseResponse]
    total: int


# ─────────────────────────────────────────────────────────────────────────────
# File Schemas
# ─────────────────────────────────────────────────────────────────────────────

class CaseFileBase(BaseModel):
    filename: str
    category: str = "uploads"
    subcategory: Optional[str] = None


class CaseFileResponse(CaseFileBase, TimestampSchema):
    id: UUID
    case_id: UUID
    filepath: str
    file_type: str
    file_size: int
    mime_type: Optional[str] = None
    is_indexed: bool = False
    indexed_at: Optional[datetime] = None
    chunk_count: int = 0

    # For web-sourced files
    source_url: Optional[str] = None
    access_date: Optional[datetime] = None
    verification_status: Optional[str] = None
    citation: Optional[str] = None

    model_config = ConfigDict(from_attributes=True)


class FileTreeNode(BaseModel):
    name: str
    type: str  # "file" or "folder"
    path: str
    size: Optional[str] = None
    modified: Optional[datetime] = None
    indexed: bool = False
    file_type: Optional[str] = None
    children: Optional[List["FileTreeNode"]] = None
    files: Optional[List["FileInfo"]] = None


class FileInfo(BaseModel):
    id: UUID
    name: str
    path: str
    size: str
    modified: datetime
    type: str
    indexed: bool = False


class FileTreeResponse(BaseModel):
    case_id: UUID
    title: str
    tree: List[FileTreeNode]
    stats: dict


class FilePreviewResponse(BaseModel):
    id: UUID
    name: str
    path: str
    type: str
    size: str
    modified: datetime
    content: Optional[str] = None
    metadata: Optional[dict] = None


class SearchMatchSchema(BaseModel):
    chunk_index: int
    content: str
    score: float
    page_number: Optional[int] = None


class SearchResultSchema(BaseModel):
    file_id: UUID
    file: str
    path: str
    matches: List[SearchMatchSchema]
    best_score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResultSchema]
    total: int
    answer: Optional[str] = None  # Generated answer using RAG context


# ─────────────────────────────────────────────────────────────────────────────
# Chat Schemas
# ─────────────────────────────────────────────────────────────────────────────

class ChatMessageCreate(BaseModel):
    message: str
    case_id: Optional[UUID] = None
    session_id: Optional[UUID] = None


class ReferenceSchema(BaseModel):
    file_id: UUID
    file: str
    excerpt: str
    score: float
    page_number: Optional[int] = None


class ChatMessageResponse(BaseModel):
    id: UUID
    session_id: UUID
    role: str
    content: str
    message_type: str = "response"
    confidence: Optional[float] = None
    web_search_used: bool = False
    sources: Optional[List[str]] = None
    references: Optional[List[ReferenceSchema]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatResponse(BaseModel):
    """Response from chat endpoint."""
    type: str  # "response", "clarification", "error", "status"
    content: Optional[str] = None
    session_id: UUID
    message_id: Optional[UUID] = None
    questions: Optional[List[str]] = None  # For clarification
    references: Optional[List[ReferenceSchema]] = None
    sources: Optional[List[str]] = None
    confidence: Optional[float] = None
    web_search_used: bool = False
    status: Optional[str] = None  # For status updates


class ClarificationResponse(BaseModel):
    session_id: UUID
    responses: dict  # question -> answer mapping
    original_query: Optional[str] = None


class ChatSessionResponse(BaseModel):
    id: UUID
    user_id: UUID
    case_id: Optional[UUID] = None
    title: Optional[str] = None
    is_active: bool
    message_count: int = 0
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ChatHistoryResponse(BaseModel):
    session: ChatSessionResponse
    messages: List[ChatMessageResponse]


# ─────────────────────────────────────────────────────────────────────────────
# Document Generation Schemas
# ─────────────────────────────────────────────────────────────────────────────

class DocumentGenerateRequest(BaseModel):
    case_id: UUID
    document_type: str  # memo, brief, motion, etc.
    title: str
    instructions: Optional[str] = None
    file_format: str = "docx"


class GeneratedDocumentResponse(BaseModel):
    id: UUID
    case_id: UUID
    session_id: Optional[UUID] = None
    title: str
    document_type: str
    file_format: str
    filepath: str
    version: int
    word_count: Optional[int] = None
    sources_used: Optional[List[str]] = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


# ─────────────────────────────────────────────────────────────────────────────
# Generic Responses
# ─────────────────────────────────────────────────────────────────────────────

class SuccessResponse(BaseModel):
    message: str
    id: Optional[UUID] = None


class ErrorResponse(BaseModel):
    detail: str
    error_code: Optional[str] = None


# Enable forward references
FileTreeNode.model_rebuild()
