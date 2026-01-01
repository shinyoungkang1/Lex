"""
Database Models - SQLAlchemy with UUIDv7 and timestamptz
"""

import uuid
from datetime import datetime, timezone
from typing import Optional, List
from sqlalchemy import (
    Column, String, Text, Boolean, Float, Integer,
    ForeignKey, JSON, Index, text, LargeBinary
)
from sqlalchemy.dialects.postgresql import UUID, TIMESTAMP, ARRAY
from sqlalchemy.orm import relationship, DeclarativeBase, Mapped, mapped_column
from sqlalchemy.sql import func
import uuid6  # For UUIDv7 generation


# ─────────────────────────────────────────────────────────────────────────────
# UUIDv7 Helper
# ─────────────────────────────────────────────────────────────────────────────

def generate_uuid7() -> uuid.UUID:
    """
    Generate a UUIDv7 (time-ordered UUID).

    Benefits over UUIDv4:
    - Time-ordered: Better for database indexing
    - Sortable: Natural chronological ordering
    - Contains timestamp: Can extract creation time
    """
    return uuid6.uuid7()


def uuid7_to_timestamp(u: uuid.UUID) -> datetime:
    """Extract timestamp from UUIDv7."""
    # UUIDv7 has milliseconds in first 48 bits
    timestamp_ms = (u.int >> 80) & 0xFFFFFFFFFFFF
    return datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)


# ─────────────────────────────────────────────────────────────────────────────
# Base Model
# ─────────────────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    pass


class TimestampMixin:
    """Mixin for created_at and updated_at timestamps with timezone."""

    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )


# ─────────────────────────────────────────────────────────────────────────────
# User Model
# ─────────────────────────────────────────────────────────────────────────────

class User(Base, TimestampMixin):
    """User account."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    hashed_password: Mapped[Optional[str]] = mapped_column(String(255))

    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    is_verified: Mapped[bool] = mapped_column(Boolean, default=False)

    # Relationships
    cases: Mapped[List["Case"]] = relationship("Case", back_populates="owner")
    chat_sessions: Mapped[List["ChatSession"]] = relationship("ChatSession", back_populates="user")

    # Indexes
    __table_args__ = (
        Index("ix_users_email", "email"),
        Index("ix_users_created_at", "created_at"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case Model
# ─────────────────────────────────────────────────────────────────────────────

class Case(Base, TimestampMixin):
    """Legal case/matter."""

    __tablename__ = "cases"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Case info
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    case_number: Mapped[Optional[str]] = mapped_column(String(100))
    court: Mapped[Optional[str]] = mapped_column(String(255))
    judge: Mapped[Optional[str]] = mapped_column(String(255))
    client: Mapped[Optional[str]] = mapped_column(String(255))
    matter_type: Mapped[Optional[str]] = mapped_column(String(100))
    status: Mapped[str] = mapped_column(String(50), default="active")

    # Parties (stored as JSON)
    parties: Mapped[Optional[dict]] = mapped_column(JSON)

    # Key dates (stored as JSON with ISO format strings)
    key_dates: Mapped[Optional[dict]] = mapped_column(JSON)

    # Metadata
    tags: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String))
    notes: Mapped[Optional[str]] = mapped_column(Text)

    # Index status
    last_indexed_at: Mapped[Optional[datetime]] = mapped_column(TIMESTAMP(timezone=True))
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)

    # Relationships
    owner: Mapped["User"] = relationship("User", back_populates="cases")
    files: Mapped[List["CaseFile"]] = relationship("CaseFile", back_populates="case", cascade="all, delete-orphan")
    chat_sessions: Mapped[List["ChatSession"]] = relationship("ChatSession", back_populates="case")

    # Indexes
    __table_args__ = (
        Index("ix_cases_owner_id", "owner_id"),
        Index("ix_cases_status", "status"),
        Index("ix_cases_created_at", "created_at"),
        Index("ix_cases_title_search", "title", postgresql_using='gin', postgresql_ops={"title": "gin_trgm_ops"}),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case File Model
# ─────────────────────────────────────────────────────────────────────────────

class CaseFile(Base, TimestampMixin):
    """File within a case."""

    __tablename__ = "case_files"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
    )

    # File info
    filename: Mapped[str] = mapped_column(String(500), nullable=False)
    filepath: Mapped[str] = mapped_column(String(1000), nullable=False)
    category: Mapped[str] = mapped_column(String(50), default="uploads")  # uploads, research, generated
    subcategory: Mapped[Optional[str]] = mapped_column(String(100))

    # File metadata
    file_type: Mapped[str] = mapped_column(String(50))  # pdf, docx, txt, etc.
    file_size: Mapped[int] = mapped_column(Integer)  # bytes
    mime_type: Mapped[Optional[str]] = mapped_column(String(100))

    # For web-sourced files
    source_url: Mapped[Optional[str]] = mapped_column(Text)
    access_date: Mapped[Optional[datetime]] = mapped_column(TIMESTAMP(timezone=True))
    verification_status: Mapped[Optional[str]] = mapped_column(String(50))  # verified, unverified, failed
    verification_source: Mapped[Optional[str]] = mapped_column(Text)
    citation: Mapped[Optional[str]] = mapped_column(Text)

    # Indexing status
    is_indexed: Mapped[bool] = mapped_column(Boolean, default=False)
    indexed_at: Mapped[Optional[datetime]] = mapped_column(TIMESTAMP(timezone=True))
    chunk_count: Mapped[int] = mapped_column(Integer, default=0)

    # Relationships
    case: Mapped["Case"] = relationship("Case", back_populates="files")
    chunks: Mapped[List["DocumentChunk"]] = relationship("DocumentChunk", back_populates="file", cascade="all, delete-orphan")

    # Indexes
    __table_args__ = (
        Index("ix_case_files_case_id", "case_id"),
        Index("ix_case_files_category", "category"),
        Index("ix_case_files_is_indexed", "is_indexed"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Document Chunk Model (for RAG)
# ─────────────────────────────────────────────────────────────────────────────

class DocumentChunk(Base, TimestampMixin):
    """Chunk of a document for RAG retrieval.

    Supports multimodal content (text, images, tables, charts).
    """

    __tablename__ = "document_chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    file_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("case_files.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Chunk info
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    page_number: Mapped[Optional[int]] = mapped_column(Integer)

    # Multimodal content type
    content_type: Mapped[str] = mapped_column(
        String(20),
        default="text"
    )  # text, image, table, chart

    # Image data (for image chunks)
    image_data: Mapped[Optional[bytes]] = mapped_column(
        LargeBinary,
        nullable=True
    )  # Binary image data (BYTEA)
    image_format: Mapped[Optional[str]] = mapped_column(String(10))  # png, jpg, etc.
    image_width: Mapped[Optional[int]] = mapped_column(Integer)
    image_height: Mapped[Optional[int]] = mapped_column(Integer)

    # Caption/description (for images, generated by vision model)
    caption: Mapped[Optional[str]] = mapped_column(Text)  # Brief one-line caption
    description: Mapped[Optional[str]] = mapped_column(Text)  # Detailed description for embedding
    surrounding_text: Mapped[Optional[str]] = mapped_column(Text)  # Text near image on page

    # Embedding (stored as JSON array - works for both text and multimodal)
    # For multimodal: uses Google's multimodalembedding@001 (1408 dim)
    embedding: Mapped[Optional[List[float]]] = mapped_column(JSON)
    embedding_model: Mapped[Optional[str]] = mapped_column(String(50))  # Model used

    # Section info (for structured documents)
    section: Mapped[Optional[str]] = mapped_column(String(255))

    # Chunk metadata (renamed from 'metadata' which is reserved in SQLAlchemy)
    chunk_metadata: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    file: Mapped["CaseFile"] = relationship("CaseFile", back_populates="chunks")

    # Indexes
    __table_args__ = (
        Index("ix_document_chunks_file_id", "file_id"),
        Index("ix_document_chunks_chunk_index", "chunk_index"),
        Index("ix_document_chunks_content_type", "content_type"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chat Session Model
# ─────────────────────────────────────────────────────────────────────────────

class ChatSession(Base, TimestampMixin):
    """Chat session with conversation history."""

    __tablename__ = "chat_sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    case_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="SET NULL"),
    )

    # Session info
    title: Mapped[Optional[str]] = mapped_column(String(500))
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # Pending clarification (stored as JSON)
    pending_clarification: Mapped[Optional[dict]] = mapped_column(JSON)

    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="chat_sessions")
    case: Mapped[Optional["Case"]] = relationship("Case", back_populates="chat_sessions")
    messages: Mapped[List["ChatMessage"]] = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan")

    # Indexes
    __table_args__ = (
        Index("ix_chat_sessions_user_id", "user_id"),
        Index("ix_chat_sessions_case_id", "case_id"),
        Index("ix_chat_sessions_created_at", "created_at"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Chat Message Model
# ─────────────────────────────────────────────────────────────────────────────

class ChatMessage(Base):
    """Individual chat message."""

    __tablename__ = "chat_messages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    session_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="CASCADE"),
        nullable=False,
    )

    # Message content
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # user, assistant
    content: Mapped[str] = mapped_column(Text, nullable=False)
    message_type: Mapped[str] = mapped_column(String(50), default="response")  # response, clarification, error

    # Response metadata
    confidence: Mapped[Optional[float]] = mapped_column(Float)
    web_search_used: Mapped[bool] = mapped_column(Boolean, default=False)
    sources: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String))
    references: Mapped[Optional[dict]] = mapped_column(JSON)  # Case file references

    # Pipeline metadata (for debugging/analysis)
    pipeline_metadata: Mapped[Optional[dict]] = mapped_column(JSON)

    # Timestamp (UUIDv7 contains this, but explicit for queries)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Relationships
    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="messages")

    # Indexes - UUIDv7 is already time-ordered, but explicit index for queries
    __table_args__ = (
        Index("ix_chat_messages_session_id", "session_id"),
        Index("ix_chat_messages_created_at", "created_at"),
        Index("ix_chat_messages_session_created", "session_id", "created_at"),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Generated Document Model
# ─────────────────────────────────────────────────────────────────────────────

class GeneratedDocument(Base, TimestampMixin):
    """Document generated by the system."""

    __tablename__ = "generated_documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=generate_uuid7,
    )

    # Foreign keys
    case_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("cases.id", ondelete="CASCADE"),
        nullable=False,
    )

    session_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chat_sessions.id", ondelete="SET NULL"),
    )

    # Document info
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    document_type: Mapped[str] = mapped_column(String(50), nullable=False)  # memo, brief, motion, etc.
    file_format: Mapped[str] = mapped_column(String(10), nullable=False)  # docx, pdf, pptx
    filepath: Mapped[str] = mapped_column(String(1000), nullable=False)

    # Version tracking
    version: Mapped[int] = mapped_column(Integer, default=1)
    parent_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("generated_documents.id", ondelete="SET NULL"),
    )

    # Content metadata
    word_count: Mapped[Optional[int]] = mapped_column(Integer)
    sources_used: Mapped[Optional[List[str]]] = mapped_column(ARRAY(String))

    # Indexes
    __table_args__ = (
        Index("ix_generated_documents_case_id", "case_id"),
        Index("ix_generated_documents_type", "document_type"),
    )
