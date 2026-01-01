"""
Database Connection and Session Management
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.pool import NullPool
from contextlib import asynccontextmanager
from typing import AsyncGenerator
import logging

from app.config import settings

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Database URL Construction
# ─────────────────────────────────────────────────────────────────────────────

def get_database_url() -> str:
    """Construct async database URL from settings."""

    # PostgreSQL async URL format
    return (
        f"postgresql+asyncpg://{settings.DB_USER}:{settings.DB_PASSWORD}"
        f"@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Engine Configuration
# ─────────────────────────────────────────────────────────────────────────────

# Create async engine
engine = create_async_engine(
    get_database_url(),
    echo=settings.DB_ECHO,  # Log SQL queries in debug mode
    pool_pre_ping=True,  # Verify connections before use
    pool_size=settings.DB_POOL_SIZE,
    max_overflow=settings.DB_MAX_OVERFLOW,
)

# Create async session factory
async_session_factory = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


# ─────────────────────────────────────────────────────────────────────────────
# Session Dependencies
# ─────────────────────────────────────────────────────────────────────────────

async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """
    Dependency that provides a database session.

    Usage in FastAPI:
        @router.get("/items")
        async def get_items(db: AsyncSession = Depends(get_db)):
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


@asynccontextmanager
async def get_db_context() -> AsyncGenerator[AsyncSession, None]:
    """
    Context manager for database session.

    Usage:
        async with get_db_context() as db:
            ...
    """
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


def get_db_session_factory():
    """
    Get the async session factory for background tasks.

    Usage:
        factory = get_db_session_factory()
        async with factory() as db:
            ...
    """
    return get_db_context


# ─────────────────────────────────────────────────────────────────────────────
# Database Initialization
# ─────────────────────────────────────────────────────────────────────────────

async def init_db() -> None:
    """
    Initialize database - create tables if they don't exist.

    Note: In production, use Alembic migrations instead.
    """
    from sqlalchemy import text
    from app.models.database import Base
    # Import ontology models to register them with Base.metadata
    from app.models import ontology  # noqa: F401

    # First transaction: Create standard extensions and tables
    async with engine.begin() as conn:
        # Create required PostgreSQL extensions
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pg_trgm"))

        # Create all tables (database models + ontology models share Base)
        await conn.run_sync(Base.metadata.create_all)

    logger.info("Database initialized (including ontology tables)")

    # Separate transaction: Try Apache AGE extension (optional, may fail)
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE EXTENSION IF NOT EXISTS age"))
            logger.info("Apache AGE extension created/verified")
    except Exception as e:
        logger.warning(f"Apache AGE extension not available: {e}")


async def close_db() -> None:
    """Close database connections."""
    await engine.dispose()
    logger.info("Database connections closed")
