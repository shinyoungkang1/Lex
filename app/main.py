"""
Lex - AI-Powered Legal Research Platform
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging

from app.config import settings
from app.db.session import init_db, close_db

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events."""
    # Startup
    logger.info("Starting Lex...")
    logger.info(f"Environment: {settings.ENVIRONMENT}")
    logger.info(f"Database: {settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}")
    logger.info(f"Case files directory: {settings.CASE_FILES_DIR}")

    # Ensure directories exist
    settings.CASE_FILES_DIR.mkdir(parents=True, exist_ok=True)

    # Initialize database
    await init_db()
    logger.info("Database initialized")

    yield

    # Shutdown
    await close_db()
    logger.info("Shutting down Lex...")


# Create FastAPI app
app = FastAPI(
    title="Lex",
    description="AI-Powered Legal Research Platform",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Import and include routers
from app.routers import chat, cases, files, documents

app.include_router(chat.router, prefix="/api/chat", tags=["Chat"])
app.include_router(cases.router, prefix="/api/cases", tags=["Cases"])
app.include_router(files.router, prefix="/api/files", tags=["Files"])
app.include_router(documents.router, prefix="/api/documents", tags=["Documents"])


@app.get("/")
async def root():
    return {
        "name": "Lex",
        "version": "1.0.0",
        "status": "running",
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "services": {
            "gemini": settings.GOOGLE_API_KEY is not None,
            "claude": settings.ANTHROPIC_API_KEY is not None,
            "grok": settings.XAI_API_KEY is not None,
        }
    }
