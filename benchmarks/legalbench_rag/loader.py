"""
Corpus loader for LegalBench-RAG benchmark.

Indexes the benchmark corpus into the Lex database.

Usage:
    python -m benchmarks.legalbench_rag.loader
    python -m benchmarks.legalbench_rag.loader --reset  # Clear existing data first
"""

import argparse
import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.config import settings
from app.db.session import async_session_factory
from app.models.database import Case, CaseFile, DocumentChunk, User
from app.services.rag.indexer import ChunkingStrategy, DocumentIndexer

# Data directories
DATA_DIR = Path(__file__).parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"
BENCHMARK_DIR = DATA_DIR / "benchmarks"

# Benchmark case identifier
BENCHMARK_CASE_TITLE = "LegalBench-RAG Benchmark"
BENCHMARK_USER_EMAIL = "benchmark@legalbench.test"


def log(msg: str) -> None:
    """Print log message."""
    print(f"[loader] {msg}")


async def get_or_create_benchmark_user(db: AsyncSession) -> UUID:
    """Get or create the benchmark user."""
    result = await db.execute(
        select(User).where(User.email == BENCHMARK_USER_EMAIL)
    )
    user = result.scalar_one_or_none()

    if user:
        log(f"Using existing benchmark user: {user.id}")
        return user.id

    user = User(
        id=uuid.uuid4(),
        email=BENCHMARK_USER_EMAIL,
        name="LegalBench Benchmark",
        hashed_password="",
        is_active=True,
        is_verified=True,
    )
    db.add(user)
    await db.commit()
    log(f"Created benchmark user: {user.id}")
    return user.id


async def get_or_create_benchmark_case(
    db: AsyncSession,
    user_id: UUID,
    reset: bool = False,
) -> UUID:
    """Get or create the benchmark case."""
    result = await db.execute(
        select(Case).where(Case.title == BENCHMARK_CASE_TITLE)
    )
    case = result.scalar_one_or_none()

    if case and reset:
        log(f"Resetting existing benchmark case: {case.id}")
        # Delete all chunks for files in this case
        await db.execute(
            delete(DocumentChunk).where(
                DocumentChunk.file_id.in_(
                    select(CaseFile.id).where(CaseFile.case_id == case.id)
                )
            )
        )
        # Delete all files
        await db.execute(delete(CaseFile).where(CaseFile.case_id == case.id))
        await db.commit()
        log("Cleared existing data")
        return case.id

    if case:
        log(f"Using existing benchmark case: {case.id}")
        return case.id

    case = Case(
        id=uuid.uuid4(),
        owner_id=user_id,
        title=BENCHMARK_CASE_TITLE,
        status="active",
        notes="LegalBench-RAG evaluation benchmark corpus",
    )
    db.add(case)
    await db.commit()
    log(f"Created benchmark case: {case.id}")
    return case.id


def get_corpus_files() -> list[Path]:
    """Get all corpus files to index."""
    if not CORPUS_DIR.exists():
        log(f"Corpus directory not found: {CORPUS_DIR}")
        return []

    files = []
    for f in CORPUS_DIR.rglob("*"):
        if f.is_file() and f.suffix in [".txt", ".md", ".json"]:
            files.append(f)

    return sorted(files)


async def index_corpus_file(
    file_path: Path,
    case_id: UUID,
    file_mapping: Dict[str, UUID],
    indexer: DocumentIndexer,
    db: AsyncSession,
) -> int:
    """Index a single corpus file."""
    # Check if already indexed
    relative_path = str(file_path.relative_to(CORPUS_DIR))

    result = await db.execute(
        select(CaseFile).where(
            CaseFile.case_id == case_id,
            CaseFile.filename == relative_path,
        )
    )
    existing = result.scalar_one_or_none()

    if existing and existing.is_indexed:
        # Verify chunks actually exist (may have failed due to rate limits)
        chunk_result = await db.execute(
            select(DocumentChunk.id).where(DocumentChunk.file_id == existing.id).limit(1)
        )
        has_chunks = chunk_result.scalar_one_or_none() is not None

        if has_chunks:
            file_mapping[relative_path] = existing.id
            return 0
        else:
            log(f"  Re-indexing (missing chunks): {relative_path}")
            # Reset indexed flag to re-index
            existing.is_indexed = False
            await db.commit()

    # Read file content
    try:
        content = file_path.read_text()
    except Exception as e:
        log(f"  Error reading {relative_path}: {e}")
        return 0

    # Create or update CaseFile
    if existing:
        file_id = existing.id
    else:
        file_id = uuid.uuid4()
        case_file = CaseFile(
            id=file_id,
            case_id=case_id,
            filename=relative_path,
            filepath=str(file_path),
            file_type=file_path.suffix[1:] if file_path.suffix else "txt",
            file_size=len(content.encode()),
            category="benchmark",
        )
        db.add(case_file)
        await db.commit()

    file_mapping[relative_path] = file_id

    # Index the content
    try:
        chunks_created = await indexer.index_document(
            file_id=file_id,
            content=content,
            db=db,
            strategy=ChunkingStrategy.PARAGRAPH,
        )

        # Update file as indexed
        result = await db.execute(select(CaseFile).where(CaseFile.id == file_id))
        case_file = result.scalar_one()
        case_file.is_indexed = True
        case_file.chunk_count = chunks_created
        await db.commit()

        return chunks_created

    except Exception as e:
        log(f"  Error indexing {relative_path}: {e}")
        return 0


async def save_file_mapping(file_mapping: Dict[str, UUID]) -> None:
    """Save file path to UUID mapping for evaluation."""
    mapping_file = DATA_DIR / "file_mapping.json"
    mapping_data = {path: str(uuid) for path, uuid in file_mapping.items()}
    mapping_file.write_text(json.dumps(mapping_data, indent=2))
    log(f"Saved file mapping to {mapping_file}")


async def load_corpus(reset: bool = False, quick_limit: Optional[int] = None) -> tuple[UUID, Dict[str, UUID]]:
    """Load the entire corpus into Lex database."""
    log("=" * 60)
    log("LegalBench-RAG Corpus Loader")
    if quick_limit:
        log(f"QUICK MODE: Loading files for first {quick_limit} queries per dataset")
    log("=" * 60)

    # Get corpus files
    files = get_corpus_files()
    if not files:
        log("No corpus files found!")
        log(f"Please run setup first: python -m benchmarks.legalbench_rag.setup")
        raise RuntimeError("No corpus files found")

    # Filter to required files for quick test
    if quick_limit:
        required = get_required_files_for_quick_test(quick_limit)
        log(f"Quick test needs {len(required)} files from corpus")
        files = [f for f in files if str(f.relative_to(CORPUS_DIR)) in required]
        log(f"Filtered to {len(files)} files")
    else:
        log(f"Found {len(files)} corpus files")

    # Calculate total characters
    total_chars = sum(f.stat().st_size for f in files)
    log(f"Total corpus size: {total_chars:,} bytes")

    # Initialize indexer
    indexer = DocumentIndexer()

    # File mapping for evaluation
    file_mapping: Dict[str, UUID] = {}

    async with async_session_factory() as db:
        # Create user and case
        user_id = await get_or_create_benchmark_user(db)
        case_id = await get_or_create_benchmark_case(db, user_id, reset)

        # Index files
        log("\nIndexing corpus files...")
        total_chunks = 0

        for i, file_path in enumerate(files, 1):
            relative_path = file_path.relative_to(CORPUS_DIR)
            log(f"[{i}/{len(files)}] {relative_path}")

            chunks = await index_corpus_file(
                file_path=file_path,
                case_id=case_id,
                file_mapping=file_mapping,
                indexer=indexer,
                db=db,
            )
            total_chunks += chunks

            if chunks > 0:
                log(f"  → {chunks} chunks created")

        # Save file mapping
        await save_file_mapping(file_mapping)

        # Summary
        log("\n" + "=" * 60)
        log("Loading Summary")
        log("=" * 60)
        log(f"Case ID:      {case_id}")
        log(f"Files:        {len(files)}")
        log(f"Total chunks: {total_chunks}")
        log(f"Corpus size:  {total_chars:,} bytes")
        log("=" * 60)

        log("\nCorpus loaded! You can now run:")
        log("  python -m benchmarks.legalbench_rag.evaluate")

        return case_id, file_mapping


def get_required_files_for_quick_test(limit: int = 20) -> set[str]:
    """Get corpus files needed for first N queries from each dataset."""
    required = set()
    for f in BENCHMARK_DIR.glob("*.json"):
        if f.name == "sample.json":
            continue
        try:
            data = json.loads(f.read_text())
            if "tests" in data:
                for t in data["tests"][:limit]:
                    for s in t.get("snippets", []):
                        required.add(s.get("file_path", ""))
        except Exception:
            pass
    return required


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Load LegalBench-RAG corpus")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Reset existing benchmark data before loading",
    )
    parser.add_argument(
        "--quick",
        type=int,
        default=None,
        metavar="N",
        help="Quick test mode: only load files for first N queries per dataset",
    )
    args = parser.parse_args()

    try:
        asyncio.run(load_corpus(reset=args.reset, quick_limit=args.quick))
        return 0
    except Exception as e:
        log(f"Error: {e}")
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
