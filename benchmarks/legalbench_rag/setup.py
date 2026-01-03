"""
Setup script for LegalBench-RAG benchmark.

Downloads and prepares the benchmark data.

Usage:
    python -m benchmarks.legalbench_rag.setup
"""

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

# Benchmark data locations
LEGALBENCH_RAG_REPO = "https://github.com/zeroentropy-cc/legalbenchrag.git"
DATA_DIR = Path(__file__).parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
REPO_DIR = DATA_DIR / "legalbenchrag"


def log(msg: str) -> None:
    """Print log message."""
    print(f"[setup] {msg}")


def run_command(cmd: list[str], cwd: Optional[Path] = None) -> bool:
    """Run a shell command."""
    try:
        result = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        log(f"Command failed: {' '.join(cmd)}")
        log(f"Error: {e.stderr}")
        return False


def clone_repo() -> bool:
    """Clone the LegalBench-RAG repository."""
    if REPO_DIR.exists():
        log(f"Repository already exists at {REPO_DIR}")
        # Pull latest changes
        log("Pulling latest changes...")
        return run_command(["git", "pull"], cwd=REPO_DIR)

    log(f"Cloning repository from {LEGALBENCH_RAG_REPO}...")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return run_command(["git", "clone", LEGALBENCH_RAG_REPO, str(REPO_DIR)])


def check_data_files() -> bool:
    """Check if required data files exist."""
    # Look for corpus and benchmark directories in the cloned repo
    repo_data = REPO_DIR / "data"

    if not repo_data.exists():
        log("Data directory not found in repo. Checking for download instructions...")

        # Read README for download link
        readme = REPO_DIR / "README.md"
        if readme.exists():
            content = readme.read_text()
            if "dropbox" in content.lower() or "download" in content.lower():
                log("Data needs to be downloaded separately.")
                log("Please check the README for download instructions:")
                log(f"  {readme}")
                return False

    return True


def setup_directories() -> None:
    """Create necessary directories."""
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)
    BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    log(f"Created directories: {CORPUS_DIR}, {BENCHMARK_DIR}")


def link_or_copy_data() -> bool:
    """Link or copy data from cloned repo to our data directory."""
    repo_data = REPO_DIR / "data"

    if not repo_data.exists():
        log("No data directory found in repo.")
        return False

    # Check for corpus
    repo_corpus = repo_data / "corpus"
    if repo_corpus.exists():
        if not CORPUS_DIR.exists() or not list(CORPUS_DIR.iterdir()):
            log(f"Linking corpus from {repo_corpus}")
            if CORPUS_DIR.exists():
                shutil.rmtree(CORPUS_DIR)
            CORPUS_DIR.symlink_to(repo_corpus.resolve())
    else:
        log("Corpus directory not found in repo data.")

    # Check for benchmarks
    repo_benchmarks = repo_data / "benchmarks"
    if repo_benchmarks.exists():
        if not BENCHMARK_DIR.exists() or not list(BENCHMARK_DIR.iterdir()):
            log(f"Linking benchmarks from {repo_benchmarks}")
            if BENCHMARK_DIR.exists():
                shutil.rmtree(BENCHMARK_DIR)
            BENCHMARK_DIR.symlink_to(repo_benchmarks.resolve())
    else:
        log("Benchmarks directory not found in repo data.")

    return True


def verify_setup() -> dict:
    """Verify the setup and return statistics."""
    stats = {
        "corpus_files": 0,
        "corpus_chars": 0,
        "benchmark_files": 0,
        "total_queries": 0,
    }

    # Count corpus files
    if CORPUS_DIR.exists():
        for f in CORPUS_DIR.rglob("*"):
            if f.is_file() and f.suffix in [".txt", ".md", ".json"]:
                stats["corpus_files"] += 1
                try:
                    stats["corpus_chars"] += len(f.read_text())
                except Exception:
                    pass

    # Count benchmark queries
    if BENCHMARK_DIR.exists():
        for f in BENCHMARK_DIR.rglob("*.json"):
            stats["benchmark_files"] += 1
            try:
                data = json.loads(f.read_text())
                if isinstance(data, list):
                    stats["total_queries"] += len(data)
                elif isinstance(data, dict) and "queries" in data:
                    stats["total_queries"] += len(data["queries"])
            except Exception:
                pass

    return stats


def create_sample_benchmark() -> None:
    """Create a sample benchmark file for testing if none exists."""
    sample_file = BENCHMARK_DIR / "sample.json"
    if sample_file.exists():
        return

    log("Creating sample benchmark file for testing...")

    sample_data = [
        {
            "query_id": "sample_001",
            "query": "What is the governing law for this agreement?",
            "dataset": "sample",
            "ground_truth": [
                {
                    "file": "sample_contract.txt",
                    "start_char": 0,
                    "end_char": 100,
                    "text": "This Agreement shall be governed by the laws of the State of Delaware.",
                }
            ],
        },
        {
            "query_id": "sample_002",
            "query": "What is the termination notice period?",
            "dataset": "sample",
            "ground_truth": [
                {
                    "file": "sample_contract.txt",
                    "start_char": 200,
                    "end_char": 300,
                    "text": "Either party may terminate this Agreement with 30 days written notice.",
                }
            ],
        },
    ]

    sample_file.write_text(json.dumps(sample_data, indent=2))

    # Create sample corpus file
    sample_corpus = CORPUS_DIR / "sample_contract.txt"
    if not sample_corpus.exists():
        sample_corpus.write_text(
            """SAMPLE AGREEMENT

This Agreement shall be governed by the laws of the State of Delaware.

ARTICLE 1 - DEFINITIONS
...

ARTICLE 2 - TERMINATION
Either party may terminate this Agreement with 30 days written notice.

ARTICLE 3 - CONFIDENTIALITY
...
"""
        )

    log(f"Created sample benchmark at {sample_file}")


def main() -> int:
    """Main setup function."""
    log("=" * 60)
    log("LegalBench-RAG Setup")
    log("=" * 60)

    # Step 1: Clone repository
    log("\nStep 1: Cloning LegalBench-RAG repository...")
    if not clone_repo():
        log("Failed to clone repository.")
        return 1

    # Step 2: Setup directories
    log("\nStep 2: Setting up directories...")
    setup_directories()

    # Step 3: Check for data
    log("\nStep 3: Checking for data files...")
    if not check_data_files():
        log("\nData files not found in repository.")
        log("The LegalBench-RAG dataset may need to be downloaded separately.")
        log("\nPlease check the repository README for download instructions:")
        log(f"  {REPO_DIR / 'README.md'}")
        log("\nAfter downloading, place files in:")
        log(f"  Corpus: {CORPUS_DIR}")
        log(f"  Benchmarks: {BENCHMARK_DIR}")

        # Create sample for testing
        create_sample_benchmark()
        log("\nCreated sample benchmark for testing purposes.")

    # Step 4: Link/copy data
    log("\nStep 4: Linking data files...")
    link_or_copy_data()

    # Step 5: Verify setup
    log("\nStep 5: Verifying setup...")
    stats = verify_setup()

    log("\n" + "=" * 60)
    log("Setup Summary")
    log("=" * 60)
    log(f"Corpus files:    {stats['corpus_files']}")
    log(f"Corpus chars:    {stats['corpus_chars']:,}")
    log(f"Benchmark files: {stats['benchmark_files']}")
    log(f"Total queries:   {stats['total_queries']}")
    log("=" * 60)

    if stats["corpus_files"] == 0 or stats["total_queries"] == 0:
        log("\nWARNING: No data found. Please download the dataset.")
        log("See: https://github.com/zeroentropy-cc/legalbenchrag")
        return 1

    log("\nSetup complete! You can now run:")
    log("  python -m benchmarks.legalbench_rag.loader    # Index corpus")
    log("  python -m benchmarks.legalbench_rag.evaluate  # Run evaluation")

    return 0


if __name__ == "__main__":
    sys.exit(main())
