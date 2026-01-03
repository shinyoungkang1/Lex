"""
Pipeline Logger - Detailed per-query logging for LegalBench-RAG evaluation.

Creates structured output folders with full pipeline traces including:
- All prompts (system + user)
- All model outputs
- Gemini thought_signature from extended thinking
- Intermediate results from each pipeline stage
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

logger = logging.getLogger(__name__)


def json_serializer(obj: Any) -> Any:
    """Custom JSON serializer for non-standard types."""
    if isinstance(obj, UUID):
        return str(obj)
    if isinstance(obj, datetime):
        return obj.isoformat()
    if isinstance(obj, bytes):
        return f"<binary:{len(obj)} bytes>"
    if hasattr(obj, '__dict__'):
        return obj.__dict__
    return str(obj)


@dataclass
class StageLog:
    """Log data for a single pipeline stage."""
    stage_name: str
    system_prompt: Optional[str] = None
    user_prompt: Optional[str] = None
    model_output: Optional[str] = None
    thought_signature: Optional[str] = None  # Gemini extended thinking
    parsed_output: Optional[Dict[str, Any]] = None
    duration_ms: Optional[float] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class ChunkLog:
    """Logged chunk data (without embedding vectors)."""
    chunk_id: str
    file_id: str
    file_name: Optional[str]
    content: str  # Full content, not truncated
    chunk_index: int
    page_number: Optional[int]
    section: Optional[str]
    similarity: float
    semantic_rank: Optional[int] = None
    keyword_rank: Optional[int] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class QueryLog:
    """Complete log for a single query evaluation."""
    query_id: str
    query_text: str
    dataset: str
    ground_truth: List[Dict[str, Any]]

    # Pipeline stages
    stage1_planning: Optional[StageLog] = None
    stage2_hyde: Optional[StageLog] = None
    stage3_retrieval: Optional[Dict[str, Any]] = None  # semantic + keyword results
    stage4_rrf: Optional[Dict[str, Any]] = None
    stage5_rerank: Optional[StageLog] = None
    stage6_context: Optional[Dict[str, Any]] = None

    # Evaluation results
    evaluation: Optional[Dict[str, Any]] = None

    # Timing
    total_duration_ms: Optional[float] = None


class PipelineLogger:
    """Handles creation of detailed logging folders and files."""

    def __init__(self, base_dir: Path, run_name: Optional[str] = None):
        """Initialize pipeline logger.

        Args:
            base_dir: Base directory for results (e.g., benchmarks/legalbench_rag/results)
            run_name: Optional custom run name (defaults to Run_N_datetime)
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # Create run folder
        if run_name:
            self.run_dir = self.base_dir / run_name
        else:
            self.run_dir = self._create_run_folder()

        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._query_count = 0

    def _create_run_folder(self) -> Path:
        """Create a new run folder with incrementing number."""
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

        # Find next run number
        existing_runs = list(self.base_dir.glob("Run_*"))
        run_numbers = []
        for run in existing_runs:
            try:
                num = int(run.name.split("_")[1])
                run_numbers.append(num)
            except (IndexError, ValueError):
                pass

        next_num = max(run_numbers, default=0) + 1
        return self.base_dir / f"Run_{next_num}_{timestamp}"

    def save_run_config(self, config: Dict[str, Any]) -> None:
        """Save run configuration."""
        config_path = self.run_dir / "run_config.json"
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2, default=json_serializer)
        logger.info(f"Run config saved to {config_path}")

    def create_query_folder(self, query_id: str) -> Path:
        """Create folder for a specific query."""
        self._query_count += 1
        # Zero-pad query number for sorting
        folder_name = f"query_{self._query_count:04d}_{query_id}"
        query_dir = self.run_dir / folder_name
        query_dir.mkdir(parents=True, exist_ok=True)
        return query_dir

    def save_query_input(
        self,
        query_dir: Path,
        query_id: str,
        query_text: str,
        dataset: str,
        ground_truth: List[Dict[str, Any]],
    ) -> None:
        """Save query input data."""
        data = {
            "query_id": query_id,
            "query_text": query_text,
            "dataset": dataset,
            "ground_truth": ground_truth,
        }
        with open(query_dir / "query.json", "w") as f:
            json.dump(data, f, indent=2, default=json_serializer)

    def save_stage(
        self,
        query_dir: Path,
        stage_name: str,
        stage_log: StageLog,
    ) -> None:
        """Save a pipeline stage log."""
        filename = f"{stage_name}.json"
        with open(query_dir / filename, "w") as f:
            json.dump(stage_log.to_dict(), f, indent=2, default=json_serializer)

    def save_retrieval_results(
        self,
        query_dir: Path,
        semantic_results: List[ChunkLog],
        keyword_results: List[ChunkLog],
    ) -> None:
        """Save stage 3 retrieval results."""
        data = {
            "semantic_search": {
                "count": len(semantic_results),
                "results": [r.to_dict() for r in semantic_results],
            },
            "keyword_search": {
                "count": len(keyword_results),
                "results": [r.to_dict() for r in keyword_results],
            },
        }
        with open(query_dir / "stage3_retrieval.json", "w") as f:
            json.dump(data, f, indent=2, default=json_serializer)

    def save_rrf_results(
        self,
        query_dir: Path,
        fused_results: List[ChunkLog],
        rrf_k: int,
    ) -> None:
        """Save stage 4 RRF fusion results."""
        data = {
            "rrf_k": rrf_k,
            "count": len(fused_results),
            "results": [r.to_dict() for r in fused_results],
        }
        with open(query_dir / "stage4_rrf.json", "w") as f:
            json.dump(data, f, indent=2, default=json_serializer)

    def save_context(
        self,
        query_dir: Path,
        final_chunks: List[ChunkLog],
        context_text: str,
    ) -> None:
        """Save stage 6 final context assembly."""
        data = {
            "final_chunk_count": len(final_chunks),
            "final_chunks": [c.to_dict() for c in final_chunks],
            "assembled_context": context_text,
        }
        with open(query_dir / "stage6_context.json", "w") as f:
            json.dump(data, f, indent=2, default=json_serializer)

    def save_evaluation(
        self,
        query_dir: Path,
        metrics: Dict[str, Any],
    ) -> None:
        """Save evaluation metrics for this query."""
        with open(query_dir / "evaluation.json", "w") as f:
            json.dump(metrics, f, indent=2, default=json_serializer)

    def save_summary(self, summary: Dict[str, Any]) -> None:
        """Save aggregate summary for the run."""
        summary_path = self.run_dir / "summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2, default=json_serializer)
        logger.info(f"Summary saved to {summary_path}")

    @property
    def run_path(self) -> Path:
        """Get the run directory path."""
        return self.run_dir


@dataclass
class PipelineTrace:
    """Complete pipeline execution trace for a single query."""

    # Stage 1: Query Planning
    planning_prompt: Optional[str] = None
    planning_output: Optional[str] = None
    planning_thought: Optional[str] = None
    search_plan: Optional[Dict[str, Any]] = None

    # Stage 2: HyDE
    hyde_prompt: Optional[str] = None
    hyde_output: Optional[str] = None
    hyde_thought: Optional[str] = None

    # Stage 3: Retrieval (no LLM calls, just results)
    semantic_results: List[Dict[str, Any]] = field(default_factory=list)
    keyword_results: List[Dict[str, Any]] = field(default_factory=list)

    # Stage 4: RRF Fusion (no LLM calls, just results)
    rrf_results: List[Dict[str, Any]] = field(default_factory=list)
    rrf_k: int = 60

    # Stage 5: Reranking
    rerank_prompt: Optional[str] = None
    rerank_output: Optional[str] = None
    rerank_thought: Optional[str] = None
    rerank_scores: Optional[List[float]] = None

    # Stage 6: Context Assembly (no LLM calls)
    final_chunks: List[Dict[str, Any]] = field(default_factory=list)
    final_context: Optional[str] = None

    # Timing
    stage_timings: Dict[str, float] = field(default_factory=dict)
    total_time_ms: float = 0.0
