"""
Evaluation runner for LegalBench-RAG benchmark.

Runs queries through Lex retrievers and calculates metrics.

Usage:
    python -m benchmarks.legalbench_rag.evaluate
    python -m benchmarks.legalbench_rag.evaluate --retriever enterprise
    python -m benchmarks.legalbench_rag.evaluate --retriever basic
    python -m benchmarks.legalbench_rag.evaluate --compare-all
    python -m benchmarks.legalbench_rag.evaluate --no-hyde --no-rerank
    python -m benchmarks.legalbench_rag.evaluate --log-full
"""

import argparse
import asyncio
from dataclasses import asdict, dataclass
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.config import settings
from app.db.session import async_session_factory
from app.models.database import Case, CaseFile
from app.services.llm.gemini import GeminiClient
from app.services.rag.enterprise_retriever import EnterpriseRetriever, PipelineTrace
from app.services.rag.retriever import DocumentRetriever, RetrievalResult
from app.services.rag.agentic_rag import AgenticRAG, AgenticEventType

from .metrics import (
    EvaluationReport,
    GroundTruthSnippet,
    QueryEvalResult,
    RetrievedSnippet,
    aggregate_results,
    calculate_query_metrics,
)
from .report import generate_report
from .pipeline_logger import PipelineLogger, StageLog

# Data directories
DATA_DIR = Path(__file__).parent / "data"
CORPUS_DIR = DATA_DIR / "corpus"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
RESULTS_DIR = Path(__file__).parent / "results"

# Benchmark case identifier
BENCHMARK_CASE_TITLE = "LegalBench-RAG Benchmark"


def log(msg: str) -> None:
    """Print log message."""
    print(f"[eval] {msg}")


def load_file_mapping() -> Dict[str, UUID]:
    """Load file path to UUID mapping."""
    mapping_file = DATA_DIR / "file_mapping.json"
    if not mapping_file.exists():
        log("File mapping not found. Please run loader first.")
        return {}

    data = json.loads(mapping_file.read_text())
    return {path: UUID(uuid_str) for path, uuid_str in data.items()}


def load_benchmark_queries() -> List[Dict[str, Any]]:
    """Load all benchmark queries from JSON files."""
    queries = []

    if not BENCHMARK_DIR.exists():
        log(f"Benchmark directory not found: {BENCHMARK_DIR}")
        return queries

    for f in BENCHMARK_DIR.rglob("*.json"):
        try:
            data = json.loads(f.read_text())
            dataset_name = f.stem  # cuad, maud, contractnli, privacy_qa

            # LegalBench-RAG format: {"tests": [...]}
            if isinstance(data, dict) and "tests" in data:
                for i, item in enumerate(data["tests"]):
                    item["source_file"] = f.name
                    item["dataset"] = dataset_name
                    item["query_id"] = f"{dataset_name}_{i}"
                    queries.append(item)
            # Handle list format
            elif isinstance(data, list):
                for i, item in enumerate(data):
                    item["source_file"] = f.name
                    item["dataset"] = dataset_name
                    item["query_id"] = f"{dataset_name}_{i}"
                    queries.append(item)
            # Handle other dict formats
            elif isinstance(data, dict):
                if "queries" in data:
                    for i, item in enumerate(data["queries"]):
                        item["source_file"] = f.name
                        item["dataset"] = dataset_name
                        item["query_id"] = f"{dataset_name}_{i}"
                        queries.append(item)

        except Exception as e:
            log(f"Error loading {f}: {e}")

    return queries


def parse_ground_truth(
    query_data: Dict[str, Any],
    file_mapping: Dict[str, UUID],
) -> List[GroundTruthSnippet]:
    """Parse ground truth snippets from query data."""
    snippets = []

    # LegalBench-RAG uses "snippets" key
    gt_data = query_data.get("snippets", [])
    if not gt_data:
        gt_data = query_data.get("ground_truth", [])
    if not gt_data:
        gt_data = query_data.get("answers", [])

    for gt in gt_data:
        if isinstance(gt, str):
            # Simple text answer
            snippets.append(
                GroundTruthSnippet(
                    file_path="",
                    start_char=0,
                    end_char=len(gt),
                    text=gt,
                    dataset=query_data.get("dataset", ""),
                )
            )
        elif isinstance(gt, dict):
            file_path = gt.get("file_path", gt.get("file", gt.get("document", "")))

            # LegalBench-RAG uses "span": [start, end] format
            span = gt.get("span", [])
            if span and len(span) == 2:
                start_char, end_char = span[0], span[1]
            else:
                start_char = gt.get("start_char", gt.get("start", 0))
                end_char = gt.get("end_char", gt.get("end", 0))

            snippets.append(
                GroundTruthSnippet(
                    file_path=file_path,
                    start_char=start_char,
                    end_char=end_char,
                    text=gt.get("answer", gt.get("text", gt.get("snippet", ""))),
                    dataset=query_data.get("dataset", ""),
                )
            )

    return snippets


async def get_benchmark_case_id(db: AsyncSession) -> Optional[UUID]:
    """Get the benchmark case ID."""
    result = await db.execute(
        select(Case).where(Case.title == BENCHMARK_CASE_TITLE)
    )
    case = result.scalar_one_or_none()
    return case.id if case else None


async def run_single_query(
    query: str,
    case_id: UUID,
    db: AsyncSession,
    retriever_type: str,
    enterprise_retriever: Optional[EnterpriseRetriever],
    basic_retriever: Optional[DocumentRetriever],
    top_k: int = 10,
    with_trace: bool = False,
) -> Tuple[List[RetrievedSnippet], Optional[PipelineTrace]]:
    """Run a single query through the specified retriever.

    Args:
        query: Search query
        case_id: Case ID
        db: Database session
        retriever_type: "enterprise" or "basic"
        enterprise_retriever: Enterprise retriever instance
        basic_retriever: Basic retriever instance
        top_k: Number of results
        with_trace: If True, capture full pipeline trace (enterprise only)

    Returns:
        Tuple of (retrieved snippets, pipeline trace or None)
    """
    trace = None

    try:
        if retriever_type == "enterprise" and enterprise_retriever:
            if with_trace:
                result, trace = await enterprise_retriever.search_with_trace(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=top_k,
                )
            else:
                result = await enterprise_retriever.search(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=top_k,
                )
        elif basic_retriever:
            result = await basic_retriever.retrieve(
                query=query,
                case_id=case_id,
                db=db,
                top_k=top_k,
            )
        else:
            return [], None

        # Convert to RetrievedSnippet
        snippets = []
        for chunk in result.chunks:
            # Get file path from database
            file_result = await db.execute(
                select(CaseFile).where(CaseFile.id == chunk.file_id)
            )
            case_file = file_result.scalar_one_or_none()
            file_path = case_file.filename if case_file else ""

            # Get character positions from chunk (or fall back to metadata)
            start_char = chunk.start_char
            end_char = chunk.end_char
            if start_char is None or end_char is None:
                metadata = chunk.metadata or {}
                start_char = metadata.get("start_char")
                end_char = metadata.get("end_char")

            snippets.append(
                RetrievedSnippet(
                    chunk_id=chunk.chunk_id,
                    file_id=chunk.file_id,
                    file_path=file_path,
                    content=chunk.content,
                    similarity=chunk.similarity,
                    start_char=start_char,
                    end_char=end_char,
                )
            )

        return snippets, trace

    except Exception as e:
        log(f"  Error running query: {e}")
        return [], trace


@dataclass
class AgenticIteration:
    """Captures one THINK-SEARCH-VALIDATE iteration."""
    step_number: int
    think_thought: str
    think_action: str
    think_query: Optional[str]
    think_confidence: float
    think_gaps: List[str]
    search_results: List[RetrievedSnippet]
    search_sources: List[str]
    validate_sufficient: bool
    validate_answers: List[str]
    validate_citations: List[dict]
    validate_confidence: float


@dataclass
class AgenticQueryTrace:
    """Full trace of AgenticRAG query execution."""
    query_id: str
    query_text: str
    dataset: str
    iterations: List[AgenticIteration]
    total_iterations: int
    final_confidence: float
    final_answer: str
    all_chunks_retrieved: List[RetrievedSnippet]
    total_duration_ms: int
    # Answer correctness
    expected_answer: str = ""
    answer_correct: Optional[bool] = None
    answer_match_reason: str = ""


async def run_agentic_query(
    query: str,
    query_id: str,
    dataset: str,
    case_id: UUID,
    db: AsyncSession,
    agentic_rag: AgenticRAG,
    expected_answer: str = "",
    gemini_client: Optional[GeminiClient] = None,
) -> Tuple[List[RetrievedSnippet], AgenticQueryTrace]:
    """Run query through AgenticRAG and capture full trace.

    Args:
        query: Search query
        query_id: Query identifier
        dataset: Dataset name
        case_id: Case ID
        db: Database session
        agentic_rag: AgenticRAG instance
        expected_answer: Expected answer text for correctness checking
        gemini_client: GeminiClient for answer correctness checking

    Returns:
        Tuple of (all retrieved snippets, full trace)
    """
    import time
    start_time = time.time()

    iterations = []
    all_snippets: List[RetrievedSnippet] = []
    current_iteration: Dict[str, Any] = {}
    final_confidence = 0.0
    final_answer = ""

    try:
        async for event in agentic_rag.process_stream(query, case_id, db):
            if event.event_type == AgenticEventType.THINKING:
                # Check if this is an actual THINK result (has action)
                if event.data.get("action"):
                    current_iteration = {
                        "step_number": event.step_number,
                        "think_thought": event.data.get("thought", ""),
                        "think_action": event.data.get("action", ""),
                        "think_query": event.data.get("search_query"),
                        "think_confidence": event.data.get("confidence", 0),
                        "think_gaps": event.data.get("gaps_remaining", []),
                        "search_results": [],
                        "search_sources": [],
                        "validate_sufficient": False,
                        "validate_answers": [],
                        "validate_citations": [],
                        "validate_confidence": 0,
                    }

            elif event.event_type == AgenticEventType.SEARCHING:
                if "results_count" in event.data:
                    sources = event.data.get("sources", [])
                    current_iteration["search_sources"] = sources
                    # We'll get chunks from the evidence later

            elif event.event_type == AgenticEventType.VALIDATING:
                if "is_sufficient" in event.data:
                    current_iteration["validate_sufficient"] = event.data["is_sufficient"]
                    current_iteration["validate_answers"] = event.data.get("answers_found", [])
                    current_iteration["validate_citations"] = event.data.get("evidence_citations", [])
                    current_iteration["validate_confidence"] = event.data.get("confidence", 0)

                    # Create iteration and add to list
                    if current_iteration.get("step_number"):
                        iterations.append(AgenticIteration(
                            step_number=current_iteration["step_number"],
                            think_thought=current_iteration["think_thought"],
                            think_action=current_iteration["think_action"],
                            think_query=current_iteration["think_query"],
                            think_confidence=current_iteration["think_confidence"],
                            think_gaps=current_iteration["think_gaps"],
                            search_results=current_iteration["search_results"],
                            search_sources=current_iteration["search_sources"],
                            validate_sufficient=current_iteration["validate_sufficient"],
                            validate_answers=current_iteration["validate_answers"],
                            validate_citations=current_iteration["validate_citations"],
                            validate_confidence=current_iteration["validate_confidence"],
                        ))

            elif event.event_type == AgenticEventType.COMPLETE:
                final_confidence = event.data.get("confidence", 0)
                final_answer = event.data.get("answer", "")

                # Get all evidence chunks from the complete event
                evidence = event.data.get("evidence", [])
                for ev in evidence:
                    snippet = RetrievedSnippet(
                        chunk_id=ev.get("chunk_id", UUID("00000000-0000-0000-0000-000000000000")),
                        file_id=ev.get("file_id", UUID("00000000-0000-0000-0000-000000000000")),
                        file_path=ev.get("source", ""),
                        content=ev.get("content", ""),
                        similarity=ev.get("relevance_score", 0.0),
                        start_char=None,
                        end_char=None,
                    )
                    all_snippets.append(snippet)

    except Exception as e:
        log(f"  AgenticRAG error: {e}")

    duration_ms = int((time.time() - start_time) * 1000)

    # Check answer correctness if expected answer provided
    answer_correct = None
    answer_match_reason = ""
    if expected_answer and final_answer and gemini_client:
        try:
            answer_correct, answer_match_reason = await _check_answer_correctness(
                query=query,
                expected_answer=expected_answer,
                actual_answer=final_answer,
                gemini_client=gemini_client,
            )
        except Exception as e:
            answer_match_reason = f"Error checking: {e}"

    trace = AgenticQueryTrace(
        query_id=query_id,
        query_text=query,
        dataset=dataset,
        iterations=iterations,
        total_iterations=len(iterations),
        final_confidence=final_confidence,
        final_answer=final_answer,
        all_chunks_retrieved=all_snippets,
        total_duration_ms=duration_ms,
        expected_answer=expected_answer,
        answer_correct=answer_correct,
        answer_match_reason=answer_match_reason,
    )

    return all_snippets, trace


async def _check_answer_correctness(
    query: str,
    expected_answer: str,
    actual_answer: str,
    gemini_client: GeminiClient,
) -> Tuple[bool, str]:
    """Check if the actual answer correctly answers the query given the expected answer.

    Uses LLM to semantically compare answers since exact match would be too strict.

    Returns:
        Tuple of (is_correct, reasoning)
    """
    prompt = f"""You are evaluating if an AI-generated answer correctly answers a legal question.

QUESTION: {query}

EXPECTED ANSWER (ground truth from legal document):
{expected_answer[:2000]}

ACTUAL ANSWER (AI-generated):
{actual_answer[:2000]}

Determine if the ACTUAL ANSWER correctly captures the key information from the EXPECTED ANSWER.
The actual answer doesn't need to be word-for-word identical, but it must:
1. Provide the same substantive legal conclusion or information
2. Not contradict the expected answer
3. Address the core question being asked

Respond with JSON:
{{"is_correct": true/false, "reasoning": "Brief explanation (1-2 sentences)"}}
"""

    response = await gemini_client.analyze(content=prompt, instructions="Evaluate if the answer is correct.")

    # Parse JSON response
    import re
    json_match = re.search(r'\{[^{}]*"is_correct"[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            result = json.loads(json_match.group())
            return result.get("is_correct", False), result.get("reasoning", "")
        except json.JSONDecodeError:
            pass

    # Fallback: check if response contains positive indicators
    lower_response = response.lower()
    is_correct = "true" in lower_response and "is_correct" in lower_response
    return is_correct, response[:200]


def save_agentic_trace(
    pipeline_logger: PipelineLogger,
    query_id: str,
    query_text: str,
    dataset: str,
    ground_truth: List[GroundTruthSnippet],
    trace: AgenticQueryTrace,
    eval_result: QueryEvalResult,
) -> None:
    """Save AgenticRAG trace with all iterations."""
    query_dir = pipeline_logger.create_query_folder(query_id)

    # Save query input
    gt_dicts = [
        {
            "file_path": gt.file_path,
            "start_char": gt.start_char,
            "end_char": gt.end_char,
            "text": gt.text,
            "dataset": gt.dataset,
        }
        for gt in ground_truth
    ]
    pipeline_logger.save_query_input(query_dir, query_id, query_text, dataset, gt_dicts)

    # Save each iteration
    for iteration in trace.iterations:
        iter_data = {
            "step_number": iteration.step_number,
            "think": {
                "thought": iteration.think_thought,
                "action": iteration.think_action,
                "query": iteration.think_query,
                "confidence": iteration.think_confidence,
                "gaps": iteration.think_gaps,
            },
            "search": {
                "sources": iteration.search_sources,
                "results_count": len(iteration.search_sources),
            },
            "validate": {
                "is_sufficient": iteration.validate_sufficient,
                "answers_found": iteration.validate_answers,
                "citations": iteration.validate_citations,
                "confidence": iteration.validate_confidence,
            },
        }
        with open(query_dir / f"iteration_{iteration.step_number}.json", "w") as f:
            json.dump(iter_data, f, indent=2)

    # Save agentic summary
    summary = {
        "total_iterations": trace.total_iterations,
        "final_confidence": trace.final_confidence,
        "final_answer": trace.final_answer[:1000] if trace.final_answer else "",
        "total_chunks": len(trace.all_chunks_retrieved),
        "duration_ms": trace.total_duration_ms,
        # Answer correctness
        "expected_answer": trace.expected_answer[:500] if trace.expected_answer else "",
        "answer_correct": trace.answer_correct,
        "answer_match_reason": trace.answer_match_reason,
    }
    with open(query_dir / "agentic_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # Save evaluation metrics
    eval_data = {
        "query_id": eval_result.query_id,
        "precision_at_k": eval_result.precision_at_k,
        "recall_at_k": eval_result.recall_at_k,
        "matched_snippets": eval_result.matched_snippets,
        "total_gt_snippets": eval_result.total_gt_snippets,
        "char_precision": eval_result.char_precision,
        "char_recall": eval_result.char_recall,
        "char_f1": eval_result.char_f1,
        "total_duration_ms": trace.total_duration_ms,
    }
    pipeline_logger.save_evaluation(query_dir, eval_data)


def save_trace_to_folder(
    pipeline_logger: PipelineLogger,
    query_id: str,
    query_text: str,
    dataset: str,
    ground_truth: List[GroundTruthSnippet],
    trace: PipelineTrace,
    eval_result: QueryEvalResult,
) -> None:
    """Save a pipeline trace to the query folder."""
    # Create query folder
    query_dir = pipeline_logger.create_query_folder(query_id)

    # Save query input
    gt_dicts = [
        {
            "file_path": gt.file_path,
            "start_char": gt.start_char,
            "end_char": gt.end_char,
            "text": gt.text,
            "dataset": gt.dataset,
        }
        for gt in ground_truth
    ]
    pipeline_logger.save_query_input(query_dir, query_id, query_text, dataset, gt_dicts)

    # Stage 1: Planning
    if trace.planning_prompt or trace.planning_output:
        stage1 = StageLog(
            stage_name="stage1_planning",
            system_prompt=None,  # Included in user_prompt for Gemini
            user_prompt=trace.planning_prompt,
            model_output=trace.planning_output,
            thought_signature=trace.planning_thought,
            parsed_output=trace.search_plan,
            duration_ms=trace.planning_duration_ms,
        )
        pipeline_logger.save_stage(query_dir, "stage1_planning", stage1)

    # Stage 2: HyDE
    if trace.hyde_prompt or trace.hyde_output:
        stage2 = StageLog(
            stage_name="stage2_hyde",
            user_prompt=trace.hyde_prompt,
            model_output=trace.hyde_output,
            thought_signature=trace.hyde_thought,
            duration_ms=trace.hyde_duration_ms,
        )
        pipeline_logger.save_stage(query_dir, "stage2_hyde", stage2)

    # Stage 3: Retrieval (JSON directly)
    retrieval_data = {
        "multi_query_count": trace.multi_query_count,
        "semantic_search": {
            "count": len(trace.semantic_results),
            "results": trace.semantic_results,
        },
        "keyword_search": {
            "count": len(trace.keyword_results),
            "results": trace.keyword_results,
        },
        "entity_search": {
            "count": len(trace.entity_results),
            "results": trace.entity_results,
        },
        "entity_file_semantic_search": {
            "count": len(trace.entity_file_semantic_results),
            "results": trace.entity_file_semantic_results,
        },
        "duration_ms": trace.retrieval_duration_ms,
    }
    with open(query_dir / "stage3_retrieval.json", "w") as f:
        json.dump(retrieval_data, f, indent=2)

    # Stage 4: RRF Fusion
    rrf_data = {
        "rrf_k": trace.rrf_k,
        "count": len(trace.rrf_results),
        "results": trace.rrf_results,
        "duration_ms": trace.rrf_duration_ms,
    }
    with open(query_dir / "stage4_rrf.json", "w") as f:
        json.dump(rrf_data, f, indent=2)

    # Stage 5: Reranking
    if trace.rerank_prompt or trace.rerank_output:
        stage5 = StageLog(
            stage_name="stage5_rerank",
            user_prompt=trace.rerank_prompt,
            model_output=trace.rerank_output,
            thought_signature=trace.rerank_thought,
            parsed_output={"scores": trace.rerank_scores} if trace.rerank_scores else None,
            duration_ms=trace.rerank_duration_ms,
        )
        pipeline_logger.save_stage(query_dir, "stage5_rerank", stage5)

    # Stage 6: Context Assembly
    context_data = {
        "final_chunk_count": len(trace.final_chunks),
        "final_chunks": trace.final_chunks,
        "assembled_context": trace.final_context,
        "duration_ms": trace.context_duration_ms,
    }
    with open(query_dir / "stage6_context.json", "w") as f:
        json.dump(context_data, f, indent=2)

    # Evaluation metrics
    eval_data = {
        "query_id": eval_result.query_id,
        "precision_at_k": eval_result.precision_at_k,
        "recall_at_k": eval_result.recall_at_k,
        "matched_snippets": eval_result.matched_snippets,
        "total_gt_snippets": eval_result.total_gt_snippets,
        "char_precision": eval_result.char_precision,
        "char_recall": eval_result.char_recall,
        "char_f1": eval_result.char_f1,
        "total_duration_ms": trace.total_duration_ms,
    }
    pipeline_logger.save_evaluation(query_dir, eval_data)


async def run_evaluation(
    retriever_type: str = "enterprise",
    enable_hyde: bool = True,
    enable_reranking: bool = False,  # Disabled: rerankers demote good RRF results
    top_k: int = 10,
    limit: Optional[int] = None,
    log_full: bool = False,
) -> EvaluationReport:
    """Run full evaluation against LegalBench-RAG.

    Args:
        retriever_type: "enterprise" or "basic"
        enable_hyde: Enable HyDE for enterprise retriever
        enable_reranking: Enable reranking for enterprise retriever
        top_k: Number of results to retrieve
        limit: Limit number of queries (for testing)
        log_full: If True, save detailed per-query logs

    Returns:
        EvaluationReport with aggregate metrics
    """
    log("=" * 60)
    log(f"LegalBench-RAG Evaluation")
    log(f"Retriever: {retriever_type}")
    log(f"HyDE: {enable_hyde}, Reranking: {enable_reranking}")
    log("=" * 60)

    # Load data
    file_mapping = load_file_mapping()
    queries = load_benchmark_queries()

    if not queries:
        log("No benchmark queries found!")
        raise RuntimeError("No queries to evaluate")

    if limit:
        queries = queries[:limit]
        log(f"Limited to {limit} queries")

    log(f"Loaded {len(queries)} queries")

    # Initialize retrievers
    gemini = GeminiClient()

    enterprise_retriever = None
    basic_retriever = None
    agentic_rag = None

    if retriever_type == "enterprise":
        enterprise_retriever = EnterpriseRetriever(
            gemini_client=gemini,
            enable_hyde=enable_hyde,
            enable_reranking=enable_reranking,
            reranker_type="vertex_ai",
        )
    elif retriever_type == "agentic":
        agentic_rag = AgenticRAG(
            gemini_client=gemini,
            enterprise_retriever=EnterpriseRetriever(
                gemini_client=gemini,
                enable_hyde=enable_hyde,
                enable_reranking=enable_reranking,
                reranker_type="vertex_ai",
            ),
            max_iterations=5,
            search_top_k=top_k,
        )
    else:
        basic_retriever = DocumentRetriever(top_k=top_k)

    # Initialize pipeline logger if needed
    pipeline_logger = None
    if log_full:
        pipeline_logger = PipelineLogger(RESULTS_DIR)
        log(f"Full logging enabled. Output: {pipeline_logger.run_path}")

        # Save run config
        run_config = {
            "retriever_type": retriever_type,
            "enable_hyde": enable_hyde,
            "enable_reranking": enable_reranking,
            "top_k": top_k,
            "query_limit": limit,
            "total_queries": len(queries),
            "settings": {
                "rrf_k": settings.RRF_K,
                "semantic_k": settings.SEMANTIC_K,
                "keyword_k": settings.KEYWORD_K,
                "rerank_candidates": settings.RERANK_CANDIDATES,
                "final_top_k": settings.FINAL_TOP_K,
                "embedding_model": settings.EMBEDDING_MODEL,
                "gemini_model": settings.GEMINI_MODEL,
            },
        }
        pipeline_logger.save_run_config(run_config)

    # Run evaluation
    results: List[QueryEvalResult] = []
    agentic_traces: List[AgenticQueryTrace] = []  # Track agentic traces for summary
    total_corpus_chars = sum(f.stat().st_size for f in CORPUS_DIR.rglob("*") if f.is_file())

    start_time = time.time()

    async with async_session_factory() as db:
        case_id = await get_benchmark_case_id(db)
        if not case_id:
            log("Benchmark case not found. Please run loader first.")
            raise RuntimeError("Benchmark case not found")

        log(f"\nRunning {len(queries)} queries...")

        for i, query_data in enumerate(queries, 1):
            query_id = query_data.get("query_id", f"q_{i}")
            query = query_data.get("query", query_data.get("question", ""))
            dataset = query_data.get("dataset", query_data.get("source_file", ""))

            if not query:
                continue

            # Progress
            if i % 10 == 0 or i == 1:
                elapsed = time.time() - start_time
                rate = i / elapsed if elapsed > 0 else 0
                eta = (len(queries) - i) / rate if rate > 0 else 0
                log(f"  [{i}/{len(queries)}] {rate:.1f} q/s, ETA: {eta:.0f}s")

            # Parse ground truth
            ground_truth = parse_ground_truth(query_data, file_mapping)

            # Get expected answer from ground truth for correctness checking
            expected_answer = ""
            if ground_truth:
                expected_answer = " ".join(gt.text for gt in ground_truth if gt.text)

            # Run query based on retriever type
            if retriever_type == "agentic" and agentic_rag:
                # Use AgenticRAG
                retrieved, agentic_trace = await run_agentic_query(
                    query=query,
                    query_id=query_id,
                    dataset=dataset,
                    case_id=case_id,
                    db=db,
                    agentic_rag=agentic_rag,
                    expected_answer=expected_answer,
                    gemini_client=gemini,
                )

                # Calculate metrics
                eval_result = calculate_query_metrics(
                    query_id=query_id,
                    query=query,
                    dataset=dataset,
                    retrieved=retrieved,
                    ground_truth=ground_truth,
                )
                results.append(eval_result)

                # Save agentic trace if logging enabled
                if pipeline_logger:
                    save_agentic_trace(
                        pipeline_logger=pipeline_logger,
                        query_id=query_id,
                        query_text=query,
                        dataset=dataset,
                        ground_truth=ground_truth,
                        trace=agentic_trace,
                        eval_result=eval_result,
                    )

                # Track agentic trace for summary
                agentic_traces.append(agentic_trace)

                # Print answer correctness status
                if agentic_trace.answer_correct is not None:
                    status = "✓" if agentic_trace.answer_correct else "✗"
                    log(f"    {status} Answer {'correct' if agentic_trace.answer_correct else 'incorrect'}: {agentic_trace.answer_match_reason[:60]}...")

            else:
                # Use enterprise or basic retriever
                retrieved, trace = await run_single_query(
                    query=query,
                    case_id=case_id,
                    db=db,
                    retriever_type=retriever_type,
                    enterprise_retriever=enterprise_retriever,
                    basic_retriever=basic_retriever,
                    top_k=top_k,
                    with_trace=log_full and retriever_type == "enterprise",
                )

                # Calculate metrics
                eval_result = calculate_query_metrics(
                    query_id=query_id,
                    query=query,
                    dataset=dataset,
                    retrieved=retrieved,
                    ground_truth=ground_truth,
                )
                results.append(eval_result)

                # Save trace if logging enabled
                if pipeline_logger and trace:
                    save_trace_to_folder(
                        pipeline_logger=pipeline_logger,
                        query_id=query_id,
                        query_text=query,
                        dataset=dataset,
                        ground_truth=ground_truth,
                        trace=trace,
                        eval_result=eval_result,
                    )

    total_time = time.time() - start_time

    # Aggregate results
    report = aggregate_results(
        results=results,
        retriever_type=retriever_type,
        total_corpus_chars=total_corpus_chars,
        total_time_seconds=total_time,
    )

    # Print summary
    log("\n" + "=" * 60)
    log("Evaluation Results")
    log("=" * 60)
    log(f"Retriever:      {retriever_type}")
    log(f"Queries:        {report.total_queries}")
    log(f"Time:           {total_time:.1f}s ({report.avg_query_time_ms:.0f}ms/query)")
    log("")
    log("Precision:")
    log(f"  @10: {report.avg_precision_at_10:.2%}")
    log(f"  @20: {report.avg_precision_at_20:.2%}")
    log("")
    log("Recall:")
    log(f"  @10: {report.avg_recall_at_10:.2%}")
    log(f"  @20: {report.avg_recall_at_20:.2%}")
    log("")

    if report.dataset_metrics:
        log("By Dataset:")
        for dataset, metrics in report.dataset_metrics.items():
            log(f"  {dataset}: P@10={metrics['precision_at_10']:.2%}, R@10={metrics['recall_at_10']:.2%}")

    log("=" * 60)

    # Target comparison (per LegalBench-RAG spec, uses R@10)
    target = 0.696  # 69.6% from their docs
    if report.avg_recall_at_10 >= target:
        log(f"BEAT TARGET! {report.avg_recall_at_10:.1%} >= {target:.1%}")
    else:
        log(f"Below target: {report.avg_recall_at_10:.1%} < {target:.1%}")

    # Agentic-specific summary
    agentic_summary = {}
    if retriever_type == "agentic" and agentic_traces:
        correct_count = sum(1 for t in agentic_traces if t.answer_correct is True)
        incorrect_count = sum(1 for t in agentic_traces if t.answer_correct is False)
        unknown_count = sum(1 for t in agentic_traces if t.answer_correct is None)
        total = len(agentic_traces)

        avg_iterations = sum(t.total_iterations for t in agentic_traces) / total if total else 0
        avg_confidence = sum(t.final_confidence for t in agentic_traces) / total if total else 0
        avg_chunks = sum(len(t.all_chunks_retrieved) for t in agentic_traces) / total if total else 0

        log("")
        log("Agentic RAG Metrics:")
        log(f"  Answer Accuracy: {correct_count}/{total} ({correct_count/total:.1%})")
        log(f"  Avg Iterations:  {avg_iterations:.1f}")
        log(f"  Avg Confidence:  {avg_confidence:.2f}")
        log(f"  Avg Chunks:      {avg_chunks:.1f}")

        agentic_summary = {
            "answer_correct": correct_count,
            "answer_incorrect": incorrect_count,
            "answer_unknown": unknown_count,
            "answer_accuracy": correct_count / total if total else 0,
            "avg_iterations": avg_iterations,
            "avg_confidence": avg_confidence,
            "avg_chunks": avg_chunks,
        }

    # Save summary if logging enabled
    if pipeline_logger:
        summary = {
            "retriever_type": retriever_type,
            "total_queries": report.total_queries,
            "total_time_seconds": total_time,
            "avg_query_time_ms": report.avg_query_time_ms,
            "precision": {
                "@10": report.avg_precision_at_10,
                "@20": report.avg_precision_at_20,
            },
            "recall": {
                "@10": report.avg_recall_at_10,
                "@20": report.avg_recall_at_20,
            },
            "dataset_metrics": report.dataset_metrics,
            "target": target,
            "beat_target": report.avg_recall_at_10 >= target,
        }
        if agentic_summary:
            summary["agentic"] = agentic_summary
        pipeline_logger.save_summary(summary)
        log(f"Full logs saved to: {pipeline_logger.run_path}")

    return report


async def compare_all_retrievers(
    top_k: int = 10,
    limit: Optional[int] = None,
) -> Dict[str, EvaluationReport]:
    """Compare all retriever configurations."""
    log("=" * 60)
    log("Comparing All Retriever Configurations")
    log("=" * 60)

    configs = [
        ("basic", {"retriever_type": "basic"}),
        ("enterprise", {"retriever_type": "enterprise", "enable_hyde": True, "enable_reranking": True}),
        ("enterprise_no_hyde", {"retriever_type": "enterprise", "enable_hyde": False, "enable_reranking": True}),
        ("enterprise_no_rerank", {"retriever_type": "enterprise", "enable_hyde": True, "enable_reranking": False}),
        ("enterprise_minimal", {"retriever_type": "enterprise", "enable_hyde": False, "enable_reranking": False}),
    ]

    reports = {}

    for name, config in configs:
        log(f"\n>>> Running: {name}")
        report = await run_evaluation(top_k=top_k, limit=limit, **config)
        reports[name] = report

        # Save intermediate results
        RESULTS_DIR.mkdir(exist_ok=True)
        generate_report(report, RESULTS_DIR / f"report_{name}.json")

    # Print comparison
    log("\n" + "=" * 60)
    log("Comparison Summary")
    log("=" * 60)
    log(f"{'Config':<25} {'P@10':>8} {'R@10':>8} {'Time':>10}")
    log("-" * 55)

    for name, report in reports.items():
        log(
            f"{name:<25} {report.avg_precision_at_10:>7.1%} {report.avg_recall_at_10:>7.1%} "
            f"{report.avg_query_time_ms:>8.0f}ms"
        )

    log("-" * 55)

    # Find best
    best_name = max(reports.keys(), key=lambda k: reports[k].avg_recall_at_10)
    log(f"Best: {best_name} with R@10={reports[best_name].avg_recall_at_10:.1%}")

    return reports


def main() -> int:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Run LegalBench-RAG evaluation")
    parser.add_argument(
        "--retriever",
        choices=["basic", "enterprise", "agentic"],
        default="enterprise",
        help="Retriever type to use (agentic = THINK-SEARCH-VALIDATE loop)",
    )
    parser.add_argument(
        "--no-hyde",
        action="store_true",
        help="Disable HyDE for enterprise retriever",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Disable reranking for enterprise retriever",
    )
    parser.add_argument(
        "--compare-all",
        action="store_true",
        help="Compare all retriever configurations",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Number of results to retrieve",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries (for testing)",
    )
    parser.add_argument(
        "--log-full",
        action="store_true",
        help="Enable detailed per-query logging with full pipeline traces",
    )
    args = parser.parse_args()

    RESULTS_DIR.mkdir(exist_ok=True)

    try:
        if args.compare_all:
            reports = asyncio.run(compare_all_retrievers(
                top_k=args.top_k,
                limit=args.limit,
            ))
            # Save comparison report
            comparison_file = RESULTS_DIR / "comparison.json"
            comparison_data = {
                name: {
                    "precision_at_10": r.avg_precision_at_10,
                    "recall_at_10": r.avg_recall_at_10,
                    "avg_query_time_ms": r.avg_query_time_ms,
                }
                for name, r in reports.items()
            }
            comparison_file.write_text(json.dumps(comparison_data, indent=2))
            log(f"\nComparison saved to {comparison_file}")
        else:
            report = asyncio.run(run_evaluation(
                retriever_type=args.retriever,
                enable_hyde=not args.no_hyde,
                enable_reranking=not args.no_rerank,
                top_k=args.top_k,
                limit=args.limit,
                log_full=args.log_full,
            ))
            # Save report
            report_file = RESULTS_DIR / f"report_{args.retriever}.json"
            generate_report(report, report_file)
            log(f"\nReport saved to {report_file}")

        return 0

    except Exception as e:
        log(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
