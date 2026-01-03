#!/usr/bin/env python3
"""
Benchmark Evaluation via HTTP API.

Tests the actual /api/chat/message endpoint and evaluates:
1. Source correctness (did we retrieve the right chunks?)
2. Answer correctness (did we get the right answer?)

Usage:
    python -m benchmarks.legalbench_rag.evaluate_api --dataset maud --first 50
    python -m benchmarks.legalbench_rag.evaluate_api --dataset cuad --first 10
    python -m benchmarks.legalbench_rag.evaluate_api  # Run all
"""

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import UUID

import httpx

# Add parent to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from app.services.llm.gemini import GeminiClient

# Directories
DATA_DIR = Path(__file__).parent / "data"
BENCHMARK_DIR = DATA_DIR / "benchmarks"
RESULTS_DIR = Path(__file__).parent / "results"

# Default benchmark case
DEFAULT_CASE_ID = "9c5fd1ec-e73c-4d7d-9e6d-97911471be5e"


@dataclass
class GroundTruth:
    """Ground truth snippet from benchmark."""
    file_path: str
    start_char: int
    end_char: int
    text: str


@dataclass
class RetrievedChunk:
    """Chunk retrieved from the API with position info."""
    source: str
    content: str
    start_char: Optional[int] = None
    end_char: Optional[int] = None


@dataclass
class QueryResult:
    """Result of a single query evaluation."""
    query_id: str
    query: str
    dataset: str

    # Ground truth
    ground_truth: List[Dict[str, Any]]

    # API Response
    api_response: Dict[str, Any]
    response_type: str  # "response", "error", "clarification"
    answer: str
    confidence: float
    sources: List[str]
    iterations: int
    processing_time_ms: int

    # Evaluation
    source_file_match: bool  # Did we find the right file?
    source_files_retrieved: List[str]
    answer_correct: Optional[bool]
    answer_reasoning: str

    # Chunk-level evaluation
    chunk_overlap_pct: float = 0.0  # Percentage of ground truth characters covered
    chunk_overlaps: List[Dict[str, Any]] = None  # Detailed overlap info
    retrieved_chunks: List[Dict[str, Any]] = None  # Chunks with positions

    # Detailed trace (from agentic RAG)
    hypothesis: Optional[Dict[str, Any]] = None  # Search plan steps
    reasoning_steps: List[Dict[str, Any]] = None  # THINK/VALIDATE at each iteration
    evidence: List[Dict[str, Any]] = None  # All retrieved evidence chunks

    # Token usage and cost
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0  # Estimated cost in USD

    # Errors
    error: Optional[str] = None


def log(msg: str) -> None:
    """Print timestamped log message."""
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}")


# Gemini 2.5 Flash pricing (per million tokens)
# See: https://ai.google.dev/pricing
GEMINI_PRICING = {
    "prompt": 0.15 / 1_000_000,      # $0.15 per 1M input tokens
    "completion": 0.60 / 1_000_000,  # $0.60 per 1M output tokens
    "thinking": 3.50 / 1_000_000,    # $3.50 per 1M thinking tokens (approximation)
}


def calculate_cost(prompt_tokens: int, completion_tokens: int, thinking_tokens: int) -> float:
    """Calculate estimated cost in USD based on Gemini 2.5 Flash pricing."""
    cost = (
        prompt_tokens * GEMINI_PRICING["prompt"] +
        completion_tokens * GEMINI_PRICING["completion"] +
        thinking_tokens * GEMINI_PRICING["thinking"]
    )
    return cost


def load_benchmark_queries(dataset_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load benchmark queries, optionally filtered by dataset."""
    queries = []

    if not BENCHMARK_DIR.exists():
        log(f"Benchmark directory not found: {BENCHMARK_DIR}")
        return queries

    for f in BENCHMARK_DIR.glob("*.json"):
        dataset_name = f.stem  # maud, cuad, etc.

        # Filter by dataset if specified
        if dataset_filter and dataset_name != dataset_filter.lower():
            continue

        try:
            data = json.loads(f.read_text())

            # LegalBench-RAG format: {"tests": [...]}
            if isinstance(data, dict) and "tests" in data:
                for i, item in enumerate(data["tests"]):
                    item["dataset"] = dataset_name
                    item["query_id"] = f"{dataset_name}_{i}"
                    queries.append(item)

        except Exception as e:
            log(f"Error loading {f}: {e}")

    return queries


def parse_ground_truth(query_data: Dict[str, Any]) -> List[GroundTruth]:
    """Parse ground truth snippets from query data."""
    snippets = []

    for gt in query_data.get("snippets", []):
        if isinstance(gt, dict):
            file_path = gt.get("file_path", "")
            span = gt.get("span", [0, 0])
            start_char = span[0] if len(span) >= 1 else 0
            end_char = span[1] if len(span) >= 2 else 0
            text = gt.get("answer", "")

            snippets.append(GroundTruth(
                file_path=file_path,
                start_char=start_char,
                end_char=end_char,
                text=text,
            ))

    return snippets


def check_source_match(
    retrieved_sources: List[str],
    ground_truth: List[GroundTruth],
) -> bool:
    """Check if any retrieved source matches ground truth file."""
    gt_files = set()
    for gt in ground_truth:
        # Extract filename from path
        filename = gt.file_path.split("/")[-1].lower()
        gt_files.add(filename)

    for source in retrieved_sources:
        source_filename = source.split("/")[-1].lower()
        if source_filename in gt_files:
            return True
        # Also check partial matches
        for gt_file in gt_files:
            if gt_file in source_filename or source_filename in gt_file:
                return True

    return False


def files_match(file1: str, file2: str) -> bool:
    """Check if two file paths refer to the same file."""
    name1 = file1.split("/")[-1].lower()
    name2 = file2.split("/")[-1].lower()
    return name1 in name2 or name2 in name1


def calculate_span_overlap(
    gt_start: int,
    gt_end: int,
    chunk_start: Optional[int],
    chunk_end: Optional[int],
) -> int:
    """Calculate character overlap between ground truth span and retrieved chunk.

    Returns the number of overlapping characters.
    """
    if chunk_start is None or chunk_end is None:
        return 0

    overlap_start = max(gt_start, chunk_start)
    overlap_end = min(gt_end, chunk_end)

    if overlap_end > overlap_start:
        return overlap_end - overlap_start
    return 0


def calculate_chunk_overlap(
    ground_truth: List[GroundTruth],
    retrieved_chunks: List[RetrievedChunk],
) -> tuple[float, List[Dict[str, Any]]]:
    """Calculate how much of ground truth is covered by retrieved chunks.

    Returns:
        - overlap_pct: Percentage of ground truth characters covered (0-1)
        - overlaps: Detailed info about each overlap
    """
    if not ground_truth or not retrieved_chunks:
        return 0.0, []

    overlaps = []
    total_gt_chars = 0
    total_overlap_chars = 0

    for gt in ground_truth:
        gt_length = gt.end_char - gt.start_char
        total_gt_chars += gt_length

        # Find overlapping chunks for this ground truth
        gt_covered = set()  # Track which characters are covered

        for chunk in retrieved_chunks:
            # Check if files match
            if not files_match(gt.file_path, chunk.source):
                continue

            overlap = calculate_span_overlap(
                gt.start_char, gt.end_char,
                chunk.start_char, chunk.end_char
            )

            if overlap > 0:
                # Track covered character positions
                overlap_start = max(gt.start_char, chunk.start_char or 0)
                overlap_end = min(gt.end_char, chunk.end_char or 0)
                for pos in range(overlap_start, overlap_end):
                    gt_covered.add(pos)

                overlaps.append({
                    "ground_truth_file": gt.file_path,
                    "ground_truth_span": [gt.start_char, gt.end_char],
                    "chunk_source": chunk.source,
                    "chunk_span": [chunk.start_char, chunk.end_char],
                    "overlap_chars": overlap,
                    "overlap_pct": overlap / gt_length if gt_length > 0 else 0,
                })

        total_overlap_chars += len(gt_covered)

    overall_pct = total_overlap_chars / total_gt_chars if total_gt_chars > 0 else 0.0
    return overall_pct, overlaps


def extract_retrieved_chunks(api_response: Dict[str, Any]) -> List[RetrievedChunk]:
    """Extract chunks with position info from API response."""
    chunks = []

    # Check hypothesis_trace for validated_evidence
    trace = api_response.get("hypothesis_trace", [])
    for step in trace:
        validated_evidence = step.get("validated_evidence", [])
        for ev in validated_evidence:
            chunks.append(RetrievedChunk(
                source=ev.get("source", ""),
                content=ev.get("content", "")[:200],
                start_char=ev.get("start_char"),
                end_char=ev.get("end_char"),
            ))

    # Also check final sources
    sources = api_response.get("sources", [])
    for s in sources:
        if isinstance(s, dict):
            # Check if we already have this chunk
            source_name = s.get("title", s.get("source", ""))
            start = s.get("start_char")
            end = s.get("end_char")

            # Only add if we have position info and not duplicate
            if start is not None and end is not None:
                already_have = any(
                    c.source == source_name and c.start_char == start and c.end_char == end
                    for c in chunks
                )
                if not already_have:
                    chunks.append(RetrievedChunk(
                        source=source_name,
                        content=s.get("content", "")[:200] if s.get("content") else "",
                        start_char=start,
                        end_char=end,
                    ))

    return chunks


async def check_answer_correctness(
    query: str,
    expected_answer: str,
    actual_answer: str,
    gemini: GeminiClient,
) -> tuple[Optional[bool], str]:
    """Use LLM to check if actual answer is correct given expected."""
    if not expected_answer or not actual_answer:
        return None, "Missing expected or actual answer"

    prompt = f"""You are evaluating if an AI-generated answer correctly answers a legal question.

QUESTION: {query}

EXPECTED ANSWER (ground truth from legal document):
{expected_answer[:3000]}

ACTUAL ANSWER (AI-generated):
{actual_answer[:3000]}

Determine if the ACTUAL ANSWER correctly captures the key information from the EXPECTED ANSWER.
The actual answer doesn't need to be word-for-word identical, but it must:
1. Provide the same substantive legal conclusion or information
2. Not contradict the expected answer
3. Address the core question being asked

Respond with JSON:
{{"is_correct": true/false, "reasoning": "Brief explanation (1-2 sentences)"}}
"""

    try:
        response = await gemini.analyze(
            content=prompt,
            instructions="Evaluate answer correctness. Return JSON only."
        )

        # Parse JSON from response
        import re
        json_match = re.search(r'\{[^{}]*"is_correct"[^{}]*\}', response, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
            return result.get("is_correct"), result.get("reasoning", "")

        return None, f"Could not parse: {response[:100]}"

    except Exception as e:
        return None, f"Error: {e}"


async def call_chat_api(
    query: str,
    case_id: str,
    api_url: str,
    timeout: float = 300.0,
) -> Dict[str, Any]:
    """Call the chat API endpoint."""
    url = f"{api_url}/api/chat/message"
    payload = {
        "message": query,
        "case_id": case_id,
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(url, json=payload)
        response.raise_for_status()
        return response.json()


async def evaluate_query(
    query_data: Dict[str, Any],
    case_id: str,
    api_url: str,
    gemini: GeminiClient,
    check_answers: bool = True,
) -> QueryResult:
    """Evaluate a single query."""
    query_id = query_data.get("query_id", "unknown")
    query = query_data.get("query", "")
    dataset = query_data.get("dataset", "")

    # Parse ground truth
    ground_truth = parse_ground_truth(query_data)
    expected_answer = " ".join(gt.text for gt in ground_truth if gt.text)

    # Initialize result
    result = QueryResult(
        query_id=query_id,
        query=query,
        dataset=dataset,
        ground_truth=[asdict(gt) for gt in ground_truth],
        api_response={},
        response_type="error",
        answer="",
        confidence=0.0,
        sources=[],
        iterations=0,
        processing_time_ms=0,
        source_file_match=False,
        source_files_retrieved=[],
        answer_correct=None,
        answer_reasoning="",
    )

    # Call API
    try:
        start_time = time.time()
        response = await call_chat_api(query, case_id, api_url)
        elapsed_ms = int((time.time() - start_time) * 1000)

        result.api_response = response
        result.response_type = response.get("type", "unknown")
        result.answer = response.get("answer", response.get("content", ""))
        result.confidence = response.get("confidence", 0.0)
        result.iterations = response.get("iterations", 0)
        result.processing_time_ms = response.get("processing_time_ms", elapsed_ms)

        # Extract sources
        sources = response.get("sources", [])
        if sources:
            result.sources = [s.get("title", s) if isinstance(s, dict) else s for s in sources]
            result.source_files_retrieved = result.sources

        # Extract token usage
        token_usage = response.get("token_usage", {})
        result.prompt_tokens = token_usage.get("prompt_tokens", 0)
        result.completion_tokens = token_usage.get("completion_tokens", 0)
        result.thinking_tokens = token_usage.get("thinking_tokens", 0)
        result.total_tokens = token_usage.get("total_tokens", 0)
        result.cost_usd = calculate_cost(
            result.prompt_tokens, result.completion_tokens, result.thinking_tokens
        )

        # Extract detailed trace
        result.hypothesis = response.get("hypothesis")
        result.reasoning_steps = response.get("reasoning_steps", [])
        result.evidence = response.get("evidence", [])

        # Check source match
        result.source_file_match = check_source_match(result.sources, ground_truth)

        # Calculate chunk-level overlap
        retrieved_chunks = extract_retrieved_chunks(response)
        result.retrieved_chunks = [asdict(c) for c in retrieved_chunks]
        overlap_pct, overlaps = calculate_chunk_overlap(ground_truth, retrieved_chunks)
        result.chunk_overlap_pct = overlap_pct
        result.chunk_overlaps = overlaps

        # Check answer correctness
        if check_answers and result.answer and expected_answer:
            is_correct, reasoning = await check_answer_correctness(
                query=query,
                expected_answer=expected_answer,
                actual_answer=result.answer,
                gemini=gemini,
            )
            result.answer_correct = is_correct
            result.answer_reasoning = reasoning

    except Exception as e:
        result.error = str(e)
        log(f"  ERROR: {e}")

    return result


def save_query_result(
    result: QueryResult,
    run_dir: Path,
    query_num: int,
) -> None:
    """Save query result to files."""
    # Create query folder
    folder_name = f"{query_num:04d}_{result.query_id}"
    query_dir = run_dir / "queries" / folder_name
    query_dir.mkdir(parents=True, exist_ok=True)

    # Save input (query + ground truth)
    input_data = {
        "query_id": result.query_id,
        "query": result.query,
        "dataset": result.dataset,
        "ground_truth": result.ground_truth,
    }
    (query_dir / "input.json").write_text(json.dumps(input_data, indent=2))

    # Save full API response
    (query_dir / "response.json").write_text(
        json.dumps(result.api_response, indent=2, default=str)
    )

    # Save evaluation
    eval_data = {
        "query_id": result.query_id,
        "response_type": result.response_type,
        "answer_preview": result.answer[:500] if result.answer else "",
        "confidence": result.confidence,
        "iterations": result.iterations,
        "processing_time_ms": result.processing_time_ms,
        "sources": result.sources,
        "source_file_match": result.source_file_match,
        "chunk_overlap_pct": result.chunk_overlap_pct,
        "chunk_overlaps": result.chunk_overlaps,
        "retrieved_chunks": result.retrieved_chunks,
        "answer_correct": result.answer_correct,
        "answer_reasoning": result.answer_reasoning,
        "token_usage": {
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "thinking_tokens": result.thinking_tokens,
            "total_tokens": result.total_tokens,
            "cost_usd": result.cost_usd,
        },
        "error": result.error,
    }
    (query_dir / "evaluation.json").write_text(json.dumps(eval_data, indent=2))

    # Save detailed trace (separate file to keep evaluation.json small)
    if result.hypothesis or result.reasoning_steps or result.evidence:
        trace_data = {
            "query_id": result.query_id,
            "hypothesis": result.hypothesis,
            "reasoning_steps": result.reasoning_steps,
            "evidence": result.evidence,
        }
        (query_dir / "trace.json").write_text(json.dumps(trace_data, indent=2, default=str))


def print_summary(results: List[QueryResult], total_time: float) -> Dict[str, Any]:
    """Print and return summary statistics."""
    total = len(results)
    if total == 0:
        log("No results to summarize")
        return {}

    # Count metrics
    source_matches = sum(1 for r in results if r.source_file_match)
    answer_correct = sum(1 for r in results if r.answer_correct is True)
    answer_incorrect = sum(1 for r in results if r.answer_correct is False)
    answer_unknown = sum(1 for r in results if r.answer_correct is None)
    errors = sum(1 for r in results if r.error)

    avg_confidence = sum(r.confidence for r in results) / total
    avg_iterations = sum(r.iterations for r in results) / total
    avg_time_ms = sum(r.processing_time_ms for r in results) / total

    # Chunk overlap metrics
    avg_chunk_overlap = sum(r.chunk_overlap_pct for r in results) / total
    chunk_overlap_nonzero = sum(1 for r in results if r.chunk_overlap_pct > 0)

    # Token usage metrics
    total_prompt_tokens = sum(r.prompt_tokens for r in results)
    total_completion_tokens = sum(r.completion_tokens for r in results)
    total_thinking_tokens = sum(r.thinking_tokens for r in results)
    total_all_tokens = sum(r.total_tokens for r in results)
    total_cost_usd = sum(r.cost_usd for r in results)
    avg_cost_per_query = total_cost_usd / total

    # Per-dataset breakdown
    datasets = set(r.dataset for r in results)
    dataset_stats = {}
    for ds in datasets:
        ds_results = [r for r in results if r.dataset == ds]
        ds_total = len(ds_results)
        ds_source = sum(1 for r in ds_results if r.source_file_match)
        ds_correct = sum(1 for r in ds_results if r.answer_correct is True)
        ds_chunk_overlap = sum(r.chunk_overlap_pct for r in ds_results) / ds_total if ds_total else 0
        dataset_stats[ds] = {
            "total": ds_total,
            "source_match": ds_source,
            "source_match_pct": ds_source / ds_total if ds_total else 0,
            "answer_correct": ds_correct,
            "answer_correct_pct": ds_correct / ds_total if ds_total else 0,
            "avg_chunk_overlap_pct": ds_chunk_overlap,
        }

    # Print summary
    log("")
    log("=" * 60)
    log("EVALUATION SUMMARY")
    log("=" * 60)
    log(f"Total queries:      {total}")
    log(f"Total time:         {total_time:.1f}s ({total_time/total:.1f}s/query)")
    log(f"Errors:             {errors}")
    log("")
    log("SOURCE CORRECTNESS:")
    log(f"  File match:       {source_matches}/{total} ({source_matches/total:.1%})")
    log(f"  Chunk overlap:    {chunk_overlap_nonzero}/{total} queries with overlap")
    log(f"  Avg overlap:      {avg_chunk_overlap:.1%} of ground truth covered")
    log("")
    log("ANSWER CORRECTNESS:")
    log(f"  Correct:          {answer_correct}/{total} ({answer_correct/total:.1%})")
    log(f"  Incorrect:        {answer_incorrect}/{total} ({answer_incorrect/total:.1%})")
    log(f"  Unknown:          {answer_unknown}/{total}")
    log("")
    log("AVERAGES:")
    log(f"  Confidence:       {avg_confidence:.2f}")
    log(f"  Iterations:       {avg_iterations:.1f}")
    log(f"  Processing time:  {avg_time_ms:.0f}ms")
    log("")
    log("TOKEN USAGE & COST:")
    log(f"  Prompt tokens:    {total_prompt_tokens:,}")
    log(f"  Completion:       {total_completion_tokens:,}")
    log(f"  Thinking:         {total_thinking_tokens:,}")
    log(f"  Total tokens:     {total_all_tokens:,}")
    log(f"  Total cost:       ${total_cost_usd:.4f}")
    log(f"  Avg cost/query:   ${avg_cost_per_query:.4f}")
    log("")

    if len(datasets) > 1:
        log("BY DATASET:")
        for ds, stats in dataset_stats.items():
            log(f"  {ds}: source={stats['source_match_pct']:.1%}, answer={stats['answer_correct_pct']:.1%} (n={stats['total']})")

    log("=" * 60)

    return {
        "total_queries": total,
        "total_time_seconds": total_time,
        "errors": errors,
        "source_match": source_matches,
        "source_match_pct": source_matches / total,
        "chunk_overlap_queries": chunk_overlap_nonzero,
        "avg_chunk_overlap_pct": avg_chunk_overlap,
        "answer_correct": answer_correct,
        "answer_correct_pct": answer_correct / total,
        "answer_incorrect": answer_incorrect,
        "answer_unknown": answer_unknown,
        "avg_confidence": avg_confidence,
        "avg_iterations": avg_iterations,
        "avg_processing_time_ms": avg_time_ms,
        "token_usage": {
            "total_prompt_tokens": total_prompt_tokens,
            "total_completion_tokens": total_completion_tokens,
            "total_thinking_tokens": total_thinking_tokens,
            "total_tokens": total_all_tokens,
            "total_cost_usd": total_cost_usd,
            "avg_cost_per_query": avg_cost_per_query,
        },
        "by_dataset": dataset_stats,
    }


async def run_evaluation(
    dataset: Optional[str] = None,
    first: Optional[int] = None,
    case_id: str = DEFAULT_CASE_ID,
    api_url: str = "http://127.0.0.1:8000",
    check_answers: bool = True,
) -> None:
    """Run the full evaluation."""
    log("=" * 60)
    log("BENCHMARK EVALUATION (HTTP API)")
    log("=" * 60)
    log(f"Dataset filter: {dataset or 'all'}")
    log(f"First N:        {first or 'all'}")
    log(f"Case ID:        {case_id}")
    log(f"API URL:        {api_url}")
    log("=" * 60)

    # Load queries
    queries = load_benchmark_queries(dataset)
    if not queries:
        log("No queries found!")
        return

    if first:
        queries = queries[:first]

    log(f"Loaded {len(queries)} queries")

    # Create run directory
    run_name = f"API_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
    run_dir = RESULTS_DIR / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Save run config
    config = {
        "run_name": run_name,
        "dataset_filter": dataset,
        "first_n": first,
        "case_id": case_id,
        "api_url": api_url,
        "total_queries": len(queries),
        "started_at": datetime.now().isoformat(),
    }
    (run_dir / "run_config.json").write_text(json.dumps(config, indent=2))

    # Initialize Gemini for answer checking
    gemini = GeminiClient() if check_answers else None

    # Run evaluations
    results: List[QueryResult] = []
    start_time = time.time()

    for i, query_data in enumerate(queries, 1):
        query_id = query_data.get("query_id", f"q_{i}")
        query_preview = query_data.get("query", "")[:80]

        log(f"[{i}/{len(queries)}] {query_id}: {query_preview}...")

        result = await evaluate_query(
            query_data=query_data,
            case_id=case_id,
            api_url=api_url,
            gemini=gemini,
            check_answers=check_answers,
        )
        results.append(result)

        # Save result
        save_query_result(result, run_dir, i)

        # Print status
        status = "OK" if not result.error else "ERR"
        source = "SRC" if result.source_file_match else "---"
        chunk = f"CHK={result.chunk_overlap_pct:.0%}" if result.chunk_overlap_pct > 0 else "CHK=---"
        answer = "ANS" if result.answer_correct else ("WRONG" if result.answer_correct is False else "???")
        cost_str = f"${result.cost_usd:.4f}" if result.cost_usd > 0 else "$?.????"
        log(f"       -> {status} | {source} | {chunk} | {answer} | conf={result.confidence:.2f} | {result.processing_time_ms}ms | {cost_str}")

    total_time = time.time() - start_time

    # Print and save summary
    summary = print_summary(results, total_time)
    summary["run_name"] = run_name
    summary["completed_at"] = datetime.now().isoformat()
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    log(f"\nResults saved to: {run_dir}")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Evaluate RAG via HTTP API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m benchmarks.legalbench_rag.evaluate_api --dataset maud --first 5
  python -m benchmarks.legalbench_rag.evaluate_api --dataset cuad --first 10
  python -m benchmarks.legalbench_rag.evaluate_api  # Run all queries
        """
    )
    parser.add_argument(
        "--dataset",
        choices=["maud", "cuad", "contractnli", "privacy_qa"],
        help="Filter by dataset",
    )
    parser.add_argument(
        "--first",
        type=int,
        help="Limit to first N queries",
    )
    parser.add_argument(
        "--case-id",
        default=DEFAULT_CASE_ID,
        help="Case ID for queries",
    )
    parser.add_argument(
        "--api-url",
        default="http://127.0.0.1:8000",
        help="API base URL",
    )
    parser.add_argument(
        "--no-answer-check",
        action="store_true",
        help="Skip LLM answer correctness checking (faster)",
    )

    args = parser.parse_args()

    asyncio.run(run_evaluation(
        dataset=args.dataset,
        first=args.first,
        case_id=args.case_id,
        api_url=args.api_url,
        check_answers=not args.no_answer_check,
    ))


if __name__ == "__main__":
    main()
