"""
Metrics for LegalBench-RAG evaluation.

Calculates Precision@k, Recall@k with character-level overlap matching.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional
from uuid import UUID


@dataclass
class GroundTruthSnippet:
    """Ground truth snippet from benchmark."""

    file_path: str
    start_char: int
    end_char: int
    text: str
    dataset: str = ""  # CUAD, ContractNLI, MAUD, PrivacyQA


@dataclass
class RetrievedSnippet:
    """Retrieved snippet from Lex pipeline."""

    chunk_id: UUID
    file_id: UUID
    file_path: str
    content: str
    similarity: float
    start_char: Optional[int] = None  # If available from chunk_metadata
    end_char: Optional[int] = None


@dataclass
class QueryEvalResult:
    """Evaluation result for a single query."""

    query_id: str
    query: str
    dataset: str
    ground_truth: List[GroundTruthSnippet]
    retrieved: List[RetrievedSnippet]

    # Metrics at different k values
    precision_at_k: Dict[int, float] = field(default_factory=dict)
    recall_at_k: Dict[int, float] = field(default_factory=dict)

    # Character-level metrics
    char_precision: float = 0.0
    char_recall: float = 0.0
    char_f1: float = 0.0

    # Match details
    matched_snippets: int = 0
    total_gt_snippets: int = 0


@dataclass
class EvaluationReport:
    """Aggregated evaluation report."""

    retriever_type: str
    total_queries: int
    total_corpus_chars: int

    # Average metrics (only @10 and @20 per LegalBench-RAG spec)
    avg_precision_at_10: float = 0.0
    avg_precision_at_20: float = 0.0

    avg_recall_at_10: float = 0.0
    avg_recall_at_20: float = 0.0

    # Character-level averages
    avg_char_precision: float = 0.0
    avg_char_recall: float = 0.0
    avg_char_f1: float = 0.0

    # Per-dataset breakdown
    dataset_metrics: Dict[str, Dict[str, float]] = field(default_factory=dict)

    # Individual results (for analysis)
    query_results: List[QueryEvalResult] = field(default_factory=list)

    # Timing
    total_time_seconds: float = 0.0
    avg_query_time_ms: float = 0.0


def calculate_character_overlap(
    retrieved_text: str,
    retrieved_start: int,
    retrieved_end: int,
    gt_start: int,
    gt_end: int,
) -> float:
    """
    Calculate character-level overlap between retrieved and ground truth spans.

    Returns GT Recall: what fraction of the ground truth was retrieved.
    This is more appropriate than IoU when chunks may be larger than ground truth,
    as it doesn't penalize retrieving extra context around the answer.
    """
    # Calculate intersection
    intersection_start = max(retrieved_start, gt_start)
    intersection_end = min(retrieved_end, gt_end)
    intersection = max(0, intersection_end - intersection_start)

    # Calculate ground truth length
    gt_length = gt_end - gt_start

    if gt_length == 0:
        return 0.0

    # Return fraction of GT that was retrieved (GT Recall)
    return intersection / gt_length


def text_overlap_score(retrieved_text: str, gt_text: str) -> float:
    """
    Calculate text overlap when character positions aren't available.

    Uses longest common substring ratio.
    """
    if not retrieved_text or not gt_text:
        return 0.0

    # Normalize texts
    retrieved_lower = retrieved_text.lower().strip()
    gt_lower = gt_text.lower().strip()

    # Check for exact containment
    if gt_lower in retrieved_lower:
        return len(gt_lower) / len(retrieved_lower)
    if retrieved_lower in gt_lower:
        return len(retrieved_lower) / len(gt_lower)

    # Find longest common substring
    m, n = len(retrieved_lower), len(gt_lower)
    if m == 0 or n == 0:
        return 0.0

    # Use suffix-based approach for efficiency
    max_len = 0
    for i in range(m):
        for j in range(n):
            k = 0
            while i + k < m and j + k < n and retrieved_lower[i + k] == gt_lower[j + k]:
                k += 1
            max_len = max(max_len, k)

    return max_len / max(m, n)


def is_match(
    retrieved: RetrievedSnippet,
    gt: GroundTruthSnippet,
    threshold: float = 0.3,
) -> bool:
    """
    Determine if a retrieved snippet matches a ground truth snippet.

    Uses character overlap if positions available, otherwise text overlap.
    """
    # Check file path match first
    if not _paths_match(retrieved.file_path, gt.file_path):
        return False

    # If character positions available, use character overlap
    if retrieved.start_char is not None and retrieved.end_char is not None:
        overlap = calculate_character_overlap(
            retrieved.content,
            retrieved.start_char,
            retrieved.end_char,
            gt.start_char,
            gt.end_char,
        )
        return overlap >= threshold

    # Otherwise use text overlap
    overlap = text_overlap_score(retrieved.content, gt.text)
    return overlap >= threshold


def _paths_match(path1: str, path2: str) -> bool:
    """Check if two file paths refer to the same file."""
    # Normalize paths
    p1 = path1.replace("\\", "/").lower()
    p2 = path2.replace("\\", "/").lower()

    # Check exact match
    if p1 == p2:
        return True

    # Check filename match (in case paths differ)
    return p1.split("/")[-1] == p2.split("/")[-1]


def calculate_precision_at_k(
    retrieved: List[RetrievedSnippet],
    ground_truth: List[GroundTruthSnippet],
    k: int,
    threshold: float = 0.3,
) -> float:
    """
    Calculate Precision@k.

    Precision@k = (# of relevant items in top k) / k
    """
    if k <= 0 or not retrieved:
        return 0.0

    top_k = retrieved[:k]
    relevant_count = 0

    for ret in top_k:
        for gt in ground_truth:
            if is_match(ret, gt, threshold):
                relevant_count += 1
                break  # Count each retrieved item once

    return relevant_count / k


def calculate_recall_at_k(
    retrieved: List[RetrievedSnippet],
    ground_truth: List[GroundTruthSnippet],
    k: int,
    threshold: float = 0.3,
) -> float:
    """
    Calculate Recall@k.

    Recall@k = (# of ground truth items found in top k) / (# of ground truth items)
    """
    if not ground_truth:
        return 1.0  # No ground truth = perfect recall

    if not retrieved:
        return 0.0

    top_k = retrieved[:k]
    found_count = 0

    for gt in ground_truth:
        for ret in top_k:
            if is_match(ret, gt, threshold):
                found_count += 1
                break  # Count each GT item once

    return found_count / len(ground_truth)


def calculate_query_metrics(
    query_id: str,
    query: str,
    dataset: str,
    retrieved: List[RetrievedSnippet],
    ground_truth: List[GroundTruthSnippet],
    k_values: List[int] = [10, 20],  # Focus on R@10 and R@20
    threshold: float = 0.3,
) -> QueryEvalResult:
    """Calculate all metrics for a single query."""
    result = QueryEvalResult(
        query_id=query_id,
        query=query,
        dataset=dataset,
        ground_truth=ground_truth,
        retrieved=retrieved,
        total_gt_snippets=len(ground_truth),
    )

    # Calculate precision and recall at each k
    for k in k_values:
        result.precision_at_k[k] = calculate_precision_at_k(
            retrieved, ground_truth, k, threshold
        )
        result.recall_at_k[k] = calculate_recall_at_k(
            retrieved, ground_truth, k, threshold
        )

    # Count matched snippets
    for gt in ground_truth:
        for ret in retrieved:
            if is_match(ret, gt, threshold):
                result.matched_snippets += 1
                break

    # Character-level metrics (using all retrieved vs all GT)
    if ground_truth and retrieved:
        total_gt_chars = sum(gt.end_char - gt.start_char for gt in ground_truth)
        matched_chars = 0

        for gt in ground_truth:
            for ret in retrieved:
                if _paths_match(ret.file_path, gt.file_path):
                    if ret.start_char is not None and ret.end_char is not None:
                        overlap = calculate_character_overlap(
                            ret.content,
                            ret.start_char,
                            ret.end_char,
                            gt.start_char,
                            gt.end_char,
                        )
                        matched_chars += overlap * (gt.end_char - gt.start_char)

        if total_gt_chars > 0:
            result.char_recall = matched_chars / total_gt_chars

        total_ret_chars = sum(len(ret.content) for ret in retrieved)
        if total_ret_chars > 0:
            result.char_precision = matched_chars / total_ret_chars

        if result.char_precision + result.char_recall > 0:
            result.char_f1 = (
                2
                * result.char_precision
                * result.char_recall
                / (result.char_precision + result.char_recall)
            )

    return result


def aggregate_results(
    results: List[QueryEvalResult],
    retriever_type: str,
    total_corpus_chars: int,
    total_time_seconds: float,
) -> EvaluationReport:
    """Aggregate individual query results into a report."""
    if not results:
        return EvaluationReport(
            retriever_type=retriever_type,
            total_queries=0,
            total_corpus_chars=total_corpus_chars,
        )

    report = EvaluationReport(
        retriever_type=retriever_type,
        total_queries=len(results),
        total_corpus_chars=total_corpus_chars,
        query_results=results,
        total_time_seconds=total_time_seconds,
        avg_query_time_ms=(total_time_seconds * 1000) / len(results) if results else 0,
    )

    # Aggregate precision/recall (only @10 and @20 per LegalBench-RAG spec)
    p_at_10 = [r.precision_at_k.get(10, 0) for r in results]
    p_at_20 = [r.precision_at_k.get(20, 0) for r in results]

    r_at_10 = [r.recall_at_k.get(10, 0) for r in results]
    r_at_20 = [r.recall_at_k.get(20, 0) for r in results]

    report.avg_precision_at_10 = sum(p_at_10) / len(p_at_10)
    report.avg_precision_at_20 = sum(p_at_20) / len(p_at_20)

    report.avg_recall_at_10 = sum(r_at_10) / len(r_at_10)
    report.avg_recall_at_20 = sum(r_at_20) / len(r_at_20)

    # Character-level averages
    char_p = [r.char_precision for r in results]
    char_r = [r.char_recall for r in results]
    char_f1 = [r.char_f1 for r in results]

    report.avg_char_precision = sum(char_p) / len(char_p)
    report.avg_char_recall = sum(char_r) / len(char_r)
    report.avg_char_f1 = sum(char_f1) / len(char_f1)

    # Per-dataset breakdown
    datasets = set(r.dataset for r in results if r.dataset)
    for dataset in datasets:
        dataset_results = [r for r in results if r.dataset == dataset]
        if dataset_results:
            report.dataset_metrics[dataset] = {
                "count": len(dataset_results),
                "precision_at_10": sum(
                    r.precision_at_k.get(10, 0) for r in dataset_results
                )
                / len(dataset_results),
                "recall_at_10": sum(r.recall_at_k.get(10, 0) for r in dataset_results)
                / len(dataset_results),
            }

    return report
