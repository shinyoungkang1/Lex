"""
Validation Stage - Cross-validates findings from multiple LLMs.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.services.llm.base import SearchResult, LLMProvider
from app.services.llm.gemini import GeminiClient
from app.services.pipeline.parallel_search import ParallelSearchResults

logger = logging.getLogger(__name__)


@dataclass
class ValidationIssue:
    """An issue found during validation."""
    type: str  # 'contradiction', 'missing_citation', 'outdated', 'factual_error'
    description: str
    source_provider: LLMProvider
    severity: str  # 'low', 'medium', 'high'
    affected_text: Optional[str] = None


@dataclass
class ValidationResult:
    """Result from validation stage."""
    query: str
    is_valid: bool
    confidence: float
    issues: List[ValidationIssue] = field(default_factory=list)
    consensus_findings: List[str] = field(default_factory=list)
    contradictions: List[Dict[str, Any]] = field(default_factory=list)
    verified_sources: List[Dict[str, Any]] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def issue_count(self) -> int:
        return len(self.issues)

    @property
    def high_severity_issues(self) -> List[ValidationIssue]:
        return [i for i in self.issues if i.severity == 'high']


class ValidationStage:
    """Cross-validates findings from parallel search."""

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        """Initialize the validation stage.

        Args:
            gemini_client: Gemini client for validation analysis
        """
        self.client = gemini_client or GeminiClient()

    async def validate(
        self,
        search_results: ParallelSearchResults,
    ) -> ValidationResult:
        """Validate findings from parallel search.

        Args:
            search_results: Results from parallel search

        Returns:
            ValidationResult with issues and consensus
        """
        successful_results = [r for r in search_results.results if r.is_successful]

        if not successful_results:
            return ValidationResult(
                query=search_results.query,
                is_valid=False,
                confidence=0.0,
                issues=[ValidationIssue(
                    type='no_results',
                    description='No successful search results to validate',
                    source_provider=LLMProvider.GEMINI,
                    severity='high',
                )],
            )

        # Find consensus and contradictions
        consensus, contradictions = await self._find_consensus_and_contradictions(
            search_results.query,
            successful_results
        )

        # Check for issues
        issues = await self._identify_issues(
            search_results.query,
            successful_results,
            contradictions
        )

        # Calculate validation confidence
        confidence = self._calculate_validation_confidence(
            successful_results,
            issues,
            len(consensus)
        )

        # Determine if valid
        is_valid = (
            confidence > 0.5 and
            len([i for i in issues if i.severity == 'high']) == 0
        )

        return ValidationResult(
            query=search_results.query,
            is_valid=is_valid,
            confidence=confidence,
            issues=issues,
            consensus_findings=consensus,
            contradictions=contradictions,
            verified_sources=self._collect_verified_sources(successful_results),
        )

    async def _find_consensus_and_contradictions(
        self,
        query: str,
        results: List[SearchResult]
    ) -> tuple[List[str], List[Dict[str, Any]]]:
        """Find areas of consensus and contradiction.

        Args:
            query: Original query
            results: Successful search results

        Returns:
            Tuple of (consensus findings, contradictions)
        """
        if len(results) < 2:
            # Can't find consensus with single result
            return [], []

        # Combine findings for analysis
        findings_text = "\n\n".join([
            f"=== {r.provider.value.upper()} ===\n{r.findings}"
            for r in results
        ])

        prompt = f"""Analyze these legal research findings for consensus and contradictions.

Query: {query}

Findings:
{findings_text}

Identify:
1. CONSENSUS: Key points all sources agree on
2. CONTRADICTIONS: Points where sources disagree

Format:
CONSENSUS:
- [point 1]
- [point 2]

CONTRADICTIONS:
- Issue: [what they disagree about]
  Source1: [what source 1 says]
  Source2: [what source 2 says]"""

        try:
            analysis = await self.client.analyze(
                content=findings_text,
                instructions=prompt
            )

            return self._parse_consensus_analysis(analysis)

        except Exception as e:
            logger.error(f"Consensus analysis error: {e}")
            return [], []

    def _parse_consensus_analysis(
        self,
        text: str
    ) -> tuple[List[str], List[Dict[str, Any]]]:
        """Parse consensus analysis response."""
        consensus = []
        contradictions = []

        lines = text.split('\n')
        current_section = None
        current_contradiction = None

        for line in lines:
            line = line.strip()

            if line.startswith("CONSENSUS:"):
                current_section = "consensus"
            elif line.startswith("CONTRADICTIONS:"):
                current_section = "contradictions"
            elif line.startswith("- Issue:") and current_section == "contradictions":
                if current_contradiction:
                    contradictions.append(current_contradiction)
                current_contradiction = {
                    "issue": line.replace("- Issue:", "").strip(),
                    "sources": {}
                }
            elif line.startswith("Source") and current_contradiction:
                parts = line.split(":", 1)
                if len(parts) == 2:
                    source_name = parts[0].strip()
                    source_content = parts[1].strip()
                    current_contradiction["sources"][source_name] = source_content
            elif line.startswith("- ") and current_section == "consensus":
                consensus.append(line[2:])

        if current_contradiction:
            contradictions.append(current_contradiction)

        return consensus, contradictions

    async def _identify_issues(
        self,
        query: str,
        results: List[SearchResult],
        contradictions: List[Dict[str, Any]]
    ) -> List[ValidationIssue]:
        """Identify validation issues.

        Args:
            query: Original query
            results: Search results
            contradictions: Found contradictions

        Returns:
            List of validation issues
        """
        issues = []

        # Add issues for contradictions
        for contradiction in contradictions:
            issues.append(ValidationIssue(
                type='contradiction',
                description=f"Sources disagree on: {contradiction.get('issue', 'unknown issue')}",
                source_provider=LLMProvider.GEMINI,  # Validator
                severity='medium',
            ))

        # Check for low confidence results
        for result in results:
            if result.confidence < 0.4:
                issues.append(ValidationIssue(
                    type='low_confidence',
                    description=f"{result.provider.value} returned low confidence ({result.confidence:.2f})",
                    source_provider=result.provider,
                    severity='low',
                ))

        # Check for missing sources
        for result in results:
            if not result.sources:
                issues.append(ValidationIssue(
                    type='missing_sources',
                    description=f"{result.provider.value} provided no source citations",
                    source_provider=result.provider,
                    severity='low',
                ))

        return issues

    def _calculate_validation_confidence(
        self,
        results: List[SearchResult],
        issues: List[ValidationIssue],
        consensus_count: int
    ) -> float:
        """Calculate overall validation confidence.

        Args:
            results: Search results
            issues: Validation issues
            consensus_count: Number of consensus points

        Returns:
            Confidence score 0.0 to 1.0
        """
        # Start with average result confidence
        if results:
            base_confidence = sum(r.confidence for r in results) / len(results)
        else:
            base_confidence = 0.0

        # Boost for consensus
        consensus_boost = min(0.2, consensus_count * 0.05)

        # Penalty for issues
        high_issues = len([i for i in issues if i.severity == 'high'])
        medium_issues = len([i for i in issues if i.severity == 'medium'])
        issue_penalty = (high_issues * 0.2) + (medium_issues * 0.05)

        confidence = base_confidence + consensus_boost - issue_penalty
        return max(0.0, min(1.0, confidence))

    def _collect_verified_sources(
        self,
        results: List[SearchResult]
    ) -> List[Dict[str, Any]]:
        """Collect and deduplicate sources from all results.

        Args:
            results: Search results

        Returns:
            List of unique verified sources
        """
        seen_urls = set()
        verified = []

        for result in results:
            for source in result.sources:
                url = source.get('url', source.get('uri', ''))
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    verified.append({
                        **source,
                        'verified_by': result.provider.value,
                    })

        return verified
