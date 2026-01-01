"""
Review Stage - All LLMs review the synthesis, Claude provides final verdict.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.services.llm.base import ReviewResult, FinalVerdictResult, LLMProvider
from app.services.llm.gemini import GeminiClient
from app.services.llm.claude import ClaudeClient
from app.services.llm.grok import GrokClient
from app.services.pipeline.synthesis import EnhancedSynthesis

logger = logging.getLogger(__name__)


@dataclass
class ReviewSummary:
    """Summary of all reviews."""
    reviews: List[ReviewResult] = field(default_factory=list)
    average_agreement: float = 0.0
    all_concerns: List[str] = field(default_factory=list)
    all_suggestions: List[str] = field(default_factory=list)
    has_consensus: bool = False
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class FinalOutput:
    """Final output from the research pipeline."""
    query: str
    verdict: FinalVerdictResult
    reviews: ReviewSummary
    synthesis: EnhancedSynthesis
    confidence: float
    processing_time: float
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for API response."""
        return {
            "query": self.query,
            "answer": self.verdict.verdict,
            "summary": self.verdict.summary,
            "key_findings": self.verdict.key_findings,
            "sources": self.verdict.sources,
            "confidence": self.confidence,
            "caveats": self.synthesis.caveats,
            "dissenting_opinions": self.verdict.dissenting_opinions,
            "processing_time": self.processing_time,
        }


class ReviewStage:
    """Conducts reviews by all LLMs and produces final verdict."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        claude_client: Optional[ClaudeClient] = None,
        grok_client: Optional[GrokClient] = None,
    ):
        """Initialize the review stage.

        Args:
            gemini_client: Gemini client for review
            claude_client: Claude client for review and final verdict
            grok_client: Grok client for review
        """
        self.gemini = gemini_client or GeminiClient()
        self.claude = claude_client or ClaudeClient()
        self.grok = grok_client or GrokClient()

    async def review_all(
        self,
        query: str,
        synthesis: EnhancedSynthesis,
    ) -> ReviewSummary:
        """Have all LLMs review the synthesis.

        Args:
            query: Original query
            synthesis: Enhanced synthesis to review

        Returns:
            ReviewSummary with all reviews
        """
        # Get the findings from synthesis
        findings = synthesis.validation.verified_sources

        # Build search results for review
        from app.services.llm.base import SearchResult
        search_results = [
            SearchResult(
                provider=LLMProvider.CLAUDE,
                query=query,
                findings=synthesis.synthesis.synthesized_content,
                sources=synthesis.synthesis.sources_used,
                confidence=synthesis.synthesis.confidence,
            )
        ]

        # Parallel review by all LLMs
        tasks = [
            self._safe_review(self.gemini, query, search_results, synthesis.synthesis.synthesized_content),
            self._safe_review(self.claude, query, search_results, synthesis.synthesis.synthesized_content),
            self._safe_review(self.grok, query, search_results, synthesis.synthesis.synthesized_content),
        ]

        reviews = await asyncio.gather(*tasks)

        # Filter successful reviews
        successful_reviews = [r for r in reviews if r.is_successful]

        # Calculate average agreement
        if successful_reviews:
            avg_agreement = sum(r.agreement_score for r in successful_reviews) / len(successful_reviews)
        else:
            avg_agreement = 0.0

        # Collect all concerns and suggestions
        all_concerns = []
        all_suggestions = []
        for review in successful_reviews:
            all_concerns.extend(review.concerns)
            all_suggestions.extend(review.suggestions)

        # Determine consensus
        has_consensus = avg_agreement >= 0.7 and len(successful_reviews) >= 2

        return ReviewSummary(
            reviews=reviews,
            average_agreement=avg_agreement,
            all_concerns=list(set(all_concerns)),  # Deduplicate
            all_suggestions=list(set(all_suggestions)),
            has_consensus=has_consensus,
        )

    async def final_verdict(
        self,
        query: str,
        synthesis: EnhancedSynthesis,
        reviews: ReviewSummary,
    ) -> FinalVerdictResult:
        """Generate final verdict using Claude.

        Args:
            query: Original query
            synthesis: Enhanced synthesis
            reviews: Review summary

        Returns:
            FinalVerdictResult with comprehensive answer
        """
        return await self.claude.final_verdict(
            query=query,
            synthesis=synthesis.synthesis,
            reviews=reviews.reviews,
        )

    async def complete_review_cycle(
        self,
        query: str,
        synthesis: EnhancedSynthesis,
        processing_time: float,
    ) -> FinalOutput:
        """Complete the full review cycle and produce final output.

        Args:
            query: Original query
            synthesis: Enhanced synthesis
            processing_time: Time spent so far

        Returns:
            FinalOutput with verdict and all metadata
        """
        start_time = asyncio.get_event_loop().time()

        # Get all reviews
        reviews = await self.review_all(query, synthesis)

        # Get final verdict
        verdict = await self.final_verdict(query, synthesis, reviews)

        # Calculate final confidence
        confidence = self._calculate_final_confidence(
            synthesis.synthesis.confidence,
            reviews.average_agreement,
            synthesis.validation.confidence,
        )

        review_time = asyncio.get_event_loop().time() - start_time
        total_time = processing_time + review_time

        return FinalOutput(
            query=query,
            verdict=verdict,
            reviews=reviews,
            synthesis=synthesis,
            confidence=confidence,
            processing_time=total_time,
        )

    async def _safe_review(
        self,
        client,
        query: str,
        findings: List,
        synthesis: str
    ) -> ReviewResult:
        """Safely execute a review with error handling.

        Args:
            client: LLM client
            query: Original query
            findings: Search results
            synthesis: Synthesized content

        Returns:
            ReviewResult or error result
        """
        try:
            return await client.review(query, findings, synthesis)
        except Exception as e:
            logger.error(f"Review error from {client.provider.value}: {e}")
            return ReviewResult(
                provider=client.provider,
                original_query=query,
                review_content="",
                error=str(e),
            )

    def _calculate_final_confidence(
        self,
        synthesis_confidence: float,
        review_agreement: float,
        validation_confidence: float,
    ) -> float:
        """Calculate final confidence score.

        Args:
            synthesis_confidence: Confidence from synthesis
            review_agreement: Average review agreement
            validation_confidence: Confidence from validation

        Returns:
            Final confidence score
        """
        # Weighted average
        weights = {
            'synthesis': 0.4,
            'review': 0.35,
            'validation': 0.25,
        }

        confidence = (
            synthesis_confidence * weights['synthesis'] +
            review_agreement * weights['review'] +
            validation_confidence * weights['validation']
        )

        return min(1.0, max(0.0, confidence))
