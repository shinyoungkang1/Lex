"""
Synthesis Stage - Combines and synthesizes findings from all sources.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.services.llm.base import SearchResult, SynthesisResult
from app.services.llm.claude import ClaudeClient
from app.services.pipeline.parallel_search import ParallelSearchResults
from app.services.pipeline.validation import ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class EnhancedSynthesis:
    """Enhanced synthesis with additional metadata."""
    synthesis: SynthesisResult
    validation: ValidationResult
    key_points: List[str] = field(default_factory=list)
    legal_standards: List[str] = field(default_factory=list)
    recommendations: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


class SynthesisStage:
    """Synthesizes findings from multiple LLMs using Claude."""

    def __init__(self, claude_client: Optional[ClaudeClient] = None):
        """Initialize the synthesis stage.

        Args:
            claude_client: Claude client for synthesis
        """
        self.client = claude_client or ClaudeClient()

    async def synthesize(
        self,
        search_results: ParallelSearchResults,
        validation: ValidationResult,
        context: Optional[str] = None,
    ) -> EnhancedSynthesis:
        """Synthesize findings from parallel search.

        Args:
            search_results: Results from parallel search
            validation: Validation results
            context: Optional RAG context

        Returns:
            EnhancedSynthesis with combined analysis
        """
        successful_results = [r for r in search_results.results if r.is_successful]

        if not successful_results:
            return EnhancedSynthesis(
                synthesis=SynthesisResult(
                    query=search_results.query,
                    synthesized_content="Unable to synthesize: no successful search results.",
                    error="No successful search results",
                ),
                validation=validation,
            )

        # Use Claude's synthesize method
        synthesis = await self.client.synthesize(
            query=search_results.query,
            findings=successful_results,
            context=context,
        )

        # Extract structured information
        key_points = await self._extract_key_points(synthesis.synthesized_content)
        legal_standards = self._extract_legal_standards(synthesis.synthesized_content)
        recommendations = self._extract_recommendations(synthesis.synthesized_content)
        caveats = self._build_caveats(validation, successful_results)

        return EnhancedSynthesis(
            synthesis=synthesis,
            validation=validation,
            key_points=key_points,
            legal_standards=legal_standards,
            recommendations=recommendations,
            caveats=caveats,
        )

    async def synthesize_with_case_context(
        self,
        search_results: ParallelSearchResults,
        validation: ValidationResult,
        case_facts: str,
        case_documents: List[Dict[str, Any]],
    ) -> EnhancedSynthesis:
        """Synthesize with specific case context.

        Args:
            search_results: Results from parallel search
            validation: Validation results
            case_facts: Summary of case facts
            case_documents: Relevant case documents

        Returns:
            EnhancedSynthesis tailored to case
        """
        # Build case context
        doc_summaries = "\n".join([
            f"- {doc.get('name', 'Document')}: {doc.get('summary', 'No summary')}"
            for doc in case_documents[:5]  # Limit to 5 documents
        ])

        context = f"""Case Facts:
{case_facts}

Relevant Case Documents:
{doc_summaries}"""

        return await self.synthesize(search_results, validation, context)

    async def _extract_key_points(self, content: str) -> List[str]:
        """Extract key points from synthesis.

        Args:
            content: Synthesized content

        Returns:
            List of key points
        """
        try:
            prompt = """Extract 3-5 key legal points from this analysis.
Format as a simple list with one point per line starting with '-'."""

            result = await self.client.analyze(content, prompt)

            points = []
            for line in result.split('\n'):
                line = line.strip()
                if line.startswith('-'):
                    points.append(line[1:].strip())
                elif line.startswith('•'):
                    points.append(line[1:].strip())

            return points[:5]

        except Exception as e:
            logger.error(f"Error extracting key points: {e}")
            return []

    def _extract_legal_standards(self, content: str) -> List[str]:
        """Extract legal standards mentioned in synthesis.

        Args:
            content: Synthesized content

        Returns:
            List of legal standards/tests
        """
        standards = []
        content_lower = content.lower()

        # Common legal standards/tests to look for
        standard_patterns = [
            "reasonable person",
            "preponderance of the evidence",
            "beyond a reasonable doubt",
            "clear and convincing",
            "strict scrutiny",
            "intermediate scrutiny",
            "rational basis",
            "business judgment rule",
            "duty of care",
            "duty of loyalty",
            "good faith",
            "fiduciary duty",
            "due process",
            "equal protection",
        ]

        for pattern in standard_patterns:
            if pattern in content_lower:
                # Find the sentence containing the standard
                sentences = content.split('.')
                for sentence in sentences:
                    if pattern in sentence.lower():
                        # Clean up and add
                        standard = sentence.strip()
                        if len(standard) > 20 and len(standard) < 300:
                            standards.append(standard)
                        break

        return standards[:5]  # Limit to 5 standards

    def _extract_recommendations(self, content: str) -> List[str]:
        """Extract recommendations from synthesis.

        Args:
            content: Synthesized content

        Returns:
            List of recommendations
        """
        recommendations = []

        # Look for recommendation indicators
        indicators = [
            "recommend",
            "suggest",
            "should consider",
            "advisable",
            "best practice",
            "prudent to",
        ]

        sentences = content.split('.')
        for sentence in sentences:
            sentence_lower = sentence.lower()
            if any(ind in sentence_lower for ind in indicators):
                rec = sentence.strip()
                if len(rec) > 20 and len(rec) < 300:
                    recommendations.append(rec + '.')

        return recommendations[:5]

    def _build_caveats(
        self,
        validation: ValidationResult,
        results: List[SearchResult]
    ) -> List[str]:
        """Build list of caveats and limitations.

        Args:
            validation: Validation results
            results: Search results

        Returns:
            List of caveats
        """
        caveats = []

        # Add caveat for low confidence
        avg_confidence = sum(r.confidence for r in results) / len(results) if results else 0
        if avg_confidence < 0.6:
            caveats.append(
                "Research confidence is moderate. Additional verification may be advisable."
            )

        # Add caveat for validation issues
        if validation.issues:
            high_issues = len([i for i in validation.issues if i.severity == 'high'])
            if high_issues > 0:
                caveats.append(
                    f"Found {high_issues} significant issue(s) requiring attention."
                )

        # Add caveat for contradictions
        if validation.contradictions:
            caveats.append(
                f"Sources show {len(validation.contradictions)} area(s) of disagreement."
            )

        # Add caveat for missing sources
        sourceless = [r for r in results if not r.sources]
        if sourceless:
            caveats.append(
                "Some findings lack source citations. Verify independently."
            )

        # Standard legal disclaimer
        caveats.append(
            "This analysis is for informational purposes and does not constitute legal advice."
        )

        return caveats
