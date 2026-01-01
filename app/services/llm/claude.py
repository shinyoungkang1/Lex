"""
Claude LLM Client with web search and synthesis capabilities.
"""

import json
import logging
from typing import Optional, List, Dict, Any

import anthropic

from app.services.llm.base import (
    BaseLLMClient,
    LLMProvider,
    SearchResult,
    ReviewResult,
    SynthesisResult,
    FinalVerdictResult,
)
from app.config import settings

logger = logging.getLogger(__name__)


class ClaudeClient(BaseLLMClient):
    """Claude client with web search and synthesis capabilities."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """Initialize Claude client.

        Args:
            api_key: Anthropic API key (defaults to settings)
            model: Model to use (defaults to settings)
        """
        api_key = api_key or settings.CLAUDE_API_KEY
        model = model or settings.CLAUDE_MODEL
        super().__init__(api_key, model)

        # Initialize the Anthropic client
        self.client = anthropic.AsyncAnthropic(api_key=self.api_key)

    @property
    def provider(self) -> LLMProvider:
        return LLMProvider.CLAUDE

    async def search(self, query: str, context: Optional[str] = None) -> SearchResult:
        """Perform a search with Claude's web search tool.

        Args:
            query: The legal research query
            context: Optional context from RAG retrieval

        Returns:
            SearchResult with findings and sources
        """
        try:
            # Build prompt
            prompt = self._build_search_prompt(query, context)

            # Use web search tool
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                tools=[{"type": "web_search_20250305"}],
                messages=[{"role": "user", "content": prompt}],
            )

            # Extract findings and sources
            findings, sources = self._extract_search_results(response)

            # Calculate confidence
            confidence = self._calculate_confidence(sources)

            return SearchResult(
                provider=self.provider,
                query=query,
                findings=findings,
                sources=sources,
                confidence=confidence,
                raw_response={"stop_reason": response.stop_reason},
            )

        except Exception as e:
            logger.error(f"Claude search error: {e}")
            return self._create_error_search_result(query, str(e))

    async def analyze(self, content: str, instructions: str) -> str:
        """Analyze content with specific instructions.

        Args:
            content: The content to analyze
            instructions: Analysis instructions

        Returns:
            Analysis result
        """
        try:
            prompt = f"""Instructions: {instructions}

Content to analyze:
{content}

Provide a detailed analysis following the instructions above."""

            response = await self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                messages=[{"role": "user", "content": prompt}],
            )

            return self._extract_text(response)

        except Exception as e:
            logger.error(f"Claude analyze error: {e}")
            raise

    async def review(
        self,
        query: str,
        findings: List[SearchResult],
        synthesis: Optional[str] = None
    ) -> ReviewResult:
        """Review findings from other LLMs.

        Args:
            query: Original query
            findings: Search results from all LLMs
            synthesis: Optional synthesized content to review

        Returns:
            ReviewResult with agreement score and concerns
        """
        try:
            prompt = self._build_review_prompt(query, findings, synthesis)

            # Use web search for verification
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=8000,
                tools=[{"type": "web_search_20250305"}],
                messages=[{"role": "user", "content": prompt}],
            )

            review_text = self._extract_text(response)
            review_data = self._parse_review_response(review_text)

            return ReviewResult(
                provider=self.provider,
                original_query=query,
                review_content=review_text,
                agreement_score=review_data.get("agreement_score", 0.0),
                concerns=review_data.get("concerns", []),
                suggestions=review_data.get("suggestions", []),
                raw_response={"stop_reason": response.stop_reason},
            )

        except Exception as e:
            logger.error(f"Claude review error: {e}")
            return self._create_error_review_result(query, str(e))

    async def synthesize(
        self,
        query: str,
        findings: List[SearchResult],
        context: Optional[str] = None
    ) -> SynthesisResult:
        """Synthesize findings from multiple LLMs into coherent analysis.

        Claude is the primary synthesizer in the pipeline.

        Args:
            query: Original query
            findings: Search results from all LLMs
            context: Optional RAG context

        Returns:
            SynthesisResult with combined analysis
        """
        try:
            prompt = self._build_synthesis_prompt(query, findings, context)

            response = await self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                messages=[{"role": "user", "content": prompt}],
            )

            synthesis_text = self._extract_text(response)

            # Collect all sources
            all_sources = []
            for f in findings:
                if f.is_successful:
                    all_sources.extend(f.sources)

            # Calculate combined confidence
            successful_findings = [f for f in findings if f.is_successful]
            avg_confidence = (
                sum(f.confidence for f in successful_findings) / len(successful_findings)
                if successful_findings else 0.0
            )

            return SynthesisResult(
                query=query,
                synthesized_content=synthesis_text,
                sources_used=all_sources,
                confidence=avg_confidence,
                raw_response={"stop_reason": response.stop_reason},
            )

        except Exception as e:
            logger.error(f"Claude synthesis error: {e}")
            return SynthesisResult(
                query=query,
                synthesized_content="",
                error=str(e),
            )

    async def final_verdict(
        self,
        query: str,
        synthesis: SynthesisResult,
        reviews: List[ReviewResult],
    ) -> FinalVerdictResult:
        """Generate final verdict based on synthesis and reviews.

        Claude provides the authoritative final answer.

        Args:
            query: Original query
            synthesis: Synthesized findings
            reviews: Review results from all LLMs

        Returns:
            FinalVerdictResult with comprehensive answer
        """
        try:
            prompt = self._build_verdict_prompt(query, synthesis, reviews)

            response = await self.client.messages.create(
                model=self.model,
                max_tokens=16000,
                messages=[{"role": "user", "content": prompt}],
            )

            verdict_text = self._extract_text(response)
            verdict_data = self._parse_verdict_response(verdict_text)

            # Collect dissenting opinions from reviews
            dissenting = []
            for r in reviews:
                if r.is_successful and r.agreement_score < 0.7:
                    dissenting.extend(r.concerns)

            return FinalVerdictResult(
                query=query,
                verdict=verdict_data.get("verdict", verdict_text),
                summary=verdict_data.get("summary", ""),
                key_findings=verdict_data.get("key_findings", []),
                sources=synthesis.sources_used,
                confidence=synthesis.confidence,
                dissenting_opinions=dissenting,
            )

        except Exception as e:
            logger.error(f"Claude final verdict error: {e}")
            return FinalVerdictResult(
                query=query,
                verdict=f"Error generating verdict: {e}",
                summary="",
                confidence=0.0,
            )

    def _build_search_prompt(self, query: str, context: Optional[str]) -> str:
        """Build the search prompt."""
        base_prompt = f"""You are an expert legal researcher. Research the following legal question thoroughly using authoritative legal sources.

Legal Research Query: {query}

Instructions:
1. Search for relevant case law, statutes, regulations, and legal commentary
2. Focus on primary legal sources (court decisions, statutes, regulations)
3. Include full citations with case names, reporters, statute numbers, and dates
4. Note jurisdictional variations where relevant
5. Identify current legal standards and any recent developments
6. Distinguish between binding precedent and persuasive authority

Provide comprehensive legal research with proper citations and analysis."""

        if context:
            base_prompt = f"""You are an expert legal researcher with access to case-specific documents.

Case Documents Context:
{context}

Legal Research Query: {query}

Instructions:
1. Analyze how the case documents relate to the legal question
2. Search for relevant case law, statutes, and regulations
3. Focus on primary legal sources with full citations
4. Connect external authorities to the specific facts and issues in the case
5. Identify applicable legal standards and precedents
6. Note any jurisdictional considerations

Provide comprehensive legal research connecting case documents to legal authorities."""

        return base_prompt

    def _build_review_prompt(
        self,
        query: str,
        findings: List[SearchResult],
        synthesis: Optional[str]
    ) -> str:
        """Build the review prompt."""
        findings_text = "\n\n".join([
            f"=== {f.provider.value.upper()} FINDINGS ===\n{f.findings}"
            for f in findings if f.is_successful
        ])

        prompt = f"""You are a senior legal expert conducting quality review of legal research.

Original Legal Question: {query}

Research Findings to Review:
{findings_text}
"""

        if synthesis:
            prompt += f"""
Synthesized Analysis:
{synthesis}
"""

        prompt += """
Review Instructions:
1. Verify accuracy of all cited cases, statutes, and legal principles
2. Check for any misstatements of law or holdings
3. Identify inconsistencies between sources
4. Note important legal considerations that were missed
5. Assess completeness and relevance of the research
6. Provide an agreement score (0.0 to 1.0) based on accuracy

Format your response:
AGREEMENT_SCORE: [0.0-1.0]
CONCERNS:
- [List specific concerns or inaccuracies]
SUGGESTIONS:
- [List improvements or additions]
REVIEW:
[Detailed review analysis]"""

        return prompt

    def _build_synthesis_prompt(
        self,
        query: str,
        findings: List[SearchResult],
        context: Optional[str]
    ) -> str:
        """Build the synthesis prompt."""
        findings_text = "\n\n".join([
            f"=== {f.provider.value.upper()} RESEARCH ===\n"
            f"Confidence: {f.confidence:.2f}\n"
            f"Findings:\n{f.findings}"
            for f in findings if f.is_successful
        ])

        prompt = f"""You are a senior legal analyst synthesizing research from multiple sources.

Legal Question: {query}

Research from Multiple AI Legal Assistants:
{findings_text}
"""

        if context:
            prompt += f"""
Relevant Case Documents:
{context}
"""

        prompt += """
Synthesis Instructions:
1. Identify areas of consensus across all sources
2. Note and analyze any contradictions or disagreements
3. Prioritize primary legal authorities over secondary sources
4. Organize by legal issue/element
5. Provide clear citations for all authorities
6. Note the strength/weakness of different positions
7. Identify any gaps in the research

Create a comprehensive, well-organized legal analysis that:
- Answers the legal question directly
- Synthesizes all reliable findings
- Notes areas of uncertainty
- Provides actionable legal guidance"""

        return prompt

    def _build_verdict_prompt(
        self,
        query: str,
        synthesis: SynthesisResult,
        reviews: List[ReviewResult],
    ) -> str:
        """Build the final verdict prompt."""
        reviews_text = "\n\n".join([
            f"=== {r.provider.value.upper()} REVIEW ===\n"
            f"Agreement Score: {r.agreement_score:.2f}\n"
            f"Concerns: {', '.join(r.concerns) or 'None'}\n"
            f"Review: {r.review_content[:1000]}..."
            for r in reviews if r.is_successful
        ])

        prompt = f"""You are the lead counsel providing the final legal opinion.

Legal Question: {query}

Synthesized Research:
{synthesis.synthesized_content}

Peer Reviews:
{reviews_text}

Final Opinion Instructions:
1. Provide a clear, direct answer to the legal question
2. State the applicable legal standard
3. Apply the law to the facts/issue
4. Address any concerns raised in reviews
5. Note confidence level and any caveats
6. Provide practical recommendations

Format your response:
SUMMARY: [2-3 sentence summary of the answer]

KEY_FINDINGS:
- [Key finding 1]
- [Key finding 2]
- [etc.]

VERDICT:
[Comprehensive legal opinion with analysis, citations, and recommendations]"""

        return prompt

    def _extract_search_results(self, response) -> tuple[str, List[Dict[str, Any]]]:
        """Extract findings and sources from response."""
        findings = ""
        sources = []

        for block in response.content:
            if block.type == "text":
                findings += block.text
            elif block.type == "web_search_tool_result":
                # Extract search results as sources
                if hasattr(block, 'content'):
                    for result in block.content:
                        if hasattr(result, 'url'):
                            sources.append({
                                "title": getattr(result, 'title', ''),
                                "url": result.url,
                                "snippet": getattr(result, 'snippet', ''),
                            })

        return findings, sources

    def _extract_text(self, response) -> str:
        """Extract text content from response."""
        text_parts = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
        return "\n".join(text_parts)

    def _calculate_confidence(self, sources: List[Dict[str, Any]]) -> float:
        """Calculate confidence based on sources."""
        if not sources:
            return 0.5

        # Higher confidence with more sources, up to a point
        source_confidence = min(0.9, 0.5 + len(sources) * 0.05)

        # Boost for legal sources
        legal_domains = [
            'law.cornell.edu', 'justia.com', 'casetext.com',
            'lexisnexis.com', 'westlaw.com', 'findlaw.com',
            'courts.', '.gov', 'supremecourt.gov'
        ]

        legal_source_count = sum(
            1 for s in sources
            if any(domain in s.get('url', '').lower() for domain in legal_domains)
        )

        if legal_source_count > 0:
            source_confidence = min(0.95, source_confidence + 0.1)

        return source_confidence

    def _parse_review_response(self, text: str) -> Dict[str, Any]:
        """Parse structured review response."""
        result = {
            "agreement_score": 0.5,
            "concerns": [],
            "suggestions": [],
        }

        lines = text.split('\n')
        current_section = None

        for line in lines:
            line = line.strip()
            if line.startswith("AGREEMENT_SCORE:"):
                try:
                    score_str = line.replace("AGREEMENT_SCORE:", "").strip()
                    result["agreement_score"] = float(score_str)
                except ValueError:
                    pass
            elif line.startswith("CONCERNS:"):
                current_section = "concerns"
            elif line.startswith("SUGGESTIONS:"):
                current_section = "suggestions"
            elif line.startswith("REVIEW:"):
                current_section = None
            elif line.startswith("- ") and current_section:
                result[current_section].append(line[2:])

        return result

    def _parse_verdict_response(self, text: str) -> Dict[str, Any]:
        """Parse structured verdict response."""
        result = {
            "summary": "",
            "key_findings": [],
            "verdict": "",
        }

        sections = text.split('\n\n')
        current_section = None

        for section in sections:
            section = section.strip()
            if section.startswith("SUMMARY:"):
                result["summary"] = section.replace("SUMMARY:", "").strip()
            elif section.startswith("KEY_FINDINGS:"):
                current_section = "key_findings"
                lines = section.split('\n')[1:]  # Skip header
                for line in lines:
                    if line.strip().startswith("- "):
                        result["key_findings"].append(line.strip()[2:])
            elif section.startswith("VERDICT:"):
                result["verdict"] = section.replace("VERDICT:", "").strip()
                current_section = "verdict"
            elif current_section == "verdict":
                result["verdict"] += "\n\n" + section

        # If no structured format, use full text as verdict
        if not result["verdict"]:
            result["verdict"] = text

        return result
