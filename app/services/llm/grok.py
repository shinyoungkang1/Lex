"""
Grok LLM Client with real-time search capabilities.
"""

import json
import logging
from typing import Optional, List, Dict, Any

import httpx

from app.services.llm.base import (
    BaseLLMClient,
    LLMProvider,
    SearchResult,
    ReviewResult,
)
from app.config import settings

logger = logging.getLogger(__name__)

# xAI API base URL
XAI_API_BASE = "https://api.x.ai/v1"


class GrokClient(BaseLLMClient):
    """Grok client with real-time search capabilities."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """Initialize Grok client.

        Args:
            api_key: xAI API key (defaults to settings)
            model: Model to use (defaults to settings)
        """
        api_key = api_key or settings.GROK_API_KEY
        model = model or settings.GROK_MODEL
        super().__init__(api_key, model)

        # Create async HTTP client
        self.http_client = httpx.AsyncClient(
            base_url=XAI_API_BASE,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            timeout=120.0,
        )

    @property
    def provider(self) -> LLMProvider:
        return LLMProvider.GROK

    async def search(self, query: str, context: Optional[str] = None) -> SearchResult:
        """Perform a search with Grok's real-time search.

        Args:
            query: The legal research query
            context: Optional context from RAG retrieval

        Returns:
            SearchResult with findings and sources
        """
        try:
            # Build prompt
            prompt = self._build_search_prompt(query, context)

            # Make request with search enabled
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "search": True,  # Enable real-time search
                "temperature": 0.3,
                "max_tokens": 8000,
            }

            response = await self.http_client.post("/chat/completions", json=payload)
            response.raise_for_status()

            data = response.json()

            # Extract content and sources
            content = self._extract_content(data)
            sources = self._extract_sources(data)

            # Calculate confidence
            confidence = self._calculate_confidence(data, sources)

            return SearchResult(
                provider=self.provider,
                query=query,
                findings=content,
                sources=sources,
                confidence=confidence,
                raw_response=data,
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Grok API HTTP error: {e.response.status_code} - {e.response.text}")
            return self._create_error_search_result(query, f"HTTP {e.response.status_code}: {e.response.text}")
        except Exception as e:
            logger.error(f"Grok search error: {e}")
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

            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.2,
                "max_tokens": 8000,
            }

            response = await self.http_client.post("/chat/completions", json=payload)
            response.raise_for_status()

            data = response.json()
            return self._extract_content(data)

        except Exception as e:
            logger.error(f"Grok analyze error: {e}")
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

            # Use search for verification
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "search": True,  # Enable search for verification
                "temperature": 0.2,
                "max_tokens": 8000,
            }

            response = await self.http_client.post("/chat/completions", json=payload)
            response.raise_for_status()

            data = response.json()
            review_text = self._extract_content(data)
            review_data = self._parse_review_response(review_text)

            return ReviewResult(
                provider=self.provider,
                original_query=query,
                review_content=review_text,
                agreement_score=review_data.get("agreement_score", 0.0),
                concerns=review_data.get("concerns", []),
                suggestions=review_data.get("suggestions", []),
                raw_response=data,
            )

        except httpx.HTTPStatusError as e:
            logger.error(f"Grok review HTTP error: {e.response.status_code}")
            return self._create_error_review_result(query, f"HTTP {e.response.status_code}")
        except Exception as e:
            logger.error(f"Grok review error: {e}")
            return self._create_error_review_result(query, str(e))

    async def close(self):
        """Close the HTTP client."""
        await self.http_client.aclose()

    def _build_search_prompt(self, query: str, context: Optional[str]) -> str:
        """Build the search prompt."""
        base_prompt = f"""You are a legal research assistant with access to real-time information. Research the following legal question using current legal sources.

Legal Research Query: {query}

Instructions:
1. Search for relevant case law, statutes, regulations, and legal commentary
2. Focus on authoritative legal sources
3. Include citations with case names, statute numbers, and dates
4. Note any jurisdictional considerations
5. Identify recent developments or changes in the law
6. Be specific about legal standards and precedents

Provide comprehensive legal research with proper citations."""

        if context:
            base_prompt = f"""You are a legal research assistant with access to real-time information and case-specific documents.

Case Documents Context:
{context}

Legal Research Query: {query}

Instructions:
1. Consider how the case documents relate to the query
2. Search for relevant case law, statutes, and regulations
3. Focus on authoritative legal sources with citations
4. Connect external authorities to the case context
5. Note jurisdictional considerations
6. Identify applicable legal standards

Provide comprehensive legal research with proper citations."""

        return base_prompt

    def _build_review_prompt(
        self,
        query: str,
        findings: List[SearchResult],
        synthesis: Optional[str]
    ) -> str:
        """Build the review prompt."""
        findings_text = "\n\n".join([
            f"--- {f.provider.value.upper()} FINDINGS ---\n{f.findings}"
            for f in findings if f.is_successful
        ])

        prompt = f"""You are a legal expert reviewing research findings for accuracy.

Original Query: {query}

Research Findings:
{findings_text}
"""

        if synthesis:
            prompt += f"""
Synthesized Analysis:
{synthesis}
"""

        prompt += """
Review Task:
1. Verify accuracy of cited cases, statutes, and legal principles
2. Identify any inconsistencies or errors
3. Note important considerations that were missed
4. Assess overall quality of the research
5. Provide an agreement score (0.0 to 1.0)

Format your response:
AGREEMENT_SCORE: [0.0-1.0]
CONCERNS: [List concerns or inaccuracies]
SUGGESTIONS: [List improvements]
REVIEW: [Detailed review]"""

        return prompt

    def _extract_content(self, data: Dict[str, Any]) -> str:
        """Extract text content from response."""
        try:
            choices = data.get("choices", [])
            if choices:
                message = choices[0].get("message", {})
                return message.get("content", "")
        except Exception as e:
            logger.warning(f"Error extracting content: {e}")
        return ""

    def _extract_sources(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract sources from response."""
        sources = []
        try:
            # Check for search results in the response
            # xAI may include sources in different formats
            choices = data.get("choices", [])
            if choices:
                message = choices[0].get("message", {})

                # Check for tool calls with search results
                tool_calls = message.get("tool_calls", [])
                for tool in tool_calls:
                    if tool.get("type") == "function":
                        function = tool.get("function", {})
                        if "search" in function.get("name", "").lower():
                            args = json.loads(function.get("arguments", "{}"))
                            results = args.get("results", [])
                            for r in results:
                                sources.append({
                                    "title": r.get("title", ""),
                                    "url": r.get("url", ""),
                                    "snippet": r.get("snippet", ""),
                                })

                # Check for citations in metadata
                citations = message.get("citations", [])
                for citation in citations:
                    sources.append({
                        "title": citation.get("title", ""),
                        "url": citation.get("url", ""),
                    })

        except Exception as e:
            logger.warning(f"Error extracting sources: {e}")

        return sources

    def _calculate_confidence(self, data: Dict[str, Any], sources: List[Dict[str, Any]]) -> float:
        """Calculate confidence score."""
        confidence = 0.5

        # Increase for having sources
        if sources:
            confidence += min(0.3, len(sources) * 0.05)

        # Check for search grounding
        try:
            choices = data.get("choices", [])
            if choices:
                # If response used search successfully
                finish_reason = choices[0].get("finish_reason", "")
                if finish_reason == "stop":
                    confidence += 0.1
        except Exception:
            pass

        return min(0.95, confidence)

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
                content = line.replace("CONCERNS:", "").strip()
                if content and content not in ["[]", "None"]:
                    result["concerns"].append(content)
            elif line.startswith("SUGGESTIONS:"):
                current_section = "suggestions"
                content = line.replace("SUGGESTIONS:", "").strip()
                if content and content not in ["[]", "None"]:
                    result["suggestions"].append(content)
            elif line.startswith("REVIEW:"):
                current_section = None
            elif line.startswith("- ") and current_section:
                result[current_section].append(line[2:])

        return result
