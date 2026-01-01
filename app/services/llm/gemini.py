"""
Gemini LLM Client with Google Search integration.
"""

import json
import logging
from typing import Optional, List, Dict, Any

from google import genai
from google.genai import types

from app.services.llm.base import (
    BaseLLMClient,
    LLMProvider,
    SearchResult,
    ReviewResult,
)
from app.config import settings

logger = logging.getLogger(__name__)


class GeminiClient(BaseLLMClient):
    """Gemini client with Google Search grounding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ):
        """Initialize Gemini client.

        Args:
            api_key: Google AI API key (defaults to settings)
            model: Model to use (defaults to settings)
        """
        api_key = api_key or settings.GOOGLE_API_KEY
        model = model or settings.GEMINI_MODEL
        super().__init__(api_key, model)

        # Initialize the Gemini client
        self.client = genai.Client(api_key=self.api_key)

    @property
    def provider(self) -> LLMProvider:
        return LLMProvider.GEMINI

    async def search(self, query: str, context: Optional[str] = None) -> SearchResult:
        """Perform a search with Google Search grounding.

        Args:
            query: The legal research query
            context: Optional context from RAG retrieval

        Returns:
            SearchResult with findings and sources
        """
        try:
            # Build prompt
            prompt = self._build_search_prompt(query, context)

            # Configure Google Search grounding
            google_search_tool = types.Tool(
                google_search=types.GoogleSearch()
            )

            # Generate with search grounding
            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[google_search_tool],
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=settings.GEMINI_MAX_TOKENS,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=settings.GEMINI_THINKING_BUDGET
                    ),
                )
            )

            # Extract sources from grounding metadata
            sources = self._extract_sources(response)

            # Calculate confidence based on grounding
            confidence = self._calculate_confidence(response, sources)

            return SearchResult(
                provider=self.provider,
                query=query,
                findings=response.text or "",
                sources=sources,
                confidence=confidence,
                raw_response={"text": response.text, "sources_count": len(sources)},
            )

        except Exception as e:
            logger.error(f"Gemini search error: {e}")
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

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=settings.GEMINI_MAX_TOKENS,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=settings.GEMINI_THINKING_BUDGET
                    ),
                )
            )

            return response.text or ""

        except Exception as e:
            logger.error(f"Gemini analyze error: {e}")
            raise

    async def analyze_with_images(
        self,
        query: str,
        text_context: str,
        images: List[tuple[bytes, str]],  # List of (image_bytes, format)
    ) -> str:
        """Analyze content with images for multimodal RAG.

        Args:
            query: User's question
            text_context: Text context from retrieved documents
            images: List of tuples (image_bytes, image_format)

        Returns:
            Generated answer incorporating both text and visual information
        """
        try:
            import base64

            # Build multimodal content parts
            parts = []

            # Add instruction text
            parts.append(types.Part.from_text(f"""You are a legal research assistant.
Answer the user's question using BOTH the text excerpts AND the images provided.
When referencing visual content, describe what you see that's relevant.

TEXT CONTEXT:
{text_context}

USER QUESTION: {query}

Provide a comprehensive answer based on all available information.
"""))

            # Add images
            for image_bytes, image_format in images:
                mime_type = f"image/{image_format}"
                if image_format == "jpg":
                    mime_type = "image/jpeg"

                parts.append(types.Part.from_bytes(
                    data=image_bytes,
                    mime_type=mime_type
                ))

            # Generate response with multimodal content
            response = await self.client.aio.models.generate_content(
                model=settings.GEMINI_VISION_MODEL,
                contents=types.Content(parts=parts),
                config=types.GenerateContentConfig(
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=settings.GEMINI_MAX_TOKENS,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=settings.GEMINI_THINKING_BUDGET
                    ),
                )
            )

            return response.text or ""

        except Exception as e:
            logger.error(f"Gemini multimodal analyze error: {e}")
            # Fallback to text-only analysis
            return await self.analyze(text_context, f"Answer this question: {query}")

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

            # Use Google Search for verification
            google_search_tool = types.Tool(
                google_search=types.GoogleSearch()
            )

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    tools=[google_search_tool],
                    temperature=settings.GEMINI_TEMPERATURE,
                    max_output_tokens=settings.GEMINI_MAX_TOKENS,
                    thinking_config=types.ThinkingConfig(
                        thinking_budget=settings.GEMINI_THINKING_BUDGET
                    ),
                )
            )

            # Parse structured review response
            review_data = self._parse_review_response(response.text or "")

            return ReviewResult(
                provider=self.provider,
                original_query=query,
                review_content=response.text or "",
                agreement_score=review_data.get("agreement_score", 0.0),
                concerns=review_data.get("concerns", []),
                suggestions=review_data.get("suggestions", []),
                raw_response={"text": response.text},
            )

        except Exception as e:
            logger.error(f"Gemini review error: {e}")
            return self._create_error_review_result(query, str(e))

    async def embed(self, text: str) -> List[float]:
        """Generate embeddings for text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector
        """
        try:
            response = await self.client.aio.models.embed_content(
                model=settings.EMBEDDING_MODEL,
                contents=text,
            )
            return response.embeddings[0].values

        except Exception as e:
            logger.error(f"Gemini embedding error: {e}")
            raise

    async def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of embedding vectors
        """
        try:
            response = await self.client.aio.models.embed_content(
                model=settings.EMBEDDING_MODEL,
                contents=texts,
            )
            return [emb.values for emb in response.embeddings]

        except Exception as e:
            logger.error(f"Gemini batch embedding error: {e}")
            raise

    def _build_search_prompt(self, query: str, context: Optional[str]) -> str:
        """Build the search prompt."""
        base_prompt = f"""You are a legal research assistant. Research the following legal question thoroughly using current legal sources, case law, statutes, and regulations.

Legal Research Query: {query}

Instructions:
1. Search for relevant case law, statutes, regulations, and legal commentary
2. Focus on authoritative legal sources (courts, legislatures, official legal databases)
3. Include citations with case names, statute numbers, and dates
4. Note any jurisdictional considerations
5. Identify any recent changes or pending legislation
6. Be precise about the legal standards and tests that apply

Provide a comprehensive legal research response with proper citations."""

        if context:
            base_prompt = f"""You are a legal research assistant with access to case-specific documents.

Context from Case Documents:
{context}

Legal Research Query: {query}

Instructions:
1. First, consider how the case documents relate to the query
2. Search for relevant case law, statutes, regulations, and legal commentary
3. Focus on authoritative legal sources
4. Include citations with case names, statute numbers, and dates
5. Note any jurisdictional considerations
6. Connect external legal authorities to the specific case context

Provide a comprehensive legal research response with proper citations."""

        return base_prompt

    def _build_review_prompt(
        self,
        query: str,
        findings: List[SearchResult],
        synthesis: Optional[str]
    ) -> str:
        """Build the review prompt."""
        findings_text = "\n\n".join([
            f"--- {f.provider.value.upper()} Findings ---\n{f.findings}"
            for f in findings if f.is_successful
        ])

        prompt = f"""You are a legal expert reviewing research findings for accuracy and completeness.

Original Query: {query}

Research Findings from Multiple Sources:
{findings_text}
"""

        if synthesis:
            prompt += f"""
Synthesized Analysis:
{synthesis}
"""

        prompt += """
Review Task:
1. Verify the accuracy of cited cases, statutes, and legal principles
2. Identify any inconsistencies between sources
3. Note any important legal considerations that were missed
4. Assess the overall quality and completeness of the research
5. Provide an agreement score (0.0 to 1.0) based on accuracy and consensus

Format your response as:
AGREEMENT_SCORE: [0.0-1.0]
CONCERNS: [List any concerns or inaccuracies]
SUGGESTIONS: [List improvements or additions]
REVIEW: [Detailed review analysis]"""

        return prompt

    def _extract_sources(self, response) -> List[Dict[str, Any]]:
        """Extract sources from grounding metadata."""
        sources = []
        try:
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'grounding_metadata'):
                    metadata = candidate.grounding_metadata
                    if hasattr(metadata, 'grounding_chunks'):
                        for chunk in metadata.grounding_chunks:
                            if hasattr(chunk, 'web'):
                                sources.append({
                                    "title": getattr(chunk.web, 'title', ''),
                                    "uri": getattr(chunk.web, 'uri', ''),
                                })
        except Exception as e:
            logger.warning(f"Error extracting sources: {e}")
        return sources

    def _calculate_confidence(self, response, sources: List[Dict[str, Any]]) -> float:
        """Calculate confidence score based on grounding."""
        # Base confidence
        confidence = 0.5

        # Increase for having sources
        if sources:
            confidence += min(0.3, len(sources) * 0.05)

        # Check for grounding support
        try:
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                if hasattr(candidate, 'grounding_metadata'):
                    metadata = candidate.grounding_metadata
                    if hasattr(metadata, 'grounding_support'):
                        # Average support score
                        supports = metadata.grounding_support
                        if supports:
                            avg_support = sum(
                                getattr(s, 'confidence_score', 0.5)
                                for s in supports
                            ) / len(supports)
                            confidence = avg_support
        except Exception as e:
            logger.warning(f"Error calculating confidence: {e}")

        return min(1.0, confidence)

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
                if content and content != "[]":
                    result["concerns"].append(content)
            elif line.startswith("SUGGESTIONS:"):
                current_section = "suggestions"
                content = line.replace("SUGGESTIONS:", "").strip()
                if content and content != "[]":
                    result["suggestions"].append(content)
            elif line.startswith("REVIEW:"):
                current_section = None
            elif line.startswith("- ") and current_section:
                result[current_section].append(line[2:])

        return result
