"""
Gemini LLM Client with Google Search integration.
"""

import json
import logging
from dataclasses import dataclass
from typing import Optional, List, Dict, Any

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.services.llm.base import (
    BaseLLMClient,
    LLMProvider,
    SearchResult,
    ReviewResult,
)
from app.config import settings

logger = logging.getLogger(__name__)


@dataclass
class GeminiResponse:
    """Extended Gemini response with thought signature."""
    text: str
    thought_signature: Optional[str] = None
    raw_candidates: Optional[List[Any]] = None

    @classmethod
    def from_response(cls, response) -> "GeminiResponse":
        """Extract text and thought_signature from Gemini response."""
        text = response.text or ""
        thought_signature = None

        # Extract thought_signature from response candidates
        try:
            if hasattr(response, 'candidates') and response.candidates:
                candidate = response.candidates[0]
                # Check for thinking part in content parts
                if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                    for part in candidate.content.parts:
                        if hasattr(part, 'thought') and part.thought:
                            thought_signature = part.text if hasattr(part, 'text') else str(part.thought)
                            break
                # Check for thought_signature directly on candidate
                if hasattr(candidate, 'thought_signature'):
                    thought_signature = str(candidate.thought_signature)
        except Exception as e:
            logger.debug(f"Could not extract thought_signature: {e}")

        return cls(
            text=text,
            thought_signature=thought_signature,
            raw_candidates=response.candidates if hasattr(response, 'candidates') else None,
        )


@dataclass
class AnalyzeResult:
    """Result from analyze with full trace data."""
    text: str
    prompt: str
    thought_signature: Optional[str] = None


@dataclass
class TokenUsageInfo:
    """Token usage information from a Gemini API call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0
    total_tokens: int = 0

    @classmethod
    def from_response(cls, response) -> "TokenUsageInfo":
        """Extract token usage from a Gemini response object."""
        try:
            if hasattr(response, 'usage_metadata') and response.usage_metadata:
                um = response.usage_metadata
                prompt = getattr(um, 'prompt_token_count', 0) or 0
                # Candidates includes the actual output (completion + thinking in some models)
                candidates = getattr(um, 'candidates_token_count', 0) or 0
                # Thinking tokens (if available, separately tracked)
                thinking = getattr(um, 'thoughts_token_count', 0) or 0
                # Completion is the candidates output (thinking is tracked separately)
                # Don't subtract thinking from candidates
                completion = candidates
                total = getattr(um, 'total_token_count', 0) or (prompt + candidates + thinking)
                return cls(
                    prompt_tokens=prompt,
                    completion_tokens=completion,
                    thinking_tokens=thinking,
                    total_tokens=total,
                )
        except Exception as e:
            logger.debug(f"Could not extract token usage: {e}")
        return cls()


class GeminiClient(BaseLLMClient):
    """Gemini client with Google Search grounding."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        use_vertex: Optional[bool] = None,
    ):
        """Initialize Gemini client.

        Args:
            api_key: Google AI API key (defaults to settings)
            model: Model to use (defaults to settings)
            use_vertex: Use Vertex AI instead of Google AI Studio
        """
        use_vertex = use_vertex if use_vertex is not None else settings.USE_VERTEX_AI
        api_key = api_key or settings.GOOGLE_API_KEY
        model = model or settings.GEMINI_MODEL
        super().__init__(api_key, model)

        # Initialize the Gemini client
        if use_vertex:
            # Use Vertex AI
            logger.info(f"Initializing Gemini with Vertex AI (project={settings.VERTEX_PROJECT}, location={settings.VERTEX_LOCATION})")
            if settings.VERTEX_ACCESS_TOKEN:
                # Use direct access token
                from google.oauth2 import credentials as oauth2_credentials
                creds = oauth2_credentials.Credentials(token=settings.VERTEX_ACCESS_TOKEN)
                self.client = genai.Client(
                    vertexai=True,
                    project=settings.VERTEX_PROJECT,
                    location=settings.VERTEX_LOCATION,
                    credentials=creds,
                )
            else:
                # Use Application Default Credentials
                self.client = genai.Client(
                    vertexai=True,
                    project=settings.VERTEX_PROJECT,
                    location=settings.VERTEX_LOCATION,
                )
        else:
            # Use Google AI Studio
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

    async def analyze_with_trace(self, content: str, instructions: str) -> AnalyzeResult:
        """Analyze content and return full trace including thought_signature.

        Args:
            content: The content to analyze
            instructions: Analysis instructions

        Returns:
            AnalyzeResult with text, prompt, and thought_signature
        """
        prompt = f"""Instructions: {instructions}

Content to analyze:
{content}

Provide a detailed analysis following the instructions above."""

        try:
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

            gemini_response = GeminiResponse.from_response(response)

            return AnalyzeResult(
                text=gemini_response.text,
                prompt=prompt,
                thought_signature=gemini_response.thought_signature,
            )

        except Exception as e:
            logger.error(f"Gemini analyze_with_trace error: {e}")
            raise

    async def analyze_structured(
        self,
        content: str,
        instructions: str,
        response_schema: Any,  # Pydantic model class
    ) -> Any:  # Returns instance of response_schema
        """Analyze content and return structured output enforced by schema.

        Args:
            content: The content to analyze
            instructions: Analysis instructions
            response_schema: Pydantic model class defining the output schema

        Returns:
            Instance of response_schema
        """
        try:
            prompt = f"""Instructions: {instructions}

Content to analyze:
{content}
"""
            # Create a generation config with JSON enforcement
            config = types.GenerateContentConfig(
                temperature=settings.GEMINI_TEMPERATURE,
                max_output_tokens=settings.GEMINI_MAX_TOKENS,
                response_mime_type="application/json",
                response_schema=response_schema,
            )

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            # The SDK automatically parses the JSON into the pydantic model
            # if response_schema is provided and supported, but let's be safe
            # and handle the parsing if it returns text (common in some SDK versions)
            if response.parsed:
                return response.parsed

            # Fallback manual parse if SDK didn't auto-parse
            text = response.text or "{}"
            return response_schema.model_validate_json(text)

        except Exception as e:
            logger.error(f"Gemini analyze_structured error: {e}")
            raise

    async def analyze_structured_with_usage(
        self,
        content: str,
        instructions: str,
        response_schema: Any,
    ) -> tuple[Any, TokenUsageInfo]:
        """Like analyze_structured but also returns token usage info."""
        try:
            prompt = f"""Instructions: {instructions}

Content to analyze:
{content}
"""
            config = types.GenerateContentConfig(
                temperature=settings.GEMINI_TEMPERATURE,
                max_output_tokens=settings.GEMINI_MAX_TOKENS,
                response_mime_type="application/json",
                response_schema=response_schema,
            )

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            usage = TokenUsageInfo.from_response(response)

            if response.parsed:
                return response.parsed, usage

            text = response.text or "{}"
            return response_schema.model_validate_json(text), usage

        except Exception as e:
            logger.error(f"Gemini analyze_structured_with_usage error: {e}")
            raise

    async def analyze_json(
        self,
        content: str,
        instructions: str,
    ) -> str:
        """Analyze content with forced JSON output (no schema validation).

        Uses response_mime_type="application/json" to force valid JSON output
        without requiring a response_schema. Useful for Dict types or dynamic
        schemas that Gemini's structured output doesn't support.

        Args:
            content: The content to analyze
            instructions: Analysis instructions (should specify expected JSON format)

        Returns:
            Raw JSON string (caller must parse/validate)
        """
        try:
            prompt = f"""Instructions: {instructions}

Content to analyze:
{content}
"""
            # Force JSON output without schema constraint
            config = types.GenerateContentConfig(
                temperature=settings.GEMINI_TEMPERATURE,
                max_output_tokens=settings.GEMINI_MAX_TOKENS,
                response_mime_type="application/json",
            )

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            return response.text or "{}"

        except Exception as e:
            logger.error(f"Gemini analyze_json error: {e}")
            raise

    async def analyze_json_with_usage(
        self,
        content: str,
        instructions: str,
    ) -> tuple[str, TokenUsageInfo]:
        """Like analyze_json but also returns token usage info."""
        try:
            prompt = f"""Instructions: {instructions}

Content to analyze:
{content}
"""
            config = types.GenerateContentConfig(
                temperature=settings.GEMINI_TEMPERATURE,
                max_output_tokens=settings.GEMINI_MAX_TOKENS,
                response_mime_type="application/json",
            )

            response = await self.client.aio.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config
            )

            usage = TokenUsageInfo.from_response(response)
            return response.text or "{}", usage

        except Exception as e:
            logger.error(f"Gemini analyze_json_with_usage error: {e}")
            raise

    async def analyze_with_usage(
        self,
        content: str,
        instructions: str,
    ) -> tuple[str, TokenUsageInfo]:
        """Like analyze but also returns token usage info."""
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

            usage = TokenUsageInfo.from_response(response)
            return response.text or "", usage

        except Exception as e:
            logger.error(f"Gemini analyze_with_usage error: {e}")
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
                config={"output_dimensionality": settings.EMBEDDING_DIMENSIONS},
            )
            return response.embeddings[0].values

        except Exception as e:
            logger.error(f"Gemini embedding error: {e}")
            raise

    async def embed_batch(self, texts: List[str], max_retries: int = 5) -> List[List[float]]:
        """Generate embeddings for multiple texts with retry on rate limit.

        Args:
            texts: List of texts to embed
            max_retries: Maximum number of retries on rate limit errors

        Returns:
            List of embedding vectors
        """
        import asyncio
        import re

        for attempt in range(max_retries):
            try:
                response = await self.client.aio.models.embed_content(
                    model=settings.EMBEDDING_MODEL,
                    contents=texts,
                    config={"output_dimensionality": settings.EMBEDDING_DIMENSIONS},
                )
                return [emb.values for emb in response.embeddings]

            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                    # Extract retry delay from error message if available
                    match = re.search(r'retry in (\d+)', error_str.lower())
                    wait_time = int(match.group(1)) if match else (30 * (attempt + 1))
                    logger.warning(f"Rate limit hit, waiting {wait_time}s (attempt {attempt + 1}/{max_retries})")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Gemini batch embedding error: {e}")
                    raise

        raise Exception(f"Failed to embed after {max_retries} retries due to rate limiting")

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
