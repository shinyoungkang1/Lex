"""
Base classes and dataclasses for LLM clients.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


class LLMProvider(str, Enum):
    """LLM Provider enumeration."""
    GEMINI = "gemini"
    CLAUDE = "claude"
    GROK = "grok"


@dataclass
class SearchResult:
    """Result from an LLM search operation."""
    provider: LLMProvider
    query: str
    findings: str
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    @property
    def is_successful(self) -> bool:
        """Check if search was successful."""
        return self.error is None and bool(self.findings)


@dataclass
class ReviewResult:
    """Result from an LLM review operation."""
    provider: LLMProvider
    original_query: str
    review_content: str
    agreement_score: float = 0.0
    concerns: List[str] = field(default_factory=list)
    suggestions: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    @property
    def is_successful(self) -> bool:
        """Check if review was successful."""
        return self.error is None and bool(self.review_content)


@dataclass
class SynthesisResult:
    """Result from synthesis operation."""
    query: str
    synthesized_content: str
    sources_used: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)
    raw_response: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


@dataclass
class FinalVerdictResult:
    """Final verdict from the research pipeline."""
    query: str
    verdict: str
    summary: str
    key_findings: List[str] = field(default_factory=list)
    sources: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    dissenting_opinions: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)


class BaseLLMClient(ABC):
    """Abstract base class for LLM clients."""

    def __init__(self, api_key: str, model: str):
        """Initialize the LLM client.

        Args:
            api_key: API key for the LLM provider
            model: Model identifier to use
        """
        if not api_key:
            raise ValueError(f"API key is required for {self.provider.value}")
        self.api_key = api_key
        self.model = model

    @property
    @abstractmethod
    def provider(self) -> LLMProvider:
        """Return the LLM provider."""
        pass

    @abstractmethod
    async def search(self, query: str, context: Optional[str] = None) -> SearchResult:
        """Perform a search with web/grounding capabilities.

        Args:
            query: The search query
            context: Optional context from RAG or previous results

        Returns:
            SearchResult with findings and sources
        """
        pass

    @abstractmethod
    async def analyze(self, content: str, instructions: str) -> str:
        """Analyze content with specific instructions.

        Args:
            content: The content to analyze
            instructions: Analysis instructions

        Returns:
            Analysis result as string
        """
        pass

    @abstractmethod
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
        pass

    def _create_error_search_result(self, query: str, error: str) -> SearchResult:
        """Create an error SearchResult."""
        return SearchResult(
            provider=self.provider,
            query=query,
            findings="",
            error=error
        )

    def _create_error_review_result(self, query: str, error: str) -> ReviewResult:
        """Create an error ReviewResult."""
        return ReviewResult(
            provider=self.provider,
            original_query=query,
            review_content="",
            error=error
        )
