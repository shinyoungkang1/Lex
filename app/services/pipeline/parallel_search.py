"""
Parallel Search Executor - Executes searches across all LLMs concurrently.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.services.llm.base import SearchResult, LLMProvider
from app.services.llm.gemini import GeminiClient
from app.services.llm.claude import ClaudeClient
from app.services.llm.grok import GrokClient

logger = logging.getLogger(__name__)


@dataclass
class ParallelSearchResults:
    """Results from parallel search execution."""
    query: str
    results: List[SearchResult] = field(default_factory=list)
    successful_count: int = 0
    failed_count: int = 0
    total_sources: int = 0
    execution_time: float = 0.0
    timestamp: datetime = field(default_factory=datetime.utcnow)

    @property
    def has_consensus(self) -> bool:
        """Check if there's consensus among successful results."""
        successful = [r for r in self.results if r.is_successful]
        if len(successful) < 2:
            return False
        # Simple consensus: average confidence > 0.6
        avg_confidence = sum(r.confidence for r in successful) / len(successful)
        return avg_confidence > 0.6

    @property
    def average_confidence(self) -> float:
        """Calculate average confidence across successful results."""
        successful = [r for r in self.results if r.is_successful]
        if not successful:
            return 0.0
        return sum(r.confidence for r in successful) / len(successful)


class ParallelSearchExecutor:
    """Executes parallel searches across Gemini, Claude, and Grok."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        claude_client: Optional[ClaudeClient] = None,
        grok_client: Optional[GrokClient] = None,
    ):
        """Initialize the parallel search executor.

        Args:
            gemini_client: Gemini client instance
            claude_client: Claude client instance
            grok_client: Grok client instance
        """
        self.gemini = gemini_client or GeminiClient()
        self.claude = claude_client or ClaudeClient()
        self.grok = grok_client or GrokClient()

    async def search_all(
        self,
        query: str,
        context: Optional[str] = None,
        providers: Optional[List[LLMProvider]] = None,
    ) -> ParallelSearchResults:
        """Execute search across all LLMs in parallel.

        Args:
            query: The search query
            context: Optional RAG context
            providers: Optional list of specific providers to use

        Returns:
            ParallelSearchResults with all results
        """
        start_time = asyncio.get_event_loop().time()

        # Determine which providers to use
        if providers is None:
            providers = [LLMProvider.GEMINI, LLMProvider.CLAUDE, LLMProvider.GROK]

        # Build search tasks
        tasks = []
        provider_map = {}

        for provider in providers:
            if provider == LLMProvider.GEMINI:
                task = self._search_with_retry(self.gemini, query, context)
            elif provider == LLMProvider.CLAUDE:
                task = self._search_with_retry(self.claude, query, context)
            elif provider == LLMProvider.GROK:
                task = self._search_with_retry(self.grok, query, context)
            else:
                continue

            task_obj = asyncio.create_task(task)
            tasks.append(task_obj)
            provider_map[id(task_obj)] = provider

        # Execute all searches in parallel
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        search_results = []
        successful_count = 0
        failed_count = 0
        total_sources = 0

        for i, result in enumerate(results):
            if isinstance(result, Exception):
                # Create error result
                provider = list(providers)[i]
                error_result = SearchResult(
                    provider=provider,
                    query=query,
                    findings="",
                    error=str(result),
                )
                search_results.append(error_result)
                failed_count += 1
                logger.error(f"Search failed for {provider.value}: {result}")
            elif isinstance(result, SearchResult):
                search_results.append(result)
                if result.is_successful:
                    successful_count += 1
                    total_sources += len(result.sources)
                else:
                    failed_count += 1
            else:
                failed_count += 1

        execution_time = asyncio.get_event_loop().time() - start_time

        return ParallelSearchResults(
            query=query,
            results=search_results,
            successful_count=successful_count,
            failed_count=failed_count,
            total_sources=total_sources,
            execution_time=execution_time,
        )

    async def search_single(
        self,
        provider: LLMProvider,
        query: str,
        context: Optional[str] = None,
    ) -> SearchResult:
        """Execute search on a single provider.

        Args:
            provider: The LLM provider to use
            query: The search query
            context: Optional RAG context

        Returns:
            SearchResult from the provider
        """
        client = self._get_client(provider)
        return await self._search_with_retry(client, query, context)

    async def _search_with_retry(
        self,
        client,
        query: str,
        context: Optional[str],
        max_retries: int = 2,
    ) -> SearchResult:
        """Execute search with retry logic.

        Args:
            client: LLM client
            query: Search query
            context: Optional context
            max_retries: Maximum retry attempts

        Returns:
            SearchResult
        """
        last_error = None

        for attempt in range(max_retries + 1):
            try:
                result = await client.search(query, context)
                if result.is_successful:
                    return result
                # If not successful but no error, still return
                if not result.error:
                    return result
                last_error = result.error
            except Exception as e:
                last_error = str(e)
                if attempt < max_retries:
                    # Exponential backoff
                    await asyncio.sleep(2 ** attempt)
                    logger.warning(
                        f"Retry {attempt + 1} for {client.provider.value}: {e}"
                    )

        # Return error result after all retries failed
        return SearchResult(
            provider=client.provider,
            query=query,
            findings="",
            error=f"Failed after {max_retries + 1} attempts: {last_error}",
        )

    def _get_client(self, provider: LLMProvider):
        """Get client for a provider.

        Args:
            provider: LLM provider

        Returns:
            Client instance
        """
        if provider == LLMProvider.GEMINI:
            return self.gemini
        elif provider == LLMProvider.CLAUDE:
            return self.claude
        elif provider == LLMProvider.GROK:
            return self.grok
        else:
            raise ValueError(f"Unknown provider: {provider}")

    async def search_with_fallback(
        self,
        query: str,
        context: Optional[str] = None,
        primary_provider: LLMProvider = LLMProvider.CLAUDE,
    ) -> SearchResult:
        """Search with primary provider, falling back to others on failure.

        Args:
            query: Search query
            context: Optional context
            primary_provider: Primary provider to try first

        Returns:
            SearchResult from successful provider
        """
        # Define fallback order
        fallback_order = {
            LLMProvider.CLAUDE: [LLMProvider.GEMINI, LLMProvider.GROK],
            LLMProvider.GEMINI: [LLMProvider.CLAUDE, LLMProvider.GROK],
            LLMProvider.GROK: [LLMProvider.CLAUDE, LLMProvider.GEMINI],
        }

        providers_to_try = [primary_provider] + fallback_order.get(
            primary_provider, [LLMProvider.CLAUDE, LLMProvider.GEMINI]
        )

        for provider in providers_to_try:
            result = await self.search_single(provider, query, context)
            if result.is_successful:
                return result
            logger.warning(f"Fallback from {provider.value}: {result.error}")

        # Return last error result
        return result
