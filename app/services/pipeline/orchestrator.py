"""
Research Orchestrator - Coordinates the full research pipeline.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, AsyncGenerator
from datetime import datetime
from enum import Enum

from app.services.llm.gemini import GeminiClient
from app.services.llm.claude import ClaudeClient
from app.services.llm.grok import GrokClient
from app.services.pipeline.query_analyzer import QueryAnalyzer, QueryType, QueryAnalysis
from app.services.pipeline.clarification import ClarificationHandler, ClarificationRequest, ClarificationResponse
from app.services.pipeline.parallel_search import ParallelSearchExecutor, ParallelSearchResults
from app.services.pipeline.validation import ValidationStage, ValidationResult
from app.services.pipeline.synthesis import SynthesisStage, EnhancedSynthesis
from app.services.pipeline.review import ReviewStage, FinalOutput

logger = logging.getLogger(__name__)


class PipelineStage(str, Enum):
    """Stages in the research pipeline."""
    ANALYZING = "analyzing"
    CLARIFYING = "clarifying"
    RETRIEVING = "retrieving"      # RAG retrieval
    SEARCHING = "searching"        # Parallel search
    VALIDATING = "validating"
    SYNTHESIZING = "synthesizing"
    REVIEWING = "reviewing"
    COMPLETE = "complete"
    ERROR = "error"


@dataclass
class PipelineProgress:
    """Progress update from pipeline."""
    stage: PipelineStage
    message: str
    progress: float  # 0.0 to 1.0
    data: Optional[Dict[str, Any]] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ResearchRequest:
    """Request to the research pipeline."""
    query: str
    session_id: str
    case_id: Optional[str] = None
    chat_history: Optional[List[Dict[str, str]]] = None
    rag_context: Optional[str] = None


class ResearchOrchestrator:
    """Orchestrates the full legal research pipeline."""

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        claude_client: Optional[ClaudeClient] = None,
        grok_client: Optional[GrokClient] = None,
    ):
        """Initialize the orchestrator.

        Args:
            gemini_client: Gemini client
            claude_client: Claude client
            grok_client: Grok client
        """
        self.gemini = gemini_client or GeminiClient()
        self.claude = claude_client or ClaudeClient()
        self.grok = grok_client or GrokClient()

        # Initialize pipeline stages
        self.query_analyzer = QueryAnalyzer(self.gemini)
        self.clarification_handler = ClarificationHandler(self.gemini)
        self.parallel_search = ParallelSearchExecutor(self.gemini, self.claude, self.grok)
        self.validation = ValidationStage(self.gemini)
        self.synthesis = SynthesisStage(self.claude)
        self.review = ReviewStage(self.gemini, self.claude, self.grok)

    async def research(
        self,
        request: ResearchRequest,
    ) -> FinalOutput:
        """Execute the full research pipeline.

        Args:
            request: Research request

        Returns:
            FinalOutput with comprehensive research results
        """
        start_time = asyncio.get_event_loop().time()

        # Stage 1: Analyze query
        analysis = await self.query_analyzer.analyze(
            request.query,
            request.rag_context,
            request.chat_history,
        )

        # Check if clarification needed
        if analysis.query_type == QueryType.CLARIFY:
            raise ClarificationNeeded(
                await self.clarification_handler.request_clarification(
                    request.session_id,
                    request.query,
                    analysis,
                )
            )

        # Use refined query
        query = analysis.refined_query or request.query

        # Stage 2: Parallel search
        search_results = await self.parallel_search.search_all(
            query,
            request.rag_context,
        )

        # Stage 3: Validation
        validation_result = await self.validation.validate(search_results)

        # Stage 4: Synthesis
        enhanced_synthesis = await self.synthesis.synthesize(
            search_results,
            validation_result,
            request.rag_context,
        )

        # Stage 5: Review and final verdict
        processing_time = asyncio.get_event_loop().time() - start_time
        final_output = await self.review.complete_review_cycle(
            query,
            enhanced_synthesis,
            processing_time,
        )

        return final_output

    async def research_stream(
        self,
        request: ResearchRequest,
    ) -> AsyncGenerator[PipelineProgress, None]:
        """Execute research pipeline with streaming progress updates.

        Args:
            request: Research request

        Yields:
            PipelineProgress updates
        """
        start_time = asyncio.get_event_loop().time()

        try:
            # Stage 1: Analyze
            yield PipelineProgress(
                stage=PipelineStage.ANALYZING,
                message="Analyzing your legal question...",
                progress=0.1,
            )

            analysis = await self.query_analyzer.analyze(
                request.query,
                request.rag_context,
                request.chat_history,
            )

            # Check for clarification
            if analysis.query_type == QueryType.CLARIFY:
                clarification = await self.clarification_handler.request_clarification(
                    request.session_id,
                    request.query,
                    analysis,
                )
                yield PipelineProgress(
                    stage=PipelineStage.CLARIFYING,
                    message="Need more information to proceed",
                    progress=0.15,
                    data={
                        "clarification_needed": True,
                        "questions": clarification.questions,
                        "options": clarification.options,
                    },
                )
                return

            query = analysis.refined_query or request.query

            yield PipelineProgress(
                stage=PipelineStage.ANALYZING,
                message=f"Query analyzed: {', '.join(analysis.legal_areas) or 'General legal research'}",
                progress=0.2,
                data={
                    "query_type": analysis.query_type.value,
                    "key_concepts": analysis.key_concepts,
                },
            )

            # Stage 2: Search
            yield PipelineProgress(
                stage=PipelineStage.SEARCHING,
                message="Searching legal databases with Gemini, Claude, and Grok...",
                progress=0.3,
            )

            search_results = await self.parallel_search.search_all(
                query,
                request.rag_context,
            )

            yield PipelineProgress(
                stage=PipelineStage.SEARCHING,
                message=f"Found {search_results.total_sources} sources from {search_results.successful_count} providers",
                progress=0.5,
                data={
                    "sources_count": search_results.total_sources,
                    "providers_succeeded": search_results.successful_count,
                },
            )

            # Stage 3: Validate
            yield PipelineProgress(
                stage=PipelineStage.VALIDATING,
                message="Cross-validating findings...",
                progress=0.6,
            )

            validation_result = await self.validation.validate(search_results)

            yield PipelineProgress(
                stage=PipelineStage.VALIDATING,
                message=f"Validation complete: {len(validation_result.consensus_findings)} consensus points",
                progress=0.7,
                data={
                    "is_valid": validation_result.is_valid,
                    "issues_count": validation_result.issue_count,
                },
            )

            # Stage 4: Synthesize
            yield PipelineProgress(
                stage=PipelineStage.SYNTHESIZING,
                message="Synthesizing findings with Claude...",
                progress=0.75,
            )

            enhanced_synthesis = await self.synthesis.synthesize(
                search_results,
                validation_result,
                request.rag_context,
            )

            yield PipelineProgress(
                stage=PipelineStage.SYNTHESIZING,
                message="Synthesis complete",
                progress=0.85,
                data={
                    "key_points_count": len(enhanced_synthesis.key_points),
                },
            )

            # Stage 5: Review
            yield PipelineProgress(
                stage=PipelineStage.REVIEWING,
                message="All models reviewing for accuracy...",
                progress=0.9,
            )

            processing_time = asyncio.get_event_loop().time() - start_time
            final_output = await self.review.complete_review_cycle(
                query,
                enhanced_synthesis,
                processing_time,
            )

            # Complete
            yield PipelineProgress(
                stage=PipelineStage.COMPLETE,
                message="Research complete",
                progress=1.0,
                data=final_output.to_dict(),
            )

        except ClarificationNeeded as e:
            yield PipelineProgress(
                stage=PipelineStage.CLARIFYING,
                message="Clarification needed",
                progress=0.15,
                data={
                    "clarification_needed": True,
                    "questions": e.request.questions,
                    "options": e.request.options,
                },
            )

        except Exception as e:
            logger.error(f"Pipeline error: {e}")
            yield PipelineProgress(
                stage=PipelineStage.ERROR,
                message=str(e),
                progress=0.0,
                data={"error": str(e)},
            )

    async def continue_with_clarification(
        self,
        response: ClarificationResponse,
    ) -> FinalOutput:
        """Continue research after clarification.

        Args:
            response: User's clarification response

        Returns:
            FinalOutput with research results
        """
        # Incorporate clarification into refined query
        refined_query = await self.clarification_handler.incorporate_clarification(response)

        # Clear the pending clarification
        self.clarification_handler.clear_clarification(response.session_id)

        # Continue with research
        return await self.research(ResearchRequest(
            query=refined_query,
            session_id=response.session_id,
            rag_context=response.additional_context,
        ))

    async def simple_query(
        self,
        query: str,
        context: Optional[str] = None,
    ) -> str:
        """Handle a simple query without full pipeline.

        Args:
            query: Simple query
            context: Optional context

        Returns:
            Quick answer string
        """
        # Use Claude for simple queries
        result = await self.claude.search(query, context)

        if result.is_successful:
            return result.findings
        else:
            return f"Unable to answer: {result.error}"


class ClarificationNeeded(Exception):
    """Exception raised when clarification is needed."""

    def __init__(self, request: ClarificationRequest):
        self.request = request
        super().__init__("Clarification needed before proceeding")
