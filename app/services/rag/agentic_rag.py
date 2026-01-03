"""
Agentic RAG - Iterative reasoning loop with retrieval validation.

Implements a THINK-SEARCH-VALIDATE loop that iteratively gathers evidence
until the question is answered, with validation at each step.

Unlike fixed pipelines, this approach:
- Decomposes complex questions into subquestions
- Validates each retrieval step
- Tracks full reasoning trace for explainability
- Stops early when sufficient evidence is gathered
"""

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import AsyncGenerator, Dict, List, Optional, Any
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.services.llm.gemini import GeminiClient, TokenUsageInfo
from app.services.rag.retriever import DocumentRetriever, RetrievedChunk
from app.services.rag.enterprise_retriever import EnterpriseRetriever, PipelineTrace
from app.services.rag.agentic_prompts import (
    THINK_PROMPT,
    VALIDATE_PROMPT,
    SYNTHESIZE_PROMPT,
    PLAN_HYPOTHESIS_PROMPT,
    COMPLETION_CHECK_PROMPT,
)

logger = logging.getLogger(__name__)


class AgentAction(str, Enum):
    """Actions the agent can take after thinking."""
    SEARCH = "search"           # Execute RAG search for more evidence
    SEARCH_IN_FILE = "search_in_file"  # Search within a specific file
    ANSWER = "answer"           # Ready to synthesize final answer
    CLARIFY = "clarify"         # Need user clarification (ambiguous question)


class SearchStepStatus(str, Enum):
    """Status of a search step in the hypothesis."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ADAPTED = "adapted"  # Step was modified due to failure


class SearchStepType(str, Enum):
    """Type of search for a hypothesis step."""
    ENTITY = "entity"       # Entity-focused search (find document by entities)
    SEMANTIC = "semantic"   # General semantic search
    IN_FILE = "in_file"     # Search within a specific file
    KEYWORD = "keyword"     # Keyword/BM25 search


class AgenticEventType(str, Enum):
    """Event types for streaming updates."""
    THINKING = "thinking"
    SEARCHING = "searching"
    VALIDATING = "validating"
    SYNTHESIZING = "synthesizing"
    COMPLETE = "complete"
    ERROR = "error"


# ─────────────────────────────────────────────────────────────────────────────
# Pydantic Models for Structured LLM Output
# ─────────────────────────────────────────────────────────────────────────────


class ThinkResult(BaseModel):
    """Structured output from THINK step."""
    thought: str = Field(..., description="Reasoning about what's needed next")
    subquestion: str = Field(..., description="Specific sub-question to answer")
    action: AgentAction = Field(..., description="What to do next")
    search_query: Optional[str] = Field(None, description="Query if action is SEARCH")
    target_file: Optional[str] = Field(None, description="File to search in if action is SEARCH_IN_FILE")
    confidence: float = Field(0.0, description="Confidence we can answer (0-1)")
    gaps_remaining: List[str] = Field(default_factory=list, description="What info is still missing")
    # Hypothesis tracking
    hypothesis_step: Optional[str] = Field(None, description="Which hypothesis step (A, B, C)")
    step_result: Optional[str] = Field(None, description="succeeded, failed, pending")
    adaptation: Optional[str] = Field(None, description="How to adapt if step failed")


class EvidenceCitation(BaseModel):
    """Citation linking an answer to specific documents."""
    answer: str = Field(..., description="The key finding/answer")
    doc_numbers: List[int] = Field(default_factory=list, description="Which document numbers (1-indexed)")
    reasoning: str = Field("", description="Why this answers the question")


class ValidateResult(BaseModel):
    """Structured output from VALIDATE step."""
    is_sufficient: bool = Field(..., description="Does evidence answer the subquestion?")
    answers_found: List[str] = Field(default_factory=list, description="Key answers extracted")
    evidence_citations: List[EvidenceCitation] = Field(default_factory=list, description="Which docs provided each answer")
    missing_info: List[str] = Field(default_factory=list, description="What's still missing")
    confidence: float = Field(0.0, description="Confidence in the evidence")


class SourceCitation(BaseModel):
    """A citation to a specific numbered source in the synthesis."""
    source_index: int = Field(..., description="1-indexed reference to the evidence document")
    reasoning: str = Field(..., description="Brief explanation of what information came from this source")


class SynthesisResponse(BaseModel):
    """Structured output from SYNTHESIZE step."""
    answer: str = Field(..., description="The comprehensive answer to the question")
    citations: List[SourceCitation] = Field(default_factory=list, description="List of sources cited in the answer")


class SuggestedStep(BaseModel):
    """A suggested new step for the hypothesis."""
    id: str = Field(..., description="Step ID like 'D'")
    description: str = Field(..., description="What this step will search for")
    search_type: str = Field(..., description="entity, in_file, semantic, or keyword")
    query_hint: Optional[str] = Field(None, description="Suggested search terms")


class CompletionCheckResult(BaseModel):
    """Structured output from COMPLETION_CHECK step."""
    decision: str = Field(..., description="'answer' or 'search_more'")
    reasoning: str = Field(..., description="Why we can/cannot answer yet")
    missing_info: Optional[List[str]] = Field(None, description="What's still needed")
    suggested_step: Optional[SuggestedStep] = Field(None, description="New step if search_more")


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes for State Tracking
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class RetrievedEvidence:
    """Evidence retrieved from documents."""
    content: str
    source: str  # file_name
    file_id: Optional[str] = None
    chunk_index: Optional[int] = None
    page_number: Optional[int] = None
    section: Optional[str] = None
    relevance_score: float = 0.0
    answers_subquestion: Optional[str] = None  # Which subquestion this addresses
    chunk_id: Optional[str] = None
    start_char: Optional[int] = None  # Character position in source file
    end_char: Optional[int] = None    # Character position in source file


@dataclass
class SearchStep:
    """A single step in the search hypothesis."""
    id: str                                    # "A", "B", "C", "B'" for adaptations
    description: str                           # "Find Michaels-AcquireCo agreement"
    search_type: SearchStepType                # Type of search to perform
    query_hint: Optional[str] = None           # Suggested search terms
    target_file: Optional[str] = None          # File to search in (for IN_FILE)
    status: SearchStepStatus = SearchStepStatus.PENDING
    result_summary: Optional[str] = None       # "Found Michaels doc" or "Wrong section"
    matched_files: List[str] = field(default_factory=list)  # Files found by this step


@dataclass
class SearchHypothesis:
    """The planned search strategy for answering a question."""
    original_question: str
    steps: List[SearchStep] = field(default_factory=list)
    current_step_id: str = "A"                 # Which step we're on
    adaptations: List[str] = field(default_factory=list)  # Log of changes made

    def get_current_step(self) -> Optional[SearchStep]:
        """Get the current step being executed."""
        for step in self.steps:
            if step.id == self.current_step_id:
                return step
        return None

    def get_next_pending_step(self) -> Optional[SearchStep]:
        """Get the next pending step after current."""
        found_current = False
        for step in self.steps:
            if step.id == self.current_step_id:
                found_current = True
                continue
            if found_current and step.status == SearchStepStatus.PENDING:
                return step
        return None

    def format_status(self) -> str:
        """Format hypothesis status for prompt."""
        lines = []
        for step in self.steps:
            status_icon = {
                SearchStepStatus.PENDING: "⏳",
                SearchStepStatus.IN_PROGRESS: "🔄",
                SearchStepStatus.SUCCEEDED: "✓",
                SearchStepStatus.FAILED: "✗",
                SearchStepStatus.ADAPTED: "↪",
            }.get(step.status, "?")
            current = " ← CURRENT" if step.id == self.current_step_id else ""
            result = f" - {step.result_summary}" if step.result_summary else ""
            lines.append(f"  {status_icon} Step {step.id}: {step.description}{result}{current}")
        return "\n".join(lines)

    def all_steps_complete(self) -> bool:
        """Check if all hypothesis steps have succeeded."""
        return all(
            step.status == SearchStepStatus.SUCCEEDED
            for step in self.steps
        )

    def add_step(self, step_data: "SuggestedStep") -> None:
        """Add a new step to the hypothesis from a SuggestedStep.

        Args:
            step_data: SuggestedStep with id, description, search_type, query_hint
        """
        # Convert search_type string to enum
        step_type = SearchStepType.SEMANTIC  # default
        type_str = step_data.search_type.lower()
        if type_str == "entity":
            step_type = SearchStepType.ENTITY
        elif type_str == "in_file":
            step_type = SearchStepType.IN_FILE
        elif type_str == "keyword":
            step_type = SearchStepType.KEYWORD

        new_step = SearchStep(
            id=step_data.id,
            description=step_data.description,
            search_type=step_type,
            query_hint=step_data.query_hint,
            status=SearchStepStatus.PENDING,
        )
        self.steps.append(new_step)
        # Set current step to the new step
        self.current_step_id = step_data.id


@dataclass
class TokenUsage:
    """Token usage tracking for cost calculation."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    thinking_tokens: int = 0  # For thinking models like Gemini 2.5 Flash
    total_tokens: int = 0

    def add(self, prompt: int = 0, completion: int = 0, thinking: int = 0):
        """Add token counts from an API call."""
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.thinking_tokens += thinking
        self.total_tokens += prompt + completion + thinking


@dataclass
class ThinkingStep:
    """A single iteration in the thinking loop."""
    step_number: int
    thought: str
    subquestion: str
    action: AgentAction
    search_query: Optional[str] = None
    retrieved: List[RetrievedEvidence] = field(default_factory=list)
    selected_evidence: List[RetrievedEvidence] = field(default_factory=list)
    validation: Optional[ValidateResult] = None
    gaps_remaining: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    pipeline_trace: Optional[PipelineTrace] = None  # Full search trace for debugging
    hypothesis_step_id: Optional[str] = None  # Which hypothesis step this corresponds to


@dataclass
class AgentState:
    """Complete state of the agentic RAG process."""
    original_question: str
    thinking_steps: List[ThinkingStep] = field(default_factory=list)
    all_evidence: List[RetrievedEvidence] = field(default_factory=list)
    answered_subquestions: List[str] = field(default_factory=list)
    is_complete: bool = False
    final_answer: Optional[str] = None
    confidence: float = 0.0
    total_searches: int = 0
    processing_time_ms: int = 0
    # Hypothesis-driven search
    hypothesis: Optional[SearchHypothesis] = None
    # Token usage tracking
    token_usage: TokenUsage = field(default_factory=TokenUsage)
    # Cited source indices (1-indexed) from synthesis
    cited_indices: List[int] = field(default_factory=list)


@dataclass
class AgenticEvent:
    """Event for streaming updates to client."""
    event_type: AgenticEventType
    data: Dict[str, Any]
    step_number: int = 0
    timestamp: datetime = field(default_factory=datetime.utcnow)


# ─────────────────────────────────────────────────────────────────────────────
# Main Agentic RAG Class
# ─────────────────────────────────────────────────────────────────────────────


class AgenticRAG:
    """
    Agentic RAG system that implements THINK-SEARCH-VALIDATE loop.

    Unlike fixed pipelines, this iteratively reasons about what
    information is needed and validates retrieved evidence.

    Flow:
        1. THINK: Analyze what info is needed, decide action
        2. SEARCH: If needed, execute RAG retrieval
        3. VALIDATE: Check if retrieved evidence answers the subquestion
        4. REPEAT: Loop until ready to answer or max iterations
        5. SYNTHESIZE: Generate final answer with citations
    """

    def __init__(
        self,
        gemini_client: Optional[GeminiClient] = None,
        retriever: Optional[DocumentRetriever] = None,
        enterprise_retriever: Optional[EnterpriseRetriever] = None,
        max_iterations: int = 5,
        use_enterprise_retrieval: bool = True,
        min_confidence_to_answer: float = 0.7,
        search_top_k: int = 10,
        validation_top_k: Optional[int] = None,
    ):
        """Initialize the Agentic RAG service.

        Args:
            gemini_client: Gemini client for THINK/VALIDATE/SYNTHESIZE
            retriever: Basic document retriever (fallback)
            enterprise_retriever: Enterprise retriever with HyDE, reranking
            max_iterations: Maximum THINK-SEARCH-VALIDATE iterations
            use_enterprise_retrieval: Use enterprise retriever vs basic
            min_confidence_to_answer: Minimum confidence to stop early
            search_top_k: Number of results per search
            validation_top_k: Evidence items to pass into VALIDATE
        """
        self.gemini = gemini_client or GeminiClient()
        self.retriever = retriever
        self.enterprise_retriever = enterprise_retriever
        self.max_iterations = max_iterations
        self.use_enterprise = use_enterprise_retrieval and enterprise_retriever is not None
        self.min_confidence = min_confidence_to_answer
        self.search_top_k = search_top_k
        self.validation_top_k = (
            validation_top_k
            if validation_top_k is not None
            else settings.AGENTIC_RAG_VALIDATION_TOP_K
        )

    async def process(
        self,
        question: str,
        case_id: UUID,
        db: AsyncSession,
        chat_history: Optional[List[Dict]] = None,
    ) -> AgentState:
        """Execute the agentic RAG loop (non-streaming).

        Args:
            question: User's legal question
            case_id: Case ID for document retrieval
            db: Database session
            chat_history: Optional conversation history

        Returns:
            AgentState with final answer and reasoning trace
        """
        start_time = time.time()
        state = AgentState(original_question=question)

        # PLAN: Create search hypothesis upfront
        logger.info("Creating search hypothesis...")
        state.hypothesis = await self._plan_hypothesis(question, state)
        logger.info(f"Hypothesis:\n{state.hypothesis.format_status()}")

        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"Agentic RAG iteration {iteration}/{self.max_iterations}")

            # THINK: Analyze what's needed
            think_result = await self._think(state)

            step = ThinkingStep(
                step_number=iteration,
                thought=think_result.thought,
                subquestion=think_result.subquestion,
                action=think_result.action,
                search_query=think_result.search_query,
                gaps_remaining=think_result.gaps_remaining,
            )

            logger.info(f"THINK result: action={think_result.action}, confidence={think_result.confidence:.2f}")

            # Check if ready to answer
            if think_result.action == AgentAction.ANSWER:
                state.thinking_steps.append(step)
                state.confidence = think_result.confidence
                break

            # Check if clarification needed
            if think_result.action == AgentAction.CLARIFY:
                state.thinking_steps.append(step)
                state.is_complete = False
                # Return early - caller should handle clarification
                state.final_answer = f"I need clarification: {think_result.subquestion}"
                state.processing_time_ms = int((time.time() - start_time) * 1000)
                return state

            # Track which hypothesis step this is
            current_hyp_step_id = think_result.hypothesis_step
            if not current_hyp_step_id and state.hypothesis:
                current_hyp_step_id = state.hypothesis.current_step_id
            step.hypothesis_step_id = current_hyp_step_id

            # SEARCH: Execute retrieval (regular or in-file)
            if think_result.action in (AgentAction.SEARCH, AgentAction.SEARCH_IN_FILE):
                target_file = think_result.target_file if think_result.action == AgentAction.SEARCH_IN_FILE else None

                if target_file:
                    logger.info(f"SEARCH_IN_FILE: {think_result.search_query} in {target_file}")
                    evidence = await self._search_in_file(
                        query=think_result.search_query,
                        case_id=case_id,
                        db=db,
                        target_file=target_file,
                    )
                else:
                    logger.info(f"SEARCH: {think_result.search_query}")
                    evidence = await self._search(
                        query=think_result.search_query,
                        case_id=case_id,
                        db=db,
                    )

                # Tag evidence with the subquestion it addresses
                for e in evidence:
                    e.answers_subquestion = think_result.subquestion

                step.retrieved = evidence
                state.all_evidence.extend(evidence)
                state.total_searches += 1

                # Get matched files for hypothesis update
                matched_files = list(set(e.source for e in evidence))
                logger.info(f"SEARCH returned {len(evidence)} evidence chunks")
                logger.info(f"SEARCH sources: {matched_files}")

                # VALIDATE: Check if evidence answers the subquestion
                validation = None
                if evidence:
                    validation = await self._validate(
                        subquestion=think_result.subquestion,
                        search_query=think_result.search_query,
                        evidence=evidence,
                        state=state,
                    )
                    step.validation = validation
                    step.selected_evidence = self._select_evidence_from_citations(evidence, validation)

                    logger.info(f"VALIDATE: sufficient={validation.is_sufficient}, confidence={validation.confidence:.2f}")
                    logger.info(f"VALIDATE answers_found: {validation.answers_found[:3] if validation.answers_found else 'None'}")
                    if validation.evidence_citations:
                        for cit in validation.evidence_citations[:3]:
                            logger.info(f"VALIDATE citation: Doc {cit.doc_numbers} -> {cit.answer[:80]}...")
                            logger.info(f"  Reasoning: {cit.reasoning[:100]}...")
                    if validation.missing_info:
                        logger.info(f"VALIDATE missing_info: {validation.missing_info[:3]}")

                    # Track answered subquestions
                    if validation.is_sufficient:
                        state.answered_subquestions.append(think_result.subquestion)
                        # Remove answered gaps
                        step.gaps_remaining = [
                            g for g in think_result.gaps_remaining
                            if not any(ans.lower() in g.lower() for ans in validation.answers_found)
                        ]

                # UPDATE HYPOTHESIS after search
                if state.hypothesis and current_hyp_step_id:
                    search_succeeded = validation is not None and validation.is_sufficient
                    result_summary = (
                        f"Found {len(evidence)} chunks from {len(matched_files)} files"
                        if evidence else "No results"
                    )
                    if validation and validation.answers_found:
                        result_summary += f": {validation.answers_found[0][:50]}..."

                    self._update_hypothesis_after_search(
                        hypothesis=state.hypothesis,
                        step_id=current_hyp_step_id,
                        success=search_succeeded,
                        result_summary=result_summary,
                        matched_files=matched_files,
                    )

                    # Log updated hypothesis status
                    logger.info(f"Hypothesis status:\n{state.hypothesis.format_status()}")

                    # Handle adaptation if step failed and agent suggested one
                    if not search_succeeded and think_result.adaptation:
                        self._adapt_hypothesis(
                            hypothesis=state.hypothesis,
                            failed_step_id=current_hyp_step_id,
                            reason=think_result.adaptation,
                            new_query_hint=think_result.search_query,
                        )
                        logger.info(f"Adapted hypothesis:\n{state.hypothesis.format_status()}")

            state.thinking_steps.append(step)

            # COMPLETION CHECK: After all hypothesis steps are done
            if state.hypothesis and state.hypothesis.all_steps_complete():
                logger.info("All hypothesis steps complete - running completion check")
                completion = await self._completion_check(state)

                if completion.decision == "answer":
                    logger.info(f"COMPLETION_CHECK: Ready to answer - {completion.reasoning}")
                    break
                else:
                    # Need more information
                    logger.info(f"COMPLETION_CHECK: Need more info - {completion.reasoning}")
                    if completion.missing_info:
                        logger.info(f"Missing: {completion.missing_info}")

                    # Add suggested step if provided
                    if completion.suggested_step:
                        state.hypothesis.add_step(completion.suggested_step)
                        logger.info(f"Added step {completion.suggested_step.id}: {completion.suggested_step.description}")
                        logger.info(f"Updated hypothesis:\n{state.hypothesis.format_status()}")

        # SYNTHESIZE: Generate final answer
        logger.info("SYNTHESIZE: Generating final answer")
        state.final_answer = await self._synthesize(state)
        state.is_complete = True

        # Calculate overall confidence
        if not state.confidence:
            state.confidence = self._calculate_confidence(state)

        state.processing_time_ms = int((time.time() - start_time) * 1000)

        logger.info(f"Agentic RAG complete: {state.total_searches} searches, "
                   f"{len(state.thinking_steps)} iterations, "
                   f"confidence={state.confidence:.2f}")

        return state

    async def process_with_trace(
        self,
        question: str,
        case_id: UUID,
        db: AsyncSession,
        chat_history: Optional[List[Dict]] = None,
    ) -> AgentState:
        """Execute agentic RAG with full pipeline traces at each step.

        Like process(), but captures detailed PipelineTrace for each search
        and stores it in ThinkingStep.pipeline_trace for analysis.

        Args:
            question: User's legal question
            case_id: Case ID for document retrieval
            db: Database session
            chat_history: Optional conversation history

        Returns:
            AgentState with thinking_steps containing pipeline_trace for each search
        """
        start_time = time.time()
        state = AgentState(original_question=question)

        for iteration in range(1, self.max_iterations + 1):
            logger.info(f"Agentic RAG (traced) iteration {iteration}/{self.max_iterations}")

            # THINK: Analyze what's needed
            think_result = await self._think(state)

            step = ThinkingStep(
                step_number=iteration,
                thought=think_result.thought,
                subquestion=think_result.subquestion,
                action=think_result.action,
                search_query=think_result.search_query,
                gaps_remaining=think_result.gaps_remaining,
            )

            logger.info(f"THINK result: action={think_result.action}, confidence={think_result.confidence:.2f}")

            # Check if ready to answer
            if think_result.action == AgentAction.ANSWER:
                state.thinking_steps.append(step)
                state.confidence = think_result.confidence
                break

            # Check if clarification needed
            if think_result.action == AgentAction.CLARIFY:
                state.thinking_steps.append(step)
                state.is_complete = False
                state.final_answer = f"I need clarification: {think_result.subquestion}"
                state.processing_time_ms = int((time.time() - start_time) * 1000)
                return state

            # SEARCH WITH TRACE
            if think_result.action == AgentAction.SEARCH:
                logger.info(f"SEARCH (traced): {think_result.search_query}")
                evidence, trace = await self._search_with_trace(
                    query=think_result.search_query,
                    case_id=case_id,
                    db=db,
                )

                # Tag evidence with the subquestion it addresses
                for e in evidence:
                    e.answers_subquestion = think_result.subquestion

                step.retrieved = evidence
                step.pipeline_trace = trace  # Store the full trace
                state.all_evidence.extend(evidence)
                state.total_searches += 1

                logger.info(f"SEARCH returned {len(evidence)} evidence chunks")
                logger.info(f"SEARCH sources: {[e.source for e in evidence]}")

                # VALIDATE: Check if evidence answers the subquestion
                if evidence:
                    validation = await self._validate(
                        subquestion=think_result.subquestion,
                        search_query=think_result.search_query,
                        evidence=evidence,
                        state=state,
                    )
                    step.validation = validation

                    logger.info(f"VALIDATE: sufficient={validation.is_sufficient}, confidence={validation.confidence:.2f}")
                    logger.info(f"VALIDATE answers_found: {validation.answers_found[:3] if validation.answers_found else 'None'}")

                    # Track answered subquestions
                    if validation.is_sufficient:
                        state.answered_subquestions.append(think_result.subquestion)
                        step.gaps_remaining = [
                            g for g in think_result.gaps_remaining
                            if not any(ans.lower() in g.lower() for ans in validation.answers_found)
                        ]

            state.thinking_steps.append(step)

        # SYNTHESIZE: Generate final answer
        logger.info("SYNTHESIZE: Generating final answer")
        state.final_answer = await self._synthesize(state)
        state.is_complete = True

        # Calculate overall confidence
        if not state.confidence:
            state.confidence = self._calculate_confidence(state)

        state.processing_time_ms = int((time.time() - start_time) * 1000)

        logger.info(f"Agentic RAG (traced) complete: {state.total_searches} searches, "
                   f"{len(state.thinking_steps)} iterations, "
                   f"confidence={state.confidence:.2f}")

        return state

    async def process_stream(
        self,
        question: str,
        case_id: UUID,
        db: AsyncSession,
        chat_history: Optional[List[Dict]] = None,
    ) -> AsyncGenerator[AgenticEvent, None]:
        """Execute agentic RAG with streaming events.

        Yields AgenticEvent objects for real-time UI updates.
        Now includes hypothesis-driven search with SEARCH_IN_FILE support.
        """
        start_time = time.time()
        state = AgentState(original_question=question)

        # PLAN: Create search hypothesis upfront
        logger.info("Creating search hypothesis...")
        state.hypothesis = await self._plan_hypothesis(question, state)
        logger.info(f"Hypothesis:\n{state.hypothesis.format_status()}")

        for iteration in range(1, self.max_iterations + 1):
            # Emit THINKING event (start)
            yield AgenticEvent(
                event_type=AgenticEventType.THINKING,
                data={"message": f"Analyzing what information is needed (step {iteration})..."},
                step_number=iteration,
            )

            # THINK
            think_result = await self._think(state)

            # Emit THINKING event (result)
            yield AgenticEvent(
                event_type=AgenticEventType.THINKING,
                data={
                    "thought": think_result.thought,
                    "subquestion": think_result.subquestion,
                    "action": think_result.action.value,
                    "search_query": think_result.search_query,
                    "target_file": think_result.target_file,
                    "confidence": think_result.confidence,
                    "gaps": think_result.gaps_remaining,
                    "hypothesis_step": think_result.hypothesis_step,
                },
                step_number=iteration,
            )

            step = ThinkingStep(
                step_number=iteration,
                thought=think_result.thought,
                subquestion=think_result.subquestion,
                action=think_result.action,
                search_query=think_result.search_query,
                gaps_remaining=think_result.gaps_remaining,
            )

            # Check if ready to answer
            if think_result.action == AgentAction.ANSWER:
                state.thinking_steps.append(step)
                state.confidence = think_result.confidence
                break

            # Check if clarification needed
            if think_result.action == AgentAction.CLARIFY:
                state.thinking_steps.append(step)
                yield AgenticEvent(
                    event_type=AgenticEventType.COMPLETE,
                    data={
                        "needs_clarification": True,
                        "clarification_question": think_result.subquestion,
                    },
                    step_number=iteration,
                )
                return

            # Track which hypothesis step this is
            current_hyp_step_id = think_result.hypothesis_step
            if not current_hyp_step_id and state.hypothesis:
                current_hyp_step_id = state.hypothesis.current_step_id
            step.hypothesis_step_id = current_hyp_step_id

            # SEARCH or SEARCH_IN_FILE
            if think_result.action in (AgentAction.SEARCH, AgentAction.SEARCH_IN_FILE):
                target_file = think_result.target_file if think_result.action == AgentAction.SEARCH_IN_FILE else None

                # Emit SEARCHING event (start)
                search_msg = f"Searching: {think_result.search_query}"
                if target_file:
                    search_msg = f"Searching in {target_file}: {think_result.search_query}"

                yield AgenticEvent(
                    event_type=AgenticEventType.SEARCHING,
                    data={
                        "query": think_result.search_query,
                        "target_file": target_file,
                        "message": search_msg,
                    },
                    step_number=iteration,
                )

                # Execute search (regular or in-file)
                if target_file:
                    logger.info(f"SEARCH_IN_FILE: {think_result.search_query} in {target_file}")
                    evidence = await self._search_in_file(
                        query=think_result.search_query,
                        case_id=case_id,
                        db=db,
                        target_file=target_file,
                    )
                else:
                    logger.info(f"SEARCH: {think_result.search_query}")
                    evidence = await self._search(
                        query=think_result.search_query,
                        case_id=case_id,
                        db=db,
                    )

                for e in evidence:
                    e.answers_subquestion = think_result.subquestion

                step.retrieved = evidence
                state.all_evidence.extend(evidence)
                state.total_searches += 1

                # Get matched files for hypothesis update
                matched_files = list(set(e.source for e in evidence))

                # Emit SEARCHING event (results)
                yield AgenticEvent(
                    event_type=AgenticEventType.SEARCHING,
                    data={
                        "results_count": len(evidence),
                        "sources": [e.source for e in evidence],
                    },
                    step_number=iteration,
                )

                # VALIDATE
                validation = None
                if evidence:
                    yield AgenticEvent(
                        event_type=AgenticEventType.VALIDATING,
                        data={"message": "Validating retrieved evidence..."},
                        step_number=iteration,
                    )

                    validation = await self._validate(
                        subquestion=think_result.subquestion,
                        search_query=think_result.search_query,
                        evidence=evidence,
                        state=state,
                    )
                    step.validation = validation

                    yield AgenticEvent(
                        event_type=AgenticEventType.VALIDATING,
                        data={
                            "is_sufficient": validation.is_sufficient,
                            "confidence": validation.confidence,
                            "answers_found": validation.answers_found[:3],
                            "evidence_citations": [
                                {"answer": c.answer[:100], "doc_numbers": c.doc_numbers, "reasoning": c.reasoning[:100]}
                                for c in validation.evidence_citations[:3]
                            ] if validation.evidence_citations else [],
                        },
                        step_number=iteration,
                    )

                    if validation.is_sufficient:
                        state.answered_subquestions.append(think_result.subquestion)
                        # Remove answered gaps
                        step.gaps_remaining = [
                            g for g in think_result.gaps_remaining
                            if not any(ans.lower() in g.lower() for ans in validation.answers_found)
                        ]

                # UPDATE HYPOTHESIS after search
                if state.hypothesis and current_hyp_step_id:
                    search_succeeded = validation is not None and validation.is_sufficient
                    result_summary = (
                        f"Found {len(evidence)} chunks from {len(matched_files)} files"
                        if evidence else "No results"
                    )
                    if validation and validation.answers_found:
                        result_summary += f": {validation.answers_found[0][:50]}..."

                    self._update_hypothesis_after_search(
                        hypothesis=state.hypothesis,
                        step_id=current_hyp_step_id,
                        success=search_succeeded,
                        result_summary=result_summary,
                        matched_files=matched_files,
                    )

                    logger.info(f"Hypothesis status:\n{state.hypothesis.format_status()}")

                    # Handle adaptation if step failed and agent suggested one
                    if not search_succeeded and think_result.adaptation:
                        self._adapt_hypothesis(
                            hypothesis=state.hypothesis,
                            failed_step_id=current_hyp_step_id,
                            reason=think_result.adaptation,
                            new_query_hint=think_result.search_query,
                        )
                        logger.info(f"Adapted hypothesis:\n{state.hypothesis.format_status()}")

            state.thinking_steps.append(step)

            # COMPLETION CHECK: After all hypothesis steps are done
            if state.hypothesis and state.hypothesis.all_steps_complete():
                logger.info("All hypothesis steps complete - running completion check")
                completion = await self._completion_check(state)

                if completion.decision == "answer":
                    logger.info(f"COMPLETION_CHECK: Ready to answer - {completion.reasoning}")
                    break
                else:
                    # Need more information
                    logger.info(f"COMPLETION_CHECK: Need more info - {completion.reasoning}")
                    if completion.missing_info:
                        logger.info(f"Missing: {completion.missing_info}")

                    # Add suggested step if provided
                    if completion.suggested_step:
                        state.hypothesis.add_step(completion.suggested_step)
                        logger.info(f"Added step {completion.suggested_step.id}: {completion.suggested_step.description}")
                        logger.info(f"Updated hypothesis:\n{state.hypothesis.format_status()}")

        # SYNTHESIZE
        yield AgenticEvent(
            event_type=AgenticEventType.SYNTHESIZING,
            data={"message": "Synthesizing final answer from all evidence..."},
            step_number=len(state.thinking_steps),
        )

        state.final_answer = await self._synthesize(state)
        state.is_complete = True
        state.confidence = state.confidence or self._calculate_confidence(state)
        state.processing_time_ms = int((time.time() - start_time) * 1000)

        # Emit COMPLETE
        yield AgenticEvent(
            event_type=AgenticEventType.COMPLETE,
            data={
                "answer": state.final_answer,
                "confidence": state.confidence,
                "total_searches": state.total_searches,
                "iterations": len(state.thinking_steps),
                "processing_time_ms": state.processing_time_ms,
                "evidence_count": len(state.all_evidence),
                "evidence": [self._serialize_evidence(e) for e in state.all_evidence],
                "hypothesis": {
                    "original_question": state.hypothesis.original_question,
                    "current_step_id": state.hypothesis.current_step_id,
                    "adaptations": state.hypothesis.adaptations,
                    "steps": [
                        {
                            "id": step.id,
                            "description": step.description,
                            "search_type": step.search_type.value,
                            "query_hint": step.query_hint,
                            "target_file": step.target_file,
                            "status": step.status.value,
                            "result_summary": step.result_summary,
                            "matched_files": step.matched_files,
                        }
                        for step in state.hypothesis.steps
                    ],
                } if state.hypothesis else None,
                "reasoning_steps": [
                    {
                        "step": s.step_number,
                        "hypothesis_step_id": s.hypothesis_step_id,
                        "thought": s.thought,
                        "subquestion": s.subquestion,
                        "action": s.action.value,
                        "query": s.search_query,
                        "evidence_found": len(s.retrieved),
                        "retrieved_evidence": [self._serialize_evidence(e) for e in s.retrieved],
                        "selected_evidence": [self._serialize_evidence(e) for e in s.selected_evidence],
                        "validation": {
                            "sufficient": s.validation.is_sufficient,
                            "confidence": s.validation.confidence,
                            "answers_found": s.validation.answers_found,
                            "missing_info": s.validation.missing_info,
                            "evidence_citations": [
                                {
                                    "answer": c.answer,
                                    "doc_numbers": c.doc_numbers,
                                    "reasoning": c.reasoning,
                                }
                                for c in s.validation.evidence_citations
                            ],
                        } if s.validation else None,
                        "gaps_remaining": s.gaps_remaining,
                    }
                    for s in state.thinking_steps
                ],
            },
            step_number=len(state.thinking_steps),
        )

    async def _think(self, state: AgentState) -> ThinkResult:
        """Execute THINK step using Gemini structured output."""
        # Build evidence summary
        evidence_summary = self._format_evidence_summary(state.all_evidence)

        # Build answered subquestions list
        answered = "\n".join(f"- {sq}" for sq in state.answered_subquestions) or "None yet"

        # Build gaps list
        if state.thinking_steps:
            gaps = state.thinking_steps[-1].gaps_remaining
        else:
            gaps = ["Initial analysis - no information gathered yet"]

        # Build hypothesis status
        if state.hypothesis:
            hypothesis_status = state.hypothesis.format_status()
        else:
            hypothesis_status = "No hypothesis created yet."

        prompt = THINK_PROMPT.format(
            question=state.original_question,
            hypothesis_status=hypothesis_status,
            evidence_summary=evidence_summary or "No evidence gathered yet.",
            answered_subquestions=answered,
            gaps="\n".join(f"- {g}" for g in gaps) or "None identified yet.",
        )

        try:
            result, usage = await self.gemini.analyze_structured_with_usage(
                content=prompt,
                instructions="Analyze the question and determine the next action.",
                response_schema=ThinkResult,
            )
            # Track token usage
            state.token_usage.add(
                prompt=usage.prompt_tokens,
                completion=usage.completion_tokens,
                thinking=usage.thinking_tokens,
            )
            return result
        except Exception as e:
            logger.error(f"THINK step failed: {e}")
            # Return a default search action
            return ThinkResult(
                thought=f"Error in analysis: {e}. Will search for general information.",
                subquestion=state.original_question,
                action=AgentAction.SEARCH,
                search_query=state.original_question,
                confidence=0.0,
                gaps_remaining=["Unable to analyze - searching broadly"],
            )

    async def _plan_hypothesis(
        self,
        question: str,
        state: Optional[AgentState] = None,
    ) -> SearchHypothesis:
        """Create a search hypothesis for the question.

        This plans the search strategy upfront:
        - Step A: Usually entity search to find the right document
        - Step B: In-file search to find the right section
        - Step C: Further refinement if needed
        """
        prompt = PLAN_HYPOTHESIS_PROMPT.format(question=question)

        try:
            # Use analyze_json for flexible output (steps array)
            import json
            response, usage = await self.gemini.analyze_json_with_usage(
                content=prompt,
                instructions="Create a search hypothesis with 2-4 steps.",
            )
            # Track token usage if state provided
            if state:
                state.token_usage.add(
                    prompt=usage.prompt_tokens,
                    completion=usage.completion_tokens,
                    thinking=usage.thinking_tokens,
                )

            data = json.loads(response)
            steps = []

            for step_data in data.get("steps", []):
                step_type = SearchStepType.SEMANTIC  # default
                type_str = step_data.get("search_type", "semantic").lower()
                if type_str == "entity":
                    step_type = SearchStepType.ENTITY
                elif type_str == "in_file":
                    step_type = SearchStepType.IN_FILE
                elif type_str == "keyword":
                    step_type = SearchStepType.KEYWORD

                steps.append(SearchStep(
                    id=step_data.get("id", chr(65 + len(steps))),  # A, B, C...
                    description=step_data.get("description", "Search"),
                    search_type=step_type,
                    query_hint=step_data.get("query_hint"),
                    status=SearchStepStatus.PENDING,
                ))

            if not steps:
                # Fallback: create a simple entity search step
                steps = [
                    SearchStep(
                        id="A",
                        description="Search for relevant documents",
                        search_type=SearchStepType.ENTITY,
                        query_hint=question[:100],
                        status=SearchStepStatus.PENDING,
                    )
                ]

            hypothesis = SearchHypothesis(
                original_question=question,
                steps=steps,
                current_step_id=steps[0].id if steps else "A",
            )

            logger.info(f"Created search hypothesis with {len(steps)} steps")
            return hypothesis

        except Exception as e:
            logger.warning(f"Failed to plan hypothesis: {e}. Using default.")
            # Fallback hypothesis
            return SearchHypothesis(
                original_question=question,
                steps=[
                    SearchStep(
                        id="A",
                        description="Search for relevant documents",
                        search_type=SearchStepType.SEMANTIC,
                        query_hint=question[:100],
                        status=SearchStepStatus.PENDING,
                    )
                ],
                current_step_id="A",
            )

    async def _completion_check(self, state: AgentState) -> CompletionCheckResult:
        """Check if we have enough evidence to answer or need more searches.

        Called after all hypothesis steps are complete to decide whether to
        synthesize an answer or add more steps.

        Args:
            state: Current agent state with hypothesis, evidence, subquestions

        Returns:
            CompletionCheckResult with decision and optional suggested step
        """
        # Format hypothesis status
        hypothesis_status = state.hypothesis.format_status() if state.hypothesis else "No hypothesis"

        # Format evidence summary
        evidence_summary = self._format_evidence_summary(state.all_evidence)

        # Format answered subquestions
        answered = "\n".join(f"- {sq}" for sq in state.answered_subquestions) or "None"

        prompt = COMPLETION_CHECK_PROMPT.format(
            question=state.original_question,
            hypothesis_status=hypothesis_status,
            evidence_summary=evidence_summary or "No evidence gathered.",
            answered_subquestions=answered,
        )

        try:
            result, usage = await self.gemini.analyze_structured_with_usage(
                content=prompt,
                instructions="Decide whether we can answer the question or need more searches.",
                response_schema=CompletionCheckResult,
            )
            # Track token usage
            state.token_usage.add(
                prompt=usage.prompt_tokens,
                completion=usage.completion_tokens,
                thinking=usage.thinking_tokens,
            )
            return result
        except Exception as e:
            logger.error(f"COMPLETION_CHECK step failed: {e}")
            # Default to answering if check fails
            return CompletionCheckResult(
                decision="answer",
                reasoning=f"Completion check failed: {e}. Proceeding with synthesis.",
                missing_info=None,
                suggested_step=None,
            )

    def _update_hypothesis_after_search(
        self,
        hypothesis: SearchHypothesis,
        step_id: str,
        success: bool,
        result_summary: str,
        matched_files: List[str],
    ) -> None:
        """Update hypothesis after a search step completes."""
        for step in hypothesis.steps:
            if step.id == step_id:
                step.status = SearchStepStatus.SUCCEEDED if success else SearchStepStatus.FAILED
                step.result_summary = result_summary
                step.matched_files = matched_files

                # If entity search succeeded, set target file for next in_file steps
                if success and matched_files:
                    for next_step in hypothesis.steps:
                        if next_step.search_type == SearchStepType.IN_FILE and not next_step.target_file:
                            next_step.target_file = matched_files[0]
                            logger.info(f"Set target file for step {next_step.id}: {matched_files[0]}")

                # Move to next step
                next_step = hypothesis.get_next_pending_step()
                if next_step:
                    hypothesis.current_step_id = next_step.id
                break

    def _adapt_hypothesis(
        self,
        hypothesis: SearchHypothesis,
        failed_step_id: str,
        reason: str,
        new_query_hint: Optional[str] = None,
    ) -> None:
        """Adapt hypothesis when a step fails.

        Creates an alternative step (e.g., B' if B failed).
        """
        # Find the failed step
        failed_step = None
        for step in hypothesis.steps:
            if step.id == failed_step_id:
                failed_step = step
                break

        if not failed_step:
            return

        # Mark as adapted
        failed_step.status = SearchStepStatus.ADAPTED
        failed_step.result_summary = f"Adapted: {reason}"

        # Create alternative step
        new_id = f"{failed_step_id}'"
        alternative = SearchStep(
            id=new_id,
            description=f"Alternative: {reason}",
            search_type=failed_step.search_type,
            query_hint=new_query_hint or failed_step.query_hint,
            target_file=failed_step.target_file,
            status=SearchStepStatus.PENDING,
        )

        # Insert after the failed step
        idx = hypothesis.steps.index(failed_step)
        hypothesis.steps.insert(idx + 1, alternative)

        # Set current step to the alternative
        hypothesis.current_step_id = new_id
        hypothesis.adaptations.append(f"Step {failed_step_id} failed: {reason}. Added {new_id}")

        logger.info(f"Adapted hypothesis: added step {new_id}")

    def _select_evidence_from_citations(
        self,
        evidence: List[RetrievedEvidence],
        validation: Optional[ValidateResult],
    ) -> List[RetrievedEvidence]:
        """Return evidence items referenced by validation citations."""
        if not validation or not validation.evidence_citations:
            return []

        validation_evidence = evidence[: self.validation_top_k]
        selected_indices = set()
        for citation in validation.evidence_citations:
            for doc_num in citation.doc_numbers:
                idx = doc_num - 1
                if 0 <= idx < len(validation_evidence):
                    selected_indices.add(idx)

        return [validation_evidence[i] for i in sorted(selected_indices)]

    @staticmethod
    def _serialize_evidence(evidence: RetrievedEvidence) -> Dict[str, Any]:
        return {
            "content": evidence.content,
            "source": evidence.source,
            "file_id": evidence.file_id,
            "chunk_id": evidence.chunk_id,
            "chunk_index": evidence.chunk_index,
            "page_number": evidence.page_number,
            "section": evidence.section,
            "relevance_score": evidence.relevance_score,
            "answers_subquestion": evidence.answers_subquestion,
        }

    async def _search(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
    ) -> List[RetrievedEvidence]:
        """Execute search using configured retriever."""
        try:
            if self.use_enterprise and self.enterprise_retriever:
                result = await self.enterprise_retriever.search(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=self.search_top_k,
                    skip_query_planning=True,  # THINK step already did query formulation
                )
            elif self.retriever:
                result = await self.retriever.hybrid_retrieve(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=self.search_top_k,
                )
            else:
                # Create a basic retriever on-the-fly
                basic_retriever = DocumentRetriever(gemini_client=self.gemini)
                result = await basic_retriever.hybrid_retrieve(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=self.search_top_k,
                )

            # Convert to RetrievedEvidence
            evidence = []
            for chunk in result.chunks:
                evidence.append(RetrievedEvidence(
                    content=chunk.content,
                    source=chunk.file_name or "Unknown",
                    file_id=str(chunk.file_id) if chunk.file_id else None,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    relevance_score=float(chunk.similarity) if chunk.similarity else 0.0,
                    chunk_id=str(chunk.chunk_id),
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                ))

            return evidence

        except Exception as e:
            logger.error(f"SEARCH step failed: {e}")
            return []

    async def _search_in_file(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
        target_file: str,
    ) -> List[RetrievedEvidence]:
        """Execute search within a specific file.

        Args:
            query: Search query
            case_id: Case ID for document retrieval
            db: Database session
            target_file: Filename to search within

        Returns:
            List of evidence from the target file
        """
        try:
            if self.use_enterprise and self.enterprise_retriever:
                # Use enterprise retriever with file filter
                result = await self.enterprise_retriever.search_in_file(
                    query=query,
                    case_id=case_id,
                    db=db,
                    target_file=target_file,
                    top_k=self.search_top_k,
                )
            else:
                # Fallback: regular search + filter by file
                if self.retriever:
                    result = await self.retriever.hybrid_retrieve(
                        query=query,
                        case_id=case_id,
                        db=db,
                        top_k=self.search_top_k * 3,  # Get more, filter down
                    )
                else:
                    basic_retriever = DocumentRetriever(gemini_client=self.gemini)
                    result = await basic_retriever.hybrid_retrieve(
                        query=query,
                        case_id=case_id,
                        db=db,
                        top_k=self.search_top_k * 3,
                    )
                # Filter to target file
                result.chunks = [
                    c for c in result.chunks
                    if c.file_name and target_file.lower() in c.file_name.lower()
                ][:self.search_top_k]

            # Convert to RetrievedEvidence
            evidence = []
            for chunk in result.chunks:
                evidence.append(RetrievedEvidence(
                    content=chunk.content,
                    source=chunk.file_name or "Unknown",
                    file_id=str(chunk.file_id) if chunk.file_id else None,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    relevance_score=float(chunk.similarity) if chunk.similarity else 0.0,
                    chunk_id=str(chunk.chunk_id),
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                ))

            logger.info(f"SEARCH_IN_FILE '{target_file}' returned {len(evidence)} chunks")
            return evidence

        except Exception as e:
            logger.error(f"SEARCH_IN_FILE step failed: {e}")
            return []

    async def _search_with_trace(
        self,
        query: str,
        case_id: UUID,
        db: AsyncSession,
    ) -> tuple[List[RetrievedEvidence], Optional[PipelineTrace]]:
        """Execute search with full pipeline trace for debugging.

        Returns:
            Tuple of (evidence list, pipeline trace)
        """
        try:
            if self.use_enterprise and self.enterprise_retriever:
                result, trace = await self.enterprise_retriever.search_with_trace(
                    query=query,
                    case_id=case_id,
                    db=db,
                    top_k=self.search_top_k,
                )
            else:
                # Fallback to basic search (no trace available)
                if self.retriever:
                    result = await self.retriever.hybrid_retrieve(
                        query=query,
                        case_id=case_id,
                        db=db,
                        top_k=self.search_top_k,
                    )
                else:
                    basic_retriever = DocumentRetriever(gemini_client=self.gemini)
                    result = await basic_retriever.hybrid_retrieve(
                        query=query,
                        case_id=case_id,
                        db=db,
                        top_k=self.search_top_k,
                    )
                trace = None

            # Convert to RetrievedEvidence
            evidence = []
            for chunk in result.chunks:
                evidence.append(RetrievedEvidence(
                    content=chunk.content,
                    source=chunk.file_name or "Unknown",
                    file_id=str(chunk.file_id) if chunk.file_id else None,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    section=chunk.section,
                    relevance_score=float(chunk.similarity) if chunk.similarity else 0.0,
                    chunk_id=str(chunk.chunk_id),
                    start_char=chunk.start_char,
                    end_char=chunk.end_char,
                ))

            return evidence, trace

        except Exception as e:
            logger.error(f"SEARCH with trace failed: {e}")
            return [], None

    async def _validate(
        self,
        subquestion: str,
        search_query: str,
        evidence: List[RetrievedEvidence],
        state: Optional[AgentState] = None,
    ) -> ValidateResult:
        """Execute VALIDATE step using Gemini structured output."""
        # Format documents with numbers for citation tracking
        docs_parts = []
        for i, e in enumerate(evidence[: self.validation_top_k], 1):
            header = f"[Doc {i}] Source: {e.source}"
            if e.page_number:
                header += f", Page {e.page_number}"
            if e.section:
                header += f", Section: {e.section}"
            header += f", Relevance: {e.relevance_score:.2f}"
            docs_parts.append(f"{header}\n{e.content}")
        docs_text = "\n\n".join(docs_parts)

        prompt = VALIDATE_PROMPT.format(
            subquestion=subquestion,
            search_query=search_query,
            documents=docs_text or "No documents retrieved.",
        )

        try:
            result, usage = await self.gemini.analyze_structured_with_usage(
                content=prompt,
                instructions="Evaluate whether the documents answer the question.",
                response_schema=ValidateResult,
            )
            # Track token usage if state provided
            if state:
                state.token_usage.add(
                    prompt=usage.prompt_tokens,
                    completion=usage.completion_tokens,
                    thinking=usage.thinking_tokens,
                )
            return result
        except Exception as e:
            logger.error(f"VALIDATE step failed: {e}")
            # Return a conservative validation
            return ValidateResult(
                is_sufficient=False,
                answers_found=[],
                evidence_citations=[],
                missing_info=["Validation failed - unable to assess"],
                confidence=0.0,
            )

    async def _synthesize(self, state: AgentState) -> str:
        """Generate final answer using all gathered evidence."""
        # Format all evidence with numbered attribution for citation tracking
        numbered_evidence = []
        for i, e in enumerate(state.all_evidence, 1):
            source_info = f"[{i}] Source: {e.source}"
            if e.page_number:
                source_info += f", Page {e.page_number}"
            if e.section:
                source_info += f", Section: {e.section}"
            numbered_evidence.append(
                f"{source_info}\n(Addresses: {e.answers_subquestion or 'general'})\n{e.content}"
            )
        all_evidence_text = "\n\n".join(numbered_evidence)

        # Format reasoning trace
        reasoning_trace = "\n".join([
            f"Step {s.step_number}: {s.thought}\n"
            f"  -> Action: {s.action.value}"
            + (f" (searched: {s.search_query})" if s.search_query else "")
            + (f"\n  -> Found {len(s.retrieved)} results, "
               f"validation: {'sufficient' if s.validation and s.validation.is_sufficient else 'insufficient'}"
               if s.retrieved else "")
            for s in state.thinking_steps
        ])

        prompt = SYNTHESIZE_PROMPT.format(
            question=state.original_question,
            all_evidence=all_evidence_text or "No evidence gathered.",
            reasoning_trace=reasoning_trace,
        )

        try:
            # Use structured output to get explicit citations
            response, usage = await self.gemini.analyze_structured_with_usage(
                content=prompt,
                response_schema=SynthesisResponse,
                instructions="Synthesize a comprehensive answer. For each claim, cite the evidence number(s) used.",
            )
            # Track token usage
            state.token_usage.add(
                prompt=usage.prompt_tokens,
                completion=usage.completion_tokens,
                thinking=usage.thinking_tokens,
            )
            # Store which sources were cited (1-indexed)
            state.cited_indices = [c.source_index for c in response.citations]
            return response.answer
        except Exception as e:
            logger.error(f"SYNTHESIZE step failed: {e}")
            return f"Error generating answer: {str(e)}"

    def _format_evidence_summary(self, evidence: List[RetrievedEvidence]) -> str:
        """Create a concise summary of gathered evidence."""
        if not evidence:
            return ""

        summary_parts = []
        for e in evidence[:15]:  # Limit summary to avoid token overflow
            summary = e.content[:250] + "..." if len(e.content) > 250 else e.content
            source_info = f"[{e.source}"
            if e.page_number:
                source_info += f", p.{e.page_number}"
            source_info += "]"
            summary_parts.append(f"{source_info} {summary}")

        return "\n\n".join(summary_parts)

    def _calculate_confidence(self, state: AgentState) -> float:
        """Calculate overall confidence from validation steps."""
        if not state.thinking_steps:
            return 0.0

        # Get all validation confidences
        confidences = [
            s.validation.confidence
            for s in state.thinking_steps
            if s.validation and s.validation.is_sufficient
        ]

        if not confidences:
            # No successful validations - low confidence
            return 0.3

        # Weight by how many subquestions were answered
        base_confidence = sum(confidences) / len(confidences)

        # Bonus for having multiple successful validations
        coverage_bonus = min(0.2, len(confidences) * 0.05)

        return min(1.0, base_confidence + coverage_bonus)
