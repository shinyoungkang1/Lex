"""
Clarification Handler - Manages clarification requests and responses.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from datetime import datetime

from app.services.llm.gemini import GeminiClient
from app.services.pipeline.query_analyzer import QueryAnalysis

logger = logging.getLogger(__name__)


@dataclass
class ClarificationRequest:
    """A request for clarification from the user."""
    session_id: str
    original_query: str
    questions: List[str]
    options: Dict[str, List[str]] = field(default_factory=dict)  # question -> options
    context: Optional[str] = None
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ClarificationResponse:
    """User's response to clarification request."""
    session_id: str
    original_query: str
    answers: Dict[str, str]  # question -> answer
    refined_query: Optional[str] = None
    additional_context: Optional[str] = None


class ClarificationHandler:
    """Handles clarification requests and incorporates responses."""

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        """Initialize the clarification handler.

        Args:
            gemini_client: Gemini client for generating clarifications
        """
        self.client = gemini_client or GeminiClient()
        self._pending_clarifications: Dict[str, ClarificationRequest] = {}

    async def request_clarification(
        self,
        session_id: str,
        query: str,
        analysis: QueryAnalysis,
    ) -> ClarificationRequest:
        """Generate a clarification request.

        Args:
            session_id: Chat session ID
            query: Original query
            analysis: Query analysis result

        Returns:
            ClarificationRequest with questions and options
        """
        # Use pre-generated questions if available
        if analysis.clarification_questions:
            questions = analysis.clarification_questions
        else:
            questions = await self._generate_questions(query, analysis)

        # Generate options for each question
        options = await self._generate_options(query, questions)

        request = ClarificationRequest(
            session_id=session_id,
            original_query=query,
            questions=questions,
            options=options,
        )

        # Store for later retrieval
        self._pending_clarifications[session_id] = request

        return request

    async def incorporate_clarification(
        self,
        response: ClarificationResponse,
    ) -> str:
        """Incorporate clarification into a refined query.

        Args:
            response: User's clarification response

        Returns:
            Refined query incorporating clarification
        """
        if response.refined_query:
            return response.refined_query

        # Build refined query from answers
        prompt = f"""Original query: {response.original_query}

User clarifications:
"""
        for question, answer in response.answers.items():
            prompt += f"- {question}: {answer}\n"

        if response.additional_context:
            prompt += f"\nAdditional context: {response.additional_context}"

        prompt += """

Rewrite the original query incorporating all the clarification information.
Provide only the refined query, no explanation."""

        try:
            refined = await self.client.analyze(
                content=prompt,
                instructions="Rewrite the query with clarifications incorporated."
            )
            return refined.strip()
        except Exception as e:
            logger.error(f"Error refining query: {e}")
            # Fallback: append clarifications to original
            clarifications = "; ".join([
                f"{q}: {a}" for q, a in response.answers.items()
            ])
            return f"{response.original_query} [{clarifications}]"

    def get_pending_clarification(self, session_id: str) -> Optional[ClarificationRequest]:
        """Get pending clarification request for a session.

        Args:
            session_id: Chat session ID

        Returns:
            Pending ClarificationRequest or None
        """
        return self._pending_clarifications.get(session_id)

    def clear_clarification(self, session_id: str):
        """Clear pending clarification for a session.

        Args:
            session_id: Chat session ID
        """
        self._pending_clarifications.pop(session_id, None)

    async def _generate_questions(
        self,
        query: str,
        analysis: QueryAnalysis
    ) -> List[str]:
        """Generate clarification questions.

        Args:
            query: Original query
            analysis: Query analysis

        Returns:
            List of clarification questions
        """
        prompt = f"""Legal query: {query}

Key concepts identified: {', '.join(analysis.key_concepts) or 'None'}
Legal areas: {', '.join(analysis.legal_areas) or 'Unknown'}
Jurisdictions: {', '.join(analysis.jurisdictions) or 'Unspecified'}

Generate 2-4 clarifying questions to better understand:
1. The specific legal issue or question
2. Relevant jurisdiction or context
3. Any specific facts or circumstances
4. The desired outcome or type of information needed

Format as a simple numbered list."""

        try:
            result = await self.client.analyze(
                content=query,
                instructions=prompt
            )

            questions = []
            for line in result.split('\n'):
                line = line.strip()
                # Remove numbering and add to list
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Clean up the question
                    q = line.lstrip('0123456789.-) ').strip()
                    if q and q.endswith('?'):
                        questions.append(q)
                    elif q:
                        questions.append(q + '?')

            return questions[:4]  # Max 4 questions

        except Exception as e:
            logger.error(f"Error generating questions: {e}")
            # Default questions
            return [
                "Which jurisdiction is relevant (federal, specific state)?",
                "Are there specific facts or circumstances to consider?",
            ]

    async def _generate_options(
        self,
        query: str,
        questions: List[str]
    ) -> Dict[str, List[str]]:
        """Generate answer options for questions.

        Args:
            query: Original query
            questions: Clarification questions

        Returns:
            Dict mapping questions to option lists
        """
        options = {}

        for question in questions:
            question_lower = question.lower()

            # Jurisdiction questions
            if 'jurisdiction' in question_lower or 'state' in question_lower:
                options[question] = [
                    "Federal",
                    "California",
                    "New York",
                    "Texas",
                    "Other state",
                    "Multiple jurisdictions",
                ]

            # Legal area questions
            elif 'area' in question_lower or 'type of law' in question_lower:
                options[question] = [
                    "Contract law",
                    "Tort law",
                    "Employment law",
                    "Corporate law",
                    "Criminal law",
                    "Other",
                ]

            # Outcome type questions
            elif 'outcome' in question_lower or 'looking for' in question_lower:
                options[question] = [
                    "Legal analysis/research",
                    "Draft a document",
                    "Case strategy advice",
                    "Procedural guidance",
                    "General information",
                ]

            # Time-related questions
            elif 'when' in question_lower or 'timeline' in question_lower:
                options[question] = [
                    "Current situation",
                    "Within past year",
                    "Historical matter",
                    "Future planning",
                ]

            # Default: no pre-set options (free text)
            else:
                options[question] = []

        return options
