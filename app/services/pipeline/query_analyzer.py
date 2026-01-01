"""
Query Analyzer - Pre-research analysis and routing.
"""

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Any

from app.services.llm.gemini import GeminiClient

logger = logging.getLogger(__name__)


class QueryType(str, Enum):
    """Types of legal research queries."""
    SIMPLE = "simple"           # Quick factual lookup
    RESEARCH = "research"       # Full legal research
    DOCUMENT = "document"       # Document generation request
    CASE_SPECIFIC = "case_specific"  # Query about specific case files
    CLARIFY = "clarify"         # Needs clarification before proceeding


@dataclass
class QueryAnalysis:
    """Analysis result from query analyzer."""
    query_type: QueryType
    original_query: str
    refined_query: str
    key_concepts: List[str] = field(default_factory=list)
    jurisdictions: List[str] = field(default_factory=list)
    legal_areas: List[str] = field(default_factory=list)
    time_sensitivity: bool = False
    requires_case_context: bool = False
    clarification_needed: bool = False
    clarification_questions: List[str] = field(default_factory=list)
    search_strategy: Dict[str, Any] = field(default_factory=dict)
    confidence: float = 0.0


class QueryAnalyzer:
    """Analyzes and routes legal research queries."""

    def __init__(self, gemini_client: Optional[GeminiClient] = None):
        """Initialize the query analyzer.

        Args:
            gemini_client: Gemini client for analysis (creates one if not provided)
        """
        self.client = gemini_client or GeminiClient()

    async def analyze(
        self,
        query: str,
        case_context: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None
    ) -> QueryAnalysis:
        """Analyze a legal research query.

        Args:
            query: The user's query
            case_context: Optional context from case files
            chat_history: Optional previous chat messages

        Returns:
            QueryAnalysis with routing and refinement information
        """
        try:
            prompt = self._build_analysis_prompt(query, case_context, chat_history)

            analysis_text = await self.client.analyze(
                content=query,
                instructions=prompt
            )

            return self._parse_analysis(query, analysis_text)

        except Exception as e:
            logger.error(f"Query analysis error: {e}")
            # Return default analysis on error
            return QueryAnalysis(
                query_type=QueryType.RESEARCH,
                original_query=query,
                refined_query=query,
                confidence=0.3,
            )

    def _build_analysis_prompt(
        self,
        query: str,
        case_context: Optional[str],
        chat_history: Optional[List[Dict[str, str]]]
    ) -> str:
        """Build the analysis prompt."""
        prompt = """Analyze this legal query and provide structured output.

Determine:
1. QUERY_TYPE: One of [simple, research, document, case_specific, clarify]
   - simple: Quick factual question with straightforward answer
   - research: Requires comprehensive legal research
   - document: Request to generate a legal document
   - case_specific: Question about uploaded case files
   - clarify: Query is ambiguous and needs clarification

2. REFINED_QUERY: Improved version of the query for research

3. KEY_CONCEPTS: Legal concepts, doctrines, or principles involved

4. JURISDICTIONS: Relevant jurisdictions (federal, state names, etc.)

5. LEGAL_AREAS: Practice areas (e.g., contracts, torts, criminal, IP)

6. TIME_SENSITIVE: Is current/recent law important? (true/false)

7. CLARIFICATION_NEEDED: Does query need clarification? (true/false)

8. CLARIFICATION_QUESTIONS: If clarification needed, what questions to ask?

9. CONFIDENCE: How confident in this analysis (0.0 to 1.0)

Format response as:
QUERY_TYPE: [type]
REFINED_QUERY: [refined version]
KEY_CONCEPTS: [concept1, concept2, ...]
JURISDICTIONS: [jurisdiction1, jurisdiction2, ...]
LEGAL_AREAS: [area1, area2, ...]
TIME_SENSITIVE: [true/false]
CLARIFICATION_NEEDED: [true/false]
CLARIFICATION_QUESTIONS:
- [question1]
- [question2]
CONFIDENCE: [0.0-1.0]"""

        if case_context:
            prompt += f"""

Case Context Available:
{case_context[:2000]}

Consider whether the query relates to the case documents."""

        if chat_history:
            history_text = "\n".join([
                f"{msg['role']}: {msg['content'][:200]}"
                for msg in chat_history[-5:]  # Last 5 messages
            ])
            prompt += f"""

Recent Chat History:
{history_text}

Consider conversation context when analyzing."""

        return prompt

    def _parse_analysis(self, original_query: str, text: str) -> QueryAnalysis:
        """Parse the analysis response."""
        result = QueryAnalysis(
            query_type=QueryType.RESEARCH,
            original_query=original_query,
            refined_query=original_query,
        )

        lines = text.split('\n')
        current_section = None

        for line in lines:
            line = line.strip()

            if line.startswith("QUERY_TYPE:"):
                type_str = line.replace("QUERY_TYPE:", "").strip().lower()
                try:
                    result.query_type = QueryType(type_str)
                except ValueError:
                    result.query_type = QueryType.RESEARCH

            elif line.startswith("REFINED_QUERY:"):
                result.refined_query = line.replace("REFINED_QUERY:", "").strip()

            elif line.startswith("KEY_CONCEPTS:"):
                concepts = line.replace("KEY_CONCEPTS:", "").strip()
                result.key_concepts = [c.strip() for c in concepts.split(",") if c.strip()]

            elif line.startswith("JURISDICTIONS:"):
                jurisdictions = line.replace("JURISDICTIONS:", "").strip()
                result.jurisdictions = [j.strip() for j in jurisdictions.split(",") if j.strip()]

            elif line.startswith("LEGAL_AREAS:"):
                areas = line.replace("LEGAL_AREAS:", "").strip()
                result.legal_areas = [a.strip() for a in areas.split(",") if a.strip()]

            elif line.startswith("TIME_SENSITIVE:"):
                value = line.replace("TIME_SENSITIVE:", "").strip().lower()
                result.time_sensitivity = value == "true"

            elif line.startswith("CLARIFICATION_NEEDED:"):
                value = line.replace("CLARIFICATION_NEEDED:", "").strip().lower()
                result.clarification_needed = value == "true"
                if result.clarification_needed:
                    result.query_type = QueryType.CLARIFY

            elif line.startswith("CLARIFICATION_QUESTIONS:"):
                current_section = "clarification"

            elif line.startswith("CONFIDENCE:"):
                try:
                    result.confidence = float(line.replace("CONFIDENCE:", "").strip())
                except ValueError:
                    result.confidence = 0.5

            elif line.startswith("- ") and current_section == "clarification":
                result.clarification_questions.append(line[2:])

        # Build search strategy
        result.search_strategy = {
            "use_rag": result.query_type == QueryType.CASE_SPECIFIC,
            "parallel_search": result.query_type == QueryType.RESEARCH,
            "time_sensitive": result.time_sensitivity,
            "jurisdictions": result.jurisdictions,
        }

        return result

    async def quick_classify(self, query: str) -> QueryType:
        """Quick classification without full analysis.

        Args:
            query: The query to classify

        Returns:
            QueryType classification
        """
        query_lower = query.lower()

        # Document generation keywords
        doc_keywords = ["draft", "write", "create", "generate", "prepare", "memo", "brief", "motion"]
        if any(kw in query_lower for kw in doc_keywords):
            return QueryType.DOCUMENT

        # Simple question patterns
        simple_patterns = ["what is", "who is", "when was", "define", "meaning of"]
        if any(pattern in query_lower for pattern in simple_patterns):
            return QueryType.SIMPLE

        # Case-specific keywords
        case_keywords = ["in this case", "our case", "the document", "the file", "uploaded"]
        if any(kw in query_lower for kw in case_keywords):
            return QueryType.CASE_SPECIFIC

        # Default to research for legal questions
        return QueryType.RESEARCH
