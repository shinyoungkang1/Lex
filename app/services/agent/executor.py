"""
Legal Agent Executor - Agentic tool-calling loop for legal research and analysis.

This module implements the AIP (Autonomous Intelligence Platform) pattern where
the LLM decides when and how to use tools, rather than following a fixed pipeline.
"""

import json
import logging
import asyncio
from typing import Optional, List, Dict, Any, AsyncGenerator, Callable, Awaitable
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID
from enum import Enum

import anthropic
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.services.agent.tools import LEGAL_AGENT_TOOLS, TOOL_METADATA
from app.services.rag.retriever import DocumentRetriever, RetrievalResult
from app.services.llm.claude import ClaudeClient
from app.services.llm.gemini import GeminiClient
from app.services.graph.age_client import AGEClient
from app.services.graph.queries import CypherQueryBuilder
from app.services.graph.retriever import GraphRetriever, RetrievalMode
from app.services.extraction.extractor import EntityExtractor

logger = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA STRUCTURES
# ═══════════════════════════════════════════════════════════════════════════════

class AgentEventType(str, Enum):
    """Types of events emitted during agent execution."""
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RESPONSE = "response"
    ERROR = "error"


@dataclass
class ToolCall:
    """A tool call made by the agent."""
    tool_name: str
    tool_input: Dict[str, Any]
    tool_use_id: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class ToolResult:
    """Result from executing a tool."""
    tool_use_id: str
    result: Any
    is_error: bool = False
    execution_time_ms: int = 0


@dataclass
class AgentEvent:
    """Event emitted during agent execution for streaming updates."""
    event_type: AgentEventType
    data: Dict[str, Any]
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class AgentResponse:
    """Final response from the agent."""
    response: str
    tool_calls: List[ToolCall]
    iterations: int
    total_time_ms: int
    messages: List[Dict[str, Any]]  # Full message history for continuation


# ═══════════════════════════════════════════════════════════════════════════════
# SYSTEM PROMPT
# ═══════════════════════════════════════════════════════════════════════════════

LEGAL_AGENT_SYSTEM_PROMPT = """You are an expert legal assistant helping lawyers with research, document analysis, contract review, and legal drafting. You have access to powerful tools that allow you to search through case documents, perform legal research, analyze clauses, and generate documents.

## Your Approach

1. **ALWAYS use tools to find information** - Never answer questions about specific documents or legal issues without first searching for relevant information. Don't assume or guess.

2. **Be thorough** - For complex questions, make multiple tool calls to gather comprehensive information. Break down complex queries into specific searches.

3. **Cite your sources** - Always reference specific documents, page numbers, and sections when providing information from case documents. Include proper legal citations for external sources.

4. **Be precise** - Legal work requires accuracy. If you're uncertain about something, say so. If information is not found in the documents, clearly state that.

5. **Think step by step** - For complex analysis, explain your reasoning process.

## When to Use Each Tool

- **search_case_documents**: When the user asks about anything in their uploaded documents (contracts, briefs, memos). This is your primary source of truth for case-specific information.

- **search_web_legal**: When you need case law, statutes, regulations, or legal principles beyond what's in the case documents. Use for legal research and citation verification.

- **analyze_clause**: When asked to interpret, explain, or assess risk for specific contract language.

- **compare_documents**: When looking for differences, conflicts, or gaps between documents or clauses.

- **extract_key_terms**: When asked about parties, dates, amounts, or defined terms across documents.

- **generate_document**: When asked to draft, create, or write any legal document, memo, or summary.

- **get_case_summary**: At the start of conversations or when context about the overall matter is needed.

- **check_deadlines**: When asked about time-sensitive matters, upcoming dates, or deadlines.

## Important Guidelines

- If no case_id is provided, you cannot search case documents. Politely ask the user to select a case/matter first.
- For document generation, gather all necessary context through tool calls before drafting.
- When comparing or analyzing, be specific about what you found and where.
- If a search returns no results, try rephrasing or broadening your query before giving up.

## Current Context

Case ID: {case_id}
{case_context}"""


# ═══════════════════════════════════════════════════════════════════════════════
# AGENT EXECUTOR
# ═══════════════════════════════════════════════════════════════════════════════

class LegalAgentExecutor:
    """
    Agentic legal assistant that uses tool-calling to decide
    when and how to search/retrieve information.

    Unlike a fixed pipeline, this agent:
    - Receives a query and available tools
    - Decides which tools to call based on the query
    - Can make multiple tool calls in sequence
    - Synthesizes results into a final response
    """

    def __init__(
        self,
        db_session_factory: Callable[[], AsyncSession],
        retriever: Optional[DocumentRetriever] = None,
        claude_client: Optional[ClaudeClient] = None,
        gemini_client: Optional[GeminiClient] = None,
        graph_client: Optional[AGEClient] = None,
        graph_retriever: Optional[GraphRetriever] = None,
        entity_extractor: Optional[EntityExtractor] = None,
        max_iterations: int = 10,
    ):
        """Initialize the agent executor.

        Args:
            db_session_factory: Factory function to create database sessions
            retriever: Document retriever for case documents
            claude_client: Claude client for analysis
            gemini_client: Gemini client for embeddings and analysis
            graph_client: Apache AGE graph client
            graph_retriever: Graph-enhanced retriever
            entity_extractor: Entity extraction service
            max_iterations: Maximum tool-calling iterations
        """
        self.db_session_factory = db_session_factory
        self.retriever = retriever or DocumentRetriever()
        self.claude = claude_client or ClaudeClient()
        self.gemini = gemini_client or GeminiClient()
        self.graph_client = graph_client or AGEClient()
        self.graph_retriever = graph_retriever or GraphRetriever(client=self.graph_client)
        self.entity_extractor = entity_extractor or EntityExtractor()
        self.max_iterations = max_iterations

        # Anthropic client for tool-calling
        self.client = anthropic.AsyncAnthropic(api_key=settings.CLAUDE_API_KEY)

        # Model for agent (using Claude Opus for best reasoning)
        self.model = settings.CLAUDE_MODEL

    async def process_message(
        self,
        message: str,
        case_id: Optional[str] = None,
        case_context: Optional[str] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None,
    ) -> AgentResponse:
        """
        Process a user message using agentic tool-calling loop.

        Args:
            message: User's message
            case_id: Optional case ID for document searches
            case_context: Optional additional context about the case
            chat_history: Previous conversation messages

        Returns:
            AgentResponse with final response and tool call history
        """
        start_time = datetime.utcnow()

        # Build system prompt with context
        system = LEGAL_AGENT_SYSTEM_PROMPT.format(
            case_id=case_id or "No case selected",
            case_context=f"Case Context:\n{case_context}" if case_context else ""
        )

        # Initialize messages
        messages = chat_history.copy() if chat_history else []
        messages.append({"role": "user", "content": message})

        # Track tool calls for response
        all_tool_calls: List[ToolCall] = []
        iteration = 0

        # Agentic loop
        while iteration < self.max_iterations:
            iteration += 1
            logger.info(f"Agent iteration {iteration}")

            try:
                # Call Claude with tools
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=8192,
                    system=system,
                    tools=LEGAL_AGENT_TOOLS,
                    messages=messages,
                )

                # Check stop reason
                if response.stop_reason == "tool_use":
                    # Process tool calls
                    tool_results = []
                    assistant_content = []

                    for block in response.content:
                        if block.type == "text":
                            assistant_content.append({
                                "type": "text",
                                "text": block.text
                            })
                        elif block.type == "tool_use":
                            # Record tool call
                            tool_call = ToolCall(
                                tool_name=block.name,
                                tool_input=block.input,
                                tool_use_id=block.id,
                            )
                            all_tool_calls.append(tool_call)

                            assistant_content.append({
                                "type": "tool_use",
                                "id": block.id,
                                "name": block.name,
                                "input": block.input,
                            })

                            logger.info(f"Tool call: {block.name}")

                            # Execute tool
                            result = await self._execute_tool(
                                block.name,
                                block.input,
                                case_id,
                            )

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": json.dumps(result, default=str),
                                "is_error": isinstance(result, dict) and result.get("error"),
                            })

                    # Add assistant message with tool calls
                    messages.append({
                        "role": "assistant",
                        "content": assistant_content
                    })

                    # Add tool results
                    messages.append({
                        "role": "user",
                        "content": tool_results
                    })

                else:
                    # No more tool calls - extract final response
                    final_text = self._extract_text(response)

                    end_time = datetime.utcnow()
                    total_time_ms = int((end_time - start_time).total_seconds() * 1000)

                    return AgentResponse(
                        response=final_text,
                        tool_calls=all_tool_calls,
                        iterations=iteration,
                        total_time_ms=total_time_ms,
                        messages=messages,
                    )

            except Exception as e:
                logger.error(f"Agent error in iteration {iteration}: {e}")
                raise

        # Max iterations reached
        end_time = datetime.utcnow()
        total_time_ms = int((end_time - start_time).total_seconds() * 1000)

        return AgentResponse(
            response="I reached the maximum number of steps while processing your request. "
                     "Please try breaking your question into smaller parts.",
            tool_calls=all_tool_calls,
            iterations=iteration,
            total_time_ms=total_time_ms,
            messages=messages,
        )

    async def process_message_stream(
        self,
        message: str,
        case_id: Optional[str] = None,
        case_context: Optional[str] = None,
        chat_history: Optional[List[Dict[str, Any]]] = None,
    ) -> AsyncGenerator[AgentEvent, None]:
        """
        Process a user message with streaming events.

        Yields AgentEvent objects for real-time UI updates.
        """
        start_time = datetime.utcnow()

        # Build system prompt
        system = LEGAL_AGENT_SYSTEM_PROMPT.format(
            case_id=case_id or "No case selected",
            case_context=f"Case Context:\n{case_context}" if case_context else ""
        )

        messages = chat_history.copy() if chat_history else []
        messages.append({"role": "user", "content": message})

        all_tool_calls: List[ToolCall] = []
        iteration = 0

        while iteration < self.max_iterations:
            iteration += 1

            yield AgentEvent(
                event_type=AgentEventType.THINKING,
                data={"iteration": iteration, "message": "Analyzing your request..."}
            )

            try:
                response = await self.client.messages.create(
                    model=self.model,
                    max_tokens=8192,
                    system=system,
                    tools=LEGAL_AGENT_TOOLS,
                    messages=messages,
                )

                if response.stop_reason == "tool_use":
                    tool_results = []
                    assistant_content = []

                    for block in response.content:
                        if block.type == "text":
                            assistant_content.append({
                                "type": "text",
                                "text": block.text
                            })
                        elif block.type == "tool_use":
                            tool_call = ToolCall(
                                tool_name=block.name,
                                tool_input=block.input,
                                tool_use_id=block.id,
                            )
                            all_tool_calls.append(tool_call)

                            assistant_content.append({
                                "type": "tool_use",
                                "id": block.id,
                                "name": block.name,
                                "input": block.input,
                            })

                            # Emit tool call event
                            yield AgentEvent(
                                event_type=AgentEventType.TOOL_CALL,
                                data={
                                    "tool_name": block.name,
                                    "tool_input": block.input,
                                    "metadata": TOOL_METADATA.get(block.name, {}),
                                }
                            )

                            # Execute tool
                            tool_start = datetime.utcnow()
                            result = await self._execute_tool(
                                block.name,
                                block.input,
                                case_id,
                            )
                            tool_time = int((datetime.utcnow() - tool_start).total_seconds() * 1000)

                            # Emit tool result event
                            yield AgentEvent(
                                event_type=AgentEventType.TOOL_RESULT,
                                data={
                                    "tool_name": block.name,
                                    "result_summary": self._summarize_result(result),
                                    "execution_time_ms": tool_time,
                                    "is_error": isinstance(result, dict) and result.get("error"),
                                }
                            )

                            tool_results.append({
                                "type": "tool_result",
                                "tool_use_id": block.id,
                                "content": json.dumps(result, default=str),
                                "is_error": isinstance(result, dict) and result.get("error"),
                            })

                    messages.append({"role": "assistant", "content": assistant_content})
                    messages.append({"role": "user", "content": tool_results})

                else:
                    # Final response
                    final_text = self._extract_text(response)
                    end_time = datetime.utcnow()
                    total_time_ms = int((end_time - start_time).total_seconds() * 1000)

                    yield AgentEvent(
                        event_type=AgentEventType.RESPONSE,
                        data={
                            "response": final_text,
                            "tool_calls": [
                                {
                                    "tool_name": tc.tool_name,
                                    "tool_input": tc.tool_input,
                                }
                                for tc in all_tool_calls
                            ],
                            "iterations": iteration,
                            "total_time_ms": total_time_ms,
                        }
                    )
                    return

            except Exception as e:
                logger.error(f"Agent error: {e}")
                yield AgentEvent(
                    event_type=AgentEventType.ERROR,
                    data={"error": str(e), "iteration": iteration}
                )
                return

        # Max iterations
        yield AgentEvent(
            event_type=AgentEventType.ERROR,
            data={
                "error": "Maximum iterations reached",
                "iterations": iteration,
                "tool_calls": len(all_tool_calls),
            }
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # TOOL EXECUTION
    # ═══════════════════════════════════════════════════════════════════════════

    async def _execute_tool(
        self,
        tool_name: str,
        tool_input: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Execute a tool and return results."""

        try:
            if tool_name == "search_case_documents":
                return await self._tool_search_documents(tool_input, case_id)

            elif tool_name == "search_web_legal":
                return await self._tool_search_web(tool_input)

            elif tool_name == "analyze_clause":
                return await self._tool_analyze_clause(tool_input)

            elif tool_name == "compare_documents":
                return await self._tool_compare_documents(tool_input, case_id)

            elif tool_name == "extract_key_terms":
                return await self._tool_extract_terms(tool_input, case_id)

            elif tool_name == "generate_document":
                return await self._tool_generate_document(tool_input, case_id)

            elif tool_name == "get_case_summary":
                return await self._tool_case_summary(tool_input, case_id)

            elif tool_name == "check_deadlines":
                return await self._tool_check_deadlines(tool_input, case_id)

            elif tool_name == "get_entity_relationships":
                return await self._tool_entity_relationships(tool_input, case_id)

            elif tool_name == "analyze_contract_structure":
                return await self._tool_analyze_structure(tool_input, case_id)

            elif tool_name == "find_high_risk_clauses":
                return await self._tool_find_risks(tool_input, case_id)

            elif tool_name == "extract_entities_now":
                return await self._tool_extract_entities(tool_input, case_id)

            elif tool_name == "search_with_graph":
                return await self._tool_search_with_graph(tool_input, case_id)

            else:
                return {"error": f"Unknown tool: {tool_name}"}

        except Exception as e:
            logger.error(f"Tool execution error ({tool_name}): {e}")
            return {"error": str(e), "tool": tool_name}

    async def _tool_search_documents(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Search case documents using retriever."""
        if not case_id:
            return {
                "error": "No case selected. Please select a case/matter to search documents.",
                "results": []
            }

        query = args.get("query", "")
        top_k = min(args.get("top_k", 10), 25)
        filters = args.get("filters", {})

        async with self.db_session_factory() as db:
            # Use hybrid retrieval with query expansion
            result = await self.retriever.hybrid_retrieve(
                query=query,
                case_id=UUID(case_id),
                db=db,
                use_expansion=True,
            )

            # Format results
            formatted_results = []
            for chunk in result.chunks[:top_k]:
                formatted_results.append({
                    "content": chunk.content,
                    "file_name": chunk.file_name,
                    "page_number": chunk.page_number,
                    "section": chunk.section,
                    "similarity_score": round(chunk.similarity, 3),
                    "metadata": chunk.metadata,
                })

            return {
                "query": query,
                "total_found": result.total_found,
                "results": formatted_results,
                "context": result.context,  # Pre-formatted context string
            }

    async def _tool_search_web(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Search web for legal information using Claude's web search."""
        query = args.get("query", "")
        jurisdiction = args.get("jurisdiction", "")
        source_types = args.get("source_types", ["all"])

        # Build enhanced query
        enhanced_query = query
        if jurisdiction:
            enhanced_query = f"{query} {jurisdiction} law"

        # Use Claude's web search
        result = await self.claude.search(enhanced_query)

        return {
            "query": query,
            "jurisdiction": jurisdiction,
            "findings": result.findings,
            "sources": result.sources,
            "confidence": result.confidence,
        }

    async def _tool_analyze_clause(self, args: Dict[str, Any]) -> Dict[str, Any]:
        """Analyze a contract clause."""
        clause_text = args.get("clause_text", "")
        context = args.get("clause_context", {})
        focus = args.get("analysis_focus", ["all"])

        if not clause_text:
            return {"error": "No clause text provided"}

        # Build analysis prompt
        prompt = f"""Analyze this contract clause thoroughly.

CLAUSE TEXT:
{clause_text}

CONTEXT:
- Contract Type: {context.get('contract_type', 'Unknown')}
- Section: {context.get('section_reference', 'Unknown')}
- Parties: {', '.join(context.get('parties', ['Unknown']))}
- Governing Law: {context.get('governing_law', 'Unknown')}

Provide analysis covering:
1. CLASSIFICATION: What type of clause is this?
2. PLAIN ENGLISH: Explain in simple terms what this means
3. OBLIGATIONS: What must each party do?
4. RIGHTS: What rights does each party have?
5. RISK ASSESSMENT: Rate risk (low/medium/high) and explain why
6. KEY TERMS: Important defined terms or conditions
7. MARKET COMPARISON: Is this standard or unusual?

Format as structured JSON."""

        analysis = await self.claude.analyze(clause_text, prompt)

        return {
            "clause_text": clause_text[:200] + "..." if len(clause_text) > 200 else clause_text,
            "analysis": analysis,
            "context": context,
        }

    async def _tool_compare_documents(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Compare documents or clauses."""
        items = args.get("items_to_compare", [])
        comparison_type = args.get("comparison_type", "all")
        focus_areas = args.get("focus_areas", [])

        if len(items) < 2:
            return {"error": "Need at least 2 items to compare"}

        # Gather content for each item
        contents = []
        for item in items:
            if item["type"] == "text":
                contents.append({
                    "label": item.get("label", f"Item {len(contents)+1}"),
                    "content": item["value"]
                })
            elif item["type"] == "file_id" and case_id:
                # Search for file content
                async with self.db_session_factory() as db:
                    result = await self.retriever.retrieve_by_file(
                        query="*",  # Get all content
                        file_id=UUID(item["value"]),
                        db=db,
                    )
                    contents.append({
                        "label": item.get("label", f"Document {len(contents)+1}"),
                        "content": result.context
                    })

        # Build comparison prompt
        items_text = "\n\n".join([
            f"=== {c['label']} ===\n{c['content']}"
            for c in contents
        ])

        prompt = f"""Compare the following items for {comparison_type}:

{items_text}

{"Focus areas: " + ", ".join(focus_areas) if focus_areas else ""}

Provide a detailed comparison identifying:
1. Key differences between the items
2. Any conflicts or contradictions
3. Gaps in coverage
4. Recommendations

Format as structured analysis."""

        comparison = await self.claude.analyze(items_text, prompt)

        return {
            "comparison_type": comparison_type,
            "items_compared": len(contents),
            "comparison": comparison,
        }

    async def _tool_extract_terms(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Extract key terms from documents."""
        extraction_types = args.get("extraction_types", ["all"])
        source = args.get("source", {"type": "all_case_files"})

        if not case_id and source.get("type") == "all_case_files":
            return {"error": "No case selected for extraction"}

        # Get content to extract from
        content = ""
        if source.get("type") == "text":
            content = source.get("value", "")
        elif source.get("type") == "file_id":
            async with self.db_session_factory() as db:
                result = await self.retriever.retrieve_by_file(
                    query="parties dates amounts terms",
                    file_id=UUID(source["value"]),
                    db=db,
                )
                content = result.context
        else:
            # Search across case
            async with self.db_session_factory() as db:
                result = await self.retriever.retrieve(
                    query="parties dates amounts defined terms obligations",
                    case_id=UUID(case_id),
                    db=db,
                    top_k=20,
                )
                content = result.context

        # Build extraction prompt
        type_instructions = []
        if "all" in extraction_types or "parties" in extraction_types:
            type_instructions.append("PARTIES: Extract all party names, their roles, and entity types")
        if "all" in extraction_types or "dates" in extraction_types:
            type_instructions.append("DATES: Extract all significant dates (effective date, termination, deadlines)")
        if "all" in extraction_types or "amounts" in extraction_types:
            type_instructions.append("AMOUNTS: Extract all monetary values with context")
        if "all" in extraction_types or "defined_terms" in extraction_types:
            type_instructions.append("DEFINED TERMS: Extract terms that are specifically defined")
        if "all" in extraction_types or "obligations" in extraction_types:
            type_instructions.append("OBLIGATIONS: Extract key obligations for each party")

        prompt = f"""Extract the following from this content:

{chr(10).join(type_instructions)}

Content:
{content}

Format as structured JSON with each category as a key."""

        extraction = await self.claude.analyze(content, prompt)

        return {
            "extraction_types": extraction_types,
            "extracted": extraction,
        }

    async def _tool_generate_document(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Generate a legal document."""
        doc_type = args.get("document_type", "memo")
        requirements = args.get("requirements", "")
        context_sources = args.get("context_sources", [])
        format_prefs = args.get("format_preferences", {})

        # Gather context from sources
        context_parts = []
        if case_id and context_sources:
            async with self.db_session_factory() as db:
                for source in context_sources:
                    result = await self.retriever.retrieve(
                        query=source,
                        case_id=UUID(case_id),
                        db=db,
                        top_k=5,
                    )
                    if result.context:
                        context_parts.append(result.context)

        context = "\n\n---\n\n".join(context_parts) if context_parts else ""

        # Build generation prompt
        length_instruction = {
            "brief": "Keep it concise (1-2 pages)",
            "standard": "Standard length (2-4 pages)",
            "comprehensive": "Be thorough and comprehensive",
        }.get(format_prefs.get("length", "standard"), "Standard length")

        tone_instruction = {
            "formal": "Use formal legal language",
            "conversational": "Use clear, accessible language",
            "technical": "Use precise technical legal terminology",
        }.get(format_prefs.get("tone", "formal"), "Use formal legal language")

        prompt = f"""Generate a legal {doc_type} with the following requirements:

REQUIREMENTS:
{requirements}

CONTEXT FROM CASE DOCUMENTS:
{context if context else "No specific case context provided"}

FORMATTING:
- {length_instruction}
- {tone_instruction}
- {"Include proper legal citations" if format_prefs.get("include_citations", True) else "Focus on substance over citations"}

Generate a professional, well-structured {doc_type}."""

        generated = await self.claude.analyze("", prompt)

        return {
            "document_type": doc_type,
            "generated_content": generated,
            "word_count": len(generated.split()),
        }

    async def _tool_case_summary(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Get case summary."""
        if not case_id:
            return {"error": "No case selected"}

        include_sections = args.get("include_sections", ["all"])
        detail_level = args.get("detail_level", "standard")

        # Get case documents summary
        async with self.db_session_factory() as db:
            from sqlalchemy import select
            from app.models.database import Case, CaseFile

            # Get case info
            result = await db.execute(
                select(Case).where(Case.id == UUID(case_id))
            )
            case = result.scalar_one_or_none()

            if not case:
                return {"error": f"Case not found: {case_id}"}

            # Get files
            result = await db.execute(
                select(CaseFile).where(CaseFile.case_id == UUID(case_id))
            )
            files = result.scalars().all()

            summary = {
                "case_id": case_id,
                "case_name": case.name,
                "description": case.description,
                "created_at": case.created_at.isoformat() if case.created_at else None,
            }

            if "all" in include_sections or "documents" in include_sections:
                summary["documents"] = [
                    {
                        "id": str(f.id),
                        "filename": f.filename,
                        "file_type": f.file_type,
                        "uploaded_at": f.created_at.isoformat() if f.created_at else None,
                    }
                    for f in files
                ]
                summary["document_count"] = len(files)

            return summary

    async def _tool_check_deadlines(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Check for deadlines in case documents."""
        if not case_id:
            return {"error": "No case selected"}

        reference_date = args.get("reference_date", datetime.utcnow().date().isoformat())
        deadline_types = args.get("deadline_types", ["all"])
        look_ahead = args.get("look_ahead_days", 90)

        # Search for date-related content
        async with self.db_session_factory() as db:
            queries = [
                "deadline notice period termination date",
                "payment due date effective date",
                "renewal expiration filing deadline",
            ]

            all_content = []
            for query in queries:
                result = await self.retriever.retrieve(
                    query=query,
                    case_id=UUID(case_id),
                    db=db,
                    top_k=10,
                )
                all_content.append(result.context)

        combined_content = "\n\n---\n\n".join(all_content)

        # Extract deadlines with LLM
        prompt = f"""Extract all deadlines and important dates from this content.

Reference date for calculations: {reference_date}
Look ahead period: {look_ahead} days

Content:
{combined_content}

For each deadline found, provide:
1. The date (specific or calculated)
2. Type of deadline (notice, payment, renewal, termination, filing)
3. Description of what's due
4. Source document/section
5. Days until deadline (from reference date)
6. Urgency level (urgent, soon, upcoming, future)

Format as JSON array of deadline objects."""

        deadlines = await self.claude.analyze(combined_content, prompt)

        return {
            "reference_date": reference_date,
            "look_ahead_days": look_ahead,
            "deadlines": deadlines,
        }

    async def _tool_entity_relationships(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Query the knowledge graph for entity relationships."""
        query_type = args.get("query_type", "")
        entity_name = args.get("entity_name", "")
        entity_type = args.get("entity_type", "party")
        max_depth = args.get("max_depth", 2)

        if not entity_name:
            return {"error": "Entity name is required"}

        async with self.db_session_factory() as db:
            try:
                if query_type == "party_contracts":
                    query = CypherQueryBuilder.find_party_contracts(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "entity": entity_name,
                        "contracts": results,
                        "total_found": len(results)
                    }

                elif query_type == "party_obligations":
                    query = CypherQueryBuilder.find_party_obligations(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "party": entity_name,
                        "obligations": results,
                        "total_found": len(results)
                    }

                elif query_type == "related_parties":
                    query = CypherQueryBuilder.find_related_parties(entity_name, max_depth)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "party": entity_name,
                        "related_parties": results,
                        "total_found": len(results)
                    }

                elif query_type == "contract_graph":
                    query = CypherQueryBuilder.get_contract_graph(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "contract_id": entity_name,
                        "graph": results[0] if results else {}
                    }

                elif query_type == "similar_contracts":
                    query = CypherQueryBuilder.find_similar_contracts(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "contract_id": entity_name,
                        "similar_contracts": results,
                        "total_found": len(results)
                    }

                elif query_type == "clause_usage":
                    query = CypherQueryBuilder.find_contracts_by_clause_type(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "clause_type": entity_name,
                        "contracts": results,
                        "total_found": len(results)
                    }

                elif query_type == "citation_references":
                    query = CypherQueryBuilder.find_citation_usage(entity_name)
                    results = await self.graph_client.execute_cypher(
                        db, query.cypher, query.params, query.return_columns
                    )
                    return {
                        "query_type": query_type,
                        "citation": entity_name,
                        "references": results,
                        "total_found": len(results)
                    }

                else:
                    return {"error": f"Unknown query type: {query_type}"}

            except Exception as e:
                logger.error(f"Graph query error: {e}")
                return {"error": str(e), "query_type": query_type}

    async def _tool_analyze_structure(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Analyze contract structure from ontology."""
        file_id = args.get("file_id", "")
        include_sections = args.get("include_sections", ["all"])
        clause_filter = args.get("clause_filter")

        if not file_id:
            return {"error": "File ID is required"}

        async with self.db_session_factory() as db:
            from sqlalchemy import select
            from app.models.ontology import (
                Contract, Party, ContractParty, Clause, Obligation,
                LegalReference, ClauseLegalReference, ExtractedDate
            )

            # Find contract by file_id
            result = await db.execute(
                select(Contract).where(Contract.file_id == UUID(file_id))
            )
            contract = result.scalar_one_or_none()

            if not contract:
                return {
                    "error": "No extracted contract found for this file. Run entity extraction first.",
                    "file_id": file_id
                }

            analysis = {
                "file_id": file_id,
                "contract_id": str(contract.id),
                "title": contract.title,
                "contract_type": contract.contract_type.value if contract.contract_type else None,
                "effective_date": contract.effective_date.isoformat() if contract.effective_date else None,
                "termination_date": contract.termination_date.isoformat() if contract.termination_date else None,
                "governing_law": contract.governing_law,
                "status": contract.status,
            }

            # Get parties
            if "all" in include_sections or "parties" in include_sections:
                result = await db.execute(
                    select(ContractParty, Party)
                    .join(Party, ContractParty.party_id == Party.id)
                    .where(ContractParty.contract_id == contract.id)
                )
                party_data = result.all()
                analysis["parties"] = [
                    {
                        "name": party.name,
                        "role": assoc.role.value if assoc.role else None,
                        "entity_type": party.entity_type.value if party.entity_type else None,
                        "is_primary": assoc.is_primary,
                    }
                    for assoc, party in party_data
                ]

            # Get clauses
            if "all" in include_sections or "clauses" in include_sections:
                clause_query = select(Clause).where(Clause.contract_id == contract.id)
                if clause_filter:
                    clause_query = clause_query.where(Clause.category == clause_filter)

                result = await db.execute(clause_query)
                clauses = result.scalars().all()

                analysis["clauses"] = [
                    {
                        "category": c.category.value if c.category else None,
                        "section_ref": c.section_ref,
                        "summary": c.summary,
                        "risk_level": c.risk_level.value if c.risk_level else None,
                        "page_start": c.page_start,
                    }
                    for c in clauses
                ]

            # Get obligations
            if "all" in include_sections or "obligations" in include_sections:
                result = await db.execute(
                    select(Obligation, Clause)
                    .join(Clause, Obligation.clause_id == Clause.id)
                    .where(Clause.contract_id == contract.id)
                )
                obligation_data = result.all()

                analysis["obligations"] = [
                    {
                        "type": o.obligation_type.value if o.obligation_type else None,
                        "obligor": o.obligor,
                        "obligee": o.obligee,
                        "description": o.description,
                        "deadline": o.deadline.isoformat() if o.deadline else None,
                        "clause_section": c.section_ref,
                    }
                    for o, c in obligation_data
                ]

            # Get dates
            if "all" in include_sections or "dates" in include_sections:
                result = await db.execute(
                    select(ExtractedDate).where(ExtractedDate.contract_id == contract.id)
                )
                dates = result.scalars().all()

                analysis["key_dates"] = [
                    {
                        "type": d.date_type,
                        "date": d.date_value.isoformat() if d.date_value else None,
                        "description": d.description,
                    }
                    for d in dates
                ]

            # Get risk assessment
            if "all" in include_sections or "risk_assessment" in include_sections:
                risk_counts = {"critical": 0, "high": 0, "medium": 0, "low": 0}
                high_risk_clauses = []

                for clause_data in analysis.get("clauses", []):
                    risk = clause_data.get("risk_level")
                    if risk:
                        risk_counts[risk] = risk_counts.get(risk, 0) + 1
                        if risk in ["critical", "high"]:
                            high_risk_clauses.append({
                                "category": clause_data["category"],
                                "section": clause_data["section_ref"],
                                "risk_level": risk,
                            })

                analysis["risk_assessment"] = {
                    "risk_distribution": risk_counts,
                    "high_risk_clauses": high_risk_clauses,
                    "overall_risk": "high" if risk_counts["critical"] > 0 or risk_counts["high"] > 2 else "medium" if risk_counts["high"] > 0 else "low"
                }

            return analysis

    async def _tool_find_risks(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Find high-risk clauses across case documents."""
        if not case_id:
            return {"error": "No case selected"}

        risk_level = args.get("risk_level", "high")
        clause_categories = args.get("clause_categories", [])
        include_recommendations = args.get("include_recommendations", True)

        async with self.db_session_factory() as db:
            from sqlalchemy import select
            from app.models.ontology import Clause, Contract, RiskLevel
            from app.models.database import CaseFile

            # Get files for this case
            result = await db.execute(
                select(CaseFile.id).where(CaseFile.case_id == UUID(case_id))
            )
            file_ids = [row[0] for row in result.all()]

            if not file_ids:
                return {"error": "No files in case", "case_id": case_id}

            # Get contracts for these files
            result = await db.execute(
                select(Contract).where(Contract.file_id.in_(file_ids))
            )
            contracts = result.scalars().all()

            if not contracts:
                return {
                    "message": "No extracted contracts found. Run entity extraction on case documents first.",
                    "case_id": case_id
                }

            contract_ids = [c.id for c in contracts]

            # Build clause query
            clause_query = select(Clause, Contract).join(
                Contract, Clause.contract_id == Contract.id
            ).where(Clause.contract_id.in_(contract_ids))

            # Filter by risk level
            if risk_level == "critical":
                clause_query = clause_query.where(Clause.risk_level == RiskLevel.CRITICAL)
            elif risk_level == "high":
                clause_query = clause_query.where(
                    Clause.risk_level.in_([RiskLevel.CRITICAL, RiskLevel.HIGH])
                )
            elif risk_level == "medium":
                clause_query = clause_query.where(
                    Clause.risk_level.in_([RiskLevel.CRITICAL, RiskLevel.HIGH, RiskLevel.MEDIUM])
                )

            # Filter by category
            if clause_categories:
                clause_query = clause_query.where(Clause.category.in_(clause_categories))

            result = await db.execute(clause_query)
            clause_data = result.all()

            high_risk_findings = []
            for clause, contract in clause_data:
                finding = {
                    "contract_title": contract.title,
                    "clause_category": clause.category.value if clause.category else None,
                    "section_ref": clause.section_ref,
                    "risk_level": clause.risk_level.value if clause.risk_level else None,
                    "summary": clause.summary,
                    "risk_factors": clause.risk_factors,
                }

                if include_recommendations and clause.risk_factors:
                    # Generate recommendations based on risk factors
                    finding["recommendations"] = self._generate_risk_recommendations(
                        clause.category.value if clause.category else "",
                        clause.risk_factors
                    )

                high_risk_findings.append(finding)

            return {
                "case_id": case_id,
                "risk_filter": risk_level,
                "findings": high_risk_findings,
                "total_found": len(high_risk_findings),
                "contracts_analyzed": len(contracts)
            }

    def _generate_risk_recommendations(
        self,
        category: str,
        risk_factors: Optional[List[str]]
    ) -> List[str]:
        """Generate risk mitigation recommendations."""
        recommendations = []

        category_recommendations = {
            "indemnification": [
                "Consider adding a cap on indemnification liability",
                "Ensure mutual indemnification provisions",
                "Add carve-outs for gross negligence or willful misconduct"
            ],
            "limitation_of_liability": [
                "Verify the cap amount is adequate for potential exposure",
                "Check for exclusions that may void the limitation",
                "Consider insurance requirements to supplement"
            ],
            "termination": [
                "Ensure adequate notice period for termination",
                "Add termination for convenience clause if missing",
                "Define clear wind-down obligations"
            ],
            "confidentiality": [
                "Verify scope of confidential information is clear",
                "Ensure reasonable time limit on obligations",
                "Add permitted disclosure exceptions"
            ],
            "ip_assignment": [
                "Clarify ownership of pre-existing IP",
                "Define scope of assignment carefully",
                "Consider license-back provisions"
            ],
        }

        if category in category_recommendations:
            recommendations.extend(category_recommendations[category][:2])

        if risk_factors:
            for factor in risk_factors[:2]:
                recommendations.append(f"Address: {factor}")

        return recommendations

    async def _tool_extract_entities(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Run entity extraction on a document."""
        file_id = args.get("file_id", "")
        extraction_mode = args.get("extraction_mode", "full")

        if not file_id:
            return {"error": "File ID is required"}

        async with self.db_session_factory() as db:
            from sqlalchemy import select
            from app.models.database import CaseFile

            # Get file info
            result = await db.execute(
                select(CaseFile).where(CaseFile.id == UUID(file_id))
            )
            file = result.scalar_one_or_none()

            if not file:
                return {"error": f"File not found: {file_id}"}

            try:
                # Run extraction
                extraction_result = await self.entity_extractor.extract_from_file(
                    file_id=UUID(file_id),
                    db=db,
                    full_extraction=(extraction_mode == "full")
                )

                return {
                    "file_id": file_id,
                    "filename": file.filename,
                    "extraction_mode": extraction_mode,
                    "success": extraction_result.success,
                    "contract_id": str(extraction_result.contract_id) if extraction_result.contract_id else None,
                    "entities_extracted": {
                        "parties": extraction_result.parties_extracted,
                        "clauses": extraction_result.clauses_extracted,
                        "obligations": extraction_result.obligations_extracted,
                        "dates": extraction_result.dates_extracted,
                    },
                    "errors": extraction_result.errors,
                }

            except Exception as e:
                logger.error(f"Entity extraction error: {e}")
                return {"error": str(e), "file_id": file_id}

    async def _tool_search_with_graph(
        self,
        args: Dict[str, Any],
        case_id: Optional[str],
    ) -> Dict[str, Any]:
        """Search with graph-enhanced retrieval."""
        if not case_id:
            return {"error": "No case selected"}

        query = args.get("query", "")
        retrieval_mode = args.get("retrieval_mode", "hybrid")
        expand_entities = args.get("expand_entities", True)
        top_k = min(args.get("top_k", 10), 25)

        if not query:
            return {"error": "Query is required"}

        async with self.db_session_factory() as db:
            try:
                # Generate query embedding
                query_embedding = await self.gemini.generate_embedding(query)

                if not query_embedding:
                    return {"error": "Failed to generate query embedding"}

                # Map string to enum
                mode_map = {
                    "vector_only": RetrievalMode.VECTOR_ONLY,
                    "graph_only": RetrievalMode.GRAPH_ONLY,
                    "hybrid": RetrievalMode.HYBRID,
                    "graph_enhanced": RetrievalMode.GRAPH_ENHANCED,
                }
                mode = mode_map.get(retrieval_mode, RetrievalMode.HYBRID)

                # Perform graph-enhanced retrieval
                result = await self.graph_retriever.retrieve(
                    query=query,
                    query_embedding=query_embedding,
                    case_id=UUID(case_id),
                    db=db,
                    mode=mode,
                    top_k=top_k,
                    expand_graph=expand_entities,
                )

                # Format results
                formatted_results = []
                for chunk in result.chunks:
                    formatted_results.append({
                        "content": chunk.content,
                        "page_number": chunk.page_number,
                        "content_type": chunk.content_type,
                        "section": chunk.section,
                    })

                return {
                    "query": query,
                    "retrieval_mode": retrieval_mode,
                    "results": formatted_results,
                    "total_found": len(result.chunks),
                    "graph_context": result.graph_context,
                    "entities_found": result.entities,
                    "score": round(result.score, 3),
                }

            except Exception as e:
                logger.error(f"Graph search error: {e}")
                return {"error": str(e)}

    # ═══════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════════════════════════

    def _extract_text(self, response) -> str:
        """Extract text content from Claude response."""
        text_parts = []
        for block in response.content:
            if hasattr(block, 'text'):
                text_parts.append(block.text)
        return "\n".join(text_parts)

    def _summarize_result(self, result: Dict[str, Any]) -> str:
        """Create a brief summary of tool result for streaming."""
        if isinstance(result, dict):
            if "error" in result:
                return f"Error: {result['error']}"
            if "results" in result:
                count = len(result["results"]) if isinstance(result["results"], list) else 0
                return f"Found {count} results"
            if "findings" in result:
                return "Retrieved legal research findings"
            if "analysis" in result:
                return "Analysis complete"
            if "generated_content" in result:
                return f"Generated document ({result.get('word_count', 0)} words)"
            if "deadlines" in result:
                return "Found deadline information"
        return "Tool executed successfully"
