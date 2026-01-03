"""
Chat Router - WebSocket and REST endpoints for chat functionality.
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Optional, Dict, List, Any
from datetime import datetime
from uuid import UUID
import json
import logging

from app.config import settings
from app.db.session import get_db
from app.models.database import ChatSession as DBChatSession, ChatMessage, User
from app.schemas.schemas import ChatMessageCreate, ClarificationResponse
from app.services.rag.agentic_rag import AgenticRAG, AgenticEventType as AgenticRAGEventType, AgentState
from app.services.rag.enterprise_retriever import EnterpriseRetriever

router = APIRouter()
logger = logging.getLogger(__name__)

# Store active WebSocket connections
active_connections: Dict[str, WebSocket] = {}

# Global instances (initialized on first use)
_agentic_rag: Optional[AgenticRAG] = None


def get_agentic_rag() -> AgenticRAG:
    """Get or create the agentic RAG service."""
    global _agentic_rag
    if _agentic_rag is None:
        _agentic_rag = AgenticRAG(
            enterprise_retriever=EnterpriseRetriever(),
            max_iterations=settings.AGENTIC_RAG_MAX_ITERATIONS,
            use_enterprise_retrieval=settings.ENABLE_ENTERPRISE_RAG,
            min_confidence_to_answer=settings.AGENTIC_RAG_MIN_CONFIDENCE,
            search_top_k=settings.AGENTIC_RAG_SEARCH_TOP_K,
        )
    return _agentic_rag


def _extract_clarification_question(state: AgentState) -> Optional[str]:
    if not state.is_complete and state.final_answer:
        prefix = "I need clarification:"
        if state.final_answer.startswith(prefix):
            return state.final_answer[len(prefix):].strip() or None
    return None


def _build_sources(evidence: List) -> List[Dict[str, Any]]:
    """Build source list with chunk positions for evaluation.

    Returns list of sources with title, start_char, end_char for each chunk.
    Unlike the old version which de-duplicated by source name, this returns
    all chunks to enable precise chunk-level evaluation.
    """
    sources: List[Dict[str, Any]] = []
    for item in evidence or []:
        if hasattr(item, "source"):
            sources.append({
                "title": item.source,
                "start_char": getattr(item, "start_char", None),
                "end_char": getattr(item, "end_char", None),
            })
        elif isinstance(item, dict):
            sources.append({
                "title": item.get("source"),
                "start_char": item.get("start_char"),
                "end_char": item.get("end_char"),
            })
    return sources


def _build_cited_sources(
    all_evidence: List,
    cited_indices: List[int],
) -> List[Dict[str, Any]]:
    """Build de-duplicated source list with citation numbers.

    Returns sources that were actually cited, with their citation numbers
    so users can match [1], [2] in the answer to the source list.
    """
    if not cited_indices:
        # Fallback to all evidence if no citations
        return _build_sources(all_evidence)

    # De-duplicate by (source, start_char, end_char) while preserving citation numbers
    seen = {}  # key -> list of citation numbers
    for idx in cited_indices:
        if 0 < idx <= len(all_evidence):
            item = all_evidence[idx - 1]
            source = getattr(item, "source", None) or (item.get("source") if isinstance(item, dict) else None)
            start = getattr(item, "start_char", None) or (item.get("start_char") if isinstance(item, dict) else None)
            end = getattr(item, "end_char", None) or (item.get("end_char") if isinstance(item, dict) else None)
            key = (source, start, end)
            if key not in seen:
                seen[key] = {"item": item, "citations": []}
            seen[key]["citations"].append(idx)

    # Build output with citation numbers
    sources = []
    for key, data in seen.items():
        item = data["item"]
        citations = sorted(set(data["citations"]))
        source = getattr(item, "source", None) or (item.get("source") if isinstance(item, dict) else None)
        sources.append({
            "citations": citations,  # e.g., [1, 28] means this source is cited as [1] and [28]
            "title": source,
            "start_char": getattr(item, "start_char", None) or (item.get("start_char") if isinstance(item, dict) else None),
            "end_char": getattr(item, "end_char", None) or (item.get("end_char") if isinstance(item, dict) else None),
        })

    # Sort by first citation number
    sources.sort(key=lambda s: s["citations"][0] if s["citations"] else 0)
    return sources


def _progress_for_event(
    event_type: AgenticRAGEventType,
    step_number: int,
    max_iterations: int,
) -> float:
    if max_iterations <= 0:
        return 0.0
    iteration_span = 1.0 / max_iterations
    base = max(step_number - 1, 0) * iteration_span
    stage_fraction = {
        AgenticRAGEventType.THINKING: 0.2,
        AgenticRAGEventType.SEARCHING: 0.5,
        AgenticRAGEventType.VALIDATING: 0.8,
        AgenticRAGEventType.SYNTHESIZING: 0.9,
    }.get(event_type, 0.0)
    return min(0.99, base + stage_fraction * iteration_span)


def _progress_message(event_type: AgenticRAGEventType, data: Dict) -> str:
    if data.get("message"):
        return data["message"]
    if event_type == AgenticRAGEventType.THINKING and data.get("thought"):
        return data["thought"]
    if event_type == AgenticRAGEventType.SEARCHING and data.get("query"):
        return f"Searching: {data['query']}"
    if event_type == AgenticRAGEventType.VALIDATING:
        return "Validating retrieved evidence..."
    if event_type == AgenticRAGEventType.SYNTHESIZING:
        return "Synthesizing final answer..."
    return "Working..."


def _serialize_evidence(evidence) -> Dict[str, Any]:
    if isinstance(evidence, dict):
        return evidence
    return {
        "content": getattr(evidence, "content", None),
        "source": getattr(evidence, "source", None),
        "file_id": getattr(evidence, "file_id", None),
        "chunk_id": getattr(evidence, "chunk_id", None),
        "chunk_index": getattr(evidence, "chunk_index", None),
        "page_number": getattr(evidence, "page_number", None),
        "section": getattr(evidence, "section", None),
        "relevance_score": getattr(evidence, "relevance_score", None),
        "answers_subquestion": getattr(evidence, "answers_subquestion", None),
        "start_char": getattr(evidence, "start_char", None),
        "end_char": getattr(evidence, "end_char", None),
    }


def _serialize_validation(validation) -> Optional[Dict[str, Any]]:
    if validation is None:
        return None
    if isinstance(validation, dict):
        return validation
    return {
        "is_sufficient": validation.is_sufficient,
        "confidence": validation.confidence,
        "answers_found": validation.answers_found,
        "missing_info": validation.missing_info,
        "evidence_citations": [
            {
                "answer": c.answer,
                "doc_numbers": c.doc_numbers,
                "reasoning": c.reasoning,
            }
            for c in validation.evidence_citations
        ],
    }


def _serialize_thinking_step(step) -> Dict[str, Any]:
    if isinstance(step, dict):
        return step
    return {
        "step_number": step.step_number,
        "hypothesis_step_id": step.hypothesis_step_id,
        "thought": step.thought,
        "subquestion": step.subquestion,
        "action": step.action.value,
        "search_query": step.search_query,
        "retrieved_evidence": [_serialize_evidence(e) for e in step.retrieved],
        "selected_evidence": [_serialize_evidence(e) for e in step.selected_evidence],
        "validation": _serialize_validation(step.validation),
        "gaps_remaining": step.gaps_remaining,
    }


def _serialize_hypothesis(hypothesis) -> Optional[Dict[str, Any]]:
    if hypothesis is None:
        return None
    return {
        "original_question": hypothesis.original_question,
        "current_step_id": hypothesis.current_step_id,
        "adaptations": hypothesis.adaptations,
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
            for step in hypothesis.steps
        ],
    }


# ─────────────────────────────────────────────────────────────────────────────
# REST Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/message")
async def send_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Send a chat message and get a response via Agentic RAG."""

    agentic_rag = get_agentic_rag()

    # Get or create session
    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

    if not case_id:
        raise HTTPException(
            status_code=400,
            detail="case_id is required for Agentic RAG. This approach is designed for document-based questions.",
        )

    # Get or create database session
    db_session = await _get_or_create_session(db, session_id, case_id)

    # Save user message
    user_message = ChatMessage(
        session_id=db_session.id,
        role="user",
        content=request.message,
    )
    db.add(user_message)
    await db.flush()

    # Get chat history for context
    chat_history = await _get_chat_history(db, db_session.id)

    try:
        # Execute agentic RAG
        state = await agentic_rag.process(
            question=request.message,
            case_id=case_id,
            db=db,
            chat_history=chat_history,
        )

        clarification_question = _extract_clarification_question(state)
        if clarification_question:
            assistant_message = ChatMessage(
                session_id=db_session.id,
                role="assistant",
                content=state.final_answer or "I need clarification.",
                response_metadata={
                    "answer": state.final_answer or "I need clarification.",
                    "approach": "agentic_rag",
                    "needs_clarification": True,
                },
            )
            db.add(assistant_message)
            await db.commit()
            return {
                "type": "clarification",
                "session_id": session_id,
                "questions": [clarification_question],
                "options": {},
                "original_query": request.message,
            }

        answer = state.final_answer or "Unable to generate answer."
        # Build sources with citation numbers, de-duplicated
        sources = _build_cited_sources(state.all_evidence, state.cited_indices)
        evidence_data = [_serialize_evidence(e) for e in state.all_evidence]
        reasoning_steps = [_serialize_thinking_step(s) for s in state.thinking_steps]
        hypothesis_data = _serialize_hypothesis(state.hypothesis)
        token_usage_data = {
            "prompt_tokens": state.token_usage.prompt_tokens,
            "completion_tokens": state.token_usage.completion_tokens,
            "thinking_tokens": state.token_usage.thinking_tokens,
            "total_tokens": state.token_usage.total_tokens,
        }

        assistant_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=answer,
            response_metadata={
                "answer": answer,
                "confidence": state.confidence,
                "total_searches": state.total_searches,
                "iterations": len(state.thinking_steps),
                "processing_time_ms": state.processing_time_ms,
                "sources": sources,
                "evidence": evidence_data,
                "reasoning_steps": reasoning_steps,
                "hypothesis": hypothesis_data,
                "approach": "agentic_rag",
                "token_usage": token_usage_data,
            },
        )
        db.add(assistant_message)
        await db.commit()

        return {
            "type": "response",
            "session_id": session_id,
            "answer": answer,
            "content": answer,
            "confidence": state.confidence,
            "total_searches": state.total_searches,
            "iterations": len(state.thinking_steps),
            "processing_time_ms": state.processing_time_ms,
            "sources": sources,
            "token_usage": token_usage_data,
            "evidence": evidence_data,
            "reasoning_steps": reasoning_steps,
            "hypothesis": hypothesis_data,
        }

    except Exception as e:
        logger.error(f"Chat error: {e}")
        # Save error message
        error_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=f"I encountered an error processing your request: {str(e)}",
            response_metadata={
                "answer": f"I encountered an error processing your request: {str(e)}",
                "error": str(e),
                "approach": "agentic_rag",
            },
        )
        db.add(error_message)
        await db.commit()

        return {
            "type": "error",
            "session_id": session_id,
            "message": str(e),
        }


@router.post("/clarification")
async def respond_to_clarification(
    request: ClarificationResponse,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Respond to clarification questions by rerunning Agentic RAG."""

    agentic_rag = get_agentic_rag()
    session_id = str(request.session_id)

    # Get database session
    result = await db.execute(
        select(DBChatSession).where(DBChatSession.id == request.session_id)
    )
    db_session = result.scalar_one_or_none()

    if not db_session:
        raise HTTPException(status_code=404, detail="Session not found")

    if not db_session.case_id:
        raise HTTPException(
            status_code=400,
            detail="case_id is required for Agentic RAG. This approach is designed for document-based questions.",
        )

    original_query = request.original_query
    if not original_query:
        history = await _get_chat_history(db, db_session.id)
        for msg in reversed(history):
            if msg.get("role") == "user":
                original_query = msg.get("content")
                break

    if not original_query:
        raise HTTPException(status_code=400, detail="original_query is required for clarification.")

    clarification_lines = [
        f"{question}: {answer}"
        for question, answer in request.responses.items()
        if answer
    ]
    clarification_block = "\n".join(clarification_lines)
    clarified_query = original_query
    if clarification_block:
        clarified_query = f"{original_query}\n\nClarifications:\n{clarification_block}"

    # Save clarification message
    clarification_message = ChatMessage(
        session_id=db_session.id,
        role="user",
        content=f"Clarifications:\n{clarification_block}" if clarification_block else "Clarifications provided.",
    )
    db.add(clarification_message)
    await db.flush()

    try:
        state = await agentic_rag.process(
            question=clarified_query,
            case_id=db_session.case_id,
            db=db,
            chat_history=await _get_chat_history(db, db_session.id),
        )

        clarification_question = _extract_clarification_question(state)
        if clarification_question:
            assistant_message = ChatMessage(
                session_id=db_session.id,
                role="assistant",
                content=state.final_answer or "I need clarification.",
                response_metadata={
                    "answer": state.final_answer or "I need clarification.",
                    "approach": "agentic_rag",
                    "needs_clarification": True,
                },
            )
            db.add(assistant_message)
            await db.commit()
            return {
                "type": "clarification",
                "session_id": session_id,
                "questions": [clarification_question],
                "options": {},
                "original_query": original_query,
            }

        answer = state.final_answer or "Unable to generate answer."
        # Build sources with citation numbers, de-duplicated
        sources = _build_cited_sources(state.all_evidence, state.cited_indices)
        evidence_data = [_serialize_evidence(e) for e in state.all_evidence]
        reasoning_steps = [_serialize_thinking_step(s) for s in state.thinking_steps]
        hypothesis_data = _serialize_hypothesis(state.hypothesis)
        token_usage_data = {
            "prompt_tokens": state.token_usage.prompt_tokens,
            "completion_tokens": state.token_usage.completion_tokens,
            "thinking_tokens": state.token_usage.thinking_tokens,
            "total_tokens": state.token_usage.total_tokens,
        }

        assistant_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=answer,
            response_metadata={
                "answer": answer,
                "confidence": state.confidence,
                "total_searches": state.total_searches,
                "iterations": len(state.thinking_steps),
                "processing_time_ms": state.processing_time_ms,
                "sources": sources,
                "evidence": evidence_data,
                "reasoning_steps": reasoning_steps,
                "hypothesis": hypothesis_data,
                "approach": "agentic_rag",
                "token_usage": token_usage_data,
            },
        )
        db.add(assistant_message)
        await db.commit()

        return {
            "type": "response",
            "session_id": session_id,
            "answer": answer,
            "content": answer,
            "confidence": state.confidence,
            "total_searches": state.total_searches,
            "iterations": len(state.thinking_steps),
            "processing_time_ms": state.processing_time_ms,
            "sources": sources,
            "token_usage": token_usage_data,
            "evidence": evidence_data,
            "reasoning_steps": reasoning_steps,
            "hypothesis": hypothesis_data,
        }

    except Exception as e:
        logger.error(f"Clarification error: {e}")
        return {
            "type": "error",
            "session_id": session_id,
            "message": str(e),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Agentic RAG Endpoints (THINK-SEARCH-VALIDATE Loop)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/agentic")
async def agentic_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Alias for /chat/message (Agentic RAG)."""
    return await send_message(request, db)


@router.post("/agentic/stream")
async def stream_agentic_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
):
    """Alias for /chat/stream (Agentic RAG)."""
    return await stream_message(request, db)


@router.get("/history/{session_id}")
async def get_chat_history_endpoint(
    session_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Get chat history for a session."""

    result = await db.execute(
        select(DBChatSession).where(DBChatSession.id == session_id)
    )
    db_session = result.scalar_one_or_none()

    if not db_session:
        raise HTTPException(status_code=404, detail="Session not found")

    messages = await _get_chat_history(db, session_id, include_metadata=True)

    return {
        "session_id": str(session_id),
        "case_id": str(db_session.case_id) if db_session.case_id else None,
        "messages": messages,
        "created_at": db_session.created_at.isoformat(),
    }


@router.delete("/session/{session_id}")
async def delete_session(
    session_id: UUID,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Delete a chat session."""

    result = await db.execute(
        select(DBChatSession).where(DBChatSession.id == session_id)
    )
    db_session = result.scalar_one_or_none()

    if db_session:
        await db.delete(db_session)

    return {"status": "deleted", "session_id": str(session_id)}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.websocket("/ws/{session_id}")
async def websocket_chat(
    websocket: WebSocket,
    session_id: str,
):
    """WebSocket endpoint for real-time Agentic RAG chat."""

    await websocket.accept()
    active_connections[session_id] = websocket

    agentic_rag = get_agentic_rag()

    # Get case_id from query params
    case_id_str = websocket.query_params.get("case_id")
    case_id = UUID(case_id_str) if case_id_str else None

    try:
        # Send connection confirmation
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "case_id": case_id_str,
            "mode": "agentic",
        })

        while True:
            # Receive message
            data = await websocket.receive_json()

            if data.get("type") == "message":
                if not case_id:
                    await websocket.send_json({
                        "type": "error",
                        "message": "case_id is required for Agentic RAG",
                    })
                    continue

                # Get database session
                from app.db.session import async_session_factory
                async with async_session_factory() as db:
                    db_session = await _get_or_create_session(
                        db,
                        session_id,
                        case_id,
                    )

                    # Save user message
                    user_msg = ChatMessage(
                        session_id=db_session.id,
                        role="user",
                        content=data["content"],
                    )
                    db.add(user_msg)
                    await db.flush()

                    # Get chat history
                    chat_history = await _get_chat_history(db, db_session.id)

                    final_answer = None
                    final_metadata: Dict = {}

                    async for event in agentic_rag.process_stream(
                        question=data["content"],
                        case_id=case_id,
                        db=db,
                        chat_history=chat_history,
                    ):
                        if event.event_type in (
                            AgenticRAGEventType.THINKING,
                            AgenticRAGEventType.SEARCHING,
                            AgenticRAGEventType.VALIDATING,
                            AgenticRAGEventType.SYNTHESIZING,
                        ):
                            await websocket.send_json({
                                "type": "progress",
                                "stage": event.event_type.value,
                                "message": _progress_message(event.event_type, event.data),
                                "progress": _progress_for_event(
                                    event.event_type,
                                    event.step_number,
                                    agentic_rag.max_iterations,
                                ),
                            })
                            continue

                        if event.event_type == AgenticRAGEventType.COMPLETE:
                            if event.data.get("needs_clarification"):
                                clarification_question = event.data.get("clarification_question") or "Please clarify your question."
                                final_answer = f"I need clarification: {clarification_question}"
                                final_metadata = {
                                    "answer": final_answer,
                                    "approach": "agentic_rag",
                                    "needs_clarification": True,
                                }
                                await websocket.send_json({
                                    "type": "clarification",
                                    "questions": [clarification_question],
                                    "options": {},
                                    "original_query": data["content"],
                                })
                                continue

                            answer = event.data.get("answer") or "Unable to generate answer."
                            sources = _build_sources(event.data.get("evidence", []))
                            final_answer = answer
                            final_metadata = {
                                "answer": answer,
                                "confidence": event.data.get("confidence"),
                                "total_searches": event.data.get("total_searches"),
                                "iterations": event.data.get("iterations"),
                                "processing_time_ms": event.data.get("processing_time_ms"),
                                "sources": sources,
                                "evidence": event.data.get("evidence", []),
                                "reasoning_steps": event.data.get("reasoning_steps", []),
                                "hypothesis": event.data.get("hypothesis"),
                                "approach": "agentic_rag",
                            }
                            await websocket.send_json({
                                "type": "response",
                                "answer": answer,
                                "content": answer,
                                "confidence": event.data.get("confidence"),
                                "total_searches": event.data.get("total_searches"),
                                "iterations": event.data.get("iterations"),
                                "processing_time_ms": event.data.get("processing_time_ms"),
                                "sources": sources,
                            })
                            continue

                        if event.event_type == AgenticRAGEventType.ERROR:
                            error_message = event.data.get("message", "Unknown error")
                            final_answer = f"Error: {error_message}"
                            final_metadata = {
                                "answer": final_answer,
                                "error": error_message,
                                "approach": "agentic_rag",
                            }
                            await websocket.send_json({
                                "type": "error",
                                "message": error_message,
                            })

                    if final_answer:
                        assistant_msg = ChatMessage(
                            session_id=db_session.id,
                            role="assistant",
                            content=final_answer,
                            metadata=final_metadata,
                        )
                        db.add(assistant_msg)
                        await db.commit()

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info(f"WebSocket disconnected: {session_id}")
        if session_id in active_connections:
            del active_connections[session_id]

    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e),
        })


# ─────────────────────────────────────────────────────────────────────────────
# Streaming Endpoint (Alternative to WebSocket)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/stream")
async def stream_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
):
    """Stream an Agentic RAG response using Server-Sent Events."""

    agentic_rag = get_agentic_rag()

    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

    if not case_id:
        async def error_stream():
            yield f"data: {json.dumps({'type': 'error', 'message': 'case_id is required for Agentic RAG'})}\n\n"
        return StreamingResponse(error_stream(), media_type="text/event-stream")

    # Get or create session
    db_session = await _get_or_create_session(db, session_id, case_id)

    # Save user message
    user_message = ChatMessage(
        session_id=db_session.id,
        role="user",
        content=request.message,
    )
    db.add(user_message)
    await db.flush()

    # Get chat history
    chat_history = await _get_chat_history(db, db_session.id)

    async def generate():
        final_answer = None
        final_metadata: Dict = {}

        async for event in agentic_rag.process_stream(
            question=request.message,
            case_id=case_id,
            db=db,
            chat_history=chat_history,
        ):
            if event.event_type in (
                AgenticRAGEventType.THINKING,
                AgenticRAGEventType.SEARCHING,
                AgenticRAGEventType.VALIDATING,
                AgenticRAGEventType.SYNTHESIZING,
            ):
                progress_payload = {
                    "type": "progress",
                    "stage": event.event_type.value,
                    "message": _progress_message(event.event_type, event.data),
                    "progress": _progress_for_event(event.event_type, event.step_number, agentic_rag.max_iterations),
                }
                yield f"data: {json.dumps(progress_payload)}\n\n"
                continue

                if event.event_type == AgenticRAGEventType.COMPLETE:
                    if event.data.get("needs_clarification"):
                        clarification_question = event.data.get("clarification_question") or "Please clarify your question."
                        final_answer = f"I need clarification: {clarification_question}"
                        final_metadata = {
                            "answer": final_answer,
                            "approach": "agentic_rag",
                            "needs_clarification": True,
                        }
                        yield f"data: {json.dumps({
                            'type': 'clarification',
                            'session_id': session_id,
                            'questions': [clarification_question],
                        'options': {},
                        'original_query': request.message,
                    })}\n\n"
                    continue

                answer = event.data.get("answer") or "Unable to generate answer."
                sources = _build_sources(event.data.get("evidence", []))
                final_answer = answer
                final_metadata = {
                    "answer": answer,
                    "confidence": event.data.get("confidence"),
                    "total_searches": event.data.get("total_searches"),
                    "iterations": event.data.get("iterations"),
                    "processing_time_ms": event.data.get("processing_time_ms"),
                    "sources": sources,
                    "evidence": event.data.get("evidence", []),
                    "reasoning_steps": event.data.get("reasoning_steps", []),
                    "hypothesis": event.data.get("hypothesis"),
                    "approach": "agentic_rag",
                }
                yield f"data: {json.dumps({
                    'type': 'response',
                    'session_id': session_id,
                    'answer': answer,
                    'content': answer,
                    'confidence': event.data.get('confidence'),
                    'total_searches': event.data.get('total_searches'),
                    'iterations': event.data.get('iterations'),
                    'processing_time_ms': event.data.get('processing_time_ms'),
                    'sources': sources,
                })}\n\n"
                continue

            if event.event_type == AgenticRAGEventType.ERROR:
                error_message = event.data.get("message", "Unknown error")
                final_answer = f"Error: {error_message}"
                final_metadata = {
                    "answer": final_answer,
                    "error": error_message,
                    "approach": "agentic_rag",
                }
                yield f"data: {json.dumps({'type': 'error', 'message': error_message})}\n\n"

        if final_answer:
            from app.db.session import async_session_factory
            async with async_session_factory() as save_db:
                assistant_msg = ChatMessage(
                    session_id=db_session.id,
                    role="assistant",
                    content=final_answer,
                    metadata=final_metadata,
                )
                save_db.add(assistant_msg)
                await save_db.commit()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helper Functions
# ─────────────────────────────────────────────────────────────────────────────

async def _get_or_create_session(
    db: AsyncSession,
    session_id: str,
    case_id: Optional[UUID],
) -> DBChatSession:
    """Get or create a chat session."""

    # Try to find existing session by external ID
    # For simplicity, we'll create a new one if not found
    result = await db.execute(
        select(DBChatSession).order_by(DBChatSession.created_at.desc()).limit(1)
    )
    existing = result.scalar_one_or_none()

    result = await db.execute(select(User).limit(1))
    user = result.scalar_one_or_none()
    if not user:
        user = User(email="demo@example.com", name="Demo User")
        db.add(user)
        await db.flush()

    # Create new session
    session = DBChatSession(case_id=case_id, user_id=user.id)
    db.add(session)
    await db.flush()

    return session


async def _get_chat_history(
    db: AsyncSession,
    session_id: UUID,
    include_metadata: bool = False,
    limit: int = 20,
) -> List[Dict]:
    """Get chat history for a session."""

    result = await db.execute(
        select(ChatMessage)
        .where(ChatMessage.session_id == session_id)
        .order_by(ChatMessage.created_at.desc())
        .limit(limit)
    )
    messages = result.scalars().all()

    # Reverse to get chronological order
    messages = list(reversed(messages))

    history = []
    for msg in messages:
        entry = {
            "role": msg.role,
            "content": msg.content,
            "timestamp": msg.created_at.isoformat(),
        }
        if include_metadata and msg.metadata:
            entry["metadata"] = msg.metadata
        history.append(entry)

    return history
