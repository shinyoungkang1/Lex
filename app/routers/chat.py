"""
Chat Router - WebSocket and REST endpoints for chat functionality.
"""

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from typing import Optional, Dict, List
from datetime import datetime
from uuid import UUID
import json
import asyncio
import logging

from app.config import settings
from app.db.session import get_db
from app.models.database import ChatSession as DBChatSession, ChatMessage, Case
from app.schemas.schemas import ChatMessageCreate, ChatResponse, ClarificationResponse
from app.services.pipeline.orchestrator import (
    ResearchOrchestrator,
    ResearchRequest,
    PipelineProgress,
    PipelineStage,
    ClarificationNeeded,
)
from app.services.pipeline.clarification import ClarificationResponse as ClarResponse
from app.services.rag.retriever import DocumentRetriever
from app.services.agent import LegalAgentExecutor
from app.services.agent.executor import AgentEventType

router = APIRouter()
logger = logging.getLogger(__name__)

# Store active WebSocket connections
active_connections: Dict[str, WebSocket] = {}

# Global instances (initialized on first use)
_orchestrator: Optional[ResearchOrchestrator] = None
_retriever: Optional[DocumentRetriever] = None
_agent: Optional[LegalAgentExecutor] = None


def get_orchestrator() -> ResearchOrchestrator:
    """Get or create the research orchestrator."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = ResearchOrchestrator()
    return _orchestrator


def get_retriever() -> DocumentRetriever:
    """Get or create the document retriever."""
    global _retriever
    if _retriever is None:
        _retriever = DocumentRetriever()
    return _retriever


def get_agent() -> LegalAgentExecutor:
    """Get or create the legal agent executor."""
    global _agent
    if _agent is None:
        from app.db.session import async_session_factory
        _agent = LegalAgentExecutor(
            db_session_factory=async_session_factory,
            retriever=get_retriever(),
        )
    return _agent


# ─────────────────────────────────────────────────────────────────────────────
# REST Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/message")
async def send_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Send a chat message and get a response."""

    orchestrator = get_orchestrator()
    retriever = get_retriever()

    # Get or create session
    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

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

    # Get RAG context if case_id provided
    rag_context = None
    if case_id:
        retrieval = await retriever.hybrid_retrieve(
            request.message,
            case_id,
            db,
        )
        if retrieval.has_results:
            rag_context = retrieval.context

    try:
        # Run research pipeline
        result = await orchestrator.research(ResearchRequest(
            query=request.message,
            session_id=session_id,
            case_id=str(case_id) if case_id else None,
            chat_history=chat_history,
            rag_context=rag_context,
        ))

        # Build response
        response_content = result.verdict.verdict
        response_data = result.to_dict()

        # Save assistant message
        assistant_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=response_content,
            metadata={
                "confidence": result.confidence,
                "sources": response_data.get("sources", []),
                "processing_time": result.processing_time,
            },
        )
        db.add(assistant_message)

        return {
            "type": "response",
            "session_id": session_id,
            **response_data,
        }

    except ClarificationNeeded as e:
        # Return clarification request
        return {
            "type": "clarification",
            "session_id": session_id,
            "questions": e.request.questions,
            "options": e.request.options,
            "original_query": request.message,
        }

    except Exception as e:
        logger.error(f"Chat error: {e}")
        # Save error message
        error_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=f"I encountered an error processing your request: {str(e)}",
            metadata={"error": str(e)},
        )
        db.add(error_message)

        return {
            "type": "error",
            "session_id": session_id,
            "message": str(e),
        }


@router.post("/agent")
async def agent_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
) -> Dict:
    """Send a chat message using the agentic tool-calling flow.

    The agent decides which tools to call based on the query,
    rather than following a fixed pipeline.
    """
    agent = get_agent()

    # Get or create session
    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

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
        # Run agentic processing
        result = await agent.process_message(
            message=request.message,
            case_id=str(case_id) if case_id else None,
            chat_history=chat_history,
        )

        # Save assistant message
        assistant_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=result.response,
            metadata={
                "tool_calls": [
                    {"name": tc.tool_name, "input": tc.tool_input}
                    for tc in result.tool_calls
                ],
                "iterations": result.iterations,
                "processing_time_ms": result.total_time_ms,
            },
        )
        db.add(assistant_message)
        await db.commit()

        return {
            "type": "response",
            "session_id": session_id,
            "response": result.response,
            "tool_calls": [
                {
                    "tool_name": tc.tool_name,
                    "tool_input": tc.tool_input,
                }
                for tc in result.tool_calls
            ],
            "iterations": result.iterations,
            "processing_time_ms": result.total_time_ms,
        }

    except Exception as e:
        logger.error(f"Agent error: {e}")
        # Save error message
        error_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=f"I encountered an error processing your request: {str(e)}",
            metadata={"error": str(e)},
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
    """Respond to clarification questions."""

    orchestrator = get_orchestrator()
    session_id = str(request.session_id)

    # Get database session
    result = await db.execute(
        select(DBChatSession).where(DBChatSession.id == request.session_id)
    )
    db_session = result.scalar_one_or_none()

    if not db_session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Create clarification response
    clar_response = ClarResponse(
        session_id=session_id,
        original_query=request.original_query,
        answers=request.responses,
    )

    try:
        # Continue research with clarification
        result = await orchestrator.continue_with_clarification(clar_response)

        response_data = result.to_dict()

        # Save assistant message
        assistant_message = ChatMessage(
            session_id=db_session.id,
            role="assistant",
            content=result.verdict.verdict,
            metadata={
                "confidence": result.confidence,
                "sources": response_data.get("sources", []),
            },
        )
        db.add(assistant_message)

        return {
            "type": "response",
            "session_id": session_id,
            **response_data,
        }

    except Exception as e:
        logger.error(f"Clarification error: {e}")
        return {
            "type": "error",
            "session_id": session_id,
            "message": str(e),
        }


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
    """WebSocket endpoint for real-time chat."""

    await websocket.accept()
    active_connections[session_id] = websocket

    orchestrator = get_orchestrator()
    retriever = get_retriever()

    # Get case_id from query params
    case_id_str = websocket.query_params.get("case_id")
    case_id = UUID(case_id_str) if case_id_str else None

    try:
        # Send connection confirmation
        await websocket.send_json({
            "type": "connected",
            "session_id": session_id,
            "case_id": case_id_str,
        })

        while True:
            # Receive message
            data = await websocket.receive_json()

            if data.get("type") == "message":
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

                    # Get RAG context
                    rag_context = None
                    if case_id:
                        retrieval = await retriever.hybrid_retrieve(
                            data["content"],
                            case_id,
                            db,
                        )
                        if retrieval.has_results:
                            rag_context = retrieval.context

                    # Stream pipeline progress
                    async for progress in orchestrator.research_stream(
                        ResearchRequest(
                            query=data["content"],
                            session_id=session_id,
                            case_id=str(case_id) if case_id else None,
                            rag_context=rag_context,
                        )
                    ):
                        await websocket.send_json({
                            "type": "progress",
                            "stage": progress.stage.value,
                            "message": progress.message,
                            "progress": progress.progress,
                            "data": progress.data,
                        })

                        # If complete, save to database
                        if progress.stage == PipelineStage.COMPLETE and progress.data:
                            assistant_msg = ChatMessage(
                                session_id=db_session.id,
                                role="assistant",
                                content=progress.data.get("answer", ""),
                                metadata={
                                    "confidence": progress.data.get("confidence"),
                                    "sources": progress.data.get("sources", []),
                                },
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
    """Stream a chat response using Server-Sent Events."""

    orchestrator = get_orchestrator()
    retriever = get_retriever()

    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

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

    # Get RAG context
    rag_context = None
    if case_id:
        retrieval = await retriever.hybrid_retrieve(
            request.message,
            case_id,
            db,
        )
        if retrieval.has_results:
            rag_context = retrieval.context

    async def generate():
        final_data = None

        async for progress in orchestrator.research_stream(
            ResearchRequest(
                query=request.message,
                session_id=session_id,
                case_id=str(case_id) if case_id else None,
                rag_context=rag_context,
            )
        ):
            yield f"data: {json.dumps({
                'type': 'progress',
                'stage': progress.stage.value,
                'message': progress.message,
                'progress': progress.progress,
            })}\n\n"

            if progress.stage == PipelineStage.COMPLETE:
                final_data = progress.data

        # Send final response
        if final_data:
            yield f"data: {json.dumps({
                'type': 'response',
                'session_id': session_id,
                **final_data,
            })}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@router.post("/agent/stream")
async def stream_agent_message(
    request: ChatMessageCreate,
    db: AsyncSession = Depends(get_db),
):
    """Stream an agentic chat response using Server-Sent Events.

    Provides real-time updates as the agent thinks, calls tools, and generates responses.
    """
    agent = get_agent()

    session_id = str(request.session_id) if request.session_id else f"session_{datetime.now().timestamp()}"
    case_id = request.case_id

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
        final_response = None
        tool_calls_summary = []

        async for event in agent.process_message_stream(
            message=request.message,
            case_id=str(case_id) if case_id else None,
            chat_history=chat_history,
        ):
            # Format event for SSE
            event_data = {
                "type": event.event_type.value,
                "timestamp": event.timestamp.isoformat(),
                **event.data,
            }

            yield f"data: {json.dumps(event_data)}\n\n"

            # Track final response for database save
            if event.event_type == AgentEventType.RESPONSE:
                final_response = event.data.get("response", "")
                tool_calls_summary = event.data.get("tool_calls", [])

            elif event.event_type == AgentEventType.ERROR:
                final_response = f"Error: {event.data.get('error', 'Unknown error')}"

        # Save assistant message after streaming completes
        if final_response is not None:
            from app.db.session import async_session_factory
            async with async_session_factory() as save_db:
                assistant_msg = ChatMessage(
                    session_id=db_session.id,
                    role="assistant",
                    content=final_response,
                    metadata={
                        "tool_calls": tool_calls_summary,
                        "streaming": True,
                    },
                )
                save_db.add(assistant_msg)
                await save_db.commit()

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable buffering for nginx
        }
    )


@router.websocket("/agent/ws/{session_id}")
async def websocket_agent_chat(
    websocket: WebSocket,
    session_id: str,
):
    """WebSocket endpoint for real-time agentic chat.

    Provides bidirectional communication with tool call updates.
    """
    await websocket.accept()
    active_connections[session_id] = websocket

    agent = get_agent()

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

                    # Stream agent events to websocket
                    final_response = None
                    tool_calls_summary = []

                    async for event in agent.process_message_stream(
                        message=data["content"],
                        case_id=str(case_id) if case_id else None,
                        chat_history=chat_history,
                    ):
                        await websocket.send_json({
                            "type": event.event_type.value,
                            "timestamp": event.timestamp.isoformat(),
                            **event.data,
                        })

                        if event.event_type == AgentEventType.RESPONSE:
                            final_response = event.data.get("response", "")
                            tool_calls_summary = event.data.get("tool_calls", [])

                    # Save assistant message
                    if final_response:
                        assistant_msg = ChatMessage(
                            session_id=db_session.id,
                            role="assistant",
                            content=final_response,
                            metadata={
                                "tool_calls": tool_calls_summary,
                            },
                        )
                        db.add(assistant_msg)
                        await db.commit()

            elif data.get("type") == "ping":
                await websocket.send_json({"type": "pong"})

    except WebSocketDisconnect:
        logger.info(f"Agent WebSocket disconnected: {session_id}")
        if session_id in active_connections:
            del active_connections[session_id]

    except Exception as e:
        logger.error(f"Agent WebSocket error: {e}")
        await websocket.send_json({
            "type": "error",
            "message": str(e),
        })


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

    # Create new session
    session = DBChatSession(case_id=case_id)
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
