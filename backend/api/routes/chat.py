"""Per-source chat — SSE streaming."""
from __future__ import annotations

import logging

import json
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from config import settings
from core.agent_router import route_and_stream
from core import quota
from core.auth import get_current_user
from core.ratelimit import rate_limit
from db.postgres import get_source, insert_chat_message
from utils.streaming import SSE_HEADERS, event_stream

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chat", tags=["chat"])


@router.get("/stream", dependencies=[Depends(rate_limit("chat", settings.RATE_LIMIT_CHAT_PER_5MIN, 300))])
async def chat_stream(
    source_id: UUID = Query(..., description="UUID of the source to chat with"),
    question: str = Query(..., min_length=1),
    history: Optional[str] = Query(None, description="JSON array of {role, content}"),
    user: UUID = Depends(get_current_user),
):
    src = await get_source(source_id, user_id=user)
    if not src:
        raise HTTPException(status_code=404, detail="Source not found.")
    if src["status"] != "ready":
        raise HTTPException(
            status_code=409,
            detail=f"Source is not ready (current status: {src['status']}).",
        )

    parsed_history: list[dict] = []
    if history:
        try:
            parsed_history = json.loads(history)
            if not isinstance(parsed_history, list):
                parsed_history = []
        except Exception:
            parsed_history = []

    await quota.consume(user, "chat")

    # Persist user message
    try:
        await insert_chat_message(source_id, "user", question)
    except Exception as e:
        log.warning(f"failed to persist user message: {e}")

    # Capture the streamed answer so we can persist it after the stream finishes
    answer_buffer: list[str] = []

    async def event_generator():
        async for ev in route_and_stream(question, source_id, user_id=user, chat_history=parsed_history):
            if ev.get("type") == "token":
                answer_buffer.append(ev.get("value", ""))
            yield ev
        # After the stream completes, save the assistant's response
        full = "".join(answer_buffer)
        if full.strip():
            try:
                await insert_chat_message(source_id, "assistant", full)
            except Exception as e:
                log.warning(f"failed to persist assistant message: {e}")

    return StreamingResponse(
        event_stream(event_generator()),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
