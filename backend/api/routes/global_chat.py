"""Cross-document chat — queries every ingested source at once."""
from __future__ import annotations

import json
from typing import Optional
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from fastapi.responses import StreamingResponse

from config import settings
from core.agent_router import route_and_stream
from core import quota
from core.auth import get_current_user
from core.ratelimit import rate_limit
from utils.streaming import SSE_HEADERS, event_stream

router = APIRouter(prefix="/api/chat/global", tags=["chat"])


@router.get("/stream", dependencies=[Depends(rate_limit("chat", settings.RATE_LIMIT_CHAT_PER_5MIN, 300))])
async def global_chat_stream(
    question: str = Query(..., min_length=1),
    history: Optional[str] = Query(None),
    user: UUID = Depends(get_current_user),
):
    parsed_history: list[dict] = []
    if history:
        try:
            parsed_history = json.loads(history)
            if not isinstance(parsed_history, list):
                parsed_history = []
        except Exception:
            parsed_history = []

    await quota.consume(user, "chat")

    async def event_generator():
        # source_id=None → no per-source filter, but user_id scopes retrieval
        # to this user's own sources, never the whole collection.
        async for ev in route_and_stream(question, None, user_id=user, chat_history=parsed_history):
            yield ev

    return StreamingResponse(
        event_stream(event_generator()),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
