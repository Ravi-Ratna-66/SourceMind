"""GET/DELETE sources."""
from __future__ import annotations

import logging

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException

from api.schemas import DeleteResponse, EvalResultModel, SourceDetail, SourceListItem
from core.auth import get_current_user
from db.postgres import delete_source, get_eval_result, get_source, list_sources
from db.qdrant import QdrantStore

log = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sources", tags=["sources"])


@router.get("", response_model=list[SourceListItem])
async def get_all_sources(user: UUID = Depends(get_current_user)):
    rows = await list_sources(user_id=user)
    return [SourceListItem(**r) for r in rows]


@router.get("/{source_id}", response_model=SourceDetail)
async def get_source_detail(source_id: UUID, user: UUID = Depends(get_current_user)):
    src = await get_source(source_id, user_id=user)
    if not src:
        raise HTTPException(status_code=404, detail="Source not found.")
    eval_row = await get_eval_result(source_id)
    eval_model = EvalResultModel(**eval_row) if eval_row else None
    return SourceDetail(**src, eval_results=eval_model)


@router.delete("/{source_id}", response_model=DeleteResponse)
async def delete_source_route(source_id: UUID, user: UUID = Depends(get_current_user)):
    src = await get_source(source_id, user_id=user)
    if not src:
        raise HTTPException(status_code=404, detail="Source not found.")
    # Postgres cascade handles parent_chunks, bm25_index, eval_results, chat_history
    await delete_source(source_id, user_id=user)
    # Qdrant vectors
    try:
        await QdrantStore.delete_by_source(source_id)
    except Exception as e:
        log.warning(f"Qdrant cleanup failed: {e}")
    return DeleteResponse(message="Source deleted successfully.")
