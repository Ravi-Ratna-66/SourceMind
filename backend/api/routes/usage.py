"""Today's quota usage for the logged-in user (see core/quota.py)."""
from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends

from core import quota
from core.auth import get_current_user

router = APIRouter(prefix="/api/usage", tags=["usage"])


@router.get("")
async def get_usage(user: UUID = Depends(get_current_user)):
    return await quota.usage_summary(user)
