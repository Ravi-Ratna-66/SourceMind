"""In-process rate limiting: fixed-window counters per (bucket, key).

Keyed by user id for authenticated routes (chat/ingest/evaluate -- the LLM-cost
and CPU-heavy endpoints a public deployment needs to protect its shared quota
and bill from) or by client IP for routes with no user yet (register/login,
to deter brute-force/spam signups).

In memory and per-process: counters reset on restart and aren't shared across
multiple backend workers. Fine for the single-process deployment this app
runs as today; a multi-worker deployment would need a shared backend (e.g.
Redis) instead.
"""
from __future__ import annotations

import time
from uuid import UUID

from fastapi import Depends, HTTPException, Request

from core.auth import get_current_user

_WINDOWS: dict[tuple[str, str], tuple[float, int]] = {}
_MAX_TRACKED_KEYS = 10_000  # opportunistic cleanup trigger, see _prune_expired


def _prune_expired(now: float, window_s: int) -> None:
    expired = [k for k, (start, _) in _WINDOWS.items() if now - start >= window_s]
    for k in expired:
        del _WINDOWS[k]


def _check(bucket: str, key: str, limit: int, window_s: int) -> None:
    now = time.monotonic()
    if len(_WINDOWS) > _MAX_TRACKED_KEYS:
        _prune_expired(now, window_s)

    window_start, count = _WINDOWS.get((bucket, key), (now, 0))
    if now - window_start >= window_s:
        window_start, count = now, 0
    count += 1
    _WINDOWS[(bucket, key)] = (window_start, count)
    if count > limit:
        retry_after = max(1, int(window_s - (now - window_start)))
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {limit} requests per {window_s}s. "
                   f"Try again in {retry_after}s.",
            headers={"Retry-After": str(retry_after)},
        )


def rate_limit(bucket: str, limit: int, window_s: int):
    """FastAPI dependency: 429s past `limit` calls per `window_s` seconds,
    per authenticated user. Add alongside the route's own
    `Depends(get_current_user)` -- this adds its own so order doesn't matter."""
    async def dep(user: UUID = Depends(get_current_user)) -> None:
        _check(bucket, str(user), limit, window_s)
    return dep


def rate_limit_by_ip(bucket: str, limit: int, window_s: int):
    """Same, keyed by client IP -- for routes with no authenticated user yet."""
    async def dep(request: Request) -> None:
        ip = request.client.host if request.client else "unknown"
        _check(bucket, ip, limit, window_s)
    return dep


def clear() -> None:
    """Test-only: reset all counters."""
    _WINDOWS.clear()
