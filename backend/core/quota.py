"""Daily usage quotas: per user and across all users, per UTC day.

The rate limits in core/ratelimit.py stop bursts (20 questions per 5 minutes);
they don't cap what a day of steady use costs. With open signup on free LLM
keys, one busy account -- or many new ones -- can exhaust the shared daily
provider quota and take the app down for everyone. These quotas bound that:
each user gets a daily allowance per bucket, and a global cap per bucket
bounds the total no matter how many accounts exist.

Counters live in Postgres (usage_daily), so unlike the in-memory rate limiter
they survive restarts and are shared across processes. The per-user check is
atomic (see increment_daily_usage). The global check is a read-then-count, so
under heavy concurrency it can overshoot by a handful of requests -- a soft
cap, which is fine for its purpose.

A limit of 0 means unlimited.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

from fastapi import HTTPException

from config import settings
from db.postgres import get_global_daily_usage, get_user_daily_usage, increment_daily_usage

BUCKETS = ("chat", "ingest", "evaluate")

_LABELS = {"chat": "questions", "ingest": "uploads", "evaluate": "evaluations"}

_UNLIMITED = 2**31 - 1  # INTEGER max: "count < limit" is always true


def _limits(bucket: str) -> tuple[int, int]:
    """(per-user, global) daily limits for a bucket; 0 = unlimited."""
    return {
        "chat": (settings.DAILY_QUOTA_CHAT, settings.GLOBAL_DAILY_QUOTA_CHAT),
        "ingest": (settings.DAILY_QUOTA_INGEST, settings.GLOBAL_DAILY_QUOTA_INGEST),
        "evaluate": (settings.DAILY_QUOTA_EVALUATE, settings.GLOBAL_DAILY_QUOTA_EVALUATE),
    }[bucket]


def next_reset(now: datetime | None = None) -> datetime:
    """The next 00:00 UTC, when every daily counter starts over."""
    now = now or datetime.now(timezone.utc)
    return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)


def _exceeded(detail: str) -> HTTPException:
    retry_after = max(1, int((next_reset() - datetime.now(timezone.utc)).total_seconds()))
    return HTTPException(status_code=429, detail=detail, headers={"Retry-After": str(retry_after)})


async def consume(user_id: UUID, bucket: str) -> None:
    """Count one use of `bucket` for this user today, or raise 429 if either the
    global or the user's daily limit is already reached. Call it after the
    request has been validated, so a 404/409 doesn't use up quota."""
    user_limit, global_limit = _limits(bucket)
    label = _LABELS[bucket]

    # Global first, so a request refused for global reasons doesn't also eat
    # into the user's own allowance.
    if global_limit and await get_global_daily_usage(bucket) >= global_limit:
        raise _exceeded(
            f"SourceMind has reached its daily limit for {label} across all users. "
            "Please try again after 00:00 UTC."
        )

    if await increment_daily_usage(user_id, bucket, user_limit or _UNLIMITED) is None:
        raise _exceeded(
            f"Daily limit reached: {user_limit} {label} per day. Resets at 00:00 UTC."
        )


async def usage_summary(user_id: UUID) -> dict:
    """Today's usage for one user, for GET /api/usage."""
    used = await get_user_daily_usage(user_id)
    return {
        "resets_at": next_reset().isoformat(),
        "buckets": {
            b: {"used": used.get(b, 0), "limit": _limits(b)[0] or None} for b in BUCKETS
        },
    }
