"""Daily quotas (core/quota.py + the usage_daily table).

The decision logic runs against an in-memory fake store; the SQL that makes
the per-user check atomic runs against an isolated real Postgres (skips if
Docker isn't running), including a concurrent burst that must not overshoot.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import asyncpg
import pytest
from fastapi import HTTPException

from config import settings
from core import quota
from db.postgres import (
    Database,
    create_user,
    get_global_daily_usage,
    get_user_daily_usage,
    increment_daily_usage,
)

# -- decision logic, fake store ------------------------------------------------


@pytest.fixture
def store(monkeypatch):
    counts: dict[tuple, int] = {}

    async def fake_increment(user_id, bucket, limit):
        n = counts.get((user_id, bucket), 0)
        if n >= limit:
            return None
        counts[(user_id, bucket)] = n + 1
        return n + 1

    async def fake_global(bucket):
        return sum(v for (_, b), v in counts.items() if b == bucket)

    async def fake_user(user_id):
        return {b: v for (u, b), v in counts.items() if u == user_id}

    monkeypatch.setattr(quota, "increment_daily_usage", fake_increment)
    monkeypatch.setattr(quota, "get_global_daily_usage", fake_global)
    monkeypatch.setattr(quota, "get_user_daily_usage", fake_user)
    monkeypatch.setattr(settings, "DAILY_QUOTA_CHAT", 3)
    monkeypatch.setattr(settings, "GLOBAL_DAILY_QUOTA_CHAT", 5)
    return counts


def run(coro):
    return asyncio.run(coro)


def test_user_quota_allows_up_to_the_limit_then_429s_with_retry_after(store):
    u = uuid4()
    for _ in range(3):
        run(quota.consume(u, "chat"))
    with pytest.raises(HTTPException) as e:
        run(quota.consume(u, "chat"))
    assert e.value.status_code == 429
    assert "3 questions per day" in e.value.detail
    assert 0 < int(e.value.headers["Retry-After"]) <= 86400


def test_users_have_separate_allowances(store):
    a, b = uuid4(), uuid4()
    for _ in range(3):
        run(quota.consume(a, "chat"))
    run(quota.consume(b, "chat"))  # b is unaffected by a being at its limit


def test_global_cap_stops_everyone_and_does_not_charge_the_user(store):
    users = [uuid4() for _ in range(3)]
    for u in users[:2]:
        for _ in range(3 if u == users[0] else 2):
            run(quota.consume(u, "chat"))  # 5 total = global cap
    with pytest.raises(HTTPException) as e:
        run(quota.consume(users[2], "chat"))
    assert e.value.status_code == 429 and "across all users" in e.value.detail
    assert store.get((users[2], "chat"), 0) == 0


def test_zero_means_unlimited(store, monkeypatch):
    monkeypatch.setattr(settings, "DAILY_QUOTA_CHAT", 0)
    monkeypatch.setattr(settings, "GLOBAL_DAILY_QUOTA_CHAT", 0)
    u = uuid4()
    for _ in range(50):
        run(quota.consume(u, "chat"))


def test_usage_summary_reports_used_and_limit(store):
    u = uuid4()
    run(quota.consume(u, "chat"))
    s = run(quota.usage_summary(u))
    assert s["buckets"]["chat"] == {"used": 1, "limit": 3}
    assert s["buckets"]["ingest"]["used"] == 0
    assert s["resets_at"].endswith("+00:00")


def test_next_reset_is_the_following_utc_midnight():
    r = quota.next_reset(datetime(2026, 3, 1, 23, 59, tzinfo=timezone.utc))
    assert r == datetime(2026, 3, 2, 0, 0, tzinfo=timezone.utc)


# -- the real SQL ----------------------------------------------------------------

TEST_DB = "sourcemind_test_quota"
SCHEMA_PATH = Path(__file__).resolve().parents[2] / "scripts" / "init_db.sql"


@pytest.fixture(scope="module")
def db():
    """Isolated Postgres DB with the real schema (same pattern as test_job_queue)."""
    base = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1).rsplit("/", 1)[0]
    loop = asyncio.new_event_loop()

    async def setup():
        admin = await asyncpg.connect(base + "/postgres", timeout=3)
        try:
            await admin.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')
            await admin.execute(f'CREATE DATABASE "{TEST_DB}"')
        finally:
            await admin.close()
        conn = await asyncpg.connect(f"{base}/{TEST_DB}")
        try:
            await conn.execute(SCHEMA_PATH.read_text(encoding="utf-8"))
        finally:
            await conn.close()

    try:
        loop.run_until_complete(setup())
    except Exception as e:  # DB not running
        loop.close()
        pytest.skip(f"Postgres not available: {e}")

    mp = pytest.MonkeyPatch()
    mp.setattr(settings, "DATABASE_URL", settings.DATABASE_URL.rsplit("/", 1)[0] + "/" + TEST_DB)
    prev_pool = Database._pool  # shared singleton -- restore it, don't disconnect it

    async def connect():
        Database._pool = None
        await Database.connect()

    loop.run_until_complete(connect())

    class DB:
        @staticmethod
        def run(coro):
            return loop.run_until_complete(coro)

    yield DB

    loop.run_until_complete(Database._pool.close())
    Database._pool = prev_pool
    loop.close()
    mp.undo()


@pytest.fixture
def user(db):
    db.run(Database.execute("TRUNCATE usage_daily, users CASCADE"))
    return db.run(create_user(f"{uuid4().hex}@example.com", "x"))


def test_sql_increment_stops_at_the_limit(db, user):
    assert [db.run(increment_daily_usage(user, "chat", 2)) for _ in range(3)] == [1, 2, None]
    assert db.run(get_user_daily_usage(user)) == {"chat": 2}
    assert db.run(get_global_daily_usage("chat")) == 2
    assert db.run(get_global_daily_usage("ingest")) == 0


def test_sql_increment_is_atomic_under_a_concurrent_burst(db, user):
    async def burst():
        return await asyncio.gather(*(increment_daily_usage(user, "chat", 5) for _ in range(25)))

    results = db.run(burst())
    assert sorted(r for r in results if r is not None) == [1, 2, 3, 4, 5]
    assert results.count(None) == 20
    assert db.run(get_user_daily_usage(user)) == {"chat": 5}


def test_deleting_a_user_deletes_their_usage(db, user):
    db.run(increment_daily_usage(user, "chat", 10))
    db.run(Database.execute("DELETE FROM users WHERE id = $1", user))
    assert db.run(get_global_daily_usage("chat")) == 0
