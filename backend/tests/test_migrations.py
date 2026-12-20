"""The schema migration runner (db/migrations.py), against an isolated real
Postgres database (skips if Docker isn't running)."""
from __future__ import annotations

import asyncio

import asyncpg
import pytest

from config import settings
from db.migrations import MIGRATIONS_DIR, MigrationError, apply_migrations, discover

TEST_DB = "sourcemind_test_migrations"
BASE = settings.DATABASE_URL.replace("postgresql+asyncpg://", "postgresql://", 1).rsplit("/", 1)[0]


def run(coro):
    return asyncio.run(coro)


async def _fresh_db() -> None:
    admin = await asyncpg.connect(BASE + "/postgres", timeout=3)
    try:
        await admin.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')
        await admin.execute(f'CREATE DATABASE "{TEST_DB}"')
    finally:
        await admin.close()


@pytest.fixture
def db():
    """A brand-new empty database per test; yields a connect() helper."""
    try:
        run(_fresh_db())
    except Exception as e:  # DB not running
        pytest.skip(f"Postgres not available: {e}")

    def connect():
        return asyncpg.connect(f"{BASE}/{TEST_DB}")

    yield connect


async def _tables(conn) -> set[str]:
    rows = await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
    return {r["tablename"] for r in rows}


async def _with(connect, fn):
    conn = await connect()
    try:
        return await fn(conn)
    finally:
        await conn.close()


def test_real_migrations_build_the_full_schema_then_rerun_is_a_no_op(db):
    async def go(conn):
        first = await apply_migrations(conn)
        second = await apply_migrations(conn)
        return first, second, await _tables(conn)

    first, second, tables = run(_with(db, go))
    assert first == [name for _, name, _ in discover()]
    assert second == []
    assert {"users", "sources", "parent_chunks", "bm25_index", "eval_results",
            "ingest_jobs", "usage_daily", "chat_history", "schema_migrations"} <= tables


def test_an_old_pre_auth_database_converges_on_the_baseline(db):
    """A DB made by an older init_db.sql: sources has no user_id yet."""
    async def go(conn):
        await conn.execute("""
            CREATE EXTENSION IF NOT EXISTS pgcrypto;
            CREATE TABLE sources (
                id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                source_type VARCHAR(10) NOT NULL, title TEXT NOT NULL,
                filename TEXT, youtube_url TEXT, page_count INTEGER, duration_s INTEGER,
                status VARCHAR(20) DEFAULT 'processing', error_message TEXT,
                created_at TIMESTAMPTZ DEFAULT NOW());
            INSERT INTO sources (source_type, title) VALUES ('document', 'kept.pdf');
        """)
        await apply_migrations(conn)
        cols = {r["column_name"] for r in await conn.fetch(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'sources'")}
        kept = await conn.fetchval("SELECT title FROM sources")
        return cols, kept

    cols, kept = run(_with(db, go))
    assert "user_id" in cols
    assert kept == "kept.pdf"  # existing data survives


def _write(dir_, name, sql):
    (dir_ / name).write_text(sql, encoding="utf-8")


def test_pending_migrations_apply_in_numeric_order(db, tmp_path):
    _write(tmp_path, "0002_add_col.sql", "ALTER TABLE t ADD COLUMN b INT;")
    _write(tmp_path, "0001_make_t.sql", "CREATE TABLE t (a INT);")

    async def go(conn):
        first = await apply_migrations(conn, tmp_path)
        _write(tmp_path, "0003_more.sql", "ALTER TABLE t ADD COLUMN c INT;")
        later = await apply_migrations(conn, tmp_path)
        return first, later

    first, later = run(_with(db, go))
    assert first == ["0001_make_t.sql", "0002_add_col.sql"]
    assert later == ["0003_more.sql"]


def test_a_failing_migration_is_rolled_back_and_not_recorded(db, tmp_path):
    _write(tmp_path, "0001_ok.sql", "CREATE TABLE ok (a INT);")
    _write(tmp_path, "0002_broken.sql", "CREATE TABLE half (a INT); SELECT * FROM no_such_table;")

    async def go(conn):
        with pytest.raises(asyncpg.UndefinedTableError):
            await apply_migrations(conn, tmp_path)
        versions = [r["version"] for r in await conn.fetch("SELECT version FROM schema_migrations")]
        return versions, await _tables(conn)

    versions, tables = run(_with(db, go))
    assert versions == ["0001"]
    assert "ok" in tables and "half" not in tables  # 0002's partial work rolled back


def test_editing_an_applied_migration_is_refused(db, tmp_path):
    _write(tmp_path, "0001_make_t.sql", "CREATE TABLE t (a INT);")

    async def go(conn):
        await apply_migrations(conn, tmp_path)
        _write(tmp_path, "0001_make_t.sql", "CREATE TABLE t (a INT, sneaky INT);")
        with pytest.raises(MigrationError, match="edited after it was applied"):
            await apply_migrations(conn, tmp_path)

    run(_with(db, go))


def test_line_endings_alone_do_not_count_as_an_edit(db, tmp_path):
    (tmp_path / "0001_make_t.sql").write_bytes(b"CREATE TABLE t (a INT);\n")

    async def go(conn):
        await apply_migrations(conn, tmp_path)
        (tmp_path / "0001_make_t.sql").write_bytes(b"CREATE TABLE t (a INT);\r\n")
        return await apply_migrations(conn, tmp_path)

    assert run(_with(db, go)) == []


def test_a_database_newer_than_the_code_is_refused(db, tmp_path):
    _write(tmp_path, "0001_a.sql", "CREATE TABLE a (x INT);")
    _write(tmp_path, "0002_b.sql", "CREATE TABLE b (x INT);")

    async def go(conn):
        await apply_migrations(conn, tmp_path)
        (tmp_path / "0002_b.sql").unlink()  # an older checkout of the code
        with pytest.raises(MigrationError, match="doesn't know about"):
            await apply_migrations(conn, tmp_path)

    run(_with(db, go))


def test_concurrent_runners_apply_each_migration_exactly_once(db, tmp_path):
    # Would fail with "relation already exists" if both runners ran 0001.
    _write(tmp_path, "0001_make_t.sql", "CREATE TABLE t (a INT); SELECT pg_sleep(0.3);")

    async def go():
        conns = [await db() for _ in range(3)]
        try:
            results = await asyncio.gather(*(apply_migrations(c, tmp_path) for c in conns))
        finally:
            for c in conns:
                await c.close()
        return results

    results = run(go())
    assert sorted(len(r) for r in results) == [0, 0, 1]


@pytest.mark.parametrize("name", ["1_short.sql", "0001-dash.sql", "0001_Upper.sql"])
def test_badly_named_files_are_rejected(tmp_path, name):
    _write(tmp_path, name, "SELECT 1;")
    with pytest.raises(MigrationError, match="bad migration file name"):
        discover(tmp_path)


def test_duplicate_versions_are_rejected(tmp_path):
    _write(tmp_path, "0001_a.sql", "SELECT 1;")
    _write(tmp_path, "0001_b.sql", "SELECT 1;")
    with pytest.raises(MigrationError, match="share version 0001"):
        discover(tmp_path)


def test_shipped_migration_files_are_well_formed():
    assert discover(MIGRATIONS_DIR)[0][1] == "0001_baseline.sql"
