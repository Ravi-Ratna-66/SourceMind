"""Versioned schema migrations: numbered .sql files in backend/migrations/.

Why: the schema used to live in scripts/init_db.sql, which Postgres runs only
when its data volume is empty. Any later schema change had to be applied by
hand on every existing database (as the last few did). Now the backend
applies pending migrations itself on startup (main.py's lifespan), and
`python -m db.migrations` does the same from the command line.

Rules the runner enforces:
- Files are named NNNN_description.sql and applied in numeric order, each
  in its own transaction together with its schema_migrations row, so a
  failing migration leaves nothing half-applied and is retried next time.
- An already-applied migration must never change: its checksum is stored,
  and startup fails loudly if the file differs. Fix forward with a new file.
- A Postgres advisory lock serialises runners, so two processes starting at
  once (or the app plus the CLI) can't apply the same migration twice.
"""
from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path

import asyncpg

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "migrations"
_NAME = re.compile(r"^(\d{4})_[a-z0-9_]+\.sql$")
_LOCK_KEY = 7_201_558_301  # arbitrary constant: "the SourceMind migration lock"


class MigrationError(RuntimeError):
    pass


def _checksum(sql: str) -> str:
    # Normalise line endings: a Windows checkout (CRLF) and the Linux image
    # (LF) must agree on the same file.
    return hashlib.sha256(sql.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def discover(directory: Path = MIGRATIONS_DIR) -> list[tuple[str, str, str]]:
    """[(version, filename, sql)] sorted by version. Rejects badly named files
    and duplicate version numbers rather than silently skipping them."""
    found: dict[str, tuple[str, str, str]] = {}
    for path in sorted(directory.glob("*.sql")):
        m = _NAME.match(path.name)
        if not m:
            raise MigrationError(f"bad migration file name {path.name!r} (want NNNN_description.sql)")
        version = m.group(1)
        if version in found:
            raise MigrationError(f"two migrations share version {version}: {found[version][1]}, {path.name}")
        found[version] = (version, path.name, path.read_text(encoding="utf-8"))
    return [found[v] for v in sorted(found)]


async def apply_migrations(conn: asyncpg.Connection, directory: Path = MIGRATIONS_DIR) -> list[str]:
    """Apply every pending migration on `conn`. Returns the filenames applied."""
    migrations = discover(directory)
    await conn.execute("SELECT pg_advisory_lock($1)", _LOCK_KEY)
    try:
        await conn.execute(
            """
            CREATE TABLE IF NOT EXISTS schema_migrations (
                version    TEXT PRIMARY KEY,
                filename   TEXT NOT NULL,
                checksum   TEXT NOT NULL,
                applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
            )
            """
        )
        applied = {r["version"]: r for r in await conn.fetch("SELECT * FROM schema_migrations")}

        on_disk = {v for v, _, _ in migrations}
        unknown = sorted(set(applied) - on_disk)
        if unknown:
            raise MigrationError(
                f"database has migration(s) {unknown} that this code doesn't know about "
                "-- is an older backend running against a newer database?"
            )

        done: list[str] = []
        for version, filename, sql in migrations:
            checksum = _checksum(sql)
            if version in applied:
                if applied[version]["checksum"] != checksum:
                    raise MigrationError(
                        f"migration {filename} was edited after it was applied; "
                        "never change a shipped migration -- add a new one instead"
                    )
                continue
            async with conn.transaction():
                await conn.execute(sql)
                await conn.execute(
                    "INSERT INTO schema_migrations (version, filename, checksum) VALUES ($1, $2, $3)",
                    version, filename, checksum,
                )
            done.append(filename)
        return done
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", _LOCK_KEY)


async def migrate(dsn: str) -> list[str]:
    conn = await asyncpg.connect(dsn)
    try:
        return await apply_migrations(conn)
    finally:
        await conn.close()


def main() -> None:
    """`python -m db.migrations` (run from backend/): apply pending migrations."""
    from db.postgres import _asyncpg_dsn

    done = asyncio.run(migrate(_asyncpg_dsn()))
    print("applied: " + ", ".join(done) if done else "schema is up to date")


if __name__ == "__main__":
    main()
