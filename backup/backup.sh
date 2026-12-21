#!/bin/sh
# One backup: a Postgres dump + a Qdrant collection snapshot, written to
# /backups/<UTC timestamp>/. Both are needed: Qdrant holds the vectors and
# chunk metadata (pages, timestamps, parent links), which Postgres doesn't.
#
# The two are taken seconds apart, not in one transaction; a source being
# ingested at that moment may be half-present in one of them. After a
# restore, delete and re-upload any source that isn't 'ready'.
set -eu

: "${POSTGRES_USER:?}" "${POSTGRES_PASSWORD:?}" "${POSTGRES_DB:?}"
COLLECTION="${QDRANT_COLLECTION:-sourcemind}"
QDRANT="${QDRANT_URL:-http://qdrant:6333}"
KEEP_DAYS="${BACKUP_KEEP_DAYS:-7}"

export PGPASSWORD="$POSTGRES_PASSWORD"
PSQL="psql -h ${POSTGRES_HOST:-postgres} -U $POSTGRES_USER -d $POSTGRES_DB -tAc"

# Never write an empty backup. Right after a disaster the stack comes back up
# empty, and this service's start-up run would otherwise become the newest
# ("latest") backup -- restoring it would restore nothing.
# A failed query (DB down, wrong password) is a FAILURE, never "empty" --
# otherwise a broken backup would skip silently and still report healthy.
rows=$($PSQL "SELECT (SELECT count(*) FROM users) + (SELECT count(*) FROM sources)") || {
    echo "[backup] cannot query the database -- backup FAILED" >&2; exit 1; }
if [ "$rows" -eq 0 ]; then
    echo "[backup] database has no users or sources -- skipping (an empty backup is never useful)"
    date +%s > /backups/.last_success  # nothing to protect yet is a healthy state, not a failure
    exit 0
fi

ts=$(date -u +%Y%m%dT%H%M%SZ)
work="/backups/$ts.partial"
mkdir -p "$work"
trap 'rm -rf "$work"' EXIT   # only a complete backup survives

echo "[backup] $ts: dumping Postgres..."
pg_dump -h "${POSTGRES_HOST:-postgres}" -U "$POSTGRES_USER" \
    -d "$POSTGRES_DB" --format=custom --no-owner -f "$work/postgres.dump"

status=$(curl -s -o /dev/null -w '%{http_code}' "$QDRANT/collections/$COLLECTION")
if [ "$status" = "404" ]; then
    # The backend creates the collection on its first start; before that there
    # are no vectors to lose. Record it rather than failing the whole backup.
    echo "[backup] $ts: Qdrant collection '$COLLECTION' doesn't exist yet -- Postgres only"
    qdrant_bytes=0
else
    echo "[backup] $ts: snapshotting Qdrant collection '$COLLECTION'..."
    snap=$(curl -fsS -X POST "$QDRANT/collections/$COLLECTION/snapshots?wait=true" | jq -r '.result.name')
    [ -n "$snap" ] && [ "$snap" != "null" ] || { echo "[backup] no snapshot name returned" >&2; exit 1; }
    curl -fsS -o "$work/qdrant.snapshot" "$QDRANT/collections/$COLLECTION/snapshots/$snap"
    # Don't let snapshots pile up inside Qdrant's own volume.
    curl -fsS -X DELETE "$QDRANT/collections/$COLLECTION/snapshots/$snap" >/dev/null
    qdrant_bytes=$(stat -c %s "$work/qdrant.snapshot")
fi

(cd "$work" && sha256sum postgres.dump $( [ -f "$work/qdrant.snapshot" ] && echo qdrant.snapshot ) > SHA256SUMS)
cat > "$work/manifest.json" <<JSON
{"created_utc": "$ts", "postgres_db": "$POSTGRES_DB", "qdrant_collection": "$COLLECTION",
 "postgres_bytes": $(stat -c %s "$work/postgres.dump"), "qdrant_bytes": $qdrant_bytes}
JSON

mv "$work" "/backups/$ts"
trap - EXIT
echo "[backup] $ts: done ($(du -sh "/backups/$ts" | cut -f1))"

# Off-site copy (S3) when BACKUP_S3_BUCKET is set. A backup only counts as a
# success -- and keeps the healthcheck green -- once it's off this machine:
# a backup on the same disk doesn't survive losing the server.
offsite.sh
date +%s > /backups/.last_success

# Retention: delete complete backups older than KEEP_DAYS, and stale partials.
find /backups -mindepth 1 -maxdepth 1 -type d -name '20*Z' -mtime +"$KEEP_DAYS" -exec rm -rf {} +
find /backups -mindepth 1 -maxdepth 1 -type d -name '*.partial' -mmin +360 -exec rm -rf {} +
