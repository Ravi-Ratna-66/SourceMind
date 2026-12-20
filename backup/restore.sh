#!/bin/sh
# Restore one backup made by backup.sh, replacing the CURRENT Postgres data
# and Qdrant collection. Stop the backend first so nothing writes meanwhile:
#
#   docker compose -f docker-compose.prod.yml stop backend
#   docker compose -f docker-compose.prod.yml run --rm --no-deps backup restore.sh <timestamp> --yes
#   docker compose -f docker-compose.prod.yml start backend
#
# --no-deps matters: without it, `run` starts the backend again (the backup
# service depends on it) and the restore would write into a live database.
#
# <timestamp> is a folder name under ./backups (e.g. 20261220T030000Z), or
# "latest". With no arguments it lists the backups. Without --yes it only
# verifies the chosen backup and says what it would do.
set -eu

: "${POSTGRES_USER:?}" "${POSTGRES_PASSWORD:?}" "${POSTGRES_DB:?}"
COLLECTION="${QDRANT_COLLECTION:-sourcemind}"
QDRANT="${QDRANT_URL:-http://qdrant:6333}"

if [ $# -eq 0 ]; then
    echo "usage: restore.sh <timestamp|latest> [--yes]"; echo "backups available:"
    for d in $(ls -1 /backups | grep -E '^20[0-9]{6}T[0-9]{6}Z$' | sort); do
        echo "  $d  $(du -sh "/backups/$d" | cut -f1)"
    done
    exit 1
fi
name="$1"
if [ "$name" = "latest" ]; then
    name=$(ls -1 /backups | grep -E '^20[0-9]{6}T[0-9]{6}Z$' | sort | tail -1)
    [ -n "$name" ] || { echo "no backups in /backups" >&2; exit 1; }
fi
dir="/backups/$name"
[ -d "$dir" ] || { echo "no backup at $dir" >&2; exit 1; }

echo "[restore] verifying $dir ..."
(cd "$dir" && sha256sum -c SHA256SUMS)

if [ "${2:-}" != "--yes" ]; then
    echo "[restore] verified. Re-run with --yes to REPLACE database '$POSTGRES_DB' and"
    echo "          Qdrant collection '$COLLECTION' with this backup."
    exit 0
fi

echo "[restore] restoring Postgres '$POSTGRES_DB' ..."
PGPASSWORD="$POSTGRES_PASSWORD" pg_restore -h "${POSTGRES_HOST:-postgres}" -U "$POSTGRES_USER" \
    -d "$POSTGRES_DB" --clean --if-exists --no-owner --single-transaction "$dir/postgres.dump"

if [ -f "$dir/qdrant.snapshot" ]; then
    echo "[restore] restoring Qdrant collection '$COLLECTION' ..."
    curl -fsS -X POST "$QDRANT/collections/$COLLECTION/snapshots/upload?priority=snapshot&wait=true" \
        -F "snapshot=@$dir/qdrant.snapshot" >/dev/null
else
    echo "[restore] this backup has no Qdrant snapshot (taken before the collection existed)"
fi

echo "[restore] done. Start the backend again; it applies any newer migrations on startup."
