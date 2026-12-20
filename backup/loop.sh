#!/bin/sh
# Run backup.sh now, then every BACKUP_INTERVAL_HOURS. A failed run is logged
# and retried at the next interval; the container's healthcheck turns
# unhealthy if no backup has succeeded for 1.5 intervals.
set -u
interval_s=$(( ${BACKUP_INTERVAL_HOURS:-24} * 3600 ))
while true; do
    backup.sh || echo "[backup] FAILED -- will retry in ${BACKUP_INTERVAL_HOURS:-24}h" >&2
    sleep "$interval_s"
done
