#!/bin/sh
# Copy every local backup that isn't off-site yet to
# s3://$BACKUP_S3_BUCKET/$BACKUP_S3_PREFIX<timestamp>/. No-op when
# BACKUP_S3_BUCKET is empty.
#
# Credentials: none are configured here on purpose. On EC2 the AWS CLI gets
# short-lived credentials from the instance's IAM role via the metadata
# service (IMDSv2 -- the instance needs a metadata hop limit of 2, since a
# container is one hop further than the host). The role only needs
# s3:PutObject (+ s3:AbortMultipartUpload) on the prefix: this script never
# lists, reads or deletes, so a compromised server can't destroy the copies
# already in S3. Retention there is an S3 lifecycle rule, not this script.
#
# Uploads are tracked in /backups/.offsite/<timestamp>, so a copy that failed
# (network, permissions) is retried on the next run rather than lost.
# BACKUP_S3_ENDPOINT_URL points it at any S3-compatible store instead (e.g.
# Cloudflare R2, Backblaze B2, MinIO); credentials then come from the usual
# AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY variables.
set -eu

BUCKET="${BACKUP_S3_BUCKET:-}"
[ -n "$BUCKET" ] || exit 0
PREFIX="${BACKUP_S3_PREFIX-sourcemind/}"
ENDPOINT="${BACKUP_S3_ENDPOINT_URL:+--endpoint-url $BACKUP_S3_ENDPOINT_URL}"
mkdir -p /backups/.offsite

# Compose passes these through even when unset in .env; an EMPTY value is not
# the same as an absent one to the AWS CLI (an empty region is an error), so
# drop them -- the CLI then falls back to the instance role.
for v in AWS_REGION AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY; do
    eval "[ -n \"\${$v:-}\" ]" || unset "$v"
done

failed=0
for dir in /backups/20*Z; do
    [ -d "$dir" ] || continue
    ts=$(basename "$dir")
    [ -f "/backups/.offsite/$ts" ] && continue
    echo "[backup] $ts: copying to s3://$BUCKET/$PREFIX$ts/ ..."
    if aws $ENDPOINT s3 cp --recursive --only-show-errors --no-progress "$dir" "s3://$BUCKET/$PREFIX$ts/"; then
        date +%s > "/backups/.offsite/$ts"
        echo "[backup] $ts: off-site copy done"
    else
        echo "[backup] $ts: off-site copy FAILED (kept locally; retried next run)" >&2
        failed=1
    fi
done

# Forget markers of backups that local retention has already pruned.
for marker in /backups/.offsite/*; do
    [ -f "$marker" ] || continue
    [ -d "/backups/$(basename "$marker")" ] || rm -f "$marker"
done
exit "$failed"
