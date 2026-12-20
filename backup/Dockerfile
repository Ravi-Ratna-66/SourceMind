# Backup/restore helper for docker-compose.prod.yml: pg_dump/pg_restore from
# the same Postgres major version as the database, plus curl + jq for the
# Qdrant snapshot API.
FROM postgres:16-alpine
RUN apk add --no-cache curl jq
COPY backup.sh restore.sh loop.sh /usr/local/bin/
# Belt and braces against CRLF from a Windows checkout.
RUN sed -i "s/\r$//" /usr/local/bin/*.sh && chmod +x /usr/local/bin/backup.sh /usr/local/bin/restore.sh /usr/local/bin/loop.sh
HEALTHCHECK --interval=5m --timeout=10s --start-period=10m \
    CMD test -f /backups/.last_success && \
        test $(( $(date +%s) - $(cat /backups/.last_success) )) -lt $(( ${BACKUP_INTERVAL_HOURS:-24} * 3600 * 3 / 2 ))
ENTRYPOINT []
CMD ["loop.sh"]
