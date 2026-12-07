#!/usr/bin/env bash
set -euo pipefail

CHECKPOINTS_DIR="${DOCTAMPER_CHECKPOINTS_DIR:-/app/checkpoints}"
AUTO_DOWNLOAD="${AUTO_DOWNLOAD_CHECKPOINTS:-true}"

if [[ "${AUTO_DOWNLOAD,,}" == "true" || "${AUTO_DOWNLOAD}" == "1" ]]; then
    echo "[entrypoint] Checking DTD checkpoints in ${CHECKPOINTS_DIR}..."
    python /app/scripts/download_checkpoints.py --checkpoints-dir "${CHECKPOINTS_DIR}"
else
    echo "[entrypoint] AUTO_DOWNLOAD_CHECKPOINTS=${AUTO_DOWNLOAD}; skipping automatic checkpoint download."
fi

exec "$@"
