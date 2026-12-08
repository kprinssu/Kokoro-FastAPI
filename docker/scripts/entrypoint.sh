#!/bin/bash
set -e

if [ "${DOWNLOAD_MODEL:-true}" = "true" ]; then
    python download_model.py --output api/src/models/v1_0
fi

# uvicorn wants a lowercase level while API_LOG_LEVEL follows the app logger's
# uppercase convention; anything unknown falls back to info, same as the app
LOG_LEVEL="${API_LOG_LEVEL:-info}"
LOG_LEVEL="${LOG_LEVEL,,}"
case "$LOG_LEVEL" in
    critical|error|warning|info|debug|trace) ;;
    *) LOG_LEVEL="info" ;;
esac

exec python -m uvicorn api.src.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8880}" --log-level "$LOG_LEVEL"