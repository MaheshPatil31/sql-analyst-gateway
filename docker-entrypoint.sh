#!/usr/bin/env bash
set -euo pipefail

MODE="${SERVICE_MODE:-gateway}"
PORT="${PORT:-8000}"

case "$MODE" in
  gateway)
    exec uvicorn gateway.main:app --host 0.0.0.0 --port "$PORT"
    ;;
  mcp)
    exec python -m mcp_server.server --transport streamable-http --host 0.0.0.0 --port "$PORT"
    ;;
  dashboard)
    exec streamlit run dashboard/app.py \
      --server.address 0.0.0.0 \
      --server.port "$PORT" \
      --server.headless true
    ;;
  *)
    echo "Unknown SERVICE_MODE='$MODE' (expected: gateway, mcp, or dashboard)" >&2
    exit 1
    ;;
esac
