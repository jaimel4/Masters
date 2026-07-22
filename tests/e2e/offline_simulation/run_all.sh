#!/usr/bin/env bash
# Orchestrates the full offline-capability simulation:
#   1. Generates the Python (server-side) TriageEngine baseline.
#   2. Starts a REAL FastAPI dev server (isolated SQLite DB).
#   3. Runs the Node.js offline simulation harness against it.
#   4. Tears down the server.
#
# Usage:
#   ./tests/e2e/offline_simulation/run_all.sh
#
# Requires: .venv (project Python env) and `npm install` already run once
# in this directory (node_modules/fake-indexeddb).

set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
PORT=8811
DB_FILE="$HERE/offline_simulation.db"
SERVER_LOG="$HERE/server.log"

cd "$REPO_ROOT"

echo "[run_all] Generating Python (server-side) TriageEngine baseline..."
source .venv/bin/activate
rm -f "$DB_FILE"
python "$HERE/generate_python_baseline.py" || { echo "[run_all] Baseline generation failed"; exit 1; }

echo "[run_all] Starting FastAPI dev server on port $PORT (isolated DB: $DB_FILE)..."
DATABASE_URL="sqlite:///$DB_FILE" uvicorn src.stroke_engine.api.main:app --port "$PORT" > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
  echo "[run_all] Stopping server (pid $SERVER_PID)..."
  kill "$SERVER_PID" 2>/dev/null
  wait "$SERVER_PID" 2>/dev/null
  rm -f "$DB_FILE"
}
trap cleanup EXIT

echo "[run_all] Waiting for server health check..."
for i in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
    echo "[run_all] Server is up."
    break
  fi
  if [ "$i" -eq 30 ]; then
    echo "[run_all] Server did not become healthy in time. Log:"
    cat "$SERVER_LOG"
    exit 1
  fi
  sleep 0.5
done

echo "[run_all] Running Node.js offline simulation harness..."
BASE_URL="http://127.0.0.1:$PORT" node "$HERE/run_offline_simulation.mjs"
NODE_EXIT=$?

echo "[run_all] Simulation exited with code $NODE_EXIT"
exit "$NODE_EXIT"
