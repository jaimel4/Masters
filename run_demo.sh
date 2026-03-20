#!/bin/bash
# Run spoke and hub on separate ports for testing.
#
# Spoke (clinician): http://localhost:8000  →  spoke@demo.com / demo
# Hub (specialist):  http://localhost:8001  →  hub@demo.com / demo
#
# Both share the same database, so sessions created on spoke appear on hub.

set -e

trap 'kill $(jobs -p) 2>/dev/null' EXIT

echo "Starting Stroke Decision Support demo..."
echo ""
echo "  Spoke (clinician):  http://localhost:8000/spoke/login"
echo "  Hub (specialist):   http://localhost:8001/hub/login"
echo ""
echo "  Demo logins:"
echo "    Spoke:  spoke@demo.com / demo"
echo "    Hub:    hub@demo.com / demo"
echo ""
echo "Press Ctrl+C to stop both servers."
echo ""

source .venv/bin/activate 2>/dev/null || true

uvicorn src.stroke_engine.api.main:app --port 8000 --log-level warning &
uvicorn src.stroke_engine.api.main:app --port 8001 --log-level warning &

wait
