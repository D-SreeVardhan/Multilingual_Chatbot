#!/usr/bin/env bash
# Run the Voice Doubt Solver web UI. Use from project root.
set -e
cd "$(dirname "$0")"
if [ -d ".venv" ]; then
  if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
  elif [ -f ".venv/Scripts/activate" ]; then
    source .venv/Scripts/activate
  fi
fi
echo "Starting web UI at http://127.0.0.1:5050"
exec python3 app.py
