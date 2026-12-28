#!/bin/sh
set -eu
cd "$(dirname "$0")"

if [ -n "${METEOR_PYTHON:-}" ]; then
  exec "$METEOR_PYTHON" run_studio_qt.py "$@"
elif [ -x .venv/bin/python ]; then
  exec .venv/bin/python run_studio_qt.py "$@"
elif command -v python3.12 >/dev/null 2>&1; then
  exec python3.12 run_studio_qt.py "$@"
fi
exec python3 run_studio_qt.py "$@"
