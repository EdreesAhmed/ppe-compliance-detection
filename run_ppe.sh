#!/usr/bin/env bash

set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cd "$PROJECT_DIR"

if [ -f "$PROJECT_DIR/.venv/bin/activate" ]; then
    source "$PROJECT_DIR/.venv/bin/activate"

elif [ -f "$HOME/ppe_env/bin/activate" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    source "$HOME/ppe_env/bin/activate"
fi

echo "======================================"
echo " PPE COMPLIANCE DETECTION SYSTEM"
echo "======================================"

echo "Project: $PROJECT_DIR"
echo "Python: $(command -v python)"

if [ "${1:-}" = "--no-arduino" ]; then
    export PPE_DISABLE_ARDUINO=1
    echo "Running in software-only mode."
fi

mkdir -p outputs/experiments
mkdir -p outputs/metrics

exec python src/live_gui.py
