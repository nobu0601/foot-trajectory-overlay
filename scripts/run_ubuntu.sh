#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
precision_python="${PRECISION_PYTHON:-python}"
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    "")
        exec "$precision_python" -B -m foot_overlay.high_precision --help
        ;;
    analyze)
        shift
        exec "$precision_python" -B -m foot_overlay.high_precision analyze --device auto --suggest "$@"
        ;;
    check|scene)
        command_name="$1"
        shift
        exec "$precision_python" -B -m foot_overlay.high_precision "$command_name" --device auto "$@"
        ;;
    *)
        exec "$precision_python" -B -m foot_overlay.high_precision "$@"
        ;;
esac
