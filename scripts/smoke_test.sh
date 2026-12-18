#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 3 ]; then
    echo "Usage: $0 CONFIG VIDEO NEW_OUTPUT_DIR [--device cpu]" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
config="$(realpath -- "$1")"
video="$(realpath -- "$2")"
out="$(realpath -m -- "$3")"
shift 3
if [ -e "$out" ]; then
    echo "Choose a new output directory: $out" >&2
    exit 2
fi
cd "$root"
"${PRECISION_PYTHON:-python}" -m foot_overlay.high_precision analyze --config "$config" -o "$out" "$video" "$@"
"${PRECISION_PYTHON:-python}" "$root/scripts/verify_smoke.py" "$video" "$out"
