#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 BUNDLE NEW_VENV" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
bundle="$(realpath -- "$1")"
venv="$2"
precision_python="${PRECISION_PYTHON:-python3.12}"
"$precision_python" -c 'import platform,sys; sys.exit(0 if sys.version_info[:2]==(3,12) and platform.system()=="Linux" and platform.machine()=="x86_64" else "Linux x86_64 / CPython 3.12 required")'
"$precision_python" "$root/scripts/offline_bundle.py" verify "$bundle"
profile="$("$precision_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["profile"])' "$bundle/bundle.json")"
mmp_requirements="$bundle/requirements/requirements-mmpedestron.txt"
mmp_python="${MMP_PYTHON:-python3.10}"
case "$profile" in
    cpu|cu128) ;;
    *) echo "Unknown bundle profile: $profile" >&2; exit 2 ;;
esac
if [ -e "$venv" ]; then
    echo "Choose a new virtual environment path: $venv" >&2
    exit 2
fi
if [ -f "$mmp_requirements" ]; then
    "$mmp_python" -c 'import sys; sys.exit(0 if sys.version_info[:2]==(3,10) else "MMPedestron requires CPython 3.10")'
fi
"$precision_python" -m venv "$venv"
requirements=(-r "$bundle/requirements/requirements-$profile.txt")
if [ -f "$bundle/requirements/requirements-scene.txt" ]; then
    requirements+=(-r "$bundle/requirements/requirements-scene.txt")
fi
PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip --isolated --disable-pip-version-check install \
    --no-index --no-compile --only-binary=:all: --find-links "$bundle/wheels" "${requirements[@]}"
extra_wheels=("$bundle"/extensions/*.whl)
if [ -f "${extra_wheels[0]}" ]; then
    PIP_CONFIG_FILE=/dev/null "$venv/bin/python" -m pip --isolated --disable-pip-version-check install \
        --no-index --no-deps "${extra_wheels[@]}"
fi
"$venv/bin/python" -m pip check
if [ -f "$mmp_requirements" ]; then
    "$mmp_python" -m venv "$venv/mmpedestron"
    PIP_CONFIG_FILE=/dev/null "$venv/mmpedestron/bin/python" -m pip --isolated --disable-pip-version-check install \
        --no-index --no-compile --only-binary=:all: --find-links "$bundle/wheels-mmpedestron" -r "$mmp_requirements"
    "$venv/mmpedestron/bin/python" -m pip check
fi
