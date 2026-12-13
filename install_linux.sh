#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

COMFY_PYTHON="${PYTHON:-}"

if [[ -z "${COMFY_PYTHON}" && -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  COMFY_PYTHON="${VIRTUAL_ENV}/bin/python"
fi

if [[ -z "${COMFY_PYTHON}" ]]; then
  for candidate in \
    "${SCRIPT_DIR}/../../.venv/bin/python" \
    "${SCRIPT_DIR}/../../venv/bin/python" \
    "${SCRIPT_DIR}/../../../.venv/bin/python" \
    "${SCRIPT_DIR}/../../../venv/bin/python"
  do
    if [[ -x "${candidate}" ]]; then
      COMFY_PYTHON="${candidate}"
      break
    fi
  done
fi

if [[ -z "${COMFY_PYTHON}" ]]; then
  COMFY_PYTHON="$(command -v python3 || command -v python || true)"
fi

if [[ -z "${COMFY_PYTHON}" ]]; then
  echo "ERROR: Could not find Python. Activate ComfyUI's Python environment or set PYTHON=/path/to/python." >&2
  exit 1
fi

echo "Using Python: ${COMFY_PYTHON} ($(${COMFY_PYTHON} --version 2>&1))"
"${COMFY_PYTHON}" "${SCRIPT_DIR}/install.py" --build-if-needed
echo
echo "Installation completed. Restart ComfyUI."
