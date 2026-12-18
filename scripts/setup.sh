
#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
VENV_DIR="${PROJECT_ROOT}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
HOST_OS="$(uname -s)"

# --------------------------------------------------
# Package indexes
# --------------------------------------------------

case "${HOST_OS}" in
    Darwin)
        DEFAULT_TORCH_INDEX_URL=""
        ;;
    Linux)
        DEFAULT_TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"
        ;;
    *)
        printf 'Error: unsupported operating system: %s\n' "${HOST_OS}" >&2
        exit 1
        ;;
esac

# PyTorch CUDA wheel index
TORCH_INDEX_URL="${TORCH_INDEX_URL-${DEFAULT_TORCH_INDEX_URL}}"

# General Python package index.
# Default: official PyPI, instead of a potentially unreliable mirror.
PYPI_INDEX_URL="${PYPI_INDEX_URL:-https://pypi.org/simple}"

# --------------------------------------------------
# Check Python
# --------------------------------------------------

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    printf 'Error: %s was not found. Install Python 3.10+ or set PYTHON=/path/to/python.\n' "${PYTHON_BIN}" >&2
    exit 1
fi

if ! "${PYTHON_BIN}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    printf 'Error: Python 3.10 or newer is required (selected: %s).\n' "$("${PYTHON_BIN}" --version 2>&1)" >&2
    exit 1
fi

printf 'Using Python: %s\n' "$("${PYTHON_BIN}" --version 2>&1)"
printf 'Python executable: %s\n' "$(command -v "${PYTHON_BIN}")"
printf 'PyPI index: %s\n' "${PYPI_INDEX_URL}"

# --------------------------------------------------
# Create virtual environment
# --------------------------------------------------

if [[ ! -x "${VENV_PYTHON}" ]]; then
    if [[ -e "${VENV_DIR}" ]]; then
        printf 'Error: %s exists but is not a usable virtual environment.\n' "${VENV_DIR}" >&2
        printf 'Move it aside and rerun setup.\n' >&2
        exit 1
    fi

    "${PYTHON_BIN}" -m venv "${VENV_DIR}" || {
        printf 'Error: could not create the virtual environment.\n' >&2
        printf 'On Ubuntu, install python3-venv and retry.\n' >&2
        exit 1
    }
fi

if ! "${VENV_PYTHON}" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
    printf 'Error: unsupported Python version in .venv.\n' >&2
    printf 'Remove .venv and rerun with PYTHON=python3.10+.\n' >&2
    exit 1
fi

# --------------------------------------------------
# Upgrade pip
# --------------------------------------------------

"${VENV_PYTHON}" -m pip install \
    --index-url "${PYPI_INDEX_URL}" \
    --upgrade pip setuptools wheel

# --------------------------------------------------
# Install PyTorch
# --------------------------------------------------

if [[ -n "${TORCH_INDEX_URL}" ]]; then
    "${VENV_PYTHON}" -m pip install \
        --index-url "${TORCH_INDEX_URL}" \
        --extra-index-url "${PYPI_INDEX_URL}" \
        'torch>=2.2'
else
    "${VENV_PYTHON}" -m pip install \
        --index-url "${PYPI_INDEX_URL}" \
        'torch>=2.2'
fi

# --------------------------------------------------
# Install project dependencies
# --------------------------------------------------

"${VENV_PYTHON}" -m pip install \
    --index-url "${PYPI_INDEX_URL}" \
    'numpy>=1.26' \
    'matplotlib>=3.8'

# --------------------------------------------------
# Install project in editable mode
# --------------------------------------------------

# Dependencies have already been installed.
# Avoid isolated build environment dependency resolution.
"${VENV_PYTHON}" -m pip install \
    --no-build-isolation \
    --no-deps \
    --editable "${PROJECT_ROOT}"

# --------------------------------------------------
# Run tests
# --------------------------------------------------

"${VENV_PYTHON}" -m unittest discover \
    -s "${PROJECT_ROOT}/tests" \
    -v

# --------------------------------------------------
# Verify installation
# --------------------------------------------------

"${VENV_PYTHON}" -c '
import platform
import numpy
import matplotlib
import torch

print("\n========== Environment Report ==========")
print("Platform:", platform.platform())
print("NumPy:", numpy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda or "not included")

if torch.cuda.is_available():
    print("CUDA device:", torch.cuda.get_device_name(0))
elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
    print("Apple MPS device: available")
else:
    print("No GPU backend detected; CPU execution is available.")

print("=========================================\n")
'

# --------------------------------------------------
# CUDA check
# --------------------------------------------------

if [[ "${HOST_OS}" == "Linux" ]] && ! "${VENV_PYTHON}" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    printf 'WARNING: CUDA is unavailable on Linux.\n' >&2
    printf 'Check NVIDIA driver with: nvidia-smi\n' >&2
    printf 'You may need a different PyTorch CUDA wheel index.\n' >&2
fi

printf '\nSetup complete!\n'
printf 'Activate the project environment with:\n'
printf '  source "%s/bin/activate"\n' "${VENV_DIR}"
