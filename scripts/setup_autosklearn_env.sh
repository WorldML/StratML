#!/usr/bin/env bash
# ==============================================================================
# scripts/setup_autosklearn_env.sh
# ------------------------------------------------------------------------------
# Sets up an isolated Python 3.9 virtual environment for Auto-sklearn 0.15.0.
# Required because Auto-sklearn 0.15.0 strictly requires:
# - Python <= 3.9 (incompatible with host Python 3.12)
# - scikit-learn 0.24.x (incompatible with host scikit-learn 1.8.x)
# - NumPy < 2.0.0 (incompatible with host NumPy 2.4.x)
# ==============================================================================

set -euo pipefail

ENV_DIR="${1:-.venv-autosklearn}"
PYTHON_BIN="${2:-python3.9}"

echo "=========================================================="
echo " StratML Phase 5: Setting up Isolated Auto-sklearn Env"
echo " Target directory: ${ENV_DIR}"
echo " Base Python:      ${PYTHON_BIN}"
echo "=========================================================="

if ! command -v "${PYTHON_BIN}" &> /dev/null; then
    echo "[ERROR] ${PYTHON_BIN} could not be found."
    echo "Please install Python 3.9 on your system:"
    echo "  Ubuntu/Debian: sudo apt update && sudo apt install -y python3.9 python3.9-venv python3.9-dev swig build-essential"
    echo "  Conda:         conda create -y -n autosklearn python=3.9 swig && conda activate autosklearn"
    exit 1
fi

echo "--> Creating virtual environment at ${ENV_DIR}..."
"${PYTHON_BIN}" -m venv "${ENV_DIR}"

# Determine activate script and pip
if [[ -f "${ENV_DIR}/bin/activate" ]]; then
    # Linux / macOS
    source "${ENV_DIR}/bin/activate"
    PIP_EXEC="${ENV_DIR}/bin/pip"
    PY_EXEC="${ENV_DIR}/bin/python"
elif [[ -f "${ENV_DIR}/Scripts/activate" ]]; then
    # Windows
    source "${ENV_DIR}/Scripts/activate"
    PIP_EXEC="${ENV_DIR}/Scripts/pip.exe"
    PY_EXEC="${ENV_DIR}/Scripts/python.exe"
fi

echo "--> Upgrading base packaging tools..."
"${PIP_EXEC}" install --upgrade pip setuptools wheel

echo "--> Installing compatible foundational scientific stack (NumPy 1.22, SciPy 1.7, Pandas 1.4, scikit-learn 0.24.2)..."
"${PIP_EXEC}" install "numpy>=1.20.0,<2.0.0" "scipy>=1.7.0,<1.8.0" "pandas>=1.4.0,<1.5.0" "scikit-learn>=0.24.0,<0.25.0"

echo "--> Installing Auto-sklearn 0.15.0..."
"${PIP_EXEC}" install "auto-sklearn==0.15.0"

echo "--> Verifying Auto-sklearn installation..."
"${PY_EXEC}" -c "import autosklearn; print('[SUCCESS] Auto-sklearn successfully imported. Version:', autosklearn.__version__)"

echo ""
echo "=========================================================="
echo " Setup complete!"
echo " Export environment variable to use with StratML:"
echo "   export STRATML_AUTOSKLEARN_PYTHON=\"$(pwd)/${ENV_DIR}/bin/python\""
echo "=========================================================="
