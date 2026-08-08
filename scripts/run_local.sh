#!/usr/bin/env bash
set -e

echo "================================================================="
echo "⚡ ADAPTWELD HACKATHON LOCAL LAUNCH SCRIPT"
echo "================================================================="

# Determine repository root directory dynamically
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
REPO_ROOT="$( dirname "$SCRIPT_DIR" )"
cd "$REPO_ROOT"

echo "📂 Repository Root: $REPO_ROOT"

# 1. Verify Python availability
PYTHON_CMD="python3"
if ! command -v $PYTHON_CMD &> /dev/null; then
    PYTHON_CMD="python"
fi

PY_VER=$($PYTHON_CMD -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
echo "🐍 Detected Python Version: $PY_VER"

# 2. Setup Virtual Environment if missing
if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment (.venv)..."
    $PYTHON_CMD -m venv .venv
fi

# Activate virtual environment
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
elif [ -f ".venv/Scripts/activate" ]; then
    source .venv/Scripts/activate
fi

# 3. Install requirements
echo "📥 Installing / verifying package dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# 4. Run Setup Verification
echo "🔍 Running environment & artifact setup checks..."
python scripts/setup_check.py

# 5. Run Bytecode Compilation
echo "⚙️ Compiling Python modules..."
python -m compileall . > /dev/null

# 6. Run Automated Test Suite
echo "🧪 Running full automated test suite..."
python -m pytest tests/

# 7. Launch Streamlit Application
echo "================================================================="
echo "🚀 LAUNCHING ADAPTWELD DASHBOARD ON http://localhost:8501"
echo "================================================================="
streamlit run app.py
