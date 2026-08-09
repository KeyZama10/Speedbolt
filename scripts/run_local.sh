#!/usr/bin/env bash
# scripts/run_local.sh — AdaptWeld Portable Local Hackathon Launcher

# 1. Resolve project root directory dynamically
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PROJECT_ROOT}"

echo "========================================"
echo "⚡ ADAPTWELD LOCAL HACKATHON LAUNCHER"
echo "========================================"
echo "Project Root: ${PROJECT_ROOT}"

# 2. Activate virtual environment if available
if [ -d "${PROJECT_ROOT}/.venv" ]; then
    echo "📦 Activating virtual environment (.venv)..."
    source "${PROJECT_ROOT}/.venv/bin/activate"
fi

# 3. Verify setup checks
echo "🔍 Running environment setup verification..."
python "${PROJECT_ROOT}/scripts/setup_check.py"

if [ $? -ne 0 ]; then
    echo "⚠️ Setup check failed! Please fix issues above before launching."
    exit 1
fi

# 4. Launch Streamlit application
echo "🚀 Launching AdaptWeld Streamlit Application..."
echo "🌐 Local Host URL: http://localhost:8501"
echo "========================================"

streamlit run "${PROJECT_ROOT}/app.py" --server.port 8501
