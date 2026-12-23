#!/usr/bin/env bash
# Sanjeevani AI - Platform Launcher for macOS & Linux (Gradio-Free)

set -e

echo "======================================================================"
echo "      Sanjeevani AI - Text + Audio Multimodal API"
echo "======================================================================"
echo ""

if command -v python3 &>/dev/null; then
    PY_CMD="python3"
elif command -v python &>/dev/null; then
    PY_CMD="python"
else
    echo "[ERROR] Python 3 is not installed or not in PATH."
    exit 1
fi

if [ -d ".venv" ]; then
    source .venv/bin/activate
    PY_CMD="python"
elif [ -d "venv" ]; then
    source venv/bin/activate
    PY_CMD="python"
elif [ -n "$VIRTUAL_ENV" ]; then
    echo "[*] Using active virtual environment: $VIRTUAL_ENV"
fi

$PY_CMD -c "import fastapi, uvicorn, librosa, torch" &>/dev/null || {
    echo "[1/2] Installing required dependencies..."
    pip install -r requirements.txt
}

echo "[2/2] Starting Sanjeevani AI FastAPI Server..."
echo "  - Patient Portal:  http://localhost:8000/portal"
echo "  - REST API Docs:   http://localhost:8000/docs"
echo ""

export PYTHONIOENCODING=utf-8
$PY_CMD scripts/run_api.py
