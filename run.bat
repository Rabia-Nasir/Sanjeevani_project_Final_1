@echo off
chcp 65001 > nul
title Sanjeevani AI Multimodal API
echo ======================================================================
echo       Sanjeevani AI - Text + Audio Multimodal API (Gradio-Free)
echo ======================================================================
echo.

for /f "tokens=5" %%a in ('netstat -aon ^| findstr ":8000 "') do taskkill /f /pid %%a >nul 2>&1

if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
) else (
    set "PY_CMD=python"
)

%PY_CMD% -c "import fastapi, uvicorn, librosa, torch, transformers" >nul 2>&1
if %errorlevel% neq 0 (
    echo [1/2] Installing required dependencies from requirements.txt...
    %PY_CMD% -m pip install -r requirements.txt
    echo.
) else (
    echo [1/2] Dependencies verified (%PY_CMD%).
    echo.
)

echo [2/2] Starting Sanjeevani AI FastAPI Server...
echo  - Patient Portal:  http://localhost:8000/portal
echo  - REST API Docs:   http://localhost:8000/docs
echo.

start "" cmd /c "timeout /t 3 /nobreak >nul & start http://localhost:8000/portal"
set PYTHONIOENCODING=utf-8
%PY_CMD% scripts\run_api.py
pause
