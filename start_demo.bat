@echo off
cd /d "%~dp0"

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

"%PY_CMD%" -c "import numpy" >nul 2>&1
if not %errorlevel%==0 (
    echo [Hint] Please run start.bat once first to install numpy.
    pause
    exit /b 1
)

"%PY_CMD%" -X utf8 "run.py" --mock
