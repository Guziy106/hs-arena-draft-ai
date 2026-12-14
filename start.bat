@echo off
cd /d "%~dp0"

set "PY_CMD="
set "PYW_CMD="

if exist ".venv\Scripts\python.exe" (
    set "PY_CMD=.venv\Scripts\python.exe"
    if exist ".venv\Scripts\pythonw.exe" set "PYW_CMD=.venv\Scripts\pythonw.exe"
    goto :check_numpy
)

where python >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=python"
    where pythonw >nul 2>&1
    if %errorlevel%==0 set "PYW_CMD=pythonw"
    goto :check_numpy
)

echo [ERROR] Python 3.10+ not found!
echo Please install Python from https://www.python.org/downloads/ (check "Add python.exe to PATH").
pause
exit /b 1

:check_numpy
"%PY_CMD%" -c "import numpy" >nul 2>&1
if %errorlevel%==0 goto :launch

echo [Setup] First-time setup: creating local .venv and installing numpy (~15MB)...
"%PY_CMD%" -m venv .venv
if not %errorlevel%==0 (
    echo [ERROR] Failed to create virtual environment.
    pause
    exit /b 1
)
set "PY_CMD=.venv\Scripts\python.exe"
if exist ".venv\Scripts\pythonw.exe" set "PYW_CMD=.venv\Scripts\pythonw.exe"

"%PY_CMD%" -m pip install --no-cache-dir -i https://pypi.tuna.tsinghua.edu.cn/simple -r requirements.txt
if not %errorlevel%==0 (
    echo [Setup] Mirror failed, retrying official PyPI...
    "%PY_CMD%" -m pip install --no-cache-dir -r requirements.txt
)
if not %errorlevel%==0 (
    echo [ERROR] Failed to install numpy. Please check your network.
    pause
    exit /b 1
)

:launch
if not exist "probe\bin\ArenaDraftProbe.exe" (
    echo [ERROR] Missing probe\bin\ArenaDraftProbe.exe
    pause
    exit /b 1
)

if defined PYW_CMD (
    start "" "%PYW_CMD%" -X utf8 "run.py"
) else (
    start "" "%PY_CMD%" -X utf8 "run.py"
)
