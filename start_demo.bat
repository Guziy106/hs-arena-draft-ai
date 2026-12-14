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

echo.
echo === HS Arena Draft AI Demo ===
echo   [1] 3-choose-1 + Legendary Package Demo (Death Knight)
echo   [2] Underground 35-cut-5 Redraft Cut Demo (Death Knight 12-1)
echo.
set "DEMO_CHOICE=1"
set /p "DEMO_CHOICE=Select demo [1/2, default 1]: "

if "%DEMO_CHOICE%"=="2" (
    "%PY_CMD%" -X utf8 "run.py" --mock-cut
) else (
    "%PY_CMD%" -X utf8 "run.py" --mock
)
