@echo off
setlocal EnableExtensions
cd /d "%~dp0"

title Robo Soccer 3D Simulator

if exist ".venv\Scripts\python.exe" goto :check_deps

echo ==================================================
echo   Robo Soccer 3D Simulator - First-Time Setup
echo ==================================================
echo.

set "PY_CMD="
for %%V in (3.13 3.12 3.11 3.10) do (
    if not defined PY_CMD (
        py -%%V --version >nul 2>&1 && set "PY_CMD=py -%%V"
    )
)
if not defined PY_CMD (
    py -3 --version >nul 2>&1 && set "PY_CMD=py -3"
)
if not defined PY_CMD (
    python --version >nul 2>&1 && set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [ERROR] Python was not found on this PC.
    echo.
    echo Please install Python 3.11 - 3.13 from https://www.python.org/downloads/
    echo and check "Add python.exe to PATH" during installation, then run play.bat again.
    echo.
    pause
    exit /b 1
)

echo Using %PY_CMD% to create virtual environment (.venv)...
%PY_CMD% -m venv .venv
if errorlevel 1 (
    echo [ERROR] Failed to create .venv.
    pause
    exit /b 1
)

:check_deps
".venv\Scripts\python.exe" -c "import direct, panda3d, numpy, PIL" >nul 2>&1
if errorlevel 1 (
    echo Installing required packages (panda3d, numpy, pillow)...
    echo This only happens once and may take a minute.
    echo.
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo [ERROR] Package installation failed.
        echo Make sure you have internet access and Python 3.10 - 3.13 installed.
        pause
        exit /b 1
    )
)

echo Launching Robo Soccer 3D Simulator...
".venv\Scripts\python.exe" run.py
if errorlevel 1 (
    echo.
    echo [ERROR] The simulator exited with an error. See details above.
    pause
    exit /b 1
)

endlocal
