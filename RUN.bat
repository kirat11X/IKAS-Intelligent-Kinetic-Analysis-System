@echo off
setlocal enabledelayedexpansion

REM ====================================================================
REM  RUN.bat — IKAS Pipeline  ·  One-Click Streamlit Launcher
REM  ────────────────────────────────────────────────────────────────────
REM  Starts the IKAS Streamlit dashboard using the local virtual env.
REM
REM  REQUIREMENTS:
REM    Run INSTALL.bat first to create .\ikas_env\ and install packages.
REM
REM  USAGE:
REM    Double-click RUN.bat
REM    The browser will open automatically at  http://localhost:8501
REM    Press Ctrl+C in this window to stop the server.
REM ====================================================================

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "PYTHON_EXE=%SCRIPT_DIR%ikas_env\Scripts\python.exe"
set "STREAMLIT_EXE=%SCRIPT_DIR%ikas_env\Scripts\streamlit.exe"

echo.
echo  ============================================================
echo   IKAS Fragment Kinetics Pipeline
echo   Starting Streamlit Dashboard ...
echo  ============================================================
echo.

REM ── Verify the virtual environment exists ────────────────────────────
if not exist "%PYTHON_EXE%" (
    echo  ERROR: Virtual environment not found at .\ikas_env\
    echo.
    echo  Please run INSTALL.bat first to set up the environment.
    echo.
    pause & exit /b 1
)

REM ── Verify Streamlit is installed ────────────────────────────────────
if not exist "%STREAMLIT_EXE%" (
    echo  ERROR: Streamlit executable not found.
    echo  The installation may be incomplete.
    echo.
    echo  Please re-run INSTALL.bat to repair the environment.
    echo.
    pause & exit /b 1
)

REM ── Verify app.py exists ─────────────────────────────────────────────
if not exist "%SCRIPT_DIR%app.py" (
    echo  ERROR: app.py not found in %SCRIPT_DIR%
    echo  Make sure you are running RUN.bat from the pipeline folder.
    echo.
    pause & exit /b 1
)

echo  Starting server at:  http://localhost:8501
echo  Opening browser automatically ...
echo.
echo  Press Ctrl+C to stop the server.
echo.

REM ── Launch Streamlit ─────────────────────────────────────────────────
"%STREAMLIT_EXE%" run "%SCRIPT_DIR%app.py" ^
    --server.port 8501 ^
    --server.headless false ^
    --browser.gatherUsageStats false ^
    --server.fileWatcherType none

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  Streamlit exited with an error (code %ERRORLEVEL%).
    echo  Check the output above for details.
    echo.
    pause
)

endlocal
