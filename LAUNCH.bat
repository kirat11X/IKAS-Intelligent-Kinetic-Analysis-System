@echo off
setlocal enabledelayedexpansion

REM ====================================================================
REM  LAUNCH.bat — IKAS Pipeline  ·  Smart Auto-Setup Launcher
REM  ────────────────────────────────────────────────────────────────────
REM  This is the ALL-IN-ONE script for end users.
REM  Double-click this and it will:
REM
REM    1. Check if .\ikas_env\ already has all key dependencies.
REM       → If YES: Start Streamlit immediately.
REM       → If NO:  Run the full INSTALL process, then start Streamlit.
REM
REM  You never need to manually decide between INSTALL and RUN.
REM  Just always use  LAUNCH.bat
REM ====================================================================

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

set "VENV_DIR=%SCRIPT_DIR%ikas_env"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "STREAMLIT_EXE=%VENV_DIR%\Scripts\streamlit.exe"
set "WHEELS_DIR=%SCRIPT_DIR%yolo_packages"

echo.
echo  ============================================================
echo   IKAS Fragment Kinetics Pipeline
echo   Auto-Setup and Launch
echo  ============================================================
echo.

REM ════════════════════════════════════════════════════════════════════
REM  CHECK: Are all critical packages already installed?
REM ════════════════════════════════════════════════════════════════════

set "NEEDS_INSTALL=0"

if not exist "%PYTHON_EXE%" (
    echo  [ ] Virtual environment not found. Will install now.
    set "NEEDS_INSTALL=1"
    goto :do_install_check_done
)

if not exist "%STREAMLIT_EXE%" (
    echo  [ ] Streamlit not installed. Will install now.
    set "NEEDS_INSTALL=1"
    goto :do_install_check_done
)

REM Quick import check for all critical packages
echo  Checking installed packages ...
"%PYTHON_EXE%" -c "import torch, ultralytics, cv2, streamlit, scipy, numpy, pandas, motmetrics, matplotlib" 2>nul
if %ERRORLEVEL% NEQ 0 (
    echo  [ ] Some packages are missing. Will install now.
    set "NEEDS_INSTALL=1"
    goto :do_install_check_done
)

echo  [OK] All dependencies found.
:do_install_check_done

REM ════════════════════════════════════════════════════════════════════
REM  INSTALL if needed
REM ════════════════════════════════════════════════════════════════════
if "%NEEDS_INSTALL%"=="1" (
    echo.
    echo  Running installation ...
    echo  ────────────────────────────────────────────────────────────────
    call "%SCRIPT_DIR%INSTALL.bat"
    REM After INSTALL.bat finishes, verify it worked
    if not exist "%PYTHON_EXE%" (
        echo.
        echo  ERROR: Installation did not complete successfully.
        echo  Please review the errors above and re-run INSTALL.bat manually.
        pause & exit /b 1
    )
    "%PYTHON_EXE%" -c "import torch, ultralytics, cv2, streamlit" 2>nul
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo  ERROR: Critical packages still missing after install.
        echo  Please check INSTALL.bat output above.
        pause & exit /b 1
    )
    echo.
    echo  Installation complete! Starting Streamlit now ...
    echo.
)

REM ════════════════════════════════════════════════════════════════════
REM  LAUNCH Streamlit
REM ════════════════════════════════════════════════════════════════════
if not exist "%SCRIPT_DIR%app.py" (
    echo  ERROR: app.py not found in %SCRIPT_DIR%
    echo  Make sure you are running LAUNCH.bat from the pipeline folder.
    pause & exit /b 1
)

echo  Starting IKAS Dashboard at:  http://localhost:8501
echo  The browser should open automatically.
echo.
echo  Press Ctrl+C to stop.
echo.

"%STREAMLIT_EXE%" run "%SCRIPT_DIR%app.py" ^
    --server.port 8501 ^
    --server.headless false ^
    --browser.gatherUsageStats false ^
    --server.fileWatcherType none

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  Streamlit exited with error code %ERRORLEVEL%.
    pause
)

endlocal
