@echo off
setlocal enabledelayedexpansion

REM ====================================================================
REM  INSTALL.bat — IKAS Pipeline  ·  Air-Gapped Windows Installer
REM  ────────────────────────────────────────────────────────────────────
REM  WHAT THIS DOES (fully offline, NO internet required):
REM
REM    1. Installs Python 3.11 from the bundled installer inside
REM       .\python_installer\  (if not already installed)
REM    2. Creates a virtual environment at  .\ikas_env\
REM    3. Installs all 70 wheels from  .\yolo_packages\
REM    4. Verifies key imports
REM    5. Leaves you ready to run  RUN.bat
REM
REM  FOLDER LAYOUT EXPECTED (copy these next to this .bat file):
REM    INSTALL.bat             ← this script
REM    RUN.bat                 ← one-click launcher (also included)
REM    app.py                  ← Streamlit dashboard
REM    run_pipeline_e2e.py     ← pipeline entry point
REM    *.py                    ← all other pipeline scripts
REM    yolo_packages\          ← 70 offline wheels (440 MB)
REM    python_installer\       ← python-3.11.x-amd64.exe   (see below)
REM    models\                 ← YOLO model weights
REM    .streamlit\config.toml  ← Streamlit config
REM
REM  BUNDLING PYTHON 3.11 (do this once on your dev machine):
REM    Download:  https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
REM    Place it in:  .\python_installer\python-3.11.9-amd64.exe
REM    Then zip up the whole folder and carry it to the air-gapped PC.
REM
REM  USAGE ON AIR-GAPPED PC:
REM    1. Unzip the folder
REM    2. Double-click  INSTALL.bat   (run as Administrator if prompted)
REM    3. After install succeeds, double-click  RUN.bat  to start the app
REM ====================================================================

echo.
echo  ============================================================
echo   IKAS Fragment Kinetics Pipeline — Offline Installer
echo   Python 3.11  ^|  CPU-only PyTorch 2.7  ^|  70 packages
echo  ============================================================
echo.

REM ── Locate this script's directory so paths are always relative ──────
set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

REM ── Variables ────────────────────────────────────────────────────────
set "VENV_DIR=%SCRIPT_DIR%ikas_env"
set "WHEELS_DIR=%SCRIPT_DIR%yolo_packages"
set "PY_INSTALLER_DIR=%SCRIPT_DIR%python_installer"
set "PYTHON_EXE=%VENV_DIR%\Scripts\python.exe"
set "PIP_EXE=%VENV_DIR%\Scripts\pip.exe"

REM ════════════════════════════════════════════════════════════════════
REM  STEP 1 — Check / Install Python 3.11
REM ════════════════════════════════════════════════════════════════════
echo  [1/4] Checking for Python 3.11 ...

REM Try the venv python first (re-run scenario)
if exist "%PYTHON_EXE%" (
    "%PYTHON_EXE%" --version 2>nul | findstr /C:"3.11" >nul
    if !ERRORLEVEL! == 0 (
        echo        Found venv Python: %PYTHON_EXE%
        goto :step2_venv_exists
    )
)

REM Try system python
python --version 2>nul | findstr /C:"3.11" >nul
if %ERRORLEVEL% == 0 (
    echo        Found system Python 3.11 — will use it.
    set "SYS_PYTHON=python"
    goto :step1_done
)

REM Try py launcher
py -3.11 --version 2>nul | findstr /C:"3.11" >nul
if %ERRORLEVEL% == 0 (
    echo        Found py launcher with Python 3.11.
    set "SYS_PYTHON=py -3.11"
    goto :step1_done
)

REM ── Python 3.11 not found — run bundled installer ────────────────────
echo        Python 3.11 not found on this machine.
echo        Looking for bundled installer in .\python_installer\ ...

if not exist "%PY_INSTALLER_DIR%\" (
    echo.
    echo  ERROR: .\python_installer\ folder not found.
    echo.
    echo  Please place the Python 3.11 installer here:
    echo    %PY_INSTALLER_DIR%\python-3.11.x-amd64.exe
    echo.
    echo  Download it from (on a machine WITH internet):
    echo    https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe
    echo.
    pause & exit /b 1
)

set "PY_SETUP="
for %%f in ("%PY_INSTALLER_DIR%\python-3.11*.exe") do set "PY_SETUP=%%f"

if "%PY_SETUP%"=="" (
    echo.
    echo  ERROR: No python-3.11*.exe found in .\python_installer\
    echo  Expected file:  python-3.11.9-amd64.exe  (or similar)
    echo.
    pause & exit /b 1
)

echo        Installing Python 3.11 silently ...
echo        (This window may seem unresponsive for ~30 seconds — please wait)
echo.
"%PY_SETUP%" /quiet InstallAllUsers=0 PrependPath=1 Include_test=0 Include_doc=0 Include_launcher=1

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  ERROR: Python installer failed (exit code %ERRORLEVEL%).
    echo  Try running INSTALL.bat as Administrator.
    echo.
    pause & exit /b 1
)

REM Refresh PATH so the newly installed python is visible
set "PATH=%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"
set "SYS_PYTHON=python"

python --version 2>nul | findstr /C:"3.11" >nul
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  ERROR: Python 3.11 installed but still not found in PATH.
    echo  Please restart this script or open a NEW Command Prompt and re-run.
    echo.
    pause & exit /b 1
)
echo        Python 3.11 installed successfully.

:step1_done
echo.

REM ════════════════════════════════════════════════════════════════════
REM  STEP 2 — Create virtual environment
REM ════════════════════════════════════════════════════════════════════
echo  [2/4] Creating virtual environment at .\ikas_env\ ...

if exist "%VENV_DIR%\" (
    echo        .\ikas_env\ already exists — skipping creation.
    goto :step2_venv_exists
)

%SYS_PYTHON% -m venv "%VENV_DIR%"
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  ERROR: Failed to create virtual environment.
    echo  Make sure Python 3.11 is installed and working.
    echo.
    pause & exit /b 1
)
echo        Virtual environment created.
echo.

:step2_venv_exists

REM ════════════════════════════════════════════════════════════════════
REM  STEP 3 — Install all wheels (fully offline)
REM ════════════════════════════════════════════════════════════════════
echo  [3/4] Installing packages from .\yolo_packages\ (offline) ...
echo        (No internet connection needed — all wheels are local)
echo.

if not exist "%WHEELS_DIR%\" (
    echo  ERROR: .\yolo_packages\ folder not found.
    echo         Make sure this folder is in the same directory as INSTALL.bat.
    pause & exit /b 1
)

REM Upgrade pip first (offline — use bundled pip wheel if present)
"%PYTHON_EXE%" -m pip install --upgrade pip --no-index --find-links="%WHEELS_DIR%" 2>nul
REM Fall through even if pip upgrade fails (not critical)

"%PIP_EXE%" install --no-index --find-links="%WHEELS_DIR%" ^
    torch==2.7.0 ^
    torchvision==0.22.0 ^
    ultralytics==8.4.62 ^
    ultralytics-thop ^
    opencv-python ^
    scipy ^
    matplotlib ^
    pillow ^
    numpy ^
    pandas ^
    polars ^
    psutil ^
    pyyaml ^
    requests ^
    networkx ^
    sympy ^
    filelock ^
    fsspec ^
    jinja2 ^
    packaging ^
    typing-extensions ^
    six ^
    python-dateutil ^
    certifi ^
    idna ^
    urllib3 ^
    streamlit ^
    motmetrics ^
    colorama ^
    tzdata ^
    xmltodict ^
    gitpython ^
    pyarrow ^
    altair ^
    protobuf ^
    pydeck ^
    watchdog ^
    anyio ^
    starlette ^
    uvicorn ^
    httptools ^
    websockets ^
    click ^
    blinker ^
    cachetools ^
    tenacity ^
    toml ^
    jsonschema ^
    attrs ^
    referencing ^
    narwhals ^
    python-multipart ^
    itsdangerous ^
    h11 ^
    rpds-py ^
    markupsafe ^
    smmap ^
    gitdb ^
    mpmath ^
    contourpy ^
    kiwisolver ^
    fonttools ^
    pyparsing ^
    cycler ^
    charset-normalizer

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo  WARNING: One or more packages may have failed to install.
    echo  Check the output above. Common cause: a wheel for your exact
    echo  Python/Windows version is missing from .\yolo_packages\.
    echo.
    echo  Press any key to continue to the verification step anyway ...
    pause >nul
)

echo.

REM ════════════════════════════════════════════════════════════════════
REM  STEP 4 — Verify key imports
REM ════════════════════════════════════════════════════════════════════
echo  [4/4] Verifying installation ...
echo.

"%PYTHON_EXE%" -c "import torch;        print('  [OK] torch         :', torch.__version__, '| CUDA:', torch.cuda.is_available())"
"%PYTHON_EXE%" -c "import ultralytics;  print('  [OK] ultralytics   :', ultralytics.__version__)"
"%PYTHON_EXE%" -c "import cv2;          print('  [OK] opencv        :', cv2.__version__)"
"%PYTHON_EXE%" -c "import streamlit;    print('  [OK] streamlit     :', streamlit.__version__)"
"%PYTHON_EXE%" -c "import scipy;        print('  [OK] scipy         :', scipy.__version__)"
"%PYTHON_EXE%" -c "import numpy;        print('  [OK] numpy         :', numpy.__version__)"
"%PYTHON_EXE%" -c "import pandas;       print('  [OK] pandas        :', pandas.__version__)"
"%PYTHON_EXE%" -c "import motmetrics;   print('  [OK] motmetrics    : OK')"
"%PYTHON_EXE%" -c "import matplotlib;   print('  [OK] matplotlib    :', matplotlib.__version__)"

echo.
echo  ============================================================
echo   INSTALL COMPLETE
echo.
echo   The IKAS pipeline is ready.
echo   To start the Streamlit dashboard, run:
echo.
echo       RUN.bat
echo.
echo   Or manually:
echo       ikas_env\Scripts\activate
echo       streamlit run app.py
echo  ============================================================
echo.
pause
endlocal
