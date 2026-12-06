@echo off
REM ================================================================
REM  install_offline_windows.bat
REM  One-click offline install for IKAS project on Windows (air-gapped)
REM  - Python 3.11 | CPU-only PyTorch | win_amd64
REM  - 70 wheels, 440MB — fully self-contained, NO internet needed
REM
REM  WHAT IT DOES:
REM    1. Creates conda env 'ikas' with Python 3.11
REM    2. Installs ALL packages from .\yolo_packages\ (local only)
REM    3. Verifies key imports work
REM
REM  USAGE:
REM    Open Anaconda Prompt  ->  navigate to this folder  ->  run:
REM      install_offline_windows.bat
REM ================================================================

echo.
echo  ============================================================
echo   IKAS Offline Environment Installer
echo   Python 3.11 ^| CPU-only PyTorch 2.7 ^| 70 packages
echo  ============================================================
echo.

REM ── Check conda is available ─────────────────────────────────────────────────
where conda >nul 2>&1
IF %ERRORLEVEL% NEQ 0 (
    echo  ERROR: conda not found. Open Anaconda Prompt and try again.
    pause & exit /b 1
)

REM ── Check yolo_packages folder exists ────────────────────────────────────────
IF NOT EXIST ".\yolo_packages\" (
    echo  ERROR: .\yolo_packages\ folder not found.
    echo         Copy the yolo_packages\ folder next to this .bat file.
    pause & exit /b 1
)

REM ── Step 1: Create conda env ─────────────────────────────────────────────────
echo  [1/3] Creating conda env 'ikas' with Python 3.11 ...
conda create -n ikas python=3.11 -y
IF %ERRORLEVEL% NEQ 0 (
    echo  ERROR: Failed to create conda env. It may already exist.
    echo         To overwrite: conda env remove -n ikas -y   then re-run.
    pause & exit /b 1
)

REM ── Step 2: Activate env ─────────────────────────────────────────────────────
echo.
echo  [2/3] Activating 'ikas' ...
call conda activate ikas
IF %ERRORLEVEL% NEQ 0 (
    echo  ERROR: Activation failed. Make sure conda init has been run once.
    pause & exit /b 1
)

REM ── Step 3: Install everything from local folder ──────────────────────────────
echo.
echo  [3/3] Installing all packages from .\yolo_packages\ ...
echo        (Fully offline — no internet required)
echo.

pip install --no-index --find-links=.\yolo_packages ^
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

IF %ERRORLEVEL% NEQ 0 (
    echo.
    echo  WARNING: One or more packages failed. Check output above.
    echo  Try running pip manually for failed packages.
    pause
    exit /b 1
)

REM ── Step 4: Verify key imports ────────────────────────────────────────────────
echo.
echo  ============================================================
echo   Verifying installation...
echo  ============================================================
echo.

python -c "import torch; print('  torch        :', torch.__version__, '| CUDA:', torch.cuda.is_available())"
python -c "import ultralytics; print('  ultralytics  :', ultralytics.__version__)"
python -c "import cv2; print('  opencv       :', cv2.__version__)"
python -c "import streamlit; print('  streamlit    :', streamlit.__version__)"
python -c "import scipy; print('  scipy        :', scipy.__version__)"
python -c "import numpy; print('  numpy        :', numpy.__version__)"
python -c "import pandas; print('  pandas       :', pandas.__version__)"
python -c "import motmetrics; print('  motmetrics   : OK')"
python -c "import matplotlib; print('  matplotlib   :', matplotlib.__version__)"

echo.
echo  ============================================================
echo   SUCCESS! Conda env 'ikas' is ready.
echo.
echo   To run your app:
echo     conda activate ikas
echo     streamlit run app.py
echo  ============================================================
echo.
pause
