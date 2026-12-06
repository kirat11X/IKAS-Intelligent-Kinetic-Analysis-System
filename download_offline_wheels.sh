#!/usr/bin/env bash
# =============================================================================
# download_offline_wheels.sh
# Downloads ALL Windows (win_amd64) + Python 3.11 compatible wheels for:
#   torch (CPU-only), torchvision, ultralytics, opencv-python, streamlit,
#   motmetrics, scipy, matplotlib, pillow, polars, psutil, pyyaml, requests
#
# Run this on your ONLINE Linux machine, then transfer ./yolo_packages/ to
# the Windows air-gapped PC via USB/HDD.
#
# On the Windows PC:
#   conda create -n ikas python=3.11 -y
#   conda activate ikas
#   pip install --no-index --find-links=.\yolo_packages\ -r requirements_win.txt
# =============================================================================

set -e
OUTDIR="./yolo_packages"
PY_VER="3.11"
PLAT="win_amd64"

mkdir -p "$OUTDIR"

echo "========================================================"
echo " Step 1: Download PyTorch (CPU-only) + TorchVision"
echo "========================================================"
# CPU-only torch for Windows. These are ~180MB total, not 2.5GB CUDA builds.
pip download torch==2.7.0 torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cpu \
    --platform "$PLAT" \
    --only-binary=:all: \
    --python-version "$PY_VER" \
    --no-deps \
    -d "$OUTDIR"

echo ""
echo "========================================================"
echo " Step 2: Download Ultralytics + all its dependencies"
echo "========================================================"
# ultralytics pulls in: scipy, pillow, matplotlib, pyyaml, psutil,
# ultralytics-thop, seaborn, requests, etc.
pip download ultralytics==8.4.62 \
    --platform "$PLAT" \
    --only-binary=:all: \
    --python-version "$PY_VER" \
    --no-deps \
    -d "$OUTDIR"

# Download ultralytics-thop separately (often missed)
pip download ultralytics-thop \
    --platform "$PLAT" \
    --only-binary=:all: \
    --python-version "$PY_VER" \
    --no-deps \
    -d "$OUTDIR"

echo ""
echo "========================================================"
echo " Step 3: Download Streamlit + dependencies"
echo "========================================================"
pip download streamlit \
    --platform "$PLAT" \
    --only-binary=:all: \
    --python-version "$PY_VER" \
    -d "$OUTDIR"

echo ""
echo "========================================================"
echo " Step 4: Download motmetrics"
echo "========================================================"
# motmetrics is pure-python so --only-binary may miss it; allow source dist too
pip download motmetrics \
    --platform "$PLAT" \
    --python-version "$PY_VER" \
    -d "$OUTDIR"

echo ""
echo "========================================================"
echo " Step 5: Download remaining core packages individually"
echo " (avoids pulling Linux/CUDA wheels by accident)"
echo "========================================================"

PACKAGES=(
    "scipy==1.17.1"
    "matplotlib==3.10.9"
    "pillow==12.2.0"
    "opencv-python==4.13.0.92"
    "pyyaml==6.0.3"
    "requests==2.34.2"
    "psutil==7.2.2"
    "polars==1.41.2"
    "numpy==2.4.6"
    "packaging==26.0"
    "networkx==3.6.1"
    "sympy==1.14.0"
    "filelock==3.29.1"
    "jinja2==3.1.6"
    "typing-extensions==4.15.0"
    "charset-normalizer==3.4.7"
    "certifi==2026.5.20"
    "idna==3.18"
    "urllib3==2.7.0"
    "six==1.17.0"
    "python-dateutil==2.9.0.post0"
    "pyparsing==3.3.2"
    "cycler==0.12.1"
    "kiwisolver==1.5.0"
    "fonttools==4.63.0"
    "contourpy==1.3.3"
    "mpmath==1.3.0"
    "markupsafe==3.0.3"
    "fsspec==2026.4.0"
    "setuptools"
    "wheel"
    "pip"
)

for pkg in "${PACKAGES[@]}"; do
    echo "  -> Downloading: $pkg"
    pip download "$pkg" \
        --platform "$PLAT" \
        --only-binary=:all: \
        --python-version "$PY_VER" \
        -d "$OUTDIR" \
        --quiet || \
    # Fallback: allow source dist for pure-python packages
    pip download "$pkg" \
        --python-version "$PY_VER" \
        -d "$OUTDIR" \
        --quiet
done

echo ""
echo "========================================================"
echo " Step 6: Generating requirements_win.txt"
echo "========================================================"
cat > ./requirements_win.txt << 'REQS'
torch==2.7.0
torchvision==0.22.0
ultralytics==8.4.62
ultralytics-thop
streamlit
motmetrics
scipy==1.17.1
matplotlib==3.10.9
pillow==12.2.0
opencv-python==4.13.0.92
pyyaml==6.0.3
requests==2.34.2
psutil==7.2.2
polars==1.41.2
numpy==2.4.6
packaging==26.0
networkx==3.6.1
sympy==1.14.0
filelock==3.29.1
jinja2==3.1.6
typing-extensions==4.15.0
charset-normalizer==3.4.7
certifi
idna==3.18
urllib3==2.7.0
six==1.17.0
python-dateutil==2.9.0.post0
REQS

echo ""
echo "========================================================"
echo " DONE! Summary:"
echo "========================================================"
echo "  Wheels folder : $OUTDIR/"
echo "  Requirements  : ./requirements_win.txt"
echo "  Total size    :"
du -sh "$OUTDIR"
echo ""
echo "Transfer both 'yolo_packages/' and 'requirements_win.txt'"
echo "to the Windows air-gapped PC, then run:"
echo ""
echo "  conda create -n ikas python=3.11 -y"
echo "  conda activate ikas"
echo "  pip install --no-index --find-links=.\\yolo_packages\\ -r requirements_win.txt"
echo ""
