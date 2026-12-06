#!/usr/bin/env bash
# =============================================================================
#  pack_for_airgap.sh  —  IKAS Pipeline  ·  Air-Gap Packaging Helper
#  ─────────────────────────────────────────────────────────────────────────────
#  Run this script on your DEVELOPMENT (internet-connected) Linux machine.
#  It assembles everything into a single  ikas_pipeline.zip  you can
#  carry to the air-gapped Windows PC.
#
#  WHAT IT BUNDLES:
#    ✓  All Python source files (*.py, .streamlit/, models/, ikas_project/)
#    ✓  yolo_packages/     — 70 offline Windows wheels
#    ✓  python_installer/  — Python 3.11 Windows installer (downloaded here)
#    ✓  INSTALL.bat / RUN.bat / LAUNCH.bat
#    ✓  README_AIRGAP.txt
#
#  WHAT IT SKIPS (too large / not needed):
#    ✗  base_env.tar.gz   (3 GB — Linux conda env, not needed on Windows)
#    ✗  *.zip data files
#    ✗  __pycache__, .git, scratch/
#
#  OUTPUT:
#    ./ikas_pipeline.zip   (~550 MB total, dominated by torch + wheels)
#
#  USAGE:
#    chmod +x pack_for_airgap.sh
#    ./pack_for_airgap.sh
# =============================================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_ZIP="$SCRIPT_DIR/ikas_pipeline.zip"
TEMP_DIR="$SCRIPT_DIR/_pack_temp"
PY_INSTALLER_DIR="$TEMP_DIR/python_installer"
PY_VERSION="3.11.9"
PY_URL="https://www.python.org/ftp/python/${PY_VERSION}/python-${PY_VERSION}-amd64.exe"

echo ""
echo "  ============================================================"
echo "   IKAS Pipeline — Air-Gap Packaging Script"
echo "  ============================================================"
echo ""

# ── Clean previous temp ──────────────────────────────────────────────────────
rm -rf "$TEMP_DIR"
mkdir -p "$TEMP_DIR/python_installer"

# ── Download Python 3.11 Windows installer (only if not already present) ─────
PY_INSTALLER_LOCAL="$SCRIPT_DIR/python_installer/python-${PY_VERSION}-amd64.exe"
if [ -f "$PY_INSTALLER_LOCAL" ]; then
    echo "  [OK] Python installer already present — skipping download."
    cp "$PY_INSTALLER_LOCAL" "$PY_INSTALLER_DIR/"
else
    echo "  [1/3] Downloading Python ${PY_VERSION} Windows installer ..."
    echo "        URL: $PY_URL"
    mkdir -p "$SCRIPT_DIR/python_installer"
    wget -q --show-progress -O "$PY_INSTALLER_LOCAL" "$PY_URL"
    cp "$PY_INSTALLER_LOCAL" "$PY_INSTALLER_DIR/"
    echo "        Saved to: python_installer/python-${PY_VERSION}-amd64.exe"
fi

echo ""
echo "  [2/3] Assembling bundle ..."

# ── Copy all pipeline source files ───────────────────────────────────────────
for f in "$SCRIPT_DIR"/*.py; do
    [ -f "$f" ] && cp "$f" "$TEMP_DIR/"
done

for f in "$SCRIPT_DIR"/*.bat; do
    [ -f "$f" ] && cp "$f" "$TEMP_DIR/"
done

for f in "$SCRIPT_DIR"/*.yaml "$SCRIPT_DIR"/*.yml "$SCRIPT_DIR"/*.toml "$SCRIPT_DIR"/*.txt "$SCRIPT_DIR"/*.md; do
    [ -f "$f" ] && cp "$f" "$TEMP_DIR/" 2>/dev/null || true
done

# ── Copy important directories ────────────────────────────────────────────────
# .streamlit config
if [ -d "$SCRIPT_DIR/.streamlit" ]; then
    cp -r "$SCRIPT_DIR/.streamlit" "$TEMP_DIR/"
fi

# models directory (YOLO weights)
if [ -d "$SCRIPT_DIR/models" ]; then
    cp -r "$SCRIPT_DIR/models" "$TEMP_DIR/"
fi

# ikas_project (nested project structure)
if [ -d "$SCRIPT_DIR/ikas_project" ]; then
    cp -r "$SCRIPT_DIR/ikas_project" "$TEMP_DIR/"
fi

# .pt model files in root
for f in "$SCRIPT_DIR"/*.pt; do
    [ -f "$f" ] && cp "$f" "$TEMP_DIR/" && echo "        Copied: $(basename $f)"
done

# yolo_packages wheels
if [ -d "$SCRIPT_DIR/yolo_packages" ]; then
    cp -r "$SCRIPT_DIR/yolo_packages" "$TEMP_DIR/"
    WHEEL_COUNT=$(ls "$SCRIPT_DIR/yolo_packages"/*.whl 2>/dev/null | wc -l)
    echo "        Copied yolo_packages/ ($WHEEL_COUNT wheels)"
else
    echo "  WARNING: yolo_packages/ not found — the installer will fail without it!"
fi

# ── Write README ──────────────────────────────────────────────────────────────
cat > "$TEMP_DIR/README_AIRGAP.txt" << 'EOF'
IKAS Fragment Kinetics Pipeline — Air-Gapped Deployment
=======================================================

FOLDER CONTENTS
---------------
  LAUNCH.bat          → RECOMMENDED: Smart auto-setup + launch (use this!)
  INSTALL.bat         → Full offline installer (run once, or to repair)
  RUN.bat             → Start Streamlit only (assumes install already done)
  app.py              → Streamlit dashboard
  run_pipeline_e2e.py → Pipeline entry point
  *.py                → All pipeline scripts
  yolo_packages/      → 70 offline Python wheels for Windows (440 MB)
  python_installer/   → Python 3.11.9 Windows installer
  models/             → YOLO model weight files
  .streamlit/         → Streamlit server configuration
  ikas_project/       → IKAS project data and weights

GETTING STARTED (Air-Gapped PC)
---------------------------------
1. Copy this entire folder to the target PC (USB drive, etc.)
2. Double-click  LAUNCH.bat
   - First run: installs Python + all packages (~5-10 minutes)
   - Subsequent runs: launches Streamlit instantly
3. Browser opens at  http://localhost:8501
4. Upload a trial video and run the analysis!

REQUIREMENTS
------------
  - Windows 10 / 11, 64-bit
  - At least 8 GB RAM (16 GB recommended)
  - ~3 GB free disk space for the installation
  - NO internet connection required after setup

TROUBLESHOOTING
---------------
  Q: "python not found" error
  A: Run INSTALL.bat as Administrator (right-click → Run as Administrator)

  Q: Streamlit opens but pipeline fails
  A: Check that  models/  contains the YOLO .pt weight files.
     Verify the weights path in the Streamlit sidebar matches your file.

  Q: "Access denied" errors
  A: Make sure you extracted the zip to a folder you have write access to
     (e.g., C:\Users\YourName\ikas_pipeline\). Avoid Program Files.

  Q: Browser does not open automatically
  A: Manually open:  http://localhost:8501

STOPPING THE SERVER
-------------------
  Press Ctrl+C in the command window, or simply close it.

EOF

echo "        Written: README_AIRGAP.txt"

# ── Create the zip ────────────────────────────────────────────────────────────
echo ""
echo "  [3/3] Creating zip archive ..."

rm -f "$OUTPUT_ZIP"

cd "$TEMP_DIR"
zip -r "$OUTPUT_ZIP" . -x "*/__pycache__/*" -x "*/.git/*" -x "*/scratch/*" -x "*.pyc"

cd "$SCRIPT_DIR"
rm -rf "$TEMP_DIR"

# ── Summary ───────────────────────────────────────────────────────────────────
ZIP_SIZE_MB=$(du -m "$OUTPUT_ZIP" | cut -f1)
echo ""
echo "  ============================================================"
echo "   DONE!  Bundle created:"
echo "   $OUTPUT_ZIP"
echo "   Size: ~${ZIP_SIZE_MB} MB"
echo ""
echo "   Transfer this zip to the air-gapped Windows PC."
echo "   Unzip it and double-click  LAUNCH.bat"
echo "  ============================================================"
echo ""
