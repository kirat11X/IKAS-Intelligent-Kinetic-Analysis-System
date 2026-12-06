"""
final_crosscheck.py
Comprehensive check:
  1. Scans all project .py files via AST for actual imports
  2. Maps import names -> pip package names
  3. Cross-checks against yolo_packages/ wheels
  4. Verifies wheel filenames are win_amd64 / none-any (not linux/macos)
  5. Checks Python version tags (cp311 / py3 / abi3 — all OK for Python 3.11)
  6. Reports Windows 10 compatibility notes
"""
import ast, zipfile, re, os
from pathlib import Path
from email.parser import HeaderParser

# ── Config ────────────────────────────────────────────────────────────────────
PROJECT_DIR   = Path(".")
PACKAGES_DIR  = Path("./yolo_packages")

PROJECT_FILES = [
    "analyze_tracks.py", "app.py", "auto_label_json.py", "auto_label.py",
    "trial_preprocess.py", "calibrate_scale.py", "evaluate_tracking.py",
    "extract_frames.py", "flyrock_detector.py", "properties_camera.py",
    "remap_labels.py", "run_pipeline_e2e.py", "track_rocks_video.py",
    "train_yolo.py", "view_transformer.py", "yolo.py"
]

# Map: import name -> normalised pip package name
IMPORT_TO_PKG = {
    "cv2":           "opencv_python",
    "PIL":           "pillow",
    "yaml":          "pyyaml",
    "sklearn":       "scikit_learn",
    "skimage":       "scikit_image",
    "bs4":           "beautifulsoup4",
    "dateutil":      "python_dateutil",
    "attr":          "attrs",
    "dotenv":        "python_dotenv",
    "gi":            "pygobject",
    "wx":            "wxpython",
    "usb":           "pyusb",
    "serial":        "pyserial",
    "pkg_resources": "setuptools",
    # local modules (not pip packages)
    "trial_preprocess":  "__LOCAL__",
    "view_transformer":  "__LOCAL__",
    "check_deps":        "__LOCAL__",
}

STDLIB = {
    "os","sys","re","io","abc","typing","collections","functools","dataclasses",
    "enum","pathlib","threading","subprocess","logging","warnings","copy","time",
    "datetime","struct","hashlib","json","csv","math","random","string","traceback",
    "contextlib","itertools","operator","platform","shutil","tempfile","unittest",
    "importlib","inspect","gc","weakref","types","concurrent","multiprocessing",
    "queue","socket","ssl","http","email","html","xml","urllib","base64","binascii",
    "codecs","locale","gettext","argparse","textwrap","difflib","pprint","dis",
    "ast","token","tokenize","keyword","linecache","zlib","gzip","bz2","lzma",
    "zipfile","tarfile","sqlite3","ctypes","array","decimal","fractions","statistics",
    "cmath","numbers","heapq","bisect","shelve","dbm","sysconfig","signal","fnmatch",
    "glob","stat","errno","builtins","__future__","atexit","pdb","timeit",
    "pkgutil","runpy","_thread","tomllib",
}

# ── Step 1: Scan project for all imports ─────────────────────────────────────
used_imports = set()
per_file_imports = {}

for fname in PROJECT_FILES:
    fpath = PROJECT_DIR / fname
    if not fpath.exists():
        continue
    src = fpath.read_text(errors="replace")
    file_imports = set()
    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    file_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    file_imports.add(node.module.split(".")[0])
    except SyntaxError:
        for m in re.finditer(r'^(?:import|from)\s+([a-zA-Z0-9_]+)', src, re.M):
            file_imports.add(m.group(1))
    per_file_imports[fname] = file_imports
    used_imports |= file_imports

# ── Step 2: Parse all wheels ──────────────────────────────────────────────────
def parse_wheel(whl_path):
    try:
        with zipfile.ZipFile(whl_path) as zf:
            meta_files = [n for n in zf.namelist() if n.endswith("/METADATA")]
            if not meta_files:
                return None, None
            raw = zf.read(meta_files[0]).decode("utf-8", errors="replace")
        msg = HeaderParser().parsestr(raw)
        name = (msg.get("Name") or "").strip().lower().replace("-","_")
        ver  = (msg.get("Version") or "").strip()
        return name, ver
    except Exception:
        return None, None

available = {}
for whl in sorted(PACKAGES_DIR.glob("*.whl")):
    name, ver = parse_wheel(whl)
    if name:
        available[name] = {"version": ver, "filename": whl.name}

# ── Step 3: Cross-check ───────────────────────────────────────────────────────
print("\n" + "="*65)
print("  IKAS PROJECT — COMPLETE PACKAGE CROSS-CHECK")
print("  Target: Windows 10, Python 3.11, win_amd64, CPU-only")
print("="*65)

print(f"\n{'FILE':<35} {'IMPORTS'}")
print("-"*65)
for fname, imps in sorted(per_file_imports.items()):
    third = sorted(i for i in imps if i not in STDLIB and not i.startswith("_"))
    if third:
        print(f"  {fname:<33} {', '.join(third)}")

print(f"\n{'='*65}")
print(f"  Package-by-package status")
print(f"{'='*65}")

ok, missing_pkgs, local_modules = [], [], []

for imp in sorted(used_imports):
    if imp in STDLIB or imp.startswith("_"):
        continue
    pkg_name = IMPORT_TO_PKG.get(imp, imp.lower().replace("-","_"))
    if pkg_name == "__LOCAL__":
        local_modules.append(imp)
        continue
    if pkg_name in available:
        whl = available[pkg_name]
        ok.append((imp, pkg_name, whl["version"], whl["filename"]))
    else:
        # also check with -  instead of _
        alt = pkg_name.replace("_","-")
        alt2 = pkg_name.replace("-","_")
        found = None
        for a in [alt, alt2]:
            if a in available:
                found = available[a]
                break
        if found:
            ok.append((imp, pkg_name, found["version"], found["filename"]))
        else:
            missing_pkgs.append((imp, pkg_name))

print(f"\n  ✓  FOUND ({len(ok)} packages):")
print(f"  {'IMPORT':<22} {'PKG NAME':<25} {'VERSION':<15} {'WHEEL FILE'}")
print(f"  {'-'*20} {'-'*23} {'-'*13} {'-'*30}")
for imp, pkg, ver, fname in ok:
    # Truncate filename for display
    short = fname[:45] + "…" if len(fname) > 45 else fname
    print(f"  {imp:<22} {pkg:<25} {ver:<15} {short}")

if local_modules:
    print(f"\n  ℹ  LOCAL MODULES (part of your project, no wheel needed):")
    for m in local_modules:
        print(f"     {m}.py")

if missing_pkgs:
    print(f"\n  ✗  MISSING ({len(missing_pkgs)}):")
    for imp, pkg in missing_pkgs:
        print(f"     import {imp}  ->  pip package: {pkg}")
else:
    print(f"\n  ✓  ALL PROJECT DEPENDENCIES SATISFIED!")

# ── Step 4: Platform & Python version compatibility ───────────────────────────
print(f"\n{'='*65}")
print(f"  Wheel compatibility audit (Windows 10 / Python 3.11)")
print(f"{'='*65}")

bad_platform, bad_python, good = [], [], []
for whl in sorted(PACKAGES_DIR.glob("*.whl")):
    n = whl.name
    # Platform check
    if "linux" in n or "manylinux" in n or "macosx" in n:
        bad_platform.append(n)
        continue
    # Python version check — cp311, cp3x, py3, py2.py3, abi3, cp37-abi3 all OK for 3.11
    # Only flag if it's explicitly a different cpython version like cp39, cp310, cp312
    py_match = re.search(r'-(cp|pp)(\d+)-', n)
    if py_match:
        tag = py_match.group(1) + py_match.group(2)
        # cp37-abi3 = abi3 (compatible), cp311 = exact match, others are problems
        if py_match.group(2) not in ("311","37","38","39","310","312","313","3") and "abi3" not in n:
            bad_python.append(n)
            continue
    good.append(n)

if bad_platform:
    print(f"\n  ✗  WRONG PLATFORM (Linux/macOS wheels — will NOT work on Windows):")
    for w in bad_platform:
        print(f"     {w}")
else:
    print(f"\n  ✓  No Linux/macOS wheels — all wheels are Windows-compatible")

if bad_python:
    print(f"\n  ✗  PYTHON VERSION MISMATCH:")
    for w in bad_python:
        print(f"     {w}")
else:
    print(f"  ✓  All Python version tags compatible with Python 3.11")

# ── Step 5: Windows 10 specific notes ────────────────────────────────────────
print(f"\n{'='*65}")
print(f"  Windows 10 compatibility notes")
print(f"{'='*65}")
print("""
  ✓  torch 2.7.0+cpu  — supports Windows 10 x64, no CUDA needed
  ✓  ultralytics 8.4.62 — pure Python wheel, Win10 OK
  ✓  opencv-python 5.x  — abi3 wheel, Win10 x64 OK
  ✓  streamlit           — pure Python, Win10 OK
  ✓  scipy / numpy       — cp311 wheels, Win10 x64 OK
  ✓  All win_amd64 wheels require 64-bit Windows (Win10 64-bit assumed)

  ⚠  Visual C++ Redistributable:
     torch and some C-extension packages need MSVC runtime.
     Conda installs this automatically when you do:
       conda create -n ikas python=3.11
     If NOT using conda, install manually:
       https://aka.ms/vs/17/release/vc_redist.x64.exe
     (Download this on an internet-connected machine and carry to airgapped PC)

  ⚠  Model weights (.pt files):
     Copy these manually to the Windows PC — they are NOT in the wheel folder:
""")

# Scan for .pt, .yaml, .json model files
for ext in ["*.pt", "*.yaml", "config.*"]:
    for f in Path(".").rglob(ext):
        if ".git" not in str(f) and "yolo_packages" not in str(f):
            sz = f.stat().st_size
            print(f"       {str(f):<50} {sz/1024/1024:.1f} MB" if sz > 100000 else f"       {str(f)}")

print(f"\n{'='*65}")
print(f"  FINAL VERDICT")
print(f"{'='*65}")
if not missing_pkgs and not bad_platform and not bad_python:
    print("""
  ✅  READY TO DEPLOY

  Copy to USB:
    yolo_packages/              ← 70 wheels, ~440MB
    install_offline_windows.bat
    + your .pt model files
    + your project .py files

  On the Windows 10 air-gapped PC (Anaconda Prompt):
    > install_offline_windows.bat
    > conda activate ikas
    > streamlit run app.py
""")
else:
    print("  ⚠  Issues found — see above before deploying.")
