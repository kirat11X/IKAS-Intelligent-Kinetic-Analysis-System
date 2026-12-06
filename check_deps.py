"""
check_deps.py
Extracts METADATA from every .whl in yolo_packages/ and checks
that ALL transitive Requires-Dist are satisfied within the same folder.
"""
import zipfile, os, re, sys
from pathlib import Path
from email.parser import HeaderParser

PACKAGES_DIR = Path("./yolo_packages")
IGNORE_EXTRAS = True   # skip optional extras like [dev], [test], [docs]

# ── 1. Parse every wheel's METADATA ──────────────────────────────────────────
def parse_wheel(whl_path):
    """Return (name, version, [requires_dist]) from a wheel."""
    with zipfile.ZipFile(whl_path) as zf:
        meta_files = [n for n in zf.namelist() if n.endswith("/METADATA") or n == "METADATA"]
        if not meta_files:
            return None, None, []
        raw = zf.read(meta_files[0]).decode("utf-8", errors="replace")
    parser = HeaderParser()
    msg = parser.parsestr(raw)
    name = (msg.get("Name") or "").strip().lower().replace("-","_")
    version = (msg.get("Version") or "").strip()
    reqs = msg.get_all("Requires-Dist") or []
    return name, version, reqs

# ── 2. Build available-package set ───────────────────────────────────────────
available = {}   # normalised_name -> version
all_reqs  = {}   # normalised_name -> [raw requires-dist strings]

for whl in sorted(PACKAGES_DIR.glob("*.whl")):
    name, version, reqs = parse_wheel(whl)
    if name:
        available[name] = version
        all_reqs[name]  = reqs

print(f"\n{'='*60}")
print(f"  Found {len(available)} packages in {PACKAGES_DIR}")
print(f"{'='*60}")
for n, v in sorted(available.items()):
    print(f"  {n:<40} {v}")

# ── 3. Parse a Requires-Dist line → (pkg_name, is_optional) ──────────────────
def parse_req(req_str):
    """Extract normalised package name and whether it's an extra-conditional."""
    # e.g. 'scipy>=1.0 ; extra == "test"'  -> ('scipy', True)
    # e.g. 'numpy>=1.21'                   -> ('numpy', False)
    is_optional = False
    if "extra ==" in req_str or 'extra==' in req_str:
        is_optional = True
    # strip version specifier / condition
    name = re.split(r"[>=<!;(\s]", req_str)[0].strip().lower().replace("-","_")
    return name, is_optional

# ── 4. Collect ALL direct + transitive deps for the "root" packages ──────────
ROOT_PACKAGES = [
    "torch", "torchvision", "ultralytics", "ultralytics_thop",
    "streamlit", "motmetrics", "scipy", "matplotlib", "pillow",
    "opencv_python", "numpy", "pandas", "polars", "psutil", "pyyaml",
    "requests", "networkx", "sympy",
]

def collect_deps(pkg, seen=None):
    if seen is None:
        seen = set()
    pkg = pkg.lower().replace("-","_")
    if pkg in seen:
        return seen
    seen.add(pkg)
    for req_str in all_reqs.get(pkg, []):
        dep_name, is_optional = parse_req(req_str)
        if IGNORE_EXTRAS and is_optional:
            continue
        if dep_name:
            collect_deps(dep_name, seen)
    return seen

all_needed = set()
for root in ROOT_PACKAGES:
    all_needed |= collect_deps(root)

# ── 5. Cross-check ───────────────────────────────────────────────────────────
# Some packages are provided by Python stdlib or conda base and don't need wheels
STDLIB_OR_CONDA = {
    "python", "setuptools", "pip", "wheel",
    # stdlib modules that sometimes appear as deps
    "sys", "os", "re", "io", "abc", "typing", "collections", "functools",
    "dataclasses", "enum", "pathlib", "threading", "subprocess",
    "logging", "warnings", "copy", "time", "datetime", "struct",
    "hashlib", "json", "csv", "math", "random", "string", "traceback",
    "contextlib", "itertools", "operator", "platform", "shutil", "tempfile",
    "unittest", "importlib", "inspect", "gc", "weakref", "types",
    "concurrent", "multiprocessing", "queue", "socket", "ssl", "http",
    "email", "html", "xml", "urllib", "base64", "binascii", "codecs",
    "locale", "gettext", "argparse", "textwrap", "difflib", "pprint",
    "dis", "ast", "token", "tokenize", "keyword", "linecache",
    "zlib", "gzip", "bz2", "lzma", "zipfile", "tarfile", "sqlite3",
    "ctypes", "array", "struct", "decimal", "fractions", "statistics",
    "cmath", "numbers", "heapq", "bisect", "queue", "shelve", "dbm",
    # conda-provided packages that don't need pip wheels
    "conda",
    # Windows system DLLs sometimes listed
    "msvc", "vc",
    # ── CUDA / GPU packages (NOT needed for CPU-only torch build) ──────────
    # torch's METADATA lists these but the +cpu wheel doesn't load them
    "nvidia_cublas_cu12", "nvidia_cuda_cupti_cu12", "nvidia_cuda_nvrtc_cu12",
    "nvidia_cuda_runtime_cu12", "nvidia_cudnn_cu12", "nvidia_cufft_cu12",
    "nvidia_cufile_cu12", "nvidia_curand_cu12", "nvidia_cusolver_cu12",
    "nvidia_cusparse_cu12", "nvidia_cusparselt_cu12", "nvidia_nccl_cu12",
    "nvidia_nvjitlink_cu12", "nvidia_nvtx_cu12",
    "nvidia_cublas_cu13", "nvidia_cuda_cupti_cu13", "nvidia_cuda_nvrtc_cu13",
    "nvidia_cuda_runtime_cu13", "nvidia_cudnn_cu13", "nvidia_cufft_cu13",
    "nvidia_cufile_cu13", "nvidia_curand_cu13", "nvidia_cusolver_cu13",
    "nvidia_cusparse_cu13", "nvidia_cusparselt_cu13", "nvidia_nccl_cu13",
    "nvidia_nvjitlink_cu13", "nvidia_nvtx_cu13", "nvidia_nvshmem_cu13",
    # triton: GPU JIT compiler, not shipped in CPU Windows builds
    "triton",
    # ── Python 3.11 built-ins (backport packages not needed) ─────────────
    "exceptiongroup",   # built into Python 3.11+
    "tomli",            # built into Python 3.11+ as tomllib
    # ── Python 2 backports (irrelevant for 3.11) ─────────────────────────
    "enum34", "futures", "singledispatch", "backports_abc",
}

missing = []
for pkg in sorted(all_needed):
    if pkg in STDLIB_OR_CONDA:
        continue
    if pkg not in available:
        missing.append(pkg)

print(f"\n{'='*60}")
print(f"  Transitive dependency check")
print(f"{'='*60}")
print(f"  Total deps needed : {len(all_needed)}")
print(f"  Available in folder: {len(available)}")

if missing:
    print(f"\n  ⚠️  MISSING ({len(missing)} packages):")
    for m in missing:
        print(f"    ✗  {m}")
else:
    print(f"\n  ✓  ALL dependencies satisfied — folder is self-contained!")

# ── 6. Check for spurious Linux wheels ───────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Platform check (should all be win_amd64 or none-any or abi3)")
print(f"{'='*60}")
bad = []
for whl in sorted(PACKAGES_DIR.glob("*.whl")):
    name = whl.name
    if "linux" in name or "manylinux" in name:
        bad.append(name)
        print(f"  ✗ LINUX wheel: {name}")

if not bad:
    print("  ✓  No Linux wheels found")

print(f"\n{'='*60}")
print(f"  Summary: {len(available)} wheels | {PACKAGES_DIR} | {'✓ COMPLETE' if not missing else '⚠️ INCOMPLETE'}")
print(f"{'='*60}\n")
