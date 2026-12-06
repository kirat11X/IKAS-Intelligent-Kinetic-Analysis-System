from pathlib import Path
import argparse
import os
import sys
import sysconfig
import tempfile
import yaml


ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "master_data_seg.yaml"
MODEL_WEIGHTS = ROOT / "models" / "yolov8m-seg.pt"
PROJECT = "ikas_project"
RUN_NAME = "fragment_segmentation"
PROJECT_DIR = ROOT / PROJECT
RUN_DIR = PROJECT_DIR / RUN_NAME
LEGACY_RUN_DIR = ROOT / "runs" / "segment" / PROJECT / RUN_NAME
CHECKPOINT_PATHS = (
    RUN_DIR / "weights" / "last.pt",
    LEGACY_RUN_DIR / "weights" / "last.pt",
)


def _configure_runtime_dirs():
    temp_root = Path(tempfile.gettempdir())
    for env_name, dirname in (
        ("YOLO_CONFIG_DIR", "ikas_ultralytics"),
        ("MPLCONFIGDIR", "ikas_matplotlib"),
    ):
        path = Path(os.environ.setdefault(env_name, str(temp_root / dirname)))
        path.mkdir(parents=True, exist_ok=True)


def _cudnn_library_dirs():
    candidates = []
    for key in ("purelib", "platlib"):
        site_packages = sysconfig.get_path(key)
        if site_packages:
            candidates.append(Path(site_packages) / "nvidia" / "cudnn" / "lib")

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        candidates.append(
            Path(conda_prefix)
            / "lib"
            / f"python{sys.version_info.major}.{sys.version_info.minor}"
            / "site-packages"
            / "nvidia"
            / "cudnn"
            / "lib"
        )

    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "libcudnn.so.9").exists():
            yield candidate


def _reexec_with_cudnn_path():
    if os.environ.get("IKAS_CUDNN_REEXEC") == "1":
        return False

    for cudnn_dir in _cudnn_library_dirs():
        current_path = os.environ.get("LD_LIBRARY_PATH", "")
        current_parts = [part for part in current_path.split(os.pathsep) if part]
        if str(cudnn_dir) in current_parts:
            return False

        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = os.pathsep.join([str(cudnn_dir), *current_parts])
        env["IKAS_CUDNN_REEXEC"] = "1"
        os.execvpe(sys.executable, [sys.executable, *sys.argv], env)

    return False


def _load_yolo_class():
    _configure_runtime_dirs()

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        if "libcudnn.so.9" in str(exc) and _reexec_with_cudnn_path():
            raise AssertionError("unreachable")
        raise RuntimeError(
            "PyTorch could not load libcudnn.so.9. Reinstall nvidia-cudnn-cu12 "
            "in this Python environment, or run with LD_LIBRARY_PATH pointing "
            "at the nvidia/cudnn/lib directory."
        ) from exc

    return YOLO


def _select_device():
    import torch

    if torch.cuda.is_available():
        return 0

    print("CUDA is not available in this Python session. Training will use CPU.")
    return "cpu"


def _checkpoint_matches_run(checkpoint, imgsz, fraction):
    args_yaml = checkpoint.parent.parent / "args.yaml"
    if not args_yaml.exists():
        print(f"Skipping checkpoint without args metadata: {checkpoint}")
        return False

    run_args = yaml.safe_load(args_yaml.read_text()) or {}
    data_path = Path(str(run_args.get("data", "")))
    if data_path.exists() and data_path.resolve() != DATA_YAML.resolve():
        print(f"Skipping checkpoint trained on different data: {checkpoint}")
        return False
    if data_path.name and data_path.name != DATA_YAML.name:
        print(f"Skipping checkpoint trained on different data: {checkpoint}")
        return False
    if Path(str(run_args.get("model", ""))).name != MODEL_WEIGHTS.name:
        print(f"Skipping checkpoint from different model weights: {checkpoint}")
        return False
    if run_args.get("task") != "segment":
        print(f"Skipping non-segmentation checkpoint: {checkpoint}")
        return False
    if run_args.get("imgsz") != imgsz:
        print(f"Skipping checkpoint with imgsz={run_args.get('imgsz')}: {checkpoint}")
        return False
    if float(run_args.get("fraction", 1.0)) != float(fraction):
        print(f"Skipping checkpoint with fraction={run_args.get('fraction')}: {checkpoint}")
        return False

    return True


def _last_checkpoint(imgsz, fraction):
    for checkpoint in CHECKPOINT_PATHS:
        if checkpoint.exists() and _checkpoint_matches_run(checkpoint, imgsz, fraction):
            return checkpoint
    return None


def train(
    epochs=100,
    imgsz=800,
    batch=4,
    device=None,
    workers=4,
    fraction=1.0,
    resume=True,
):
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Dataset config not found: {DATA_YAML}")
    if not MODEL_WEIGHTS.exists():
        print(f"Downloading YOLOv8m weights to {MODEL_WEIGHTS}...")
        MODEL_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)

    YOLO = _load_yolo_class()
    checkpoint = _last_checkpoint(imgsz, fraction) if resume else None

    if checkpoint:
        print(f"Resuming YOLOv8m training from checkpoint: {checkpoint}")
        model = YOLO(checkpoint)
        resume_training = True
    else:
        print(f"Starting YOLOv8m training from pretrained weights: {MODEL_WEIGHTS}")
        model = YOLO(MODEL_WEIGHTS)
        resume_training = False

    return model.train(
        data=str(DATA_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,   # Lowered to fit 6GB VRAM
        device=device if device is not None else _select_device(),
        lr0=0.001,
        lrf=0.01,
        augment=True,  # Enables Mosaic and other augmentations
        patience=20,   # Early stopping if no improvement after 20 epochs
        cache=False,   # Prevents 16GB RAM from overflowing
        workers=workers,
        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=True,
        fraction=fraction,
        resume=resume_training,
    )


def _parse_args():
    parser = argparse.ArgumentParser(description="Train YOLOv8m on the IKAS detection dataset.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=800)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--device", default=None, help="Ultralytics device value, for example 0 or cpu.")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--no-resume", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    train(
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        fraction=args.fraction,
        resume=not args.no_resume,
    )
