from pathlib import Path
import argparse
import csv
import os
import sys
import sysconfig
import tempfile
import time
from collections import deque

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = (
    ROOT / "ikas_project" / "fragment_segmentation" / "weights" / "best.pt"
)
FALLBACK_WEIGHTS = (
    ROOT / "ikas_project" / "fragment_segmentation" / "weights" / "last.pt",
    ROOT / "models" / "yolov8m-seg.pt",
)
DEFAULT_HF_REPO_ID = os.environ.get(
    "IKAS_HF_REPO_ID", "kritansh/IKAS-Intelligent-Kinetic-Analysis-System"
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


class _InferenceOnlyLossPlaceholder:
    def __call__(self, *args, **kwargs):
        raise RuntimeError("Training loss placeholder is unavailable during inference.")


def _patch_checkpoint_loss_placeholders():
    import ultralytics.utils.loss as loss_utils

    for name in ("BCEDiceLoss", "MultiChannelDiceLoss"):
        if not hasattr(loss_utils, name):
            setattr(loss_utils, name, type(name, (_InferenceOnlyLossPlaceholder,), {}))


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

    _patch_checkpoint_loss_placeholders()
    return YOLO


def _download_weights_from_hf(
    repo_id: str,
    filename: str = "best.pt",
    dest_dir: Path | None = None,
) -> Path | None:
    if not repo_id:
        return None
    target_dir = dest_dir or DEFAULT_WEIGHTS.parent
    try:
        from huggingface_hub import hf_hub_download
        target_dir.mkdir(parents=True, exist_ok=True)
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(target_dir),
        )
        return Path(downloaded)
    except Exception as exc:
        print(f"[Weights] Hugging Face auto-download failed ({repo_id}/{filename}): {exc}")
        return None


def _resolve_missing_weights(weights_path: Path) -> Path:
    if weights_path.exists():
        return weights_path
    norm = weights_path.as_posix()
    if "fragment_detection" in norm:
        downloaded = _download_weights_from_hf(
            DEFAULT_HF_REPO_ID,
            filename="detection/best.pt",
            dest_dir=ROOT / "ikas_project" / "fragment_detection" / "weights",
        )
        if downloaded and downloaded.exists():
            # hf_hub_download with local_dir preserves 'detection/best.pt' subdir;
            # normalize to weights_path if needed.
            if downloaded != weights_path:
                weights_path.parent.mkdir(parents=True, exist_ok=True)
                import shutil
                shutil.copy2(downloaded, weights_path)
                return weights_path
            return downloaded
    elif "fragment_segmentation" in norm:
        downloaded = _download_weights_from_hf(
            DEFAULT_HF_REPO_ID,
            filename="best.pt",
            dest_dir=DEFAULT_WEIGHTS.parent,
        )
        if downloaded and downloaded.exists():
            return downloaded
    return weights_path


def _default_weights():
    if DEFAULT_WEIGHTS.exists():
        return DEFAULT_WEIGHTS
    for weights in FALLBACK_WEIGHTS:
        if weights.exists():
            return weights
    downloaded = _download_weights_from_hf(DEFAULT_HF_REPO_ID)
    if downloaded and downloaded.exists():
        return downloaded
    return DEFAULT_WEIGHTS


def _select_device(device):
    if device is not None:
        return device

    import torch

    return 0 if torch.cuda.is_available() else "cpu"


def _open_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError(f"Video has invalid dimensions: {video_path}")

    return cap, fps, width, height, frame_count


def _make_video_writer(path, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {path}")
    return writer


def _box_iou(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    return 0.0 if union == 0 else intersection / union


class SimpleIoUTracker:
    def __init__(self, iou_threshold=0.3, max_missed=30):
        self.iou_threshold = iou_threshold
        self.max_missed = max_missed
        self.next_track_id = 1
        self.tracks = {}

    def update(self, boxes):
        boxes = np.asarray(boxes, dtype=float)
        if len(boxes) == 0:
            for track in self.tracks.values():
                track["missed"] += 1
            self._drop_stale_tracks()
            return []

        matches = []
        for track_id, track in self.tracks.items():
            for detection_index, box in enumerate(boxes):
                matches.append((_box_iou(track["box"], box), track_id, detection_index))
        matches.sort(reverse=True)

        assigned_tracks = set()
        assigned_detections = set()
        detection_track_ids = [-1] * len(boxes)

        for iou, track_id, detection_index in matches:
            if iou < self.iou_threshold:
                break
            if track_id in assigned_tracks or detection_index in assigned_detections:
                continue
            self.tracks[track_id] = {"box": boxes[detection_index], "missed": 0}
            detection_track_ids[detection_index] = track_id
            assigned_tracks.add(track_id)
            assigned_detections.add(detection_index)

        for detection_index, box in enumerate(boxes):
            if detection_index in assigned_detections:
                continue
            track_id = self.next_track_id
            self.next_track_id += 1
            self.tracks[track_id] = {"box": box, "missed": 0}
            detection_track_ids[detection_index] = track_id

        for track_id, track in self.tracks.items():
            if track_id not in assigned_tracks and track_id not in detection_track_ids:
                track["missed"] += 1
        self._drop_stale_tracks()
        return detection_track_ids

    def _drop_stale_tracks(self):
        stale_ids = [
            track_id
            for track_id, track in self.tracks.items()
            if track["missed"] > self.max_missed
        ]
        for track_id in stale_ids:
            self.tracks.pop(track_id, None)


def _boxes_xyxy(result):
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return np.empty((0, 4), dtype=float)
    return boxes.xyxy.cpu().numpy()


def _filter_result(result, keep_indices):
    """
    Return a new YOLO Results object containing only the detections at
    *keep_indices*.  Handles both detection-only and segmentation results.

    This is the sole integration point between the trial preprocessor
    and the existing pipeline — everything downstream (tracker, speed
    accumulator, CSV writer) sees a normal Results object.
    """
    if not keep_indices:
        # Return an empty-detection result
        import torch
        result.boxes.data = torch.empty((0, result.boxes.data.shape[1]),
                                        device=result.boxes.data.device)
        if result.masks is not None and result.masks.data is not None:
            result.masks.data = torch.empty(
                (0, *result.masks.data.shape[1:]),
                device=result.masks.data.device,
            )
        return result

    import torch
    idx = torch.tensor(keep_indices, dtype=torch.long,
                       device=result.boxes.data.device)
    result.boxes.data = result.boxes.data[idx]
    if result.masks is not None and result.masks.data is not None:
        result.masks.data = result.masks.data[idx]
    return result


def _filter_by_shape(
    result,
    max_aspect_ratio: float = 1.5,
    min_area_px: int = 50,
    max_area_ratio: float = 0.20,
):
    """
    Reject detections that fail any of three geometric sanity checks.

    1. **Aspect ratio** (h/w > max_aspect_ratio):
       Rock fragments are roughly compact (h/w ≈ 1.0). Humans produce
       tall, narrow boxes (h/w ≈ 1.5–2.0). Detections above the limit
       are rejected as human false-positives.

    2. **Minimum area** (bbox_area < min_area_px):
       Tiny detections are soot specks or sensor noise.

    3. **Maximum area ratio** (bbox_area / frame_area > max_area_ratio):
       Any detection whose bounding box covers more than *max_area_ratio*
       of the total frame is rejected. This eliminates the flash itself
       being mistaken for a single giant fragment, and large person-group
       boxes.  Default is 0.20 (20 % of frame area).

    Runs in ALL pipeline modes (trial on or off).
    """
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return result

    # Frame area from orig_shape (H, W) — always present in Ultralytics Results
    frame_h, frame_w = result.orig_shape[:2]
    frame_area = frame_h * frame_w

    xyxy = boxes.xyxy.cpu().numpy()
    keep = []
    for i, (x1, y1, x2, y2) in enumerate(xyxy):
        w = x2 - x1
        h = y2 - y1
        area = w * h

        # 1. Minimum area
        if area < min_area_px:
            continue

        # 2. Aspect ratio (height / width)
        aspect = h / w if w > 0 else 999.0
        if aspect > max_aspect_ratio:
            continue

        # 3. Maximum area ratio
        if (area / frame_area) > max_area_ratio:
            continue

        keep.append(i)

    if len(keep) < len(xyxy):
        return _filter_result(result, keep)
    return result


def _draw_trial_debug_overlay(annotated, motion_mask, flash_mask):
    """
    Composite semi-transparent debug overlays onto the annotated frame:
      • Flash zone  → red tint
      • Motion pixels  → green tint
    """
    overlay = annotated.copy()

    # Red tint for flash zone
    fb_region = flash_mask > 0
    overlay[fb_region, 2] = np.minimum(
        overlay[fb_region, 2].astype(np.int16) + 100, 255
    ).astype(np.uint8)
    overlay[fb_region, 0] = (overlay[fb_region, 0] * 0.5).astype(np.uint8)
    overlay[fb_region, 1] = (overlay[fb_region, 1] * 0.5).astype(np.uint8)

    # Green tint for motion zone
    mv_region = motion_mask > 0
    overlay[mv_region, 1] = np.minimum(
        overlay[mv_region, 1].astype(np.int16) + 80, 255
    ).astype(np.uint8)

    # Blend overlay with original
    cv2.addWeighted(overlay, 0.5, annotated, 0.5, 0, dst=annotated)

    # Legend text
    cv2.putText(annotated, "[TRIAL DEBUG]", (30, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(annotated, "RED=flash  GREEN=motion", (30, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    return annotated


def _draw_track_ids(frame, result, track_ids):
    if not track_ids:
        return frame

    for box, track_id in zip(_boxes_xyxy(result), track_ids):
        x1, y1 = int(box[0]), int(box[1])
        x2, y2 = int(box[2]), int(box[3])
        
        # Draw bounding box for the fragment
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        label = f"ID {track_id}"
        cv2.rectangle(frame, (x1, max(y1 - 24, 0)), (x1 + 70, max(y1, 24)), (0, 0, 0), -1)
        cv2.putText(
            frame,
            label,
            (x1 + 4, max(y1 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return frame


class SpeedAccumulator:
    """
    Maintains a rolling window of world-coordinate centroid positions
    per track and computes smoothed speed on demand.

    Args
    ----
        window_frames : Maximum number of frames to keep in the history deque.
        transformer   : Optional ViewTransformer to convert pixel → world coords.
        px_per_meter  : Optional constant calibration factor (px per metre).
    """

    def __init__(
        self,
        window_frames: int = 30,
        transformer=None,
        px_per_meter: float | None = None,
    ) -> None:
        self.window_frames = window_frames
        self.transformer = transformer
        self.px_per_meter = px_per_meter
        # track_id → deque of (frame_idx, world_x, world_y)
        self._history: dict[int, deque] = {}

    def update(
        self,
        track_id: int,
        frame_idx: int,
        cx_px: float,
        cy_px: float,
    ) -> None:
        """Record a new centroid position for a track."""
        if self.transformer is not None:
            pts = np.array([[cx_px, cy_px]], dtype=np.float32)
            world = self.transformer.transform_points(pts)[0]
            wx, wy = float(world[0]), float(world[1])
        elif self.px_per_meter is not None:
            wx = cx_px / self.px_per_meter
            wy = cy_px / self.px_per_meter
        else:
            wx, wy = cx_px, cy_px

        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=self.window_frames)
        self._history[track_id].append((frame_idx, wx, wy))

    def speed(self, track_id: int, fps: float) -> float | None:
        """
        Return smoothed speed for a track in world units per second.

        Returns None if fewer than 2 history points exist.
        World units are metres if calibration is provided, else pixels.
        """
        hist = self._history.get(track_id)
        if hist is None or len(hist) < 2:
            return None

        entries = list(hist)
        frames = np.array([e[0] for e in entries])
        positions = np.array([[e[1], e[2]] for e in entries])

        diffs = np.diff(positions, axis=0)
        dist = np.sqrt((diffs ** 2).sum(axis=1)).sum()
        dt = (int(frames[-1]) - int(frames[0])) / fps
        return dist / dt if dt > 0 else 0.0

    def is_metric(self) -> bool:
        """True if speed values are in m/s, False if px/s."""
        return self.transformer is not None or self.px_per_meter is not None

    def drop_stale(self, active_track_ids: set) -> None:
        """Remove history for tracks that are no longer active."""
        stale = [tid for tid in self._history if tid not in active_track_ids]
        for tid in stale:
            del self._history[tid]


def _draw_speed_labels(
    frame: np.ndarray,
    result,
    track_ids: list,
    speed_accum: SpeedAccumulator,
    fps: float,
    flyrock_threshold: float | None = None,
) -> np.ndarray:
    """
    Draw speed labels and colour-coded bounding boxes on an annotated frame.

    Box colour logic:
      - No threshold set  → green box, white speed text
      - Below threshold   → green box, green speed text
      - At/above threshold → RED box with yellow warning border, red speed text

    Speed label format:
      - Metric  : "312.4 m/s"
      - Pixel   : "4821 px/s"
      - Unknown : "-- m/s" / "-- px/s"  (fewer than 2 history points)
    """
    if not track_ids:
        return frame

    boxes = _boxes_xyxy(result)
    is_metric = speed_accum.is_metric()

    for box, track_id in zip(boxes, track_ids):
        x1, y1 = int(box[0]), int(box[1])
        x2, y2 = int(box[2]), int(box[3])

        spd = speed_accum.speed(track_id, fps)

        # Determine hazard state
        is_hazard = (
            flyrock_threshold is not None
            and spd is not None
            and spd >= flyrock_threshold
        )

        # Box outline colour (BGR)
        box_color = (0, 0, 255) if is_hazard else (0, 255, 0)
        thickness = 3 if is_hazard else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, thickness)

        # Extra warning border for hazards
        if is_hazard:
            cv2.rectangle(
                frame,
                (x1 - 2, y1 - 2),
                (x2 + 2, y2 + 2),
                (0, 255, 255),  # yellow
                1,
            )

        # Track ID label
        id_label = f"ID {track_id}"
        cv2.rectangle(
            frame,
            (x1, max(y1 - 24, 0)),
            (x1 + 70, max(y1, 24)),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            id_label,
            (x1 + 4, max(y1 - 6, 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Speed label (immediately below ID label)
        if spd is None:
            speed_str = "-- m/s" if is_metric else "-- px/s"
        elif is_metric:
            speed_str = f"{spd:.1f} m/s"
        else:
            speed_str = f"{spd:.0f} px/s"

        speed_color = (0, 0, 255) if is_hazard else (0, 255, 0)
        label_y_top = max(y1, 24)
        cv2.rectangle(
            frame,
            (x1, label_y_top),
            (x1 + 90, label_y_top + 22),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            frame,
            speed_str,
            (x1 + 4, label_y_top + 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            speed_color,
            2,
            cv2.LINE_AA,
        )

        # Hazard warning text above box
        if is_hazard:
            warn_y = max(y1 - 30, 12)
            cv2.putText(
                frame,
                "!! FLYROCK !!",
                (x1, warn_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

    return frame


def _write_track_rows(writer, frame_index, result, override_track_ids=None):
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return 0

    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy() if boxes.conf is not None else [None] * len(boxes)
    classes = boxes.cls.cpu().numpy().astype(int) if boxes.cls is not None else [-1] * len(boxes)
    if override_track_ids is not None:
        track_ids = override_track_ids
    else:
        track_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(boxes)
    mask_areas = [None] * len(boxes)

    if result.masks is not None and result.masks.data is not None:
        masks = result.masks.data
        mask_areas = [int(mask.sum().item()) for mask in masks]

    for index, (box, conf, class_id, track_id, mask_area) in enumerate(
        zip(xyxy, confs, classes, track_ids, mask_areas)
    ):
        class_name = result.names.get(int(class_id), str(class_id))
        writer.writerow(
            {
                "frame": frame_index,
                "track_id": int(track_id),
                "class_id": int(class_id),
                "class_name": class_name,
                "confidence": "" if conf is None else f"{float(conf):.6f}",
                "x1": f"{float(box[0]):.2f}",
                "y1": f"{float(box[1]):.2f}",
                "x2": f"{float(box[2]):.2f}",
                "y2": f"{float(box[3]):.2f}",
                "mask_area_px": "" if mask_area is None else mask_area,
                "detection_index": index,
            }
        )

    return len(boxes)


def track_video(args):
    video_path = Path(args.video).expanduser().resolve()
    weights_path = _resolve_missing_weights(Path(args.weights).expanduser().resolve())
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    output_video = output_dir / args.output_video
    tracks_csv = output_dir / args.tracks_csv
    frames_dir = output_dir / "frames"
    if args.save_frames:
        frames_dir.mkdir(parents=True, exist_ok=True)

    YOLO = _load_yolo_class()
    model = YOLO(weights_path)
    device = _select_device(args.device)
    simple_tracker = None
    if args.tracker == "simple":
        simple_tracker = SimpleIoUTracker(
            iou_threshold=args.track_iou,
            max_missed=args.max_missed,
        )

    cap, fps, width, height, frame_count = _open_video(video_path)

    # Determine effective capture FPS for the speed accumulator.
    # --capture-fps is the true physical frame rate; fall back to encoded FPS.
    capture_fps = getattr(args, "capture_fps", None) or None
    if capture_fps is None:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        if raw_fps and raw_fps > 0:
            capture_fps = raw_fps
        else:
            import warnings
            warnings.warn(
                "Video encoded FPS is 0 or unavailable and --capture-fps was not "
                "provided. Defaulting to 30.0 fps for speed computation.",
                RuntimeWarning,
                stacklevel=2,
            )
            capture_fps = 30.0

    # ── Speed accumulator (optional) ───────────────────────────────────
    speed_accum = None
    source_pts = getattr(args, "source_pts", None)
    target_wh  = getattr(args, "target_wh",  None)
    px_per_meter = getattr(args, "px_per_meter", None)
    show_speed   = getattr(args, "show_speed", False)

    if source_pts and target_wh:
        from view_transformer import ViewTransformer, parse_source_pts, parse_target_wh
        src = parse_source_pts(source_pts)
        tgt = parse_target_wh(target_wh)
        transformer = ViewTransformer(source=src, target=tgt)
        speed_accum = SpeedAccumulator(
            window_frames=max(2, int(capture_fps)),
            transformer=transformer,
            px_per_meter=None,
        )
        print("[Speed] ViewTransformer active — perspective-corrected m/s overlay.")
    elif px_per_meter:
        speed_accum = SpeedAccumulator(
            window_frames=max(2, int(capture_fps)),
            transformer=None,
            px_per_meter=px_per_meter,
        )
        print(f"[Speed] px_per_meter calibration active ({px_per_meter:.1f} px/m).")
    elif show_speed:
        speed_accum = SpeedAccumulator(
            window_frames=max(2, int(capture_fps * 1.0)),
        )
        print("[Speed] Pixel-only speed overlay active (no calibration).")

    # ── Trial preprocessing branch (optional) ──────────────────────────
    trial_mode = getattr(args, "trial_mode", False)
    trial_debug = getattr(args, "trial_debug", False)
    trial_pp = None
    trial_filter_fn = None
    trial_debug_dir = None

    if trial_mode:
        from trial_preprocess import TrialPreprocessor, filter_detections as _trial_filter
        trial_pp = TrialPreprocessor(
            sat_thresh=getattr(args, "trial_sat_thresh", 150),
            val_thresh=getattr(args, "trial_val_thresh", 200),
            diff_thresh=getattr(args, "trial_diff_thresh", 10),
        )
        trial_filter_fn = _trial_filter
        trial_min_area = getattr(args, "trial_min_area", 100)
        print("[Trial] Preprocessing branch ACTIVE  "
              f"(S>{trial_pp.sat_thresh}, V>{trial_pp.val_thresh}, "
              f"diff>{trial_pp.diff_thresh}, min_area>{trial_min_area}px²)")

        if trial_debug:
            trial_debug_dir = output_dir / "trial_debug"
            trial_debug_dir.mkdir(parents=True, exist_ok=True)
            print(f"[Trial] Debug overlays will be saved to: {trial_debug_dir}")

    writer = _make_video_writer(
        output_video,
        max(fps / args.frame_stride, 1),
        width,
        height,
    )

    flyrock_threshold = getattr(args, "flyrock_threshold", None)

    fieldnames = [
        "frame",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "mask_area_px",
        "detection_index",
    ]

    start_time = time.monotonic()
    processed = 0
    total_detections = 0

    with tracks_csv.open("w", newline="") as csv_file:
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()

        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % args.frame_stride != 0:
                frame_index += 1
                continue

            if simple_tracker:
                results = model.predict(
                    frame,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=device,
                    verbose=False,
                )
            else:
                results = model.track(
                    frame,
                    persist=True,
                    conf=args.conf,
                    iou=args.iou,
                    imgsz=args.imgsz,
                    device=device,
                    tracker=args.tracker,
                    verbose=False,
                )
            result = results[0]

            # ── Shape filter: always-on, rejects oversized / human-like boxes ──
            result = _filter_by_shape(
                result,
                max_area_ratio=getattr(args, "max_area_ratio", 0.20),
            )

            # ── Trial preprocessing filter (between YOLO and tracker) ──
            _trial_motion = None
            _trial_flash = None
            if trial_pp is not None:
                _trial_motion, _trial_flash = trial_pp.process(frame)
                keep = trial_filter_fn(
                    result, _trial_motion, _trial_flash,
                    min_area_px=trial_min_area,
                )
                n_before = len(result.boxes) if result.boxes is not None else 0
                if len(keep) < n_before:
                    result = _filter_result(result, keep)
                    if processed % args.log_every == 0:
                        print(f"  [Trial] frame {frame_index}: "
                              f"{n_before}→{len(keep)} detections")

            annotated = result.plot(boxes=True)
            track_ids = None
            if simple_tracker:
                track_ids = simple_tracker.update(_boxes_xyxy(result))

                # Speed accumulator update + overlay
                if speed_accum is not None and track_ids:
                    boxes_arr = _boxes_xyxy(result)
                    active_ids: set = set()
                    for box, tid in zip(boxes_arr, track_ids):
                        if tid < 0:
                            continue
                        cx = (float(box[0]) + float(box[2])) / 2.0
                        cy = (float(box[1]) + float(box[3])) / 2.0
                        speed_accum.update(tid, frame_index, cx, cy)
                        active_ids.add(tid)
                    speed_accum.drop_stale(active_ids)
                    annotated = _draw_speed_labels(
                        frame=annotated,
                        result=result,
                        track_ids=track_ids,
                        speed_accum=speed_accum,
                        fps=capture_fps,
                        flyrock_threshold=flyrock_threshold,
                    )
                else:
                    annotated = _draw_track_ids(annotated, result, track_ids)
            
            # Trial debug overlay (before frame number so legend doesn't clash)
            if trial_debug and _trial_motion is not None:
                annotated = _draw_trial_debug_overlay(
                    annotated, _trial_motion, _trial_flash,
                )
                if trial_debug_dir is not None:
                    cv2.imwrite(
                        str(trial_debug_dir / f"debug_{frame_index:06d}.jpg"),
                        annotated,
                    )

            # Draw frame number on top left
            cv2.putText(
                annotated,
                f"Frame: {frame_index}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                3,
                cv2.LINE_AA,
            )
                
            writer.write(annotated)

            if args.save_frames:
                frame_file = frames_dir / f"frame_{frame_index:06d}.jpg"
                cv2.imwrite(str(frame_file), annotated)

            total_detections += _write_track_rows(csv_writer, frame_index, result, track_ids)
            processed += 1

            if args.max_frames and processed >= args.max_frames:
                break

            if processed % args.log_every == 0:
                print(
                    f"Processed {processed} frames"
                    f" ({frame_index + 1}/{frame_count or '?'})"
                )

            frame_index += 1

    cap.release()
    writer.release()
    elapsed = time.monotonic() - start_time
    print(f"Finished tracking {processed} frames in {elapsed:.1f}s")
    print(f"Detections written: {total_detections}")
    print(f"Annotated video: {output_video}")
    print(f"Track CSV: {tracks_csv}")
    if args.save_frames:
        print(f"Annotated frames: {frames_dir}")


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Track rock fragments in a video using the paused YOLOv8m-seg model."
    )
    parser.add_argument("video", help="Path to the input video.")
    parser.add_argument("--weights", default=str(_default_weights()), help="YOLO weights to use.")
    parser.add_argument("--output-dir", default=str(ROOT / "tracking_runs"))
    parser.add_argument("--output-video", default="tracked_rocks.mp4")
    parser.add_argument("--tracks-csv", default="tracks.csv")
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="Ultralytics device value, for example 0 or cpu.")
    parser.add_argument(
        "--tracker",
        default="simple",
        help="Use 'simple' for built-in IoU tracking, or an Ultralytics tracker YAML.",
    )
    parser.add_argument("--track-iou", type=float, default=0.3)
    parser.add_argument("--max-missed", type=int, default=30)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--save-frames", action="store_true")
    parser.add_argument("--log-every", type=int, default=30)
    parser.add_argument(
        "--max-area-ratio",
        type=float, default=0.20,
        metavar="RATIO",
        help="Maximum allowed fragment bounding-box area as a fraction of the "
             "full frame area (default: 0.20 = 20 %%). Detections larger than "
             "this are rejected — catches the flash or person groups being "
             "mistaken for a single giant fragment.",
    )
    # ── New: real-time speed overlay and calibration ────────────────────────
    parser.add_argument(
        "--px-per-meter",
        type=float, default=None,
        help="Spatial calibration factor (pixels per metre). If provided, speed "
             "overlay is shown in m/s.",
    )
    parser.add_argument(
        "--source-pts",
        type=str, default=None,
        metavar="COORDS",
        help="Four pixel control points as 'x0,y0 x1,y1 x2,y2 x3,y3' for "
             "perspective-corrected speed. Requires --target-wh.",
    )
    parser.add_argument(
        "--target-wh",
        type=str, default=None,
        metavar="'W H'",
        help="Real-world width and height (metres) of the calibration region, "
             "e.g. '25 40'. Required when --source-pts is provided.",
    )
    parser.add_argument(
        "--capture-fps",
        type=float, default=None,
        help="True capture frame rate. Used for the speed accumulator window. "
             "Falls back to the video's encoded FPS if not provided.",
    )
    parser.add_argument(
        "--flyrock-threshold",
        type=float, default=None,
        help="Detections above this speed (m/s if calibrated, else px/s) are "
             "drawn with red boxes and FLYROCK warning text.",
    )
    parser.add_argument(
        "--show-speed",
        action="store_true",
        help="Show speed overlay in px/s even without calibration.",
    )

    # ── Trial preprocessing options ─────────────────────────────────────
    trial_group = parser.add_argument_group(
        "trial preprocessing",
        "Layered flash/motion filtering for trial footage. "
        "These options only take effect when --trial-mode is set.",
    )
    trial_group.add_argument(
        "--trial-mode",
        action="store_true",
        help="Enable the trial preprocessing branch (HSV flash mask + "
             "temporal differencing + morphological cleanup). Filters YOLO "
             "detections before they reach the tracker.",
    )
    trial_group.add_argument(
        "--trial-debug",
        action="store_true",
        help="Save per-frame debug overlays showing the flash mask (red) "
             "and motion mask (green) to a trial_debug/ subdirectory. "
             "Very useful for threshold tuning.",
    )
    trial_group.add_argument(
        "--trial-sat-thresh",
        type=int, default=150,
        help="HSV saturation threshold for flash masking (default: 150). "
             "Only pixels with S > this AND V > val-thresh are flagged as flash.",
    )
    trial_group.add_argument(
        "--trial-val-thresh",
        type=int, default=200,
        help="HSV value (brightness) threshold for flash masking (default: 200). "
             "Higher = only the white-hot core is masked, not general orange glow.",
    )
    trial_group.add_argument(
        "--trial-diff-thresh",
        type=int, default=10,
        help="Binary threshold for temporal frame differencing (default: 10). "
             "Higher = require more motion to register.",
    )
    trial_group.add_argument(
        "--trial-min-area",
        type=int, default=100,
        help="Minimum detection bounding-box area in pixels (default: 100). "
             "Detections smaller than this are discarded as soot/noise.",
    )

    args = parser.parse_args()

    if args.frame_stride < 1:
        parser.error("--frame-stride must be >= 1")
    if args.log_every < 1:
        parser.error("--log-every must be >= 1")
    if args.source_pts and not args.target_wh:
        parser.error("--target-wh is required when --source-pts is provided")

    if getattr(args, "trial_mode", False) and args.tracker != "simple":
        import warnings
        warnings.warn(
            "Ultralytics built-in trackers (e.g. bytetrack) run internally during model.track(), "
            "which prevents filtering detections *before* they reach the tracker. "
            "Forcing --tracker='simple' for trial mode.",
            RuntimeWarning,
            stacklevel=2,
        )
        args.tracker = "simple"

    return args


if __name__ == "__main__":
    track_video(_parse_args())
