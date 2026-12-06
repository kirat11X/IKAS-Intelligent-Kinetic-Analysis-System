"""
trial_preprocess.py — Trial Video Preprocessing Pipeline
IKAS / Fragment Kinetics Pipeline

Provides a layered preprocessing branch that runs in parallel with the YOLO
model on each frame.  Its output (motion_mask + flash_mask) is used to
filter YOLO detections *between* the detector and the tracker, eliminating:

  • flash glow false positives  (HSV saturation+value masking)
  • static background noise        (temporal frame differencing)
  • soot / speckle artifacts       (morphological cleanup + area filter)

The YOLO model itself is never modified — it still receives the original
full-colour frame.  This module only decides which of YOLO's detections
are genuine moving fragments vs. trial artefacts.

Public API
----------
TrialPreprocessor(sat_thresh, val_thresh, diff_thresh, ...)
    .process(frame) → (motion_mask, flash_mask)

overlaps_mask(bbox, mask, min_ratio)  → bool
in_flash(bbox, flash_mask, max_ratio) → bool
filter_detections(result, motion_mask, flash_mask, ...) → list[int]
"""

from __future__ import annotations

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  Core preprocessor
# ─────────────────────────────────────────────────────────────────────────────

class TrialPreprocessor:
    """
    Stateful per-frame preprocessor that produces two binary masks:

    1. **motion_mask** — pixels that actually moved between consecutive
       frames (temporal differencing), with the flash zone zeroed out.
    2. **flash_mask** — pixels that belong to the trial flash glow
       (high HSV saturation + high brightness).

    The masks are uint8 images with values 0 or 255, same resolution as
    the input frame.

    Parameters
    ----------
    sat_thresh : int
        HSV saturation channel threshold for flash detection.
        Pixels with S > sat_thresh AND V > val_thresh are flagged.
    val_thresh : int
        HSV value (brightness) threshold for flash detection.
    diff_thresh : int
        Binary threshold applied to the grayscale frame-difference image.
        Higher values require more motion to register.
    flash_dilate_k : int
        Kernel size for dilating the flash mask (expands the glow zone
        to catch fringe pixels).
    motion_dilate_k : int
        Kernel size for dilating the motion mask (reconnects broken
        fragment blobs caused by motion blur).
    clahe_clip : float
        CLAHE clip limit for adaptive histogram equalisation on the
        difference image (recovers detail in mixed-exposure zones).
    clahe_grid : tuple[int, int]
        CLAHE tile grid size.
    morph_open_k : int
        Kernel size for morphological opening (erode→dilate) to remove
        speckle noise from the motion mask.
    morph_close_k : int
        Kernel size for morphological closing (dilate→erode) to reconnect
        broken fragment blobs.
    """

    def __init__(
        self,
        sat_thresh: int = 150,
        val_thresh: int = 200,
        diff_thresh: int = 10,
        flash_dilate_k: int = 15,
        motion_dilate_k: int = 7,
        clahe_clip: float = 3.0,
        clahe_grid: tuple[int, int] = (8, 8),
        morph_open_k: int = 3,
        morph_close_k: int = 5,
    ) -> None:
        self.sat_thresh = sat_thresh
        self.val_thresh = val_thresh
        self.diff_thresh = diff_thresh

        self.flash_kernel = np.ones(
            (flash_dilate_k, flash_dilate_k), dtype=np.uint8
        )
        self.motion_kernel = np.ones(
            (motion_dilate_k, motion_dilate_k), dtype=np.uint8
        )
        self.open_kernel = np.ones(
            (morph_open_k, morph_open_k), dtype=np.uint8
        )
        self.close_kernel = np.ones(
            (morph_close_k, morph_close_k), dtype=np.uint8
        )

        self.clahe = cv2.createCLAHE(
            clipLimit=clahe_clip, tileGridSize=clahe_grid
        )

        self._prev_gray: np.ndarray | None = None

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Run the full preprocessing stack on a single BGR frame.

        Returns
        -------
        motion_mask : np.ndarray
            uint8 image (0/255).  255 = pixel belongs to a genuinely
            moving object (not flash, not static background).
        flash_mask : np.ndarray
            uint8 image (0/255).  255 = pixel is inside the trial
            flash glow zone.
        """
        # ── Stage 1: HSV flash mask ──────────────────────────────
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        flash_bool = (hsv[:, :, 1] > self.sat_thresh) & (
            hsv[:, :, 2] > self.val_thresh
        )
        flash_mask = cv2.dilate(
            flash_bool.astype(np.uint8) * 255, self.flash_kernel
        )

        # ── Stage 2: Temporal frame differencing ────────────────────
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)

            # Zero out the flash zone so the glow doesn't register
            # as motion
            diff[flash_mask > 0] = 0

            # ── Stage 3: CLAHE on difference image ──────────────────
            diff = self.clahe.apply(diff)

            # Binary threshold → motion pixels
            _, motion_mask = cv2.threshold(
                diff, self.diff_thresh, 255, cv2.THRESH_BINARY
            )

            # ── Stage 4: Morphological cleanup ──────────────────────
            # Open removes speckle (sensor noise + soot dust)
            motion_mask = cv2.morphologyEx(
                motion_mask, cv2.MORPH_OPEN, self.open_kernel
            )
            # Close reconnects broken fragment blobs (motion blur)
            motion_mask = cv2.morphologyEx(
                motion_mask, cv2.MORPH_CLOSE, self.close_kernel
            )
            # Final dilation expands blobs slightly so bbox overlap
            # detection has margin
            motion_mask = cv2.dilate(motion_mask, self.motion_kernel)
        else:
            # First frame — no previous reference, pass everything
            motion_mask = np.ones_like(gray, dtype=np.uint8) * 255

        self._prev_gray = gray
        return motion_mask, flash_mask

    def reset(self) -> None:
        """Clear temporal state (e.g. when switching videos)."""
        self._prev_gray = None


# ─────────────────────────────────────────────────────────────────────────────
#  Detection filter helpers
# ─────────────────────────────────────────────────────────────────────────────

def overlaps_mask(
    bbox_xyxy: np.ndarray | tuple | list,
    mask: np.ndarray,
    min_overlap_ratio: float = 0.15,
) -> bool:
    """
    Check whether a bounding box has sufficient overlap with a binary mask.

    Parameters
    ----------
    bbox_xyxy : (x1, y1, x2, y2)
        Bounding box in pixel coordinates.
    mask : np.ndarray
        Binary mask (uint8, 0 or 255), same size as the frame.
    min_overlap_ratio : float
        Minimum fraction of the bbox area that must overlap with mask=255
        pixels for the detection to be considered valid.

    Returns
    -------
    True if the overlap ratio exceeds the threshold.
    """
    h, w = mask.shape[:2]
    x1 = max(0, int(bbox_xyxy[0]))
    y1 = max(0, int(bbox_xyxy[1]))
    x2 = min(w, int(bbox_xyxy[2]))
    y2 = min(h, int(bbox_xyxy[3]))

    if x2 <= x1 or y2 <= y1:
        return False

    roi = mask[y1:y2, x1:x2]
    bbox_area = (x2 - x1) * (y2 - y1)
    overlap_pixels = int(np.count_nonzero(roi))

    return (overlap_pixels / bbox_area) >= min_overlap_ratio


def in_flash(
    bbox_xyxy: np.ndarray | tuple | list,
    flash_mask: np.ndarray,
    max_flash_ratio: float = 0.5,
) -> bool:
    """
    Check if a bounding box is predominantly inside the flash glow.

    Parameters
    ----------
    bbox_xyxy : (x1, y1, x2, y2)
    flash_mask : np.ndarray
        Binary mask (uint8, 0 or 255) of the flash zone.
    max_flash_ratio : float
        If more than this fraction of the bbox area overlaps with
        flash pixels, the detection is considered a flash artefact.

    Returns
    -------
    True if the detection should be DISCARDED (too much flash overlap).
    """
    h, w = flash_mask.shape[:2]
    x1 = max(0, int(bbox_xyxy[0]))
    y1 = max(0, int(bbox_xyxy[1]))
    x2 = min(w, int(bbox_xyxy[2]))
    y2 = min(h, int(bbox_xyxy[3]))

    if x2 <= x1 or y2 <= y1:
        return False

    roi = flash_mask[y1:y2, x1:x2]
    bbox_area = (x2 - x1) * (y2 - y1)
    flash_pixels = int(np.count_nonzero(roi))

    return (flash_pixels / bbox_area) > max_flash_ratio


def filter_detections(
    result,
    motion_mask: np.ndarray,
    flash_mask: np.ndarray,
    min_area_px: int = 100,
    min_overlap: float = 0.15,
    max_flash: float = 0.85,
) -> list[int]:
    """
    Filter YOLO detections using the preprocessing masks.

    Keeps detections that:
      1. Overlap sufficiently with the motion mask (genuinely moving)
      2. Are NOT predominantly inside the flash zone
      3. Have a bounding box area above the minimum (not soot speckle)

    Parameters
    ----------
    result : ultralytics.engine.results.Results
        A single YOLO result object (from model.predict() or model.track()).
    motion_mask : np.ndarray
        Binary motion mask from TrialPreprocessor.process().
    flash_mask : np.ndarray
        Binary flash mask from TrialPreprocessor.process().
    min_area_px : int
        Minimum bounding box area in pixels.  Detections smaller than
        this are discarded as soot / sensor noise.
    min_overlap : float
        Minimum overlap ratio with motion mask (see overlaps_mask).
    max_flash : float
        Maximum flash overlap ratio (see in_flash).

    Returns
    -------
    list[int]
        Indices of detections in result.boxes that passed all filters.
    """
    boxes = result.boxes
    if boxes is None or boxes.xyxy is None or len(boxes) == 0:
        return []

    xyxy = boxes.xyxy.cpu().numpy()
    keep: list[int] = []

    for i, bbox in enumerate(xyxy):
        x1, y1, x2, y2 = bbox

        # Stage 5a: area filter — discard tiny soot specks
        area = (x2 - x1) * (y2 - y1)
        if area < min_area_px:
            continue

        # Stage 5b: flash filter — discard detections inside the glow
        if in_flash(bbox, flash_mask, max_flash):
            continue

        # Stage 5c: motion filter — only keep genuinely moving objects
        if not overlaps_mask(bbox, motion_mask, min_overlap):
            continue

        keep.append(i)

    return keep
