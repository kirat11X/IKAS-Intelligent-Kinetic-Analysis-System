"""
view_transformer.py  —  Perspective-Corrected Ground-Plane Mapping
IKAS / Fragment Kinetics Pipeline

Provides a ViewTransformer that maps pixel (x, y) coordinates to real-world
ground-plane (x, y) metres using a homography derived from four user-specified
control points.

Public API
----------
ViewTransformer(source, target)
    .transform_points(points)  — (N,2) px → (N,2) metres

parse_source_pts(s)  — "x0,y0 x1,y1 x2,y2 x3,y3" → (4,2) float32
parse_target_wh(s)   — "W H" → [[0,0],[W,0],[W,H],[0,H]] float32

CLI modes
---------
  python view_transformer.py --test
      Synthetic unit test — prints PASS or FAIL and exits with code 0 or 1.

  python view_transformer.py --image PATH
      Interactive OpenCV calibration — click 4 corners, enter real-world W×H,
      saves view_transformer_calibration.png, prints copy-pasteable SOURCE/TARGET.

  python view_transformer.py --video PATH
      Same as --image but extracts the first frame from a video.
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
#  Core class
# ─────────────────────────────────────────────────────────────────────────────

class ViewTransformer:
    """
    Maps pixel coordinates to real-world ground-plane coordinates using a
    perspective homography computed from four user-specified control points.

    Usage
    -----
        vt = ViewTransformer(source=SOURCE, target=TARGET)
        world_pts = vt.transform_points(pixel_pts)  # (N,2) → (N,2) in metres

    Args
    ----
        source : (4, 2) float32 array of pixel coords ordered as:
                 top-left → top-right → bottom-right → bottom-left
                 of a known real-world flat rectangle.
        target : (4, 2) float32 array of the corresponding real-world coords
                 in metres. Typically [[0,0],[W,0],[W,H],[0,H]] where W, H are
                 the physical width and height of the calibration region.
    """

    def __init__(self, source: np.ndarray, target: np.ndarray) -> None:
        source = np.array(source, dtype=np.float32)
        target = np.array(target, dtype=np.float32)

        if source.shape != (4, 2):
            raise ValueError(
                f"source must be shape (4, 2), got {source.shape}"
            )
        if target.shape != (4, 2):
            raise ValueError(
                f"target must be shape (4, 2), got {target.shape}"
            )

        self.M = cv2.getPerspectiveTransform(source, target)

        if abs(float(np.linalg.det(self.M))) < 1e-8:
            raise ValueError(
                "ViewTransformer: control points are collinear or degenerate. "
                "Choose four non-collinear corners of a real-world rectangle."
            )

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """
        Transform an array of pixel (x, y) coordinates to world (x, y) metres.

        Args
        ----
            points : (N, 2) float array of pixel coordinates. May be empty.

        Returns
        -------
            (N, 2) float array of world coordinates.
            Returns the input unchanged if it is empty.
        """
        if points.size == 0:
            return points
        reshaped = points.reshape(-1, 1, 2).astype(np.float32)
        transformed = cv2.perspectiveTransform(reshaped, self.M)
        return transformed.reshape(-1, 2)


# ─────────────────────────────────────────────────────────────────────────────
#  Serialisation helpers (used by analyze_tracks.py, track_rocks_video.py,
#  and run_pipeline_e2e.py so the parsing logic is never duplicated)
# ─────────────────────────────────────────────────────────────────────────────

def parse_source_pts(s: str) -> np.ndarray:
    """
    Parse the CLI string "x0,y0 x1,y1 x2,y2 x3,y3" into a (4, 2) float32 array.

    Raises
    ------
        ValueError with a descriptive message if the format is wrong.
    """
    try:
        pairs = s.strip().split()
        if len(pairs) != 4:
            raise ValueError()
        coords = []
        for pair in pairs:
            x_str, y_str = pair.split(",")
            coords.append([float(x_str), float(y_str)])
        return np.array(coords, dtype=np.float32)
    except (ValueError, AttributeError):
        raise ValueError(
            "source-pts must be exactly 4 pairs: 'x0,y0 x1,y1 x2,y2 x3,y3'. "
            f"Got: {s!r}"
        )


def parse_target_wh(s: str) -> np.ndarray:
    """
    Parse "W H" into the standard TARGET array:
        [[0, 0], [W, 0], [W, H], [0, H]]
    as a (4, 2) float32 array.

    Raises
    ------
        ValueError if the string cannot be parsed as two positive floats.
    """
    try:
        parts = s.strip().split()
        if len(parts) != 2:
            raise ValueError()
        w, h = float(parts[0]), float(parts[1])
        if w <= 0 or h <= 0:
            raise ValueError()
    except (ValueError, AttributeError):
        raise ValueError(
            f"target-wh must be 'W H' (two positive floats). Got: {s!r}"
        )
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)


# ─────────────────────────────────────────────────────────────────────────────
#  Internal CLI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _run_test() -> None:
    """Synthetic unit test — prints PASS/FAIL and exits."""
    print("Running ViewTransformer unit test …")

    # A 100×100 pixel square at pixel coords (200,300)-(300,400)
    source = np.array(
        [[200, 300], [300, 300], [300, 400], [200, 400]], dtype=np.float32
    )
    # Maps to a 5 m × 5 m real-world square
    target = np.array([[0, 0], [5, 0], [5, 5], [0, 5]], dtype=np.float32)

    try:
        vt = ViewTransformer(source=source, target=target)
    except Exception as exc:
        print(f"FAIL — ViewTransformer constructor raised: {exc}")
        sys.exit(1)

    # Centre of the pixel square → should map to (2.5, 2.5) in world coords
    test_pts = np.array([[250, 350], [200, 300]], dtype=np.float32)
    world = vt.transform_points(test_pts)

    ok = True
    for label, got, expected in [
        ("pixel(250,350) → world", world[0], np.array([2.5, 2.5])),
        ("pixel(200,300) → world", world[1], np.array([0.0, 0.0])),
    ]:
        if not np.allclose(got, expected, atol=1e-4):
            print(f"FAIL — {label}: expected {expected}, got {got}")
            ok = False
        else:
            print(f"  ✓  {label}: {got} ≈ {expected}")

    # Test empty input
    empty_result = vt.transform_points(np.empty((0, 2), dtype=np.float32))
    if empty_result.size != 0:
        print(f"FAIL — empty input should return empty, got {empty_result}")
        ok = False
    else:
        print("  ✓  empty input returns empty array")

    # Test degenerate point detection
    degenerate_source = np.array(
        [[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32
    )
    try:
        ViewTransformer(source=degenerate_source, target=target)
        print("FAIL — collinear points should have raised ValueError")
        ok = False
    except ValueError:
        print("  ✓  collinear points correctly raise ValueError")

    if ok:
        print("\nPASS")
        sys.exit(0)
    else:
        print("\nFAIL")
        sys.exit(1)


def _load_first_frame(path: str) -> np.ndarray:
    """Load a single image or extract the first frame from a video."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Try as a plain image first
    img = cv2.imread(str(p))
    if img is not None:
        return img

    # Try as a video
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open file as image or video: {path}")
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read first frame from video: {path}")
    return frame


def _run_calibration(image_path: str) -> None:
    """Interactive 4-click calibration helper."""
    frame = _load_first_frame(image_path)

    clicks: list[tuple[int, int]] = []
    display = frame.copy()
    window = "ViewTransformer Calibration — Click 4 corners (TL, TR, BR, BL)"

    point_labels = [
        "1 - Top-Left",
        "2 - Top-Right",
        "3 - Bottom-Right",
        "4 - Bottom-Left",
    ]

    def _on_mouse(event, x, y, flags, param):  # noqa: ANN001
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))
            idx = len(clicks) - 1
            # Draw numbered circle
            cv2.circle(display, (x, y), 8, (0, 255, 0), -1)
            cv2.circle(display, (x, y), 10, (255, 255, 255), 2)
            cv2.putText(
                display,
                str(len(clicks)),
                (x + 12, y + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )
            # Connect previous point
            if len(clicks) >= 2:
                cv2.line(
                    display,
                    clicks[-2],
                    clicks[-1],
                    (0, 255, 0),
                    2,
                )
            # Close the polygon on 4th click
            if len(clicks) == 4:
                cv2.line(display, clicks[-1], clicks[0], (0, 255, 0), 2)

            remaining = 4 - len(clicks)
            if remaining > 0:
                print(f"  Clicked {point_labels[idx]} at ({x}, {y}). "
                      f"{remaining} point(s) remaining.")
            else:
                print(f"  Clicked {point_labels[idx]} at ({x}, {y}). All 4 points collected.")

            cv2.imshow(window, display)

    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window, _on_mouse)

    print("\n" + "=" * 60)
    print("INTERACTIVE CALIBRATION")
    print("=" * 60)
    print("Click exactly 4 corners of a known flat region:")
    print("  1 → Top-Left")
    print("  2 → Top-Right")
    print("  3 → Bottom-Right")
    print("  4 → Bottom-Left")
    print("Press ESC or Q to cancel.\n")

    cv2.imshow(window, display)
    while len(clicks) < 4:
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord("q")):
            print("Calibration cancelled.")
            cv2.destroyAllWindows()
            sys.exit(0)

    cv2.destroyAllWindows()

    # Prompt for real-world dimensions
    print()
    try:
        w = float(input("Enter real-world width  (m): "))
        h = float(input("Enter real-world height (m): "))
    except (EOFError, ValueError) as exc:
        print(f"Invalid input: {exc}")
        sys.exit(1)

    source = np.array(clicks, dtype=np.float32)
    target = parse_target_wh(f"{w} {h}")

    # Validate before saving
    try:
        ViewTransformer(source=source, target=target)
    except ValueError as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)

    # Save annotated image
    out_path = Path("view_transformer_calibration.png")
    cv2.imwrite(str(out_path), display)
    print(f"\nAnnotated calibration image saved → {out_path}")

    # Format source points for printing
    pts_fmt = ",\n    ".join(
        f"[{x:.1f}, {y:.1f}]" for x, y in clicks
    )
    cli_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in clicks)

    print()
    print("=" * 60)
    print("VIEW TRANSFORMER CALIBRATION RESULT")
    print("=" * 60)
    print(f"SOURCE = np.array([")
    for x, y in clicks:
        print(f"    [{x:.1f}, {y:.1f}],")
    print("])")
    print(f"TARGET_W = {w:.2f}   # metres")
    print(f"TARGET_H = {h:.2f}   # metres")
    print("TARGET = np.array([")
    print(f"    [0,         0        ],")
    print(f"    [TARGET_W,  0        ],")
    print(f"    [TARGET_W,  TARGET_H ],")
    print(f"    [0,         TARGET_H ],")
    print("])")
    print("=" * 60)
    print("Pass these to run_pipeline_e2e.py as:")
    print(f'--source-pts "{cli_pts}"')
    print(f'--target-wh "{w:.2f} {h:.2f}"')
    print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "ViewTransformer utility — perspective calibration helper. "
            "Use --test for a synthetic unit test, or --image/--video for "
            "interactive 4-click calibration."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--test",
        action="store_true",
        help="Run synthetic unit test and exit with code 0 (PASS) or 1 (FAIL).",
    )
    mode.add_argument(
        "--image",
        metavar="PATH",
        help="Path to an image (or video — first frame extracted) for interactive "
             "4-click calibration.",
    )
    mode.add_argument(
        "--video",
        metavar="PATH",
        help="Alias for --image; first frame is extracted from the video.",
    )

    cli_args = parser.parse_args()

    if cli_args.test:
        _run_test()
    else:
        image_path = cli_args.image or cli_args.video
        _run_calibration(image_path)
