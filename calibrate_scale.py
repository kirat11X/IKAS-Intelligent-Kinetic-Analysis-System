import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np


class PointSelector:
    """Handles the OpenCV UI for selecting two points on an image."""
    
    def __init__(self, window_name: str, image: np.ndarray):
        self.window_name = window_name
        self.image = image.copy()
        self.display_image = image.copy()
        self.points = []
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 2:
                self.points.append((x, y))
                cv2.circle(self.display_image, (x, y), 5, (0, 255, 0), -1)
                if len(self.points) == 2:
                    cv2.line(self.display_image, self.points[0], self.points[1], (0, 255, 0), 2)
                cv2.imshow(self.window_name, self.display_image)

    def select_points(self) -> list[tuple[int, int]]:
        """Displays the image and blocks until two points are selected or user exits."""
        print("Please click on two points to define the reference length.")
        print("Press 'q' or 'ESC' to exit without selecting.")
        
        while True:
            cv2.imshow(self.window_name, self.display_image)
            key = cv2.waitKey(10) & 0xFF
            
            if key in [27, ord('q')]:
                cv2.destroyWindow(self.window_name)
                sys.exit("Calibration cancelled by user.")
                
            if len(self.points) == 2:
                # Wait briefly so the user sees the completed line
                cv2.imshow(self.window_name, self.display_image)
                cv2.waitKey(500)
                break
                
        cv2.destroyWindow(self.window_name)
        return self.points


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Determine pixel-to-meter calibration factor from an image or video frame."
    )
    parser.add_argument(
        "input",
        type=str,
        help="Path to the input video or static image file.",
    )
    parser.add_argument(
        "--reference-length",
        type=float,
        default=None,
        help="Real-world length of the reference object in meters (bypasses terminal prompt if provided).",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    ext = input_path.suffix.lower()
    if ext in [".mp4", ".avi", ".mov", ".mkv"]:
        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {input_path}")
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise RuntimeError(f"Could not read the first frame from video: {input_path}")
        image = frame
        print(f"Extracted first frame from video: {input_path.name}")
    else:
        image = cv2.imread(str(input_path))
        if image is None:
            raise RuntimeError(f"Could not read image file: {input_path}")
        print(f"Loaded static image: {input_path.name}")

    selector = PointSelector("Calibration: Select Reference Ends", image)
    points = selector.select_points()

    pt1, pt2 = points
    pixel_distance = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])

    if args.reference_length is not None:
        real_distance = args.reference_length
    else:
        while True:
            try:
                val = input("Enter the real-world distance between the points in meters (e.g., 0.5): ")
                real_distance = float(val)
                if real_distance <= 0:
                    print("Distance must be positive.")
                    continue
                break
            except ValueError:
                print("Invalid input. Please enter a numerical value.")

    px_per_meter = pixel_distance / real_distance

    # Save output
    output_img = image.copy()
    # Draw thicker yellow line and red circles for visibility
    cv2.line(output_img, pt1, pt2, (0, 255, 255), 3)
    cv2.circle(output_img, pt1, 6, (0, 0, 255), -1)
    cv2.circle(output_img, pt2, 6, (0, 0, 255), -1)

    text1 = f"Pixel dist: {pixel_distance:.2f} px"
    text2 = f"Real dist: {real_distance:.2f} m"
    text3 = f"Factor: {px_per_meter:.2f} px/m"

    # Background rectangle for text readability
    cv2.rectangle(output_img, (5, 5), (450, 140), (0, 0, 0), -1)
    
    cv2.putText(output_img, text1, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(output_img, text2, (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(output_img, text3, (15, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    out_path = Path("calibration_result.png").resolve()
    cv2.imwrite(str(out_path), output_img)

    print("\n" + "=" * 50)
    print("CALIBRATION SUCCESSFUL")
    print("=" * 50)
    print(f"Pixel distance : {pixel_distance:.2f} px")
    print(f"Real distance  : {real_distance:.4f} m")
    print(f"Factor         : {px_per_meter:.4f} px/m")
    print(f"Use this factor in analyze_tracks.py with --px-per-meter {px_per_meter:.4f}")
    print("=" * 50)
    print(f"Saved annotated image to: {out_path}")


if __name__ == "__main__":
    run(_parse_args())
