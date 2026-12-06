import argparse
import json
import sys
from pathlib import Path


def calculate_kinematic_factors(
    focal_length_mm: float,
    distance_m: float,
    sensor_width_mm: float,
    video_width_px: int,
    optical_zoom: float,
    digital_zoom: float,
    capture_fps: float,
    playback_fps: float,
) -> dict[str, float]:
    """
    Computes theoretical calibration factors based on camera intrinsic parameters
    and test geometry.

    Args:
        focal_length_mm: Lens focal length in millimetres.
        distance_m: Z-axis distance to the trial/fragmentation plane in metres.
        sensor_width_mm: Physical width of the camera sensor in millimetres.
        video_width_px: Video resolution width in pixels.
        optical_zoom: Optical zoom multiplier (e.g., 2.0 means 2x zoom).
        digital_zoom: Digital zoom multiplier (e.g., 2.0 means 2x zoom).
        capture_fps: The true, real-life capture frame rate (e.g., 10000 FPS).
        playback_fps: The encoded video playback frame rate (e.g., 30 FPS).

    Returns:
        A dictionary containing px_per_meter, meters_per_pixel, true_time_delta_s,
        and true_fps_multiplier.
    """
    # 1. Spatial Domain: Pinhole camera magnification
    # Optical zoom increases the effective focal length
    effective_focal_length_mm = focal_length_mm * optical_zoom

    # Effective sensor width decreases with digital zoom
    effective_sensor_width_mm = sensor_width_mm / digital_zoom
    
    # Pixel pitch on the sensor (mm per pixel)
    pixel_pitch_mm = effective_sensor_width_mm / video_width_px
    
    # Using similar triangles: (Object_Size_m / Distance_m) = (Sensor_Size_mm / Focal_Length_mm)
    # Since pixel_pitch_mm and effective_focal_length_mm are both in mm, their ratio is unitless.
    # meters_per_pixel = Z * (x / f)
    meters_per_pixel = distance_m * (pixel_pitch_mm / effective_focal_length_mm)
    px_per_meter = 1.0 / meters_per_pixel

    # 2. Time Domain: 
    # The true physical time elapsed between two consecutive frames
    true_time_delta_s = 1.0 / capture_fps
    
    # Ratio to convert playback speed back to real-world speed
    true_fps_multiplier = capture_fps / playback_fps

    return {
        "px_per_meter": px_per_meter,
        "meters_per_pixel": meters_per_pixel,
        "true_time_delta_s": true_time_delta_s,
        "true_fps_multiplier": true_fps_multiplier,
        "capture_fps": capture_fps,
        "playback_fps": playback_fps,
    }


def _validate_args(args: argparse.Namespace) -> None:
    """Validates that all physical inputs are positive, non-zero values."""
    if args.focal_length <= 0:
        raise ValueError("Focal length must be > 0.")
    if args.distance <= 0:
        raise ValueError("Distance must be > 0.")
    if args.sensor_width <= 0:
        raise ValueError("Sensor width must be > 0.")
    if args.video_width <= 0:
        raise ValueError("Video width must be > 0.")
    if args.optical_zoom <= 0:
        raise ValueError("Optical zoom factor must be > 0.")
    if args.digital_zoom <= 0:
        raise ValueError("Digital zoom factor must be > 0.")
    if args.capture_fps <= 0:
        raise ValueError("Capture FPS must be > 0.")
    if args.playback_fps <= 0:
        raise ValueError("Playback FPS must be > 0.")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate spatial and temporal conversion factors using camera intrinsics."
    )
    parser.add_argument(
        "--focal-length",
        type=float,
        required=True,
        help="Lens focal length in mm.",
    )
    parser.add_argument(
        "--distance",
        type=float,
        required=True,
        help="Distance from camera to the trial/fragmentation plane in metres.",
    )
    parser.add_argument(
        "--sensor-width",
        type=float,
        required=True,
        help="Physical width of the camera sensor in mm.",
    )
    parser.add_argument(
        "--video-width",
        type=int,
        required=True,
        help="Width of the video in pixels (e.g., 1920).",
    )
    parser.add_argument(
        "--optical-zoom",
        type=float,
        default=1.0,
        help="Optical zoom factor multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--digital-zoom",
        type=float,
        default=1.0,
        help="Digital zoom factor multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--capture-fps",
        type=float,
        required=True,
        help="The real-life recording frame rate (e.g., 10000).",
    )
    parser.add_argument(
        "--playback-fps",
        type=float,
        required=True,
        help="The frame rate the video file is encoded at (e.g., 30).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="tracking_runs/kinematics/",
        help="Directory to save the camera_config.json (default: tracking_runs/kinematics/).",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    try:
        _validate_args(args)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    factors = calculate_kinematic_factors(
        focal_length_mm=args.focal_length,
        distance_m=args.distance,
        sensor_width_mm=args.sensor_width,
        video_width_px=args.video_width,
        optical_zoom=args.optical_zoom,
        digital_zoom=args.digital_zoom,
        capture_fps=args.capture_fps,
        playback_fps=args.playback_fps,
    )

    # Print results to the terminal
    print("\n" + "=" * 60)
    print("THEORETICAL CALIBRATION FACTORS")
    print("=" * 60)
    print(f"Spatial Domain:")
    print(f"  Pixels per meter : {factors['px_per_meter']:.4f} px/m")
    print(f"  Meters per pixel : {factors['meters_per_pixel']:.6f} m/px")
    print(f"\nTime Domain:")
    print(f"  True time delta  : {factors['true_time_delta_s']:.6f} s/frame")
    print(f"  FPS multiplier   : {factors['true_fps_multiplier']:.2f}x (Playback -> Real)")
    print("=" * 60)

    # Save to JSON
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config_path = output_dir / "camera_config.json"
    
    with config_path.open("w") as f:
        json.dump(factors, f, indent=4)
        
    print(f"Saved configuration to: {config_path}")


if __name__ == "__main__":
    run(_parse_args())
