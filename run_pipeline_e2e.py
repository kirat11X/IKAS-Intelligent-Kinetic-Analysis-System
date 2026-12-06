import argparse
import json
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list[str], step_name: str) -> None:
    print(f"\n" + "=" * 80)
    print(f"STEP: {step_name}")
    print(f"COMMAND: {' '.join(cmd)}")
    print("=" * 80)
    sys.stdout.flush()

    # Pipe child stdout/stderr through this process's own stdout so that
    # when run_pipeline_e2e.py is itself captured (e.g. by Streamlit Popen),
    # all output flows through the same pipe instead of going to the terminal.
    result = subprocess.run(cmd, stdout=sys.stdout, stderr=sys.stderr)
    sys.stdout.flush()

    if result.returncode != 0:
        print(f"\n[FAIL] Pipeline aborted. {step_name} failed with exit code {result.returncode}")
        sys.stdout.flush()
        sys.exit(result.returncode)
    
    print(f"[PASS] {step_name} completed successfully.\n")
    sys.stdout.flush()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-End Integration Test Runner for the IKAS Fragment Kinetics Pipeline."
    )
    # Target Video
    parser.add_argument("--video", type=str, required=True, help="Path to input test video.")
    
    # Optional Validation
    parser.add_argument("--gt-csv", type=str, default=None, help="Optional path to ground-truth CSV for evaluation.")
    
    # Camera / Geometry Params
    parser.add_argument("--focal-length", type=float, default=50.0, help="Lens focal length in mm.")
    parser.add_argument("--distance", type=float, default=10.0, help="Distance to trial plane in metres.")
    parser.add_argument("--sensor-width", type=float, default=36.0, help="Camera sensor width in mm.")
    parser.add_argument("--video-width", type=int, default=1920, help="Video pixel width.")
    parser.add_argument("--capture-fps", type=float, default=10000.0, help="True capture frame rate.")
    parser.add_argument("--playback-fps", type=float, default=30.0, help="Encoded video frame rate.")
    parser.add_argument("--optical-zoom", type=float, default=1.0, help="Optical zoom factor multiplier.")
    parser.add_argument("--digital-zoom", type=float, default=1.0, help="Digital zoom factor multiplier.")
    
    # Flyrock Params
    parser.add_argument("--flyrock-threshold", type=float, default=100.0, help="Safety speed threshold (m/s).")
    
    # Model Params
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size for YOLO.")
    parser.add_argument("--conf", type=float, default=0.55, help="Minimum detection confidence threshold.")
    parser.add_argument("--max-area-ratio", type=float, default=0.20,
                        help="Max fragment bbox area as fraction of frame (default 0.20 = 20%%).")
    parser.add_argument("--weights", type=str, default=None, help="Path to YOLO model weights.")

    # Trial Preprocessing
    parser.add_argument("--trial-mode", action="store_true",
                        help="Enable trial preprocessing (flash mask + temporal diff).")
    parser.add_argument("--trial-debug", action="store_true",
                        help="Save per-frame trial debug overlays.")
    parser.add_argument("--trial-sat-thresh", type=int, default=150,
                        help="HSV saturation threshold for flash masking.")
    parser.add_argument("--trial-val-thresh", type=int, default=200,
                        help="HSV value threshold for flash masking.")
    parser.add_argument("--trial-diff-thresh", type=int, default=10,
                        help="Binary threshold for temporal frame differencing.")
    parser.add_argument("--trial-min-area", type=int, default=100,
                        help="Minimum detection area in pixels (filters soot).")

    # Perspective Calibration (optional)
    parser.add_argument(
        "--source-pts",
        type=str, default=None,
        metavar="COORDS",
        help="Four pixel control points as 'x0,y0 x1,y1 x2,y2 x3,y3' for "
             "perspective-corrected speed. Forwarded to steps 1 and 3.",
    )
    parser.add_argument(
        "--target-wh",
        type=str, default=None,
        metavar="'W H'",
        help="Real-world width and height (metres) of the calibration region, "
             "e.g. '25 40'. Required when --source-pts is provided.",
    )
    parser.add_argument(
        "--speed-window",
        type=float, default=1.0,
        help="Rolling window size in seconds for smoothed speed (default 1.0). "
             "Forwarded to step 3 (analyze_tracks.py).",
    )
    parser.add_argument(
        "--min-det",
        type=int, default=3,
        help="Minimum number of frames a fragment must be detected in to qualify "
             "for the kinematics summary CSV (default 3). "
             "Forwarded to analyze_tracks.py.",
    )

    args = parser.parse_args()

    if args.source_pts and not args.target_wh:
        parser.error("--target-wh is required when --source-pts is provided")

    return args


def run(args: argparse.Namespace) -> None:
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    out_base = Path("tracking_runs/e2e_test")
    kinematics_dir = out_base / "kinematics"
    
    # 1. Tracker Module
    track_cmd = [
        sys.executable, "track_rocks_video.py",
        str(video_path),
        "--output-dir", str(out_base),
        "--imgsz", str(args.imgsz),
        "--conf", str(args.conf),
        "--max-area-ratio", str(args.max_area_ratio),
        "--capture-fps", str(args.capture_fps),
        "--flyrock-threshold", str(args.flyrock_threshold),
    ]
    if args.weights:
        track_cmd.extend(["--weights", args.weights])
    if args.source_pts:
        track_cmd.extend([
            "--source-pts", args.source_pts,
            "--target-wh",  args.target_wh,
        ])
    if args.trial_mode:
        track_cmd.append("--trial-mode")
        track_cmd.extend([
            "--trial-sat-thresh",  str(args.trial_sat_thresh),
            "--trial-val-thresh",  str(args.trial_val_thresh),
            "--trial-diff-thresh", str(args.trial_diff_thresh),
            "--trial-min-area",    str(args.trial_min_area),
        ])
        if args.trial_debug:
            track_cmd.append("--trial-debug")
    run_cmd(track_cmd, "1. Object Detection & Tracking (track_rocks_video.py)")

    # 2. Camera Properties Module
    cam_cmd = [
        sys.executable, "properties_camera.py",
        "--focal-length", str(args.focal_length),
        "--distance", str(args.distance),
        "--sensor-width", str(args.sensor_width),
        "--video-width", str(args.video_width),
        "--optical-zoom", str(args.optical_zoom),
        "--digital-zoom", str(args.digital_zoom),
        "--capture-fps", str(args.capture_fps),
        "--playback-fps", str(args.playback_fps),
        "--output-dir", str(kinematics_dir)
    ]
    run_cmd(cam_cmd, "2. Theoretical Calibration (properties_camera.py)")

    # Load computed theoretical factors to pass into analyze_tracks
    config_file = kinematics_dir / "camera_config.json"
    if not config_file.exists():
        print(f"[FAIL] Expected config file missing: {config_file}")
        sys.exit(1)
        
    with config_file.open("r") as f:
        cam_config = json.load(f)
        
    px_per_meter = cam_config["px_per_meter"]
    # Pass capture_fps to analyze_tracks so calculations are in real-time seconds, not playback seconds
    real_fps = cam_config["capture_fps"]

    # 3. Kinematic Analysis Module
    tracks_csv = out_base / "tracks.csv"
    analyze_cmd = [
        sys.executable, "analyze_tracks.py",
        str(tracks_csv),
        "--fps", str(real_fps),
        "--px-per-meter", str(px_per_meter),
        "--output-dir", str(kinematics_dir),
        "--speed-window", str(args.speed_window),
        "--min-det", str(args.min_det),
    ]
    # Perspective calibration takes precedence over theoretical px_per_meter
    if args.source_pts:
        analyze_cmd.extend([
            "--source-pts", args.source_pts,
            "--target-wh",  args.target_wh,
        ])
    run_cmd(analyze_cmd, "3. Kinematic Engine (analyze_tracks.py)")

    # 4. Flyrock Safety Module
    summary_csv = kinematics_dir / "track_summary.csv"
    flyrock_cmd = [
        sys.executable, "flyrock_detector.py",
        "--summary-csv", str(summary_csv),
        "--speed-threshold", str(args.flyrock_threshold),
        "--use-metric"
    ]
    run_cmd(flyrock_cmd, "4. Flyrock Safety Alert (flyrock_detector.py)")

    # 5. Optional Tracking Validation
    if args.gt_csv:
        gt_path = Path(args.gt_csv).expanduser().resolve()
        eval_dir = out_base / "evaluation"
        eval_cmd = [
            sys.executable, "evaluate_tracking.py",
            "--pred-csv", str(tracks_csv),
            "--gt-csv", str(gt_path),
            "--output-dir", str(eval_dir)
        ]
        run_cmd(eval_cmd, "5. Tracking Metrics Validation (evaluate_tracking.py)")
    else:
        print("[SKIP] 5. Tracking Metrics Validation (No --gt-csv provided).")

    print("\n" + "*" * 80)
    print("✅ INTEGRATION TEST PIPELINE COMPLETED SUCCESSFULLY ✅")
    print(f"All outputs are stored in: {out_base.resolve()}")
    print("*" * 80 + "\n")


if __name__ == "__main__":
    run(_parse_args())
