import streamlit as st
import subprocess
import shutil
from pathlib import Path
import json
import re
import sys


def _upload_path(upload_dir: Path, client_name: str) -> Path:
    """Sanitize uploaded filenames so browser-supplied paths cannot traverse outside upload_dir."""
    name = re.sub(r"[^\w.-]+", "_", Path(client_name.replace("\\", "/")).name).lstrip(".")
    path = upload_dir / (name or "upload")
    if not path.resolve().is_relative_to(upload_dir.resolve()):
        raise ValueError(f"Unsafe upload name: {client_name!r}")
    return path


def _h264_encoder() -> str:
    """Select libx264 when ffmpeg supports it (Debian/Docker), else fall back to libopenh264."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    except OSError:
        return "libopenh264"
    return "libx264" if " libx264 " in out else "libopenh264"

# Brand assets
_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_ICON_PATH = _ASSETS_DIR / "ikas_icon.png"
_LOGO_PATH = _ASSETS_DIR / "ikas_logo.png"
_SIDEBAR_LOGO_PATH = _ASSETS_DIR / "ikas_sidebar.png"

# Set up page
st.set_page_config(
    page_title="IKAS: Intelligent Kinetic Analysis System",
    page_icon=str(_ICON_PATH) if _ICON_PATH.exists() else "🪨",
    layout="wide",
    initial_sidebar_state="expanded",
)

if hasattr(st, "logo") and _SIDEBAR_LOGO_PATH.exists():
    st.logo(
        str(_SIDEBAR_LOGO_PATH),
        size="large",
        icon_image=str(_ICON_PATH) if _ICON_PATH.exists() else None,
    )

# Premium Custom CSS
st.markdown("""
<style>
    /* Global styles */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main container styling */
    .main {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        color: #f8fafc;
    }
    
    /* Headers */
    h1, h2, h3 {
        color: #e2e8f0 !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em;
    }
    
    h1 {
        background: linear-gradient(to right, #38bdf8, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5em;
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(255, 255, 255, 0.1);
    }
    
    /* Cards and containers */
    .st-emotion-cache-1wivap2 {
        background: rgba(30, 41, 59, 0.7);
        border-radius: 16px;
        padding: 24px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        backdrop-filter: blur(12px);
    }
    
    /* File uploader styling */
    .st-emotion-cache-1erwvte {
        background-color: rgba(30, 41, 59, 0.5) !important;
        border: 2px dashed rgba(148, 163, 184, 0.3) !important;
        border-radius: 12px !important;
        transition: all 0.3s ease !important;
    }
    .st-emotion-cache-1erwvte:hover {
        border-color: #38bdf8 !important;
        background-color: rgba(30, 41, 59, 0.8) !important;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6 0%, #6366f1 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.025em !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 14px 0 rgba(99, 102, 241, 0.39) !important;
        width: 100%;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99, 102, 241, 0.5) !important;
    }
    
    /* Input fields */
    .stNumberInput input {
        background-color: rgba(15, 23, 42, 0.6) !important;
        border: 1px solid rgba(148, 163, 184, 0.2) !important;
        color: #f8fafc !important;
        border-radius: 8px !important;
    }
    .stNumberInput input:focus {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 0 1px #38bdf8 !important;
    }
    
    /* Metrics */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        font-weight: 700 !important;
        color: #38bdf8 !important;
    }
</style>
""", unsafe_allow_html=True)

# Application Header
if _LOGO_PATH.exists():
    col_logo, col_title = st.columns([1.4, 3.6], vertical_alignment="center")
    with col_logo:
        st.image(str(_LOGO_PATH), use_container_width=True)
    with col_title:
        st.title("Intelligent Kinetic Analysis System")
        st.markdown("### Fragment Segmentation, Tracking & Kinematic Analysis Pipeline")
else:
    st.title("Intelligent Kinetic Analysis System")
    st.markdown("### Fragment Segmentation, Tracking & Kinematic Analysis Pipeline")
st.markdown("Upload high-speed trial footage to automatically compute spatio-temporal trajectories, analyze fragmentation kinematics, and flag high-velocity outlier tracks.")

with st.expander("📖 Calibration Reference & Recommended Settings (Good GPU / Best Output)", expanded=False):
    st.markdown("""
#### How Spatial & Temporal Calibration Works
- **Pinhole Camera Calibration** *(used when Source Control Points are empty)*:
  `meters_per_px = Distance * (Sensor_Width / Digital_Zoom / Video_Width) / (Focal_Length * Optical_Zoom)`
- **Perspective Homography** *(recommended for angled cameras)*:
  Providing **Source Control Points** (`x0,y0 x1,y1 x2,y2 x3,y3`) + **Region Width/Height (m)** fits a 4-point planar transform (`ViewTransformer`) to eliminate foreshortening error. Generate points interactively with `python view_transformer.py --video trial.mp4`.
- **Temporal Scaling**:
  `dt = 1 / Capture_FPS`, with high-speed playback multiplier `Capture_FPS / Playback_FPS`.

#### Recommended Settings on a Good GPU (8–12+ GB VRAM, Best Output)
| Parameter | Good GPU / Best Output | Notes |
| :--- | :--- | :--- |
| **Inference Image Size (`imgsz`)** | `1280` (or `1536` on 16+ GB) | Resolves small/distant fragments far better than `640`. |
| **YOLO Confidence Threshold** | `0.30` – `0.40` | Recovers fast motion-blurred fragments; tracking + filter remove noise. |
| **Max Fragment Area (%)** | `20%` | Rejects giant background false positives and flash blobs. |
| **Min Detections per Track** | `3` – `5` frames | Prunes transient 1–2 frame blips. |
| **Speed Smoothing Window** | `0.2` – `0.5` s (`1.0` s if noisy) | Preserves crisp peak speeds without jitter. |
| **Trial Filter** | **Off** on clean clips / **On** with flashes or static rock piles | When **On**, requires `S > Sat` & `V > Val` exclusion + `diff > Motion`. |
| **Motion Difference / Min Area** | `6` – `10` / `64` – `100` px | Lower `Motion Difference` (`6`) captures slower-moving fragments. |
""")

st.markdown("---")

# Sidebar Configuration
with st.sidebar:
    if _SIDEBAR_LOGO_PATH.exists():
        st.image(str(_SIDEBAR_LOGO_PATH), use_container_width=True)
    else:
        st.header("IKAS")
    st.header("⚙️ Pipeline Configuration")
    
    st.subheader("Camera Optics")
    focal_length = st.number_input("Focal Length (mm)", value=50.0, step=1.0, help="Physical lens focal length in mm (multiplied by Optical Zoom).")
    sensor_width = st.number_input("Sensor Width (mm)", value=36.0, step=1.0, help="Physical camera sensor width in mm (e.g. 36.0 for full-frame, ~6.4–14.0 for high-speed CMOS).")
    optical_zoom = st.number_input("Optical Zoom (x)", value=1.0, step=0.1, help="Optical lens zoom multiplier (scales effective focal length).")
    digital_zoom = st.number_input("Digital Zoom (x)", value=1.0, step=0.1, help="In-camera crop / digital zoom factor (reduces effective sensor width).")
    
    st.subheader("Scene Geometry")
    distance = st.number_input("Distance to Trial (m)", value=10.0, step=0.5, help="Camera-to-trial-plane Z distance in metres (used for pinhole scale when homography is not set).")
    video_width = st.number_input("Video Width (px)", value=1920, step=10, help="Horizontal resolution of the video in pixels (used to compute sensor pixel pitch).")

    st.subheader("Perspective Calibration (optional)")
    source_pts = st.text_input(
        "Source Control Points",
        value="",
        placeholder="x0,y0 x1,y1 x2,y2 x3,y3",
        help=(
            "Four pixel coords of a known flat region (top-left \u2192 top-right \u2192 "
            "bottom-right \u2192 bottom-left). Run: python view_transformer.py --video trial.mp4"
        ),
    )
    target_w = st.number_input(
        "Calibration Region Width (m)", value=25.0, step=0.5,
        help="Real-world width (m) of the planar rectangle defined by Source Control Points.",
    )
    target_h = st.number_input(
        "Calibration Region Height (m)", value=40.0, step=0.5,
        help="Real-world height (m) of the planar rectangle defined by Source Control Points.",
    )
    speed_window = st.number_input(
        "Speed Smoothing Window (s)", value=1.0, step=0.1, min_value=0.0,
        help="Rolling window for speed averaging. 0.2–0.5s for crisp peaks; 1.0s for smoother curves; 0 disables.",
    )
    
    st.subheader("Temporal Calibration")
    capture_fps = st.number_input("Capture FPS (True)", value=10000.0, step=100.0, help="True high-speed acquisition rate (frames/sec). Determines dt = 1 / Capture FPS for m/s speed.")
    playback_fps = st.number_input("Playback FPS (Encoded)", value=30.0, step=1.0, help="Encoded video container FPS (used to compute the slow-motion time multiplier).")
    
    st.subheader("Model Parameters")
    imgsz = st.number_input("Inference Image Size (px)", value=1280, step=32, help="YOLO input resolution. 1280 recommended on a good GPU (≥8 GB VRAM) to resolve small fragments.")
    conf_thresh = st.slider(
        "YOLO Confidence Threshold",
        min_value=0.05, max_value=0.95, value=0.55, step=0.05,
        format="%.2f",
        help="Minimum detection confidence. Use 0.30–0.40 on fast/blurred footage or 0.55 on clean studio clips.",
    )
    max_area_ratio = st.number_input(
        "Max Fragment Area (% of frame)", value=20, step=1, min_value=1, max_value=80,
        help="Reject any detection whose bounding box exceeds this % of the total frame area. "
             "Eliminates flash blobs and oversized false positives. Default: 20%."
    ) / 100.0
    min_det = st.slider(
        "Min Detections per Track (frames)",
        min_value=1, max_value=30, value=3, step=1,
        help="A fragment track must appear in at least this many frames to be "
             "included in the kinematics summary CSV. Recommended: 3–5.",
    )
    model_choice = st.selectbox(
        "Model Variant",
        [
            "Segmentation (YOLOv8m-seg)",
            "Detection (YOLOv8m)",
            "Custom Path / Upload",
        ],
        help="Choose between instance segmentation (YOLOv8m-seg, outputs pixel masks + Z-depth proxy), bounding-box detection (YOLOv8m, faster), or upload/specify custom weights.",
    )
    uploaded_weights = None
    if model_choice == "Segmentation (YOLOv8m-seg)":
        weights = "ikas_project/fragment_segmentation/weights/best.pt"
        st.caption("Uses `ikas_project/fragment_segmentation/weights/best.pt` (auto-downloads from HF if missing).")
    elif model_choice == "Detection (YOLOv8m)":
        weights = "ikas_project/fragment_detection/weights/best.pt"
        st.caption("Uses `ikas_project/fragment_detection/weights/best.pt` (auto-downloads from HF if missing).")
    else:
        weights = st.text_input(
            "Custom YOLO Weights Path",
            value="ikas_project/fragment_segmentation/weights/best.pt",
            help="Local .pt/.onnx path (ignored if a weights file is uploaded below).",
        )
        uploaded_weights = st.file_uploader(
            "Or Upload Weights (.pt / .onnx)",
            type=["pt", "onnx"],
            help="Upload custom YOLOv8 detection or segmentation weights.",
        )
    
    st.subheader("Safety Parameters")
    flyrock_threshold = st.number_input("Flyrock Speed Threshold (m/s)", value=100.0, step=10.0, help="Speed cutoff (m/s) above which fragments are flagged in red and written to flyrock_alerts.csv.")

    st.subheader("Trial Preprocessing")
    trial_mode = st.checkbox("Enable Trial Filter", value=True, help="Enable HSV flash masking and temporal differencing to suppress glare and static-background false positives.")
    if trial_mode:
        trial_sat_thresh = st.number_input("Flash Saturation Threshold", value=150, step=5,
            help="HSV saturation cutoff (0–255). Pixels with S > this AND V > Flash Value are masked.")
        trial_val_thresh = st.number_input("Flash Value Threshold", value=200, step=5,
            help="HSV brightness cutoff (0–255). Higher = only mask intense white-hot glare cores.")
        trial_diff_thresh = st.number_input("Motion Difference Threshold", value=10, step=2,
            help="Inter-frame grayscale difference cutoff (0–255). Lower (6–8) retains slower fragments; higher suppresses background jitter.")
        trial_min_area = st.number_input("Minimum Fragment Area (px)", value=100, step=10,
            help="Minimum bounding-box area (px²) kept after filtering. Drops small dust/speckle artifacts.")
        trial_debug = st.checkbox("Save Debug Overlays", value=False, help="Saves per-frame debug images showing flash mask (red) and motion mask (green).")

# Main Workspace
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("#### 📹 Target Video Input")
    uploaded_video = st.file_uploader("Upload Trial Footage (MP4/AVI)", type=["mp4", "avi", "mov"], help="High-speed video file capturing the trial sequence.")

with col2:
    st.markdown("#### 🎯 Ground Truth Validation (Optional)")
    uploaded_gt = st.file_uploader("Upload GT Annotations (CSV)", type=["csv"], help="Optional tracking ground truth to compute MOTA/IDF1 metrics.")

# Execution Trigger
st.markdown("<br>", unsafe_allow_html=True)
col_run1, col_run2, col_run3 = st.columns([1, 2, 1])
with col_run2:
    run_button = st.button("🚀 Initialize Kinetic Analysis Pipeline", use_container_width=True)

if run_button:
    if uploaded_video is None:
        st.error("⚠️ Please upload a Target Video to proceed with the analysis.")
    else:
        # Create temp directories
        upload_dir = Path("scratch/uploads")
        upload_dir.mkdir(parents=True, exist_ok=True)

        # Save video
        video_path = _upload_path(upload_dir, uploaded_video.name)
        with open(video_path, "wb") as f:
            f.write(uploaded_video.getbuffer())

        # Save GT if provided
        gt_path = None
        if uploaded_gt is not None:
            gt_path = _upload_path(upload_dir, uploaded_gt.name)
            with open(gt_path, "wb") as f:
                f.write(uploaded_gt.getbuffer())

        # Save custom uploaded weights if provided
        if uploaded_weights is not None:
            weights_upload_dir = upload_dir / "weights"
            weights_upload_dir.mkdir(parents=True, exist_ok=True)
            weights_file = _upload_path(weights_upload_dir, uploaded_weights.name)
            with open(weights_file, "wb") as f:
                f.write(uploaded_weights.getbuffer())
            weights = str(weights_file)

        st.markdown("---")
        st.markdown("### 🔄 Execution Logs")

        # ── Build command ────────────────────────────────────────────
        cmd = [
            sys.executable, "run_pipeline_e2e.py",
            "--video", str(video_path),
            "--focal-length", str(focal_length),
            "--distance", str(distance),
            "--sensor-width", str(sensor_width),
            "--video-width", str(video_width),
            "--capture-fps", str(capture_fps),
            "--playback-fps", str(playback_fps),
            "--optical-zoom", str(optical_zoom),
            "--digital-zoom", str(digital_zoom),
            "--flyrock-threshold", str(flyrock_threshold),
            "--imgsz", str(imgsz),
            "--conf", str(conf_thresh),
            "--max-area-ratio", str(max_area_ratio),
            "--weights", weights,
            "--speed-window", str(speed_window),
            "--min-det", str(int(min_det)),
        ]
        if source_pts.strip():
            cmd.extend([
                "--source-pts", source_pts.strip(),
                "--target-wh", f"{target_w} {target_h}",
            ])
        if trial_mode:
            cmd.append("--trial-mode")
            cmd.extend([
                "--trial-sat-thresh", str(trial_sat_thresh),
                "--trial-val-thresh", str(trial_val_thresh),
                "--trial-diff-thresh", str(trial_diff_thresh),
                "--trial-min-area", str(trial_min_area),
            ])
            if trial_debug:
                cmd.append("--trial-debug")
        if gt_path:
            cmd.extend(["--gt-csv", str(gt_path)])

        # ── Live-stream subprocess output ────────────────────────────
        log_placeholder = st.empty()           # will hold the live log
        status_placeholder = st.empty()        # will hold success / error

        import time
        import os
        accumulated_log = ""
        return_code = None

        try:
            # Force all child Python processes to flush output immediately
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,       # merge stderr into stdout
                text=True,
                bufsize=1,                       # line-buffered
                env=env,
            )

            # Stream line-by-line into the UI
            for line in proc.stdout:
                accumulated_log += line
                # Keep showing the latest output in a code block
                log_placeholder.code(accumulated_log[-8000:], language="bash")

            proc.wait()
            return_code = proc.returncode

        except Exception as e:
            status_placeholder.error(f"An unexpected error occurred: {str(e)}")

        # ── Pipeline finished — clear the live log ───────────────────
        log_placeholder.empty()

        if return_code is not None and return_code == 0:
            status_placeholder.success("✅ Analysis completed successfully!")

            st.markdown("---")
            st.markdown("### 📊 Analysis Results")

            out_base = Path("tracking_runs/e2e_test")
            kinematics_dir = out_base / "kinematics"

            # ── 1. Dashboard metrics ─────────────────────────────────
            track_summary_path = kinematics_dir / "track_summary.csv"

            if track_summary_path.exists():
                import pandas as pd
                df = pd.read_csv(track_summary_path)

                if len(df) > 0:
                    # Resolve column names (prefer smooth variants)
                    if 'peak_speed_smooth_m_per_s' in df.columns:
                        peak_col = 'peak_speed_smooth_m_per_s'
                    elif 'peak_speed_m_per_s' in df.columns:
                        peak_col = 'peak_speed_m_per_s'
                    else:
                        peak_col = 'peak_speed_px_per_s'

                    if 'mean_speed_smooth_m_per_s' in df.columns:
                        mean_col = 'mean_speed_smooth_m_per_s'
                    elif 'mean_speed_m_per_s' in df.columns:
                        mean_col = 'mean_speed_m_per_s'
                    else:
                        mean_col = 'mean_speed_px_per_s'

                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Total Fragments Tracked", len(df))
                    m2.metric("Max Velocity (m/s)", f"{df[peak_col].max():.2f}")
                    m3.metric("Avg Velocity (m/s)", f"{df[mean_col].mean():.2f}")

                    anomalies = len(df[df[peak_col] > flyrock_threshold])
                    m4.metric(
                        "Flyrock Anomalies", anomalies,
                        delta=anomalies if anomalies > 0 else "Safe",
                        delta_color="inverse",
                    )

                    # ── 2. Velocity summary table ────────────────────
                    st.markdown("#### 📋 Fragment Velocity Summary")
                    # Build column list — frame cols may not always exist
                    cols = ["track_id"]
                    if "frame_start" in df.columns:
                        cols.append("frame_start")
                    if "frame_end" in df.columns:
                        cols.append("frame_end")
                    cols += [peak_col, mean_col]

                    display_df = df[cols].copy()
                    rename_map = {
                        "track_id":   "Track ID",
                        "frame_start": "Frame Start",
                        "frame_end":   "Frame End",
                        peak_col:     "Peak Velocity (m/s)",
                        mean_col:     "Avg Velocity (m/s)",
                    }
                    display_df.rename(columns=rename_map, inplace=True)
                    display_df["Peak Velocity (m/s)"] = display_df["Peak Velocity (m/s)"].round(2)
                    display_df["Avg Velocity (m/s)"]  = display_df["Avg Velocity (m/s)"].round(2)
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                    )
                else:
                    st.warning(
                        "⚠️ No fragments met the minimum tracking requirements "
                        "for kinematics. This happens if tracks are too short "
                        "(fewer than 3 frames). You may need to train YOLO more "
                        "to fix dropped detections."
                    )

            # ── 3. Output video with slow-motion control ─────────────
            tracked_video = out_base / "tracked_rocks.mp4"
            if tracked_video.exists():
                st.markdown("#### 🎬 Tracked Output Video")

                # The pipeline's OpenCV writer uses "mp4v" (MPEG-4 Part 2)
                # which browsers cannot play. Re-encode to H.264 with ffmpeg.
                web_video = out_base / "tracked_rocks_web.mp4"
                if not web_video.exists() or web_video.stat().st_mtime < tracked_video.stat().st_mtime:
                    with st.spinner("Converting video for browser playback..."):
                        subprocess.run(
                            [
                                "ffmpeg", "-y",
                                "-i", str(tracked_video),
                                "-c:v", _h264_encoder(),
                                "-movflags", "+faststart",
                                "-an",                      # no audio track
                                str(web_video),
                            ],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL,
                        )

                if web_video.exists():
                    playback_rate = st.select_slider(
                        "Playback Speed",
                        options=[0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0],
                        value=1.0,
                        format_func=lambda x: f"{x}×" if x != 1.0 else "1× (Normal)",
                        help="Use ≤ 0.5× for slow-motion analysis of fast fragments. "
                             "Right-click the video player to adjust speed directly.",
                    )
                    st.video(str(web_video))
                    if playback_rate != 1.0:
                        # Inject JS to set playback rate on the video element
                        st.components.v1.html(
                            f"""
                            <script>
                            (function() {{
                                function setRate() {{
                                    const vids = window.parent.document.querySelectorAll('video');
                                    if (vids.length) {{
                                        vids[vids.length - 1].playbackRate = {playback_rate};
                                    }}
                                }}
                                setRate();
                                setTimeout(setRate, 500);
                                setTimeout(setRate, 1500);
                            }})();
                            </script>
                            """,
                            height=0,
                        )
                        st.info(
                            f"⏩ Playback rate set to **{playback_rate}×**. "
                            "You can also right-click the video → *Playback speed* "
                            "to adjust manually."
                        )
                else:
                    st.warning(
                        "⚠️ Could not convert video for browser playback. "
                        "Ensure ffmpeg is installed."
                    )

            # ── 4. Kinematic graph plots ─────────────────────────────
            plots_dir = kinematics_dir / "plots"
            plots = sorted(plots_dir.glob("*.png")) if plots_dir.exists() else []
            # Fallback: check kinematics_dir itself for PNGs
            if not plots:
                plots = sorted(kinematics_dir.glob("*.png"))

            if plots:
                st.markdown("#### 📈 Kinematic Profiles")
                viz_col1, viz_col2 = st.columns(2)
                for i, plot in enumerate(plots):
                    with viz_col1 if i % 2 == 0 else viz_col2:
                        st.image(
                            str(plot),
                            caption=plot.stem.replace("_", " ").title(),
                            use_container_width=True,
                        )

            # ── 5. Evaluation metrics (if GT was provided) ───────────
            if gt_path:
                st.markdown("#### 🎯 Tracking Evaluation Metrics")
                eval_dir = out_base / "evaluation"
                metrics_path = eval_dir / "metrics.json"
                if metrics_path.exists():
                    with open(metrics_path, "r") as f:
                        metrics = json.load(f)
                    e1, e2 = st.columns(2)
                    e1.metric("MOTA", f"{metrics.get('mota', 0.0):.3f}")
                    e2.metric("IDF1", f"{metrics.get('idf1', 0.0):.3f}")

        elif return_code is not None:
            status_placeholder.error(
                f"❌ Pipeline failed with exit code {return_code}"
            )
            st.code(accumulated_log[-8000:], language="bash")
