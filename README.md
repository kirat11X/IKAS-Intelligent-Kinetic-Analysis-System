<p align="center">
  <img src="assets/ikas_logo.png" alt="IKAS — Intelligent Kinetic Analysis System" width="760"/>
</p>

# Rock Fragment Detection & Kinetic Analysis (IKAS)

An end-to-end computer vision and scientific-Python R&D pipeline for **instance segmentation, multi-object tracking, and 2D/pseudo-3D kinematic analysis** of rock fragments and fast-moving objects in high-speed trial video (e.g., falling rocks, projectile trials, and debris dispersion).

## Project Basics

**IKAS** performs **non-contact detection and speed measurement using cameras instead of physical measurement of objects.** Rather than relying on manual physical measurements, catch trays, or contact sensors to measure fragment sizes, displacements, and velocities, the pipeline extracts:
- **Automated Visual Detection & Segmentation** directly from high-speed or standard video frames.
- **Camera-Based Speed Estimation** by tracking each object across frames and converting pixel motion into physical units ($\text{m/s}$) using camera optics (focal length, sensor width, distance) or 4-point perspective homography combined with the camera's capture frame rate.

![Demo Tracking Output](assets/demo.gif)

---

## Working Outputs & Showcase
![VIDEO-RESULTS](resultss.mp4)

Real inference and kinematic analysis outputs across high-speed trials, falling rocks, and outdoor gravel scenes:

| Dashboard: Analysis Results & Velocity Summary | Dashboard: Speed & Trajectory Kinematics |
| :---: | :---: |
| ![UI Analysis Results](assets/showcase_ui_results.png) | ![UI Kinematic Plots](assets/showcase_ui_plots.png) |

| High-Speed 50,000 FPS Fragmentation | Falling Rock Segmentation & Tracking |
| :---: | :---: |
| ![High-Speed Egg Impact](assets/showcase_highspeed_egg.png) | ![Falling Rocks](assets/showcase_falling_rocks.png) |

| High-Speed Small-Debris Tracking | Dense Outdoor Gravel Detection |
| :---: | :---: |
| ![Debris Tracking](assets/showcase_debris_tracking.png) | ![Gravel Field](assets/showcase_gravel_field.png) |

---

## Demo Videos & Presentation (`Demo/`)

Full walkthroughs, social reels, and slide deck hosted in [`Demo/`](Demo/) (also mirrored on [Hugging Face Models](https://huggingface.co/kritansh/IKAS-Intelligent-Kinetic-Analysis-System/tree/main/Demo) and [Hugging Face Datasets](https://huggingface.co/datasets/kritansh/IKAS-Intelligent-Kinetic-Analysis-System/tree/main/Demo)):

- **Presentation:** [`Demo/IKAS_Project_Presentation.pptx`](Demo/IKAS_Project_Presentation.pptx) (12-slide widescreen deck)
- **5-Minute Complete Codebase & Workings Deep Dive:** [`Demo/video_03_codebase_and_workings_deep_dive.mp4`](Demo/video_03_codebase_and_workings_deep_dive.mp4)
- **2-Minute Walkthroughs:**
  - [`Demo/video_01_project_progress_and_results.mp4`](Demo/video_01_project_progress_and_results.mp4) — Project progress, dataset curation, model training & live results
  - [`Demo/video_02_architecture_and_calibration.mp4`](Demo/video_02_architecture_and_calibration.mp4) — 6-stage architecture, pinhole & homography calibration & GPU presets
- **30-Second Instagram Reels (9:16 Vertical):**
  1. [`Demo/reel_01_camera_vs_physical.mp4`](Demo/reel_01_camera_vs_physical.mp4) — Non-contact camera velocity vs. physical instruments
  2. [`Demo/reel_02_models_and_dataset.mp4`](Demo/reel_02_models_and_dataset.mp4) — Unified 61,777-file dataset + YOLOv8m-seg & YOLOv8m
  3. [`Demo/reel_03_live_tracking_demo.mp4`](Demo/reel_03_live_tracking_demo.mp4) — TrialPreprocessor + live falling-rock tracking
  4. [`Demo/reel_04_calibration_and_kinematics.mp4`](Demo/reel_04_calibration_and_kinematics.mp4) — Pinhole/homography calibration, Capture FPS & Z-depth proxy
  5. [`Demo/reel_05_dashboard_and_docker.mp4`](Demo/reel_05_dashboard_and_docker.mp4) — Streamlit UI, HF auto-download & cross-OS Docker

---

## Architecture

```mermaid
flowchart LR
    A["High-Speed Trial Video"] --> B["YOLOv8m-seg\n(rock_fragment)"]
    A --> C["Trial Preprocessor\n(HSV Flash + Motion Mask)"]
    B --> D["Detection Filter"]
    C --> D
    D --> E["Multi-Object Tracker\n(ByteTrack / BoTSORT / SimpleIoU)"]
    E --> F["Scale & Homography\nCalibration"]
    F --> G["Kinematics & Alerts\n(Velocity, Z-Proxy, Speed Threshold)"]
```

1. **Instance Segmentation (`train_yolo.py`, `track_rocks_video.py`)**: Fine-tuned **YOLOv8m-seg** detecting a unified `rock_fragment` class.
2. **Trial Preprocessing (`trial_preprocess.py`)**: Parallel HSV bright-flash masking (`flash_mask`) and temporal frame-differencing (`motion_mask`) to suppress glare and static-background false positives between the detector and tracker.
3. **Multi-Object Tracking (`track_rocks_video.py`)**: Supports Ultralytics ByteTrack / BoTSORT and a custom `SimpleIoUTracker`, exporting annotated video and per-frame `tracks.csv`.
4. **Physical Calibration (`properties_camera.py`, `calibrate_scale.py`, `view_transformer.py`)**: Pinhole camera + optical/digital zoom + high-speed FPS time-dilation scaling, 2-point pixel-to-meter calibration, and 4-point homography ground-plane mapping (`ViewTransformer`).
5. **Kinematics & Safety Alerts (`analyze_tracks.py`, `flyrock_detector.py`)**: Computes smoothed 2D velocity, heading, optical-expansion Z-depth proxy ($Z \propto 1/\sqrt{\text{area}}$), and flags high-velocity outliers.

---

## Model Performance

Two **YOLOv8m** models are trained for 100 epochs (`batch=2`) on unified single-class (`0: rock_fragment`) data:

| Model Variant | Task | Dataset Manifest | `imgsz` | Box P | Box R | Box mAP@50 | Box mAP@50-95 | Mask mAP@50 | Mask mAP@50-95 |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **YOLOv8m-seg** *(default)* | Instance Segmentation | `master_data_seg.yaml` | `640` | `0.883` | `0.754` | **0.852** | **0.576** | **0.837** | **0.499** |
| **YOLOv8m** | Bounding-Box Detection | `master_data.yaml` | `800` | `0.821` | `0.679` | **0.772** | **0.535** | — | — |

- **Use Segmentation (`YOLOv8m-seg`)** when you want pixel-level fragment masks and accurate `mask_area_px` for optical-expansion Z-depth estimation.
- **Use Detection (`YOLOv8m`)** when you only need fast bounding boxes and 2D trajectories.
- Both models can be selected directly in the Streamlit sidebar (**Model Variant** dropdown) or uploaded as custom `.pt`/`.onnx` weights.

> **Dataset Note:** Adjacent fragment datasets (including stone, rock, and glass fragment sources) were intentionally unified under a single `rock_fragment` class (ID `0`) to improve shape generalization across varied textures and lighting. The curated rock/fragment `data/` subsets (19 subsets, ~1.8 GB) are hosted on [Hugging Face Datasets](https://huggingface.co/datasets/kritansh/IKAS-Intelligent-Kinetic-Analysis-System), and base YOLO checkpoints (`yolov8m.pt`, `yolov8m-seg.pt`, `yolov8x-seg.pt`, `yolo11n.pt`, `yolo26n.pt`) are available under `base_models/` on [Hugging Face Models](https://huggingface.co/kritansh/IKAS-Intelligent-Kinetic-Analysis-System). *(Raw multi-GB datasets, offline wheels, and model weights are hosted on Hugging Face rather than GitHub due to GitHub's 100 MB file limit.)*

![Segmentation Training Results](assets/results.png)

- **Segmentation training logs:** [`ikas_project/fragment_segmentation/results.csv`](ikas_project/fragment_segmentation/results.csv) | [`assets/results.png`](assets/results.png)
- **Detection training logs:** [`ikas_project/fragment_detection/results.csv`](ikas_project/fragment_detection/results.csv) | [`assets/detection_results.png`](assets/detection_results.png)

<details>
<summary>Detection Training Results & Validation Confusion Matrix</summary>

| Detection Training Results | Segmentation Confusion Matrix |
| :---: | :---: |
| ![Detection Results](assets/detection_results.png) | ![Confusion Matrix](assets/confusion_matrix.png) |

</details>

---

## Calibration & Parameter Reference

### Calibration Math
1. **Pinhole Spatial Calibration** *(used automatically when Perspective Control Points are omitted)*:
   $$\text{pixel\_pitch}_{\text{mm}} = \frac{\text{Sensor Width} / \text{Digital Zoom}}{\text{Video Width (px)}}, \qquad \text{meters\_per\_px} = \text{Distance} \times \frac{\text{pixel\_pitch}_{\text{mm}}}{\text{Focal Length} \times \text{Optical Zoom}}$$
   Physical scale factor: $\text{px\_per\_meter} = 1 / \text{meters\_per\_px}$.
   *(Alternative interactive 2-point pixel calibration: `python calibrate_scale.py --video trial.mp4 --known-length 1.0`)*
2. **Perspective Homography Calibration** *(recommended for angled cameras)*:
   Supplying **Source Control Points** (`x0,y0 x1,y1 x2,y2 x3,y3` ordered top-left → top-right → bottom-right → bottom-left) plus **Calibration Region Width / Height (m)** fits a planar homography via `ViewTransformer` (`view_transformer.py`), removing perspective foreshortening. Pick points interactively with:
   ```bash
   python view_transformer.py --video trial.mp4
   ```
3. **Temporal Time-Dilation Calibration**:
   Physical frame delta is $\Delta t = 1 / \text{Capture FPS}$, giving slow-motion multiplier $\text{Capture FPS} / \text{Playback FPS}$. Always set **Capture FPS** to the real high-speed camera recording rate for accurate $\text{m/s}$ speeds.

### Every Parameter Explained & Recommended Settings (Good GPU / Best Output)

| Section | Parameter | What It Does | Recommended (Good GPU ≥ 8 GB VRAM, Best Output) |
| :--- | :--- | :--- | :--- |
| **Camera Optics** | `Focal Length (mm)` | Lens focal length (`50.0` default). Multiplied by Optical Zoom. | Match exact lens spec (e.g., `24`, `35`, `50`) |
| | `Sensor Width (mm)` | Physical sensor width (`36.0` full-frame default). Sets pixel pitch. | Match camera datasheet (e.g., `36.0` FF, `23.5` APS-C, `14.0` high-speed CMOS) |
| | `Optical Zoom (x)` | Lens zoom multiplier (`1.0` default); scales effective focal length. | Exact optical zoom used during recording |
| | `Digital Zoom (x)` | In-camera digital crop multiplier (`1.0` default); shrinks effective sensor width. | `1.0` (avoid digital zoom if possible) |
| **Scene Geometry** | `Distance to Trial (m)` | Camera-to-trial-plane Z distance in metres (`10.0` default). | Measure physical distance accurately (overridden if homography is set) |
| | `Video Width (px)` | Horizontal frame width (`1920` default) for pixel-pitch computation. | Match actual video resolution (`1920`, `1280`, `3840`) |
| **Perspective (Optional)** | `Source Control Points` | 4 pixel corners (`x0,y0 ...`) of a known flat rectangle in the scene. | **Recommended whenever camera is angled** (run `view_transformer.py`) |
| | `Calibration Region Width (m)` | Real-world physical width ($W$) of the 4-point calibration rectangle. | Exact measured width in metres |
| | `Calibration Region Height (m)` | Real-world physical height ($H$) of the 4-point calibration rectangle. | Exact measured height in metres |
| | `Speed Smoothing Window (s)` | Uniform rolling-window duration for smoothing instantaneous speed (`0` = off). | **`0.2` – `0.5` s** for crisp peaks; `1.0` s if tracks are jittery |
| **Temporal** | `Capture FPS (True)` | True physical camera frame rate (`10000` default). Controls $\Delta t$ for $\text{m/s}$. | Exact camera FPS (e.g., `240`, `1000`, `10000`) |
| | `Playback FPS (Encoded)` | Encoded container FPS (`30` default) for slow-motion playback scaling. | Exact video file FPS (`30` or `60`) |
| **Model** | `Inference Image Size (px)` | YOLO input size (`imgsz`). Higher catches smaller/distant debris. | **`1280`** (best speed/detail on 8–12 GB GPU; **`1536`** on 16+ GB GPU) |
| | `YOLO Confidence Threshold` | Minimum confidence (`0.05`–`0.95`) to keep a fragment detection. | **`0.30` – `0.40`** (captures motion-blurred fragments); `0.50`–`0.55` on clean clips |
| | `Max Fragment Area (% of frame)` | Drops detections larger than this % of frame area (`20%` default). | **`20%`** (`15%`–`20%`) |
| | `Min Detections per Track` | Minimum frames a track must persist (`3` default) to enter `track_summary.csv`. | **`3` – `5`** frames |
| | `YOLO Weights Path` | Path to `.pt` or `.onnx` checkpoint (auto-downloads from HF if missing). | `ikas_project/fragment_segmentation/weights/best.pt` |
| **Safety** | `Flyrock Speed Threshold (m/s)` | Cutoff (`100.0` default) flagging fast outlier tracks in red + `flyrock_alerts.csv`. | Trial-specific (e.g., `5`–`15` m/s falling rocks, `100+` m/s high-speed trials) |
| **Trial Preprocessing** | `Enable Trial Filter` | Enables HSV flash masking + temporal frame differencing before tracking. | **Off** on clean/studio clips; **On** with bright glare or static rock piles |
| | `Flash Saturation Threshold` | HSV Saturation cutoff (`150` default); masks pixels with $S > \text{Sat}$ and $V > \text{Val}$. | `150` (raise to `170`–`190` to preserve sunlit orange rocks) |
| | `Flash Value Threshold` | HSV Brightness cutoff (`200` default); masks only intense bright glare cores. | `200` (`220` to only mask saturated white-hot glare) |
| | `Motion Difference Threshold` | Inter-frame grayscale diff threshold (`10` default) for `motion_mask`. | **`6` – `8`** for slow/small objects; `10`–`15` to reject camera shake |
| | `Minimum Fragment Area (px)` | Minimum bbox pixel area (`100` default) kept by the trial filter. | **`64` – `100` px** |
| | `Save Debug Overlays` | Saves per-frame red (`flash_mask`) + green (`motion_mask`) images to `trial_debug/`. | Enable when tuning thresholds |

---

## Quickstart

### 1. Local Python Setup

```bash
git clone https://github.com/kirat11X/IKAS-Intelligent-Kinetic-Analysis-System.git
cd IKAS-Intelligent-Kinetic-Analysis-System
pip install -r requirements.txt
```

**Weights (Hugging Face Auto-Download):**  
Model weights (`best.pt` and `best.onnx`) are hosted on Hugging Face ([`kritansh/IKAS-Intelligent-Kinetic-Analysis-System`](https://huggingface.co/kritansh/IKAS-Intelligent-Kinetic-Analysis-System)). On first run, `best.pt` is automatically downloaded if local weights are not present (override via `IKAS_HF_REPO_ID`):

```bash
streamlit run app.py
```

- **Hugging Face Model:** [`kritansh/IKAS-Intelligent-Kinetic-Analysis-System`](https://huggingface.co/kritansh/IKAS-Intelligent-Kinetic-Analysis-System)
- **Hugging Face Dataset:** [`kritansh/IKAS-Intelligent-Kinetic-Analysis-System`](https://huggingface.co/datasets/kritansh/IKAS-Intelligent-Kinetic-Analysis-System)

### 2. Test Kinematics Without a Video

Use the included sample tracking CSV to test the kinematic analysis layer immediately:

```bash
python analyze_tracks.py examples/sample_tracks.csv --fps 240 --px-per-meter 200 --min-det 3
```

### 3. End-to-End CLI Pipeline

```bash
python run_pipeline_e2e.py --video path/to/trial.mp4 --trial-mode --imgsz 1280 --conf 0.35 --capture-fps 1000 --playback-fps 30
```

---

## Docker (Linux, macOS, Windows)

### CPU (All Operating Systems)

```bash
docker compose up --build ikas-cpu
```

Open **http://localhost:8501** in your browser.

### GPU (NVIDIA CUDA on Linux / Windows WSL2)

```bash
docker compose --profile gpu up --build ikas-gpu
```

Or build directly with `docker build -t ikas-rock-detection .` (`Dockerfile.gpu` for CUDA).

---

## Air-Gapped Windows Deployment

For offline Windows environments without internet access, pre-configured `.bat` installers (`INSTALL.bat`, `LAUNCH.bat`, `RUN.bat`, `install_offline_windows.bat`) and packaging scripts (`pack_for_airgap.sh`, `download_offline_wheels.sh`) are included in the repository root.

---

## License

This project is licensed under the [MIT License](LICENSE).
