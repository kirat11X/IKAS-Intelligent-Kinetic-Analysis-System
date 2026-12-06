# Rock Fragment Detection & Kinetic Analysis (IKAS)

An end-to-end computer vision and scientific-Python R&D pipeline for **instance segmentation, multi-object tracking, and 2D/pseudo-3D kinematic analysis** of rock fragments and fast-moving objects in high-speed trial video (e.g., falling rocks, projectile trials, and debris dispersion).

![Demo Tracking Output](assets/demo.gif)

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

Trained **YOLOv8m-seg** for 100 epochs at `640×640` (`batch=2`) on `master_data_seg.yaml`.

| Metric | Box (B) | Mask (M) |
| :--- | :---: | :---: |
| **Precision** | 0.883 | 0.874 |
| **Recall** | 0.754 | 0.742 |
| **mAP@50** | **0.852** | **0.837** |
| **mAP@50-95** | 0.576 | 0.499 |

> **Dataset Note:** Adjacent fragment datasets (including stone and glass fragment sources) were intentionally unified under a single `rock_fragment` class (ID `0`) to improve shape generalization across varied textures and lighting.

![Training Results](assets/results.png)

<details>
<summary>Validation Confusion Matrix</summary>

![Confusion Matrix](assets/confusion_matrix.png)

</details>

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
python analyze_tracks.py examples/sample_tracks.csv --fps 60 --min-det 3
```

### 3. End-to-End CLI Pipeline

```bash
python run_pipeline_e2e.py --video path/to/trial.mp4 --trial-mode --capture-fps 1000 --playback-fps 30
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
