"""
analyze_tracks.py  —  Phase 1 Kinematic Analysis
IKAS / Fragment Kinetics Pipeline

Reads the tracks.csv produced by track_rocks_video.py and computes:
  - Per-frame 2D velocity vectors (vx, vy) in pixel/frame and pixel/s
  - Instantaneous speed magnitude and heading angle
  - Z-depth proxy via optical expansion  (area ∝ 1/Z²  →  Z ∝ 1/√area)
  - Rolling-window smoothed speed (perspective-corrected if ViewTransformer provided)
  - Optional physical unit conversion via --px-per-meter calibration factor

Outputs:
  <output_dir>/frame_kinematics.csv   — per-detection velocity
  <output_dir>/track_summary.csv      — per-track aggregated metrics
  <output_dir>/plots/                 — trajectory map + speed profiles

Usage:
    python analyze_tracks.py tracks.csv --fps 30 --min-det 3
    python analyze_tracks.py tracks.csv --fps 240 --px-per-meter 220 --min-det 5
    python analyze_tracks.py tracks.csv --fps 240 \\
        --source-pts "100,200 820,205 960,800 -60,800" \\
        --target-wh "25 40" --speed-window 1.0
"""

import argparse
import math
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend — safe for servers
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.ndimage import uniform_filter1d


# ──────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────

def _centroid(row):
    return (row["x1"] + row["x2"]) / 2.0, (row["y1"] + row["y2"]) / 2.0


def _apparent_size(area_px: float) -> float:
    """Linear apparent size s = √(mask_area).  Z ∝ focal_length / s."""
    return math.sqrt(max(area_px, 1.0))


def _z_proxy(area_px: float) -> float:
    """Normalised inverse apparent-size.  Larger value → further away."""
    return 1.0 / _apparent_size(area_px)


def _smooth(arr: np.ndarray, window: int) -> np.ndarray:
    """Uniform sliding-window smoother; handles short arrays gracefully."""
    w = min(window, len(arr))
    if w < 2:
        return arr.copy()
    return uniform_filter1d(arr.astype(float), size=w, mode="nearest")


def rolling_speed(
    positions: np.ndarray,
    frames: np.ndarray,
    fps: float,
    window_s: float = 1.0,
    transformer=None,
    px_per_meter: float | None = None,
) -> np.ndarray:
    """
    Compute smoothed speed for a track using a backward-looking rolling window.

    For each frame i, speed is computed as:
        total_euclidean_distance_over_window / elapsed_time_over_window

    where the window includes all frames within `window_s` seconds before frame i.

    If `transformer` is provided, pixel positions are transformed to world coords
    before computing distances (result in m/s).
    If `px_per_meter` is provided (and no transformer), distances are divided by
    px_per_meter (result in m/s).
    If neither is provided, result is in px/s.

    Args
    ----
        positions   : (N, 2) array of centroid pixel coords [cx, cy], sorted by frame.
        frames      : (N,) int array of frame indices, sorted ascending.
        fps         : Capture frame rate (real FPS, not playback FPS).
        window_s    : Rolling window size in seconds. Default 1.0.
        transformer : Optional ViewTransformer for perspective correction.
        px_per_meter: Optional constant calibration factor.

    Returns
    -------
        (N,) float array of smoothed speeds. Index 0 is 0.0 (no history).
    """
    n = len(positions)
    speeds = np.zeros(n, dtype=float)

    if n < 2:
        return speeds

    # Transform to world coords if transformer is provided
    if transformer is not None:
        world_pos = transformer.transform_points(positions.astype(np.float32))
    elif px_per_meter is not None:
        world_pos = positions.astype(float) / px_per_meter
    else:
        world_pos = positions.astype(float)

    window_frames = max(2, int(window_s * fps))

    for i in range(1, n):
        start_idx = max(0, i - window_frames)
        window_pos = world_pos[start_idx : i + 1]   # shape (k, 2)
        diffs = np.diff(window_pos, axis=0)          # shape (k-1, 2)
        dist = np.sqrt((diffs ** 2).sum(axis=1)).sum()
        dt = (int(frames[i]) - int(frames[start_idx])) / fps
        speeds[i] = dist / dt if dt > 0 else 0.0

    return speeds


# ──────────────────────────────────────────────
#  Core computation
# ──────────────────────────────────────────────

def compute_track_kinematics(
    df: pd.DataFrame,
    fps: float,
    min_det: int,
    smooth_window: int,
    px_per_meter: float | None,
    smooth_window_s: float = 1.0,
    transformer=None,
):
    """
    Returns (frame_df, summary_df).

    frame_df   — one row per detection with instantaneous kinematics
    summary_df — one row per qualifying track with aggregated metrics

    Args
    ----
        df            : Raw tracks DataFrame from track_rocks_video.py.
        fps           : Real capture frame rate.
        min_det       : Minimum detections per track to qualify.
        smooth_window : Centroid smoothing window (frames) before differentiation.
        px_per_meter  : Spatial calibration factor (pixels per metre). Optional.
        smooth_window_s: Rolling-window size in seconds for smoothed speed.
        transformer   : Optional ViewTransformer for perspective-corrected speed.
    """
    df = df.sort_values(["track_id", "frame"]).copy()
    df["cx"] = (df["x1"] + df["x2"]) / 2.0
    df["cy"] = (df["y1"] + df["y2"]) / 2.0
    df["bbox_w"] = df["x2"] - df["x1"]
    df["bbox_h"] = df["y2"] - df["y1"]
    df["mask_area_px"] = df["mask_area_px"].fillna(df["bbox_w"] * df["bbox_h"])
    df["apparent_size"] = df["mask_area_px"].apply(_apparent_size)
    df["z_proxy"] = df["mask_area_px"].apply(_z_proxy)

    frame_rows = []
    summary_rows = []

    for tid, grp in df.groupby("track_id"):
        grp = grp.sort_values("frame").reset_index(drop=True)
        n = len(grp)

        if n < min_det:
            continue

        frames = grp["frame"].values.astype(int)
        cx = grp["cx"].values
        cy = grp["cy"].values
        area = grp["mask_area_px"].values
        z = grp["z_proxy"].values
        conf = grp["confidence"].values

        # Optional smoothing before differentiation
        if smooth_window > 1:
            cx = _smooth(cx, smooth_window)
            cy = _smooth(cy, smooth_window)

        # ── per-frame velocity ──────────────────────────────────────
        vx = np.zeros(n)
        vy = np.zeros(n)
        vz = np.zeros(n)

        for i in range(1, n):
            dt_frames = max(frames[i] - frames[i - 1], 1)
            vx[i] = (cx[i] - cx[i - 1]) / dt_frames   # px / frame
            vy[i] = (cy[i] - cy[i - 1]) / dt_frames
            vz[i] = (z[i] - z[i - 1]) / dt_frames      # z-proxy / frame

        speed_px_f = np.sqrt(vx**2 + vy**2)            # px / frame
        speed_px_s = speed_px_f * fps                  # px / s
        direction_deg = np.degrees(np.arctan2(-vy, vx))  # +x=right, +y=up

        # Z interpretation: increasing z_proxy → shrinking → receding from camera
        z_velocity = vz * fps   # z-proxy units / s

        # ── Rolling-window smoothed speed ──────────────────────────────────
        positions_arr = np.column_stack([cx, cy])  # (N, 2), already smoothed if smooth>1
        smooth_speeds = rolling_speed(
            positions=positions_arr,
            frames=frames,
            fps=fps,
            window_s=smooth_window_s,
            transformer=transformer,
            px_per_meter=px_per_meter,
        )
        # smooth_speeds is in world units/s if calibrated, else px/s
        use_metric_smooth = (transformer is not None or px_per_meter is not None)

        for i in range(n):
            row = {
                "track_id":           int(tid),
                "frame":              int(frames[i]),
                "cx":                 round(float(cx[i]), 2),
                "cy":                 round(float(cy[i]), 2),
                "vx_px_per_frame":    round(float(vx[i]), 4),
                "vy_px_per_frame":    round(float(vy[i]), 4),
                "speed_px_per_frame": round(float(speed_px_f[i]), 4),
                "speed_px_per_s":     round(float(speed_px_s[i]), 2),
                "direction_deg":      round(float(direction_deg[i]), 1),
                "z_proxy":            round(float(z[i]), 6),
                "z_velocity_proxy_s": round(float(z_velocity[i]), 6),
                "mask_area_px":       int(area[i]),
                "apparent_size_px":   round(math.sqrt(float(area[i])), 2),
                "confidence":         round(float(conf[i]), 4),
            }
            if px_per_meter:
                row["speed_m_per_s"] = round(row["speed_px_per_s"] / px_per_meter, 4)

            # Smooth speed columns
            if use_metric_smooth:
                row["speed_smooth_m_per_s"] = round(float(smooth_speeds[i]), 4)
            else:
                row["speed_smooth_px_per_s"] = round(float(smooth_speeds[i]), 2)

            frame_rows.append(row)

        # ── per-track summary ────────────────────────────────────────
        speeds_nz = speed_px_s[1:]   # skip frame-0 zero
        net_dx = cx[-1] - cx[0]
        net_dy = cy[-1] - cy[0]
        net_disp = math.sqrt(net_dx**2 + net_dy**2)
        net_angle = math.degrees(math.atan2(-net_dy, net_dx))

        # Z-depth trend: linear regression on z_proxy vs frame
        # slope > 0  → fragment moving away; slope < 0 → approaching
        if n >= 3:
            z_slope, _ = np.polyfit(frames, z, 1)
        else:
            z_slope = 0.0

        area_change = int(area[-1]) - int(area[0])
        z_motion = ("approaching" if z_slope < -1e-6
                    else "receding"   if z_slope >  1e-6
                    else "lateral")

        summary = {
            "track_id":             int(tid),
            "n_detections":         n,
            "frame_start":          int(frames[0]),
            "frame_end":            int(frames[-1]),
            "duration_frames":      int(frames[-1] - frames[0]),
            "duration_s":           round((frames[-1] - frames[0]) / fps, 4),
            "cx_start":             round(float(cx[0]),  2),
            "cy_start":             round(float(cy[0]),  2),
            "cx_end":               round(float(cx[-1]), 2),
            "cy_end":               round(float(cy[-1]), 2),
            "net_displacement_px":  round(net_disp, 2),
            "net_direction_deg":    round(net_angle, 1),
            "mean_speed_px_per_s":  round(float(np.mean(speeds_nz)), 2) if len(speeds_nz) else 0.0,
            "peak_speed_px_per_s":  round(float(np.max(speeds_nz)),  2) if len(speeds_nz) else 0.0,
            "std_speed_px_per_s":   round(float(np.std(speeds_nz)),  2) if len(speeds_nz) else 0.0,
            "area_start_px":        int(area[0]),
            "area_end_px":          int(area[-1]),
            "area_change_px":       area_change,
            "z_slope_proxy":        round(float(z_slope), 8),
            "z_motion":             z_motion,
            "mean_confidence":      round(float(np.mean(conf)), 4),
        }
        if px_per_meter:
            summary["net_displacement_m"]  = round(net_disp / px_per_meter, 4)
            summary["mean_speed_m_per_s"]  = round(summary["mean_speed_px_per_s"]  / px_per_meter, 4)
            summary["peak_speed_m_per_s"]  = round(summary["peak_speed_px_per_s"]  / px_per_meter, 4)

        # ── Rolling-window smooth speed summary columns ─────────────────────
        smooth_nz = smooth_speeds[1:]  # skip index 0 (always 0.0)
        if use_metric_smooth:
            summary["peak_speed_smooth_m_per_s"] = (
                round(float(smooth_nz.max()), 4) if len(smooth_nz) else 0.0
            )
            summary["mean_speed_smooth_m_per_s"] = (
                round(float(smooth_nz.mean()), 4) if len(smooth_nz) else 0.0
            )
        else:
            summary["peak_speed_smooth_px_per_s"] = (
                round(float(smooth_nz.max()), 2) if len(smooth_nz) else 0.0
            )
            summary["mean_speed_smooth_px_per_s"] = (
                round(float(smooth_nz.mean()), 2) if len(smooth_nz) else 0.0
            )

        summary_rows.append(summary)

    frame_df   = pd.DataFrame(frame_rows)
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        summary_df = summary_df.sort_values("peak_speed_px_per_s", ascending=False)

    return frame_df, summary_df


# ──────────────────────────────────────────────
#  Visualisation
# ──────────────────────────────────────────────

def _track_colors(n_tracks: int):
    cmap = matplotlib.colormaps.get_cmap("tab20").resampled(max(n_tracks, 1))
    return [cmap(i) for i in range(n_tracks)]


def plot_trajectories(frame_df: pd.DataFrame, summary_df: pd.DataFrame,
                      out_path: Path, video_wh: tuple[int, int] | None = None):
    """Overlay all track centroids on a canvas with start/end markers."""
    fig, ax = plt.subplots(figsize=(10, 7), dpi=120)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")

    track_ids = summary_df["track_id"].tolist()
    colors = _track_colors(len(track_ids))

    for color, tid in zip(colors, track_ids):
        sub = frame_df[frame_df["track_id"] == tid].sort_values("frame")
        x, y = sub["cx"].values, sub["cy"].values
        ax.plot(x, y, "-", color=color, linewidth=1.4, alpha=0.85)
        if len(x):
            ax.scatter(x[0],  y[0],  s=40, color=color, marker="o", zorder=5)   # start
            ax.scatter(x[-1], y[-1], s=40, color=color, marker="x", zorder=5,   # end
                       linewidths=1.5)
            # label at start
            ax.text(x[0] + 4, y[0] - 4, f"T{tid}", fontsize=6,
                    color=color, alpha=0.9)

    if video_wh:
        ax.set_xlim(0, video_wh[0])
        ax.set_ylim(video_wh[1], 0)   # y-axis flipped (image coords)
    else:
        ax.invert_yaxis()

    ax.set_xlabel("X (pixels)", color="white")
    ax.set_ylabel("Y (pixels)", color="white")
    ax.set_title("Fragment Trajectories — Phase 1 Baseline", color="white", fontsize=12)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")

    legend_lines = [plt.Line2D([0], [0], color=c, lw=2) for c in colors[:len(track_ids)]]
    ax.legend(legend_lines,
              [f"T{t}" for t in track_ids],
              fontsize=5, ncol=max(1, len(track_ids) // 8),
              framealpha=0.3, labelcolor="white",
              loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Trajectory plot  → {out_path}")


def plot_speed_profiles(frame_df: pd.DataFrame, summary_df: pd.DataFrame,
                        fps: float, out_path: Path,
                        top_n: int = 10):
    """Speed-vs-time line plots for the fastest N tracks."""
    if summary_df.empty:
        return

    top_ids = summary_df.head(top_n)["track_id"].tolist()
    colors  = _track_colors(len(top_ids))

    fig, ax = plt.subplots(figsize=(11, 5), dpi=120)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")

    for color, tid in zip(colors, top_ids):
        sub = frame_df[frame_df["track_id"] == tid].sort_values("frame")
        t_s = sub["frame"].values / fps
        spd = sub["speed_px_per_s"].values
        ax.plot(t_s, spd, "-o", color=color, ms=3, lw=1.4, label=f"T{tid}")

    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("Speed (px / s)", color="white")
    ax.set_title(f"Speed Profiles — Top {top_n} Tracks by Peak Speed", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7, framealpha=0.3, labelcolor="white")
    ax.grid(alpha=0.15, color="white")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Speed profiles   → {out_path}")


def plot_z_proxy(frame_df: pd.DataFrame, summary_df: pd.DataFrame,
                 fps: float, out_path: Path, top_n: int = 10):
    """Z-depth proxy vs time — shows whether fragments are approaching or receding."""
    if summary_df.empty:
        return

    top_ids = summary_df.head(top_n)["track_id"].tolist()
    colors  = _track_colors(len(top_ids))

    fig, ax = plt.subplots(figsize=(11, 5), dpi=120)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")

    for color, tid in zip(colors, top_ids):
        sub = frame_df[frame_df["track_id"] == tid].sort_values("frame")
        t_s = sub["frame"].values / fps
        # Normalise so we see relative change rather than absolute value
        zp  = sub["z_proxy"].values
        zp_norm = (zp - zp[0]) / max(abs(zp).max(), 1e-9)
        ax.plot(t_s, zp_norm, "-", color=color, lw=1.4, label=f"T{tid}")

    ax.axhline(0, color="gray", lw=0.7, linestyle="--")
    ax.set_xlabel("Time (s)", color="white")
    ax.set_ylabel("ΔZ-proxy (normalised)  — rising = receding", color="white")
    ax.set_title("Optical Expansion Z-Depth Proxy (Phase 1)", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=7, framealpha=0.3, labelcolor="white")
    ax.grid(alpha=0.15, color="white")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Z-proxy plot     → {out_path}")


def plot_speed_histogram(summary_df: pd.DataFrame, out_path: Path):
    """Histogram of peak speeds across all qualifying tracks."""
    if summary_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 4), dpi=120)
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#0f0f1a")

    speeds = summary_df["peak_speed_px_per_s"].values
    ax.hist(speeds, bins=min(15, len(speeds)), color="#4fc3f7", edgecolor="#0f0f1a", alpha=0.85)
    ax.axvline(speeds.mean(), color="#ff7043", lw=1.5, linestyle="--",
               label=f"Mean: {speeds.mean():.1f} px/s")
    ax.set_xlabel("Peak Speed (px / s)", color="white")
    ax.set_ylabel("Count", color="white")
    ax.set_title("Distribution of Peak Fragment Speeds", color="white")
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444")
    ax.legend(fontsize=8, framealpha=0.3, labelcolor="white")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Speed histogram  → {out_path}")


# ──────────────────────────────────────────────
#  Entry point
# ──────────────────────────────────────────────

def run(args):
    tracks_csv  = Path(args.tracks_csv).expanduser().resolve()
    output_dir  = Path(args.output_dir).expanduser().resolve()
    plots_dir   = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading  {tracks_csv}")
    df = pd.read_csv(tracks_csv)

    required = {"frame", "track_id", "x1", "y1", "x2", "y2", "mask_area_px", "confidence"}
    missing  = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in CSV: {missing}")

    print(f"  {len(df)} detections, {df['track_id'].nunique()} unique tracks")

    # Build optional ViewTransformer
    transformer = None
    if getattr(args, "source_pts", None) and getattr(args, "target_wh", None):
        from view_transformer import ViewTransformer, parse_source_pts, parse_target_wh
        src = parse_source_pts(args.source_pts)
        tgt = parse_target_wh(args.target_wh)
        transformer = ViewTransformer(source=src, target=tgt)
        print(f"  ViewTransformer loaded — perspective correction active.")

    frame_df, summary_df = compute_track_kinematics(
        df,
        fps            = args.fps,
        min_det        = args.min_det,
        smooth_window  = args.smooth,
        px_per_meter   = args.px_per_meter,
        smooth_window_s= getattr(args, "speed_window", 1.0),
        transformer    = transformer,
    )

    qualifying = len(summary_df)
    print(f"  {qualifying} tracks with ≥ {args.min_det} detections qualify for analysis")

    # ── save CSVs ────────────────────────────────
    frame_out   = output_dir / "frame_kinematics.csv"
    summary_out = output_dir / "track_summary.csv"
    frame_df.to_csv(frame_out,   index=False)
    summary_df.to_csv(summary_out, index=False)
    print(f"\nOutputs:")
    print(f"  Frame kinematics → {frame_out}")
    print(f"  Track summary    → {summary_out}")
    print()

    # ── print top tracks ─────────────────────────
    if qualifying > 0:
        print("Top 10 tracks by peak speed:")
        top10 = summary_df.head(10)[
            ["track_id", "n_detections", "duration_frames",
             "net_displacement_px", "peak_speed_px_per_s",
             "mean_speed_px_per_s", "net_direction_deg", "z_motion"]
        ].to_string(index=False)
        print(top10)
        print()

        if args.px_per_meter and "peak_speed_m_per_s" in summary_df.columns:
            fastest = summary_df.iloc[0]
            print(f"  Fastest fragment (T{int(fastest['track_id'])}):")
            print(f"    Peak speed : {fastest['peak_speed_m_per_s']:.3f} m/s")
            print(f"    Mean speed : {fastest['mean_speed_m_per_s']:.3f} m/s")
            print(f"    Displacement: {fastest['net_displacement_m']:.4f} m")
    else:
        print("No tracks qualified for kinematic analysis (min detections not met).")

    # ── plots ─────────────────────────────────────
    if not args.no_plots and qualifying > 0:
        print("\nGenerating plots:")
        vwh = tuple(args.video_size) if args.video_size else None
        plot_trajectories(frame_df, summary_df,
                          plots_dir / "trajectories.png", vwh)
        plot_speed_profiles(frame_df, summary_df, args.fps,
                            plots_dir / "speed_profiles.png",
                            top_n=min(args.top_n, qualifying))
        plot_z_proxy(frame_df, summary_df, args.fps,
                     plots_dir / "z_proxy.png",
                     top_n=min(args.top_n, qualifying))
        plot_speed_histogram(summary_df, plots_dir / "speed_histogram.png")

    print("\nPhase 1 kinematic analysis complete.")


def _parse():
    p = argparse.ArgumentParser(
        description="Phase 1 kinematic analysis of tracked rock fragments."
    )
    p.add_argument("tracks_csv",
                   help="Path to tracks.csv from track_rocks_video.py")
    p.add_argument("--fps",         type=float, default=30.0,
                   help="Camera frame rate (default 30). Must match recording FPS.")
    p.add_argument("--min-det",     type=int,   default=3,
                   help="Minimum detections per track to be included (default 3).")
    p.add_argument("--smooth",      type=int,   default=3,
                   help="Centroid smoothing window in frames before differentiation "
                        "(default 3; set 1 to disable).")
    p.add_argument("--px-per-meter", type=float, default=None,
                   help="Calibration factor: pixels per real-world metre. "
                        "Enables m/s output. Compute via known reference object.")
    p.add_argument("--top-n",       type=int,   default=10,
                   help="Number of fastest tracks to highlight in plots (default 10).")
    p.add_argument("--video-size",  type=int,   nargs=2,  default=None,
                   metavar=("W", "H"),
                   help="Video resolution WxH to scale the trajectory canvas "
                        "correctly, e.g. --video-size 1920 1080.")
    p.add_argument("--output-dir",  default="tracking_runs/kinematics",
                   help="Directory for output CSV and plots.")
    p.add_argument("--no-plots",    action="store_true",
                   help="Skip plot generation (CSV outputs only).")
    # ── New: rolling-window speed and perspective correction ─────────────────
    p.add_argument(
        "--speed-window",
        type=float, default=1.0,
        help="Rolling window size in seconds for smoothed speed computation "
             "(default 1.0). Set 0 to disable (uses a 2-frame minimum window).",
    )
    p.add_argument(
        "--source-pts",
        type=str, default=None,
        metavar="COORDS",
        help="Four pixel control points as 'x0,y0 x1,y1 x2,y2 x3,y3'. "
             "Enables ViewTransformer-based perspective correction. "
             "Requires --target-wh.",
    )
    p.add_argument(
        "--target-wh",
        type=str, default=None,
        metavar="'W H'",
        help="Real-world width and height (metres) of the calibration region, "
             "e.g. '25 40'. Required when --source-pts is provided.",
    )

    args = p.parse_args()

    if args.source_pts and not args.target_wh:
        p.error("--target-wh is required when --source-pts is provided")

    return args


if __name__ == "__main__":
    run(_parse())
