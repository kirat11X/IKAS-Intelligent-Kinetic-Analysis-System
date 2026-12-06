import argparse
import sys
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _validate_input_csv(csv_path: Path, use_metric: bool) -> tuple[pd.DataFrame, str]:
    """
    Validates the input CSV and ensures required columns are present.

    Prefers the rolling-window smoothed speed column when available, with a
    graceful fallback to the instantaneous peak column so that old CSVs
    (without smooth columns) never cause a crash.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    # Guard against empty file (0 tracks produced by the pipeline)
    if csv_path.stat().st_size == 0:
        return pd.DataFrame(), None

    try:
        df = pd.read_csv(csv_path)
    except Exception:
        # Header-only or malformed file — treat as empty
        return pd.DataFrame(), None

    if df.empty:
        return df, None

    # Prefer smooth column when available (more stable than instantaneous)
    if use_metric:
        if "peak_speed_smooth_m_per_s" in df.columns:
            speed_col = "peak_speed_smooth_m_per_s"
        else:
            speed_col = "peak_speed_m_per_s"
    else:
        if "peak_speed_smooth_px_per_s" in df.columns:
            speed_col = "peak_speed_smooth_px_per_s"
        else:
            speed_col = "peak_speed_px_per_s"

    smooth_label = " (smoothed rolling-window)" if "smooth" in speed_col else " (instantaneous)"
    print(f"  Using speed column: {speed_col}{smooth_label}")

    # Define required columns based on schema
    required_cols = {"track_id", "duration_s", "z_motion", "z_slope_proxy", speed_col}

    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        if speed_col in missing and use_metric:
            raise ValueError(
                f"Missing '{speed_col}' column. Ensure the pipeline was calibrated "
                "with --px-per-meter before using the --use-metric flag."
            )
        raise ValueError(f"CSV missing required columns {missing}: {csv_path}")

    return df, speed_col


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Flyrock safety alert module. Identifies approaching fragments with high speeds."
    )
    parser.add_argument(
        "--summary-csv",
        type=str,
        required=True,
        help="Path to track_summary.csv produced by analyze_tracks.py.",
    )
    parser.add_argument(
        "--speed-threshold",
        type=float,
        required=True,
        help="Safety speed threshold to trigger an alert.",
    )
    parser.add_argument(
        "--use-metric",
        action="store_true",
        help="Use 'peak_speed_m_per_s' instead of pixel speed (requires calibrated tracks).",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    # 1. Load and validate dataframe
    try:
        df, speed_col = _validate_input_csv(Path(args.summary_csv), args.use_metric)
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    # Handle empty results (0 tracks — trial filter may have suppressed all detections)
    if speed_col is None or df.empty:
        print("\n" + "=" * 70)
        print("FLYROCK SAFETY DETECTOR".center(70))
        print("=" * 70)
        print("\n  [i] No tracks found — nothing to evaluate for flyrock hazards.")
        print("      Check that the trial filter thresholds are not too aggressive,")
        print("      or that the video contains detectable fragment motion.")
        print("=" * 70)
        return

    # 2. Filter for flyrock anomalies
    is_approaching = df["z_motion"] == "approaching"
    is_fast = df[speed_col] > args.speed_threshold
    hazardous_mask = is_approaching & is_fast

    hazardous_df = df[hazardous_mask]
    non_hazardous_df = df[~hazardous_mask]

    # 3. Terminal Alert Output
    print("\n" + "=" * 70)
    print("FLYROCK SAFETY DETECTOR".center(70))
    print("=" * 70)

    speed_unit = "m/s" if args.use_metric else "px/s"

    if hazardous_df.empty:
        print(f"\n  [✓] ALL CLEAR: No fragments exceeded {args.speed_threshold} {speed_unit} while approaching.")
    else:
        print(f"\n  [!] WARNING: {len(hazardous_df)} HAZARDOUS FRAGMENT(S) DETECTED!")
        print("-" * 70)
        print(f"  {'Track ID':<10} | {'Peak Speed':<15} | {'Z-Slope (Proxy)':<15}")
        print("-" * 70)
        for _, row in hazardous_df.iterrows():
            print(f"  {int(row['track_id']):<10} | {row[speed_col]:<10.2f} {speed_unit:<4} | {row['z_slope_proxy']:<15.4f}")

    print("=" * 70)

    # 4. CSV Export
    csv_out_dir = Path("tracking_runs/kinematics")
    csv_out_dir.mkdir(parents=True, exist_ok=True)
    csv_out_path = csv_out_dir / "flyrock_alerts.csv"
    hazardous_df.to_csv(csv_out_path, index=False)
    print(f"\nAlerts exported to: {csv_out_path}")

    # 5. Scatter Plot Visualization
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0f0f1a")
    ax.set_facecolor("#1a1a2e")

    # Plot non-hazardous fragments
    if not non_hazardous_df.empty:
        ax.scatter(
            non_hazardous_df["duration_s"],
            non_hazardous_df[speed_col],
            color="#4fc3f7",
            alpha=0.6,
            s=40,
            label="Safe / Receding"
        )

    # Plot hazardous fragments
    if not hazardous_df.empty:
        ax.scatter(
            hazardous_df["duration_s"],
            hazardous_df[speed_col],
            color="#ff5252",
            edgecolor="white",
            linewidth=1.0,
            s=100,
            zorder=5,  # Ensure flyrocks render on top
            label="Hazardous Flyrock"
        )

    # Draw the safety threshold line
    ax.axhline(
        y=args.speed_threshold,
        color="#ff7043",
        linestyle="--",
        linewidth=2.0,
        label=f"Safety Threshold ({args.speed_threshold} {speed_unit})"
    )

    # Configure styling and labels
    ax.set_xlabel("Track Duration (seconds)", color="white", fontsize=11, labelpad=10)
    ax.set_ylabel(f"Peak Speed ({speed_unit})", color="white", fontsize=11, labelpad=10)
    ax.set_title("Flyrock Hazard Detection & Analysis", color="white", fontsize=14, pad=15)
    
    ax.tick_params(colors="white")
    ax.grid(True, color="#ffffff", alpha=0.1, linestyle="--")

    # Formatting legend
    legend = ax.legend(facecolor="#0f0f1a", edgecolor="#ffffff", framealpha=0.8)
    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()

    # Save plot
    plot_dir = csv_out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    plot_path = plot_dir / "flyrock_scatter.png"
    
    fig.savefig(str(plot_path), dpi=300, facecolor="#0f0f1a")
    plt.close(fig)
    print(f"Visual scatter plot saved to: {plot_path}")


if __name__ == "__main__":
    run(_parse_args())
