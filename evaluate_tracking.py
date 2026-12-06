import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import motmetrics as mm


def _validate_csv(csv_path: Path) -> pd.DataFrame:
    """Validates that the CSV file exists and has the required columns."""
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    
    df = pd.read_csv(csv_path)
    required_cols = {"frame", "track_id", "x1", "y1", "x2", "y2"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"CSV missing required columns {missing}: {csv_path}")
    
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate tracking metrics (MOTA, IDF1) against ground truth."
    )
    parser.add_argument(
        "--pred-csv",
        type=str,
        required=True,
        help="Path to our predicted tracks CSV.",
    )
    parser.add_argument(
        "--gt-csv",
        type=str,
        required=True,
        help="Path to the ground-truth tracks CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="tracking_runs/evaluation/",
        help="Directory to save the metrics report (default: tracking_runs/evaluation/).",
    )
    return parser.parse_args()


def run(args: argparse.Namespace) -> None:
    # 1. Load and Validate CSVs
    try:
        pred_df = _validate_csv(Path(args.pred_csv))
        gt_df = _validate_csv(Path(args.gt_csv))
    except (FileNotFoundError, ValueError) as e:
        print(f"Error: {e}")
        sys.exit(1)

    print("Loaded predicted and ground-truth tracking data. Computing metrics...")

    # 2. Setup motmetrics accumulator
    # Set auto_id to True to generate accumulation indices per frame
    acc = mm.MOTAccumulator(auto_id=True)

    # Find the global union of frames across both sets
    frames = sorted(set(gt_df["frame"].unique()).union(set(pred_df["frame"].unique())))

    # 3. Iterate frame-by-frame
    for frame in frames:
        gt_frame = gt_df[gt_df["frame"] == frame]
        pred_frame = pred_df[pred_df["frame"] == frame]
        
        gt_ids = gt_frame["track_id"].values
        pred_ids = pred_frame["track_id"].values
        
        # motmetrics expects bounding boxes in [x, y, width, height] format
        if len(gt_frame) > 0:
            gt_rects = np.array([
                [row["x1"], row["y1"], row["x2"] - row["x1"], row["y2"] - row["y1"]]
                for _, row in gt_frame.iterrows()
            ])
        else:
            gt_rects = np.empty((0, 4))
            
        if len(pred_frame) > 0:
            pred_rects = np.array([
                [row["x1"], row["y1"], row["x2"] - row["x1"], row["y2"] - row["y1"]]
                for _, row in pred_frame.iterrows()
            ])
        else:
            pred_rects = np.empty((0, 4))

        # Distance metric: IoU matrix with 0.5 maximum overlap threshold
        # (Values > 0.5 overlap area are considered valid, equivalent to distance < 0.5)
        # Note: mm.distances.iou_matrix returns distance (1 - IoU). 
        # max_iou is the maximum valid distance.
        distances = mm.distances.iou_matrix(gt_rects, pred_rects, max_iou=0.5)
        
        # Update accumulator for the frame
        acc.update(
            gt_ids,
            pred_ids,
            distances,
            frameid=frame
        )

    # 4. Compute Metrics
    mh = mm.metrics.create()
    metrics_list = [
        'mota', 'idf1', 'num_switches', 
        'mostly_tracked', 'mostly_lost', 
        'num_objects', 'num_predictions', 
        'num_matches', 'num_false_positives', 'num_misses'
    ]
    
    summary = mh.compute(acc, metrics=metrics_list, name="IKAS_Pipeline")
    
    # 5. Extract thresholds and format validation logic
    mota_val = summary.loc["IKAS_Pipeline", "mota"]
    idf1_val = summary.loc["IKAS_Pipeline", "idf1"]
    
    mota_pass = mota_val >= 0.70
    idf1_pass = idf1_val >= 0.65

    strsummary = mm.io.render_summary(
        summary,
        formatters=mh.formatters,
        namemap={
            'mota': 'MOTA', 
            'idf1': 'IDF1', 
            'num_switches': 'ID-Switches', 
            'mostly_tracked': 'MT', 
            'mostly_lost': 'ML'
        }
    )

    report_lines = [
        "=" * 80,
        "TRACKING METRICS REPORT",
        "=" * 80,
        strsummary,
        "-" * 80,
        "VALIDATION CHECKS:",
        f"MOTA Target (>= 0.70): {'[PASS]' if mota_pass else '[FAIL]'} ({mota_val:.2%})",
        f"IDF1 Target (>= 0.65): {'[PASS]' if idf1_pass else '[FAIL]'} ({idf1_val:.2%})",
        "=" * 80
    ]
    report = "\n".join(report_lines)

    # 6. Output to terminal and file
    print("\n" + report)
    
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "tracking_metrics_report.txt"
    
    with report_path.open("w") as f:
        f.write(report + "\n")
        
    print(f"\nReport saved successfully to: {report_path}")

    # Set appropriate exit code if validation fails
    if not (mota_pass and idf1_pass):
        print("Warning: One or more validation thresholds failed.")
        sys.exit(1)


if __name__ == "__main__":
    run(_parse_args())
