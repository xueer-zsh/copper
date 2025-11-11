import argparse
import json
import os
from pathlib import Path

import pandas as pd

from inference import predict_params


def run(csv_path: str, exp_dir: str, out_path: str = "final_data.csv", model_filename: str = "best.pth", save_backup: bool = True) -> None:
    exp_dir = Path(exp_dir)
    csv_file = Path(csv_path)

    if not exp_dir.is_dir():
        raise SystemExit(f"exp_dir not found: {exp_dir}")

    meta_path = exp_dir / "meta.json"
    if not meta_path.is_file():
        raise SystemExit(f"meta.json not found in exp_dir: {meta_path}")

    if not csv_file.is_file():
        raise SystemExit(f"CSV not found: {csv_file}")

    with meta_path.open("r", encoding="utf-8") as f:
        meta = json.load(f)

    static_cols = meta.get("static_cols")
    if not isinstance(static_cols, list) or not static_cols:
        raise SystemExit("meta.json missing 'static_cols' list")

    # Load CSV
    df = pd.read_csv(csv_file)

    # Validate columns
    missing = [c for c in static_cols if c not in df.columns]
    if missing:
        raise SystemExit(
            "Columns missing in CSV: " + ", ".join(missing) +
            f"\nExpected order (from meta.json): {static_cols}"
        )

    # Coerce to numeric; if non-numeric values exist they become NaN
    feats = df[static_cols].apply(pd.to_numeric, errors="coerce")

    # Simple, conservative NaN handling: fill with column median
    if feats.isna().any().any():
        feats = feats.fillna(feats.median(numeric_only=True))

    cur_preds = []
    time_preds = []
    for i, row in feats.iterrows():
        values = row.tolist()
        try:
            res = predict_params(values, dir=str(exp_dir), model_filename=model_filename)
            # predict_params returns (current, time) tuple
            if isinstance(res, (list, tuple)) and len(res) >= 2:
                cur_val, time_val = float(res[0]), float(res[1])
            else:
                # if a single value returned, assume it's current and set time=NaN
                cur_val, time_val = float(res), float('nan')
        except Exception as e:
            # on per-row failure, record NaN and continue
            cur_val, time_val = float('nan'), float('nan')
        cur_preds.append(cur_val)
        time_preds.append(time_val)

    # Append predictions to a copy of original dataframe and write to new out_path
    out_df = df.copy()
    out_df['pred_current'] = cur_preds
    out_df['pred_time'] = time_preds

    # optionally save a backup of the original csv (unchanged)
    if save_backup:
        backup_path = csv_file.with_suffix(csv_file.suffix + ".bak")
        df.to_csv(backup_path, index=False, encoding="utf-8")

    # Write results to out_path (do not overwrite original csv unless user set out_path to same)
    out_path=os.path.join(exp_dir, out_path)
    out_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Wrote {len(out_df)} rows with predictions to {out_path} (columns: pred_current, pred_time).")


def main():
    parser = argparse.ArgumentParser(description="Batch inference on CSV; save predictions (current,time) to a new file.")
    parser.add_argument("--input_csv", default="inf_data.csv", help="CSV file path (default: inf_data.csv)")
    parser.add_argument("--exp_dir", required=True, help="Checkpoint directory containing best.pth, static_scaler.pkl, and meta.json")
    parser.add_argument("--output_csv", default="final_data.csv", help="Output CSV path to write inputs+predictions (default: final_data.csv)")
    parser.add_argument("--model_filename", default="best.pth", help="Model file name inside exp_dir (default: best.pth)")
    parser.add_argument("--no_backup", action="store_true", help="Do not write a .bak backup copy")

    args = parser.parse_args()
    run(
        csv_path=args.input_csv,
        exp_dir=args.exp_dir,
        out_path=args.output_csv,
        model_filename=args.model_filename,
        save_backup=(not args.no_backup),
    )


if __name__ == "__main__":
    main()
