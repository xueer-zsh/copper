import argparse
import json
import os
from pathlib import Path

import pandas as pd

from inference import predict_params


def run(csv_path: str, exp_dir: str, out_col: str = "pred_current", model_filename: str = "best.pth", save_backup: bool = True) -> None:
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

    preds = []
    for _, row in feats.iterrows():
        values = row.tolist()
        pred = predict_params(values, dir=str(exp_dir), model_filename=model_filename)
        preds.append(pred)

    df[out_col] = preds
import argparse
import json
from pathlib import Path
from shutil import copy2

import pandas as pd

from inference import predict_params


def run(csv_path: str, exp_dir: str, out_col: str = "pred_current", model_filename: str = "best.pth") -> pd.DataFrame:
    """Compute predictions and return a DataFrame with a new column `out_col`.
    This function does NOT modify the source CSV file.
    """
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

    preds = []
    for _, row in feats.iterrows():
        values = row.tolist()
        pred = predict_params(values, dir=str(exp_dir), model_filename=model_filename)
        preds.append(pred)

    df[out_col] = preds

    # Do NOT write back to the source CSV here. Return the DataFrame so caller may save it where desired.
    print(f"Computed {len(df)} predictions (column: {out_col}). Not writing to source CSV.")
    return df



def main():
    parser = argparse.ArgumentParser(description="Batch inference on CSV; compute predictions and save to a separate final CSV (do not modify source).")
    parser.add_argument("--input_csv", default="inf_data.csv", help="CSV file path (default: inf_data.csv)")
    parser.add_argument("--exp_dir", required=True, help="Checkpoint directory containing best.pth, static_scaler.pkl, and meta.json")
    parser.add_argument("--out_col", default="pred_current", help="Output column name (default: pred_current)")
    parser.add_argument("--model_filename", default="best.pth", help="Model file name inside exp_dir (default: best.pth)")
    parser.add_argument("--output_csv", default="output_data.csv", help="Path to save final input+prediction CSV (default: final_data.scv)")
    parser.add_argument("--no_backup", action="store_true", help="Do not write a .bak backup copy of the original input CSV")

    args = parser.parse_args()

    # Compute predictions (does NOT modify source file)
    df_with_preds = run(
        csv_path=args.input_csv,
        exp_dir=args.exp_dir,
        out_col=args.out_col,
        model_filename=args.model_filename,
    )

    # Optionally backup original input CSV (unmodified)
    if not args.no_backup:
        src = Path(args.input_csv)
        if src.is_file():
            backup_path = src.with_suffix(src.suffix + ".bak")
            try:
                copy2(src, backup_path)
                print(f"Backed up original CSV to: {backup_path}")
            except Exception as e:
                print(f"Warning: failed to create backup of original CSV: {e}")

    # Save final combined CSV (inputs + predictions) to --output_csv
    try:
        final_path = Path(args.output_csv)
        final_path.parent.mkdir(parents=True, exist_ok=True)

        # Only format the prediction column to 8 decimal places; keep other columns unchanged
        df_out = df_with_preds.copy()
        out_col = args.out_col
        if out_col in df_out.columns:
            # Format numeric values in the output column to 8 decimal places as strings
            df_out[out_col] = df_out[out_col].apply(lambda v: f"{v:.8f}" if pd.notnull(v) else "")
        else:
            print(f"Warning: output column '{out_col}' not found in results; writing without special formatting.")

        # Write final CSV without a global float_format so other numeric columns keep their original formatting
        final_path=os.path.join(args.exp_dir, final_path)
        df_out.to_csv(final_path, index=False, encoding="utf-8-sig")
        print(f"Saved final CSV with inputs+predictions to: {final_path}")
    except Exception as e:
        raise SystemExit(f"Failed to write final CSV '{args.output_csv}': {e}")


if __name__ == "__main__":
    main()
