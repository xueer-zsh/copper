import joblib
import torch
from model import SimpleDMRI_Former
import numpy as np
import argparse
import os

def predict_params(static_raw, dir='null', model_filename='best.pth'):
    if dir == 'null' or model_filename == 'null':
        raise ValueError("exp_dir and model_filename must be provided")
    static_scaler_path = os.path.join(dir, 'static_scaler.pkl')
    model_path = os.path.join(dir, model_filename)
    static_scaler = joblib.load(static_scaler_path)                     
    static = static_scaler.transform(np.array(static_raw).reshape(1, -1))

    model = SimpleDMRI_Former(n_static_feats=static.shape[1])
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()

    with torch.no_grad():
        import torch as _th
        static_t = _th.tensor(static, dtype=_th.float32)
        current = model(static_t)
    return float(current.item())


def main():
    parser = argparse.ArgumentParser(description="Predict plating current from static features using a trained checkpoint.")
    parser.add_argument("--exp_dir", "--dir", dest="exp_dir", required=True, help="Checkpoint directory containing best.pth and static_scaler.pkl")
    parser.add_argument("--model_filename", default="best.pth", help="Model file name inside exp_dir (default: best.pth)")
    parser.add_argument("--features", "-f", nargs="+", type=float, required=True, help="Static features in order specified by exp_dir/meta.json -> static_cols")
    args = parser.parse_args()

    # Basic validation for existence
    if not os.path.isdir(args.exp_dir):
        raise SystemExit(f"exp_dir not found: {args.exp_dir}")

    try:
        pred = predict_params(args.features, dir=args.exp_dir, model_filename=args.model_filename)
    except Exception as e:
        # Provide a clearer hint when feature count mismatches scaler expectation
        meta_path = os.path.join(args.exp_dir, 'meta.json')
        hint = ""
        if os.path.isfile(meta_path):
            try:
                import json
                with open(meta_path, 'r', encoding='utf-8') as f:
                    meta = json.load(f)
                cols = meta.get('static_cols')
                if isinstance(cols, list):
                    hint = f"\nExpected order: {cols}"
            except Exception:
                pass
        raise SystemExit(f"Prediction failed: {e}{hint}")

    # Print numeric prediction only (easy to pipe or capture)
    print(f"{pred:.6f}")


if __name__ == "__main__":
    main()

