import argparse
import json
import os
import numpy as np
import pandas as pd
import torch
import joblib
import matplotlib.pyplot as plt

from data_pipeline import PlatingTorchDataset
from model import SimpleDMRI_Former


def load_artifacts(exp_dir: str):
    meta_path = os.path.join(exp_dir, 'meta.json')
    if not os.path.exists(meta_path):
        raise FileNotFoundError(f'meta.json not found in {exp_dir}')
    with open(meta_path, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    best_path = meta['artifacts']['best_path'] or meta['artifacts']['final_path']
    scaler_path = meta['artifacts']['scaler_path']
    static_cols = meta['static_cols']
    return best_path, scaler_path, static_cols, meta


def build_model(best_path: str, n_feats: int, device: str = 'cpu'):
    model = SimpleDMRI_Former(n_static_feats=n_feats)
    state = torch.load(best_path, map_location=device)
    model.load_state_dict(state)
    model.eval().to(device)
    return model


def permutation_importance(model, Xs: np.ndarray, y: np.ndarray, col_idx: int, target_idx: int = 0, device: str = 'cpu', repeats: int = 5):
    X_t = torch.tensor(Xs, dtype=torch.float32, device=device)
    with torch.no_grad():
        base_pred = model(X_t).cpu().numpy()[:, target_idx]
    base_err = np.mean(np.abs(base_pred - y.reshape(-1)))

    rng = np.random.default_rng(0)
    imps = []
    for _ in range(repeats):
        Xp = Xs.copy()
        rng.shuffle(Xp[:, col_idx])
        with torch.no_grad():
            pred = model(torch.tensor(Xp, dtype=torch.float32, device=device)).cpu().numpy()[:, target_idx]
        err = np.mean(np.abs(pred - y.reshape(-1)))
        imps.append(err - base_err)
    return float(np.mean(imps)), float(np.std(imps))


def partial_dependence_1d(model, scaler, static_cols, base_row: dict, feature_name: str, values: np.ndarray, target_idx: int = 0, device: str = 'cpu'):
    rows = []
    for v in values:
        row = base_row.copy()
        row[feature_name] = float(v)
        rows.append([row[c] for c in static_cols])
    X = np.array(rows, dtype=np.float32)
    Xs = scaler.transform(X)
    with torch.no_grad():
        pred = model(torch.tensor(Xs, dtype=torch.float32, device=device)).cpu().numpy()[:, target_idx]
    return pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp_dir', type=str, default='./checkpoints', help='实验目录，包含 meta.json/best.pth/static_scaler.pkl')
    parser.add_argument('--csv', type=str, required=True, help='用于构造样本的 CSV（与训练同源）')
    parser.add_argument('--feature_grid', type=str, nargs='*', default=['time', 'ar'], help='要分析的特征列表')
    parser.add_argument('--target', type=str, choices=['current', 'time'], default='current', help='要分析的预测目标（current 或 time）')
    parser.add_argument('--grid_size', type=int, default=15)
    parser.add_argument('--no_show', action='store_true', help='仅保存图片，不弹出窗口')
    args = parser.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 如果 exp_dir 是总目录，则选择最近的一个子目录；否则直接使用传入目录
    exp_dir = args.exp_dir
    if os.path.isdir(exp_dir):
        # 如果直接包含 meta.json 就用它；否则选择最近的子目录
        if not os.path.exists(os.path.join(exp_dir, 'meta.json')):
            subs = [os.path.join(exp_dir, d) for d in os.listdir(exp_dir) if os.path.isdir(os.path.join(exp_dir, d))]
            if subs:
                exp_dir = sorted(subs, key=os.path.getmtime)[-1]

    # 图片输出目录
    pic_dir = os.path.join(exp_dir, 'pic')
    os.makedirs(pic_dir, exist_ok=True)

    best_path, scaler_path, static_cols, meta = load_artifacts(exp_dir)
    scaler = joblib.load(scaler_path)

    # 构造一个样本池用于置换重要性（使用 CSV + 仅 transform，不再 fit）
    df = pd.read_csv(args.csv)
    missing = [c for c in static_cols if c not in df.columns]
    if missing:
        raise ValueError(f'CSV 缺少推理所需列: {missing}; 需要列顺序: {static_cols}')

    # 取前 N 行作为样本池
    N = min(512, len(df))
    base_df = df.iloc[:N].copy()

    # 缺失值简单填充（与数据集一致）
    for c in static_cols:
        med = base_df[c].median() if not pd.isna(base_df[c].median()) else 0.0
        base_df[c] = base_df[c].fillna(med)

    X = base_df[static_cols].values.astype(np.float32)
    Xs = scaler.transform(X)

    # 构建模型
    model = build_model(best_path, n_feats=len(static_cols), device=device)
    target_idx = 0 if args.target == 'current' else 1
    with torch.no_grad():
        y = model(torch.tensor(Xs, dtype=torch.float32, device=device)).cpu().numpy()[:, target_idx]

    # 置换重要性（收集 → 打印 → 可视化）
    print(f'=== Permutation Importance (N={len(Xs)}) ===')
    pi_records = []
    for feat in args.feature_grid:
        if feat in static_cols:
            idx = static_cols.index(feat)
            mean_imp, std_imp = permutation_importance(model, Xs, y, idx, target_idx=target_idx, device=device)
            pi_records.append((feat, mean_imp, std_imp))
            print(f'  {feat}: ΔMAE = {mean_imp:.6f} ± {std_imp:.6f}')
        else:
            print(f'  {feat}: 不在 static_cols 中（跳过）')

    if pi_records:
        feats, means, stds = zip(*pi_records)
        order = np.argsort(means)[::-1]
        feats_plot = [feats[i] for i in order]
        means_plot = [means[i] for i in order]
        stds_plot = [stds[i] for i in order]

        plt.figure(figsize=(8, 4.5), dpi=140)
        bars = plt.bar(range(len(feats_plot)), means_plot, yerr=stds_plot, capsize=4, color='#4C78A8')
        plt.xticks(range(len(feats_plot)), feats_plot, rotation=0)
        plt.ylabel('ΔMAE (permute)')
        plt.title('Permutation Importance (higher means more important)')
        plt.tight_layout()
        out_path = os.path.join(pic_dir, 'permutation_importance.png')
        plt.savefig(out_path)
        if not args.no_show:
            try:
                plt.show()
            except Exception:
                pass
        plt.close()

    # 偏依赖（what-if）
    # 取 base 行（用样本池第 1 行），逐点改 feature 并观察 current 输出
    base_row = {c: float(base_df.iloc[0][c]) for c in static_cols}
    print('\n=== Partial Dependence (what-if) ===')
    for feat in args.feature_grid:
        if feat not in static_cols:
            continue
        # 构造网格：根据列的分位数范围
        col_vals = base_df[feat]
        vmin, vmax = np.nanpercentile(col_vals, [5, 95])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = float(col_vals.min()), float(col_vals.max())
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            # 实在拿不到范围，fallback 一个默认范围
            vmin, vmax = 0.0, 1.0
        grid = np.linspace(vmin, vmax, args.grid_size)
        preds = partial_dependence_1d(model, scaler, static_cols, base_row, feat, grid, target_idx=target_idx, device=device)
        print(f'  {feat}:')
        print(f'    grid:  {np.round(grid, 4).tolist()}')
        print(f'    preds: {np.round(preds, 4).tolist()}')

        # 画并保存偏依赖曲线
        plt.figure(figsize=(6, 4), dpi=140)
        plt.plot(grid, preds, color='#F58518', linewidth=2)
        plt.xlabel(feat)
        ylabel = f'predicted {args.target}'
        plt.ylabel(ylabel)
        plt.title(f'Partial Dependence of {args.target} on {feat}')
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        pdp_path = os.path.join(pic_dir, f'pdp_{feat}.png')
        plt.savefig(pdp_path)
        if not args.no_show:
            try:
                plt.show()
            except Exception:
                pass
        plt.close()


if __name__ == '__main__':
    main()
