import argparse
import os
import json
import random
import datetime
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from data_pipeline import PlatingTorchDataset, generate_synthetic_csv
from model import SimpleDMRI_Former


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def focal_regression_loss(pred, target, gamma=1.0, eps=1e-6):
    err = pred - target
    if err.dim() == 1: # 视为 (B, 1)
        err = err.unsqueeze(1)
    mse = err.pow(2)                # (B, D)
    abs_err = err.abs()             # (B, D)
    abs_err_mean = abs_err.mean(dim=1)  # (B,)
    weight = (abs_err_mean / (abs_err_mean + eps)).pow(gamma)  # (B,)
    loss = (mse.mean(dim=1) * (1.0 + weight)).mean()
    return loss


def train(args):
    if not os.path.exists(args.csv):
        generate_synthetic_csv(args.csv, n=300)

    set_seed(args.seed)

    # 读取数据并按比例划分
    df_all = pd.read_csv(args.csv)
    train_df, val_df = train_test_split(
        df_all, test_size=args.val_ratio, random_state=args.seed, shuffle=True
    )

    os.makedirs(args.out_dir, exist_ok=True)
    scaler_path = os.path.join(args.out_dir, 'static_scaler.pkl')

    # 训练集内部 fit scaler 并保存到 out_dir；验证集仅 transform
    ds_train = PlatingTorchDataset(df=train_df, dump_scaler_path=scaler_path)
    ds_val = PlatingTorchDataset(df=val_df, scaler=ds_train.static_scaler)

    # DataLoader 参数（Windows 上建议逐步提高 num_workers）
    use_cuda = torch.cuda.is_available()
    pin_memory = True if use_cuda else False
    num_workers = args.num_workers
    train_loader_kwargs = dict(batch_size=args.batch_size, shuffle=True)
    val_loader_kwargs = dict(batch_size=args.batch_size, shuffle=False)
    if num_workers > 0:
        common_dl_args = dict(num_workers=num_workers, pin_memory=pin_memory, persistent_workers=True)
        if args.prefetch_factor is not None:
            common_dl_args.update(prefetch_factor=args.prefetch_factor)
        train_loader_kwargs.update(common_dl_args)
        val_loader_kwargs.update(common_dl_args)
    train_loader = DataLoader(ds_train, **train_loader_kwargs)
    val_loader = DataLoader(ds_val, **val_loader_kwargs)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = SimpleDMRI_Former(n_static_feats=ds_train.statics.shape[1])
    model.to(device)

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # 早停 & 最优保存（仅监控 current MAE）
    best_metric = float('inf')
    patience = args.patience
    best_path = os.path.join(args.out_dir, 'best.pth')
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            static = batch['static'].to(device)
            target = batch['target'].to(device)

            optimizer.zero_grad()
            current = model(static)
            target_current = target[:, 0]

            loss = F.mse_loss(current, target_current)

            # 标准反向传播与优化步骤
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item() * static.size(0)
            total_samples += static.size(0)

        scheduler.step()
        train_avg = total_loss / max(1, total_samples)

        # 验证阶段
        model.eval()
        cur_mae_sum = 0.0
        n_val = 0
        with torch.no_grad():
            for batch in val_loader:
                static = batch['static'].to(device)
                target = batch['target'].to(device)
                current = model(static)
                target_current = target[:, 0]

                bs = static.size(0)
                cur_mae_sum += torch.mean(torch.abs(current - target_current)).item() * bs
                n_val += bs

        cur_mae = cur_mae_sum / max(1, n_val)
        metric = cur_mae

        print(f"Epoch {epoch}/{args.epochs} train_loss={train_avg:.6f} | val_cur_MAE={cur_mae:.6f}")

        # 早停与保存最优
        if metric < best_metric:
            best_metric = metric
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improve for {patience} epochs). Best={best_metric:.6f}")
                break

    # 保存最后权重（带时间戳）
    last_path = os.path.join(args.out_dir, 'last.pth')
    torch.save(model.state_dict(), last_path)

    # 写入 meta.json
    meta = {
        'seed': args.seed,
        'static_cols': ds_train.static_cols,
        'target_cols': ds_train.target_cols,
        'device': str(device),
        'hparams': {
            'epochs': args.epochs,
            'batch_size': args.batch_size,
            'lr': args.lr,
            'weight_decay': 1e-5,
            'scheduler': 'CosineAnnealingLR',
            'num_workers': args.num_workers,
            'prefetch_factor': args.prefetch_factor,
            'val_ratio': args.val_ratio,
            'patience': args.patience
        },
        'model_bounds': {
            'current_min': float(model.current_min),
            'current_max': float(model.current_max)
        },
        'artifacts': { 
            'best_path': os.path.join(args.out_dir, 'best.pth') if os.path.exists(best_path) else None,
            'last_fixed': last_path,
            'scaler_path': scaler_path
        },
        'created': datetime.datetime.now().isoformat()
    }
    with open(os.path.join(args.out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f'Training finished. Best: {best_path if os.path.exists(best_path) else "(not improved)"} |Last: {last_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, default='data_synth.csv')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--out_dir', type=str, default=f".\checkpoints\{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--val_ratio', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=30)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--prefetch_factor', type=int, default=None)
    args = parser.parse_args()
    train(args)
