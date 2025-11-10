import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import torch
from torch.utils.data import Dataset


def generate_synthetic_csv(path='data_synth.csv', n=500, seed=42):
    np.random.seed(seed)
    rows = []
    for i in range(n):
        length = 100
        width = 100
        area=length*width
        thickness = np.random.choice([1.0, 1.2, 1.6, 2.0])
        aperture = np.random.uniform(0.15, 0.4)
        ar = thickness / aperture


        line_width = np.random.uniform(0.05, 0.5)
        line_pitch = line_width + np.random.uniform(0.05, 0.5)
        current = np.random.uniform(2.0, 5.0)
        time = np.random.uniform(10.0, 40.0)
        # 目标厚度（需求），作为训练输入的一部分
        target = 10 + 5 * (current - 2) + np.random.normal(0, 1)
        rows.append({
            'batch_id': i,
            'length': length,
            'width': width,
            'area': area,
            'thickness': thickness,
            'aperture': aperture,
            'ar': ar,
            'current': current,
            'time': time,
            'target_via': target
        })
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"Synthetic CSV saved to {path}")
    return path


class PlatingTorchDataset(Dataset):
    def __init__(self, csv_path=None, static_cols=None, target_cols=None, *, scaler=None, dump_scaler_path=None, df=None):
        """通用数据集

        - 可传入 df（优先于 csv_path）以便外部完成 train/val 划分。
        - 可传入已有 scaler（则仅 transform，不再 fit）。
        - dump_scaler_path：仅当内部 fit scaler 时才会保存到该路径；传入外部 scaler 时不保存。
        """
        if df is None:
            assert csv_path is not None, "Either df or csv_path must be provided"
            df = pd.read_csv(csv_path)
        df = df.reset_index(drop=True)
        if static_cols is None:
            # 移除 'time' 作为输入特征（time 将作为预测目标）
            static_cols = ['area', 'thickness', 'aperture', 'ar', 'target_via']
        if target_cols is None:
            # 现在默认同时预测 current 和 time
            target_cols = ['current', 'time']

        self.static_cols = static_cols
        self.target_cols = target_cols

        # 数值清洗：处理诸如 '24/22'、空格、逗号等字符串，转换为数值；
        # 目标列中的非法值样本将被丢弃，静态列中的缺失将用中位数填充。
        def _parse_num(x):
            if pd.isna(x):
                return np.nan
            if isinstance(x, (int, float, np.number)):
                return float(x)
            try:
                s = str(x).strip().replace(',', '')
                if '/' in s:
                    parts = [p.strip() for p in s.split('/') if p.strip()]
                    for p in parts:  # 策略：取第一个可解析的部分
                        try:
                            return float(p)
                        except Exception:
                            continue
                    return np.nan
                return float(pd.to_numeric(s, errors='coerce'))
            except Exception:
                return np.nan

        cols_to_parse = [c for c in set(static_cols + target_cols) if c in df.columns]
        for c in cols_to_parse:
            df[c] = df[c].apply(_parse_num)

        before = len(df)
        mask = df[target_cols].notna().all(axis=1)
        df = df[mask].reset_index(drop=True)
        dropped = before - len(df)
        if dropped > 0:
            print(f"[PlatingTorchDataset] Dropped {dropped} rows due to non-numeric targets in {target_cols}")

        for c in static_cols:
            if c in df.columns:
                med = df[c].median() if not pd.isna(df[c].median()) else 0.0
                df[c] = df[c].fillna(med)

        
        statics = []
        targets = []
        for i in range(0, len(df)):
            static = df.loc[i, static_cols].values.astype(np.float32)
            target = df.loc[i, target_cols].values.astype(np.float32)
            statics.append(static)
            targets.append(target)
        self.statics = np.stack(statics)
        self.targets = np.stack(targets)

        # scalers (only for static features)
        if scaler is None:
            self.static_scaler = StandardScaler()
            self.statics = self.static_scaler.fit_transform(self.statics)
            # save scaler for consistent preprocessing during inference (only when fitted here)
            if dump_scaler_path is not None:
                joblib.dump(self.static_scaler, dump_scaler_path)
        else:
            self.static_scaler = scaler
            self.statics = self.static_scaler.transform(self.statics)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return {
            'static': torch.tensor(self.statics[idx], dtype=torch.float32),
            'target': torch.tensor(self.targets[idx], dtype=torch.float32)
        }
