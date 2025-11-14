import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import torch
from torch.utils.data import Dataset


class PlatingTorchDataset(Dataset):
    def __init__(self, csv_path=None, static_cols=None, target_cols=None, *, scaler=None, dump_scaler_path=None, df=None):
        
        if df is None:
            assert csv_path is not None, "Either df or csv_path must be provided"
            df = pd.read_csv(csv_path)
        df = df.reset_index(drop=True)
        if static_cols is None:
            static_cols = ['area', 'thickness', 'aperture', 'ar', 'time', 'target_via']
        if target_cols is None:
            target_cols = ['current']

        self.static_cols = static_cols
        self.target_cols = target_cols
        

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
            try:
                static = df.loc[i, static_cols].values.astype(np.float32)
                target = df.loc[i, target_cols].values.astype(np.float32)
            except Exception as e:
                print(f"Error processing row {i}: {e}")
                print(f"static data: {df.loc[i, static_cols].values}")
                print(f"target data: {df.loc[i, target_cols].values}")
                raise   
            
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
