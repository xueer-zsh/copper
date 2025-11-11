import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleDMRI_Former(nn.Module):
    def __init__(self, n_static_feats, d_model=128, nhead=4, num_layers=2, n_modes=4):
        super().__init__()
        self.static_proj = nn.Linear(n_static_feats, d_model)
        self.fc = nn.Linear(d_model, d_model)

        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*2, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.param_head = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 1))

        self.current_min, self.current_max = 10,35

    def forward(self, static):
        # static: (batch, n_static)
        b = static.size(0)
        s = F.relu(self.static_proj(static))  # (batch, d_model)
        joint = s
        x = F.relu(self.fc(joint)).unsqueeze(1)  # (batch, 1, d_model)
        x = self.transformer(x).squeeze(1)  # (batch, d_model)

        params_raw = self.param_head(x)

        current = self.current_min + (self.current_max - self.current_min) * torch.sigmoid(params_raw.squeeze(1))
        return current
