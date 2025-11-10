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

        # 输出两个值：current 和 time
        self.param_head = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 2))

        # bounds for current and time (used to map sigmoid outputs to meaningful ranges)
        self.current_min, self.current_max = 10,30
        self.time_min, self.time_max = 35,75

    def forward(self, static):
        # static: (batch, n_static)
        b = static.size(0)
        s = F.relu(self.static_proj(static))  # (batch, d_model)
        joint = s
        x = F.relu(self.fc(joint)).unsqueeze(1)  # (batch, 1, d_model)
        x = self.transformer(x).squeeze(1)  # (batch, d_model)

        params_raw = self.param_head(x)  # (batch, 2)

        params = torch.sigmoid(params_raw)
        cur_pred = self.current_min + (self.current_max - self.current_min) * params[:, 0]
        time_pred = self.time_min + (self.time_max - self.time_min) * params[:, 1]

        # 返回形状 (batch, 2) -> [:,0]=current, [:,1]=time
        return torch.stack([cur_pred, time_pred], dim=1)
