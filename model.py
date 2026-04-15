import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from bayesian_layers import BayesianLinear


class CausalConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size,
            padding=self.pad,
            dilation=dilation
        )

    def forward(self, x):
        out = self.conv(x)
        return out[:, :, :-self.pad]


class BatteryNet(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()

        # ---------------- CNN ----------------
        mobilenet = models.mobilenet_v3_small(weights="DEFAULT")
        self.encoder = mobilenet.features

        # modify input channels (2-channel GAF)
        self.encoder[0][0] = nn.Conv2d(2, 16, 3, 2, 1, bias=False)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(576, latent_dim)

        # ---------------- TEMPORAL (TCN) ----------------
        self.tcn = nn.Sequential(
            CausalConv1d(latent_dim, 64, 3, 1),
            nn.GELU(),
            CausalConv1d(64, 64, 3, 2),
            nn.GELU()
        )

        # ? ADD THIS (VERY IMPORTANT)
        self.norm = nn.LayerNorm(64)

        self.dropout = nn.Dropout(0.2)

        # ---------------- BAYESIAN HEADS ----------------
        self.soh_head = BayesianLinear(64, 1)
        self.rul_head = BayesianLinear(64, 1)

        # ---------------- INIT ----------------
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        B, T, C, H, W = x.shape

        # merge batch and time
        x = x.view(B * T, C, H, W)

        # CNN
        feat = self.encoder(x)
        feat = self.pool(feat).flatten(1)

        # latent projection
        z = self.fc(feat)

        # reshape to sequence
        z = z.view(B, T, -1).transpose(1, 2)  # (B, latent, T)

        # TCN
        z = self.tcn(z)

        # temporal aggregation
        z = torch.mean(z, dim=2)

        # ? normalization (critical)
        z = self.norm(z)

        z = self.dropout(z)

        # outputs
        soh = torch.sigmoid(self.soh_head(z))
        rul = F.softplus(self.rul_head(z))

        return soh, rul