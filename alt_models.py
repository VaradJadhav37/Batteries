"""
alt_models.py
=============
Self-contained file that:
  1. Extracts raw data from Oxford_Battery_Degradation_Dataset_1.mat
  2. Preprocesses into time-series sequences (no external CSV needed)
  3. Trains GRU, BiGRU, and WaveNet CNN
  4. Saves all plots (loss curves, scatter, residuals, comparison) -> outputs2/
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")           # headless — no GUI needed
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from oxford_extractor import extract_oxford_dataset

# Set reproducibility seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# ============================================================
# CONFIG
# ============================================================
MAT_FILE   = "Oxford_Battery_Degradation_Dataset_1.mat"
SEQ_LEN    = 200        # resample every discharge curve to 200 points
EPOCHS     = 60
BATCH_SIZE = 16
LR         = 1e-3
OUTPUT_DIR = "outputs2"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}")
print(f"Plots -> {os.path.abspath(OUTPUT_DIR)}\n")


# ============================================================
# STEP 1: LOAD RAW DATA FROM .MAT
# ============================================================
raw = extract_oxford_dataset(MAT_FILE)


# ============================================================
# STEP 2: PREPROCESSING
#   Per cycle (C1dc phase):
#     - Capacity  = abs(q[-1] - q[0])           (Coulomb counting)
#     - SoH       = Capacity_i / Capacity_0     (per-cell normalised)
#     - RUL       = (total_valid - idx - 1) / (total_valid - 1)  (normalised 0-1)
#     - Sequence  = [v, q, T] each resampled to SEQ_LEN points and min-max normalised
# ============================================================
def resample(arr, length=SEQ_LEN):
    if len(arr) < 2:
        return np.zeros(length, dtype=np.float32)
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, length)
    return interp1d(x_old, arr, kind="linear",
                    fill_value="extrapolate")(x_new).astype(np.float32)


def minmax(arr):
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-8:
        return np.zeros_like(arr)
    return (arr - lo) / (hi - lo)


print("Building sequences from raw cycles (Per-Cell Normalization)...")
all_X, all_soh, all_rul, all_cells = [], [], [], []

for cell_name in sorted(raw.keys()):
    cycles = sorted(raw[cell_name].keys())

    # --- Pass 1: compute capacity & collect absolute min/max for normalization ---
    caps = []
    v_all, q_all, T_all = [], [], []
    
    for cyc in cycles:
        dc = raw[cell_name][cyc].get("C1dc", {})
        v, q, T = dc.get("v"), dc.get("q"), dc.get("T")
        
        if q is not None and len(q) >= 2:
            caps.append(abs(float(q[-1]) - float(q[0])))
            v_all.extend(v)
            q_all.extend(q)
            T_all.extend(T)
        else:
            caps.append(None)

    c0 = next((c for c in caps if c is not None and c > 1e-6), None)
    if c0 is None:
        print(f"  [{cell_name}] No valid baseline capacity - skipping.")
        continue

    # Global min/max for this cell
    v_min, v_max = np.min(v_all), np.max(v_all)
    q_min, q_max = np.min(q_all), np.max(q_all)
    T_min, T_max = np.min(T_all), np.max(T_all)

    def norm_per_cell(arr, lo, hi):
        if hi - lo < 1e-8: return np.zeros_like(arr)
        return (arr - lo) / (hi - lo)

    valid_total = sum(1 for c in caps if c is not None and c > 1e-6)
    valid_idx   = 0

    for idx, cyc in enumerate(cycles):
        cap = caps[idx]
        if cap is None or cap <= 1e-6:
            continue

        dc = raw[cell_name][cyc].get("C1dc", {})
        v, q, T = dc.get("v"), dc.get("q"), dc.get("T")

        if v is None or q is None or T is None or len(v) < 2:
            valid_idx += 1
            continue

        # Build (SEQ_LEN, 3) sequence using CELL-WIDE normalization constants
        seq = np.stack([
            norm_per_cell(resample(v), v_min, v_max),
            norm_per_cell(resample(q), q_min, q_max),
            norm_per_cell(resample(T), T_min, T_max),
        ], axis=1)             # (SEQ_LEN, 3)

        soh = float(cap) / c0
        rul = (valid_total - valid_idx - 1) / max(valid_total - 1, 1)

        all_X.append(seq)
        all_soh.append(soh)
        all_rul.append(rul)
        all_cells.append(cell_name)
        valid_idx += 1

X   = np.array(all_X,   dtype=np.float32)   # (N, SEQ_LEN, 3)
Y_s = np.array(all_soh, dtype=np.float32)   # (N,)
Y_r = np.array(all_rul, dtype=np.float32)   # (N,)
cell_ids = np.array(all_cells)

print(f"  Total samples : {len(X)}")
print(f"  Cells found   : {np.unique(cell_ids)}")
print(f"  SOH  range    : [{Y_s.min():.3f}, {Y_s.max():.3f}]")
print(f"  RUL  range    : [{Y_r.min():.3f}, {Y_r.max():.3f}]\n")


# ============================================================
# STEP 3: TRAIN / TEST SPLIT (Cell-wise, no leakage)
# ============================================================
unique_cells = np.unique(cell_ids)
tr_cells, te_cells = train_test_split(unique_cells, test_size=0.2, random_state=42)

print(f"  Training on Cells: {tr_cells}")
print(f"  Testing  on Cells: {te_cells}")

train_mask = np.isin(cell_ids, tr_cells)
test_mask  = np.isin(cell_ids, te_cells)

X_tr, Ys_tr, Yr_tr = X[train_mask], Y_s[train_mask], Y_r[train_mask]
X_te, Ys_te, Yr_te = X[test_mask],  Y_s[test_mask],  Y_r[test_mask]

def make_loader(X_data, Ys_data, Yr_data, shuffle=False):
    ds = TensorDataset(
        torch.tensor(X_data),
        torch.tensor(Ys_data),
        torch.tensor(Yr_data),
    )
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = make_loader(X_tr, Ys_tr, Yr_tr, shuffle=True)
test_loader  = make_loader(X_te, Ys_te, Yr_te)


# ============================================================
# STEP 4: MODEL DEFINITIONS
# ============================================================

# --- 4a. GRU ---------------------------------------------------
class GRUModel(nn.Module):
    """
    Standard (causal) GRU.
    Suitable for both SoH and RUL estimation.
    """
    def __init__(self, input_size=3, hidden=64, layers=2, dropout=0.2):
        super().__init__()
        self.gru      = nn.GRU(input_size, hidden, layers,
                               batch_first=True, dropout=dropout)
        self.norm     = nn.LayerNorm(hidden)
        self.drop     = nn.Dropout(0.2)
        self.soh_head = nn.Linear(hidden, 1)
        self.rul_head = nn.Linear(hidden, 1)

    def forward(self, x):             # x: (B, T, 3)
        out, _ = self.gru(x)          # (B, T, hidden)
        z = out[:, -1, :]             # last timestep
        z = self.drop(self.norm(z))
        return (
            self.soh_head(z).squeeze(-1),
            self.rul_head(z).squeeze(-1),
        )


# --- 4b. BiGRU -------------------------------------------------
class BiGRUModel(nn.Module):
    """
    Bidirectional GRU — reads forward AND backward.
    Non-causal: should not be used for live RUL in deployment,
    but is included here for research comparison.
    """
    def __init__(self, input_size=3, hidden=32, layers=2, dropout=0.2):
        super().__init__()
        self.bigru    = nn.GRU(input_size, hidden, layers,
                               batch_first=True, dropout=dropout,
                               bidirectional=True)
        self.norm     = nn.LayerNorm(hidden * 2)
        self.drop     = nn.Dropout(0.2)
        self.soh_head = nn.Linear(hidden * 2, 1)
        self.rul_head = nn.Linear(hidden * 2, 1)

    def forward(self, x):
        out, _ = self.bigru(x)        # (B, T, 2*hidden)
        z = out[:, -1, :]             # last timestep (contains both directions)
        z = self.drop(self.norm(z))
        return (
            self.soh_head(z).squeeze(-1),
            self.rul_head(z).squeeze(-1),
        )


# --- 4c. WaveNet CNN -------------------------------------------
class WaveNetBlock(nn.Module):
    """
    Single dilated causal conv block with:
      - Gated activation  (tanh * sigmoid)
      - Residual connection
    """
    def __init__(self, channels, kernel_size, dilation):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.conv_f = nn.Conv1d(channels, channels, kernel_size,
                                dilation=dilation, padding=pad)
        self.conv_g = nn.Conv1d(channels, channels, kernel_size,
                                dilation=dilation, padding=pad)
        self.trim   = pad                           # samples to trim for causality
        self.res    = nn.Conv1d(channels, channels, 1)

    def forward(self, x):
        # causal trim: remove the right-side future padding
        f = torch.tanh  (self.conv_f(x)[..., :-self.trim] if self.trim > 0 else self.conv_f(x))
        g = torch.sigmoid(self.conv_g(x)[..., :-self.trim] if self.trim > 0 else self.conv_g(x))
        z = f * g                                   # gated activation
        # residual: align lengths
        x_trim = x[..., :z.shape[-1]]
        return self.res(z) + x_trim


class WaveNetCNN(nn.Module):
    """
    WaveNet-style dilated causal convolutional network.
    Dilations [1, 2, 4, 8, 16] give a receptive field of 31 timesteps.
    Global average pooling collapses the temporal axis.
    """
    def __init__(self, input_size=3, channels=64,
                 kernel_size=2, dilations=(1, 2, 4, 8, 16, 32, 64)):
        super().__init__()
        self.input_proj = nn.Conv1d(input_size, channels, 1)
        self.blocks     = nn.ModuleList([
            WaveNetBlock(channels, kernel_size, d) for d in dilations
        ])
        self.norm     = nn.LayerNorm(channels)
        self.drop     = nn.Dropout(0.2)
        self.soh_head = nn.Linear(channels, 1)
        self.rul_head = nn.Linear(channels, 1)

    def forward(self, x):
        x = x.transpose(1, 2)          # (B, 3, T) for Conv1d
        x = self.input_proj(x)         # (B, channels, T)
        for block in self.blocks:
            x = block(x)
        z = x.mean(dim=-1)             # global avg pool -> (B, channels)
        z = self.drop(self.norm(z))
        return (
            self.soh_head(z).squeeze(-1),
            self.rul_head(z).squeeze(-1),
        )


# --- 4d. ID-TCN (Novel Multi-Scale) ----------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, dilation=1):
        super().__init__()
        # Depthwise
        padding = ((kernel_size - 1) * dilation) // 2
        self.depthwise = nn.Conv1d(in_c, in_c, kernel_size,
                                   padding=padding, dilation=dilation, groups=in_c)
        # Pointwise
        self.pointwise = nn.Conv1d(in_c, out_c, 1)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))

class InceptionDSBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        mid_c = out_c // 3
        self.branch3 = DepthwiseSeparableConv(in_c, mid_c, 3)
        self.branch5 = DepthwiseSeparableConv(in_c, mid_c, 5)
        self.branch7 = DepthwiseSeparableConv(in_c, out_c - 2*mid_c, 7)
        self.se = SEBlock(out_c)
        self.res = nn.Conv1d(in_c, out_c, 1) if in_c != out_c else nn.Identity()

    def forward(self, x):
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        out = torch.cat([b3, b5, b7], dim=1)
        out = self.se(out)
        return F.gelu(out + self.res(x))

class IDTCNModel(nn.Module):
    def __init__(self, input_size=3, hidden=64):
        super().__init__()
        self.init_conv = nn.Conv1d(input_size, hidden, 1)
        self.blocks = nn.Sequential(
            InceptionDSBlock(hidden, hidden),
            InceptionDSBlock(hidden, hidden)
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(0.2)
        self.soh_head = nn.Linear(hidden, 1)
        self.rul_head = nn.Linear(hidden, 1)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.init_conv(x)
        x = self.blocks(x)
        z = x.mean(dim=-1)
        z = self.drop(self.norm(z))
        return (
            self.soh_head(z).squeeze(-1),
            self.rul_head(z).squeeze(-1),
        )


# ============================================================
# STEP 5: REPORTING HELPERS
# ============================================================
def print_proper_summary(model, name):
    print(f"\n{'='*65}")
    print(f"  MODEL ARCHITECTURE: {name}")
    print(f"{'='*65}")
    print(f"{'Layer (Type)':<30} {'Parameters':>15}")
    print("-" * 65)
    total_params = 0
    # Walk through named modules that have parameters but no children (leaf layers)
    for m_name, module in model.named_modules():
        if len(list(module.children())) == 0:
            params = sum(p.numel() for p in module.parameters())
            if params > 0:
                total_params += params
                type_name = module.__class__.__name__
                print(f"{m_name + ' ('+type_name+')':<45} {params:>15,}")
    print("-" * 65)
    print(f"{'TOTAL TRAINABLE PARAMETERS':<45} {total_params:>15,}")
    print(f"{'='*65}\n")
    return total_params

def save_model_summary(model, name, params):
    path = os.path.join(OUTPUT_DIR, f"{name.replace(' ', '_')}_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Model Summary: {name}\n")
        f.write("="*40 + "\n")
        f.write(str(model))
        f.write(f"\n\nTotal Parameters: {params:,}\n")
    print(f"  -> Saved text summary: {path}")

# ============================================================
# STEP 6: TRAINING & EVALUATION LOOP
# ============================================================
def train_and_evaluate(model, model_name):
    total_p = print_proper_summary(model, model_name)
    save_model_summary(model, model_name, total_p)

    model     = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.L1Loss()

    history = {
        "train_loss"  : [],
        "val_soh_mae" : [],
        "val_rul_mae" : [],
    }

    for epoch in range(EPOCHS):
        # ---- Train ----
        model.train()
        epoch_loss = 0.0
        for xb, ys, yr in train_loader:
            xb, ys, yr = xb.to(DEVICE), ys.to(DEVICE), yr.to(DEVICE)
            optimizer.zero_grad()
            pred_soh, pred_rul = model(xb)
            soh_loss_val = criterion(pred_soh, ys)
            rul_loss_val = criterion(pred_rul, yr)
            loss = 0.7 * soh_loss_val + 0.3 * rul_loss_val
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        avg_loss = epoch_loss / len(train_loader)

        # ---- Validate ----
        model.eval()
        soh_preds, rul_preds = [], []
        soh_trues, rul_trues = [], []
        with torch.no_grad():
            for xb, ys, yr in test_loader:
                ps, pr = model(xb.to(DEVICE))
                soh_preds.extend(ps.cpu().numpy())
                rul_preds.extend(pr.cpu().numpy())
                soh_trues.extend(ys.numpy())
                rul_trues.extend(yr.numpy())

        soh_mae = mean_absolute_error(soh_trues, soh_preds)
        rul_mae = mean_absolute_error(rul_trues, rul_preds)

        history["train_loss"].append(avg_loss)
        history["val_soh_mae"].append(soh_mae)
        history["val_rul_mae"].append(rul_mae)

        if (epoch + 1) % 10 == 0 or epoch == 0:
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch [{epoch+1:3d}/{EPOCHS}] | "
                  f"Loss: {avg_loss:.4f} | "
                  f"SOH MAE: {soh_mae:.4f} | "
                  f"RUL MAE: {rul_mae:.4f} | "
                  f"LR: {lr_now:.6f}")

    soh_t = np.array(soh_trues)
    soh_p = np.array(soh_preds)
    rul_t = np.array(rul_trues)
    rul_p = np.array(rul_preds)

    soh_r2 = r2_score(soh_t, soh_p)
    rul_r2 = r2_score(rul_t, rul_p)

    print(f"\n  Final -> SOH MAE: {soh_mae:.4f} | SOH R2: {soh_r2:.4f} | "
          f"RUL MAE: {rul_mae:.4f} | RUL R2: {rul_r2:.4f}")

    # --- Save Training History to CSV ---
    history_df = pd.DataFrame({
        "epoch": range(1, EPOCHS + 1),
        "train_loss": history["train_loss"],
        "val_soh_mae": history["val_soh_mae"],
        "val_rul_mae": history["val_rul_mae"]
    })
    hist_path = os.path.join(OUTPUT_DIR, f"{model_name.replace(' ', '_')}_history.csv")
    history_df.to_csv(hist_path, index=False)
    print(f"  -> Saved training history: {hist_path}")

    return history, soh_t, soh_p, rul_t, rul_p, soh_mae, rul_mae, soh_r2, rul_r2


# ============================================================
# STEP 6: PER-MODEL PLOT  (6 panels)
# ============================================================
PALETTE = {
    "GRU"         : "#3B82F6",   # blue
    "BiGRU"       : "#F59E0B",   # amber
    "WaveNet CNN" : "#10B981",  # emerald
    "ID-TCN"      : "#EC4899",  # pink
}

def plot_model(name, history, soh_t, soh_p, rul_t, rul_p,
               soh_mae, rul_mae, soh_r2, rul_r2):
    col  = PALETTE.get(name, "steelblue")
    safe = name.replace(" ", "_")

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor("#FFFFFF")  # Light Theme
    for ax in axes.flat:
        ax.set_facecolor("#F8FAFC")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
        ax.tick_params(colors="#475569", labelsize=9)
        ax.xaxis.label.set_color("#1E293B")
        ax.yaxis.label.set_color("#1E293B")
        ax.title.set_color("#0F172A")
        ax.grid(color="#E2E8F0", linewidth=0.5, alpha=0.8)

    fig.suptitle(f"{name} Results - Oxford Battery Dataset",
                 fontsize=15, fontweight="bold", color="#0F172A", y=1.01)

    epochs_x = range(1, EPOCHS + 1)

    # --- Panel 1: Training Loss ---
    axes[0, 0].plot(epochs_x, history["train_loss"],
                    color=col, linewidth=2, label="Train MAE Loss")
    axes[0, 0].set_title("Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("MAE Loss")
    axes[0, 0].legend(facecolor="#1E293B", labelcolor="#CBD5E1", fontsize=8)

    # --- Panel 2: SOH Val MAE ---
    axes[0, 1].plot(epochs_x, history["val_soh_mae"],
                    color="#F97316", linewidth=2, label="Val SOH MAE")
    axes[0, 1].set_title("Validation SOH MAE")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].legend(facecolor="#1E293B", labelcolor="#CBD5E1", fontsize=8)

    # --- Panel 3: RUL Val MAE ---
    axes[0, 2].plot(epochs_x, history["val_rul_mae"],
                    color="#A855F7", linewidth=2, label="Val RUL MAE")
    axes[0, 2].set_title("Validation RUL MAE")
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].set_ylabel("MAE")
    axes[0, 2].legend(facecolor="#1E293B", labelcolor="#CBD5E1", fontsize=8)

    # --- Panel 4: SOH Scatter ---
    ax = axes[1, 0]
    ax.scatter(soh_t, soh_p, alpha=0.55, s=25, color=col, edgecolors="none")
    lims = [
        min(soh_t.min(), soh_p.min()) - 0.05,
        max(soh_t.max(), soh_p.max()) + 0.05,
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, alpha=0.8)
    ax.set_title(f"SOH: True vs Predicted\nMAE={soh_mae:.4f}  R2={soh_r2:.4f}")
    ax.set_xlabel("True SOH")
    ax.set_ylabel("Predicted SOH")

    # --- Panel 5: RUL Scatter ---
    ax = axes[1, 1]
    ax.scatter(rul_t, rul_p, alpha=0.55, s=25, color="#F59E0B", edgecolors="none")
    lims = [
        min(rul_t.min(), rul_p.min()) - 0.05,
        max(rul_t.max(), rul_p.max()) + 0.05,
    ]
    ax.plot(lims, lims, "r--", linewidth=1.5, alpha=0.8)
    ax.set_title(f"RUL: True vs Predicted\nMAE={rul_mae:.4f}  R2={rul_r2:.4f}")
    ax.set_xlabel("True RUL")
    ax.set_ylabel("Predicted RUL")

    # --- Panel 6: SOH Residual Histogram ---
    ax = axes[1, 2]
    resid = soh_p - soh_t
    ax.hist(resid, bins=25, color="#6366F1", alpha=0.6, edgecolor="#475569")
    ax.axvline(0, color="#EF4444", linestyle="--", linewidth=1.8)
    ax.axvline(resid.mean(), color="#B45309", linestyle=":", linewidth=1.5,
               label=f"Mean={resid.mean():.4f}")
    ax.set_title("SOH Residual Distribution")
    ax.set_xlabel("Predicted - True")
    ax.set_ylabel("Count")
    ax.legend(facecolor="#F8FAFC", labelcolor="#1E293B", fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, f"{safe}_results.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"  -> Saved: {path}")


# ============================================================
# STEP 7: COMPARISON PLOT  (all models side-by-side)
# ============================================================
def plot_comparison(all_results):
    names  = list(all_results.keys())
    colors = [PALETTE.get(n, "steelblue") for n in names]

    metrics = ["SOH MAE", "SOH R2", "RUL MAE", "RUL R2"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.patch.set_facecolor("#FFFFFF")
    fig.suptitle("Model Comparison Summary - Oxford Dataset",
                 fontsize=14, fontweight="bold", color="#0F172A")

    for ax, metric in zip(axes, metrics):
        ax.set_facecolor("#F8F9FA")
        for spine in ax.spines.values():
            spine.set_edgecolor("#CBD5E1")
        ax.tick_params(colors="#475569", labelsize=9)
        ax.title.set_color("#1E293B")
        ax.yaxis.label.set_color("#475569")
        ax.grid(color="#E2E8F0", linewidth=0.5, alpha=0.8, axis="y")

        vals = [all_results[n][metric] for n in names]
        bars = ax.bar(names, vals, color=colors, alpha=0.75, edgecolor="#1E293B", linewidth=0.8)
        ax.set_title(metric)
        plt.setp(ax.get_xticklabels(), rotation=15, ha='right')

        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (0.005 if "MAE" in metric else 0.02),
                    f"{v:.4f}",
                    ha="center", va="bottom",
                    color="#0F172A", fontsize=8, fontweight="bold")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "comparison_all_models.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  -> Comparison plot: {path}")


# ============================================================
# STEP 8: RUN ALL FOUR MODELS
# ============================================================
models_to_run = [
    (GRUModel(),      "GRU"),
    (BiGRUModel(),    "BiGRU"),
    (WaveNetCNN(),    "WaveNet CNN"),
    (IDTCNModel(),    "ID-TCN"),
]

all_results = {}

for model, name in models_to_run:
    (hist, soh_t, soh_p,
     rul_t, rul_p,
     soh_mae, rul_mae,
     soh_r2,  rul_r2) = train_and_evaluate(model, name)

    plot_model(name, hist, soh_t, soh_p, rul_t, rul_p,
               soh_mae, rul_mae, soh_r2, rul_r2)

    all_results[name] = {
        "SOH MAE" : round(soh_mae, 6),
        "SOH R2"  : round(soh_r2,  6),
        "RUL MAE" : round(rul_mae, 6),
        "RUL R2"  : round(rul_r2,  6),
    }

plot_comparison(all_results)


# ============================================================
# STEP 9: FINAL SUMMARY TABLE
# ============================================================
print("\n" + "=" * 65)
print(f"{'Model':<15} {'SOH MAE':>10} {'SOH R2':>10} "
      f"{'RUL MAE':>10} {'RUL R2':>10}")
print("=" * 65)
for name, res in all_results.items():
    print(f"{name:<15} {res['SOH MAE']:>10.4f} {res['SOH R2']:>10.4f} "
          f"{res['RUL MAE']:>10.4f} {res['RUL R2']:>10.4f}")
print("=" * 65)
print(f"\nAll plots saved to: {os.path.abspath(OUTPUT_DIR)}")
