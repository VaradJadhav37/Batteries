"""
run_idtcn.py
============
Extracts data, trains ID-TCN, and neatly saves models,
plots (with white bg), summaries, and metrics to `final_outputs/`
"""

import sys, io, os, pickle
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
from oxford_extractor import extract_oxford_dataset
from sklearn.ensemble import RandomForestRegressor
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

MAT_FILE   = "Oxford_Battery_Degradation_Dataset_1.mat"
SEQ_LEN    = 200
EPOCHS     = 60
BATCH_SIZE = 16
LR         = 1e-3
BASE_OUTPUT_DIR = "final_outputs"
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def create_dirs(pipeline_name):
    out_dir = os.path.join(BASE_OUTPUT_DIR, pipeline_name)
    dirs = {
        "models": os.path.join(out_dir, "models"),
        "plots": os.path.join(out_dir, "plots"),
        "summaries": os.path.join(out_dir, "summaries"),
        "metrics": os.path.join(out_dir, "metrics")
    }
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs

# ============================================================
# PREPROCESSING HELPERS
# ============================================================
def resample(arr, length=SEQ_LEN):
    if len(arr) < 2:
        return np.zeros(length, dtype=np.float32)
    x_old = np.linspace(0, 1, len(arr))
    x_new = np.linspace(0, 1, length)
    return interp1d(x_old, arr, kind="linear", fill_value="extrapolate")(x_new).astype(np.float32)

print("Extracting Raw Data...")
raw = extract_oxford_dataset(MAT_FILE)

print("Building sequences...")
all_X, all_soh, all_rul, all_cells, all_phys = [], [], [], [], []

for cell_name in sorted(raw.keys()):
    cycles = sorted(raw[cell_name].keys())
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
    if c0 is None: continue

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
        if cap is None or cap <= 1e-6: continue

        dc = raw[cell_name][cyc].get("C1dc", {})
        v, q, T = dc.get("v"), dc.get("q"), dc.get("T")

        if v is None or q is None or T is None or len(v) < 2:
            valid_idx += 1
            continue

        seq = np.stack([
            norm_per_cell(resample(v), v_min, v_max),
            norm_per_cell(resample(q), q_min, q_max),
            norm_per_cell(resample(T), T_min, T_max),
        ], axis=1)

        soh = float(cap) / c0
        rul = (valid_total - valid_idx - 1) / max(valid_total - 1, 1)

        mean_v = float(np.nanmean(v))
        t_arr = np.array(T, dtype=np.float64)
        q_arr = np.array(q, dtype=np.float64)
        t_range = t_arr[-1] - t_arr[0] if len(t_arr) > 1 else 0.0
        if t_range > 1e-8:
            mean_i = float(np.nanmean(np.gradient(q_arr, t_arr)))
        else:
            mean_i = float(np.nanmean(np.gradient(q_arr)))  # index-based
        dod = float(np.max(q) - np.min(q))

        if not (np.isfinite(mean_v) and np.isfinite(mean_i) and np.isfinite(dod)):
            valid_idx += 1
            continue

        all_X.append(seq)
        all_soh.append(soh)
        all_rul.append(rul)
        all_cells.append(cell_name)
        all_phys.append([mean_v, mean_i, dod])
        valid_idx += 1

X   = np.array(all_X,   dtype=np.float32)
Y_s = np.array(all_soh, dtype=np.float32)
Y_r = np.array(all_rul, dtype=np.float32)
PHYS = np.array(all_phys, dtype=np.float32)
cell_ids = np.array(all_cells)

unique_cells = np.unique(cell_ids)
tr_cells, te_cells = train_test_split(unique_cells, test_size=0.2, random_state=42)

train_mask = np.isin(cell_ids, tr_cells)
test_mask  = np.isin(cell_ids, te_cells)

X_tr, Ys_tr, Yr_tr = X[train_mask], Y_s[train_mask], Y_r[train_mask]
X_te, Ys_te, Yr_te = X[test_mask],  Y_s[test_mask],  Y_r[test_mask]
PHYS_te = PHYS[test_mask]

def make_loader(X_data, Ys_data, Yr_data, shuffle=False):
    return DataLoader(TensorDataset(torch.tensor(X_data), torch.tensor(Ys_data), torch.tensor(Yr_data)), batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = make_loader(X_tr, Ys_tr, Yr_tr, shuffle=True)
test_loader  = make_loader(X_te, Ys_te, Yr_te)


# ============================================================
# ID-TCN MODEL ARCHITECTURE
# ============================================================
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
        padding = ((kernel_size - 1) * dilation) // 2
        self.depthwise = nn.Conv1d(in_c, in_c, kernel_size, padding=padding, dilation=dilation, groups=in_c)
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
        self.blocks = nn.Sequential(InceptionDSBlock(hidden, hidden), InceptionDSBlock(hidden, hidden))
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
        return self.soh_head(z).squeeze(-1), self.rul_head(z).squeeze(-1)


# ============================================================
# PIPELINE LOGIC
# ============================================================
def save_model_summary(model, params, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"Model Summary\n{'='*40}\n")
        f.write(str(model))
        f.write(f"\n\nTotal Parameters: {params:,}\n")

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_idtcn():
    name = "ID_TCN"
    dirs = create_dirs(name)
    
    model = IDTCNModel()
    total_p = count_params(model)
    save_model_summary(model, total_p, os.path.join(dirs["summaries"], "model_summary.txt"))

    model = model.to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.L1Loss()
    
    history_loss, history_soh_val, history_rul_val = [], [], []

    print(f"\nTraining {name}...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0.0
        for xb, ys, yr in train_loader:
            xb, ys, yr = xb.to(DEVICE), ys.to(DEVICE), yr.to(DEVICE)
            optimizer.zero_grad()
            pred_soh, pred_rul = model(xb)
            loss = 0.7 * criterion(pred_soh, ys) + 0.3 * criterion(pred_rul, yr)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        model.eval()
        soh_preds, rul_preds, soh_trues, rul_trues = [], [], [], []
        with torch.no_grad():
            for xb, ys, yr in test_loader:
                ps, pr = model(xb.to(DEVICE))
                soh_preds.extend(ps.cpu().numpy())
                rul_preds.extend(pr.cpu().numpy())
                soh_trues.extend(ys.numpy())
                rul_trues.extend(yr.numpy())

        soh_mae = mean_absolute_error(soh_trues, soh_preds)
        rul_mae = mean_absolute_error(rul_trues, rul_preds)

        history_loss.append(epoch_loss / len(train_loader))
        history_soh_val.append(soh_mae)
        history_rul_val.append(rul_mae)

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch [{epoch+1:2d}/{EPOCHS}] | SOH MAE: {soh_mae:.4f} | RUL MAE: {rul_mae:.4f}")

    # 1. Save Model
    torch.save(model.state_dict(), os.path.join(dirs["models"], "model.pth"))
    
    # 2. Save Scalar Pickle & History
    soh_r2 = r2_score(soh_trues, soh_preds)
    rul_r2 = r2_score(rul_trues, rul_preds)
    metrics_dict = {
        "soh_mae": soh_mae, "rul_mae": rul_mae,
        "soh_r2": soh_r2, "rul_r2": rul_r2,
        "history_loss": history_loss,
        "history_soh_val": history_soh_val,
        "history_rul_val": history_rul_val
    }
    with open(os.path.join(dirs["metrics"], "metrics.pkl"), "wb") as f:
        pickle.dump(metrics_dict, f)
        
    df = pd.DataFrame({"true_soh": soh_trues, "pred_soh": soh_preds, "true_rul": rul_trues, "pred_rul": rul_preds})
    df.to_csv(os.path.join(dirs["metrics"], "predictions.csv"), index=False)

    # 3. Save White Background Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), facecolor='white')
    for ax in axes: ax.set_facecolor('white')

    axes[0].plot(history_loss, label='Train Loss (MAE)')
    axes[0].plot(history_soh_val, label='Val SOH MAE')
    axes[0].plot(history_rul_val, label='Val RUL MAE')
    axes[0].set_title(f"{name} Training Curves")
    axes[0].legend()

    axes[1].scatter(soh_trues, soh_preds, alpha=0.5)
    axes[1].plot([0, 1], [0, 1], 'r--')
    axes[1].set_title(f"SOH: True vs Pred (R2={soh_r2:.3f})")

    axes[2].scatter(rul_trues, rul_preds, alpha=0.5, color='orange')
    axes[2].plot([0, 1], [0, 1], 'r--')
    axes[2].set_title(f"RUL: True vs Pred (R2={rul_r2:.3f})")

    plt.tight_layout()
    plt.savefig(os.path.join(dirs["plots"], "performance_summary.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close()

    print("\n--- Running Bayesian Optimization on Test Predictions ---")
    
    valid_idx = ~np.isnan(PHYS_te).any(axis=1) & ~np.isinf(PHYS_te).any(axis=1)
    PHYS_te_clean = PHYS_te[valid_idx]
    rul_preds_clean = np.array(rul_preds)[valid_idx]

    surrogate = RandomForestRegressor(n_estimators=50, random_state=42)
    surrogate.fit(PHYS_te_clean, rul_preds_clean)
    
    v_min, v_max = np.min(PHYS_te_clean[:, 0]), np.max(PHYS_te_clean[:, 0])
    i_min, i_max = np.min(PHYS_te_clean[:, 1]), np.max(PHYS_te_clean[:, 1])
    d_min, d_max = np.min(PHYS_te_clean[:, 2]), np.max(PHYS_te_clean[:, 2])
    
    space = [
        Real(v_min, v_max, name='voltage'),
        Real(i_min, i_max, name='current'),
        Real(d_min, d_max, name='dod')
    ]
    
    @use_named_args(space)
    def objective(voltage, current, dod):
        return -surrogate.predict([[voltage, current, dod]])[0]
        
    res = gp_minimize(objective, space, n_calls=30, random_state=42)
    
    best_v, best_c, best_dod = res.x
    best_rul = -res.fun
    
    opt_text = (
        f"BAYESIAN OPTIMIZATION RESULT\n"
        f"==============================\n"
        f"Safe / Optimal Voltage:  {best_v:.4f} V\n"
        f"Safe / Optimal Current:  {best_c:.4f} A\n"
        f"Safe / Optimal DoD:      {best_dod:.4f}\n"
        f"Predicted Max RUL:       {best_rul:.4f} (normalized)\n"
    )
    print("\n" + opt_text)
    
    with open(os.path.join(dirs["metrics"], "optimal_charging_parameters.txt"), "w") as f:
        f.write(opt_text)

    print(f"[DONE] Saved ID-TCN outputs to: {os.path.abspath(dirs['models'])} and associated folders.")

if __name__ == "__main__":
    train_idtcn()
