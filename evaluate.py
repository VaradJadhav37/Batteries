import os
import torch
import pandas as pd
import numpy as np

from sklearn.metrics import mean_squared_error
from torch.utils.data import DataLoader

from model import BatteryNet
from dataset import OxfordDataset


def evaluate_model(data_dir, metadata_csv, model_path, save_dir):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    # ---------------- DATA ----------------
    dataset = OxfordDataset(data_dir, metadata_csv)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    # ---------------- MODEL ----------------
    model = BatteryNet().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # ---------------- STORAGE ----------------
    preds_soh, preds_rul = [], []
    true_soh, true_rul = [], []
    raw_paths = []

    max_rul = dataset.max_rul  # for denormalization

    # ---------------- INFERENCE ----------------
    with torch.no_grad():
        for x, y_soh, y_rul, raw_path in loader:

            x = x.to(device)

            p_soh, p_rul = model(x)

            # move to cpu
            p_soh = p_soh.cpu().numpy()
            p_rul = p_rul.cpu().numpy()

            y_soh = y_soh.numpy()
            y_rul = y_rul.numpy()

            # -------- DENORMALIZE RUL --------
            p_rul = p_rul * max_rul
            y_rul = y_rul * max_rul

            preds_soh.extend(p_soh)
            preds_rul.extend(p_rul)

            true_soh.extend(y_soh)
            true_rul.extend(y_rul)

            raw_paths.extend(raw_path)

    # ---------------- METRICS ----------------
    rmse_soh = np.sqrt(mean_squared_error(true_soh, preds_soh))
    rmse_rul = np.sqrt(mean_squared_error(true_rul, preds_rul))

    print(f"? RMSE SOH: {rmse_soh:.4f}")
    print(f"? RMSE RUL: {rmse_rul:.4f}")

    # ---------------- SAVE RESULTS ----------------
    df = pd.DataFrame({
        "true_soh": np.array(true_soh).flatten(),
        "pred_soh": np.array(preds_soh).flatten(),
        "true_rul": np.array(true_rul).flatten(),
        "pred_rul": np.array(preds_rul).flatten(),
        "raw_path": raw_paths
    })

    results_path = os.path.join(save_dir, "results.csv")
    df.to_csv(results_path, index=False)

    print(f"? Results saved at: {results_path}")

    # ---------------- SAVE METRICS ----------------
    metrics = {
        "rmse_soh": float(rmse_soh),
        "rmse_rul": float(rmse_rul)
    }

    metrics_path = os.path.join(save_dir, "metrics.json")

    with open(metrics_path, "w") as f:
        import json
        json.dump(metrics, f, indent=4)

    print(f"? Metrics saved at: {metrics_path}")

    return results_path