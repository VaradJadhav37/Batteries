import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error


def generate_plots(results_csv, save_dir):

    df = pd.read_csv(results_csv)

    # ---------------- EXTRACT ----------------
    true_soh = df["true_soh"]
    pred_soh = df["pred_soh"]

    true_rul = df["true_rul"]
    pred_rul = df["pred_rul"]

    # ---------------- RMSE ----------------
    rmse_soh = np.sqrt(mean_squared_error(true_soh, pred_soh))
    rmse_rul = np.sqrt(mean_squared_error(true_rul, pred_rul))

    # ================= SOH CURVE =================
    plt.figure()
    plt.plot(true_soh, label="True SOH")
    plt.plot(pred_soh, label="Predicted SOH")
    plt.legend()
    plt.xlabel("Samples")
    plt.ylabel("SOH")
    plt.title("SOH Prediction vs Ground Truth")
    plt.savefig(os.path.join(save_dir, "soh_curve.png"))
    plt.close()

    # ================= RUL CURVE =================
    plt.figure()
    plt.plot(true_rul, label="True RUL")
    plt.plot(pred_rul, label="Predicted RUL")
    plt.legend()
    plt.xlabel("Samples")
    plt.ylabel("RUL")
    plt.title("RUL Prediction vs Ground Truth")
    plt.savefig(os.path.join(save_dir, "rul_curve.png"))
    plt.close()

    # ================= SOH SCATTER =================
    plt.figure()
    plt.scatter(true_soh, pred_soh)
    plt.xlabel("True SOH")
    plt.ylabel("Predicted SOH")
    plt.title("Actual vs Predicted SOH")
    plt.savefig(os.path.join(save_dir, "soh_scatter.png"))
    plt.close()

    # ================= RUL SCATTER =================
    plt.figure()
    plt.scatter(true_rul, pred_rul)
    plt.xlabel("True RUL")
    plt.ylabel("Predicted RUL")
    plt.title("Actual vs Predicted RUL")
    plt.savefig(os.path.join(save_dir, "rul_scatter.png"))
    plt.close()

    # ================= RMSE BAR PLOT =================
    plt.figure()
    plt.bar(["SOH", "RUL"], [rmse_soh, rmse_rul])
    plt.ylabel("RMSE")
    plt.title("RMSE Comparison")
    plt.savefig(os.path.join(save_dir, "rmse_bar.png"))
    plt.close()

    # ================= RMSE TEXT PLOT =================
    plt.figure()
    plt.text(0.1, 0.6, f"SOH RMSE: {rmse_soh:.4f}", fontsize=12)
    plt.text(0.1, 0.4, f"RUL RMSE: {rmse_rul:.4f}", fontsize=12)
    plt.axis("off")
    plt.title("RMSE Summary")
    plt.savefig(os.path.join(save_dir, "rmse_text.png"))
    plt.close()

    print(f"? Plots saved in: {save_dir}")