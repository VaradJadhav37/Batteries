import os
import sys
import traceback

from train import train_model
from evaluate import evaluate_model
from plots import generate_plots
from optimization import run_optimization


# ===================== PATH CONFIG =====================
DATA_DIR = os.path.join(os.path.dirname(__file__), "Batteries")
METADATA_PATH = os.path.join(DATA_DIR, "master_metadata.csv")

OUTPUT_DIR = "outputs"

MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
PLOTS_DIR = os.path.join(OUTPUT_DIR, "plots")
OPT_DIR = os.path.join(OUTPUT_DIR, "optimization")


# ===================== SETUP =====================
def setup_dirs():
    for d in [MODEL_DIR, RESULTS_DIR, PLOTS_DIR, OPT_DIR]:
        os.makedirs(d, exist_ok=True)


def check_paths():
    if not os.path.exists(DATA_DIR):
        raise FileNotFoundError(f"DATA_DIR not found: {DATA_DIR}")

    if not os.path.exists(METADATA_PATH):
        raise FileNotFoundError(f"Metadata CSV not found: {METADATA_PATH}")


# ===================== MAIN PIPELINE =====================
def main():

    print("?? STARTING FULL BATTERY PIPELINE\n")

    try:
        # Setup
        setup_dirs()
        check_paths()

        # -------- TRAIN --------
        print("?? [1/4] Training Model...")
        model_path = train_model(DATA_DIR, METADATA_PATH, MODEL_DIR)
        print(f"? Model saved at: {model_path}\n")

        # -------- EVALUATE --------
        print("?? [2/4] Evaluating Model...")
        results_csv = evaluate_model(DATA_DIR, METADATA_PATH, model_path, RESULTS_DIR)
        print(f"? Results saved at: {results_csv}\n")

        # -------- PLOTS --------
        print("?? [3/4] Generating Plots...")
        generate_plots(results_csv, PLOTS_DIR)
        print(f"? Plots saved in: {PLOTS_DIR}\n")

        # -------- OPTIMIZATION --------
        print("?? [4/4] Running Optimization Analysis...")
        run_optimization(DATA_DIR, METADATA_PATH, OPT_DIR)
        print(f"? Optimization results saved in: {OPT_DIR}\n")

        print("?? PIPELINE COMPLETED SUCCESSFULLY")

    except Exception as e:
        print("\n? PIPELINE FAILED")
        traceback.print_exc()
        sys.exit(1)


# ===================== ENTRY =====================
if __name__ == "__main__":
    main()