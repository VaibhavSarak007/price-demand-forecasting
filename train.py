"""
Trains all regression models on both datasets and saves the best ones.

Run:  python train.py              (always retrain)
      python train.py --if-needed  (train only if no saved models)
(The Streamlit app also trains automatically if no saved models are found.)
"""
import time

import sys

from SubFunction.RegressionModels import models_ready, train_all

if __name__ == "__main__":
    if "--if-needed" in sys.argv and models_ready():
        print("Trained models already exist - skipping training.")
        sys.exit(0)
    t0 = time.time()
    print("Training Price Estimation and Demand Forecasting models...\n")
    summary = train_all()
    print("\n================ SUMMARY ================")
    for key, val in summary.items():
        m = val["metrics"][val["best_model"]]
        print(f"{key:<18} best = {val['best_model']:<18} R2 = {m['R2']:.4f}  "
              f"MAPE = {m['MAPE (%)']:.2f}%")
    print(f"\nDone in {time.time() - t0:.1f}s. Models saved in 'saved_models' folder.")
