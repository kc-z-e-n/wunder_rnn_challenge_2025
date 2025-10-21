import argparse
import numpy as np
import pandas as pd
from types import SimpleNamespace
import os
import sys

# Import the submission model (must be in the same folder or on PYTHONPATH)
from draft1 import PredictionModel

def r2_score_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, float]:
    """
    y_true, y_pred: (M, N) float arrays
    returns (per_feature_r2: (N,), mean_r2: float)
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    y_mean = y_true.mean(axis=0, keepdims=True)
    sse = ((y_true - y_pred) ** 2).sum(axis=0)
    sst = ((y_true - y_mean) ** 2).sum(axis=0)

    per_feat = np.full(y_true.shape[1], -np.inf, dtype=np.float64)
    mask = sst > 0
    per_feat[mask] = 1.0 - (sse[mask] / sst[mask])
    return per_feat, float(np.mean(per_feat[mask])) if mask.any() else float("-inf")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_PATH  = f"{CURRENT_DIR}/../datasets/train.parquet"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=TRAIN_PATH, help="Path to parquet with columns seq_ix, step_in_seq, need_prediction, and 32 feature cols '0'..'31'")
    ap.add_argument("--weights", default=None, help="Optional path to gru_weights.npz (defaults to ./gru_weights.npz next to solution.py)")
    args = ap.parse_args()

    # Load data and sort by (seq_ix, step_in_seq)
    df = pd.read_parquet(args.data).sort_values(["seq_ix", "step_in_seq"])
    feats = [str(i) for i in range(32)]

    # Build model
    model = PredictionModel(weights_path=args.weights)

    preds = []
    trues = []

    # DataPoint stand-in (same attribute names/types expected by solution.PredictionModel)
    DataPoint = SimpleNamespace

    # Iterate by sequence, in order
    for seq_ix, g in df.groupby("seq_ix"):
        g = g.sort_values("step_in_seq").reset_index(drop=True)
        if len(g) < 2:
            continue  # cannot form a next-step target

        for i in range(len(g) - 1):  # last row has no next-step target
            row = g.iloc[i]
            dp = DataPoint(
                seq_ix=int(row.seq_ix),
                step_in_seq=int(row.step_in_seq),
                need_prediction=bool(row.need_prediction),
                state=row[feats].to_numpy(dtype=np.float32),
            )
            yhat = model.predict(dp)

            if dp.need_prediction:
                # Target is the very next step in the SAME sequence
                ytrue = g.loc[i + 1, feats].to_numpy(dtype=np.float32)
                preds.append(yhat.astype(np.float32))
                trues.append(ytrue)

    if len(preds) == 0:
        print("No predictions collected (no rows with need_prediction==1).")
        return

    y_true = np.stack(trues)
    y_pred = np.stack(preds)
    per_feat, mean_r2 = r2_score_matrix(y_true, y_pred)

    np.set_printoptions(precision=4, suppress=True)
    print(f"Samples evaluated: {len(y_true):,}")
    print(f"Mean R^2: {mean_r2:.6f}")
    print(f"Per-feature R^2 (N=32):\n{per_feat}")

if __name__ == "__main__":
    main()