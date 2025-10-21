import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
import sys
import os

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")

test_file = f"{CURRENT_DIR}/../datasets/train.parquet"
df = pd.read_parquet(test_file).sort_values(["seq_ix","step_in_seq"])
feats = [str(i) for i in range(32)]

# ----- simple 80/20 group split -----
seqs = df['seq_ix'].unique()
rng = np.random.default_rng(42); rng.shuffle(seqs)
cut = int(0.8*len(seqs))
train_df = df[df.seq_ix.isin(seqs[:cut])].copy()
val_df   = df[df.seq_ix.isin(seqs[cut:])].copy()

# ----- standardize on TRAIN only -----
mu = train_df[feats].mean().values
sd = train_df[feats].std(ddof=0).replace(0,1.0).values
for i,f in enumerate(feats):
    train_df[f] = (train_df[f]-mu[i])/sd[i]
    val_df[f]   = (val_df[f]-mu[i])/sd[i]

# ----- build windows without leakage (example) -----
WIN = 256
def make_windows(df):
    X, Y = [], []
    for _, g in df.groupby("seq_ix"):
        g = g.sort_values("step_in_seq").reset_index(drop=True)
        G = g[feats].to_numpy(np.float32)
        steps = g["step_in_seq"].to_numpy(int)
        for s in range(0, len(G)-WIN-1):
            x = G[s:s+WIN]         # history up to t
            y = G[s+1:s+WIN+1]     # next-step targets t+1
            # mask positions where target step < 100
            tgt_steps = steps[s+1:s+WIN+1]
            if (tgt_steps >= 100).any():     # keep; mask in loss later if using torch
                X.append(x); Y.append(y)
    return np.stack(X), np.stack(Y)

Xtr, Ytr = make_windows(train_df)
Xva, Yva = make_windows(val_df)
