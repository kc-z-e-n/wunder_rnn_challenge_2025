# train_gru.py (local only)
import torch, torch.nn as nn, torch.optim as optim
import pandas as pd, numpy as np
import sys
import os
import random
import torch
import torch.nn as nn
import torch.optim as optim

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")
# train_gru_masked.py
# - Sequence-aware 80/20 split by seq_ix
# - Standardize on TRAIN only, apply to VAL
# - Sliding-window TBPTT Dataset with STRIDE to control memory
# - Mask warm-up targets (<100) inside each window in the loss
# - Deterministic training setup
# - Exports NumPy weights for NumPy-only inference in solution.py


# --------------------------- Config --------------------------- #
SEED        = 42
N_FEATURES  = 32
WIN         = 256       # TBPTT window length
STRIDE      = 4         # slide windows every STRIDE steps to limit dataset size
H           = 128       # GRU hidden size
LAYERS      = 1         # GRU layers
LR          = 1e-3
WD          = 1e-4
BATCH       = 64
EPOCHS      = 20
TRAIN_PATH  = f"{CURRENT_DIR}/../datasets/train.parquet"
EXPORT_NPZ  = "gru_weights.npz"
# -------------------------------------------------------------- #

# -------------------- Determinism / Reproducibility -------------------- #
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
# ---------------------------------------------------------------------- #

# --------------------------- Data Loading --------------------------- #
df = pd.read_parquet(TRAIN_PATH).sort_values(["seq_ix", "step_in_seq"])
feats = [str(i) for i in range(N_FEATURES)]

# 80/20 split by sequence (no leakage)
seqs = df["seq_ix"].unique()
rng = np.random.default_rng(SEED)
rng.shuffle(seqs)
cut = int(0.8 * len(seqs))
train_df = df[df.seq_ix.isin(seqs[:cut])].copy()
val_df   = df[df.seq_ix.isin(seqs[cut:])].copy()

# Standardize on TRAIN only; apply to VAL
mu = train_df[feats].mean().values.astype(np.float32)
sd = train_df[feats].std(ddof=0).replace(0, 1.0).values.astype(np.float32)
# safety
sd[sd == 0] = 1.0

for i, f in enumerate(feats):
    train_df[f] = (train_df[f].values.astype(np.float32) - mu[i]) / sd[i]
    val_df[f]   = (val_df[f].values.astype(np.float32)   - mu[i]) / sd[i]

# ------------------------- Window Dataset ------------------------- #
class WindowDataset(torch.utils.data.Dataset):
    """
    Generates sliding windows (WIN) with stride STRIDE, returning:
      x:    (WIN, N_FEATURES)  history up to time t
      y:    (WIN, N_FEATURES)  next-step targets for each position (t+1)
      mask: (WIN,)             1 iff target step >= 100, else 0 (exclude from loss)
    This avoids materializing all windows at once (fix 2), and provides a mask (fix 1B).
    """
    def __init__(self, df, feats, win=256, stride=8):
        self.feats = feats
        self.win = int(win)
        self.stride = int(stride)
        # Pre-store per-sequence arrays to keep __getitem__ fast
        self.groups = []  # list of tuples (G, steps)
        self.index = []   # flat index -> (group_id, start_idx)

        for _, g in df.groupby("seq_ix"):
            g = g.sort_values("step_in_seq").reset_index(drop=True)
            G = g[self.feats].to_numpy(np.float32)
            steps = g["step_in_seq"].to_numpy(np.int32)

            end = len(G) - self.win - 1
            if end < 0:
                continue

            # We allow windows from the start, but use masks to ignore warm-up targets
            gi = len(self.groups)
            self.groups.append((G, steps))
            for s in range(0, end + 1, self.stride):
                self.index.append((gi, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        gi, s = self.index[i]
        G, steps = self.groups[gi]
        x = G[s:s+self.win]              # (WIN, N)
        y = G[s+1:s+self.win+1]          # (WIN, N)
        tgt_steps = steps[s+1:s+self.win+1]  # (WIN,)
        mask = (tgt_steps >= 100).astype(np.float32)  # (WIN,)
        return x, y, mask

# Datasets
train_ds = WindowDataset(train_df, feats, win=WIN, stride=STRIDE)
val_ds   = WindowDataset(val_df,   feats, win=WIN, stride=STRIDE)

# DataLoaders (num_workers=0 for determinism)
train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=0, drop_last=False)
val_dl   = torch.utils.data.DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=0, drop_last=False)

# ----------------------------- Model ----------------------------- #
class GRUReg(nn.Module):
    def __init__(self, n_in=N_FEATURES, h=H, layers=LAYERS):
        super().__init__()
        self.gru = nn.GRU(n_in, h, num_layers=layers, batch_first=True)
        self.head = nn.Linear(h, n_in)
    def forward(self, x):
        # x: (B, WIN, N)
        y, _ = self.gru(x)          # (B, WIN, H)
        out = self.head(y)          # (B, WIN, N)
        return out

device = "cuda" if torch.cuda.is_available() else "cpu"
model = GRUReg().to(device)
opt = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

# ------------------------- Masked MSE Loss ------------------------ #
def masked_mse(pred, target, mask):
    """
    pred:   (B, WIN, N)
    target: (B, WIN, N)
    mask:   (B, WIN)  -> broadcast across features
    Only positions with mask==1 contribute to loss.
    """
    err2 = (pred - target) ** 2
    weighted = err2 * mask.unsqueeze(-1)  # (B, WIN, N)
    denom = (mask.sum() * target.shape[-1]).clamp_min(1.0)
    return weighted.sum() / denom

# ------------------------- Train / Validate ----------------------- #
def run_epoch(loader, train=True):
    model.train(train)
    total_loss = 0.0
    total_count = 0
    for xb, yb, mb in loader:
        xb = xb.to(device)  # (B, WIN, N)
        yb = yb.to(device)
        mb = mb.to(device)  # (B, WIN)
        pred = model(xb)
        loss = masked_mse(pred, yb, mb)

        if train:
            opt.zero_grad()
            loss.backward()
            opt.step()

        # accumulate
        bs = xb.size(0)
        total_loss += loss.item() * bs
        total_count += bs

    return total_loss / max(1, total_count)

print(f"Train windows: {len(train_ds):,} | Val windows: {len(val_ds):,}")
for ep in range(1, EPOCHS + 1):
    tr = run_epoch(train_dl, train=True)
    va = run_epoch(val_dl,   train=False)
    print(f"epoch {ep:02d}  train_loss {tr:.6f}  val_loss {va:.6f}")

# ------------------------ Export to NumPy ------------------------- #
def export_gru_np(model, mu, sd, path=EXPORT_NPZ):
    """
    Exports a single-layer GRU + linear head to NumPy arrays for NumPy-only inference.
    Gate order in PyTorch GRU is [r, z, n] concatenated along dim=0.
    """
    g = model.gru
    np.savez(path,
        W_ih=g.weight_ih_l0.detach().cpu().numpy(),
        W_hh=g.weight_hh_l0.detach().cpu().numpy(),
        b_ih=g.bias_ih_l0.detach().cpu().numpy(),
        b_hh=g.bias_hh_l0.detach().cpu().numpy(),
        head_W=model.head.weight.detach().cpu().numpy(),
        head_b=model.head.bias.detach().cpu().numpy(),
        mu=mu, sd=sd, N=N_FEATURES, H=H
    )

export_gru_np(model, mu, sd, EXPORT_NPZ)
print(f"Saved weights to {EXPORT_NPZ}")
