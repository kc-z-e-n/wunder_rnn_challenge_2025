import os
import sys
import numpy as np
import pandas as pd

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(f"{CURRENT_DIR}/..")
from utils import DataPoint, ScorerStepByStep

'''
test_file = f"{CURRENT_DIR}/../datasets/train.parquet"
df = pd.read_parquet(test_file)
print(df.shape)
print(df.columns.tolist())
print(df.head())
print(df['seq_ix'].nunique())
print(df['step_in_seq'].max())
'''

class NumpyGRUCell:
    """
    Single-layer GRU cell implemented in NumPy.
    PyTorch gate order for GRU weights is [r, z, n] concatenated along dim=0.
    """
    def __init__(self, W_ih, W_hh, b_ih, b_hh, hidden_size):
        self.H = int(hidden_size)

        # Split matrices/biases by gates
        self.W_ir, self.W_iz, self.W_in = np.split(W_ih, 3, axis=0)
        self.W_hr, self.W_hz, self.W_hn = np.split(W_hh, 3, axis=0)
        self.b_ir, self.b_iz, self.b_in = np.split(b_ih, 3)
        self.b_hr, self.b_hz, self.b_hn = np.split(b_hh, 3)

        # Ensure float32 for speed & consistency
        for name in (
            "W_ir", "W_iz", "W_in", "W_hr", "W_hz", "W_hn",
            "b_ir", "b_iz", "b_in", "b_hr", "b_hz", "b_hn"
        ):
            setattr(self, name, getattr(self, name).astype(np.float32, copy=False))

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-x, dtype=np.float32))

    def step(self, x: np.ndarray, h: np.ndarray) -> np.ndarray:
        """
        x: (N,) float32, current input
        h: (H,) float32, previous hidden state
        returns: (H,) float32, new hidden state
        """
        # r gate
        r = self._sigmoid(self.W_ir @ x + self.b_ir + self.W_hr @ h + self.b_hr)
        # z gate
        z = self._sigmoid(self.W_iz @ x + self.b_iz + self.W_hz @ h + self.b_hz)
        # n (new) gate
        n = np.tanh(self.W_in @ x + self.b_in + (self.W_hn @ (r * h) + self.b_hn), dtype=np.float32)

        h_new = (1.0 - z) * n + z * h
        return h_new.astype(np.float32, copy=False)

class PredictionModel:
    """
      model = PredictionModel()
      y = model.predict(data_point)  # returns None or np.ndarray of shape (N,)
    """
    def __init__(self, weights_path: str | None = None):
        if weights_path is None:
            here = os.path.dirname(os.path.abspath(__file__))
            weights_path = os.path.join(here, "gru_weights.npz")

        blob = np.load(weights_path, allow_pickle=False)

        # core dims
        self.N = int(blob["N"])
        self.H = int(blob["H"])

        # normalization stats
        self.mu = blob["mu"].astype(np.float32)
        self.sd = blob["sd"].astype(np.float32)
        self.sd[self.sd == 0] = 1.0  # safety

        # GRU params (single layer)
        W_ih = blob["W_ih"].astype(np.float32)  # (3H, N)
        W_hh = blob["W_hh"].astype(np.float32)  # (3H, H)
        b_ih = blob["b_ih"].astype(np.float32)  # (3H,)
        b_hh = blob["b_hh"].astype(np.float32)  # (3H,)

        # Head params
        self.head_W = blob["head_W"].astype(np.float32)  # (N, H)
        self.head_b = blob["head_b"].astype(np.float32)  # (N,)

        # Build GRU cell
        self.cell = NumpyGRUCell(W_ih=W_ih, W_hh=W_hh, b_ih=b_ih, b_hh=b_hh, hidden_size=self.H)

        # Stateful members
        self._cur_seq = None
        self._h = np.zeros(self.H, dtype=np.float32)

    def _reset_state(self):
        self._h.fill(0.0)

    def predict(self, data_point) -> np.ndarray | None:
        """
        data_point has attributes:
          - seq_ix: int
          - step_in_seq: int
          - need_prediction: bool (or 0/1)
          - state: np.ndarray of shape (N,)
        """
        seq_ix = int(data_point.seq_ix)

        # Reset hidden state on new sequence
        if (self._cur_seq is None) or (seq_ix != self._cur_seq):
            self._cur_seq = seq_ix
            self._reset_state()

        x = np.asarray(data_point.state, dtype=np.float32)
        # Normalize input
        x_norm = (x - self.mu) / self.sd

        # Update hidden state with current observation
        self._h = self.cell.step(x_norm, self._h)

        # Return prediction only when requested
        need_pred = bool(data_point.need_prediction)
        if not need_pred:
            return None

        # Predict next-step (normalized), then denormalize to original scale
        y_norm = self.head_W @ self._h + self.head_b            # (N,)
        y = y_norm * self.sd + self.mu                           # (N,)
        return y.astype(np.float32, copy=False)
