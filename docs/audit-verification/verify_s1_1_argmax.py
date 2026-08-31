"""Verifies finding S1-1: reported precision/recall measure class balance only.

Run:  uv run python docs/audit-verification/verify_s1_1_argmax.py
"""

import warnings

import numpy as np
from sklearn.metrics import precision_score, recall_score

warnings.filterwarnings("ignore")

# --- the bug itself -------------------------------------------------------
# tools.py:146  ->  preds_flat = binarize_tensor(preds.argmax(1)).view(-1)
# The model emits (B, 1, H, W); argmax over the length-1 axis is always 0.
preds = np.random.default_rng(0).random((4, 1, 64, 64))
assert np.unique(preds.argmax(1)).tolist() == [0], "argmax should collapse to zero"
print("argmax(1) on a (B, 1, H, W) tensor ->", np.unique(preds.argmax(1)).tolist())
print("i.e. an all-zero prediction, independent of the model.\n")

# --- what that implies for the reported numbers ---------------------------
print(f"{'vessel fraction':>16} | {'precision':>9} | {'recall':>7}")
print("-" * 40)
rng = np.random.default_rng(0)
n = 200_000
for frac in (0.06, 0.08, 0.10, 0.12, 0.15):
    y_true = (rng.random(n) < frac).astype(int)
    y_pred = np.zeros(n, dtype=int)
    p = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    r = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    print(f"{frac:>15.0%} | {p:>9.3f} | {r:>7.3f}")

print("""
Thesis, across four models whose Dice spans 0.707-0.819:
  precision 0.827 - 0.849      recall 0.902 - 0.921
Both bands match the ~8-9% vessel-fraction row, which is HRF's density.
Dice moves 11 points; precision moves 2 and recall 1.
""")
