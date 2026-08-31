"""Verifies finding S2-1: the random-crop test protocol distorts both metrics.

Run:  uv run python docs/audit-verification/verify_s2_1_crops.py
"""

import warnings

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

warnings.filterwarnings("ignore")

# --- a crop containing no vessel ------------------------------------------
y_true = np.zeros(128 * 128, dtype=int)   # peripheral crop, no vessel in GT
y_pred = np.zeros(128 * 128, dtype=int)   # model correctly predicts none
print("A 128x128 crop with no vessel, predicted correctly:")
print(f"  accuracy = {accuracy_score(y_true, y_pred):.3f}")
print(f"  dice(f1) = {f1_score(y_true, y_pred, average='binary'):.3f}")
print("  The same crop is a perfect score and a total failure at once.\n")

# --- how often does that happen? ------------------------------------------
# HRF is 3504x2336; AspectRatioPreservingResize(1024) gives ~1536x1024.
H, W, CROP, N = 1024, 1536, 128, 3000
yy, xx = np.ogrid[:H, :W]
fov = ((yy - H / 2) ** 2 / (H / 2) ** 2 + (xx - W / 2) ** 2 / ((W / 2) * 0.95) ** 2) <= 1

rng = np.random.default_rng(0)
ii = rng.integers(0, H - CROP, N)
jj = rng.integers(0, W - CROP, N)
outside = sum(not fov[i : i + CROP, j : j + CROP].any() for i, j in zip(ii, jj, strict=True))
partial = sum(not fov[i : i + CROP, j : j + CROP].all() for i, j in zip(ii, jj, strict=True))

print(f"{outside / N:6.1%} of random crops fall entirely outside the field of view")
print(f"{partial / N:6.1%} are at least partly outside it")
print("...before counting in-FOV crops that simply contain no vessel.")
