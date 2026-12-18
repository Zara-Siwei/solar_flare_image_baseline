# -*- coding: utf-8 -*-
"""Inspect the three CEA image inputs and magnetic membership of one region-day.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

FEATURES = Path("examples/demo_result/features")
PATCH_ID = "20240225_13590"
OUTPUT = Path("examples/cea_sequence.png")
# ================================================

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

table = pd.read_csv(FEATURES / "region_features.csv")
row = table.loc[table["patch_id"].eq(PATCH_ID)].iloc[0]
data = np.load(FEATURES / "g2_images.npy", mmap_mode="r")
sequence = data[int(row["tensor_index"])]
days = row["input_dates"].split("/")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
for ax, day, fields in zip(axes, days, sequence):
    gray, member, valid = fields
    ax.imshow(gray, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.contour(member, levels=[0.5], colors=["#e2b45c"], linewidths=0.65)
    ax.set_title(day, fontsize=9)
    ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, top=0.91, bottom=0.02, wspace=0.025)
fig.savefig(OUTPUT, dpi=200)
plt.close(fig)
print(f"{PATCH_ID}: {row['field_mm']:.1f} Mm, grade G{row['grade']}")
print("Input shape:", sequence.shape)
