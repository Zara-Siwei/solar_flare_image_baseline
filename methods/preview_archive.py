# -*- coding: utf-8 -*-
"""Preview detected regions, NOAA membership and projected CEA windows.

Liu S.W.
"""

# ==================== CONFIG ====================
from pathlib import Path

ARCHIVE = Path("output/archive")
OUTPUT = Path("output/preview")
ALPHA = 0.26
COLORS = ("#e28855", "#65b3d7", "#cf86af", "#a5ce6d", "#e8c86a", "#9789cd", "#6fc8c1")
# ================================================

import argparse
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib import patheffects
import numpy as np
from PIL import Image

from patch_library import read_csv
from survey_masks import date_folder, read_metadata
from temporal_geometry import heliographic_to_pixel
from research_config import SIZE, RADIUS


def mark_text(ax, x, y, label, color):
    item = ax.text(x + 8, y - 8, label, color=color, fontsize=7.4, weight="bold", zorder=5)
    item.set_path_effects([patheffects.withStroke(linewidth=2, foreground="#24313a")])


def cea_boundary(window):
    bounds = [float(window[key]) for key in ("x_min_cea_deg", "x_max_cea_deg", "y_min_cea_deg", "y_max_cea_deg")]
    x0, x1, y0, y1 = bounds
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    latitude, longitude = float(window["rotation_lat_deg"]), float(window["center_carrington_deg"])
    angle = math.radians(latitude)
    scale = math.cos(angle)
    for a, b in zip(corners, corners[1:] + corners[:1]):
        points = []
        for x, y in np.linspace(a, b, 60):
            lon = (longitude + x / scale) % 360
            lat = math.degrees(math.asin(np.clip(math.sin(angle) + math.radians(y) * scale, -1, 1)))
            point = heliographic_to_pixel(lon, lat, SIZE, RADIUS, float(window["b0_deg"]), float(window["l0_deg"]))
            points.append(point if point is not None else (np.nan, np.nan))
        yield np.asarray(points)


def draw_day(row, root, windows, output):
    day = row["date"]
    gray = np.asarray(Image.open(row["path"]).convert("L"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax in axes:
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
        ax.set_xlim(0, SIZE - 1)
        ax.set_ylim(SIZE - 1, 0)
        ax.axis("off")
    with np.load(date_folder(root / "own", day) / "mask.npz", allow_pickle=False) as pack:
        own = pack["members"]
    for ident in np.unique(own):
        if ident == 0:
            continue
        mask = own == ident
        color = COLORS[(int(ident) - 1) % len(COLORS)]
        overlay = np.zeros((*gray.shape, 4), dtype=np.float32)
        overlay[mask] = (*to_rgb(color), ALPHA)
        axes[0].imshow(overlay)
        yy, xx = np.nonzero(mask)
        mark_text(axes[0], float(np.mean(xx)), float(np.mean(yy)), str(ident), color)
    path = date_folder(root / "retrospective", day)
    record = read_metadata(path)
    if (path / "patches.npz").is_file():
        with np.load(path / "patches.npz", allow_pickle=False) as pack:
            for i, item in enumerate(record["parameters"]):
                if item["status"] != "matched":
                    continue
                color = COLORS[i % len(COLORS)]
                y0, x0, y1, x1 = item["bbox"]
                body = pack[item["patch_id"] + "_body"] > 0
                overlay = np.zeros((*gray.shape, 4), dtype=np.float32)
                overlay[y0:y1, x0:x1][body] = (*to_rgb(color), ALPHA)
                axes[1].imshow(overlay)
                axes[1].scatter(item["srs_x"], item["srs_y"], marker="x", c=color, s=21, linewidth=0.9)
                mark_text(axes[1], item["srs_x"], item["srs_y"], "AR" + item["noaa"], color)
                window = windows.get((day, item["noaa"]))
                if window:
                    for edge in cea_boundary(window):
                        axes[1].plot(edge[:, 0], edge[:, 1], color=color, lw=0.65)
    axes[0].set_title(f"{day}  |  Detected magnetic regions", fontsize=9)
    axes[1].set_title(f"{day}  |  NOAA membership", fontsize=9)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.94, wspace=0.02)
    fig.savefig(output / f"{day}.png", dpi=160)
    plt.close(fig)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--archive", type=Path, default=ARCHIVE)
parser.add_argument("--output", type=Path, default=OUTPUT)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
entries = read_csv(args.archive / "daily_index.csv")
file = args.archive / "cea_windows.csv"
windows = {(row["date"], row["noaa"]): row for row in read_csv(file)} if file.is_file() else {}
for row in entries:
    draw_day(row, args.archive, windows, args.output)
print("Previews saved:", args.output)
