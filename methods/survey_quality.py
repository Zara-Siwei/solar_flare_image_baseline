# -*- coding: utf-8 -*-
"""Quality screening of standardized full-disk magnetogram images.

Liu S.W.
"""

from datetime import datetime
from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from research_config import (
    BAD_EXTREME_FRACTION, BAD_FLAT_NEAR_NEIGHBORS, BAD_FLAT_TILE_COUNT,
    BAD_MDI_CHORD_FRACTION, BAD_MDI_CHORD_GRAY, BAD_MDI_CHORD_MIN_RADIUS, BAD_TEXTURE,
    BAD_TRACK_FRACTION, BAD_TRACK_GRAY, BAD_TRACK_LOW_GRAY, GRAY_MID,
    RADIUS, SENSOR_DIRS, SIZE, TILE_PIX,
)


PIXEL = np.arange(SIZE) - SIZE / 2
DISK = PIXEL[:, None] ** 2 + PIXEL[None, :] ** 2 < (RADIUS * 0.91) ** 2
TILE_GRID = SIZE // TILE_PIX
TILE_SHAPE = (TILE_GRID, TILE_PIX, TILE_GRID, TILE_PIX)
INNER_TILES = DISK.reshape(TILE_SHAPE).all(axis=(1, 3))
AXIS_DENOMINATORS = (DISK.sum(axis=0), DISK.sum(axis=1))
OUTER_DISK = PIXEL[:, None] ** 2 + PIXEL[None, :] ** 2 < (RADIUS * 0.97) ** 2
OUTER_COUNTS = (OUTER_DISK.sum(axis=0), OUTER_DISK.sum(axis=1))
DATE_PATTERN = re.compile(r"(?<!\d)(?:19|20)\d{6}(?!\d)")


def image_inventory():
    candidates = []
    for sensor, directory in SENSOR_DIRS.items():
        for path in Path(directory).rglob("*"):
            if path.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            match = DATE_PATTERN.search(path.name)
            if match:
                datetime.strptime(match[0], "%Y%m%d")
                candidates.append((match[0], sensor, str(path)))
    return sorted(candidates)


def load_gray(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L"))


def longest_track(gray, high, low):
    extreme = DISK & ((gray >= high) | (gray <= low))
    scores = []
    for axis, counts in enumerate(AXIS_DENOMINATORS):
        usable = counts > RADIUS
        scores.append(float(np.max(extreme.sum(axis=axis)[usable] / counts[usable])))
    return max(scores)


def mdi_white_chord(gray):
    """检测被裁去的近极区和穿过日盘的单像素白线。"""
    white = OUTER_DISK & (gray >= BAD_MDI_CHORD_GRAY)
    ratios = []
    for axis, counts in enumerate(OUTER_COUNTS):
        enough_pixels = counts > RADIUS * BAD_MDI_CHORD_MIN_RADIUS
        ratios.append(float(np.max(white.sum(axis=axis)[enough_pixels] / counts[enough_pixels])))
    return max(ratios)


def quality_row(item, excluded):
    date, sensor, path = item
    row = {"date": date, "sensor": sensor, "path": path, "quality": "ok"}
    if (date, sensor) in excluded:
        return {**row, "quality": "manual_exclusion", "manual_reason": excluded[(date, sensor)]}
    try:
        gray = load_gray(path)
    except (OSError, ValueError):
        return {**row, "quality": "unreadable"}
    if gray.shape != (SIZE, SIZE):
        return {**row, "quality": "wrong_shape"}

    # 正常太阳黑子只占很小的盘面，长条和大块几乎恒定的灰度通常是缺测。
    tiles = gray.reshape(TILE_SHAPE)
    means = tiles.mean(axis=(1, 3))
    spreads = np.ptp(tiles, axis=(1, 3))
    flat = INNER_TILES & ((spreads <= 1) | ((spreads <= 4) & (np.abs(means - GRAY_MID) >= 17)))
    flat_labels, _ = ndimage.label(flat)
    largest_flat = int(np.bincount(flat_labels.ravel())[1:].max(initial=0))
    neighbors = ndimage.convolve(flat.astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    tile_count = int(np.sum(flat & (neighbors >= BAD_FLAT_NEAR_NEIGHBORS)))
    extreme = float(np.mean((gray[DISK] <= 4) | (gray[DISK] >= 251)))
    track = longest_track(gray, BAD_TRACK_GRAY, BAD_TRACK_LOW_GRAY)
    white_chord = mdi_white_chord(gray) if sensor == "MDI" else 0.0
    texture = float(np.median(spreads[INNER_TILES]))
    if extreme >= BAD_EXTREME_FRACTION:
        row["quality"] = "extreme_disk_fill"
    elif largest_flat >= BAD_FLAT_TILE_COUNT and tile_count >= BAD_FLAT_TILE_COUNT:
        row["quality"] = "flat_disk_block"
    elif track >= BAD_TRACK_FRACTION:
        row["quality"] = "long_bright_or_dark_stripe"
    elif white_chord >= BAD_MDI_CHORD_FRACTION:
        row["quality"] = "mdi_white_chord"
    elif texture <= BAD_TEXTURE:
        row["quality"] = "blank_disk"
    return {**row, "extreme_fraction": round(extreme, 4), "stripe_fraction": round(track, 4),
            "mdi_white_chord": round(white_chord, 4), "flat_tiles": largest_flat, "tile_texture": texture}


def prefer_hmi(rows):
    selected = {}
    for row in sorted(rows, key=lambda item: (item["date"], item["sensor"], item["path"])):
        if row["quality"] == "ok":
            selected.setdefault(row["date"], row)
    return selected
