# -*- coding: utf-8 -*-
"""Three-frame equal-area magnetogram inputs and masks.

Liu S.W.
"""

IMAGE_SIDE = 64
SEQUENCE_DAYS = (2, 1, 0)
SOLAR_RADIUS_MM = 696.0
MIN_FIELD_MM = 168.0
MAX_FIELD_MM = 448.0
FOV_PADDING_MM = 22.0
PROJECTION_MU_FLOOR = 0.45
VISIBLE_MU_MIN = 0.12
MIN_INTERFACE_LINK = 0.50
MIN_REVIEW_MU = 0.50
MAX_OPPOSITE_GAP_MM = 15.0
MIN_POLARITY_BALANCE = 0.20
CACHE_SLICES = 480
INVALID_GRAY = 128
CHANNELS = 3
from functools import lru_cache
import cv2
import numpy as np
import pandas as pd
from research_config import RADIUS, SIZE
from temporal_geometry import add_days, advance_reference_carrington

def review_features(frame):
    """登记邻日物理证据，计算界面通量集中度变化。"""
    group = frame.groupby(["noaa", "sensor"], sort=False)
    linked = (group["observation_utc"].diff().dt.days.eq(1) & frame["linked_flux_fraction"].ge(MIN_INTERFACE_LINK)
              & frame["magnetic_center_mu"].ge(MIN_REVIEW_MU)
              & group["magnetic_center_mu"].shift().ge(MIN_REVIEW_MU))
    previous = linked & group["structure_index"].shift().gt(0)
    recent = previous | (linked & previous.groupby([frame["noaa"], frame["sensor"]]).shift(fill_value=False))
    nearby = frame["nearest_strong_gap_mm"].le(MAX_OPPOSITE_GAP_MM) & frame["strong_polarity_balance"].ge(MIN_POLARITY_BALANCE)
    frame["interface_review"] = recent & nearby
    frame["nearby_strong_poles"] = nearby
    frame["concentration"] = group["interface_flux_share"].diff().clip(lower=0).where(linked, 0.0)


@lru_cache(maxsize=CACHE_SLICES)
def cutout(date, key, archive):
    file = archive / date[:4] / date / "patches.npz"
    with np.load(file, allow_pickle=False) as pack:
        return pack[f"{key}_gray"], (pack[f"{key}_source"] > 0).astype(np.uint8)


def view_grid(lon, lat, pixels, size, view):
    """在等面积网格上求对应的规整日面像素和可见范围。"""
    normal = np.radians(lat)
    scale = np.cos(normal)
    coordinate = (np.arange(pixels, dtype=float) + 0.5) / pixels - 0.5
    y, x = np.meshgrid(-coordinate * size / SOLAR_RADIUS_MM, coordinate * size / SOLAR_RADIUS_MM, indexing="ij")
    longitudes = np.radians(lon - view["l0_deg"]) + x / scale
    stonyhurst = (longitudes + np.pi) % (2 * np.pi) - np.pi
    latitude = np.arcsin(np.clip(np.sin(normal) + y * scale, -1, 1))
    b0 = np.radians(view["b0_deg"])
    basis = np.cos(latitude) * np.cos(stonyhurst)
    normal_z = np.sin(latitude) * np.sin(b0) + basis * np.cos(b0)
    columns = SIZE / 2 + RADIUS * np.cos(latitude) * np.sin(stonyhurst)
    rows = SIZE / 2 - RADIUS * (np.sin(latitude) * np.cos(b0) - basis * np.sin(b0))
    return columns.astype(np.float32), rows.astype(np.float32), normal_z >= VISIBLE_MU_MIN


def map_patch(item, lon, lat, size, geometry, archive):
    original, membership = cutout(item.date, item.patch_id, archive)
    y0, x0, y1, x1 = item.bbox
    cols, rows, visible = view_grid(lon, lat, IMAGE_SIDE, size, geometry[item.date])
    available = visible & (cols >= x0) & (cols < x1 - 1) & (rows >= y0) & (rows < y1 - 1)
    gray = cv2.remap(original, cols - x0, rows - y0, cv2.INTER_LINEAR, borderValue=INVALID_GRAY)
    member = cv2.remap(membership, cols - x0, rows - y0, cv2.INTER_NEAREST, borderValue=0)
    return np.stack((np.where(available, gray, INVALID_GRAY), (member & available).astype(np.uint8),
                     available.astype(np.uint8)))


def samples_for(frame, geometry, destination, archive):
    lookup = {(row.date, row.noaa, row.sensor): row for row in frame.itertuples()}
    group = frame.loc[frame["grade"].eq(2) & frame["usable_view"] & frame["y24"].notna()]
    records = []
    shape = (len(group), len(SEQUENCE_DAYS), CHANNELS, IMAGE_SIDE, IMAGE_SIDE)
    packed = np.lib.format.open_memmap(destination, mode="w+", dtype=np.uint8, shape=shape)
    for i, issue in enumerate(group.itertuples()):
        y0, x0, y1, x1 = issue.bbox
        mu = max(PROJECTION_MU_FLOOR, issue.magnetic_center_mu)
        size = max((y1 - y0), (x1 - x0)) * SOLAR_RADIUS_MM / (RADIUS * mu) + FOV_PADDING_MM
        size = float(np.clip(size, MIN_FIELD_MM, MAX_FIELD_MM))
        lon, lat = issue.magnetic_carrington_lon_deg, issue.magnetic_latitude_deg
        pixels = []
        available_dates = []
        for lag in SEQUENCE_DAYS:
            day = add_days(issue.date, -lag)
            observed = lookup.get((day, issue.noaa, issue.sensor))
            mapped = np.zeros((CHANNELS, IMAGE_SIDE, IMAGE_SIDE), dtype=np.uint8)
            mapped[0].fill(INVALID_GRAY)
            if observed is not None:
                center = advance_reference_carrington(lon, issue.date, day, lat, geometry)
                mapped = map_patch(observed, center, lat, size, geometry, archive)
            pixels.append(mapped)
            available_dates.append(day if mapped[1].any() else "")
        packed[i] = pixels
        records.append({"patch_id": issue.patch_id, "tensor_index": i, "field_mm": size,
                        "history_frames": sum(bool(day) for day in available_dates),
                        "input_dates": "/".join(available_dates), "anchor_date": issue.date,
                        "current_available": bool(packed[i, -1, 2].any())})
        if (i + 1) % 2000 == 0:
            print(f"磁图序列已生成 {i + 1:,} / {len(group):,}", flush=True)
    packed.flush()
    return pd.DataFrame(records, columns=["patch_id", "tensor_index", "field_mm", "history_frames",
                                         "input_dates", "anchor_date", "current_available"])
