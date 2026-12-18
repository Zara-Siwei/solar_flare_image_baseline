# -*- coding: utf-8 -*-
"""Fixed, co-rotating CEA windows for the retrospective archive.

Liu S.W.
"""
from pathlib import Path

MAX_GAP_DAYS = 5
MAX_CENTER_JUMP_DEG = 18.0
GAP_REVIEW_DISTANCE_DEG = 9.0
GAP_FRAME_CACHE = 8
PADDING_DEG = 1.0
from collections import defaultdict
from functools import lru_cache
import json
import math
import numpy as np
from disk_forecast_config import SOLAR_RADIUS_MM
from research_config import LINK_MAX_GAP_DAYS, RADIUS, SIZE
from survey_connected import ephemerides, links_to, raw_frame
from survey_masks import date_folder
from temporal_geometry import (advance_reference_carrington, backrotate_carrington, days_between,
                               local_angular_distance, pixels_to_heliographic, wrap_180, wrap_360)

def footprint(day, folder, view):
    record = json.loads((folder / "record.json").read_text(encoding="utf-8"))
    matched = [row for row in record["parameters"] if row["status"] == "matched"]
    if not matched:
        return []
    output = []
    with np.load(folder / "patches.npz", allow_pickle=False) as masks:
        for row in matched:
            y0, x0, _, _ = row["bbox"]
            key = row["patch_id"]
            yy, xx = np.nonzero((masks[key + "_body"] > 0) | (masks[key + "_source"] > 0))
            lon, lat, valid = pixels_to_heliographic(x0 + xx, y0 + yy, SIZE, RADIUS, view["b0_deg"], view["l0_deg"])
            if not valid.any():
                raise ValueError(f"{key} 的掩膜没有可反投影的日面像素")
            center_lon = row["magnetic_carrington_lon_deg"]
            center_lat = row["magnetic_latitude_deg"]
            if not math.isfinite(center_lon) or not math.isfinite(center_lat):
                center_lon = float(lon[valid][len(lon[valid]) // 2])
                center_lat = float(np.median(lat[valid]))
            width = wrap_180(lon[valid] - center_lon)
            output.append({"date": day, "noaa": row["noaa"], "lon": center_lon, "lat": center_lat,
                           "dlon_min": float(width.min()), "dlon_max": float(width.max()),
                           "lat_min": float(lat[valid].min()), "lat_max": float(lat[valid].max())})
    return output


def consecutive_segments(rows, views, gap_rule=None):
    tracks = [[rows[0]]]
    for before, after in zip(rows, rows[1:]):
        projected = advance_reference_carrington(before["lon"], before["date"], after["date"], before["lat"], views)
        separation = local_angular_distance(projected, before["lat"], after["lon"], after["lat"])
        gap = days_between(before["date"], after["date"])
        if (gap > MAX_GAP_DAYS or separation > MAX_CENTER_JUMP_DEG
                or (gap_rule is not None and 1 < gap <= LINK_MAX_GAP_DAYS
                    and separation >= GAP_REVIEW_DISTANCE_DEG and gap_rule(before, after, gap, separation))):
            tracks.append([])
        tracks[-1].append(after)
    return tracks


def gap_audit(root, own_dir, views, breaks):
    """长缺口且偏移明显时，用两个端点实际归属的同号磁核复核身份。"""
    @lru_cache(maxsize=GAP_FRAME_CACHE)
    def frame(day):
        return raw_frame(day, views[day], own_dir)

    def owned(row):
        folder = date_folder(root / "retrospective", row["date"])
        with np.load(folder / "patches.npz", allow_pickle=False) as data:
            key = f"{row['date']}_{row['noaa']}_atoms"
            return sorted(set(map(int, np.unique(data[key]))) - {0})

    def review(before, after, gap, distance):
        a, b = frame(before["date"]), frame(after["date"])
        if a["sensor"] != b["sensor"]:
            return False
        _, usable, overlap = links_to(b, [a])[before["date"]]
        pair = np.ix_(owned(before), owned(after))
        if usable[pair].any():
            return False
        breaks.append({"noaa": before["noaa"], "before": before["date"], "after": after["date"],
                       "gap_days": gap, "separation_deg": round(distance, 2),
                       "raw_overlap": round(float(overlap[pair].max(initial=0)), 3)})
        return True

    return review


def track_bounds(rows, views):
    """先去旋转合并范围，再用等面积纬度轴确定固定尺度。"""
    anchor = rows[0]
    rotation_lat = float(np.median([row["lat"] for row in rows]))
    shifted = [
        wrap_180(backrotate_carrington(row["lon"], row["date"], anchor["date"], rotation_lat, views) - anchor["lon"])
        for row in rows
    ]
    scale = math.cos(math.radians(rotation_lat))
    if scale <= 0:
        raise ValueError(f"AR{anchor['noaa']} 的 CEA 轨迹纬度无效")
    lon_padding = PADDING_DEG / scale
    left = min(d + row["dlon_min"] for d, row in zip(shifted, rows)) - lon_padding
    right = max(d + row["dlon_max"] for d, row in zip(shifted, rows)) + lon_padding
    low_lat = max(-89, min(row["lat_min"] for row in rows) - PADDING_DEG)
    high_lat = min(89, max(row["lat_max"] for row in rows) + PADDING_DEG)
    if right - left >= 180 or low_lat > min(row["lat_min"] for row in rows) or high_lat < max(row["lat_max"] for row in rows):
        raise ValueError(f"AR{anchor['noaa']} 的足印超出局地日面窗")
    center_ref = wrap_360(anchor["lon"] + (left + right) / 2)
    lat_reference = math.sin(math.radians(rotation_lat))
    low_y = math.degrees(math.sin(math.radians(low_lat)) - lat_reference) / scale
    high_y = math.degrees(math.sin(math.radians(high_lat)) - lat_reference) / scale
    half_lon = (right - left) / 2
    half_x = half_lon * scale
    return center_ref, rotation_lat, half_lon, low_lat, high_lat, half_x, low_y, high_y


def windows(rows, views):
    reference = rows[0]["date"]
    center_ref, rotation_lat, half_lon, low_lat, high_lat, half_x, y_low, y_high = track_bounds(rows, views)
    track = f"AR{rows[0]['noaa']}_{reference}"
    for row in rows:
        day = row["date"]
        center = advance_reference_carrington(center_ref, reference, day, rotation_lat, views)
        displacement = wrap_180(row["lon"] - center)
        if (displacement + row["dlon_min"] < -half_lon or displacement + row["dlon_max"] > half_lon
                or row["lat_min"] < low_lat or row["lat_max"] > high_lat):
            raise ValueError(f"{day} {track} 的 CEA 窗未覆盖逐日掩膜足印")
        yield {"date": day, "noaa": row["noaa"], "track": track, "reference_date": reference,
               "n_days": len(rows), "rotation_lat_deg": rotation_lat, "reference_lon_deg": center_ref,
               "center_carrington_deg": center,
               "center_lat_deg": (low_lat + high_lat) / 2, "half_longitude_deg": half_lon,
               "half_latitude_deg": (high_lat - low_lat) / 2, "x_min_cea_deg": -half_x, "x_max_cea_deg": half_x,
               "y_min_cea_deg": y_low, "y_max_cea_deg": y_high,
               "width_mm": math.radians(2 * half_x) * SOLAR_RADIUS_MM,
               "height_mm": math.radians(y_high - y_low) * SOLAR_RADIUS_MM,
               "b0_deg": views[day]["b0_deg"], "l0_deg": views[day]["l0_deg"]}
