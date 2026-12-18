# -*- coding: utf-8 -*-
"""CSV readers, SRS positions, and daily archive utilities.

Liu S.W.
"""

from contextlib import contextmanager
import csv
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from temporal_geometry import heliographic_to_pixel


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows, required):
    fields = list(dict.fromkeys([*required, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def new_directory(destination):
    """同盘临时目录完整写出后发布，失败的产品不会当作已完成结果。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        pending = Path(temporary) / destination.name
        pending.mkdir()
        yield pending
        pending.rename(destination)


def canonical_region(value):
    value = str(value or "").strip()
    return str(int(value)) if value.isdecimal() and int(value) > 0 else ""


def load_srs(path):
    by_date = {}
    for row in read_csv(path):
        noaa = canonical_region(row["NMBR"])
        date = row["date"].replace("-", "")
        if noaa and len(date) == 8 and date.isdecimal():
            by_date.setdefault(date, {}).setdefault(noaa, []).append(row)
    return by_date


def srs_position(location, geometry, image_shape, config):
    """按 SRS 视日面经纬位置投影，缺纬度位置留在关联清单中。"""
    match = re.fullmatch(r"([NS])(\d{1,2})\s*([EW])(\d{1,3})", location.strip().upper())
    if not match:
        return None
    north, lat_text, east, lon_text = match.groups()
    lat = float(lat_text) * (1 if north == "N" else -1)
    cmd = float(lon_text) * (1 if east == "W" else -1)
    if abs(lat) > 90 or abs(cmd) > 90:
        return None
    lon = (geometry["l0_deg"] + cmd) % 360.0
    point = heliographic_to_pixel(
        lon, lat, config["image_size"], config["rsun_pix"], geometry["b0_deg"], geometry["l0_deg"]
    )
    if point is None:
        return None
    x, y = point
    ix, iy = int(round(x)), int(round(y))
    if not (0 <= ix < image_shape[1] and 0 <= iy < image_shape[0]):
        return None
    return {"lon": lon, "lat": lat, "ix": ix, "iy": iy, "x": x, "y": y}
