# -*- coding: utf-8 -*-
"""Daily segmentation, compact magnetic cores and region measurements.

Liu S.W.
"""

import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage

from research_config import (
    CORE_SHARE, CORE_THRESHOLD, HOUR_UTC, MIN_GROUP_CORE_PIX, MIN_GROUP_MEMBER_PIX,
    OPPOSITE_SHARE, OWN_DIR, RAW_VERSION, SUPPORT_MM,
    UNIPOLAR_CORE_PIX, WEAK_THRESHOLD,
)
from survey_quality import load_gray

from ar_detection import group_cores
from detection_config import make_detection_config
from patch_library import new_directory
from temporal_geometry import solar_ephemeris
from temporal_membership import has_region_evidence, magnetic_measurement, measure_pole_geometry
from survey_segmentation import complete_cores, fixed_disk, grow_cores, signed_fields, solar_coordinates


CONFIG = make_detection_config(WEAK_THRESHOLD, CORE_THRESHOLD, CORE_SHARE, OPPOSITE_SHARE)
CONFIG["min_unipolar_core_area"] = UNIPOLAR_CORE_PIX
CONFIG["support_distance_mm"] = SUPPORT_MM


def date_folder(root, date):
    return Path(root) / date[:4] / date


def read_metadata(folder):
    return json.loads((folder / "record.json").read_text(encoding="utf-8"))


def write_metadata(folder, values):
    (folder / "record.json").write_text(json.dumps(values, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def optical_weights(gray):
    return np.abs(gray.astype(np.int16) - CONFIG["gray_mid"])


def describe_cores(labels, cores, signs, gray, grids):
    """按每个强核的局部裁剪测量，避免每个磁极反复扫描全日面。"""
    deviation = optical_weights(gray)
    active = labels > 0
    areas = np.bincount(labels[active], minlength=len(signs))
    weights = np.bincount(labels[active], weights=deviation[active], minlength=len(signs))
    atoms = []
    for atom_id, crop in enumerate(ndimage.find_objects(cores), start=1):
        if crop is None:
            continue
        core = cores[crop] == atom_id
        local_y, local_x = np.nonzero(core)
        flux = deviation[crop][core].astype(float)
        centroid_weights = np.maximum(flux, 1.0)
        lon = np.radians(grids["lon"][crop][core])
        carrington = math.degrees(math.atan2(centroid_weights @ np.sin(lon),
                                             centroid_weights @ np.cos(lon))) % 360
        x = float(np.average(local_x, weights=centroid_weights)) + crop[1].start
        y = float(np.average(local_y, weights=centroid_weights)) + crop[0].start
        atoms.append({
            "id": atom_id, "atom_id": atom_id, "sign": int(signs[atom_id]), "lon": carrington,
            "lat": float(np.average(grids["lat"][crop][core], weights=centroid_weights)),
            "mu": float(np.average(grids["mu"][crop][core], weights=centroid_weights)),
            "x": x, "y": y, "centroid": (x, y), "core_area": int(core.sum()),
            "area": int(areas[atom_id]), "core_flux": float(flux.sum()),
            "smooth_flux": float(flux.sum()), "flux": float(weights[atom_id]),
        })
    return atoms


def atomic_groups(gray, geometry):
    """沿用 v5.4 的同号支持和 v4.2 的异号骨架，允许单日成区。"""
    fixed, disk = fixed_disk(CONFIG["image_size"], CONFIG["rsun_pix"])
    deviation, positive, negative = signed_fields(gray, disk, CONFIG)
    cores, signs = complete_cores(positive, negative, fixed, CONFIG)
    atoms_map = grow_cores(cores, signs, deviation, positive + negative, fixed, CONFIG)
    grids = solar_coordinates(fixed, atoms_map, geometry, CONFIG)
    atoms = describe_cores(atoms_map, cores, signs, gray, grids)
    by_id = {atom["atom_id"]: atom for atom in atoms}
    owner = np.zeros(len(signs), dtype=np.uint16)
    for atom_ids in group_cores(atoms, CONFIG):
        members = [by_id[atom_id] for atom_id in atom_ids]
        core_area = sum(atom["core_area"] for atom in members)
        area = sum(atom["area"] for atom in members)
        flux = sum(atom["flux"] for atom in members)
        core_flux = sum(atom["core_flux"] for atom in members)
        if (core_area >= MIN_GROUP_CORE_PIX and area >= MIN_GROUP_MEMBER_PIX
                and core_flux >= CORE_SHARE * flux and has_region_evidence(members, CONFIG)):
            owner[atom_ids] = int(owner.max()) + 1
    for atom in atoms:
        atom["newid"] = int(owner[atom["atom_id"]])
        for name in ("id", "centroid", "smooth_flux"):
            del atom[name]
    return owner[atoms_map], atoms_map.astype(np.uint16), cores.astype(np.uint16), atoms, grids


def measurements(mask, gray, grids, atoms, origin):
    metrics = magnetic_measurement(mask, {"gray": gray, "grids": grids}, CONFIG)
    total_core_flux = sum(atom["core_flux"] for atom in atoms)
    significant = [atom for atom in atoms if atom["core_flux"] >= CONFIG["pole_min_share"] * total_core_flux]
    metrics.update(measure_pole_geometry(significant, mask, grids, CONFIG))
    y0, x0 = origin
    metrics["magnetic_center_x"] += x0
    metrics["magnetic_center_y"] += y0
    metrics.update(n_pos=sum(atom["sign"] > 0 for atom in significant),
                   n_neg=sum(atom["sign"] < 0 for atom in significant),
                   atom_count=len(atoms), core_area=sum(atom["core_area"] for atom in atoms),
                   core_share=total_core_flux / max(1.0, sum(atom["flux"] for atom in atoms)))
    return metrics


def bounds(crop):
    y, x = crop
    return [y.start, x.start, y.stop, x.stop]


def cut(rect):
    y0, x0, y1, x1 = rect
    return np.s_[y0:y1, x0:x1]


def crop_grids(grids, crop):
    return {name: grids[name][crop] for name in ("lon", "lat", "mu")}


def summarize_regions(members, gray, grids, atoms):
    by_owner = {}
    for atom in atoms:
        by_owner.setdefault(atom["newid"], []).append(atom)
    regions = []
    for newid, crop in enumerate(ndimage.find_objects(members), start=1):
        rect = bounds(crop)
        metrics = measurements(members[crop] == newid, gray[crop], crop_grids(grids, crop),
                               by_owner[newid], rect[:2])
        regions.append({"newid": newid, "bbox": rect, **metrics})
    return regions


def build_day(source, own_dir=OWN_DIR, versioned=True):
    """保存原子测量；连通形态和 NOAA 归属由后续时序阶段生成。"""
    date, sensor, path = source["date"], source["sensor"], source["path"]
    own = date_folder(own_dir, date)
    if ((own / "record.json").is_file() and (own / "mask.npz").is_file()
            and (not versioned or read_metadata(own).get("raw_version") == RAW_VERSION)):
        return date
    geometry = solar_ephemeris(date, HOUR_UTC)
    gray = load_gray(path)
    members, atom_map, cores, atoms, grids = atomic_groups(gray, geometry)
    regions = summarize_regions(members, gray, grids, atoms)
    common = {"date": date, "sensor": sensor, "image": path, "raw_version": RAW_VERSION}
    with new_directory(own) as folder:
        np.savez_compressed(folder / "mask.npz", members=members, atoms=atom_map, cores=cores)
        write_metadata(folder, {**common, "atoms": atoms, "regions": regions})
    return date
