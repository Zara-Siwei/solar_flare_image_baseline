# -*- coding: utf-8 -*-
"""Magnetic-core cleaning and region measurements on the visible solar disk.

Liu S.W.
"""

PARAMETERS = {'min_detection_mu': 0.25,
 'core_threshold_mu_floor': 0.6,
 'solar_radius_mm': 696.0,
 'geometry_min_mu': 0.5,
 'flux_min_mu': 0.5,
 'flux_min_coverage': 0.85,
 'pole_density_area_mm2': 1000.0,
 'epsilon': 1e-09}

import math
import numpy as np
from scipy import ndimage


def recover_compact_cores(smooth, threshold, rejected, config, recovery):
    """只在大团或低填充团内提高等值线，保留被弱桥连在一起的强核。"""
    remaining = rejected.copy()
    for factor in recovery["levels"]:
        high, _ = ndimage.label(remaining & (smooth > threshold * factor), structure=np.ones((3, 3), dtype=bool))
        for index, crop in enumerate(ndimage.find_objects(high), start=1):
            candidate = high[crop] == index
            if candidate.sum() < recovery["min_area"]:
                continue
            if max(candidate.shape) > config["max_core_span_pix"] or candidate.mean() < recovery["min_fill"]:
                continue
            if smooth[crop][candidate].mean() < recovery["min_mean"]:
                continue
            remaining[crop][candidate] = False
            yield crop, candidate


def clean_core_channel(smooth, mu, valid, config, recovery=None, recovered=None):
    """保留成片强核；临边只有限降低观测阈值，避免无限放大噪声。"""
    threshold = config["core_threshold"] * np.maximum(
        mu, PARAMETERS["core_threshold_mu_floor"]
    )
    seed = (smooth > threshold) & valid
    labels, count = ndimage.label(seed, structure=np.ones((3, 3), dtype=bool))
    output = np.zeros(seed.shape, dtype=np.int32)
    next_id = 1
    for local_id, slices in enumerate(ndimage.find_objects(labels), start=1):
        if slices is None:
            continue
        local = labels[slices] == local_id
        if int(local.sum()) < config["min_core_pix"]:
            continue
        height, width = local.shape
        if max(height, width) > config["max_core_span_pix"] or local.mean() < config["min_core_fill_ratio"]:
            if recovery is not None:
                patch = output[slices]
                for inner, candidate in recover_compact_cores(smooth[slices], threshold[slices], local, config, recovery):
                    patch[inner][candidate] = next_id
                    if recovered is not None:
                        recovered.append(int(candidate.sum()))
                    next_id += 1
            continue
        output[slices][local] = next_id
        next_id += 1
    return output


def magnetic_measurement(member, frame, config):
    """同时保留 LOS 原值与径向近似；径向积分包含场强和面积两次 mu。"""
    deviation = frame["gray"].astype(float) - config["gray_mid"]
    absolute = np.abs(deviation)
    unit = config["gray_unit_1e20"]
    mu = frame["grids"]["mu"]
    reliable = member & (mu >= PARAMETERS["flux_min_mu"])
    total = float(absolute[member].sum())
    coverage = float(absolute[reliable].sum() / max(total, PARAMETERS["epsilon"]))
    radial = float(np.sum(absolute[reliable] / mu[reliable] ** 2) * unit)
    radial_positive = float(np.sum(np.maximum(deviation[reliable], 0.0) / mu[reliable] ** 2) * unit)
    radial_negative = float(np.sum(np.maximum(-deviation[reliable], 0.0) / mu[reliable] ** 2) * unit)
    pos = float(np.maximum(deviation, 0)[member].sum() * unit)
    neg = float(np.maximum(-deviation, 0)[member].sum() * unit)
    rows, cols = np.nonzero(member)
    weights = np.maximum(absolute[member] - config["center_weight_floor_gray"], 0.0)
    if float(weights.sum()) <= 0:
        weights = np.ones(len(rows))
    longitude, latitude, center_mu = float("nan"), float("nan"), float("nan")
    if len(rows) and "lon" in frame["grids"]:
        angles = np.radians(frame["grids"]["lon"][member])
        longitude = math.degrees(math.atan2(np.sum(weights * np.sin(angles)),
                                            np.sum(weights * np.cos(angles)))) % 360.0
        latitude = float(np.average(frame["grids"]["lat"][member], weights=weights))
        center_mu = float(np.average(mu[member], weights=weights))
    return {
        "flux_1e20": pos + neg, "positive_flux_1e20": pos,
        "negative_flux_1e20": neg, "area": len(rows),
        "net_flux_fraction": (pos - neg) / (pos + neg) if pos + neg > 0 else float("nan"),
        "radial_flux_1e20": radial if coverage >= PARAMETERS["flux_min_coverage"] else float("nan"),
        "radial_net_flux_fraction": ((radial_positive - radial_negative) / radial
                                      if radial > 0 and coverage >= PARAMETERS["flux_min_coverage"] else float("nan")),
        "radial_partial_flux_1e20": radial, "radial_flux_coverage": coverage,
        "magnetic_center_x": float(np.average(cols, weights=weights)) if len(rows) else float("nan"),
        "magnetic_center_y": float(np.average(rows, weights=weights)) if len(rows) else float("nan"),
        "magnetic_carrington_lon_deg": longitude,
        "magnetic_latitude_deg": latitude, "magnetic_center_mu": center_mu,
    }


def measure_pole_geometry(significant, member, grids, config):
    """在可靠视角下测量显著极子的密度、异号近邻和质心轴。"""
    unavailable = float("nan")
    result = {"pole_density_per_1000_mm2": unavailable,
              "pole_centroid_separation_mm": unavailable,
              "closest_opposite_pole_mm": unavailable,
              "pole_axis_west_to_north_deg": unavailable}
    if not significant or any(atom["mu"] < PARAMETERS["geometry_min_mu"] for atom in significant):
        return result
    mu = grids["mu"][member]
    usable = mu >= PARAMETERS["geometry_min_mu"]
    if not np.any(usable) or usable.mean() < PARAMETERS["flux_min_coverage"]:
        return result
    pixel_size = PARAMETERS["solar_radius_mm"] / config["rsun_pix"]
    area = float(np.sum(1 / mu[usable])) * pixel_size ** 2
    result["pole_density_per_1000_mm2"] = len(significant) * PARAMETERS["pole_density_area_mm2"] / area
    positive = [atom for atom in significant if atom["sign"] > 0]
    negative = [atom for atom in significant if atom["sign"] < 0]
    if not positive or not negative:
        return result

    def unit_vectors(atoms):
        angle = np.radians([(atom["lon"], atom["lat"]) for atom in atoms])
        lon, lat = angle.T
        return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))

    def centroid(vectors, atoms):
        coord = np.average(vectors, axis=0, weights=[atom["core_flux"] for atom in atoms])
        return coord / np.linalg.norm(coord)

    pos_vectors, neg_vectors = unit_vectors(positive), unit_vectors(negative)
    pos_center = centroid(pos_vectors, positive)
    neg_center = centroid(neg_vectors, negative)
    radius = PARAMETERS["solar_radius_mm"]
    result["closest_opposite_pole_mm"] = radius * float(np.arccos(np.clip(np.max(pos_vectors @ neg_vectors.T), -1, 1)))
    result["pole_centroid_separation_mm"] = radius * math.atan2(
        np.linalg.norm(np.cross(neg_center, pos_center)), float(neg_center @ pos_center)
    )
    lon = math.atan2(neg_center[1], neg_center[0])
    lat = math.asin(float(np.clip(neg_center[2], -1, 1)))
    west = np.array([-math.sin(lon), math.cos(lon), 0])
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    if result["pole_centroid_separation_mm"] > PARAMETERS["epsilon"]:
        result["pole_axis_west_to_north_deg"] = math.degrees(
            math.atan2(float(pos_center @ north), float(pos_center @ west))
        )
    return result


def has_region_evidence(atoms, config):
    """弥散同号碎片不能仅靠多年重复获得 alpha 身份。"""
    if not atoms:
        return False
    total = sum(a["core_flux"] for a in atoms)
    positive = sum(a["core_flux"] for a in atoms if a["sign"] > 0)
    negative = sum(a["core_flux"] for a in atoms if a["sign"] < 0)
    minority = min(positive, negative) / max(total, PARAMETERS["epsilon"])
    if minority >= config["min_complex_minority_share"] and positive > 0 and negative > 0:
        return True
    largest = max(atoms, key=lambda a: a["core_flux"])
    return (largest["core_area"] >= config["min_unipolar_core_area"]
            and largest["core_flux"] / max(total, PARAMETERS["epsilon"])
            >= config["min_unipolar_dominance"])
