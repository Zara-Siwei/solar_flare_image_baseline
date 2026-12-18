# -*- coding: utf-8 -*-
"""Strong-core extraction and same-polarity weak-field support.

Liu S.W.
"""

import math
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

from temporal_geometry import pixels_to_heliographic
from temporal_membership import PARAMETERS, clean_core_channel
from research_config import CORE_RECOVERY

cv2.setNumThreads(1)


@lru_cache(maxsize=1)
def fixed_disk(size, radius):
    yy, xx = np.indices((size, size), dtype=np.float32)
    x = (xx - size / 2) / radius
    y = (size / 2 - yy) / radius
    mu = np.sqrt(np.maximum(0.0, 1.0 - x * x - y * y))
    return {"x": x, "y": y, "mu": mu, "valid": mu >= PARAMETERS["min_detection_mu"]}, x * x + y * y <= 1


def solar_coordinates(grids, labels, geometry, config):
    """只转换会参加分割测量的像素，其余像素保留空值。"""
    rows, cols = np.nonzero(labels)
    lon, lat, _ = pixels_to_heliographic(cols.astype(np.float32), rows.astype(np.float32),
                                          config["image_size"], config["rsun_pix"],
                                          geometry["b0_deg"], geometry["l0_deg"])
    output = dict(grids)
    for field, values in (("lon", lon), ("lat", lat)):
        output[field] = np.full(labels.shape, np.nan, dtype=values.dtype)
        output[field][rows, cols] = values
    return output


@lru_cache(maxsize=4)
def gaussian_kernel(sigma):
    # 与 scipy gaussian_filter 默认 4σ 核宽和反射边界一致。
    radius = int(4.0 * sigma + 0.5)
    return cv2.getGaussianKernel(2 * radius + 1, sigma)


def signed_fields(gray, disk, config):
    deviation = np.where(disk, gray.astype(float) - config["gray_mid"], 0.0)
    kernel = gaussian_kernel(config["gauss_sigma_pix"])
    positive = cv2.sepFilter2D(np.maximum(deviation, 0), -1, kernel, kernel, borderType=cv2.BORDER_REFLECT)
    negative = cv2.sepFilter2D(np.maximum(-deviation, 0), -1, kernel, kernel, borderType=cv2.BORDER_REFLECT)
    return deviation, positive, negative


def complete_cores(positive, negative, grids, config, recovered=None):
    pos = clean_core_channel(positive, grids["mu"], grids["valid"], config, CORE_RECOVERY, recovered)
    neg = clean_core_channel(negative, grids["mu"], grids["valid"], config, CORE_RECOVERY, recovered)
    both = (pos > 0) & (neg > 0)
    pos[both & (negative > positive)] = 0
    neg[both & (positive >= negative)] = 0
    cores = np.zeros(pos.shape, dtype=np.int32)
    signs = [0]
    for labels, sign in ((pos, 1), (neg, -1)):
        valid = labels > 0
        if not valid.any():
            continue
        values = labels[valid]
        ids = np.flatnonzero(np.bincount(values))
        lookup = np.zeros(int(ids[-1]) + 1, dtype=np.int32)
        lookup[ids] = np.arange(len(signs), len(signs) + len(ids))
        cores[valid] = lookup[values]
        signs.extend([sign] * len(ids))
    return cores, signs


def grow_cores(cores, signs, deviation, activity, grids, config):
    if len(signs) == 1:
        return cores
    length = config["morph_kernel"]
    weak = (grids["valid"] & (activity > config["weak_threshold"])).astype(np.uint8)
    weak = cv2.morphologyEx(weak, cv2.MORPH_OPEN, np.ones((length, length), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)
    # 三维距离不可能小于其像平面距离。先用方形邻域圈定可能命中的弱场。
    max_dist = config["support_distance_mm"] / PARAMETERS["solar_radius_mm"]
    radius_pix = math.ceil(max_dist * config["rsun_pix"])
    bound = np.ones((2 * radius_pix + 1, 2 * radius_pix + 1), np.uint8)
    weak &= cv2.dilate((cores > 0).astype(np.uint8), bound)
    core_sign = np.asarray(signs, dtype=np.int8)[cores]
    output = np.zeros(cores.shape, dtype=np.int32)
    for sign in (1, -1):
        seed = np.nonzero(core_sign == sign)
        query = np.nonzero((weak > 0) & (sign * deviation > 0))
        if not len(seed[0]) or not len(query[0]):
            continue
        points = np.column_stack([grids[key][seed] for key in ("x", "y", "mu")])
        queries = np.column_stack([grids[key][query] for key in ("x", "y", "mu")])
        distances, nearest = cKDTree(points).query(queries, distance_upper_bound=np.nextafter(max_dist, np.inf))
        keep = np.isfinite(distances)
        output[query[0][keep], query[1][keep]] = cores[seed][nearest[keep]]
    output[cores > 0] = cores[cores > 0]
    return output
