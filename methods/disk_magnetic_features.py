# -*- coding: utf-8 -*-
"""Strong-field interfaces, polarity mixing and magnetic morphology.

Liu S.W.
"""

from pathlib import Path
import ast

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt

from disk_forecast_config import (
    CONTACT_NEAR_MM, GRADIENT_QUANTILE, INTERFACE_HALF_WIDTH_MM,
    JPG_GAUSS_PER_GRAY, MIN_REGION_MU_PIXEL, MIXING_SCALE_MM,
    SOLAR_RADIUS_MM, STRONG_FIELD_G,
)
from research_config import GRAY_MID, NOAA_DIR, RADIUS, SIZE

cv2.setNumThreads(1)

CONTACT_FIELDS = [
    "log_interface_area", "log_near_interface_flux", "interface_flux_share",
    "opposite_contact_fraction", "opposite_mixing", "interface_gradient_q90",
    "strong_polarity_balance", "nearest_strong_gap_mm",
]


def strong_fields(gray, member, box):
    """找出达到有效视角和强场门槛的成员像素。"""
    field = (gray.astype(np.float32) - GRAY_MID) * JPG_GAUSS_PER_GRAY
    y0, x0, y1, x1 = box
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mu = np.sqrt(np.maximum(0.0, 1.0 - ((yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2) / RADIUS ** 2))
    valid = member & (mu >= MIN_REGION_MU_PIXEL)
    pos = valid & (field >= STRONG_FIELD_G)
    neg = valid & (field <= -STRONG_FIELD_G)
    return field, mu, valid, pos, neg


def magnetic_features(gray, member, box):
    """在已归属成员上判定强场。界面邻域只用于度量接触空间。"""
    field, mu, valid, pos, neg = strong_fields(gray, member, box)
    weight = np.abs(field)
    p, n = float(weight[pos].sum()), float(weight[neg].sum())
    features = dict.fromkeys(CONTACT_FIELDS, 0.0)
    features["nearest_strong_gap_mm"] = float("nan")
    features["interface_gradient_q90"] = float("nan")
    features["strong_polarity_balance"] = 2.0 * min(p, n) / max(1.0, p + n)
    if not pos.any() or not neg.any():
        return features

    # 用区域中位 μ 提供各向同性的长度近似，强度保留视向量。
    pixel_mm = SOLAR_RADIUS_MM / RADIUS
    scale = pixel_mm / np.sqrt(float(np.median(mu[valid])))
    to_pos = distance_transform_edt(~pos) * scale
    to_neg = distance_transform_edt(~neg) * scale
    features["nearest_strong_gap_mm"] = float(min(to_pos[neg].min(), to_neg[pos].min()))
    touching = (pos & (to_neg <= CONTACT_NEAR_MM)) | (neg & (to_pos <= CONTACT_NEAR_MM))
    features["opposite_contact_fraction"] = float(weight[touching].sum() / max(1.0, p + n))

    # 强场局地混合度按实际强场像素取样，极性单一的邻域得分接近零。
    sigma = MIXING_SCALE_MM / scale
    local_pos = cv2.GaussianBlur(np.where(pos, weight, 0), (0, 0), sigma)
    local_neg = cv2.GaussianBlur(np.where(neg, weight, 0), (0, 0), sigma)
    mix = 2.0 * np.minimum(local_pos, local_neg) / np.maximum(1.0, local_pos + local_neg)
    features["opposite_mixing"] = float(np.average(mix[pos | neg], weights=weight[pos | neg]))

    interface = (to_pos <= INTERFACE_HALF_WIDTH_MM) & (to_neg <= INTERFACE_HALF_WIDTH_MM) & (mu >= MIN_REGION_MU_PIXEL)
    if interface.any():
        near = (distance_transform_edt(~interface) * scale <= CONTACT_NEAR_MM) & valid
        flux = float(weight[near].sum())
        dx = cv2.Sobel(field, cv2.CV_32F, 1, 0, ksize=3)
        dy = cv2.Sobel(field, cv2.CV_32F, 0, 1, ksize=3)
        features.update(log_interface_area=float(np.log1p(np.sum(pixel_mm ** 2 / mu[interface]))),
                        log_near_interface_flux=float(np.log1p(flux * pixel_mm ** 2)),
                        interface_flux_share=flux / max(1.0, float(weight[valid].sum())),
                        interface_gradient_q90=float(np.quantile(np.hypot(dx, dy)[interface] / (8 * scale),
                                                                 GRADIENT_QUANTILE)))
    return features


def day_features(request, archive=NOAA_DIR):
    date, rows = request
    path = Path(archive) / date[:4] / date / "patches.npz"
    result = []
    with np.load(path, allow_pickle=False) as data:
        for row in rows:
            key = row["patch_id"]
            box = ast.literal_eval(row["bbox"])
            member = data[key + "_source"] > 0
            values = magnetic_features(data[key + "_gray"], member, box)
            result.append({"patch_id": key, **values})
    return result
