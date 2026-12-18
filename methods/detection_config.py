# -*- coding: utf-8 -*-
"""Image scale and magnetic detection thresholds.

Liu S.W.
"""

IMAGE_SIZE = 1024
REFERENCE_IMAGE_SIZE = 512
LINEAR_SCALE = IMAGE_SIZE / REFERENCE_IMAGE_SIZE
AREA_SCALE = LINEAR_SCALE ** 2
RSUN_PIX = IMAGE_SIZE / 2.2
GRAY_MID = 128
G_PER_GRAY = 500.0 / 127.5
RSUN_KM = 696000.0
PIX_MM = 2.2 * RSUN_KM / IMAGE_SIZE / 1000.0
PIX_AREA_CM2 = (PIX_MM * 1e8) ** 2
GRAY_UNIT_1E20 = G_PER_GRAY * PIX_AREA_CM2 / 1e20
CENTER_WEIGHT_FLOOR_GRAY = 2.0


def make_detection_config(weak_threshold, core_threshold, min_core_share,
                          min_opposite_evidence_share, recovery=False):
    """由界面参数生成严格或短缺口恢复检测配置。"""
    config = {
        "image_size": IMAGE_SIZE,
        "rsun_pix": RSUN_PIX,
        "gray_mid": GRAY_MID,
        "gray_unit_1e20": GRAY_UNIT_1E20,
        "weak_threshold": float(weak_threshold),
        "core_threshold": float(core_threshold),
        "gauss_sigma_pix": 1.2 * LINEAR_SCALE,
        "morph_kernel": 5,
        "min_core_pix": round(5 * AREA_SCALE),
        "max_core_span_pix": 80.0 * LINEAR_SCALE,
        "min_core_fill_ratio": 0.08,
        "max_grow_dist_pix": 18.0 * LINEAR_SCALE,
        "bipolar_pair_dist_pix": 40.0 * LINEAR_SCALE,
        "same_sign_attach_dist_pix": 12.0 * LINEAR_SCALE,
        "opposite_sign_attach_dist_pix": 22.0 * LINEAR_SCALE,
        "max_group_span_pix": 72.0 * LINEAR_SCALE,
        "group_merge_dist_pix": 20.0 * LINEAR_SCALE,
        "bipolar_group_merge_dist_pix": 14.0 * LINEAR_SCALE,
        "min_area_pix": round(40 * AREA_SCALE),
        "max_area_pix": round(12000 * AREA_SCALE),
        "max_region_bbox_span_pix": 140.0 * LINEAR_SCALE,
        "min_mean_gray": 5.0,
        "min_pole_core_pix": round(5 * AREA_SCALE),
        "pole_min_share": 0.04,
        "min_multipolar_flux_1e20": 0.8,
        "min_core_share": float(min_core_share),
        "min_complex_minority_share": float(min_opposite_evidence_share),
        "min_unipolar_flux_1e20": 5.0,
        "min_unipolar_core_area": round(20 * AREA_SCALE),
        "min_unipolar_core_flux": 500.0 * AREA_SCALE,
        "min_unipolar_dominance": 0.55,
        "saturation_low_gray": 1,
        "saturation_high_gray": 254,
        "center_weight_floor_gray": CENTER_WEIGHT_FLOOR_GRAY,
    }
    if recovery:
        config["core_threshold"] = max(15.0, float(core_threshold) - 9.0)
        config["min_core_share"] = max(0.05, float(min_core_share) - 0.04)
        config["min_complex_minority_share"] = 0.0
        config["min_unipolar_flux_1e20"] = 2.0
        config["min_unipolar_core_area"] = round(10 * AREA_SCALE)
        config["min_unipolar_core_flux"] = 250.0 * AREA_SCALE
    return config
