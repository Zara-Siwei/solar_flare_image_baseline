# -*- coding: utf-8 -*-
"""Solar disk geometry, Carrington coordinates and differential rotation.

Liu S.W.
"""

# ==================== CONFIG ====================
# 用户确认每张日图均对应当日 00:00 UTC。
DEFAULT_OBSERVATION_HOUR_UTC = 0.0
# HARP 文献使用的纬度相关旋转率，单位为度/日。
HARP_ROTATION_BASE_DEG_DAY = 13.6144
HARP_ROTATION_LAT_COEFF = 2.2
PATCH_EDGE_SAMPLE_COUNT = 25
PATCH_LIMB_SAMPLE_COUNT = 1440
PATCH_LIMB_RADIUS_FRACTION = 0.999999
# ================================================

import math
from datetime import datetime, timedelta, timezone

import numpy as np
from astropy.time import Time
from sunpy.coordinates import sun


EPHEMERIS_CACHE = {}


def wrap_180(angle):
    """把经度约束到 [-180, 180)。"""
    return (angle + 180.0) % 360.0 - 180.0


def wrap_360(angle):
    """把经度约束到 [0, 360)。"""
    return angle % 360.0


def date_to_datetime(date_text, observation_hour_utc):
    """把 YYYYMMDD 和 UTC 小时合成时区明确的时刻。"""
    base = datetime.strptime(date_text, "%Y%m%d").replace(tzinfo=timezone.utc)
    return base + timedelta(hours=observation_hour_utc)


def days_between(first_date, second_date):
    """返回两个日期之间的日数。"""
    first = datetime.strptime(first_date, "%Y%m%d")
    second = datetime.strptime(second_date, "%Y%m%d")
    return (second - first).total_seconds() / 86400.0


def add_days(date_text, day_count):
    """在 YYYYMMDD 日期上增减整数日，并保持同一字符串格式。"""
    date_value = datetime.strptime(date_text, "%Y%m%d")
    return (date_value + timedelta(days=int(day_count))).strftime("%Y%m%d")


def solar_ephemeris(date_text, observation_hour_utc):
    """返回当日的 B0 和中央子午线 Carrington 经度 L0。"""
    key = (date_text, float(observation_hour_utc))
    if key not in EPHEMERIS_CACHE:
        time_value = Time(date_to_datetime(date_text, observation_hour_utc))
        EPHEMERIS_CACHE[key] = {
            "b0_deg": float(sun.B0(time_value).deg),
            "l0_deg": float(sun.L0(time_value).deg),
        }
    return dict(EPHEMERIS_CACHE[key])


def rotation_rate_deg_day(latitude_deg):
    """按 HARP 使用的简化律返回纬度相关旋转率。"""
    sine = math.sin(math.radians(latitude_deg))
    return HARP_ROTATION_BASE_DEG_DAY - HARP_ROTATION_LAT_COEFF * sine ** 2


def pixel_to_heliographic(x, y, image_size, rsun_pix, b0_deg, l0_deg):
    """将规整日面像素反投影为 Stonyhurst 与 Carrington 坐标。"""
    x_norm = (x - image_size / 2.0) / rsun_pix
    y_norm = (image_size / 2.0 - y) / rsun_pix
    radius_sq = x_norm ** 2 + y_norm ** 2
    if radius_sq >= 1.0:
        return None
    z_norm = math.sqrt(max(0.0, 1.0 - radius_sq))
    b0_rad = math.radians(b0_deg)
    sin_lat = y_norm * math.cos(b0_rad) + z_norm * math.sin(b0_rad)
    latitude = math.degrees(math.asin(max(-1.0, min(1.0, sin_lat))))
    central_component = z_norm * math.cos(b0_rad) - y_norm * math.sin(b0_rad)
    stonyhurst = math.degrees(math.atan2(x_norm, central_component))
    carrington = wrap_360(l0_deg + stonyhurst)
    return {
        "stonyhurst_lon_deg": stonyhurst,
        "carrington_lon_deg": carrington,
        "latitude_deg": latitude,
        "mu": z_norm,
    }


def pixels_to_heliographic(cols, rows, image_size, rsun_pix, b0_deg, l0_deg):
    """向量化转换成员像素，日面外点用 valid=False 标记。"""
    x_norm = (np.asarray(cols, dtype=float) - image_size / 2.0) / rsun_pix
    y_norm = (image_size / 2.0 - np.asarray(rows, dtype=float)) / rsun_pix
    radius_sq = x_norm ** 2 + y_norm ** 2
    valid = radius_sq < 1.0
    z_norm = np.sqrt(np.maximum(0.0, 1.0 - radius_sq))
    b0_rad = math.radians(b0_deg)
    sin_lat = y_norm * math.cos(b0_rad) + z_norm * math.sin(b0_rad)
    latitude = np.degrees(np.arcsin(np.clip(sin_lat, -1.0, 1.0)))
    central_component = z_norm * math.cos(b0_rad) - y_norm * math.sin(b0_rad)
    stonyhurst = np.degrees(np.arctan2(x_norm, central_component))
    carrington = np.mod(l0_deg + stonyhurst, 360.0)
    return carrington, latitude, valid


def heliographic_to_pixel(carrington_lon_deg, latitude_deg, image_size,
                          rsun_pix, b0_deg, l0_deg):
    """将 Carrington 坐标投影回当日规整日面图。"""
    stonyhurst = wrap_180(carrington_lon_deg - l0_deg)
    lon_rad = math.radians(stonyhurst)
    lat_rad = math.radians(latitude_deg)
    b0_rad = math.radians(b0_deg)
    x_norm = math.cos(lat_rad) * math.sin(lon_rad)
    y_norm = (
        math.sin(lat_rad) * math.cos(b0_rad)
        - math.cos(lat_rad) * math.cos(lon_rad) * math.sin(b0_rad)
    )
    z_norm = (
        math.sin(lat_rad) * math.sin(b0_rad)
        + math.cos(lat_rad) * math.cos(lon_rad) * math.cos(b0_rad)
    )
    if z_norm <= 0:
        return None
    return (
        image_size / 2.0 + rsun_pix * x_norm,
        image_size / 2.0 - rsun_pix * y_norm,
    )


def predict_carrington(last_region, target_ephemeris, delta_days):
    """用 HARP 旋转律把上一次中心外推到目标日。"""
    rotation = rotation_rate_deg_day(last_region["latitude_deg"])
    predicted_stonyhurst = wrap_180(
        last_region["stonyhurst_lon_deg"] + rotation * delta_days
    )
    return wrap_360(target_ephemeris["l0_deg"] + predicted_stonyhurst)


def local_angular_distance(first_lon, first_lat, second_lon, second_lat):
    """在局部切平面上返回两个日面点的近似角距离。"""
    mean_lat = math.radians((first_lat + second_lat) / 2.0)
    delta_lon = wrap_180(second_lon - first_lon) * math.cos(mean_lat)
    delta_lat = second_lat - first_lat
    return math.hypot(delta_lon, delta_lat)


def backrotate_carrington(carrington_lon, date_text, reference_date,
                          latitude_deg, ephemeris_by_date):
    """将一次观测的 Carrington 经度回推到轨迹参考日。"""
    delta_days = days_between(reference_date, date_text)
    rotation = rotation_rate_deg_day(latitude_deg)
    l0_delta = wrap_180(
        ephemeris_by_date[date_text]["l0_deg"]
        - ephemeris_by_date[reference_date]["l0_deg"]
    )
    correction = rotation * delta_days + l0_delta
    return wrap_360(carrington_lon - correction)


def advance_reference_carrington(reference_lon, reference_date, target_date,
                                  latitude_deg, ephemeris_by_date):
    """将轨迹参考经度推进到目标日。"""
    delta_days = days_between(reference_date, target_date)
    rotation = rotation_rate_deg_day(latitude_deg)
    l0_delta = wrap_180(
        ephemeris_by_date[target_date]["l0_deg"]
        - ephemeris_by_date[reference_date]["l0_deg"]
    )
    return wrap_360(reference_lon + rotation * delta_days + l0_delta)


def circular_median(longitudes):
    """返回一组 0–360 度经度的稳健中值。"""
    if not longitudes:
        return float("nan")
    radians = np.radians(longitudes)
    center = math.degrees(math.atan2(np.sin(radians).mean(), np.cos(radians).mean()))
    unwrapped = [center + wrap_180(value - center) for value in longitudes]
    return wrap_360(float(np.median(unwrapped)))


def patch_polygon(track_carrington_lon, track_latitude, half_width_deg,
                  half_height_deg, image_size, rsun_pix, b0_deg, l0_deg):
    """投影球面边界并补上可见日缘弧；部分越出日缘不能整框消失。"""
    longitude_steps = np.linspace(
        -half_width_deg, half_width_deg, PATCH_EDGE_SAMPLE_COUNT
    )
    latitude_steps = np.linspace(
        -half_height_deg, half_height_deg, PATCH_EDGE_SAMPLE_COUNT
    )
    offsets = []
    offsets.extend((value, -half_height_deg) for value in longitude_steps)
    offsets.extend((half_width_deg, value) for value in latitude_steps[1:])
    offsets.extend(
        (value, half_height_deg) for value in longitude_steps[-2::-1]
    )
    offsets.extend(
        (-half_width_deg, value) for value in latitude_steps[-2:0:-1]
    )
    points = []
    for lon_offset, lat_offset in offsets:
        point = heliographic_to_pixel(
            wrap_360(track_carrington_lon + lon_offset),
            max(-89.0, min(89.0, track_latitude + lat_offset)),
            image_size,
            rsun_pix,
            b0_deg,
            l0_deg,
        )
        if point is not None:
            points.append(point)
    angles = np.linspace(0, 2 * math.pi, PATCH_LIMB_SAMPLE_COUNT, endpoint=False)
    x_norm = PATCH_LIMB_RADIUS_FRACTION * np.cos(angles)
    y_norm = PATCH_LIMB_RADIUS_FRACTION * np.sin(angles)
    limb_x = image_size / 2.0 + rsun_pix * x_norm
    limb_y = image_size / 2.0 - rsun_pix * y_norm
    longitudes, latitudes, valid = pixels_to_heliographic(
        limb_x, limb_y, image_size, rsun_pix, b0_deg, l0_deg
    )
    inside = valid & (np.abs((longitudes - track_carrington_lon + 180) % 360 - 180) <= half_width_deg)
    inside &= np.abs(latitudes - track_latitude) <= half_height_deg
    points.extend(zip(limb_x[inside].tolist(), limb_y[inside].tolist()))
    if len(points) < 3:
        return []
    if np.any(inside):
        center_x = float(np.mean([point[0] for point in points]))
        center_y = float(np.mean([point[1] for point in points]))
        points.sort(key=lambda point: math.atan2(point[1] - center_y, point[0] - center_x))
    return points
