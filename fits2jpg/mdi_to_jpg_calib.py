# -*- coding: utf-8 -*-
"""Convert MDI FITS magnetograms to standardized, HMI-matched JPEGs.

Liu S.W.

After geometric registration, apply a sign-preserving quantile mapping to
the line-of-sight field amplitude. The global curve fitted from overlapping
MDI and HMI observations is used by default to avoid limb amplification.
The calibrated field is then clipped and quantized using the same display
range as HMI.
"""

# ==================== CONFIG ====================
from pathlib import Path

IN_DIR = Path("fits2jpg/data")
OUT_DIR = Path("fits2jpg/output")
CALIB_JSON = Path("fits2jpg/calib_curve.json")
ERR_LOG = OUT_DIR / "mdi_calibration_errors.txt"

OUT_SIZE = 1024
MAG_VMIN = -500.0
MAG_VMAX = 500.0
RSUN_PAD = 1.1
FLIP_TOL_DEG = 5.0
MIN_FINITE = 0.05
JPEG_QUALITY = 95
USE_MU_RINGS = False
PROD_MU_MIN = 0.45
# ================================================

import json
import re
import warnings

import cv2
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import zoom
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")
DATE_PATTERN = re.compile(r"lev182\.(\d{8})", re.IGNORECASE)


def load_curve(path=CALIB_JSON, use_rings=USE_MU_RINGS, prod_mu_min=PROD_MU_MIN):
    """Read the global map, with optional reliable mu-ring maps."""
    data = json.loads(path.read_text(encoding="utf-8"))
    rings = []
    if use_rings:
        for ring in data.get("mu_rings", []):
            x = ring.get("knots_x") or ring.get("knot_x")
            y = ring.get("knots_y") or ring.get("knot_y")
            mu_mid = float(ring["mu_mid"])
            if x and y and mu_mid + 1e-9 >= prod_mu_min:
                rings.append((mu_mid, np.asarray(x, "float64"), np.asarray(y, "float64")))
        rings.sort(key=lambda item: item[0])
    return np.asarray(data["knots_x"], "float64"), np.asarray(data["knots_y"], "float64"), rings


def mu_grid(size):
    """Calculate cos(center-to-limb angle) on the standardized disk."""
    yy, xx = np.mgrid[0:size, 0:size]
    radius = (size / 2) / RSUN_PAD
    rr = np.hypot(xx - (size - 1) / 2, yy - (size - 1) / 2) / radius
    return np.sqrt(np.clip(1.0 - np.clip(rr, 0, 1)**2, 0, 1)).astype("float32")


def map_amplitude(amplitude, mu, curve):
    """Interpolate the amplitude maps between adjacent mu-ring centers."""
    global_x, global_y, rings = curve
    if not rings:
        return np.interp(amplitude, global_x, global_y)
    centers = np.array([ring[0] for ring in rings])
    result = np.empty_like(amplitude)
    low = mu <= centers[0]
    high = mu >= centers[-1]
    if low.any():
        result[low] = np.interp(amplitude[low], rings[0][1], rings[0][2])
    if high.any():
        result[high] = np.interp(amplitude[high], rings[-1][1], rings[-1][2])
    middle = ~(low | high)
    if middle.any():
        index = np.clip(np.searchsorted(centers, mu[middle]) - 1, 0, len(rings) - 2)
        fraction = (mu[middle] - centers[index]) / (centers[index + 1] - centers[index])
        values = amplitude[middle]
        left = np.empty(len(values))
        right = np.empty(len(values))
        for j in range(len(rings) - 1):
            selected = index == j
            if selected.any():
                left[selected] = np.interp(values[selected], rings[j][1], rings[j][2])
                right[selected] = np.interp(values[selected], rings[j + 1][1], rings[j + 1][2])
        result[middle] = (1 - fraction) * left + fraction * right
    return result


def apply_calibration(array, curve, mu):
    """Map |B| and restore its sign, preserving invalid pixels."""
    result = np.asarray(array, "float64").copy()
    valid = np.isfinite(result)
    result[valid] = np.sign(result[valid]) * map_amplitude(
        np.abs(result[valid]), mu[valid].astype("float64"), curve)
    return result


def img_cut(array, original_size, target_size):
    """Crop or pad about the image center."""
    center = (original_size - 1) / 2
    if original_size >= target_size:
        start = int(round(center - (target_size - 1) / 2))
        return array[start:start + target_size, start:start + target_size]
    expanded = np.full((target_size, target_size), np.nan)
    start = int(round((target_size - 1) / 2 - center))
    expanded[start:start + original_size, start:start + original_size] = array
    return expanded


def load_image(path):
    """Return the first two-dimensional FITS image and its header."""
    with fits.open(path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, "float32"), hdu.header
    raise ValueError("No two-dimensional FITS image")


def flip_and_center(data, header, mode):
    """Use the near-zero or near-180 degree CROTA2 orientation."""
    h, w = data.shape
    ref_x = header["CRPIX1"] - 1.0
    ref_y = header["CRPIX2"] - 1.0
    if mode == "leftright":
        image = np.flip(data, axis=1)
        x_center, y_center = (w - 1) - ref_x, ref_y
    else:
        image = np.flip(data, axis=0)
        x_center, y_center = ref_x, (h - 1) - ref_y

    # Center the solar disk and retain a field width of 2.2 solar radii.
    shift = np.float32([[1, 0, (w - 1) / 2 - x_center], [0, 1, (h - 1) / 2 - y_center]])
    image = cv2.warpAffine(image, shift, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    target_pixel = int(header["RSUN_OBS"] / header["CDELT1"] * RSUN_PAD)
    image = img_cut(image, w, target_pixel * 2)
    factor = OUT_SIZE / target_pixel / 2
    return zoom(image, (factor, factor), order=1)[:OUT_SIZE, :OUT_SIZE]


def build_target_wcs(rsun_arcsec):
    """Construct the north-up, centered grid used for both instruments."""
    scale = RSUN_PAD * rsun_arcsec / (OUT_SIZE / 2) / 3600.0
    target = WCS(naxis=2)
    target.wcs.crpix = [OUT_SIZE / 2 + 0.5, OUT_SIZE / 2 + 0.5]
    target.wcs.crval = [0.0, 0.0]
    target.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    target.wcs.cd = np.array([[scale, 0.0], [0.0, -scale]])
    return target


def reproject_to_target(data, header):
    """Reproject arbitrary CROTA2 orientations and retain the validity mask."""
    source = WCS(header)
    target = build_target_wcs(header["RSUN_OBS"])
    yy, xx = np.meshgrid(np.arange(OUT_SIZE), np.arange(OUT_SIZE), indexing="ij")
    lon, lat = target.wcs_pix2world(xx.ravel(), yy.ravel(), 0)
    src_x, src_y = source.wcs_world2pix(lon, lat, 0)
    map_x = src_x.reshape(OUT_SIZE, OUT_SIZE).astype("float32")
    map_y = src_y.reshape(OUT_SIZE, OUT_SIZE).astype("float32")
    filled = np.nan_to_num(data, nan=0.0)
    image = cv2.remap(filled, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid_src = np.isfinite(data).astype("float32")
    valid_out = cv2.remap(valid_src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    valid = valid_out >= 0.5
    image[~valid] = np.nan
    if np.mean(valid) < MIN_FINITE:
        raise ValueError("Insufficient valid pixels after reprojection")
    return image


def mdi_to_array(data, header):
    """Register the original floating-point field before amplitude mapping."""
    if np.mean(np.isfinite(data)) < MIN_FINITE:
        raise ValueError("Insufficient valid FITS pixels")
    crota = header.get("CROTA2")
    angle = (float(crota) + 180.0) % 360.0 - 180.0 if crota is not None else 0.0
    if abs(angle) <= FLIP_TOL_DEG:
        return flip_and_center(data, header, "updown")
    if abs(abs(angle) - 180.0) <= FLIP_TOL_DEG:
        return flip_and_center(data, header, "leftright")
    return reproject_to_target(data, header)


def save_gray_jpg(array, path):
    """Clip the calibrated field and write an RGB grayscale JPEG."""
    array = np.asarray(array, dtype="float64")
    invalid = ~np.isfinite(array)
    filled = np.clip(np.nan_to_num(array, nan=0.0), MAG_VMIN, MAG_VMAX)
    gray = ((filled - MAG_VMIN) / (MAG_VMAX - MAG_VMIN) * 255.0).astype("uint8")
    gray[invalid] = 255
    rgb = np.stack([gray, gray, gray], axis=-1)
    temporary = path.with_name(path.stem + "_tmp.jpg")
    Image.fromarray(rgb, mode="RGB").save(temporary, quality=JPEG_QUALITY)
    temporary.replace(path)


def collect_daily_files():
    """Select one FITS file per date."""
    daily = {}
    for path in IN_DIR.glob("*.fits"):
        match = DATE_PATTERN.search(path.name)
        if match:
            date = match.group(1)
            if date not in daily or path.name > daily[date].name:
                daily[date] = path
    return daily


OUT_DIR.mkdir(parents=True, exist_ok=True)
curve = load_curve()
mu = mu_grid(OUT_SIZE)
daily = collect_daily_files()
print(f"{len(daily)} MDI observation dates; {len(curve[2])} calibration rings.")
failed = 0
written = 0
for date in tqdm(sorted(daily), desc="Calibrating MDI", ncols=80):
    destination = OUT_DIR / f"{date}_mag_MDI_calib.jpg"
    if destination.exists():
        try:
            with Image.open(destination) as image:
                image.verify()
            continue
        except (OSError, ValueError):
            pass
    try:
        data, header = load_image(daily[date])
        registered = mdi_to_array(data, header)
        save_gray_jpg(apply_calibration(registered, curve, mu), destination)
        written += 1
    except Exception as error:
        failed += 1
        with ERR_LOG.open("a", encoding="utf-8") as handle:
            handle.write(f"{date}\t{daily[date].name}\t{error}\n")
print(f"Written: {written}; failed: {failed}. Output: {OUT_DIR}")
