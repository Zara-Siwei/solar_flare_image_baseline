# -*- coding: utf-8 -*-
"""MDI 全日面视向磁图 FITS 转 1024×1024 标准 JPG。

Liu S.W.

CROTA2 接近 0° 或 180° 时使用相应的无损翻转，中间角度则重投影。
CRPIX1/2 指示参考像素，CDELT1/2 为角秒/像素，RSUN_OBS 为太阳视半径。
保留半径 1.1 倍的视场，统一为北朝上、日面居中的标准图。
"""

import re
import warnings
from pathlib import Path

import numpy as np
import cv2
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import zoom
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# 路径与参数（明文写在最前面，改这里即可）
# =============================================================================
IN_DIR = Path("fits2jpg/data")          # MDI 输入目录
OUT_DIR = Path("fits2jpg/output")            # JPG 输出目录
ERR_LOG = OUT_DIR / "转换失败记录.txt"

MAG_VMIN = -500.0          # 磁图显示下限（Gauss），与 HMI 保持一致
MAG_VMAX = 500.0           # 磁图显示上限（Gauss）
OUT_SIZE = 1024            # 输出边长
RSUN_PAD = 1.1             # 视场半径 = 1.1 倍太阳半径，和 HMI 一样
FLIP_TOL_DEG = 5.0         # CROTA2 距 0°/180° 在此容差内 → 用无损翻转；否则用旋转
MIN_FINITE = 0.05          # 有效像素占比低于此值认为是空数据，跳过

# 文件名形如 mdi.fd_m_96m_lev182.19960415_000000_TAI.data.fits，取 8 位日期
DATE_PATTERN = re.compile(r"lev182\.(\d{8})", re.IGNORECASE)


# =============================================================================
# 公共小工具
# =============================================================================
def img_cut(imgdata, origin_, target_):
    """从中心裁剪或补边成 target_ x target_，保证中心不偏移（和 HMI 脚本一致）。"""
    center = (origin_ - 1) / 2
    if origin_ >= target_:
        start = int(round(center - (target_ - 1) / 2))
        return imgdata[start:start + target_, start:start + target_]
    expanded = np.full((target_, target_), np.nan)
    new_center = (target_ - 1) / 2
    start = int(round(new_center - (origin_ - 1) / 2))
    expanded[start:start + origin_, start:start + origin_] = imgdata
    return expanded


def load_image(fits_path):
    """取第一个含 2D 图像的扩展，返回 (data, header)。"""
    with fits.open(fits_path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return np.asarray(hdu.data, "float32"), hdu.header
    raise ValueError("fits 里没有找到 2D 图像数据")


def normalize_crota2(crota):
    """把 CROTA2 折算到 [-180, 180]。"""
    if crota is None:
        return None
    return (float(crota) + 180.0) % 360.0 - 180.0


# =============================================================================
# 第 1、2 层：贴近 0° / 极近 180° —— 无损翻转 + 平移到中心（零插值误差）
# =============================================================================
def flip_and_center(data, header, mode):
    """mode='updown'(CROTA2≈0, 上下翻) 或 'leftright'(CROTA2≈180, 左右翻)。
    返回 1024x1024、日面严格居中、视场 1.1 R_sun 的数组。逻辑与 HMI 脚本同构。"""
    h, w = data.shape
    img = data.copy()
    ref_x = header["CRPIX1"] - 1.0          # 日面中心（0-indexed），即 X0
    ref_y = header["CRPIX2"] - 1.0          # 即 Y0

    if mode == "leftright":
        img = np.flip(img, axis=1)          # 左右镜像
        x_center = (w - 1) - ref_x
        y_center = ref_y
    else:
        img = np.flip(img, axis=0)          # 上下镜像
        x_center = ref_x
        y_center = (h - 1) - ref_y

    img = np.clip(img, MAG_VMIN, MAG_VMAX)
    # 平移把日面中心搬到整张图正中心
    trans = np.float32([[1, 0, (w - 1) / 2 - x_center], [0, 1, (h - 1) / 2 - y_center]])
    img = cv2.warpAffine(img, trans, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)
    # 按太阳视半径裁到 1.1 R_sun 再放大到 OUT_SIZE
    target_pixel = int(header["RSUN_OBS"] / header["CDELT1"] * RSUN_PAD)
    img = img_cut(img, w, target_pixel * 2)
    img = zoom(img, (OUT_SIZE / target_pixel / 2, OUT_SIZE / target_pixel / 2), order=1)
    return img[:OUT_SIZE, :OUT_SIZE]


# =============================================================================
# 第 3 层：中间角度 —— 用 WCS 逐像素重映射旋转（把任意 CROTA2 摆正并精确对中）
#   说明：这里直接用 astropy 的底层 wcs_pix2world / wcs_world2pix（不经过 sunpy 高层
#   坐标系，避免“缺 observer”报错），再交给 cv2.remap 采样，结果与翻转路径同帧。
# =============================================================================
def build_target_wcs(rsun_arcsec):
    """构造与 HMI 输出帧逐像素一致的目标网格 WCS（单位：度）。
    CD=[[+s,0],[0,-s]] → 列增 HPLN 增、行增纬度减（北朝上），crval=(0,0) 落在网格正中。"""
    s_deg = (RSUN_PAD * rsun_arcsec) / (OUT_SIZE / 2) / 3600.0
    t = WCS(naxis=2)
    t.wcs.crpix = [OUT_SIZE / 2 + 0.5, OUT_SIZE / 2 + 0.5]
    t.wcs.crval = [0.0, 0.0]
    t.wcs.ctype = ["HPLN-TAN", "HPLT-TAN"]
    t.wcs.cd = np.array([[s_deg, 0.0], [0.0, -s_deg]])
    return t


def reproject_to_target(data, header):
    """把原图按 WCS 重映射到目标网格，返回 (out, 有效掩码)，形状 OUT_SIZE x OUT_SIZE。
    关键：源图里的 NaN（盘外/缺测）也要重投影出去，落到目标里再标回 NaN，避免被填成 0 变灰。"""
    src = WCS(header)
    target = build_target_wcs(header["RSUN_OBS"])
    yy, xx = np.meshgrid(np.arange(OUT_SIZE), np.arange(OUT_SIZE), indexing="ij")  # xx=列, yy=行
    wlon, wlat = target.wcs_pix2world(xx.ravel(), yy.ravel(), 0)     # 目标像素 → 天球坐标(度)
    src_x, src_y = src.wcs_world2pix(wlon, wlat, 0)                  # 天球坐标 → 原图像素
    map_x = src_x.reshape(OUT_SIZE, OUT_SIZE).astype("float32")
    map_y = src_y.reshape(OUT_SIZE, OUT_SIZE).astype("float32")

    # 数据本身：NaN 先填 0 供采样，稍后用有效性掩码把盘外/缺测标回 NaN
    filled = np.nan_to_num(data, nan=0.0)
    out = cv2.remap(filled, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    # 有效性掩码：把“源是否为有效数据”当成一张图一起重映射，采样值低于 0.5 视为无效
    valid_src = np.isfinite(data).astype("float32")
    valid_out = cv2.remap(valid_src, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    finite = valid_out >= 0.5
    out[~finite] = np.nan                              # 盘外背景与盘内缺测 → NaN（后续涂白）
    return out, finite


# =============================================================================
# 主转换：按 CROTA2 分层调度
# =============================================================================
def mdi_to_array(data, header):
    """先判空，再按 CROTA2 选翻转或旋转，返回 1024x1024 数组。"""
    # 空数据（全 NaN）直接判失败，坏 CRPIX 的早期文件就是这种
    if np.mean(np.isfinite(data)) < MIN_FINITE:
        raise ValueError("空数据（有效像素过少）")

    c = normalize_crota2(header.get("CROTA2"))
    if c is None:
        c = 0.0

    if abs(c) <= FLIP_TOL_DEG:                       # 第 1 层：贴近 0° → 上下翻
        return flip_and_center(data, header, "updown")
    if abs(abs(c) - 180.0) <= FLIP_TOL_DEG:          # 第 2 层：极近 180° → 左右翻
        return flip_and_center(data, header, "leftright")
    # 第 3 层：中间角度 → 重投影旋转
    out, footprint = reproject_to_target(data, header)
    if footprint is not None and np.mean(footprint) < MIN_FINITE:
        raise ValueError("重投影有效像素过少")
    return out


def save_gray_jpg(arr, savepath):
    """[-500,500] 线性映射到 0~255 存 JPG；所有 NaN（盘外背景 + 盘内缺失像素）一律涂纯白。

    盘外背景在原始 MDI/HMI 里就是 NaN，HMI 脚本靠 matplotlib 把 NaN 渲染成白底；
    这里直接 NaN→255，既还原白底，又让盘内的缺测像素显示为白色。
    """
    arr = np.asarray(arr, dtype="float64")
    nan_mask = ~np.isfinite(arr)                          # NaN/Inf 位置（盘外 + 盘内缺测）
    filled = np.clip(np.nan_to_num(arr, nan=0.0), MAG_VMIN, MAG_VMAX)
    gray = ((filled - MAG_VMIN) / (MAG_VMAX - MAG_VMIN) * 255.0).astype("uint8")
    gray[nan_mask] = 255                                  # 背景与缺测 → 纯白
    rgb = np.stack([gray, gray, gray], axis=-1)           # 三通道灰度，和 HMI 输出一致
    tmp = savepath.with_name(savepath.stem + "_tmp.jpg")
    Image.fromarray(rgb, mode="RGB").save(tmp, quality=95)
    tmp.replace(savepath)                 # 先写临时再改名，避免半个 jpg


def collect_daily_files():
    """扫描输入目录，按日期归组，同一天多版本取文件名最大者；返回 {日期: Path}。"""
    daily = {}
    for p in IN_DIR.glob("*.fits"):
        m = DATE_PATTERN.search(p.name)
        if not m:
            continue
        d = m.group(1)
        if d not in daily or p.name > daily[d].name:
            daily[d] = p
    return daily


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    n_bad = 0
    for p in OUT_DIR.glob("*_mag_MDI.jpg"):
        try:
            with Image.open(p) as im:
                im.verify()
        except Exception:
            p.unlink()
            n_bad += 1
    if n_bad:
        print(f"清理了 {n_bad} 个损坏文件")

    daily = collect_daily_files()
    dates = sorted(daily.keys())
    print(f"输入目录：{IN_DIR}")
    print(f"共 {len(dates)} 天：{dates[0] if dates else '无'} ~ {dates[-1] if dates else '无'}")

    todo = [d for d in dates if not (OUT_DIR / f"{d}_mag_MDI.jpg").exists()]
    print(f"去掉已转过的，还剩 {len(todo)} 天待处理")

    n_fail = 0
    for date in tqdm(todo, desc="MDI 转换", ncols=80):
        src = daily[date]
        savepath = OUT_DIR / f"{date}_mag_MDI.jpg"
        try:
            data, header = load_image(src)
            arr = mdi_to_array(data, header)
            save_gray_jpg(arr, savepath)
        except Exception as e:
            n_fail += 1
            with ERR_LOG.open("a", encoding="utf-8") as f:
                f.write(f"{date}\t{src.name}\t{e}\n")
            if savepath.exists():
                savepath.unlink()

    print(f"\n完成！成功 {len(todo) - n_fail} 天，跳过/失败 {n_fail} 天")
    if n_fail:
        print(f"失败记录在：{ERR_LOG}")
    print(f"图片保存在：{OUT_DIR}")


try:
    main()
except KeyboardInterrupt:
    print("\n已手动中断，下次重跑会自动跳过已完成的。")
