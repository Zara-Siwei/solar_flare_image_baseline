# -*- coding: utf-8 -*-
"""HMI 全日面视向磁图 FITS 转 1024×1024 标准 JPG。

Liu S.W.

CROTA2 接近 180° 时左右翻转，接近 0° 时上下翻转；翻转后根据
CRPIX1/2 平移日面中心。视场取 2.2 倍太阳半径，使用 RSUN_OBS 和
CDELT1 确定裁剪尺度。磁场显示范围为 -500 至 +500 G。
"""

import re
import warnings
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")          # 不弹窗，纯后台出图
import matplotlib.pyplot as plt
import cv2
import sunpy.map
from astropy.io import fits
from PIL import Image
from scipy.ndimage import zoom
from tqdm import tqdm

warnings.filterwarnings("ignore")

# =============================================================================
# 路径与参数（明文写在最前面，改这里即可）
# =============================================================================
IN_DIR = Path("fits2jpg/data")            # HMI 输入目录
OUT_DIR = Path("fits2jpg/output")           # JPG 输出目录
ERR_LOG = OUT_DIR / "转换失败记录.txt"                                            # 失败记录

MAG_VMIN = -500.0            # 磁图显示下限（Gauss）
MAG_VMAX = 500.0             # 磁图显示上限（Gauss）
OUT_SIZE = 1024              # 输出边长

# 文件名形如 hmi.m_720s.20100501_000000_TAI.1.magnetogram.fits，取其中的 8 位日期
DATE_PATTERN = re.compile(r"hmi\.m_720s\.(\d{8})", re.IGNORECASE)


# =============================================================================
# 灰度裁剪、日面中心裁剪和坐标变换
# =============================================================================
def hmi_normalization(imgdata, vmin, vmax):
    """把磁图数值裁剪到 [vmin, vmax] 显示区间。"""
    return np.clip(imgdata, vmin, vmax)


def img_cut(imgdata, origin_, target_):
    """从中心裁剪或补边，把正方形图像变成 target_ x target_，保证中心不偏移。"""
    center = (origin_ - 1) / 2
    if origin_ >= target_:
        start = int(round(center - (target_ - 1) / 2))
        return imgdata[start:start + target_, start:start + target_]
    else:
        expanded = np.full((target_, target_), np.nan)
        new_center = (target_ - 1) / 2
        start = int(round(new_center - (origin_ - 1) / 2))
        expanded[start:start + origin_, start:start + origin_] = imgdata
        return expanded


def draw_mag(imgdata, vmin, vmax, savepath):
    """核心：把 sunpy 磁图按 HMI 载荷规律摆正、居中、裁到 1.1 倍日面半径，存成 1024x1024 JPG。"""
    yfits, xfits = imgdata.data.shape
    xpix = ypix = OUT_SIZE
    img = imgdata.data.copy()

    # —— 作者已验证的翻转 + 中心换算（CROTA2>5 分两类）——
    if imgdata.meta["CROTA2"] > 5:
        img = np.flip(img, axis=1)                                   # 左右镜像
        x_center = xfits - 1 - imgdata.reference_pixel.x.value
        y_center = imgdata.reference_pixel.y.value
    else:
        img = np.flip(img, axis=0)                                   # 上下镜像
        x_center = imgdata.reference_pixel.x.value
        y_center = yfits - 1 - imgdata.reference_pixel.y.value

    img = hmi_normalization(img, vmin, vmax)

    # 把日面参考点平移整张图的正中心
    delt_x = (xfits - 1) / 2 - x_center
    delt_y = (yfits - 1) / 2 - y_center
    trans_matrix = np.float32([[1, 0, delt_x], [0, 1, delt_y]])
    img = cv2.warpAffine(img, trans_matrix, (xfits, yfits),
                         borderMode=cv2.BORDER_CONSTANT, borderValue=np.nan)

    # 按太阳视半径裁到 1.1 R_sun 再放大到 1024
    rsun_pixel = imgdata.meta["RSUN_OBS"] / imgdata.meta["CDELT1"]
    target_pixel = int(rsun_pixel * 1.1)
    img = img_cut(img, xfits, target_pixel * 2)
    img = zoom(img, (xpix / target_pixel / 2, xpix / target_pixel / 2), order=1)

    # 无边距灰度出图
    plt.figure(figsize=(xpix / 300, ypix / 300), dpi=300)
    plt.imshow(img, cmap=plt.get_cmap("gray"))
    plt.axis("off")
    plt.gca().set_axis_off()
    plt.subplots_adjust(top=1, bottom=0, right=1, left=0, hspace=0, wspace=0)
    plt.margins(0, 0)
    plt.savefig(savepath, bbox_inches="tight", pad_inches=0, dpi=300)
    plt.clf()
    plt.close("all")


def load_sunmap(fits_path):
    """读取本地 fits，取第一个含 2D 图像的扩展，包成 sunpy.map 返回。"""
    with fits.open(fits_path, memmap=False) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return sunpy.map.Map(hdu.data, hdu.header)
    raise ValueError("fits 里没有找到 2D 图像数据")


def collect_daily_files():
    """扫描输入目录，按日期归组，同一天若有多个版本取文件名最大的；返回 {日期: Path}。"""
    daily = {}
    for p in IN_DIR.glob("*.fits"):
        m = DATE_PATTERN.search(p.name)
        if not m:
            continue
        d = m.group(1)
        if d not in daily or p.name > daily[d].name:
            daily[d] = p
    return daily


# =============================================================================
# 主流程
# =============================================================================
def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 启动自检：删掉上次中断写坏了一半的 jpg（verify() 能读出来说明完好）
    n_bad = 0
    for p in OUT_DIR.glob("*_mag_HMI.jpg"):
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

    todo = [d for d in dates if not (OUT_DIR / f"{d}_mag_HMI.jpg").exists()]
    print(f"去掉已转过的，还剩 {len(todo)} 天待处理")

    n_fail = 0
    for date in tqdm(todo, desc="HMI 转换", ncols=80):
        src = daily[date]
        savepath = OUT_DIR / f"{date}_mag_HMI.jpg"
        tmp = OUT_DIR / f"{date}_mag_HMI_tmp.jpg"
        try:
            smap = load_sunmap(src)
            draw_mag(smap, MAG_VMIN, MAG_VMAX, str(tmp))
            Path(tmp).replace(savepath)          # 先写临时文件再改名，避免半个 jpg
        except Exception as e:
            n_fail += 1
            with ERR_LOG.open("a", encoding="utf-8") as f:
                f.write(f"{date}\t{src.name}\t{e}\n")
            for junk in (savepath, tmp):
                if junk.exists():
                    junk.unlink()

    print(f"\n完成！成功 {len(todo) - n_fail} 天，失败 {n_fail} 天")
    if n_fail:
        print(f"失败记录在：{ERR_LOG}")
    print(f"图片保存在：{OUT_DIR}")


try:
    main()
except KeyboardInterrupt:
    print("\n已手动中断，下次重跑会自动跳过已完成的。")
