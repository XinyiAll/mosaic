# -*- coding: utf-8 -*-
"""
Script: gdal_mosaic.py
Author: xjy
Date: 2026-02-07
Description: 输出图像需要使用软件查看，结果没对齐
"""

import os
import cv2
import numpy as np
from osgeo import gdal

gdal.UseExceptions()

# ========================
# 参数配置
# ========================

ORB_FEATURES = 6000
MATCH_KEEP = 800
RANSAC_THRESH = 3.0
DOWNSAMPLE = 0.5
OVERLAP_BUFFER = 0.05  # 5%


# ========================
# ORB创建
# ========================
def create_orb():
    return cv2.ORB_create(
        nfeatures=ORB_FEATURES,
        scaleFactor=1.2,
        nlevels=8,
        fastThreshold=20
    )


# ========================
# 获取地理范围
# ========================
def get_extent(gt, w, h):
    minx = gt[0]
    maxy = gt[3]
    maxx = minx + w * gt[1]
    miny = maxy + h * gt[5]
    return minx, miny, maxx, maxy


# ========================
# 判断是否重叠
# ========================
def overlap(ext1, ext2):
    dx = (ext1[2] - ext1[0]) * OVERLAP_BUFFER
    dy = (ext1[3] - ext1[1]) * OVERLAP_BUFFER

    return not (
            ext1[2] + dx < ext2[0] or
            ext1[0] - dx > ext2[2] or
            ext1[3] + dy < ext2[1] or
            ext1[1] - dy > ext2[3]
    )


# ========================
# Geo -> Pixel
# ========================

def geo2pix(gt, x, y):
    px = int((x - gt[0]) / gt[1])
    py = int((y - gt[3]) / gt[5])
    return px, py


# ========================
# 读取重叠区域
# ========================

def read_overlap(ds1, ds2):
    gt1 = ds1.GetGeoTransform()
    gt2 = ds2.GetGeoTransform()

    ext1 = get_extent(gt1, ds1.RasterXSize, ds1.RasterYSize)
    ext2 = get_extent(gt2, ds2.RasterXSize, ds2.RasterYSize)

    inter = [
        max(ext1[0], ext2[0]),
        max(ext1[1], ext2[1]),
        min(ext1[2], ext2[2]),
        min(ext1[3], ext2[3])
    ]

    if inter[0] >= inter[2] or inter[1] >= inter[3]:
        return None, None

    x1, y1 = geo2pix(gt1, inter[0], inter[3])
    x2, y2 = geo2pix(gt1, inter[2], inter[1])

    xoff = min(x1, x2)
    yoff = min(y1, y2)
    xsize = abs(x2 - x1)
    ysize = abs(y2 - y1)

    img1 = ds1.ReadAsArray(xoff, yoff, xsize, ysize)

    x1, y1 = geo2pix(gt2, inter[0], inter[3])
    x2, y2 = geo2pix(gt2, inter[2], inter[1])

    img2 = ds2.ReadAsArray(min(x1, x2), min(y1, y2),
                           abs(x2 - x1), abs(y2 - y1))

    return img1, img2


# ========================
# 特征匹配
# ========================

def estimate_affine(img1, img2):
    if img1.ndim == 3:
        img1 = img1[0]
        img2 = img2[0]

    img1 = cv2.resize(img1, None, fx=DOWNSAMPLE, fy=DOWNSAMPLE)
    img2 = cv2.resize(img2, None, fx=DOWNSAMPLE, fy=DOWNSAMPLE)

    orb = create_orb()

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)

    if len(matches) < 20:
        return None

    matches = sorted(matches, key=lambda x: x.distance)[:MATCH_KEEP]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    M, _ = cv2.estimateAffine2D(
        pts2, pts1,
        ransacThreshold=RANSAC_THRESH
    )

    if M is not None:
        M[:, 2] /= DOWNSAMPLE

    return M


# ========================
# 计算整体范围
# ========================

def compute_mosaic_extent(datasets):
    exts = []
    for ds in datasets:
        gt = ds.GetGeoTransform()
        minx, miny, maxx, maxy = get_extent(
            gt, ds.RasterXSize, ds.RasterYSize
        )

        # 强制规范顺序
        minx, maxx = sorted([minx, maxx])
        miny, maxy = sorted([miny, maxy])

        exts.append((minx, miny, maxx, maxy))

    minx = min(e[0] for e in exts)
    miny = min(e[1] for e in exts)
    maxx = max(e[2] for e in exts)
    maxy = max(e[3] for e in exts)

    return minx, miny, maxx, maxy


# ========================
# 主拼接函数
# ========================

def mosaic(folder, out_path):
    files = [os.path.join(folder, f)
             for f in os.listdir(folder) if f.endswith(".tif")]
    # files = [os.path.join(folder, f)
    #          for f in reversed(os.listdir(folder)) if f.endswith(".tif")]

    datasets = [gdal.Open(f) for f in files]

    # ---------- 计算范围 ----------
    minx, miny, maxx, maxy = compute_mosaic_extent(datasets)

    gt0 = datasets[0].GetGeoTransform()
    res_x = abs(gt0[1])
    res_y = abs(gt0[5])

    width = int((maxx - minx) / res_x + 0.5)
    height = int((maxy - miny) / res_y + 0.5)

    if width <= 0 or height <= 0:
        raise ValueError(
            f"Invalid mosaic size: width={width}, height={height}"
        )

    driver = gdal.GetDriverByName("GTiff")
    print("Extent:", minx, miny, maxx, maxy)
    print("Resolution:", res_x, res_y)
    print("Output size:", width, height)

    out_ds = driver.Create(
        out_path,
        width,
        height,
        1,
        gdal.GDT_Byte,
        options=["BIGTIFF=YES", "TILED=YES", "COMPRESS=LZW"]
    )

    out_ds.SetGeoTransform((
        minx,
        res_x,
        0,
        maxy,
        0,
        -res_y
    ))

    out_ds.SetProjection(datasets[0].GetProjection())

    # ---------- 拼接 ----------
    for i, ds in enumerate(datasets):

        print("Processing:", files[i])

        # 与前一条带做匹配修正
        if i > 0:

            img1, img2 = read_overlap(datasets[i - 1], ds)

            if img1 is not None:
                M = estimate_affine(img1, img2)
                if M is not None:
                    print("Affine correction applied")

        # GDAL写入
        gdal.Warp(
            out_ds,
            ds,
            options=gdal.WarpOptions(
                resampleAlg="bilinear",
                multithread=True,
                warpMemoryLimit=512
            )
        )

    out_ds.FlushCache()
    print("Mosaic finished!")


# ========================
# 运行入口
# ========================

if __name__ == "__main__":
    mosaic(
        r"D:\Axjy\joint\data\005\img2",
        r"D:\Axjy\joint\data\005\out\gdal_mosaic_1.tif"
    )
