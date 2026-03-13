# -*- coding: utf-8 -*-
"""
Script: gdal_mosaic_2.py
Author: xjy
Date: 2026-02-07
Description: 若能使用特征匹配就特征匹配，否则使用原始地理信息
程序运行速度很快，输出图像需要使用软件查看，结果没对齐
"""

import os
import cv2
import numpy as np
from osgeo import gdal

gdal.UseExceptions()


# =========================
# 基础工具
# =========================

def open_ds(path):
    ds = gdal.Open(path)
    if ds is None:
        raise RuntimeError(f"Cannot open {path}")
    return ds


def get_extent(ds):
    gt = ds.GetGeoTransform()
    w, h = ds.RasterXSize, ds.RasterYSize
    xmin = gt[0]
    ymax = gt[3]
    xmax = xmin + w * gt[1]
    ymin = ymax + h * gt[5]

    # 确保正确的边界框
    xmin = min(xmin, xmax)
    xmax = max(xmin, xmax)
    ymin = min(ymin, ymax)
    ymax = max(ymin, ymax)
    return xmin, ymin, xmax, ymax


def get_resolution(ds):
    gt = ds.GetGeoTransform()
    return abs(gt[1]), abs(gt[5])


def sort_strips_by_geo(files):
    items = []
    for f in files:
        ds = open_ds(f)
        xmin, ymin, xmax, ymax = get_extent(ds)
        items.append((f, ymax, xmin))  # 先北后西
    items.sort(key=lambda x: (x[1], x[2]))
    return [i[0] for i in items]


# =========================
# 重采样到统一分辨率（关键）
# =========================

def resample_to_target(ds, res_x, res_y):
    xmin, ymin, xmax, ymax = get_extent(ds)
    width = int((xmax - xmin) / res_x)
    height = int((ymax - ymin) / res_y)

    mem_ds = gdal.GetDriverByName("MEM").Create(
        "", width, height, 1, gdal.GDT_Byte
    )
    mem_ds.SetGeoTransform((xmin, res_x, 0, ymax, 0, -res_y))
    mem_ds.SetProjection(ds.GetProjection())

    gdal.Warp(
        mem_ds,
        ds,
        format="MEM",
        xRes=res_x,
        yRes=res_y,
        resampleAlg=gdal.GRA_Bilinear
    )
    return mem_ds


# =========================
# ORB + RANSAC（失败可回退）
# =========================

def estimate_affine(img1, img2):
    orb = cv2.ORB_create(
        nfeatures=4000,
        scaleFactor=1.2,
        nlevels=8
    )

    kp1, des1 = orb.detectAndCompute(img1, None)
    kp2, des2 = orb.detectAndCompute(img2, None)

    if des1 is None or des2 is None:
        return None

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 30:
        return None

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good])
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good])

    M, mask = cv2.estimateAffine2D(
        src_pts,
        dst_pts,
        None,
        cv2.RANSAC,
        3.0
    )
    return M


# =========================
# 安全写入（防越界）
# =========================

def safe_write(band, img, xoff, yoff):
    h, w = img.shape
    out_w = band.XSize
    out_h = band.YSize

    x0 = max(0, xoff)
    y0 = max(0, yoff)
    x1 = min(out_w, xoff + w)
    y1 = min(out_h, yoff + h)

    if x0 >= x1 or y0 >= y1:
        return

    ix0 = x0 - xoff
    iy0 = y0 - yoff

    band.WriteArray(
        img[iy0:iy0 + (y1 - y0),
        ix0:ix0 + (x1 - x0)],
        x0,
        y0
    )


# =========================
# 主拼接流程
# =========================

def mosaic(input_dir, output_tif):
    files = [
        os.path.join(input_dir, f)
        for f in os.listdir(input_dir)
        if f.lower().endswith(".tif")
    ]

    files = sort_strips_by_geo(files)
    dss = [open_ds(f) for f in files]

    # 统一目标分辨率
    res_x = np.median([get_resolution(ds)[0] for ds in dss])
    res_y = np.median([get_resolution(ds)[1] for ds in dss])
    print(f"Target resolution: {res_x}, {res_y}")

    # 输出范围
    exts = [get_extent(ds) for ds in dss]
    xmin = min(e[0] for e in exts)
    ymin = min(e[1] for e in exts)
    xmax = max(e[2] for e in exts)
    ymax = max(e[3] for e in exts)

    width = int((xmax - xmin) / res_x)
    height = int((ymax - ymin) / res_y)

    drv = gdal.GetDriverByName("GTiff")
    out_ds = drv.Create(
        output_tif,
        width,
        height,
        1,
        gdal.GDT_Byte,
        options=[
            "BIGTIFF=YES",
            "COMPRESS=LZW",
            "TILED=YES"
        ]
    )

    out_gt = (xmin, res_x, 0, ymax, 0, -res_y)
    out_ds.SetGeoTransform(out_gt)
    out_ds.SetProjection(dss[0].GetProjection())
    out_band = out_ds.GetRasterBand(1)
    out_band.Fill(0)

    prev_img = None
    prev_gt = None

    for idx, ds in enumerate(dss):
        print(f"Processing strip {idx + 1}/{len(dss)}")

        rds = resample_to_target(ds, res_x, res_y)
        img = rds.ReadAsArray().astype(np.uint8)
        gt = rds.GetGeoTransform()

        # 特征修正（失败自动回退）
        if prev_img is not None:
            M = estimate_affine(prev_img, img)
            if M is not None:
                dx = M[0, 2] * res_x
                dy = M[1, 2] * res_y
                gt = (
                    gt[0] - dx,
                    gt[1],
                    gt[2],
                    gt[3] - dy,
                    gt[4],
                    gt[5]
                )
            else:
                print("  ⚠ 特征匹配失败，使用原始地理位置")

        xoff = int((gt[0] - xmin) / res_x)
        yoff = int((ymax - gt[3]) / res_y)

        safe_write(out_band, img, xoff, yoff)

        prev_img = img
        prev_gt = gt

    out_band.FlushCache()
    out_ds = None
    print("Mosaic finished.")


# =========================
# 入口
# =========================

if __name__ == "__main__":
    mosaic(
        r"D:\Axjy\joint\data\005",
        r"D:\Axjy\joint\data\005\out\gdal_mosaic_2_1.tif"
    )
