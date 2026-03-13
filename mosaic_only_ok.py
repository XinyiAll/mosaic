# -*- coding: utf-8 -*-
"""
Script: mosaic_only_ok.py
Author: xjy
Date: 2026-02-03
Description: 通过“有效 footprint 掩码”来避免白边干扰，先重投影再拼接，保证输出影像只有真实成像区域被写入。
1. 对每个输入影像提取“有效成像区域”（footprint，排除白边/无效区）。
2. 将所有影像按统一坐标系重投影后拼接成一个大图。
3. 只在 footprint 区域内写入像素，避免白边覆盖或重复覆盖。

2D-SAR-Strip 数据效果不错 速度也很快
"""
import numpy as np
import cv2
import rasterio
from scipy.ndimage import binary_fill_holes
from pathlib import Path
from rasterio.transform import Affine
from rasterio.warp import reproject
from rasterio.enums import Resampling


def extract_valid_footprint(
        src: rasterio.io.DatasetReader,
        white_threshold: int = 248,
        close_kernel_size: int = 1,
):
    """
    提取影像的有效成像区域（footprint）
    输入一个 rasterio 影像对象，输出其“有效区域”掩码（0/1）。
    """
    data = src.read().astype(np.float32)

    # 多波段转灰度
    if data.shape[0] > 1:
        gray = np.mean(data, axis=0)
    else:
        gray = data[0]

    # 如果像素值接近白色（>=250），视为无效边缘
    valid = gray < white_threshold

    # # 形态学闭运算（关键：消除斜边台阶）
    # # 闭运算(先膨胀再腐蚀)用来连接断裂区域、填补小裂缝.消除斜边的小锯齿或空洞
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (close_kernel_size, close_kernel_size)
    )
    valid = cv2.morphologyEx(
        valid.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel
    ).astype(bool)
    # 填补内部孔洞 把闭合区域内部的空洞填满，保证 footprint 连贯。
    valid = binary_fill_holes(valid)

    # 输出 0/1 二值 mask。
    return valid.astype(np.uint8)

"""
将输入文件夹中的多张影像重投影到统一坐标系后，按有效区域（footprint）拼接成一幅大图，避免无效区域覆盖或重复写入。
"""
def mosaic_with_footprint(
        input_folder: Path,
        output_tif: Path,
        target_crs: str,
        nodata: int = 0,
):
    image_paths = list(input_folder.glob("*.tif"))
    if not image_paths:
        raise RuntimeError("未找到影像")

    datasets = []
    for p in image_paths:
        src = rasterio.open(p)
        footprint = extract_valid_footprint(src)

        # 保存数据(原始数据 footprint 坐标边界 transform CRS)
        datasets.append(
            {
                "src": src,
                "data": src.read(),
                "footprint": footprint,
                "bounds": src.bounds,
                "transform": src.transform,
                "crs": src.crs,
            }
        )

    # ---- 计算全局范围 ----得到全局包络（所有影像覆盖的最大范围）。
    min_x = min(d["bounds"].left for d in datasets)
    min_y = min(d["bounds"].bottom for d in datasets)
    max_x = max(d["bounds"].right for d in datasets)
    max_y = max(d["bounds"].top for d in datasets)

    # 计算输出影像尺寸(假设所有影像分辨率一致,px_w/px_h来源于参考影像)
    ref = datasets[0]["src"]
    px_w = ref.transform.a
    px_h = ref.transform.e
    width = int(np.ceil((max_x - min_x) / abs(px_w)))
    height = int(np.ceil((max_y - min_y) / abs(px_h)))

    # 构建输出 transform 用于输出影像地理定位。
    out_transform = Affine(px_w, 0, min_x, 0, px_h, max_y)

    bands = ref.count
    dtype = ref.dtypes[0]

    # mosaic: 拼接结果; filled: 已经写过的像素掩码
    mosaic = np.full((bands, height, width), np.nan, dtype=np.float32)
    filled = np.zeros((height, width), dtype=bool)

    # ---- 核心：只在 footprint 内写像素 ----
    # 关键点：每幅影像先重投影到统一坐标系; footprint 也同步重投影; 
    # 只在 footprint == 1 且还没填过的区域写入; 避免重复覆盖，优先写入最先处理的影像
    for d in datasets:
        temp_img = np.zeros_like(mosaic)
        temp_mask = np.zeros((height, width), dtype=np.uint8)
        reproject(
            d["data"],
            temp_img,
            src_transform=d["transform"],
            src_crs=d["crs"],
            dst_transform=out_transform,
            dst_crs=target_crs,
            resampling=Resampling.bilinear,
        )
        reproject(
            d["footprint"],
            temp_mask,
            src_transform=d["transform"],
            src_crs=d["crs"],
            dst_transform=out_transform,
            dst_crs=target_crs,
            resampling=Resampling.nearest,
        )
        write_mask = (temp_mask == 1) & (~filled)
        mosaic[:, write_mask] = temp_img[:, write_mask]
        filled[write_mask] = True

    # 写出结果 把结果保存为 GeoTIFF。
    meta = ref.meta.copy()
    meta["nodata"] = np.nan
    meta.update(
        {
            "height": height,
            "width": width,
            "transform": out_transform,
            "crs": target_crs,
            "nodata": nodata,
            "compress": "lzw",
        }
    )

    with rasterio.open(output_tif, "w", **meta) as dst:
        dst.write(mosaic)

    print(f"footprint 镶嵌完成：{output_tif}")


if __name__ == "__main__":
    # 目标坐标系：WGS84
    mosaic_with_footprint(
        input_folder=Path(r"C:\xjy\mosaic\data\GA2-stitch-data"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_only_ok_GA2-stitch-data_1.tif"),
        target_crs="EPSG:4326",
    )
