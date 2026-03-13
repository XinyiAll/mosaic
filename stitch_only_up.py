# -*- coding: utf-8 -*-
"""
Script: stitch_only_up.py
Author: xjy
Date: 2026-02-05
Description: 负责将输入文件夹中的多个图像进行拼接处理，输出一个带有 GDAL 地理信息的 .tif 文件。
该模块基于原始代码中提取的拼接逻辑，保留了 GDAL 支持和地理信息处理能力。
bug:速度慢，基本都是拼接失败
"""
import logging
import tempfile
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.transform import Affine
from osgeo import gdal  # type: ignore

logger = logging.getLogger(__name__)

# 设置 GDAL 异常处理
gdal.UseExceptions()

DEFAULT_STITCH_MAX_EDGE = 4096
STITCH_MAX_TOTAL_PIXELS = 80_000_000  # >80MP 会自动再降采样，防止 OOM
STITCH_TARGET_REG_RESOL = 0.4  # Mpx
STITCH_TARGET_SEAM_RESOL = 0.2  # Mpx
STITCH_TARGET_COMPOSITING_RESOL = 1.0  # Mpx


def load_image_with_limit(path: Path, max_long_edge: Optional[int]) -> np.ndarray:
    """使用 GDAL 读取影像，并在必要时缩放最长边以降低内存开销"""

    def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint8:
            return arr
        norm = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
        return norm.astype(np.uint8)

    try:
        ds = gdal.Open(str(path))
        if ds is None:
            raise ValueError(f"无法读取图像: {path}")

        # 检查是否有调色板
        band = ds.GetRasterBand(1)
        if band.GetColorTable() is not None:
            # 如果是调色板图像，强制转换为RGB
            translate_opts = {
                "format": "MEM",
                "rgbExpand": "rgb"  # 将调色板图像扩展为RGB
            }
        else:
            translate_opts = {"format": "MEM"}

        width, height = ds.RasterXSize, ds.RasterYSize
        long_edge = max(width, height)
        translate_opts = {"format": "MEM"}
        if max_long_edge and max_long_edge > 0 and long_edge > max_long_edge:
            scale = max_long_edge / float(long_edge)
            translate_opts.update({
                "width": max(1, int(width * scale)),
                "height": max(1, int(height * scale)),
                "resampleAlg": "bilinear",
            })
            logger.info("GDAL 缩放 %s: %s -> %s", path, (width, height),
                        (translate_opts["width"], translate_opts["height"]))
        mem_ds = gdal.Translate("", ds, options=gdal.TranslateOptions(**translate_opts))
        if mem_ds is None:
            raise ValueError(f"GDAL Translate 失败: {path}")
        arr = mem_ds.ReadAsArray()
        ds = None
        mem_ds = None

        # 处理多波段数据
        if arr.ndim == 2:
            # 单波段转三波段
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3:
            # 多波段转为标准格式 (H, W, C)
            arr = np.transpose(arr, (1, 2, 0))
        else:
            raise ValueError(f"不支持的波段数: {arr.shape}")

        arr = _normalize_to_uint8(arr)
        return arr
    except Exception as e:
        logger.warning("GDAL 读取失败，回退到 OpenCV: %s", e)
        try:
            mat = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if mat is None:
                raise ValueError(f"无法读取图像: {path}") from e
            if max_long_edge and max_long_edge > 0:
                h, w = mat.shape[:2]
                long_edge = max(h, w)
                if long_edge > max_long_edge:
                    scale = max_long_edge / float(long_edge)
                    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                    mat = cv2.resize(mat, new_size, interpolation=cv2.INTER_AREA)
                    logger.info("已按最长边 %.0f 像素缩放 %s -> %s", max_long_edge, (w, h), new_size)
            return mat
        except Exception as e2:
            logger.error(f"OpenCV 读取也失败: {e2}")
            raise


def stitch_images_in_folder(input_folder: Path, output_tif: Path, max_long_edge: Optional[int] = None):
    """
    拼接指定文件夹中的所有图像，生成一个带有地理信息的 .tif 文件。

    参数:
        input_folder (Path): 包含图像文件的文件夹路径
        output_tif (Path): 输出的 .tif 文件路径
        max_long_edge (int): 最大长边像素数，用于降采样防止内存溢出
    """
    if not max_long_edge or max_long_edge <= 0:
        max_long_edge = DEFAULT_STITCH_MAX_EDGE

    # 获取所有图像文件
    image_paths = list(input_folder.glob("*.[jJ][pP][gG]")) + \
                  list(input_folder.glob("*.[tT][iI][fF]")) + \
                  list(input_folder.glob("*.[tT][iI][fF][fF]"))

    if not image_paths:
        raise ValueError("输入文件夹中未找到任何图像文件")

    logger.info(f"找到 {len(image_paths)} 个图像文件: {image_paths}")

    # 加载图像
    mats = []
    valid_paths = []  # 记录有效路径
    for i, path in enumerate(image_paths):
        try:
            logger.info(f"正在加载第 {i + 1} 个图像: {path.name}")
            mat = load_image_with_limit(path, max_long_edge)
            logger.info(f"图像尺寸: {mat.shape}")
            # 检查图像是否有效
            if mat is not None and mat.size > 0:
                mats.append(mat)
                valid_paths.append(path)
            else:
                logger.warning(f"跳过无效图像: {path}")
        except Exception as e:
            logger.error(f"加载图像失败 {path}: {e}")
            continue

    if len(mats) < 2:
        raise ValueError(f"至少需要2张有效图像才能拼接，当前只有{len(mats)}张")

    total_pixels = sum(mat.shape[0] * mat.shape[1] for mat in mats)
    logger.info(f"总像素数: {total_pixels}")

    if total_pixels > STITCH_MAX_TOTAL_PIXELS:
        scale = (STITCH_MAX_TOTAL_PIXELS / float(total_pixels)) ** 0.5
        scaled = []
        for mat in mats:
            h, w = mat.shape[:2]
            nw = max(512, int(w * scale))
            nh = max(512, int(h * scale))
            scaled.append(cv2.resize(mat, (nw, nh), interpolation=cv2.INTER_AREA))
        logger.warning(
            "拼接输入总像素过大，自动降采样: total_pixels=%d -> %d, scale=%.3f",
            total_pixels,
            sum(m.shape[0] * m.shape[1] for m in scaled),
            scale,
        )
        mats = scaled

    # 创建拼接器并执行拼接
    stitcher = cv2.Stitcher_create()

    # 设置较低的置信度阈值，增加拼接成功率
    try:
        stitcher.setPanoConfidenceThresh(0.3)  # 降低阈值
    except AttributeError:
        pass
    # stitcher.setPanoConfidenceThresh(0.6)

    # 设置参数
    try:
        stitcher.setRegistrationResol(STITCH_TARGET_REG_RESOL)
        stitcher.setSeamEstimationResol(STITCH_TARGET_SEAM_RESOL)
        stitcher.setCompositingResol(STITCH_TARGET_COMPOSITING_RESOL)
    except AttributeError:
        pass

    # 启用波前校正
    try:
        stitcher.setWaveCorrection(True)
    except AttributeError:
        pass

    # 执行拼接
    logger.info("开始拼接...")
    status, pano = stitcher.stitch(mats)

    logger.info(f"拼接状态码: {status}")

    if status != cv2.Stitcher_OK:
        # 尝试不同的配置
        logger.warning("首次拼接失败，尝试使用默认配置...")
        stitcher_default = cv2.Stitcher_create()
        stitcher_default.setPanoConfidenceThresh(0.1)  # 更低的阈值
        status2, pano2 = stitcher_default.stitch(mats)

        if status2 != cv2.Stitcher_OK:
            logger.warning("默认配置也失败，尝试其他模式...")
            # 尝试使用全景模式
            try:
                stitcher_panorama = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
                stitcher_panorama.setPanoConfidenceThresh(0.1)
                status3, pano3 = stitcher_panorama.stitch(mats)

                if status3 == cv2.Stitcher_OK and pano3 is not None:
                    pano = pano3
                    status = status3
                else:
                    raise RuntimeError(f"所有拼接尝试都失败了, status={status}, status2={status2}, status3={status3}")
            except:
                raise RuntimeError(f"拼接失败, status={status}, status2={status2}")
            # raise RuntimeError(f"拼接失败, status={status}, status2={status2}")
        else:
            pano = pano2
            status = status2

    if pano is None or pano.size == 0:
        raise RuntimeError("拼接结果为空")

    logger.info(f"拼接成功，结果尺寸: {pano.shape}")

    # 保存拼接后的图像为临时 JPEG 文件
    with tempfile.TemporaryDirectory() as tmp:
        temp_jpg = Path(tmp) / "temp_stitch.jpg"
        cv2.imwrite(str(temp_jpg), pano)

        # 使用 rasterio 将拼接结果转换为带有地理信息的 tif 文件
        # 首先打开第一张图像获取地理信息
        try:
            first_img = rasterio.open(image_paths[0])
            meta = first_img.meta.copy()
            meta.update({
                "height": pano.shape[0],
                "width": pano.shape[1],
                "dtype": "uint8",
                "count": 3,
                "compress": "lzw"  # 添加压缩以减小文件大小
            })

            # 写入输出 tif 文件
            with rasterio.open(output_tif, "w", **meta) as dst:
                dst.write(pano.transpose((2, 0, 1)))  # 转换通道顺序

            first_img.close()
            logger.info(f"拼接完成，输出文件: {output_tif}")

        except Exception as e:
            logger.error(f"写入 GeoTIFF 失败: {e}")
            # 如果写入失败，创建简单的 GeoTIFF
            logger.info("创建简单 GeoTIFF...")
            simple_meta = {
                'driver': 'GTiff',
                'dtype': 'uint8',
                'nodata': None,
                'width': pano.shape[1],
                'height': pano.shape[0],
                'count': 3,
                'crs': 'EPSG:4326',  # 默认坐标系
                'transform': Affine(1, 0, 0, 0, 1, 0),  # 默认变换
                'compress': 'lzw'
            }

            with rasterio.open(output_tif, "w", **simple_meta) as dst:
                dst.write(pano.transpose((2, 0, 1)))

    return output_tif


# 示例调用方式：
if __name__ == "__main__":
    try:
        result = stitch_images_in_folder(
            Path(r"D:\Axjy\joint\data\WZ-7\CCD\img"),
            Path(r"D:\Axjy\joint\data\WZ-7\CCD\out\stitchResult-1.tif")
        )
        print(f"拼接完成: {result}")
    except Exception as e:
        print(f"错误: {e}")
