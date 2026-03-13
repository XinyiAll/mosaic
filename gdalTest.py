# -*- coding: utf-8 -*-
"""
Script: gdalTest.py
Author: xjy
Date: 2026-02-02
Description: 各种.tif图像信息测试代码
"""


from osgeo import gdal
#
# # 打开图像文件
# dataset = gdal.Open(r'D:\Axjy\joint\WZ-7\CCD\2311_250315_093926_00019_01_007_0088_459_070200.tif')
#
# if dataset is not None:
#     print("=== 图像基本信息 ===")
#     print(f"文件大小: {dataset.RasterXSize} x {dataset.RasterYSize}")
#     print(f"波段数量: {dataset.RasterCount}")
#
#     # 获取地理信息
#     geotransform = dataset.GetGeoTransform()
#     print(f"地理变换: {geotransform}")
#
#     # 获取投影信息
#     projection = dataset.GetProjection()
#     print(f"投影信息: {projection}")
#
#     # 获取每个波段的信息
#     for i in range(1, dataset.RasterCount + 1):
#         band = dataset.GetRasterBand(i)
#         print(f"波段 {i} 信息:")
#         print(f"  数据类型: {band.DataType}")
#         print(f"  大小: {band.XSize} x {band.YSize}")
#
#     # 关闭数据集
#     dataset = None
# else:
#     print("无法打开图像文件")


# import sys
# print("Python版本:", sys.version)
# print("Python路径:", sys.executable)
#
# # 确保导入顺序正确
# try:
#     from osgeo import gdal
#     from osgeo import osr
#     from osgeo import ogr
#     print("GDAL导入成功")
# except ImportError as e:
#     print(f"导入失败: {e}")
#     import traceback
#     traceback.print_exc()
#
# import rasterio
# print(rasterio.__version__)
#
# """
# 检查tif文件的完整性
# """
# import os
# from osgeo import gdal
#
#
# def validate_tif_file(file_path):
#     """验证TIFF文件是否有效"""
#     try:
#         # 尝试打开文件
#         ds = gdal.Open(file_path)
#         if ds is None:
#             print(f"Cannot open {file_path}")
#             return False
#
#         # 检查基本信息
#         print(f"File: {file_path}")
#         print(f"Size: {ds.RasterXSize} x {ds.RasterYSize} x {ds.RasterCount}")
#         print(f"Projection: {ds.GetProjection()}")
#         print(f"GeoTransform: {ds.GetGeoTransform()}")
#
#         ds = None
#         return True
#
#     except Exception as e:
#         print(f"Validation error: {e}")
#         return False
#
# # 使用示例
# validate_tif_file(r"D:\Axjy\joint\data\WZ-7\CCD\out\fast_1.tif")
#
# """
# 按比例缩小文件
# """
# from osgeo import gdal, osr
import math
#
# import subprocess
#
#
# def resize_image_gdal(input_file, output_file, target_resolution=None, target_size=None):
#     """
#     使用GDAL缩放图像
#
#     Args:
#         input_file: 输入文件路径
#         output_file: 输出文件路径
#         target_resolution: 目标分辨率 [x_res, y_res] (使用-tr参数)
#         target_size: 目标尺寸 [width, height] (使用-ts参数)
#     """
#
#     if target_resolution and target_size:
#         raise ValueError("不能同时指定分辨率和尺寸")
#
#     cmd = ['gdalwarp']
#
#     if target_resolution:
#         cmd.extend(['-tr', str(target_resolution[0]), str(target_resolution[1])])
#     elif target_size:
#         cmd.extend(['-ts', str(target_size[0]), str(target_size[1])])
#
#     cmd.extend(['-r', 'bilinear'])  # 重采样方法
#     # 添加绕过地理参考检查的关键参数
#     cmd.extend(['--config', 'SRC_METHOD', 'NO_GEOTRANSFORM'])
#     cmd.extend([input_file, output_file])
#
#     print(f"执行命令: {' '.join(cmd)}")
#
#     try:
#         subprocess.run(cmd, check=True)
#         print(f"成功处理: {output_file}")
#     except subprocess.CalledProcessError as e:
#         print(f"处理失败: {e}")
#
#
# # 使用示例
# # 按分辨率缩小
# resize_image_gdal(r"D:\Axjy\joint\data\005\out\fast_1.tif", r"D:\Axjy\joint\data\005\out\fast_1_resize.tif", target_resolution=[0.1, 0.1])

# 按尺寸缩小
# resize_image_gdal(r"D:\Axjy\joint\data\005\out\fast_1.tif", r"D:\Axjy\joint\data\005\out\fast_1_resize.tif", target_size=[1000, 1000])

"""
检查文件完整性
"""
# import os
# import struct
#
#
# def check_tiff_integrity(tiff_path):
#     """检查TIFF文件完整性"""
#     try:
#         # 检查文件大小
#         file_size = os.path.getsize(tiff_path)
#         print(f"文件大小: {file_size} 字节")
#
#         # 检查TIFF标识符
#         with open(tiff_path, 'rb') as f:
#             header = f.read(4)
#             print(f"文件头: {header.hex()}")
#
#             # TIFF文件通常以II(小端)或MM(大端)开头
#             if header.startswith(b'II'):
#                 print("文件使用小端字节序")
#             elif header.startswith(b'MM'):
#                 print("文件使用大端字节序")
#             else:
#                 print("文件头格式异常")
#
#         return True
#     except Exception as e:
#         print(f"检查文件时出错: {e}")
#         return False
#
#
# # 检查您的文件
# check_tiff_integrity(r"D:\Axjy\joint\data\WZ-7\CCD\out\fast_1.tif")
#
#
# def analyze_tiff_structure(tiff_path):
#     """分析TIFF文件结构"""
#     try:
#         with open(tiff_path, 'rb') as f:
#             # 读取前几个字节
#             data = f.read(100)
#             print("文件前100字节:")
#             print(data.hex())
#
#             # 检查是否包含IFD（图像文件目录）
#             ifb_offset = struct.unpack('<I', data[4:8])[0]  # 小端读取偏移量
#             print(f"IFD偏移量: {ifb_offset}")
#
#     except Exception as e:
#         print(f"分析文件结构时出错: {e}")
#
#
# analyze_tiff_structure(r"D:\Axjy\joint\data\WZ-7\CCD\out\fast_1.tif")
#
# import cv2
# import numpy as np
#
#
# def regenerate_tiff_file(input_path, output_path):
#     """重新生成TIFF文件"""
#     try:
#         # 读取原始文件
#         img = cv2.imread(input_path)
#         if img is None:
#             print("无法读取原始文件")
#             return False
#
#         # 重新保存为标准TIFF格式
#         success = cv2.imwrite(output_path, img, [cv2.IMWRITE_TIFF_COMPRESSION, 1])
#
#         if success:
#             print(f"✅ 重新生成文件成功: {output_path}")
#             print(f"文件大小: {os.path.getsize(output_path)} 字节")
#             return True
#         else:
#             print("❌ 重新生成失败")
#             return False
#
#     except Exception as e:
#         print(f"重新生成过程中出错: {e}")
#         return False
#
#
# # 重新生成
# regenerate_tiff_file(
#     r"D:\Axjy\joint\data\WZ-7\CCD\out\fast_1.tif",
#     r"D:\Axjy\joint\data\WZ-7\CCD\out\fast_1_regen.tif"
# )

#
def read_tiff_metadata_info(tiff_path):
    """读取TIFF图像的详细元数据信息"""
    dataset = gdal.Open(tiff_path, gdal.GA_ReadOnly)
    if dataset is None:
        raise RuntimeError(f"无法打开文件: {tiff_path}")

    # 获取元数据
    metadata = dataset.GetMetadata()
    print("元数据:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")

    # 获取地理信息
    print("\n地理信息:")
    geotransform = dataset.GetGeoTransform()
    print(f"地理变换: {geotransform}")

    # 获取投影信息
    projection = dataset.GetProjection()
    print(f"投影: {projection}")

    # 读取波段的元数据
    for i in range(1, dataset.RasterCount + 1):
        band = dataset.GetRasterBand(i)
        band_metadata = band.GetMetadata()
        if band_metadata:
            print(f"\n波段 {i} 元数据:")
            for key, value in band_metadata.items():
                print(f"  {key}: {value}")

    dataset = None


# 使用示例
read_tiff_metadata_info(r'C:\xjy\mosaic\data\ODMDataRkzs\images\4002_211221_104132_00022_01_005_0088_036_070200.tif')

# from osgeo import gdal
# import subprocess
#
#
# def geotiff_to_exif(geotiff_path, output_path=None):
#     """
#     从GeoTIFF提取地理信息并写入EXIF
#     """
#     # 读取GeoTIFF
#     ds = gdal.Open(geotiff_path)
#     if ds is None:
#         print(f"无法打开文件: {geotiff_path}")
#         return
#
#     # 获取地理变换参数
#     gt = ds.GetGeoTransform()
#     if gt is None:
#         print("没有地理变换信息")
#         return
#
#     # 计算中心点坐标
#     cols = ds.RasterXSize
#     rows = ds.RasterYSize
#     center_x = gt[0] + (cols / 2) * gt[1] + (rows / 2) * gt[2]
#     center_y = gt[3] + (cols / 2) * gt[4] + (rows / 2) * gt[5]
#
#     print(f"图片中心点坐标: 经度={center_x}, 纬度={center_y}")
#
#     # 如果不指定输出路径，直接修改原文件需要谨慎
#     if output_path is None:
#         output_path = geotiff_path.replace('.tif', '_with_gps.tif')
#         import shutil
#         shutil.copy2(geotiff_path, output_path)
#
#     # 构建 exiftool 命令（使用绝对路径）
#     exiftool_cmd = [
#         r"C:\tools\exiftool-13.52_64\exiftool.exe",  # 确保路径正确
#         f"-GPSLatitude={center_y}",
#         f"-GPSLongitude={center_x}",
#         "-GPSLatitudeRef=N" if center_y > 0 else "-GPSLatitudeRef=S",
#         "-GPSLongitudeRef=E" if center_x > 0 else "-GPSLongitudeRef=W",
#         "-overwrite_original",
#         output_path
#     ]
#
#     try:
#         # 执行命令
#         result = subprocess.run(exiftool_cmd, capture_output=True, text=True, check=True, timeout=30)
#         print(f"exiftool 输出: {result.stdout}")
#         print(f"已生成带EXIF GPS的文件: {output_path}")
#     except subprocess.CalledProcessError as e:
#         print(f"exiftool 执行失败，错误码: {e.returncode}")
#         print(f"错误信息: {e.stderr}")
#     except Exception as e:
#         print(f"发生未知错误: {e}")
#
#     return output_path
#
#
# # 使用示例
# geotiff_to_exif(r"C:\xjy\mosaic\data\exifDataRkzs\4002_211221_104132_00022_01_005_0088_036_070200.tif")
