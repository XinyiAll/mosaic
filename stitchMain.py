# -*- coding: utf-8 -*-
"""
UpdateBy: 武大算法 2026.02.02

Script: stitchMain.py
Author: xjy
Date: 2026-02-09
Description:将输出图像添加地理信息 生成的图像需软件查看
"""
from __future__ import print_function

import cv2 as cv
import numpy as np
from stitchArgs import *
import os, sys
import datetime
from easydict import EasyDict as edict
import csv
# import createMetadata
# from easydict import EasyDict as ed
import shutil
from osgeo import gdal, osr


def wkt_to_epsg(wkt_string):
    """将WKT投影字符串转换为EPSG代码"""
    srs = osr.SpatialReference()
    srs.ImportFromWkt(wkt_string)

    # 尝试获取EPSG代码
    epsg_code = srs.GetAuthorityCode(None)
    if epsg_code:
        return f"EPSG:{epsg_code}"
    else:
        # 如果无法获取EPSG，返回WKT
        return wkt_string


def read_geo_info(result, ref_tif):
    ds = gdal.Open(ref_tif, gdal.GA_ReadOnly)

    print("原始参考图像尺寸:", ds.RasterXSize, "x", ds.RasterYSize)
    if ds is None:
        raise RuntimeError("无法读取参考影像地理信息")

    geotrans = ds.GetGeoTransform()
    proj = ds.GetProjection()
    nodata = ds.GetRasterBand(1).GetNoDataValue()
    print("原始参考图像geotrans:", {geotrans})
    print(f"  Projection: {proj}")

    # 如果尺寸不匹配，重新计算geotrans
    if len(result.shape) == 3:
        height, width, bands = result.shape
    else:
        height, width = result.shape
        bands = 1

    # 重新计算合理的geotrans（基于参考图像）
    if ds.RasterXSize == width and ds.RasterYSize == height:
        # 尺寸匹配，直接使用参考图像的geotrans
        final_geotrans = geotrans
    else:
        # 尺寸不匹配，需要重新计算
        # 这里假设使用相同的地理坐标系统
        x_min = geotrans[0]
        y_max = geotrans[3]
        pixel_width = abs(geotrans[1])  # 绝对值
        pixel_height = abs(geotrans[5])  # 绝对值

        final_geotrans = [x_min, pixel_width, 0, y_max, 0, -pixel_height]

    # 确保结果图像数据类型正确
    if result.dtype != np.uint8:
        # 归一化到0-255范围
        if result.max() > result.min():
            result_normalized = ((result - result.min()) / (result.max() - result.min()) * 255)
        else:
            result_normalized = result
        result_uint8 = result_normalized.astype(np.uint8)
    else:
        result_uint8 = result

    srs = osr.SpatialReference()
    srs.ImportFromWkt(proj)

    final_proj = wkt_to_epsg(proj)  # 转换为EPSG格式
    print(f"转换后的proj: {final_proj}")

    print("最终使用的地理信息:")
    print(f"  Final GeoTransform: {final_geotrans}")
    print(f"  Final Projection: {final_proj}")

    ds = None
    return final_geotrans, final_proj, nodata


def write_geotiff(out_path, img, geotrans, proj, nodata=None):
    h, w = img.shape[:2]
    bands = 1 if img.ndim == 2 else img.shape[2]

    driver = gdal.GetDriverByName("GTiff")
    ds = driver.Create(
        out_path,
        w, h, bands,
        gdal.GDT_Byte,
        options=[
            "TILED=YES",
            "COMPRESS=LZW",
            "BIGTIFF=YES"
        ]
    )

    ds.SetGeoTransform(geotrans)
    ds.SetProjection(proj)

    if bands == 1:
        band = ds.GetRasterBand(1)
        band.WriteArray(img)
        if nodata is not None:
            band.SetNoDataValue(nodata)
    else:
        for i in range(bands):
            band = ds.GetRasterBand(i + 1)
            band.WriteArray(img[:, :, i])
            if nodata is not None:
                band.SetNoDataValue(nodata)

    ds.FlushCache()
    ds = None


def standardize_to_uint8(data):
    # 找到最小值和最大值
    min_val = np.min(data)
    max_val = np.max(data)

    if max_val > min_val:
        # 标准化到0-255
        normalized = (data - min_val) / (max_val - min_val) * 255
    else:
        normalized = np.zeros_like(data)

    return normalized.astype(np.uint8)


def generate_stiching_file(source_file, target_folder, target_filename):
    # 复制文件到目标文件夹
    shutil.copy2(source_file, target_folder)

    # 获取源文件的文件名
    file_name = os.path.basename(source_file)

    # 生成目标文件的路径
    # target_file = os.path.join(target_folder, txt_filename)

    # 重命名文件
    try:
        os.rename(os.path.join(target_folder, os.path.basename(source_file)), target_filename)
    except WindowsError:
        os.remove(target_filename)
        os.rename(os.path.join(target_folder, os.path.basename(source_file)), target_filename)


def get_info(tif_file):
    # 从tif文件中获取周期好、条带号、任务号等信息
    info_list = tif_file.split('_')
    info = (info_list[0], info_list[3], info_list[4], info_list[5])
    return info
    pass


def get_matcher(args):
    try_cuda = args.try_cuda
    matcher_type = args.matcher
    if args.match_conf is None:
        if args.features == 'orb':
            match_conf = 0.3
        else:
            match_conf = 0.35
    else:
        match_conf = args.match_conf
    range_width = args.rangewidth
    if matcher_type == "affine":
        # 匹配特征点，生成匹配关系图
        matcher = cv.detail_AffineBestOf2NearestMatcher(False, try_cuda, match_conf)
    elif range_width == -1:
        matcher = cv.detail.BestOf2NearestMatcher_create(try_cuda, match_conf)
    else:
        matcher = cv.detail.BestOf2NearestRangeMatcher_create(range_width, try_cuda, match_conf)
    return matcher


def get_compensator(args):
    expos_comp_type = EXPOS_COMP_CHOICES[args.expos_comp]
    expos_comp_nr_feeds = args.expos_comp_nr_feeds
    expos_comp_block_size = args.expos_comp_block_size
    # expos_comp_nr_filtering = args.expos_comp_nr_filtering
    if expos_comp_type == cv.detail.ExposureCompensator_CHANNELS:
        compensator = cv.detail_ChannelsCompensator(expos_comp_nr_feeds)
        print('com1')
        # compensator.setNrGainsFilteringIterations(expos_comp_nr_filtering)
    elif expos_comp_type == cv.detail.ExposureCompensator_CHANNELS_BLOCKS:
        compensator = cv.detail_BlocksChannelsCompensator(
            expos_comp_block_size, expos_comp_block_size,
            expos_comp_nr_feeds
        )
        print('com2')
        # compensator.setNrGainsFilteringIterations(expos_comp_nr_filtering)
    else:
        compensator = cv.detail.ExposureCompensator_createDefault(expos_comp_type)
        print('com3')
    return compensator


def get_args(configPath):
    args = edict()
    args.try_cuda = False
    args.work_megapix = float(0.6)
    args.features = 'sift'  # 使用SIFT特征检测
    args.matcher = 'affine'  # 使用仿射变换匹配器
    args.estimator = 'homography'  # 使用单应性变换估计
    args.match_conf = float(0.3)
    args.conf_thresh = float(0.8)
    args.ba = 'ray'
    args.ba_refine_mask = 'xxxxx'
    args.wave_correct = 'no'
    args.save_graph = None  # 不保存图像连接图   args.save_graph = "image_connections.txt"
    args.warp = 'no'
    args.seam_megapix = float(0.1)
    args.seam = 'gc_color'
    args.compose_megapix = float(-1)
    args.expos_comp = 'gain_blocks'
    args.expos_comp_nr_feeds = np.int32(1)
    args.expos_comp_nr_filtering = float(2)
    args.expos_comp_block_size = np.int32(32)
    args.blend = 'multiband'
    args.blend_strength = np.int32(5)
    args.output = 'result.jpg'
    args.timelapse = None
    args.rangewidth = int(-1)

    # my args 原始图像 → CLAHE增强 → 高斯模糊 → 遮罩检测 → 特征提取 → 拼接
    args.try_preprocessing = True
    args.clahe_cliplimit = float(3.0)
    args.clahe_tilegridsize = int(10)
    args.gaussianblur_ksize = int(5)
    args.detect_mask = True
    args.overlap_w = float(0.3)
    args.overlap_h = float(0.3)
    # my args

    with open(configPath, 'r') as fconfig:
        lines = csv.reader(fconfig)
        for i, line in enumerate(lines):  # enumerate()同时获取行号和行内容
            if line:
                try:
                    argname, argvalue = line[0].split(':')
                    argname = argname.replace(' ', '')
                    argvalue = argvalue.replace(' ', '')
                    if argname == 'try_cuda' or argname == 'detect_mask' or argname == 'try_clahe' or argname == 'try_gauss':
                        if argvalue == 'True':
                            args[argname] = True
                        else:
                            args[argname] = False
                        continue
                    if argname == 'work_megapix' or argname == 'match_conf' or argname == 'conf_thresh' or argname == 'seam_megapix' or argname == 'compose_megapix' or argname == 'expos_comp_nr_filtering' or argname == 'clahe_cliplimit' or argname == 'overlap_w' or argname == 'overlap_h':
                        args[argname] = float(argvalue)
                        continue
                    if argname == 'features' or argname == 'matcher' or argname == 'estimator' or argname == 'ba' or argname == 'ba_refine_mask' or argname == 'wave_correct' or argname == 'warp' or argname == 'seam' or argname == 'expos_comp' or argname == 'blend' or argname == 'output':
                        args[argname] = argvalue
                        continue
                    if argname == 'save_graph' or argname == 'timelapse':
                        args[argname] = None
                        continue
                    if argname == 'expos_comp_nr_feeds' or argname == 'expos_comp_block_size' or argname == 'blend_strength':
                        args[argname] = np.int32(argvalue)
                        continue
                    if argname == 'rangewidth' or argname == 'clahe_tilegridsize' or argname == 'gaussianblur_ksize':
                        args[argname] = int(argvalue)
                except:
                    try:
                        return argname
                    except:
                        # return 'config error'
                        return '参数文件错误'
    return args


def stitchMain(imgFiles, result_path, configPath):
    args = get_args(configPath)
    if isinstance(args, str):
        # error_msg = 'Stitch config error: ' + args
        error_msg = '拼接参数错误: ' + args
        return -1, 0, error_msg

    img_names = imgFiles

    work_megapix = args.work_megapix
    seam_megapix = args.seam_megapix
    compose_megapix = args.compose_megapix
    conf_thresh = args.conf_thresh
    ba_refine_mask = args.ba_refine_mask
    wave_correct = WAVE_CORRECT_CHOICES[args.wave_correct]
    if args.save_graph is None:
        save_graph = False
    else:
        save_graph = True
    warp_type = args.warp
    blend_type = args.blend
    blend_strength = args.blend_strength
    result_name = args.output
    if args.timelapse is not None:
        timelapse = True
        if args.timelapse == "as_is":
            timelapse_type = cv.detail.Timelapser_AS_IS
        elif args.timelapse == "crop":
            timelapse_type = cv.detail.Timelapser_CROP
        else:
            # return -1, 'Bad timelapse method'
            return -1, 0, 'timelapse方法错误'
    else:
        timelapse = False
    finder = FEATURES_FIND_CHOICES[args.features]()
    seam_work_aspect = 1
    full_img_sizes = []
    features = []
    images = []
    # is_work_scale_set = False  # 该变量每次重计算，还是只需要一次？
    # is_seam_scale_set = False
    is_compose_scale_set = False
    for name in img_names:
        is_work_scale_set = False
        is_seam_scale_set = False
        # 1. 读取图像
        full_img = cv.imdecode(np.fromfile(name, dtype=np.uint8), cv.IMREAD_COLOR)
        # full_img = cv.imread(cv.samples.findFile(name))
        if full_img is None:
            # error_msg = 'Cannot read image: ' + name
            error_msg = '无法打开图像: ' + name
            return -1, 0, error_msg
        # 2. 记录原始尺寸
        full_img_sizes.append((full_img.shape[1], full_img.shape[0]))  # shape (height, width, channels)
        # 3. 为每个图像独立计算工作缩放比例
        if work_megapix < 0:
            img = full_img
            work_scale = 1
            is_work_scale_set = True
        else:
            # 根据工作分辨率调整图像大小
            if is_work_scale_set is False:
                work_scale = min(1.0,
                                 np.sqrt(work_megapix * 1e6 / (full_img.shape[0] * full_img.shape[1])))  # wcs 图像缩放计算
                # work_scale = min(1.0, np.sqrt(work_megapix * 1e8 / (full_img.shape[0] * full_img.shape[1])))
                is_work_scale_set = True
            img = cv.resize(src=full_img, dsize=None, fx=work_scale, fy=work_scale, interpolation=cv.INTER_LINEAR_EXACT)
        # 4. 为每个图像独立计算裁剪线缩放比例
        if is_seam_scale_set is False:
            seam_scale = min(1.0, np.sqrt(seam_megapix * 1e6 / (full_img.shape[0] * full_img.shape[1])))
            # seam_scale = min(1.0, np.sqrt(seam_megapix * 1e8 / (full_img.shape[0] * full_img.shape[1])))
            seam_work_aspect = seam_scale / work_scale
            is_seam_scale_set = True
        # 5. 预处理
        if args.try_clahe:
            if img.ndim == 3:
                img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            # clahe增强  clahe 直方图均衡化 改进版
            clahe = cv.createCLAHE(args.clahe_cliplimit, (args.clahe_tilegridsize, args.clahe_tilegridsize))
            img = clahe.apply(img)

        if args.try_gauss:
            if img.ndim == 3:
                img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            # 高斯模糊
            img = cv.GaussianBlur(img, (args.gaussianblur_ksize, args.gaussianblur_ksize), 0,
                                  borderType=cv.BORDER_CONSTANT)
        # 6. 特征计算
        # 遮罩生成
        if args.detect_mask:
            mask_feat = 255 * np.ones((img.shape[0], img.shape[1]), np.uint8)
            overlapW = args.overlap_w
            overlapH = args.overlap_h
            upBorder = np.int32(img.shape[0] * overlapH)
            downBorder = np.int32(img.shape[0] * (1 - overlapH))
            leftBorder = np.int32(img.shape[1] * overlapW)
            rightBorder = np.int32(img.shape[1] * (1 - overlapW))
            mask_feat[upBorder:downBorder, leftBorder:rightBorder] = 0
            # 提取图像特征
            img_feat = cv.detail.computeImageFeatures2(finder, img, mask_feat)
        else:
            img_feat = cv.detail.computeImageFeatures2(finder, img)  # OpenCV中专门用于图像特征计算的函数
        features.append(img_feat)  # 提取所有图像的特征

        # 7. 保存最终处理的图像（用于拼接）
        img = cv.resize(src=full_img, dsize=None, fx=seam_scale, fy=seam_scale, interpolation=cv.INTER_LINEAR_EXACT)
        images.append(img)

    matcher = get_matcher(args)  # 获取匹配器对象
    # match_mask = np.zeros((len(features), len(features)), np.uint8)
    # match_mask[0, 1] = 1
    p = matcher.apply2(features)  # 进行特征匹配操作
    matcher.collectGarbage()  # 清理内存

    if save_graph:
        with open(args.save_graph, 'w') as fh:
            fh.write(cv.detail.matchesGraphAsString(img_names, p, conf_thresh))

    # 过滤噪声，保留主要匹配关系
    indices = cv.detail.leaveBiggestComponent(features, p, conf_thresh)

    # 4. 筛选相关数据集
    img_subset = []
    img_names_subset = []
    full_img_sizes_subset = []
    features_subset = []
    for i in range(len(indices)):
        # img_names_subset.append(img_names[indices[i, 0]])
        # img_subset.append(images[indices[i, 0]])
        # full_img_sizes_subset.append(full_img_sizes[indices[i, 0]])
        # features_subset.append(features[indices[i, 0]])
        img_names_subset.append(img_names[indices[i]])
        img_subset.append(images[indices[i]])
        full_img_sizes_subset.append(full_img_sizes[indices[i]])
        features_subset.append(features[indices[i]])

    images = img_subset
    img_names = img_names_subset
    full_img_sizes = full_img_sizes_subset
    features = features_subset
    num_images = len(img_names)
    print("Number of stitched images: " + str(num_images))
    if num_images < 2:
        # return -1, 'Need more images'
        return -1, 0, '自动识别到的可拼接图像数量少于2'

    p = matcher.apply2(features)
    matcher.collectGarbage()

    # 根据参数选择并实例化估计器
    # homography 估计图像间的单应性矩阵，确定图像间的几何变换关系
    estimator = ESTIMATOR_CHOICES[args.estimator]()  # ESTIMATOR_CHOICES 估计器工厂字典
    b, cameras = estimator.apply(features, p, None)
    if not b:
        # return -1, 'Homography estimation failed'
        return -1, 0, '单应性/仿射变换估计失败'
    for cam in cameras:
        cam.R = cam.R.astype(np.float32)

    # ray 使用光束法平差（Bundle Adjustment）优化相机参数（焦距、旋转矩阵等）
    adjuster = BA_COST_CHOICES[args.ba]()
    adjuster.setConfThresh(1)
    refine_mask = np.zeros((3, 3), np.uint8)
    if ba_refine_mask[0] == 'x':
        refine_mask[0, 0] = 1
    if ba_refine_mask[1] == 'x':
        refine_mask[0, 1] = 1
    if ba_refine_mask[2] == 'x':
        refine_mask[0, 2] = 1
    if ba_refine_mask[3] == 'x':
        refine_mask[1, 1] = 1
    if ba_refine_mask[4] == 'x':
        refine_mask[1, 2] = 1
    adjuster.setRefinementMask(refine_mask)
    # 在出错行前添加
    print(f"features长度: {len(features)}")
    # print(f"p类型: {type(p)}, 内容: {p}")
    print(f"cameras长度: {len(cameras)}")

    # 执行调整
    b, cameras = adjuster.apply(features, p, cameras)
    if not b:
        # return -1, 'Camera parameters adjusting failed'
        return -1, 0, '相机参数校正失败'
    focals = []
    for cam in cameras:
        focals.append(cam.focal)
    focals.sort()
    if len(focals) % 2 == 1:
        warped_image_scale = focals[len(focals) // 2]
    else:
        warped_image_scale = (focals[len(focals) // 2] + focals[len(focals) // 2 - 1]) / 2
    if wave_correct is not None:
        rmats = []
        for cam in cameras:
            rmats.append(np.copy(cam.R))
        rmats = cv.detail.waveCorrect(rmats, wave_correct)
        for idx, cam in enumerate(cameras):
            cam.R = rmats[idx]
    corners = []
    masks_warped = []
    images_warped = []
    sizes = []
    masks = []
    for i in range(0, num_images):
        um = cv.UMat(255 * np.ones((images[i].shape[0], images[i].shape[1]), np.uint8))
        masks.append(um)

    # 使用 PyRotationWarper 将图像投影到统一视角
    warper = cv.PyRotationWarper(warp_type, warped_image_scale * seam_work_aspect)  # warper could be nullptr?
    for idx in range(0, num_images):
        K = cameras[idx].K().astype(np.float32)
        swa = seam_work_aspect
        K[0, 0] *= swa
        K[0, 2] *= swa
        K[1, 1] *= swa
        K[1, 2] *= swa
        corner, image_wp = warper.warp(images[idx], K, cameras[idx].R, cv.INTER_LINEAR, cv.BORDER_REFLECT)
        corners.append(corner)
        sizes.append((image_wp.shape[1], image_wp.shape[0]))
        images_warped.append(image_wp)
        p, mask_wp = warper.warp(masks[idx], K, cameras[idx].R, cv.INTER_NEAREST, cv.BORDER_CONSTANT)
        masks_warped.append(mask_wp.get())

    images_warped_f = []
    for img in images_warped:
        imgf = img.astype(np.float32)
        images_warped_f.append(imgf)

    try:
        # 曝光补偿
        compensator = get_compensator(args)
        compensator.feed(corners=corners, images=images_warped, masks=masks_warped)
    except:
        return -1, 0, '曝光补偿失败'

    try:
        # 缝合线计算
        seam_finder = SEAM_FIND_CHOICES[args.seam]
        seam_finder.find(images_warped_f, corners, masks_warped)
    except:
        return -1, 0, '拼缝计算失败'

    compose_scale = 1
    corners = []
    sizes = []
    blender = None
    timelapser = None
    for idx, name in enumerate(img_names):
        full_img = cv.imdecode(np.fromfile(name, dtype=np.uint8), cv.IMREAD_COLOR)
        # full_img = cv.imread(name)
        if not is_compose_scale_set:
            if compose_megapix > 0:
                compose_scale = min(1.0, np.sqrt(compose_megapix * 1e6 / (full_img.shape[0] * full_img.shape[1])))
            is_compose_scale_set = True
            compose_work_aspect = compose_scale / work_scale
            warped_image_scale *= compose_work_aspect
            warper = cv.PyRotationWarper(warp_type, warped_image_scale)
            for i in range(0, len(img_names)):
                cameras[i].focal *= compose_work_aspect
                cameras[i].ppx *= compose_work_aspect
                cameras[i].ppy *= compose_work_aspect
                sz = (np.int64(full_img_sizes[i][0] * compose_scale), np.int64(full_img_sizes[i][1] * compose_scale))
                K = cameras[i].K().astype(np.float32)
                roi = warper.warpRoi(sz, K, cameras[i].R)
                corners.append(roi[0:2])
                sizes.append(roi[2:4])
        if abs(compose_scale - 1) > 1e-1:
            img = cv.resize(src=full_img, dsize=None, fx=compose_scale, fy=compose_scale,
                            interpolation=cv.INTER_LINEAR_EXACT)
        else:
            img = full_img
        _img_size = (img.shape[1], img.shape[0])
        K = cameras[idx].K().astype(np.float32)
        corner, image_warped = warper.warp(img, K, cameras[idx].R, cv.INTER_LINEAR, cv.BORDER_REFLECT)
        mask = 255 * np.ones((img.shape[0], img.shape[1]), np.uint8)
        p, mask_warped = warper.warp(mask, K, cameras[idx].R, cv.INTER_NEAREST, cv.BORDER_CONSTANT)
        compensator.apply(idx, corners[idx], image_warped, mask_warped)
        image_warped_s = image_warped.astype(np.int16)
        dilated_mask = cv.dilate(masks_warped[idx], None)
        seam_mask = cv.resize(dilated_mask, (mask_warped.shape[1], mask_warped.shape[0]), 0, 0, cv.INTER_LINEAR_EXACT)
        mask_warped = cv.bitwise_and(seam_mask, mask_warped)
        if blender is None and not timelapse:
            blender = cv.detail.Blender_createDefault(cv.detail.Blender_NO)
            dst_sz = cv.detail.resultRoi(corners=corners, sizes=sizes)
            blend_width = np.sqrt(dst_sz[2] * dst_sz[3]) * blend_strength / 100
            if blend_width < 1:
                blender = cv.detail.Blender_createDefault(cv.detail.Blender_NO)
            elif blend_type == "multiband":
                blender = cv.detail_MultiBandBlender()
                blender.setNumBands((np.log(blend_width) / np.log(2.) - 1.).astype(np.int32))
            elif blend_type == "feather":
                blender = cv.detail_FeatherBlender()
                blender.setSharpness(1. / blend_width)
            blender.prepare(dst_sz)
        elif timelapser is None and timelapse:
            timelapser = cv.detail.Timelapser_createDefault(timelapse_type)
            timelapser.initialize(corners, sizes)
        if timelapse:
            ma_tones = np.ones((image_warped_s.shape[0], image_warped_s.shape[1]), np.uint8)
            timelapser.process(image_warped_s, ma_tones, corners[idx])
            pos_s = img_names[idx].rfind("/")
            if pos_s == -1:
                fixed_file_name = "fixed_" + img_names[idx]
            else:
                fixed_file_name = img_names[idx][:pos_s + 1] + "fixed_" + img_names[idx][pos_s + 1:]
            cv.imwrite(fixed_file_name, timelapser.getDst())
        else:
            blender.feed(cv.UMat(image_warped_s), mask_warped, corners[idx])
    if not timelapse:
        result = None
        result_mask = None
        result, result_mask = blender.blend(result, result_mask)
        # 添加调试信息
        print(f"result dtype: {result.dtype}")
        print(f"result range: {np.min(result)} to {np.max(result)}")
        print(f"result shape: {result.shape}")
        # cv.imwrite(result_name, result)
        # zoom_x = 600.0 / result.shape[1]
        # dst = cv.normalize(src=result, dst=None, alpha=255., norm_type=cv.NORM_MINMAX, dtype=cv.CV_8U)
        # dst = cv.resize(dst, dsize=None, fx=zoom_x, fy=zoom_x)
        # cv.imshow(result_name, dst)
        # cv.waitKey()

    # filepath = os.path.split(imgFiles[0])[0]
    # filepath = os.path.split(filepath)[0]
    # now = datetime.datetime.now().strftime('%Y-%m-%d %H_%M_%S')
    # if os.path.isdir(filepath + '/stitchResult'):
    #     os.rename(filepath + '/stitchResult', filepath + '/stitchResult - ' + str(now))
    # os.mkdir(filepath + '/stitchResult')
    # result_path = os.path.join(filepath, 'stitchResult', result_name)

    # 无地理信息写入，可以正常生成图片
    cv.imencode('.tif', result.astype("uint8"))[1].tofile(result_path)

    # # ❎写入地理信息
    # # 以第一张影像作为地理参考
    # result = standardize_to_uint8(result)
    # ref_tif = imgFiles[0]
    # geotrans, proj, nodata = read_geo_info(result, ref_tif)
    # # 添加调试信息
    # print(f"geotrans: {geotrans}")
    # print(f"proj: {proj}")
    # print(f"nodata: {nodata}")
    #
    # write_geotiff(
    #     result_path,
    #     result.astype("uint8"),
    #     geotrans,
    #     proj,
    #     nodata
    # )

    # onlyName = result_name.split('.')[0]
    # metaDataName = onlyName + '.meta.xml'
    # metaDataPath = os.path.join(filepath, 'stitchResult', metaDataName)
    print("Done")
    return 1, num_images, result_path


'''
    dict = ed()
    dict.mdFileID = metaDataName
    dict.mdLang = 'zh'
    dict.mdContact = '空军研究院特种勤务研究所'
    dict.mdDateSt = datetime.datetime.now().strftime('%Y-%m-%d')
    dict.mdStanName = '高分辨率对地观测通用数据产品元数据要求'
    dict.mdStanVer = '1.0'
    dict.dataIdInfo = ed()
    dict.dataIdInfo.dataID = onlyName
    dict.dataIdInfo.idAbs = '长焦相机数据处理三级产品'
    dict.dataIdInfo.productType = '可见/红外航空数据产品'
    dict.dataIdInfo.productLevel = '3级'
    dict.dataIdInfo.format = 'GEOTIFF'
    dict.dataIdInfo.resample = '双线性插值'
    dict.dataIdInfo.SceneIdent = ed()
    dict.dataIdInfo.SceneIdent.sceneID = '无'
    dict.dataIdInfo.SceneIdent.sceneNmae = '无'
    dict.dataIdInfo.SceneIdent.sceneStripedNum = '无'
    dict.dataIdInfo.SceneIdent.sceneRowNum='无'
    dict.dataIdInfo.browGraph = ed()
    dict.dataIdInfo.browGraph.fileName = onlyName + '.jpg'
    dict.dataIdInfo.browGraph.fileType = 'JPG'
    dict.dataIdInfo.thumbGraph = ed()
    dict.dataIdInfo.thumbGraph.fileName = onlyName + '_thumb.jpg'
    dict.dataIdInfo.thumbGraph.fileType = 'JPG'
    dict.refSysInfo= ed()
    dict.refSysInfo.VertRefSys = ed()
    dict.refSysInfo.VertRefSys.vertRefSysInfo = '无'
    # dict.contInfo = ed()
    # dict.contInfo.OptIma = ed()
    # dict.contInfo.OptIma.lineWidth = '8000'
    # dict.contInfo.OptIma.lineNum = '6000'
    # dict.contInfo.OptIma.pixbits = '8'
    # dict.contInfo.OptIma.productDate = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-5]
    createMetadata.createXML(metaDataPath, dict)
    createMetadata.createBrowJpg(metaDataPath, result)
    createMetadata.createThumbJpg(metaDataPath, result)
'''

if __name__ == '__main__':
    arguments = sys.argv
    # img_folder = arguments[1]  # 第一个命令行参数作为图片文件夹路径
    # result_path = arguments[2]  # 第二个命令行参数作为结果保存路径
    # img_folder = r'E:\Axjy\joint\Test\imgs7'
    # img_folder = r'D:\Axjy\joint\data\005\img'
    # result_path = r"D:\Axjy\joint\data\005\out\stitchMain_8.tif"

    img_folder = r'C:\xjy\mosaic\data\2021-12-21rkzs'
    result_path = r"C:\xjy\mosaic\out\stitchMain_2021-12-21rkzs_5.tif"

    # # GA2CCD 降低参数，最大的正常连通数为7(SUM=9),再降低出现9，图像拼接结果不正确
    # img_folder = r'C:\xjy\mosaic\data\GA2CCD'
    # result_path = r"C:\xjy\mosaic\out\stitchMain_GA2CCD_3.tif"

    imgFiles = []
    sensor_type = 0

    for name in os.listdir(img_folder):
        if name[-4:] == ".tif":
            imgFiles.append(os.path.join(img_folder, name))
            # if(name[-10:] == "020100.tif"):
            #     sensor_type = 2
            # elif(name[-10:] == "070200.tif"):
            #     sensor_type  = 1
    configPath = r'C:\xjy\mosaic\stitch_config-rkzs-260305.txt'

    stitchMain(imgFiles, result_path, configPath)

    # target_folder = os.path.dirname(result_path)
    # if(1 == sensor_type):
    #     generate_stiching_file("/home/stiching_result/ea-100.tif",target_folder ,result_path)
    # elif (2 == sensor_type):
    #     generate_stiching_file("/home/stiching_result/ga2-100.tif",target_folder ,result_path)
