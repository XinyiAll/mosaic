# -*- coding: utf-8 -*-
"""
Script: stitchMain_fast_2.py
Author: xjy
Date: 2026-02-07
Description:速度还行, 用软件查看需要设置参数，随便设置打开是全黑的
"""
from __future__ import print_function
import numpy as np
import os, sys, csv, shutil
from easydict import EasyDict as edict
from stitchArgs import *

# =======================
# 工程级优化开关
# =======================
INTERP_FAST = cv.INTER_LINEAR          # 比 INTER_LINEAR_EXACT 快很多
READ_FLAG = cv.IMREAD_GRAYSCALE        # 特征阶段只读灰度


def create_matcher(args):
    if args.matcher == 'affine':
        # Python 下 affine 没有 range 版本
        return cv.detail_AffineBestOf2NearestMatcher(
            False, False, args.match_conf
        )
    else:
        # 推荐：条带 / 航拍 / 大规模
        return cv.detail.BestOf2NearestRangeMatcher(3, False, args.match_conf)


def safe_warp(warper, img, K, R):
    h, w = img.shape[:2]
    max_dim = max(h, w)

    if max_dim > 30000:
        scale = 30000 / max_dim
        img = cv.resize(img, None, fx=scale, fy=scale, interpolation=INTERP_FAST)
        K = K.copy()
        K[:2] *= scale

    return warper.warp(img, K, R, INTERP_FAST, cv.BORDER_REFLECT)


# =======================
# 参数读取（保持不变）
# =======================
def get_args(configPath):
    args = edict()
    args.try_cuda = False

    # ⭐ 关键：降低特征分辨率
    args.work_megapix = 0.25      # 原来 0.6
    args.seam_megapix = 0.08

    args.features = 'sift'
    args.matcher = 'range'
    args.estimator = 'homography'
    args.match_conf = 0.3
    args.conf_thresh = 0.8

    args.ba = 'ray'
    args.ba_refine_mask = 'xxxxx'
    args.wave_correct = 'no'
    args.warp = 'no'

    args.blend = 'multiband'
    args.blend_strength = 5
    args.output = 'result.tif'

    args.detect_mask = True
    args.overlap_w = 0.3
    args.overlap_h = 0.3

    with open(configPath, 'r') as f:
        for line in csv.reader(f):
            if not line: continue
            k, v = line[0].split(':')
            k, v = k.strip(), v.strip()
            try:
                args[k] = eval(v)
            except:
                args[k] = v
    return args

# =======================
# 主拼接函数（重构）
# =======================
def stitchMain(imgFiles, result_path, configPath):

    args = get_args(configPath)
    finder = FEATURES_FIND_CHOICES[args.features]()

    features = []
    full_sizes = []
    work_scale = None
    seam_scale = None

    # ==================================================
    # 1 特征阶段（只读灰度小图）
    # ==================================================
    for path in imgFiles:
        img = cv.imdecode(np.fromfile(path, np.uint8), READ_FLAG)
        h, w = img.shape
        full_sizes.append((w, h))

        if work_scale is None:
            work_scale = min(1.0, np.sqrt(args.work_megapix * 1e6 / (h * w)))
            seam_scale = min(1.0, np.sqrt(args.seam_megapix * 1e6 / (h * w)))

        img_small = cv.resize(img, None, fx=work_scale, fy=work_scale, interpolation=INTERP_FAST)

        if args.detect_mask:
            mask = 255 * np.ones(img_small.shape, np.uint8)
            h2, w2 = img_small.shape
            mask[
                int(h2*args.overlap_h):int(h2*(1-args.overlap_h)),
                int(w2*args.overlap_w):int(w2*(1-args.overlap_w))
            ] = 0
            feat = cv.detail.computeImageFeatures2(finder, img_small, mask)
        else:
            feat = cv.detail.computeImageFeatures2(finder, img_small)

        features.append(feat)

    # ==================================================
    # 2 匹配 + 相机估计
    # ==================================================
    matcher = cv.detail_AffineBestOf2NearestMatcher(False, False, args.match_conf)

    # 第一次匹配（用于筛选）
    matches = matcher.apply2(features)
    matcher.collectGarbage()

    # 只保留最大连通分量
    idx = cv.detail.leaveBiggestComponent(features, matches, args.conf_thresh)

    features = [features[i] for i in idx]
    imgFiles = [imgFiles[i] for i in idx]
    full_sizes = [full_sizes[i] for i in idx]

    # =========================
    # 关键防护：剔除空特征图像
    # =========================
    valid_idx = []

    for i, f in enumerate(features):
        if f is None:
            continue
        if f.descriptors is None:
            continue
        if len(f.keypoints) < 8:  # 经验阈值，<8 必炸
            continue
        valid_idx.append(i)

    if len(valid_idx) < 2:
        return -1, 0, "有效特征图像不足，无法估计相机模型"

    features = [features[i] for i in valid_idx]
    imgFiles = [imgFiles[i] for i in valid_idx]
    full_sizes = [full_sizes[i] for i in valid_idx]

    # ✅【必须】重新计算 matches
    matcher = create_matcher(args)

    matches = matcher.apply2(features)
    matcher.collectGarbage()

    # 再做相机估计（现在是安全的）
    estimator = ESTIMATOR_CHOICES[args.estimator]()
    ok, cameras = estimator.apply(features, matches, None)
    if not ok:
        return -1, 0, "相机模型估计失败"

    for cam in cameras:
        cam.R = cam.R.astype(np.float32)

    # ==================================================
    # 3 seam 级别 warp （中等分辨率）
    # ==================================================
    seam_images = []
    seam_masks = []
    corners = []

    # warper = cv.PyRotationWarper('plane', cameras[0].focal * seam_scale)
    MAX_WARP_SIZE = 30000
    warped_image_scale = cameras[0].focal * seam_scale

    # 根据预期拼接尺寸，限制 warper scale
    if warped_image_scale > MAX_WARP_SIZE:
        warped_image_scale = MAX_WARP_SIZE
    warper = cv.PyRotationWarper('plane', warped_image_scale)

    for i, path in enumerate(imgFiles):
        try:
            img = cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)
            img = cv.resize(img, None, fx=seam_scale, fy=seam_scale, interpolation=INTERP_FAST)

            K = cameras[i].K().astype(np.float32)
            print(f"  原始相机内参: \n{K}")
            # 更新相机内参矩阵
            # K[:2] *= seam_scale

            print(f"\n=== 图像 {i} 调试信息 ===")
            print(f"图像尺寸: {img.shape}")
            print(f"更新后相机内参K:\n{K}")
            print(f"旋转矩阵R:\n{cameras[i].R}")

            # 检查是否需要二次缩放
            h, w = img.shape[:2]
            print(f"图像边界: 宽={w}, 高={h}")
            max_dim = max(h, w)

            if max_dim > 30000:
                scale = 30000 / max_dim
                img = cv.resize(img, None, fx=scale, fy=scale, interpolation=INTERP_FAST)
                # 正确更新相机内参
                # K = K.copy()  # 复制矩阵
                # K[:2] *= scale  # 只更新焦距部分

            corner, warped = warper.warp(img, K, cameras[i].R, INTERP_FAST, cv.BORDER_REFLECT)
            if corner is not None:
                print(f"实际返回corner: {corner}")
                if len(corner) >= 2:
                    x, y = corner[0], corner[1]
                    print(f"corner坐标: ({x}, {y})")
                    if x < 0 or y < 0:
                        print("⚠️ 警告：corner坐标为负值")
            else:
                print("❌ corner返回None")

            if warped is None or warped.size == 0:
                print(f"图像变换失败: {path}")
                continue
            # 存储结果
            seam_images.append(warped.astype(np.float32))
            corners.append(corner)

            # 创建掩码
            mask = 255 * np.ones(img.shape[:2], np.uint8)
            _, mask_warped = warper.warp(mask, K, cameras[i].R, cv.INTER_NEAREST, cv.BORDER_CONSTANT)
            seam_masks.append(mask_warped)
            print(f"成功处理图像 {i}: {path}")

        except Exception as e:
            print(f"处理图像 {i} ({path}) 时出错: {e}")
            continue

    seam_finder = SEAM_FIND_CHOICES[args.seam]
    seam_finder.find(seam_images, corners, seam_masks)

    # ==================================================
    # 4️最终融合（大图只读一次）
    # ==================================================
    blender = cv.detail_MultiBandBlender()
    blender.setNumBands(5)

    # 计算最终结果图像的ROI（感兴趣区域）
    dst_roi = cv.detail.resultRoi(corners, [img.shape[1::-1] for img in seam_images])
    x, y, w, h = dst_roi
    print("[DEBUG] Final ROI:", dst_roi)

    if w <= 0 or h <= 0:
        return -1, 0, "最终拼接区域为空"

    blender.prepare(dst_roi)

    fed = False
    for i in range(len(imgFiles)):
        if warped is None or warped.size == 0:
            continue
        blender.feed(warped.astype(np.int16), mask_warped, corners[i])
        fed = True

    if not fed:
        return -1, 0, "没有任何图像送入 blender"

    result, _ = blender.blend(None, None)
    if result is None or result.size == 0:
        return -1, 0, "融合结果为空"

    cv.imwrite(result_path, result)

    return 1, len(imgFiles), result_path


if __name__ == '__main__':
    arguments = sys.argv
    # img_folder = arguments[1]  # 第一个命令行参数作为图片文件夹路径
    # result_path = arguments[2]  # 第二个命令行参数作为结果保存路径
    # img_folder = r'E:\Axjy\joint\Test\imgs7'
    img_folder = r'D:\Axjy\joint\data\005\img2'
    result_path = r"D:\Axjy\joint\data\005\out\fast_1.tif"
    imgFiles = []
    sensor_type = 0

    for name in os.listdir(img_folder):
        if name[-4:] == ".tif":
            imgFiles.append(os.path.join(img_folder, name))
            # if(name[-10:] == "020100.tif"):
            #     sensor_type = 2
            # elif(name[-10:] == "070200.tif"):
            #     sensor_type  = 1
    configPath = r'D:\Axjy\joint\stitch_config.txt'

    stitchMain(imgFiles, result_path, configPath)
