# -*- coding: utf-8 -*-
"""
Script: strip_match_test.py
Author: xjy
Date: 2026-02-09
Description:对比两张图像是否在降采样尺度下【可以拼接】
但好像参数设置不太正确
"""

import cv2 as cv
import numpy as np


# =========================
# 1. 超大图像安全加载 + 降采样
# =========================
def load_and_resize(path, max_dim=3000):
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"无法读取图像: {path}")

    h, w = img.shape
    scale = max_dim / max(h, w)

    if scale < 1.0:
        img = cv.resize(
            img, None,
            fx=scale, fy=scale,
            interpolation=cv.INTER_AREA
        )

    return img, scale


# =========================
# 2. 自动裁剪条带重叠候选区域
# =========================
def extract_overlap_candidates(img, mode="horizontal", ratio=0.6):
    """
    mode:
        horizontal -> 左右条带（取左右边缘）
        vertical   -> 上下条带（取上下边缘）
    ratio:
        边缘区域占图像比例
    """
    h, w = img.shape

    if mode == "horizontal":
        left = img[:, :int(w * ratio)]
        right = img[:, int(w * (1 - ratio)):]
        return left, right

    elif mode == "vertical":
        top = img[:int(h * ratio), :]
        bottom = img[int(h * (1 - ratio)):, :]
        return top, bottom

    else:
        raise ValueError("mode 必须是 horizontal 或 vertical")


# =========================
# 3. 特征提取（SIFT，稳定优先）
# =========================
def extract_features(img):
    sift = cv.SIFT_create(
        nfeatures=6000,
        contrastThreshold=0.01,
        edgeThreshold=10,
        sigma=1.6
    )
    kp, des = sift.detectAndCompute(img, None)
    return kp, des


# =========================
# 4. 特征匹配（FLANN + ratio test）
# =========================
def match_features(des1, des2):
    index_params = dict(algorithm=1, trees=5)
    search_params = dict(checks=50)

    flann = cv.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)

    return good


# =========================
# 5. RANSAC 判断是否可拼
# =========================
def estimate_homography(kp1, kp2, matches):
    if len(matches) < 10:
        return None, 0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    H, mask = cv.findHomography(
        pts1, pts2,
        cv.RANSAC,
        ransacReprojThreshold=5.0
    )

    if mask is None:
        return None, 0

    inliers = int(mask.sum())
    return H, inliers


# =========================
# 6. 主测试流程
# =========================
def test_strip_matching(img1_path, img2_path, mode="horizontal"):
    print("==== 加载并降采样图像 ====")
    img1, s1 = load_and_resize(img1_path)
    img2, s2 = load_and_resize(img2_path)

    print("降采样后尺寸:", img1.shape, img2.shape)

    print("\n==== 提取重叠候选区域 ====")
    a1, a2 = extract_overlap_candidates(img1, mode)
    b1, b2 = extract_overlap_candidates(img2, mode)

    # 组合成最可能的匹配对（条带）
    candidates = [
        ("img1_right vs img2_left", a2, b1),
        ("img1_left vs img2_right", a1, b2),
    ]

    for name, part1, part2 in candidates:
        print(f"\n>>> 测试 {name}")

        kp1, des1 = extract_features(part1)
        kp2, des2 = extract_features(part2)

        print(f"特征点数: {len(kp1)} / {len(kp2)}")

        if des1 is None or des2 is None:
            print("特征不足，跳过")
            continue

        matches = match_features(des1, des2)
        print("初始匹配数:", len(matches))

        H, inliers = estimate_homography(kp1, kp2, matches)

        if H is None or inliers < 15:
            print(f"❌ 不可拼（内点 {inliers}）")
        else:
            print(f"✅ 可拼接！RANSAC 内点数: {inliers}")
            return True

    print("\n⚠️ 所有候选都失败，当前条件下不可拼")
    return False


# =========================
# 7. 程序入口
# =========================
if __name__ == "__main__":
    img1_path = r'C:\xjy\2021-12-21rkzs\4002_211221_104129_00021_01_005_0088_036_070200.tif'
    img2_path = r'C:\xjy\2021-12-21rkzs\4002_211221_104132_00022_01_005_0088_036_070200.tif'

    # horizontal：左右条带
    # vertical：上下条带
    test_strip_matching(img1_path, img2_path, mode="horizontal")
