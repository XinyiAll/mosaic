# -*- coding: utf-8 -*-
"""
Script: strip_stitch_run.py
Author: xjy
Date: 2026-02-09
Description: 有问题——两张单图直接拼接，拼接出来有问题，始终错位
"""

import cv2 as cv
import numpy as np


# =========================
# 1. 安全加载 + 降采样
# =========================
def load_and_resize(path, max_dim=4000):
    img = cv.imread(path, cv.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"无法读取 {path}")

    h, w = img.shape
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = cv.resize(img, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)

    return img, scale


# =========================
# 2. 提取条带边缘区域
# =========================
def extract_overlap(img, side="right", ratio=0.5):
    h, w = img.shape
    if side == "right":
        return img[:, int(w * (1 - ratio)):]
    elif side == "left":
        return img[:, :int(w * ratio)]
    else:
        raise ValueError("side must be left or right")


# =========================
# 3. SIFT 特征
# =========================
def extract_features(img):
    sift = cv.SIFT_create(
        nfeatures=6000,
        contrastThreshold=0.03,
        edgeThreshold=10
    )
    return sift.detectAndCompute(img, None)


# =========================
# 4. 特征匹配
# =========================
def match_features(des1, des2):
    flann = cv.FlannBasedMatcher(
        dict(algorithm=1, trees=5),
        dict(checks=50)
    )
    matches = flann.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
    return good


# =========================
# 5. 估计单应矩阵
# =========================
def compute_homography(kp1, kp2, matches):
    if len(matches) < 10:
        return None, 0

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches])

    H, mask = cv.findHomography(pts1, pts2, cv.RANSAC, 5.0)
    if mask is None:
        return None, 0

    return H, int(mask.sum())


# =========================
# 6. 真正执行拼接
# =========================
def stitch_images(img1, img2, H):
    h1, w1 = img1.shape
    h2, w2 = img2.shape

    corners_img2 = np.float32([
        [0, 0], [w2, 0], [w2, h2], [0, h2]
    ]).reshape(-1, 1, 2)

    warped_corners = cv.perspectiveTransform(corners_img2, H)

    corners = np.vstack((
        warped_corners,
        np.float32([[0, 0], [w1, 0], [w1, h1], [0, h1]]).reshape(-1, 1, 2)
    ))

    [xmin, ymin] = np.int32(corners.min(axis=0).ravel())
    [xmax, ymax] = np.int32(corners.max(axis=0).ravel())

    tx, ty = -xmin, -ymin
    T = np.array([[1, 0, tx],
                  [0, 1, ty],
                  [0, 0, 1]])

    canvas = cv.warpPerspective(
        img2, T @ H,
        (xmax - xmin, ymax - ymin)
    )

    canvas[ty:ty + h1, tx:tx + w1] = img1
    return canvas


# =========================
# 7. 主流程
# =========================
def strip_stitch(img1_path, img2_path):
    img1, _ = load_and_resize(img1_path)
    img2, _ = load_and_resize(img2_path)

    # img1 = cv.imread(img1_path, cv.IMREAD_GRAYSCALE)
    # img2 = cv.imread(img2_path, cv.IMREAD_GRAYSCALE)

    # img1 右 vs img2 左
    part1 = extract_overlap(img1, "right", 0.6)  # img1右边80%
    part2 = extract_overlap(img2, "left", 0.6)  # img2左边80%

    kp1, des1 = extract_features(part1)
    kp2, des2 = extract_features(part2)

    matches = match_features(des1, des2)
    H, inliers = compute_homography(kp1, kp2, matches)

    print(f"匹配内点数: {inliers}")

    if H is None or inliers < 20:
        raise RuntimeError("当前图像对不适合拼接")

    result = stitch_images(img2, img1, H)
    return result


# =========================
# 8. 入口
# =========================
if __name__ == "__main__":
    # img1_path = r'D:\Axjy\joint\data\WZ-7\CCD\2311_250315_093948_00024_01_007_0088_459_070200.tif'
    # img2_path = r'D:\Axjy\joint\data\WZ-7\CCD\2311_250315_093952_00025_01_007_0088_459_070200.tif'
    # result = strip_stitch(img2_path, img1_path)
    # cv.imwrite(r"D:\Axjy\joint\data\WZ-7\CCD\out\strip_stitch_4.tif", result)

    img1_path = r'C:\xjy\mosaic\data\2021-12-21rkzs\4002_211221_104132_00022_01_005_0088_036_070200.tif'
    img2_path = r'C:\xjy\mosaic\data\2021-12-21rkzs\4002_211221_104135_00023_01_005_0088_036_070200.tif'
    result = strip_stitch(img2_path, img1_path)
    cv.imwrite(r"C:\xjy\mosaic\out\strip_stitch_run_rkzs_1.tif", result)
    print("✅ 拼接完成，结果已保存")
