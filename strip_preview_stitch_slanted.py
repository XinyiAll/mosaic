# -*- coding: utf-8 -*-
"""
Script: strip_preview_stitch_slanted.py
Author: xjy
Date: 2026-02-10
Description: 将图像按指定比例左右重叠放在一起了，但叠错位
"""

import cv2
import numpy as np
from pathlib import Path

PREVIEW_SCALE = 0.15      # 缩略比例
BAND_RATIO = 0.3         # 每个 band 占高度比例
USE_DY = True           # 条带通常不允许上下漂移


def estimate_shift_band(img1, img2):
    """
    在多个水平 band 上估计位移
    返回最可靠的 (dx, dy)
    """
    h = img1.shape[0]
    band_h = int(h * BAND_RATIO)

    bands = [
        ("bottom", h - band_h, h),
        ("middle", (h - band_h) // 2, (h + band_h) // 2),
        ("top", 0, band_h)
    ]

    shifts = {}

    for name, y0, y1 in bands:
        b1 = img1[y0:y1]
        b2 = img2[y0:y1]

        if b1.size == 0 or b2.size == 0:
            continue

        try:
            shift, resp = cv2.phaseCorrelate(
                np.float32(b1),
                np.float32(b2)
            )
            shifts[name] = (shift, resp)
        except:
            continue

    # 优先级：bottom > middle > top
    for key in ["bottom", "middle", "top"]:
        if key in shifts:
            return shifts[key][0]

    return (0.0, 0.0)


def main(imgFiles, result_path):
    # ap = argparse.ArgumentParser()
    # ap.add_argument("--input", required=True)
    # ap.add_argument("--output", required=True)
    # args = ap.parse_args()

    # paths = sorted(Path(imgFiles).glob("*.tif"))
    # 🔄从右向左
    paths = sorted(Path(imgFiles).glob("*.tif"), reverse=True)
    assert len(paths) > 1

    # ---------- 1. 初始化 初始化第一张图像并创建画布----------
    img0 = cv2.imread(str(paths[0]))
    h0, w0 = img0.shape[:2]
    img0 = cv2.resize(
        img0,
        (int(w0 * PREVIEW_SCALE), int(h0 * PREVIEW_SCALE))
    )

    canvas = img0.copy()
    cur_x, cur_y = 0, 0

    # ---------- 2. 顺序拼接 ----------
    for i in range(1, len(paths)):
        img = cv2.imread(str(paths[i]))
        if img is None:
            continue

        h, w = img.shape[:2]
        img = cv2.resize(
            img,
            (int(w * PREVIEW_SCALE), int(h * PREVIEW_SCALE))
        )

        # 图像对其计算位移量  与当前 canvas 末端对齐取同高区域
        ref = canvas[-img.shape[0]:]

        gray1 = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # 从左向右拼接 估计横纵偏移量
        dx, dy = estimate_shift_band(gray1, gray2)

        dx = int(dx)
        dy = int(dy)

        if not USE_DY:
            dy = 0

        # 构建新的画布并放置新图像
        new_w = cur_x + img.shape[1] + dx
        new_h = max(canvas.shape[0], cur_y + img.shape[0])
        new_canvas = np.zeros((new_h, new_w, 3), np.uint8)
        new_canvas[:canvas.shape[0], :canvas.shape[1]] = canvas

        new_canvas[
            cur_y + dy : cur_y + dy + img.shape[0],
            cur_x + dx : cur_x + dx + img.shape[1]
        ] = img

        canvas = new_canvas
        cur_x += dx + img.shape[1]

        print(f"[{i+1}/{len(paths)}] stitched")

    cv2.imwrite(result_path, canvas)
    print("[DONE] Preview saved:", result_path)


if __name__ == "__main__":
    img_folder = r'D:\Axjy\joint\data\WZ-7\CCD\img'
    result_path = r"D:\Axjy\joint\data\WZ-7\CCD\out\3.tif"

    main(img_folder, result_path)

