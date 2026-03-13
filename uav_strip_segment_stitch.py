# -*- coding: utf-8 -*-
"""
Script: uav_strip_segment_stitch.py
Author: xjy
Date: 2026-02-10
Description: 将大图像分割成多个小片段分别处理，最后再将所有片段拼接成最终结果
有初步的拼接效果，但结果有点离谱，已拼接的图像的确对齐了，但形状是褶皱的，感觉还有阴影
"""

from __future__ import annotations
import argparse
import shutil
import tempfile
from pathlib import Path
from typing import List

import cv2
import numpy as np

try:
    import rasterio
    from rasterio.enums import Resampling
except Exception:
    rasterio = None

# Disable OpenCL to avoid UMat allocation errors on some drivers.
try:
    cv2.ocl.setUseOpenCL(False)
except Exception:
    pass


# ============================================================
# Utils
# ============================================================

def read_image_scaled(path: Path, scale: float) -> np.ndarray:
    scale = max(1e-6, min(scale, 1.0))
    if rasterio:
        try:
            with rasterio.open(path) as src:
                bands = min(3, src.count)
                out_h = max(1, int(src.height * scale))
                out_w = max(1, int(src.width * scale))
                data = src.read(
                    list(range(1, bands + 1)),
                    out_shape=(bands, out_h, out_w),
                    resampling=Resampling.bilinear
                )
                img = np.transpose(data, (1, 2, 0))
                if bands == 1:
                    img = np.repeat(img, 3, axis=2)
                img = np.clip(img, 0, 255).astype(np.uint8)
                return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        return None
    if scale != 1.0:
        img = cv2.resize(
            img,
            (int(img.shape[1] * scale), int(img.shape[0] * scale)),
            interpolation=cv2.INTER_AREA
        )
    return img


def ensure_max_dim(img: np.ndarray, max_dim: int) -> np.ndarray:
    if img is None:
        return img
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_dim:
        return img
    s = max_dim / float(m)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


def warp_safe(img, K, R, warper_scale, interp, border, min_dim=1200):
    """
    Retry warp with progressive downscale if OpenCV remap hits SHRT_MAX limit.
    Returns (corner, img_warped, mask_warped, K_used, warper_scale_used).
    """
    while True:
        warper = cv2.PyRotationWarper("plane", warper_scale)
        try:
            corner, img_warped = warper.warp(img, K, R, interp, border)
            mask = np.ones(img.shape[:2], np.uint8) * 255
            _, mask_warped = warper.warp(
                mask, K, R,
                cv2.INTER_NEAREST, cv2.BORDER_CONSTANT
            )
            return corner, img_warped, mask_warped, K, warper_scale
        except cv2.error as e:
            if "SHRT_MAX" not in str(e):
                raise
            h, w = img.shape[:2]
            if max(h, w) <= min_dim or warper_scale < 50:
                raise
            # downscale and retry (image, K, and warper scale together)
            img = cv2.resize(
                img,
                (max(1, int(w * 0.5)), max(1, int(h * 0.5))),
                interpolation=cv2.INTER_AREA
            )
            K = K.copy()
            K[:2] *= 0.5
            warper_scale *= 0.5


def get_camera_K_32f(cam, scale):
    K = cam.K().copy()
    K = np.asarray(K, dtype=np.float32)
    K[:2] *= scale
    return K


# ============================================================
# Stitch one segment (SAFE)
# ============================================================

def stitch_one_segment(
    image_paths: List[Path],
    result_path: Path,
    work_scale=0.2,
    seam_scale=0.05,
    compose_scale=0.15,
    max_features=2000,
    use_orb=False,
    min_features=60,
    allow_low_features=False,
):
    if use_orb:
        finder = cv2.ORB_create(nfeatures=max_features)
    else:
        finder = cv2.SIFT_create(nfeatures=max_features)
    features = []

    kept_paths = []
    for p in image_paths:
        img = read_image_scaled(p, work_scale)
        if img is None:
            raise RuntimeError(f"Failed to read {p}")
        img = ensure_max_dim(img, 28000)
        feat = cv2.detail.computeImageFeatures2(finder, img)
        if feat.keypoints is None or len(feat.keypoints) < min_features:
            if allow_low_features:
                print(f"    [WARN] Too few features in {p.name}, skip")
                del img
                continue
            raise RuntimeError(f"Too few features in {p.name}")
        features.append(feat)
        kept_paths.append(p)
        del img
    if len(features) < 2:
        raise RuntimeError("Too few usable images after feature filtering")
    image_paths = kept_paths

    matcher = cv2.detail.BestOf2NearestMatcher(False, 0.65)
    pairwise = matcher.apply2(features)
    matcher.collectGarbage()

    estimator = cv2.detail.HomographyBasedEstimator()
    ok, cameras = estimator.apply(features, pairwise, None)
    if not ok:
        raise RuntimeError("Homography failed")

    for cam in cameras:
        cam.R = np.asarray(cam.R, np.float32)
        cam.focal = float(cam.focal)

    # -------- BA (optional) --------
    try:
        adjuster = cv2.detail.BundleAdjusterRay()
        adjuster.setConfThresh(1.0)
        adjuster.setRefinementMask(
            np.array([[1, 1, 1], [0, 1, 1], [0, 0, 0]], np.uint8)
        )
        ok, cameras = adjuster.apply(features, pairwise, cameras)
        if ok:
            for cam in cameras:
                cam.R = np.asarray(cam.R, np.float32)
            print("    [INFO] BA succeeded")
        else:
            print("    [WARN] BA returned false, skip")
    except Exception as e:
        print("    [WARN] BA failed, fallback to homography only")
        print(f"           Reason: {e}")

    warper_scale = float(np.median([cam.focal for cam in cameras]))

    compensator = cv2.detail.ExposureCompensator_createDefault(
        cv2.detail.ExposureCompensator_GAIN
    )
    seam_finder = cv2.detail_DpSeamFinder("COLOR")

    corners, images_warped, masks_warped = [], [], []
    shift = (0, 0)

    # -------- seam stage --------
    for i, p in enumerate(image_paths):
        img = read_image_scaled(p, seam_scale)
        img = ensure_max_dim(img, 28000)
        K = get_camera_K_32f(cameras[i], seam_scale / work_scale)

        corner, img_warped, mask_warped, _, _ = warp_safe(
            img, K, cameras[i].R, warper_scale,
            cv2.INTER_LINEAR, cv2.BORDER_REFLECT
        )

        corners.append(corner)
        images_warped.append(img_warped)
        masks_warped.append(mask_warped)

        del img

    # ============================================================
    # Global shift to avoid negative ROI
    # ============================================================
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    min_x = min(xs)
    min_y = min(ys)
    if min_x < 0 or min_y < 0:
        shift = (-min_x if min_x < 0 else 0,
                 -min_y if min_y < 0 else 0)
    corners = [(c[0] + shift[0], c[1] + shift[1]) for c in corners]

    compensator.feed(corners, images_warped, masks_warped)
    seam_finder.find(images_warped, corners, masks_warped)

    # -------- compose --------
    # Compute compose-scale corners and a compose-scale shift to avoid negative ROI.
    comp_corners, comp_images, comp_masks = [], [], []
    for i, p in enumerate(image_paths):
        img = read_image_scaled(p, compose_scale)
        img = ensure_max_dim(img, 28000)
        K = get_camera_K_32f(cameras[i], compose_scale / work_scale)

        corner, img_warped, mask_warped, _, _ = warp_safe(
            img, K, cameras[i].R, warper_scale,
            cv2.INTER_LINEAR, cv2.BORDER_REFLECT
        )

        comp_corners.append(corner)
        comp_images.append(img_warped)
        comp_masks.append(mask_warped)
        del img

    comp_shift = (0, 0)
    xs = [c[0] for c in comp_corners]
    ys = [c[1] for c in comp_corners]
    min_x = min(xs)
    min_y = min(ys)
    if min_x < 0 or min_y < 0:
        comp_shift = (-min_x if min_x < 0 else 0,
                      -min_y if min_y < 0 else 0)
    comp_corners = [(c[0] + comp_shift[0], c[1] + comp_shift[1])
                    for c in comp_corners]

    blender = cv2.detail_MultiBandBlender()
    blender.prepare(cv2.detail.resultRoi(comp_corners, comp_images))

    for i in range(len(image_paths)):
        corner = comp_corners[i]
        img_warped = comp_images[i]
        mask_warped = comp_masks[i]

        compensator.apply(i, corner, img_warped, mask_warped)

        seam_mask = masks_warped[i]
        if seam_mask.shape != mask_warped.shape:
            seam_mask = cv2.resize(
                seam_mask,
                (mask_warped.shape[1], mask_warped.shape[0]),
                interpolation=cv2.INTER_NEAREST
            )

        blender.feed(
            img_warped.astype(np.int16),
            cv2.bitwise_and(mask_warped, seam_mask),
            corner
        )
        del img_warped

    result, _ = blender.blend(None, None)
    cv2.imwrite(str(result_path),
                np.clip(result, 0, 255).astype(np.uint8))


# ============================================================
# Main 分段拼接
# 将大图像分割成多个小片段分别处理，最后再将所有片段拼接成最终结果
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    # ap.add_argument("--input", required=True)
    # ap.add_argument("--output", required=True)
    ap.add_argument("--segment_size", type=int, default=6)
    ap.add_argument("--overlap", type=int, default=2)
    ap.add_argument("--work_scale", type=float, default=0.2)
    ap.add_argument("--seam_scale", type=float, default=0.05)
    ap.add_argument("--compose_scale", type=float, default=0.15)
    ap.add_argument("--max_features", type=int, default=2000)
    ap.add_argument("--use_orb", action="store_true")
    ap.add_argument("--min_features", type=int, default=60)
    args = ap.parse_args()

    img_folder = r'C:\xjy\mosaic\data\2021-12-21rkzs'
    result_path = r"C:\xjy\mosaic\out\seg_rkzs_1.tif"

    imgs = sorted([
        p for p in Path(img_folder).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
    ])

    tmp = Path(tempfile.mkdtemp(prefix="strip_seg_"))
    outs = []

    try:
        step = args.segment_size - args.overlap
        sid = 0
        for i in range(0, len(imgs), step):
            seg = imgs[i:i + args.segment_size]
            if len(seg) < 2:
                break
            out = tmp / f"seg_{sid:03d}.png"
            print(f"[SEGMENT {sid}] images {i} ~ {i+len(seg)-1}")
            stitch_one_segment(
                seg, out,
                work_scale=args.work_scale,
                seam_scale=args.seam_scale,
                compose_scale=args.compose_scale,
                max_features=args.max_features,
                use_orb=args.use_orb,
                min_features=args.min_features,
                allow_low_features=False
            )
            outs.append(out)
            sid += 1

        print("[FINAL] stitching segments")
        stitch_one_segment(
            outs, Path(result_path),
            work_scale=max(args.work_scale, 0.3),
            seam_scale=max(args.seam_scale, 0.1),
            compose_scale=max(args.compose_scale, 0.4),
            max_features=args.max_features,
            use_orb=args.use_orb,
            min_features=min(20, args.min_features),
            allow_low_features=True
        )
        print("[DONE]", result_path)

    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
