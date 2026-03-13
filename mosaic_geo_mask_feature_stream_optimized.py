from __future__ import annotations
from collections import OrderedDict
from contextlib import nullcontext
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window
import time

from mosaic_geo_mask_stream import (
    _build_output_creation_options,
    _clip_window,
    _compute_output_grid,
    _intersects,
    _normalize_to_uint8,
    _resolve_output_nodata,
    _write_valid_mask_raster,
    export_preview_image,
)


"""
Streaming mosaic for georeferenced strip imagery with optional feature refinement.

Workflow:
1. Use georeferencing to place each image into a shared output grid.
2. In overlap regions, try feature matching to estimate a local shift model.
3. If feature matching fails or overlap is insufficient, keep the original geolocation.
4. Write the final mosaic block by block to keep memory usage bounded.
"""



def _zero_shift_model():
    return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 0, 0.0, "geo-only"



def _gray_from_block(block: np.ndarray) -> np.ndarray:
    if block.ndim == 3 and block.shape[0] > 1:
        return np.mean(block, axis=0, dtype=np.float32)
    if block.ndim == 3:
        return block[0].astype(np.float32, copy=False)
    return block.astype(np.float32, copy=False)



def _create_feature_detector(preferred: str = "auto"):
    detector_name = preferred.lower()
    if detector_name not in {"auto", "sift", "orb"}:
        raise ValueError("feature_detector must be 'auto', 'sift', or 'orb'")

    if detector_name in {"auto", "sift"} and hasattr(cv2, "SIFT_create"):
        return "sift", cv2.SIFT_create(nfeatures=2000, contrastThreshold=0.02)

    return "orb", cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=6, fastThreshold=12)



def _create_feature_matcher(detector_name: str):
    if detector_name == "sift":
        return cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5),
            dict(checks=64),
        )
    return cv2.BFMatcher(cv2.NORM_HAMMING)



def _match_descriptors(des1, des2, detector_name: str):
    matcher = _create_feature_matcher(detector_name)
    return matcher.knnMatch(des1, des2, k=2)



@lru_cache(maxsize=32)
def _ellipse_kernel(kernel_size: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))



@lru_cache(maxsize=16)
def _band_indexes(count: int):
    return tuple(range(1, count + 1))



def _fit_affine_shift_model(sample_points, sample_shifts):
    shift_x = np.asarray([shift[0] for shift in sample_shifts], dtype=np.float64)
    shift_y = np.asarray([shift[1] for shift in sample_shifts], dtype=np.float64)

    median_x = float(np.median(shift_x))
    median_y = float(np.median(shift_y))
    mad_x = float(np.median(np.abs(shift_x - median_x)))
    mad_y = float(np.median(np.abs(shift_y - median_y)))
    threshold_x = max(2.0, mad_x * 3.0)
    threshold_y = max(2.0, mad_y * 3.0)
    inlier_mask = (np.abs(shift_x - median_x) <= threshold_x) & (np.abs(shift_y - median_y) <= threshold_y)

    if np.any(inlier_mask):
        final_x = float(np.median(shift_x[inlier_mask]))
        final_y = float(np.median(shift_y[inlier_mask]))
    else:
        final_x = median_x
        final_y = median_y

    coeff_x = np.array([0.0, 0.0, final_x], dtype=np.float64)
    coeff_y = np.array([0.0, 0.0, final_y], dtype=np.float64)
    return coeff_x, coeff_y



def _select_axis_shift(direction_results, axis: str):
    if not direction_results:
        return 0.0, []

    axis_index = 0 if axis == "x" else 1
    values = np.asarray([result["shift"][axis_index] for result in direction_results], dtype=np.float64)
    weights = np.asarray(
        [max(1.0, float(result["inliers"]) * max(0.05, float(result["response"]))) for result in direction_results],
        dtype=np.float64,
    )

    if values.size == 1:
        return float(values[0]), [direction_results[0]["name"]]

    spread = float(np.std(values))
    threshold = max(40.0, spread * 1.5)
    best_mask = np.ones(values.shape[0], dtype=bool)
    best_score = -1.0
    for center in values:
        mask = np.abs(values - center) <= threshold
        score = float(weights[mask].sum())
        if score > best_score:
            best_score = score
            best_mask = mask

    selected_values = values[best_mask]
    selected_weights = weights[best_mask]
    final_value = float(np.sum(selected_values * selected_weights) / np.sum(selected_weights))
    selected_dirs = [direction_results[idx]["name"] for idx, keep in enumerate(best_mask) if keep]
    return final_value, selected_dirs



def _predict_affine_shift(coeff_x, coeff_y, x, y, max_shift_pixels):
    pred_x = int(np.clip(np.round(coeff_x[0] * x + coeff_x[1] * y + coeff_x[2]), -max_shift_pixels, max_shift_pixels))
    pred_y = int(np.clip(np.round(coeff_y[0] * x + coeff_y[1] * y + coeff_y[2]), -max_shift_pixels, max_shift_pixels))
    return pred_x, pred_y



def _expand_bounds(bounds, transform, padding_pixels: int):
    pad_x = abs(transform.a) * padding_pixels
    pad_y = abs(transform.e) * padding_pixels
    left, bottom, right, top = bounds
    return left - pad_x, bottom - pad_y, right + pad_x, top + pad_y



def _block_range_for_bounds(
    bounds,
    transform,
    width,
    height,
    block_size,
    pixel_shift=(0, 0),
    padding_pixels: int = 0,
):
    left, bottom, right, top = bounds
    left, right = sorted((left, right))
    bottom, top = sorted((bottom, top))

    inv_transform = ~transform
    corner_pixels = [
        inv_transform * (left, top),
        inv_transform * (right, top),
        inv_transform * (left, bottom),
        inv_transform * (right, bottom),
    ]
    cols = [pixel[0] for pixel in corner_pixels]
    rows = [pixel[1] for pixel in corner_pixels]

    window = _clip_window(
        Window(
            col_off=int(np.floor(min(cols))) + pixel_shift[0] - padding_pixels,
            row_off=int(np.floor(min(rows))) + pixel_shift[1] - padding_pixels,
            width=int(np.ceil(max(cols)) - np.floor(min(cols))) + padding_pixels * 2,
            height=int(np.ceil(max(rows)) - np.floor(min(rows))) + padding_pixels * 2,
        ),
        width,
        height,
    )
    if window is None:
        return range(0, 0, block_size), range(0, 0, block_size)

    x_start = int(np.floor(window.col_off / block_size)) * block_size
    y_start = int(np.floor(window.row_off / block_size)) * block_size
    x_stop = int(np.ceil((window.col_off + window.width) / block_size)) * block_size
    y_stop = int(np.ceil((window.row_off + window.height) / block_size)) * block_size

    return (
        range(max(0, x_start), min(width, x_stop), block_size),
        range(max(0, y_start), min(height, y_stop), block_size),
    )



def _source_window_for_shifted_dest(dest_window: Window, col_shift: int, row_shift: int, width: int, height: int):
    src_window = _clip_window(
        Window(
            col_off=dest_window.col_off - col_shift,
            row_off=dest_window.row_off - row_shift,
            width=dest_window.width,
            height=dest_window.height,
        ),
        width,
        height,
    )
    if src_window is None:
        return None

    dest_col_off = int(src_window.col_off + col_shift - dest_window.col_off)
    dest_row_off = int(src_window.row_off + row_shift - dest_window.row_off)
    dest_width = int(src_window.width)
    dest_height = int(src_window.height)
    if dest_width <= 0 or dest_height <= 0:
        return None

    return (
        src_window,
        slice(dest_row_off, dest_row_off + dest_height),
        slice(dest_col_off, dest_col_off + dest_width),
    )



def _mask_bbox(mask: np.ndarray):
    row_active = np.any(mask, axis=1)
    col_active = np.any(mask, axis=0)
    if not np.any(row_active) or not np.any(col_active):
        return None
    row_min = int(np.argmax(row_active))
    row_max = int(row_active.size - np.argmax(row_active[::-1]))
    col_min = int(np.argmax(col_active))
    col_max = int(col_active.size - np.argmax(col_active[::-1]))
    return row_min, row_max, col_min, col_max



def _clamp_region(row_start: int, row_end: int, col_start: int, col_end: int, height: int, width: int):
    row_start = max(0, row_start)
    row_end = min(height, row_end)
    col_start = max(0, col_start)
    col_end = min(width, col_end)
    if row_end <= row_start or col_end <= col_start:
        return None
    return row_start, row_end, col_start, col_end



def _build_feature_candidate_masks(
    existing_mask: np.ndarray,
    current_mask: np.ndarray,
    search_radius_pixels: int,
):
    if search_radius_pixels <= 0:
        shared_mask = existing_mask & current_mask
        return shared_mask, shared_mask

    kernel_size = max(3, search_radius_pixels * 2 + 1)
    kernel = _ellipse_kernel(kernel_size)
    existing_u8 = existing_mask.astype(np.uint8)
    current_u8 = current_mask.astype(np.uint8)
    existing_dilated = cv2.dilate(existing_u8, kernel) > 0
    current_dilated = cv2.dilate(current_u8, kernel) > 0
    existing_candidate = existing_mask & current_dilated
    current_candidate = current_mask & existing_dilated
    return existing_candidate, current_candidate



def _build_directional_windows(current_mask: np.ndarray, search_radius_pixels: int):
    bbox = _mask_bbox(current_mask)
    if bbox is None:
        return []

    row_min, row_max, col_min, col_max = bbox
    height, width = current_mask.shape
    band = max(8, search_radius_pixels * 3)
    margin = max(8, search_radius_pixels * 2)

    top_existing = _clamp_region(
        row_min - band - search_radius_pixels,
        row_min + search_radius_pixels,
        col_min - margin,
        col_max + margin,
        height,
        width,
    )
    top_current = _clamp_region(
        row_min,
        row_min + band,
        col_min - margin,
        col_max + margin,
        height,
        width,
    )
    bottom_existing = _clamp_region(
        row_max - search_radius_pixels,
        row_max + band + search_radius_pixels,
        col_min - margin,
        col_max + margin,
        height,
        width,
    )
    bottom_current = _clamp_region(
        row_max - band,
        row_max,
        col_min - margin,
        col_max + margin,
        height,
        width,
    )
    left_existing = _clamp_region(
        row_min - margin,
        row_max + margin,
        col_min - band - search_radius_pixels,
        col_min + search_radius_pixels,
        height,
        width,
    )
    left_current = _clamp_region(
        row_min - margin,
        row_max + margin,
        col_min,
        col_min + band,
        height,
        width,
    )
    right_existing = _clamp_region(
        row_min - margin,
        row_max + margin,
        col_max - search_radius_pixels,
        col_max + band + search_radius_pixels,
        height,
        width,
    )
    right_current = _clamp_region(
        row_min - margin,
        row_max + margin,
        col_max - band,
        col_max,
        height,
        width,
    )

    directional_pairs = [
        (
            "top",
            top_existing,
            top_current,
        ),
        (
            "bottom",
            bottom_existing,
            bottom_current,
        ),
        (
            "left",
            left_existing,
            left_current,
        ),
        (
            "right",
            right_existing,
            right_current,
        ),
    ]

    full_window = (0, height, 0, width)
    result = [("full", full_window, full_window, full_window)]
    for name, existing_window, current_window in directional_pairs:
        if existing_window is None or current_window is None:
            continue
        row_start = min(existing_window[0], current_window[0])
        row_end = max(existing_window[1], current_window[1])
        col_start = min(existing_window[2], current_window[2])
        col_end = max(existing_window[3], current_window[3])
        result.append((name, (row_start, row_end, col_start, col_end), existing_window, current_window))
    return result



def _estimate_feature_shift_model(
    existing_block: np.ndarray,
    current_block: np.ndarray,
    existing_feature_mask: np.ndarray,
    current_feature_mask: np.ndarray,
    overview_window: Window,
    scale: int,
    max_shift_pixels: int,
    min_inliers: int,
    feature_detector: str = "auto",
):
    detector_name, detector = _create_feature_detector(feature_detector)
    matcher = _create_feature_matcher(detector_name)
    existing_gray = _gray_from_block(existing_block)
    current_gray = _gray_from_block(current_block)
    return _estimate_feature_shift_model_from_gray(
        existing_gray=existing_gray,
        current_gray=current_gray,
        existing_feature_mask=existing_feature_mask,
        current_feature_mask=current_feature_mask,
        overview_window=overview_window,
        scale=scale,
        max_shift_pixels=max_shift_pixels,
        min_inliers=min_inliers,
        detector_name=detector_name,
        detector=detector,
        matcher=matcher,
    )



def _estimate_feature_shift_model_from_gray(
    existing_gray: np.ndarray,
    current_gray: np.ndarray,
    existing_feature_mask: np.ndarray,
    current_feature_mask: np.ndarray,
    overview_window: Window,
    scale: int,
    max_shift_pixels: int,
    min_inliers: int,
    detector_name: str,
    detector,
    matcher,
):
    existing_u8 = _normalize_to_uint8(existing_gray, existing_feature_mask)
    current_u8 = _normalize_to_uint8(current_gray, current_feature_mask)
    existing_mask_u8 = existing_feature_mask.astype(np.uint8) * 255
    current_mask_u8 = current_feature_mask.astype(np.uint8) * 255

    kp_existing, des_existing = detector.detectAndCompute(existing_u8, existing_mask_u8)
    kp_current, des_current = detector.detectAndCompute(current_u8, current_mask_u8)
    if des_existing is None or des_current is None:
        return None
    if len(kp_existing) < min_inliers or len(kp_current) < min_inliers:
        return None

    raw_matches = matcher.knnMatch(des_current, des_existing, k=2)
    good_matches = [pair[0] for pair in raw_matches if len(pair) >= 2 and pair[0].distance < 0.75 * pair[1].distance]
    if len(good_matches) < min_inliers:
        return None

    current_pts = np.float32([kp_current[m.queryIdx].pt for m in good_matches])
    existing_pts = np.float32([kp_existing[m.trainIdx].pt for m in good_matches])
    matrix, inliers = cv2.estimateAffinePartial2D(
        current_pts,
        existing_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=2000,
        confidence=0.99,
    )
    if matrix is None or inliers is None:
        return None

    inlier_mask = inliers.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    if inlier_count < min_inliers:
        return None

    inlier_current_pts = current_pts[inlier_mask]
    inlier_existing_pts = existing_pts[inlier_mask]

    full_points = np.empty_like(inlier_current_pts, dtype=np.float32)
    full_points[:, 0] = overview_window.col_off + inlier_current_pts[:, 0] * scale
    full_points[:, 1] = overview_window.row_off + inlier_current_pts[:, 1] * scale
    shifts = np.clip(
        (inlier_existing_pts - inlier_current_pts) * scale,
        -max_shift_pixels,
        max_shift_pixels,
    )
    sample_points = [tuple(point) for point in full_points.tolist()]
    sample_shifts = [tuple(shift) for shift in shifts.tolist()]

    response = float(inlier_count / len(good_matches))
    return sample_points, sample_shifts, inlier_count, response, detector_name



def _disable_compression_options(profile: dict):
    for key in ("compress", "predictor", "zlevel", "level", "num_threads"):
        profile.pop(key, None)



class _OutputBlockCache:
    def __init__(
        self,
        dst,
        filled_ds,
        band_indexes,
        out_dtype,
        out_nodata,
        max_blocks: int,
    ):
        self.dst = dst
        self.filled_ds = filled_ds
        self.band_indexes = band_indexes
        self.band_count = len(band_indexes)
        self.out_dtype = out_dtype
        self.out_nodata = out_nodata
        self.max_blocks = max(0, int(max_blocks))
        self._entries = OrderedDict()
        self._touched_keys = set()

    @staticmethod
    def _window_key(window: Window):
        return (
            int(window.col_off),
            int(window.row_off),
            int(window.width),
            int(window.height),
        )

    @staticmethod
    def _empty_filled(window: Window):
        return np.zeros((int(window.height), int(window.width)), dtype=np.uint8)

    def _empty_out(self, window: Window):
        return np.full(
            (self.band_count, int(window.height), int(window.width)),
            self.out_nodata,
            dtype=np.float32,
        )

    def _load_entry(self, window: Window):
        key = self._window_key(window)
        if key not in self._touched_keys:
            return {
                "window": window,
                "out_block": self._empty_out(window),
                "filled_block_u8": self._empty_filled(window),
                "dirty": False,
            }

        filled_block_u8 = self.filled_ds.read(1, window=window, out_dtype=np.uint8)
        if np.any(filled_block_u8):
            out_block = self.dst.read(
                indexes=self.band_indexes,
                window=window,
                out_dtype=np.float32,
            )
            out_block[:, filled_block_u8 == 0] = self.out_nodata
        else:
            out_block = self._empty_out(window)

        return {
            "window": window,
            "out_block": out_block,
            "filled_block_u8": filled_block_u8,
            "dirty": False,
        }

    def _flush_entry(self, key, entry):
        if not entry["dirty"]:
            return

        self.dst.write(
            entry["out_block"].astype(self.out_dtype, copy=False),
            window=entry["window"],
        )
        self.filled_ds.write(entry["filled_block_u8"], 1, window=entry["window"])
        entry["dirty"] = False
        self._touched_keys.add(key)

    def _evict_if_needed(self):
        if self.max_blocks <= 0:
            return

        while len(self._entries) > self.max_blocks:
            key, entry = self._entries.popitem(last=False)
            self._flush_entry(key, entry)

    def get(self, window: Window):
        key = self._window_key(window)
        entry = self._entries.get(key)
        if entry is None:
            entry = self._load_entry(window)
            if self.max_blocks > 0:
                self._entries[key] = entry
                self._evict_if_needed()
        else:
            self._entries.move_to_end(key)
        return key, entry

    def mark_dirty(self, key, entry):
        entry["dirty"] = True
        self._touched_keys.add(key)
        if self.max_blocks <= 0:
            self._flush_entry(key, entry)

    def flush_all(self):
        for key, entry in self._entries.items():
            self._flush_entry(key, entry)



def _write_shifted_mosaic_block(
    data_vrt,
    mask_vrt,
    window: Window,
    src_window: Window,
    row_slice: slice,
    col_slice: slice,
    block_cache: _OutputBlockCache,
):
    valid_block_u8 = mask_vrt.read(1, window=src_window, out_dtype=np.uint8)
    valid_mask = valid_block_u8 == 1
    if not np.any(valid_mask):
        return False

    key, entry = block_cache.get(window)
    filled_block_u8 = entry["filled_block_u8"]
    write_mask = valid_mask & (filled_block_u8[row_slice, col_slice] == 0)
    if not np.any(write_mask):
        return False

    data_block = data_vrt.read(
        indexes=block_cache.band_indexes,
        window=src_window,
        out_dtype=np.float32,
    )

    out_local = entry["out_block"][:, row_slice, col_slice]
    out_local[:, write_mask] = data_block[:, write_mask]

    filled_local_u8 = filled_block_u8[row_slice, col_slice]
    filled_local_u8[write_mask] = 1
    block_cache.mark_dirty(key, entry)
    return True



def _estimate_shift_model(
    dst,
    filled_ds,
    data_vrt,
    mask_vrt,
    bounds,
    out_transform,
    width,
    height,
    bands,
    max_overview_size: int = 1024,
    max_shift_pixels: int = 256,
    min_overlap_pixels: int = 1024,
    min_feature_inliers: int = 8,
    feature_detector: str = "auto",
):
    band_indexes = _band_indexes(bands)
    x_range, y_range = _block_range_for_bounds(
        bounds,
        out_transform,
        width,
        height,
        max_overview_size,
        padding_pixels=max_shift_pixels,
    )
    x_values = list(x_range)
    y_values = list(y_range)
    if not x_values or not y_values:
        return _zero_shift_model()

    overview_window = _clip_window(
        Window(
            col_off=min(x_values),
            row_off=min(y_values),
            width=max(x_values) - min(x_values) + max_overview_size,
            height=max(y_values) - min(y_values) + max_overview_size,
        ),
        width,
        height,
    )
    if overview_window is None:
        return _zero_shift_model()

    scale = max(1, int(np.ceil(max(overview_window.width, overview_window.height) / max_overview_size)))
    out_h = max(32, int(np.ceil(overview_window.height / scale)))
    out_w = max(32, int(np.ceil(overview_window.width / scale)))

    current_block = data_vrt.read(
        indexes=band_indexes,
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    current_mask = mask_vrt.read(
        1,
        window=overview_window,
        out_shape=(out_h, out_w),
        out_dtype=np.uint8,
        resampling=Resampling.nearest,
    ) == 1
    existing_mask = filled_ds.read(
        1,
        window=overview_window,
        out_shape=(out_h, out_w),
        out_dtype=np.uint8,
        resampling=Resampling.nearest,
    ).astype(bool)

    search_radius_small = max(1, int(np.ceil(max_shift_pixels / scale)))
    existing_feature_mask, current_feature_mask = _build_feature_candidate_masks(
        existing_mask=existing_mask,
        current_mask=current_mask,
        search_radius_pixels=search_radius_small,
    )
    existing_candidate_pixels = int(np.count_nonzero(existing_feature_mask))
    current_candidate_pixels = int(np.count_nonzero(current_feature_mask))
    if min(existing_candidate_pixels, current_candidate_pixels) < min_overlap_pixels:
        return _zero_shift_model()

    existing_block = dst.read(
        indexes=band_indexes,
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    existing_gray = _gray_from_block(existing_block)
    current_gray = _gray_from_block(current_block)
    detector_name, detector = _create_feature_detector(feature_detector)
    matcher = _create_feature_matcher(detector_name)

    direction_results = []
    best_response = 0.0
    best_detector = "geo-only"
    total_inliers = 0

    for direction_name, roi_window, existing_window, current_window in _build_directional_windows(
        current_feature_mask,
        search_radius_small,
    ):
        row_start, row_end, col_start, col_end = roi_window
        ex_row_start, ex_row_end, ex_col_start, ex_col_end = existing_window
        cur_row_start, cur_row_end, cur_col_start, cur_col_end = current_window

        dir_existing_mask = existing_feature_mask[row_start:row_end, col_start:col_end].copy()
        dir_current_mask = current_feature_mask[row_start:row_end, col_start:col_end].copy()
        dir_existing_mask[: ex_row_start - row_start, :] = False
        dir_existing_mask[ex_row_end - row_start :, :] = False
        dir_existing_mask[:, : ex_col_start - col_start] = False
        dir_existing_mask[:, ex_col_end - col_start :] = False
        # Directional mask for current image is restricted to its edge-specific window.
        dir_current_mask[: cur_row_start - row_start, :] = False
        dir_current_mask[cur_row_end - row_start :, :] = False
        dir_current_mask[:, : cur_col_start - col_start] = False
        dir_current_mask[:, cur_col_end - col_start :] = False

        if np.count_nonzero(dir_existing_mask) < min_overlap_pixels:
            continue
        if np.count_nonzero(dir_current_mask) < min_overlap_pixels:
            continue

        roi_overview_window = Window(
            col_off=overview_window.col_off + col_start * scale,
            row_off=overview_window.row_off + row_start * scale,
            width=max(1, (col_end - col_start) * scale),
            height=max(1, (row_end - row_start) * scale),
        )
        feature_result = _estimate_feature_shift_model_from_gray(
            existing_gray=existing_gray[row_start:row_end, col_start:col_end],
            current_gray=current_gray[row_start:row_end, col_start:col_end],
            existing_feature_mask=dir_existing_mask,
            current_feature_mask=dir_current_mask,
            overview_window=roi_overview_window,
            scale=scale,
            max_shift_pixels=max_shift_pixels,
            min_inliers=min_feature_inliers,
            detector_name=detector_name,
            detector=detector,
            matcher=matcher,
        )
        if feature_result is None:
            continue

        direction_points, direction_shifts, inlier_count, response, detector_name = feature_result
        shift_x_values = np.asarray([shift[0] for shift in direction_shifts], dtype=np.float64)
        shift_y_values = np.asarray([shift[1] for shift in direction_shifts], dtype=np.float64)
        direction_shift_x = float(np.median(shift_x_values))
        direction_shift_y = float(np.median(shift_y_values))
        direction_results.append(
            {
                "name": direction_name,
                "inliers": inlier_count,
                "response": response,
                "detector": detector_name,
                "shift": (direction_shift_x, direction_shift_y),
            }
        )
        total_inliers += inlier_count
        if response > best_response:
            best_response = response
            best_detector = detector_name

    edge_results = [result for result in direction_results if result["name"] != "full"]
    selected_results = edge_results if edge_results else direction_results

    if selected_results:
        horizontal_results = [result for result in selected_results if result["name"] in {"left", "right"}]
        vertical_results = [result for result in selected_results if result["name"] in {"top", "bottom"}]
        full_results = [result for result in direction_results if result["name"] == "full"]

        dx_sources = horizontal_results if horizontal_results else full_results if full_results else selected_results
        dy_sources = vertical_results if vertical_results else full_results if full_results else selected_results

        dx_value, dx_keep = _select_axis_shift(dx_sources, "x")
        dy_value, dy_keep = _select_axis_shift(dy_sources, "y")
        coeff_x = np.array([0.0, 0.0, dx_value], dtype=np.float64)
        coeff_y = np.array([0.0, 0.0, dy_value], dtype=np.float64)

        matched_dirs = [
            f"{result['name']}:{result['inliers']}@({result['shift'][0]:.1f},{result['shift'][1]:.1f})"
            for result in selected_results
        ]
        matcher_name = f"{best_detector}[dx:{'/'.join(dx_keep)};dy:{'/'.join(dy_keep)};{','.join(matched_dirs)}]"
        return coeff_x, coeff_y, total_inliers, best_response, matcher_name

    return _zero_shift_model()



def mosaic_with_geodata_mask_feature_stream(
    input_folder: Path,
    output_tif: Path,
    target_crs: str | CRS | None = None,
    nodata=None,
    block_size: int = 1024,
    resolution_scale: float = 1.0,
    validity_strategy: str = "mask",
    white_threshold: int = 248,
    close_kernel_size: int = 0,
    fill_holes: bool = False,
    data_resampling: Resampling = Resampling.bilinear,
    enable_feature_alignment: bool = True,
    max_alignment_shift: int = 256,
    feature_overview_size: int = 768,
    min_overlap_pixels: int = 1024,
    min_feature_inliers: int = 8,
    feature_detector: str = "orb",
    output_block_cache_size: int = 16,
    enable_output_compression: bool = True,
    enable_preview: bool = True,
    gdal_num_threads: int | str | None = None,
    preview_path: Path | None = None,
    preview_max_size: int = 4096,
    preview_jpeg_quality: int = 92,
) -> None:
    image_paths = sorted(input_folder.glob("*.tif"))
    if not image_paths:
        raise RuntimeError("No input tif found")
    if resolution_scale <= 0:
        raise ValueError("resolution_scale must be > 0")
    if block_size < 16:
        raise ValueError("block_size must be >= 16")
    if max_alignment_shift < 0:
        raise ValueError("max_alignment_shift must be >= 0")
    if output_block_cache_size < 0:
        raise ValueError("output_block_cache_size must be >= 0")
    if feature_detector.lower() not in {"auto", "sift", "orb"}:
        raise ValueError("feature_detector must be 'auto', 'sift', or 'orb'")
    if isinstance(gdal_num_threads, int) and gdal_num_threads <= 0:
        raise ValueError("gdal_num_threads must be > 0")
    if preview_path is not None and preview_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("preview_path must end with .png, .jpg, or .jpeg")

    output_tif.parent.mkdir(parents=True, exist_ok=True)
    preview_target = preview_path if enable_preview else None
    timer_totals = {
        "mask_build": 0.0,
        "align": 0.0,
        "write_blocks": 0.0,
        "preview": 0.0,
    }
    stats = {
        "candidate_blocks": 0,
        "written_blocks": 0,
    }

    tile_size = max(16, int(block_size // 16) * 16)
    output_meta, target_bounds_list, ref_nodata = _compute_output_grid(
        image_paths=image_paths,
        target_crs=target_crs,
        resolution_scale=resolution_scale,
    )

    out_dtype = np.dtype(output_meta["dtype"])
    out_nodata = _resolve_output_nodata(
        requested_nodata=nodata,
        reference_nodata=ref_nodata,
        dtype=out_dtype,
    )
    bands = output_meta["count"]
    band_indexes = _band_indexes(bands)
    width = output_meta["width"]
    height = output_meta["height"]
    out_transform = output_meta["transform"]
    target_crs = output_meta["crs"]
    approx_gib = (bands * width * height * out_dtype.itemsize) / (1024 ** 3)

    output_options, output_profile = _build_output_creation_options(
        out_dtype=out_dtype,
        out_nodata=out_nodata,
        tile_size=tile_size,
        approx_raw_gib=approx_gib,
    )
    output_meta.update(output_options)
    if not enable_output_compression:
        _disable_compression_options(output_meta)

    filled_meta = output_meta.copy()
    filled_meta.update(
        {
            "count": 1,
            "dtype": "uint8",
            "nodata": 0,
            "compress": "lzw",
            "BIGTIFF": "YES",
            "SPARSE_OK": "TRUE",
            "tiled": True,
            "blockxsize": tile_size,
            "blockysize": tile_size,
        }
    )
    if not enable_output_compression:
        _disable_compression_options(filled_meta)

    print(
        f"output grid: {width} x {height}, dtype={out_dtype.name}, approx raw size={approx_gib:.2f} GiB, "
        f"validity={validity_strategy}, profile={output_profile}, resolution_scale={resolution_scale}, "
        f"compression={'on' if enable_output_compression else 'off'}, gdal_threads={gdal_num_threads or 'default'}, "
        f"preview={'on' if preview_target is not None else 'off'}, detector={feature_detector}",
        flush=True,
    )

    env_options = {}
    if gdal_num_threads is not None:
        env_options["GDAL_NUM_THREADS"] = str(gdal_num_threads)

    env_context = rasterio.Env(**env_options) if env_options else nullcontext()
    with env_context:
        with TemporaryDirectory(dir=str(output_tif.parent)) as temp_dir_name:
            temp_dir = Path(temp_dir_name)
            filled_path = temp_dir / f"{output_tif.stem}_filled.tif"

            with rasterio.open(output_tif, "w+", **output_meta) as dst, rasterio.open(
                filled_path,
                "w+",
                **filled_meta,
            ) as filled_ds:
                block_cache = _OutputBlockCache(
                    dst=dst,
                    filled_ds=filled_ds,
                    band_indexes=band_indexes,
                    out_dtype=out_dtype,
                    out_nodata=out_nodata,
                    max_blocks=output_block_cache_size,
                )
                for index, image_path in enumerate(image_paths):
                    block_cache.flush_all()
                    with rasterio.open(image_path) as src:
                        mask_path = temp_dir / f"valid_mask_{index:04d}.tif"
                        print(f"[{index + 1}/{len(image_paths)}] building valid mask: {image_path.name}", flush=True)
                        mask_time1 = time.perf_counter()
                        _write_valid_mask_raster(
                            src=src,
                            mask_path=mask_path,
                            validity_strategy=validity_strategy,
                            white_threshold=white_threshold,
                            close_kernel_size=close_kernel_size,
                            fill_holes=fill_holes,
                            tile_size=tile_size,
                        )
                        mask_elapsed = time.perf_counter() - mask_time1
                        timer_totals["mask_build"] += mask_elapsed
                        print(
                            f"[{index + 1}/{len(image_paths)}] mask time={mask_elapsed:.2f}s",
                            flush=True,
                        )

                        source_target_bounds = target_bounds_list[index]

                        with rasterio.open(mask_path) as mask_ds:
                            print(f"[{index + 1}/{len(image_paths)}] writing mosaic blocks: {image_path.name}", flush=True)
                            with WarpedVRT(
                                src,
                                crs=target_crs,
                                transform=out_transform,
                                width=width,
                                height=height,
                                resampling=data_resampling,
                            ) as data_vrt, WarpedVRT(
                                mask_ds,
                                crs=target_crs,
                                transform=out_transform,
                                width=width,
                                height=height,
                                resampling=Resampling.nearest,
                                src_nodata=0,
                                nodata=0,
                            ) as mask_vrt:
                                coeff_x = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                                coeff_y = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                                matcher_name = "geo-only"
                                sample_count = 0
                                response = 0.0

                                if enable_feature_alignment and index > 0:
                                    align_time1 = time.perf_counter()
                                    coeff_x, coeff_y, sample_count, response, matcher_name = _estimate_shift_model(
                                        dst=dst,
                                        filled_ds=filled_ds,
                                        data_vrt=data_vrt,
                                        mask_vrt=mask_vrt,
                                        bounds=source_target_bounds,
                                        out_transform=out_transform,
                                        width=width,
                                        height=height,
                                        bands=bands,
                                        max_overview_size=feature_overview_size,
                                        max_shift_pixels=max_alignment_shift,
                                        min_overlap_pixels=min_overlap_pixels,
                                        min_feature_inliers=min_feature_inliers,
                                        feature_detector=feature_detector,
                                    )
                                    align_elapsed = time.perf_counter() - align_time1
                                    timer_totals["align"] += align_elapsed
                                    print(
                                        f"[{index + 1}/{len(image_paths)}] align={matcher_name}, samples={sample_count}, "
                                        f"response={response:.4f}, dx={coeff_x.tolist()}, dy={coeff_y.tolist()}, "
                                        f"time={align_elapsed:.2f}s",
                                        flush=True,
                                    )

                                shifted_bounds = _expand_bounds(source_target_bounds, out_transform, max_alignment_shift)
                                x_range, y_range = _block_range_for_bounds(
                                    source_target_bounds,
                                    out_transform,
                                    width,
                                    height,
                                    block_size,
                                    padding_pixels=max_alignment_shift,
                                )

                                write_time1 = time.perf_counter()
                                image_candidate_blocks = 0
                                image_written_blocks = 0
                                for y in y_range:
                                    for x in x_range:
                                        block_height = min(block_size, height - y)
                                        block_width = min(block_size, width - x)
                                        window = Window(x, y, block_width, block_height)
                                        block_bounds = rasterio.windows.bounds(window, out_transform)

                                        if not _intersects(shifted_bounds, block_bounds):
                                            continue

                                        image_candidate_blocks += 1
                                        center_x = window.col_off + window.width * 0.5
                                        center_y = window.row_off + window.height * 0.5
                                        col_shift, row_shift = _predict_affine_shift(
                                            coeff_x,
                                            coeff_y,
                                            center_x,
                                            center_y,
                                            max_alignment_shift,
                                        )
                                        window_info = _source_window_for_shifted_dest(
                                            window,
                                            col_shift,
                                            row_shift,
                                            width,
                                            height,
                                        )
                                        if window_info is None:
                                            continue

                                        src_window, row_slice, col_slice = window_info
                                        wrote_block = _write_shifted_mosaic_block(
                                            data_vrt=data_vrt,
                                            mask_vrt=mask_vrt,
                                            window=window,
                                            src_window=src_window,
                                            row_slice=row_slice,
                                            col_slice=col_slice,
                                            block_cache=block_cache,
                                        )
                                        if wrote_block:
                                            image_written_blocks += 1
                                write_elapsed = time.perf_counter() - write_time1
                                timer_totals["write_blocks"] += write_elapsed
                                stats["candidate_blocks"] += image_candidate_blocks
                                stats["written_blocks"] += image_written_blocks
                                print(
                                    f"[{index + 1}/{len(image_paths)}] write time={write_elapsed:.2f}s, "
                                    f"candidate_blocks={image_candidate_blocks}, written_blocks={image_written_blocks}",
                                    flush=True,
                                )
                    block_cache.flush_all()

                block_cache.flush_all()

    print(f"mosaic finished: {output_tif}", flush=True)

    if preview_target is not None:
        preview_time1 = time.perf_counter()
        export_preview_image(
            source_tif=output_tif,
            preview_path=preview_target,
            max_size=preview_max_size,
            jpeg_quality=preview_jpeg_quality,
        )
        preview_elapsed = time.perf_counter() - preview_time1
        timer_totals["preview"] += preview_elapsed
        print(f"preview finished: {preview_target}, time={preview_elapsed:.2f}s", flush=True)

    print(
        "timing summary: "
        f"mask_build={timer_totals['mask_build']:.2f}s, "
        f"align={timer_totals['align']:.2f}s, "
        f"write_blocks={timer_totals['write_blocks']:.2f}s, "
        f"preview={timer_totals['preview']:.2f}s, "
        f"candidate_blocks={stats['candidate_blocks']}, "
        f"written_blocks={stats['written_blocks']}",
        flush=True,
    )


if __name__ == "__main__":

    time1 = time.perf_counter()
    mosaic_with_geodata_mask_feature_stream(
        input_folder=Path(r"C:\xjy\mosaic\data\2021-12-21rkzs"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_feature_stream_rkzs_optimized.tif"),
        target_crs=None,
        nodata=None,
        block_size=1024,
        resolution_scale=1.0,
        validity_strategy="mask",
        close_kernel_size=0,
        fill_holes=False,
        enable_feature_alignment=True,
        max_alignment_shift=768,
        feature_overview_size=768,
        min_overlap_pixels=512,
        min_feature_inliers=6,
        feature_detector="orb",
        output_block_cache_size=16,
        enable_output_compression=False,
        enable_preview=False,
        gdal_num_threads=None,
        preview_path=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_feature_stream_rkzs_preview_optimized.jpg"),
        preview_max_size=4096,
        preview_jpeg_quality=92,
    )
    time2 = time.perf_counter()
    print(f"total time: {time2 - time1:.2f} seconds")
