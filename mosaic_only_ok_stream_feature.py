# -*- coding: utf-8 -*-
"""
Streaming mosaic implementation with overlap-based local shift fitting.
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy.ndimage import binary_closing, binary_fill_holes, generate_binary_structure, iterate_structure


def extract_valid_footprint(
    src: rasterio.io.DatasetReader,
    white_threshold: int = 248,
    close_kernel_size: int = 1,
) -> np.ndarray:
    data = src.read().astype(np.float32)

    if data.shape[0] > 1:
        gray = np.mean(data, axis=0)
    else:
        gray = data[0]

    valid = gray < white_threshold

    if close_kernel_size > 1:
        structure = iterate_structure(generate_binary_structure(2, 1), max(1, close_kernel_size // 2))
        valid = binary_closing(valid, structure=structure)
    valid = binary_fill_holes(valid)
    return valid.astype(np.uint8)


def _write_footprint_raster(
    src: rasterio.io.DatasetReader,
    footprint_path: Path,
    white_threshold: int = 248,
    close_kernel_size: int = 1,
    tile_size: int = 1024,
):
    tile_size = max(16, int(tile_size // 16) * 16)
    meta = src.meta.copy()
    meta.update(
        {
            "count": 1,
            "dtype": "uint8",
            "nodata": 0,
            "compress": "lzw",
            "BIGTIFF": "YES",
            "tiled": True,
            "blockxsize": tile_size,
            "blockysize": tile_size,
        }
    )

    with rasterio.open(footprint_path, "w", **meta) as fp_ds:
        structure = None
        if close_kernel_size > 1:
            structure = iterate_structure(generate_binary_structure(2, 1), max(1, close_kernel_size // 2))

        for _, window in src.block_windows(1):
            data = src.read(window=window, out_dtype=np.float32)

            if data.shape[0] > 1:
                gray = np.mean(data, axis=0)
            else:
                gray = data[0]

            valid = (gray < white_threshold).astype(np.uint8)
            if structure is not None:
                valid = binary_closing(valid.astype(bool), structure=structure).astype(np.uint8)

            fp_ds.write(valid.astype(np.uint8), 1, window=window)


def _intersects(bounds_a, bounds_b) -> bool:
    left_a, bottom_a, right_a, top_a = bounds_a
    left_b, bottom_b, right_b, top_b = bounds_b
    return not (
        right_a <= left_b
        or right_b <= left_a
        or top_a <= bottom_b
        or top_b <= bottom_a
    )


def _clip_window(window: Window, width: int, height: int):
    col_off = max(0, int(np.floor(window.col_off)))
    row_off = max(0, int(np.floor(window.row_off)))
    col_end = min(width, int(np.ceil(window.col_off + window.width)))
    row_end = min(height, int(np.ceil(window.row_off + window.height)))
    if col_end <= col_off or row_end <= row_off:
        return None
    return Window(
        col_off=col_off,
        row_off=row_off,
        width=col_end - col_off,
        height=row_end - row_off,
    )


def _dataset_target_bounds(src: rasterio.io.DatasetReader, target_crs: CRS):
    if src.crs == target_crs:
        return src.bounds
    return transform_bounds(src.crs, target_crs, *src.bounds, densify_pts=21)


def _compute_output_grid(image_paths, target_crs, resolution_scale: float = 1.0):
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for path in image_paths]
        ref = sources[0]

        if target_crs is None:
            target_crs = ref.crs
        else:
            target_crs = CRS.from_user_input(target_crs)

        bounds_list = [_dataset_target_bounds(src, target_crs) for src in sources]
        min_x = min(bounds.left if hasattr(bounds, "left") else bounds[0] for bounds in bounds_list)
        min_y = min(bounds.bottom if hasattr(bounds, "bottom") else bounds[1] for bounds in bounds_list)
        max_x = max(bounds.right if hasattr(bounds, "right") else bounds[2] for bounds in bounds_list)
        max_y = max(bounds.top if hasattr(bounds, "top") else bounds[3] for bounds in bounds_list)

        # Use the true pixel size magnitude. For rotated/skewed geotransforms,
        # transform.a/e can be near zero and produce absurd output dimensions.
        res_x = float(ref.res[0]) * resolution_scale
        res_y = float(ref.res[1]) * resolution_scale
        width = int(np.ceil((max_x - min_x) / res_x))
        height = int(np.ceil((max_y - min_y) / res_y))
        out_transform = Affine(res_x, 0, min_x, 0, -res_y, max_y)

        meta = ref.meta.copy()
        meta.update(
            {
                "height": height,
                "width": width,
                "transform": out_transform,
                "crs": target_crs,
            }
        )
        return meta, bounds_list


def _shift_bounds(bounds, transform, col_shift: int, row_shift: int):
    x_shift = col_shift * transform.a
    y_shift = row_shift * transform.e
    left, bottom, right, top = bounds
    return left + x_shift, bottom + y_shift, right + x_shift, top + y_shift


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


def _gray_from_block(block: np.ndarray) -> np.ndarray:
    if block.ndim == 3 and block.shape[0] > 1:
        return np.mean(block, axis=0, dtype=np.float32)
    if block.ndim == 3:
        return block[0].astype(np.float32, copy=False)
    return block.astype(np.float32, copy=False)


def _zero_shift_model():
    return np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), 0, 0.0


def _normalize_to_u8(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    output = np.zeros_like(gray, dtype=np.uint8)
    if np.count_nonzero(mask) < 64:
        return output

    values = gray[mask]
    low = float(np.percentile(values, 2))
    high = float(np.percentile(values, 98))
    if high <= low:
        high = low + 1.0

    scaled = np.clip((gray - low) / (high - low), 0.0, 1.0)
    output[mask] = np.round(scaled[mask] * 255.0).astype(np.uint8)
    return output


def _create_feature_detector():
    if hasattr(cv2, "SIFT_create"):
        return "sift", cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.01)
    return "orb", cv2.ORB_create(nfeatures=6000, scaleFactor=1.2, nlevels=8)


def _match_descriptors(des1, des2, detector_name: str):
    if detector_name == "sift":
        matcher = cv2.FlannBasedMatcher(
            dict(algorithm=1, trees=5),
            dict(checks=64),
        )
    else:
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    return matcher.knnMatch(des1, des2, k=2)


def _estimate_feature_shift_model(
    existing_block: np.ndarray,
    current_block: np.ndarray,
    overlap_mask: np.ndarray,
    overview_window: Window,
    scale: int,
    max_shift_pixels: int,
):
    existing_gray = _gray_from_block(existing_block)
    current_gray = _gray_from_block(current_block)
    existing_u8 = _normalize_to_u8(existing_gray, overlap_mask)
    current_u8 = _normalize_to_u8(current_gray, overlap_mask)
    mask_u8 = (overlap_mask.astype(np.uint8) * 255)

    detector_name, detector = _create_feature_detector()
    kp_existing, des_existing = detector.detectAndCompute(existing_u8, mask_u8)
    kp_current, des_current = detector.detectAndCompute(current_u8, mask_u8)
    if des_existing is None or des_current is None:
        return None
    if len(kp_existing) < 12 or len(kp_current) < 12:
        return None

    raw_matches = _match_descriptors(des_current, des_existing, detector_name)
    good_matches = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)
    if len(good_matches) < 12:
        return None

    current_pts = np.float32([kp_current[m.queryIdx].pt for m in good_matches])
    existing_pts = np.float32([kp_existing[m.trainIdx].pt for m in good_matches])
    matrix, inliers = cv2.estimateAffine2D(
        current_pts,
        existing_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0,
        maxIters=4000,
        confidence=0.99,
    )
    if matrix is None or inliers is None:
        return None

    inlier_mask = inliers.ravel().astype(bool)
    if np.count_nonzero(inlier_mask) < 8:
        return None

    sample_points = []
    sample_shifts = []
    for current_pt, existing_pt in zip(current_pts[inlier_mask], existing_pts[inlier_mask]):
        full_x = float(overview_window.col_off + current_pt[0] * scale)
        full_y = float(overview_window.row_off + current_pt[1] * scale)
        shift_x = float(np.clip((existing_pt[0] - current_pt[0]) * scale, -max_shift_pixels, max_shift_pixels))
        shift_y = float(np.clip((existing_pt[1] - current_pt[1]) * scale, -max_shift_pixels, max_shift_pixels))
        sample_points.append((full_x, full_y))
        sample_shifts.append((shift_x, shift_y))

    coeff_x, coeff_y = _fit_affine_shift_model(sample_points, sample_shifts)
    response = float(np.count_nonzero(inlier_mask) / len(good_matches))
    return coeff_x, coeff_y, int(np.count_nonzero(inlier_mask)), response, detector_name


def _prepare_phase_input(gray: np.ndarray, mask: np.ndarray):
    if np.count_nonzero(mask) < 256:
        return None

    values = gray[mask]
    mean = float(values.mean())
    std = float(values.std())
    if std < 1e-6:
        return None

    prepared = np.zeros_like(gray, dtype=np.float32)
    prepared[mask] = (gray[mask] - mean) / std
    return prepared


def _estimate_phase_shift(reference: np.ndarray, moving: np.ndarray):
    cross_power = np.fft.fft2(reference) * np.conj(np.fft.fft2(moving))
    magnitude = np.abs(cross_power)
    cross_power /= np.where(magnitude == 0, 1.0, magnitude)
    correlation = np.fft.ifft2(cross_power)
    correlation = np.abs(correlation)
    peak_row, peak_col = np.unravel_index(np.argmax(correlation), correlation.shape)

    if peak_row > correlation.shape[0] // 2:
        peak_row -= correlation.shape[0]
    if peak_col > correlation.shape[1] // 2:
        peak_col -= correlation.shape[1]

    return int(peak_col), int(peak_row), float(correlation.max())


def _fit_affine_shift_model(sample_points, sample_shifts):
    coords = np.column_stack(
        [
            np.asarray([point[0] for point in sample_points], dtype=np.float64),
            np.asarray([point[1] for point in sample_points], dtype=np.float64),
            np.ones(len(sample_points), dtype=np.float64),
        ]
    )
    shift_x = np.asarray([shift[0] for shift in sample_shifts], dtype=np.float64)
    shift_y = np.asarray([shift[1] for shift in sample_shifts], dtype=np.float64)
    coeff_x, _, _, _ = np.linalg.lstsq(coords, shift_x, rcond=None)
    coeff_y, _, _, _ = np.linalg.lstsq(coords, shift_y, rcond=None)
    return coeff_x, coeff_y


def _predict_affine_shift(coeff_x, coeff_y, x, y, max_shift_pixels):
    pred_x = int(np.clip(np.round(coeff_x[0] * x + coeff_x[1] * y + coeff_x[2]), -max_shift_pixels, max_shift_pixels))
    pred_y = int(np.clip(np.round(coeff_y[0] * x + coeff_y[1] * y + coeff_y[2]), -max_shift_pixels, max_shift_pixels))
    return pred_x, pred_y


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


def _estimate_shift_model(
    dst,
    filled_ds,
    data_vrt,
    footprint_vrt,
    bounds,
    out_transform,
    width,
    height,
    bands,
    max_overview_size: int = 1024,
    max_shift_pixels: int = 256,
):
    x_range, y_range = _block_range_for_bounds(bounds, out_transform, width, height, max_overview_size)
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
        indexes=list(range(1, bands + 1)),
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    current_mask = footprint_vrt.read(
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

    overlap_mask = current_mask & existing_mask
    if np.count_nonzero(overlap_mask) < 1024:
        return _zero_shift_model()

    existing_block = dst.read(
        indexes=list(range(1, bands + 1)),
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )

    feature_result = _estimate_feature_shift_model(
        existing_block,
        current_block,
        overlap_mask,
        overview_window,
        scale,
        max_shift_pixels,
    )
    if feature_result is not None:
        coeff_x, coeff_y, sample_count, response, detector_name = feature_result
        print(
            f"    feature matcher: {detector_name}, inliers={sample_count}, response={response:.4f}",
            flush=True,
        )
        return coeff_x, coeff_y, sample_count, response

    reference = _prepare_phase_input(_gray_from_block(existing_block), overlap_mask)
    moving = _prepare_phase_input(_gray_from_block(current_block), overlap_mask)
    if reference is None or moving is None:
        return _zero_shift_model()

    overlap_rows, overlap_cols = np.where(overlap_mask)
    row_min = int(overlap_rows.min())
    row_max = int(overlap_rows.max())
    col_min = int(overlap_cols.min())
    col_max = int(overlap_cols.max())
    patch_size = max(96, min(192, min(out_h, out_w) // 3))
    patch_half = patch_size // 2
    sample_rows = np.linspace(row_min + patch_half, row_max - patch_half, num=4, dtype=int)
    sample_cols = np.linspace(col_min + patch_half, col_max - patch_half, num=4, dtype=int)

    sample_points = []
    sample_shifts = []
    responses = []
    max_shift_small = max(2, int(np.ceil(max_shift_pixels / scale)))

    for center_row in sample_rows:
        for center_col in sample_cols:
            row_start = max(0, center_row - patch_half)
            row_end = min(out_h, center_row + patch_half)
            col_start = max(0, center_col - patch_half)
            col_end = min(out_w, center_col + patch_half)
            patch_mask = overlap_mask[row_start:row_end, col_start:col_end]
            if np.count_nonzero(patch_mask) < patch_mask.size * 0.25:
                continue

            reference_patch = _prepare_phase_input(
                _gray_from_block(existing_block[:, row_start:row_end, col_start:col_end]),
                patch_mask,
            )
            moving_patch = _prepare_phase_input(
                _gray_from_block(current_block[:, row_start:row_end, col_start:col_end]),
                patch_mask,
            )
            if reference_patch is None or moving_patch is None:
                continue

            shift_x_small, shift_y_small, response = _estimate_phase_shift(reference_patch, moving_patch)
            if abs(shift_x_small) > max_shift_small or abs(shift_y_small) > max_shift_small:
                continue

            sample_points.append(
                (
                    float(overview_window.col_off + center_col * scale),
                    float(overview_window.row_off + center_row * scale),
                )
            )
            sample_shifts.append((float(shift_x_small * scale), float(shift_y_small * scale)))
            responses.append(response)

    if len(sample_points) < 3:
        shift_x_small, shift_y_small, response = _estimate_phase_shift(reference, moving)
        shift_x = int(np.clip(np.round(shift_x_small * scale), -max_shift_pixels, max_shift_pixels))
        shift_y = int(np.clip(np.round(shift_y_small * scale), -max_shift_pixels, max_shift_pixels))
        coeff_x = np.array([0.0, 0.0, float(shift_x)])
        coeff_y = np.array([0.0, 0.0, float(shift_y)])
        return coeff_x, coeff_y, 1, response

    coeff_x, coeff_y = _fit_affine_shift_model(sample_points, sample_shifts)
    residuals = []
    for point, shift in zip(sample_points, sample_shifts):
        pred_x, pred_y = _predict_affine_shift(coeff_x, coeff_y, point[0], point[1], max_shift_pixels)
        residuals.append(abs(pred_x - shift[0]) + abs(pred_y - shift[1]))

    inlier_points = []
    inlier_shifts = []
    threshold = max(3.0, float(np.median(residuals) * 2.5))
    for point, shift, residual in zip(sample_points, sample_shifts, residuals):
        if residual <= threshold:
            inlier_points.append(point)
            inlier_shifts.append(shift)

    if len(inlier_points) >= 3 and len(inlier_points) < len(sample_points):
        coeff_x, coeff_y = _fit_affine_shift_model(inlier_points, inlier_shifts)

    return coeff_x, coeff_y, len(inlier_points) if inlier_points else len(sample_points), float(np.mean(responses))


def mosaic_with_footprint_stream_feature(
    input_folder: Path,
    output_tif: Path,
    target_crs: str | CRS | None = None,
    nodata: int = 0,
    block_size: int = 1024,
    resolution_scale: float = 1.0,
    white_threshold: int = 248,
    close_kernel_size: int = 1,
    enable_alignment: bool = True,
    max_alignment_shift: int = 256,
):
    image_paths = sorted(input_folder.glob("*.tif"))
    if not image_paths:
        raise RuntimeError("No input tif found")
    if resolution_scale <= 0:
        raise ValueError("resolution_scale must be > 0")

    tile_size = max(16, int(block_size // 16) * 16)
    output_meta, target_bounds_list = _compute_output_grid(
        image_paths,
        target_crs,
        resolution_scale=resolution_scale,
    )
    dtype_name = np.dtype(output_meta["dtype"]).name
    predictor = 2 if np.issubdtype(np.dtype(output_meta["dtype"]), np.integer) else 3
    output_meta.update(
        {
            "nodata": nodata,
            "compress": "lzw",
            "tiled": True,
            "BIGTIFF": "YES",
            "SPARSE_OK": "TRUE",
            "predictor": predictor,
            "blockxsize": tile_size,
            "blockysize": tile_size,
        }
    )

    filled_meta = output_meta.copy()
    filled_meta.update(
        {
            "count": 1,
            "dtype": "uint8",
            "nodata": 0,
            "compress": "lzw",
            "BIGTIFF": "YES",
            "tiled": True,
            "SPARSE_OK": "TRUE",
            "blockxsize": tile_size,
            "blockysize": tile_size,
        }
    )

    bands = output_meta["count"]
    out_dtype = np.dtype(output_meta["dtype"])
    width = output_meta["width"]
    height = output_meta["height"]
    out_transform = output_meta["transform"]
    target_crs = output_meta["crs"]
    approx_gib = (bands * width * height * np.dtype(output_meta["dtype"]).itemsize) / (1024 ** 3)
    print(
        f"output grid: {width} x {height}, dtype={dtype_name}, approx raw size={approx_gib:.2f} GiB, resolution_scale={resolution_scale}",
        flush=True,
    )

    with TemporaryDirectory(dir=str(output_tif.parent)) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        filled_path = temp_dir / f"{output_tif.stem}_filled.tif"

        with rasterio.open(output_tif, "w+", **output_meta) as dst, rasterio.open(
            filled_path,
            "w+",
            **filled_meta,
        ) as filled_ds:
            for index, image_path in enumerate(image_paths):
                with rasterio.open(image_path) as src:
                    footprint_path = temp_dir / f"footprint_{index:04d}.tif"
                    print(f"[{index + 1}/{len(image_paths)}] building footprint: {image_path.name}", flush=True)
                    _write_footprint_raster(
                        src,
                        footprint_path,
                        white_threshold=white_threshold,
                        close_kernel_size=close_kernel_size,
                        tile_size=tile_size,
                    )

                    source_target_bounds = target_bounds_list[index]

                    with rasterio.open(footprint_path) as footprint_ds:
                        print(f"[{index + 1}/{len(image_paths)}] writing mosaic blocks: {image_path.name}", flush=True)
                        with WarpedVRT(
                            src,
                            crs=target_crs,
                            transform=out_transform,
                            width=width,
                            height=height,
                            resampling=Resampling.bilinear,
                        ) as data_vrt, WarpedVRT(
                            footprint_ds,
                            crs=target_crs,
                            transform=out_transform,
                            width=width,
                            height=height,
                            resampling=Resampling.nearest,
                            src_nodata=0,
                            nodata=0,
                        ) as footprint_vrt:
                            coeff_x = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                            coeff_y = np.array([0.0, 0.0, 0.0], dtype=np.float64)
                            if enable_alignment and index > 0:
                                coeff_x, coeff_y, sample_count, response = _estimate_shift_model(
                                    dst,
                                    filled_ds,
                                    data_vrt,
                                    footprint_vrt,
                                    source_target_bounds,
                                    out_transform,
                                    width,
                                    height,
                                    bands,
                                    max_shift_pixels=max_alignment_shift,
                                )
                                print(
                                    f"[{index + 1}/{len(image_paths)}] shift model: samples={sample_count}, response={response:.4f}, dx={coeff_x.tolist()}, dy={coeff_y.tolist()}",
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

                            for y in y_range:
                                for x in x_range:
                                    block_height = min(block_size, height - y)
                                    block_width = min(block_size, width - x)
                                    window = Window(x, y, block_width, block_height)
                                    block_bounds = rasterio.windows.bounds(window, out_transform)

                                    if not _intersects(shifted_bounds, block_bounds):
                                        continue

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
                                    footprint_block = footprint_vrt.read(1, window=src_window, out_dtype=np.uint8)
                                    if not np.any(footprint_block == 1):
                                        continue

                                    filled_block = filled_ds.read(1, window=window).astype(bool)
                                    filled_local = filled_block[row_slice, col_slice]
                                    write_mask = (footprint_block == 1) & (~filled_local)
                                    if not np.any(write_mask):
                                        continue

                                    data_block = data_vrt.read(
                                        indexes=list(range(1, bands + 1)),
                                        window=src_window,
                                        out_dtype=np.float32,
                                    )
                                    out_block = dst.read(window=window, out_dtype=np.float32)
                                    out_local = out_block[:, row_slice, col_slice]
                                    out_local[:, write_mask] = data_block[:, write_mask]
                                    dst.write(out_block.astype(out_dtype, copy=False), window=window)

                                    filled_u8 = filled_block.astype(np.uint8)
                                    filled_local_u8 = filled_u8[row_slice, col_slice]
                                    filled_local_u8[write_mask] = 1
                                    filled_ds.write(filled_u8, 1, window=window)

    print(f"mosaic finished: {output_tif}")


if __name__ == "__main__":
    mosaic_with_footprint_stream_feature(
        input_folder=Path(r"C:\xjy\mosaic\data\2D-SAR-Strip"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_only_ok_stream_feature_2D-SAR-Strip_1.tif"),
        target_crs=None,
        block_size=1024,
    )
