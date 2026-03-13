# -*- coding: utf-8 -*-
"""
Streaming mosaic implementation with one global alignment transform per image.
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


def _window_for_bounds(bounds, transform, width, height, padding_pixels: int = 0):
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
    return _clip_window(
        Window(
            col_off=int(np.floor(min(cols))) - padding_pixels,
            row_off=int(np.floor(min(rows))) - padding_pixels,
            width=int(np.ceil(max(cols)) - np.floor(min(cols))) + padding_pixels * 2,
            height=int(np.ceil(max(rows)) - np.floor(min(rows))) + padding_pixels * 2,
        ),
        width,
        height,
    )


def _block_range_for_window(window: Window | None, width: int, height: int, block_size: int):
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


def _identity_matrix():
    return np.eye(3, dtype=np.float64)


def _is_identity_matrix(matrix: np.ndarray, atol: float = 1e-6):
    return np.allclose(matrix, _identity_matrix(), atol=atol)


def _is_valid_alignment_matrix(
    matrix: np.ndarray,
    max_translation_pixels: int,
    min_scale: float = 0.5,
    max_scale: float = 2.0,
    min_det_abs: float = 1e-4,
):
    if matrix.shape != (3, 3):
        return False
    if not np.all(np.isfinite(matrix)):
        return False
    if not np.allclose(matrix[2], np.array([0.0, 0.0, 1.0]), atol=1e-6):
        return False

    linear = matrix[:2, :2]
    det = float(np.linalg.det(linear))
    if abs(det) < min_det_abs:
        return False

    scale_x = float(np.linalg.norm(linear[:, 0]))
    scale_y = float(np.linalg.norm(linear[:, 1]))
    if not (min_scale <= scale_x <= max_scale and min_scale <= scale_y <= max_scale):
        return False

    translate_x = float(matrix[0, 2])
    translate_y = float(matrix[1, 2])
    if abs(translate_x) > max_translation_pixels or abs(translate_y) > max_translation_pixels:
        return False

    return True


def _to_homogeneous(matrix_2x3: np.ndarray):
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :] = matrix_2x3
    return matrix


def _corner_points(window: Window):
    return np.asarray(
        [
            [window.col_off, window.row_off],
            [window.col_off + window.width, window.row_off],
            [window.col_off, window.row_off + window.height],
            [window.col_off + window.width, window.row_off + window.height],
        ],
        dtype=np.float64,
    )


def _apply_affine_points(matrix: np.ndarray, points: np.ndarray):
    ones = np.ones((points.shape[0], 1), dtype=np.float64)
    homo = np.hstack([points.astype(np.float64), ones])
    transformed = homo @ matrix.T
    return transformed[:, :2]


def _window_from_points(points: np.ndarray, width: int, height: int, padding_pixels: int = 0):
    cols = points[:, 0]
    rows = points[:, 1]
    return _clip_window(
        Window(
            col_off=int(np.floor(cols.min())) - padding_pixels,
            row_off=int(np.floor(rows.min())) - padding_pixels,
            width=int(np.ceil(cols.max()) - np.floor(cols.min())) + padding_pixels * 2,
            height=int(np.ceil(rows.max()) - np.floor(rows.min())) + padding_pixels * 2,
        ),
        width,
        height,
    )


def _transform_window(window: Window | None, matrix: np.ndarray, width: int, height: int, padding_pixels: int = 0):
    if window is None:
        return None
    return _window_from_points(
        _apply_affine_points(matrix, _corner_points(window)),
        width,
        height,
        padding_pixels=padding_pixels,
    )


def _compose_local_affine(global_matrix: np.ndarray, src_window: Window, dest_window: Window):
    src_translate = np.array(
        [
            [1.0, 0.0, float(src_window.col_off)],
            [0.0, 1.0, float(src_window.row_off)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dest_inv_translate = np.array(
        [
            [1.0, 0.0, -float(dest_window.col_off)],
            [0.0, 1.0, -float(dest_window.row_off)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    local_matrix = dest_inv_translate @ global_matrix @ src_translate
    return local_matrix[:2, :].astype(np.float32)


def _source_window_for_dest(dest_window: Window, inv_matrix: np.ndarray, width: int, height: int, padding_pixels: int = 2):
    src_points = _apply_affine_points(inv_matrix, _corner_points(dest_window))
    return _window_from_points(src_points, width, height, padding_pixels=padding_pixels)


def _window_intersection(window_a: Window | None, window_b: Window | None):
    if window_a is None or window_b is None:
        return None

    left = max(window_a.col_off, window_b.col_off)
    top = max(window_a.row_off, window_b.row_off)
    right = min(window_a.col_off + window_a.width, window_b.col_off + window_b.width)
    bottom = min(window_a.row_off + window_a.height, window_b.row_off + window_b.height)
    if right <= left or bottom <= top:
        return None
    return Window(left, top, right - left, bottom - top)


def _window_area(window: Window | None):
    if window is None:
        return 0
    return int(max(0, window.width) * max(0, window.height))


def _expand_window(window: Window | None, padding_pixels: int, width: int, height: int):
    if window is None:
        return None
    return _clip_window(
        Window(
            window.col_off - padding_pixels,
            window.row_off - padding_pixels,
            window.width + padding_pixels * 2,
            window.height + padding_pixels * 2,
        ),
        width,
        height,
    )


def _estimate_feature_affine(
    existing_block: np.ndarray,
    current_block: np.ndarray,
    existing_mask: np.ndarray,
    current_mask: np.ndarray,
    overview_window: Window,
    scale: int,
    max_shift_pixels: int,
):
    existing_gray = _gray_from_block(existing_block)
    current_gray = _gray_from_block(current_block)
    existing_u8 = _normalize_to_u8(existing_gray, existing_mask)
    current_u8 = _normalize_to_u8(current_gray, current_mask)
    existing_mask_u8 = existing_mask.astype(np.uint8) * 255
    current_mask_u8 = current_mask.astype(np.uint8) * 255

    detector_name, detector = _create_feature_detector()
    kp_existing, des_existing = detector.detectAndCompute(existing_u8, existing_mask_u8)
    kp_current, des_current = detector.detectAndCompute(current_u8, current_mask_u8)
    if des_existing is None or des_current is None:
        return None
    if len(kp_existing) < 12 or len(kp_current) < 12:
        return None

    raw_matches = _match_descriptors(des_current, des_existing, detector_name)
    good_matches = []
    for pair in raw_matches:
        if len(pair) < 2:
            continue
        match_0, match_1 = pair
        if match_0.distance < 0.75 * match_1.distance:
            good_matches.append(match_0)
    if len(good_matches) < 12:
        return None

    current_pts_small = np.float32([kp_current[m.queryIdx].pt for m in good_matches])
    existing_pts_small = np.float32([kp_existing[m.trainIdx].pt for m in good_matches])

    offset = np.array([overview_window.col_off, overview_window.row_off], dtype=np.float32)
    scale_arr = np.array([scale, scale], dtype=np.float32)
    current_pts_full = current_pts_small * scale_arr + offset
    existing_pts_full = existing_pts_small * scale_arr + offset

    matrix_2x3, inliers = cv2.estimateAffinePartial2D(
        current_pts_full,
        existing_pts_full,
        method=cv2.RANSAC,
        ransacReprojThreshold=max(2.0, float(scale) * 3.0),
        maxIters=4000,
        confidence=0.99,
    )
    if matrix_2x3 is None or inliers is None:
        return None

    inlier_mask = inliers.ravel().astype(bool)
    inlier_count = int(np.count_nonzero(inlier_mask))
    if inlier_count < 8:
        return None

    matrix = _to_homogeneous(matrix_2x3)
    if not _is_valid_alignment_matrix(matrix, max_shift_pixels):
        return None

    response = float(inlier_count / len(good_matches))
    return matrix, inlier_count, response, detector_name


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


def _estimate_pair_alignment(
    current_data_vrt,
    current_footprint_vrt,
    reference_data_vrt,
    reference_footprint_vrt,
    reference_matrix: np.ndarray,
    overview_window: Window,
    bands,
    width,
    height,
    max_overview_size: int = 1024,
    max_shift_pixels: int = 256,
):
    scale = max(1, int(np.ceil(max(overview_window.width, overview_window.height) / max_overview_size)))
    out_h = max(32, int(np.ceil(overview_window.height / scale)))
    out_w = max(32, int(np.ceil(overview_window.width / scale)))

    current_block, current_mask = _read_aligned_block(
        current_data_vrt,
        current_footprint_vrt,
        _identity_matrix(),
        overview_window,
        bands,
        width,
        height,
        out_shape=(out_h, out_w),
    )
    reference_block, reference_mask = _read_aligned_block(
        reference_data_vrt,
        reference_footprint_vrt,
        reference_matrix,
        overview_window,
        bands,
        width,
        height,
        out_shape=(out_h, out_w),
    )
    if current_block is None or reference_block is None:
        return _identity_matrix(), 0, 0.0, "identity"

    feature_result = _estimate_feature_affine(
        reference_block,
        current_block,
        reference_mask,
        current_mask,
        overview_window,
        scale,
        max_shift_pixels,
    )
    if feature_result is not None:
        matrix, inlier_count, response, detector_name = feature_result
        return matrix, inlier_count, response, f"feature-{detector_name}"

    overlap_mask = current_mask & reference_mask
    if np.count_nonzero(overlap_mask) < 1024:
        return _identity_matrix(), 0, 0.0, "identity"

    reference = _prepare_phase_input(_gray_from_block(reference_block), overlap_mask)
    moving = _prepare_phase_input(_gray_from_block(current_block), overlap_mask)
    if reference is None or moving is None:
        return _identity_matrix(), 0, 0.0, "identity"

    shift_x_small, shift_y_small, response = _estimate_phase_shift(reference, moving)
    shift_x = int(np.clip(np.round(shift_x_small * scale), -max_shift_pixels, max_shift_pixels))
    shift_y = int(np.clip(np.round(shift_y_small * scale), -max_shift_pixels, max_shift_pixels))

    matrix = _identity_matrix()
    matrix[0, 2] = float(shift_x)
    matrix[1, 2] = float(shift_y)
    return matrix, 1, float(response), "phase-translation"


def _warp_block(data_block: np.ndarray, footprint_block: np.ndarray, local_affine: np.ndarray, block_width: int, block_height: int):
    warped_mask = cv2.warpAffine(
        footprint_block.astype(np.uint8),
        local_affine,
        (block_width, block_height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0

    warped_data = np.empty((data_block.shape[0], block_height, block_width), dtype=np.float32)
    for band_index in range(data_block.shape[0]):
        warped_data[band_index] = cv2.warpAffine(
            data_block[band_index].astype(np.float32, copy=False),
            local_affine,
            (block_width, block_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
    return warped_data, warped_mask


def _select_reference_infos(
    current_base_window: Window,
    previous_infos,
    width: int,
    height: int,
    search_padding_pixels: int,
    max_candidates: int = 3,
):
    current_search_window = _expand_window(current_base_window, search_padding_pixels, width, height)
    scored = []
    for info in previous_infos:
        candidate_search_window = _expand_window(info["aligned_window"], search_padding_pixels, width, height)
        overlap_window = _window_intersection(current_search_window, candidate_search_window)
        overlap_area = _window_area(overlap_window)
        if overlap_area <= 0:
            continue
        scored.append((overlap_area, info))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [info for _, info in scored[:max_candidates]]


def _read_aligned_block(
    data_vrt,
    footprint_vrt,
    global_matrix: np.ndarray,
    dest_window: Window,
    bands: int,
    width: int,
    height: int,
    out_shape=None,
):
    if out_shape is None:
        out_height = int(dest_window.height)
        out_width = int(dest_window.width)
    else:
        out_height, out_width = out_shape

    if _is_identity_matrix(global_matrix):
        src_window = _clip_window(dest_window, width, height)
        if src_window is None:
            return None, None
        data_block = data_vrt.read(
            indexes=list(range(1, bands + 1)),
            window=src_window,
            out_shape=(bands, out_height, out_width),
            out_dtype=np.float32,
            resampling=Resampling.bilinear,
        )
        footprint_block = footprint_vrt.read(
            1,
            window=src_window,
            out_shape=(out_height, out_width),
            out_dtype=np.uint8,
            resampling=Resampling.nearest,
        )
        return data_block, footprint_block == 1

    inv_matrix = np.linalg.inv(global_matrix)
    src_window = _source_window_for_dest(dest_window, inv_matrix, width, height, padding_pixels=2)
    if src_window is None:
        return None, None

    data_block = data_vrt.read(
        indexes=list(range(1, bands + 1)),
        window=src_window,
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    footprint_block = footprint_vrt.read(
        1,
        window=src_window,
        out_dtype=np.uint8,
        resampling=Resampling.nearest,
    )
    local_affine = _compose_local_affine(global_matrix, src_window, dest_window)
    return _warp_block(data_block, footprint_block, local_affine, out_width, out_height)


def mosaic_with_footprint_stream_affine(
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
    alignment_search_padding: int | None = None,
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
    if alignment_search_padding is None:
        alignment_search_padding = max(block_size // 2, max_alignment_shift * 2)
    approx_gib = (bands * width * height * np.dtype(output_meta["dtype"]).itemsize) / (1024 ** 3)
    print(
        f"output grid: {width} x {height}, dtype={dtype_name}, approx raw size={approx_gib:.2f} GiB, resolution_scale={resolution_scale}",
        flush=True,
    )

    with TemporaryDirectory(dir=str(output_tif.parent)) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        filled_path = temp_dir / f"{output_tif.stem}_filled.tif"
        previous_infos = []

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
                    base_window = _window_for_bounds(source_target_bounds, out_transform, width, height)
                    if base_window is None:
                        continue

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
                            global_matrix = _identity_matrix()
                            sample_count = 0
                            response = 0.0
                            alignment_mode = "identity"

                            if enable_alignment and previous_infos:
                                candidate_infos = _select_reference_infos(
                                    base_window,
                                    previous_infos,
                                    width,
                                    height,
                                    alignment_search_padding,
                                )
                                best_result = None

                                for candidate in candidate_infos:
                                    with rasterio.open(candidate["image_path"]) as ref_src, rasterio.open(
                                        candidate["footprint_path"]
                                    ) as ref_footprint_ds:
                                        with WarpedVRT(
                                            ref_src,
                                            crs=target_crs,
                                            transform=out_transform,
                                            width=width,
                                            height=height,
                                            resampling=Resampling.bilinear,
                                        ) as ref_data_vrt, WarpedVRT(
                                            ref_footprint_ds,
                                            crs=target_crs,
                                            transform=out_transform,
                                            width=width,
                                            height=height,
                                            resampling=Resampling.nearest,
                                            src_nodata=0,
                                            nodata=0,
                                        ) as ref_footprint_vrt:
                                            current_search_window = _expand_window(
                                                base_window,
                                                alignment_search_padding,
                                                width,
                                                height,
                                            )
                                            candidate_search_window = _expand_window(
                                                candidate["aligned_window"],
                                                alignment_search_padding,
                                                width,
                                                height,
                                            )
                                            overview_window = _window_intersection(
                                                current_search_window,
                                                candidate_search_window,
                                            )
                                            if overview_window is None:
                                                continue

                                            candidate_matrix, candidate_samples, candidate_response, candidate_mode = _estimate_pair_alignment(
                                                data_vrt,
                                                footprint_vrt,
                                                ref_data_vrt,
                                                ref_footprint_vrt,
                                                candidate["global_matrix"],
                                                overview_window,
                                                bands,
                                                width,
                                                height,
                                                max_shift_pixels=max_alignment_shift,
                                            )
                                            score = (candidate_response, candidate_samples, _window_area(overview_window))
                                            if best_result is None or score > best_result["score"]:
                                                best_result = {
                                                    "matrix": candidate_matrix,
                                                    "samples": candidate_samples,
                                                    "response": candidate_response,
                                                    "mode": f"{candidate_mode}@{candidate['image_path'].name}",
                                                    "score": score,
                                                }

                                if best_result is not None:
                                    global_matrix = best_result["matrix"]
                                    sample_count = best_result["samples"]
                                    response = best_result["response"]
                                    alignment_mode = best_result["mode"]

                            if not _is_valid_alignment_matrix(global_matrix, max_alignment_shift):
                                global_matrix = _identity_matrix()
                                sample_count = 0
                                response = 0.0
                                alignment_mode = "identity-invalid-matrix"

                            print(
                                f"[{index + 1}/{len(image_paths)}] alignment: mode={alignment_mode}, samples={sample_count}, response={response:.4f}, matrix={np.round(global_matrix[:2, :], 3).tolist()}",
                                flush=True,
                            )

                            aligned_window = _transform_window(
                                base_window,
                                global_matrix,
                                width,
                                height,
                                padding_pixels=2,
                            )
                            x_range, y_range = _block_range_for_window(aligned_window, width, height, block_size)
                            is_identity = _is_identity_matrix(global_matrix)
                            inv_matrix = None if is_identity else np.linalg.inv(global_matrix)

                            for y in y_range:
                                for x in x_range:
                                    block_height = min(block_size, height - y)
                                    block_width = min(block_size, width - x)
                                    window = Window(x, y, block_width, block_height)

                                    if is_identity:
                                        src_window = _clip_window(window, width, height)
                                        if src_window is None:
                                            continue
                                        footprint_block = footprint_vrt.read(1, window=src_window, out_dtype=np.uint8)
                                        if not np.any(footprint_block == 1):
                                            continue
                                        data_block = data_vrt.read(
                                            indexes=list(range(1, bands + 1)),
                                            window=src_window,
                                            out_dtype=np.float32,
                                        )
                                        warped_data = data_block
                                        warped_mask = footprint_block == 1
                                    else:
                                        src_window = _source_window_for_dest(
                                            window,
                                            inv_matrix,
                                            width,
                                            height,
                                            padding_pixels=2,
                                        )
                                        if src_window is None:
                                            continue

                                        footprint_block = footprint_vrt.read(1, window=src_window, out_dtype=np.uint8)
                                        if not np.any(footprint_block == 1):
                                            continue

                                        data_block = data_vrt.read(
                                            indexes=list(range(1, bands + 1)),
                                            window=src_window,
                                            out_dtype=np.float32,
                                        )
                                        local_affine = _compose_local_affine(global_matrix, src_window, window)
                                        warped_data, warped_mask = _warp_block(
                                            data_block,
                                            footprint_block,
                                            local_affine,
                                            block_width,
                                            block_height,
                                        )

                                    if not np.any(warped_mask):
                                        continue

                                    filled_block = filled_ds.read(1, window=window).astype(bool)
                                    write_mask = warped_mask & (~filled_block)
                                    if not np.any(write_mask):
                                        continue

                                    out_block = dst.read(window=window, out_dtype=np.float32)
                                    out_block[:, write_mask] = warped_data[:, write_mask]
                                    dst.write(out_block.astype(out_dtype, copy=False), window=window)

                                    filled_u8 = filled_block.astype(np.uint8)
                                    filled_u8[write_mask] = 1
                                    filled_ds.write(filled_u8, 1, window=window)

                            previous_infos.append(
                                {
                                    "image_path": image_path,
                                    "footprint_path": footprint_path,
                                    "base_window": base_window,
                                    "aligned_window": aligned_window,
                                    "global_matrix": global_matrix.copy(),
                                }
                            )

    print(f"mosaic finished: {output_tif}")


if __name__ == "__main__":
    mosaic_with_footprint_stream_affine(
        input_folder=Path(r"C:\xjy\mosaic\data\2D-SAR-Strip"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_only_ok_stream_affine_2D-SAR-Strip_1.tif"),
        target_crs=None,
        block_size=1024,
    )
