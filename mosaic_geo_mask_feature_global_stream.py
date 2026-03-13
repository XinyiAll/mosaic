from __future__ import annotations
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from mosaic_geo_mask_stream import (
    _build_output_creation_options,
    _clip_window,
    _compute_output_grid,
    _intersects,
    _resolve_output_nodata,
    _write_valid_mask_raster,
    export_preview_image,
)
from mosaic_geo_mask_feature_stream import (
    _block_range_for_bounds,
    _build_directional_candidate_masks,
    _build_feature_candidate_masks,
    _estimate_feature_shift_model,
    _expand_bounds,
    _predict_affine_shift,
    _source_window_for_shifted_dest,
)


"""
Global-constraint mosaic for georeferenced strip imagery.

Compared with the sequential feature-refinement version, this script first measures
pairwise relative shifts between neighboring images and then solves a global set of
per-image translations. Each image still gets exactly one final shift, but weak local
matches no longer drag a single image away from stronger neighbors.
"""



def _zero_shift():
    return np.array([0.0, 0.0, 0.0], dtype=np.float64), np.array([0.0, 0.0, 0.0], dtype=np.float64)



def _union_bounds(bounds_a, bounds_b):
    left_a, bottom_a, right_a, top_a = bounds_a
    left_b, bottom_b, right_b, top_b = bounds_b
    return (
        min(left_a, left_b),
        min(bottom_a, bottom_b),
        max(right_a, right_b),
        max(top_a, top_b),
    )



def _shift_bounds(bounds, transform, col_shift: int, row_shift: int):
    x_shift = col_shift * transform.a
    y_shift = row_shift * transform.e
    left, bottom, right, top = bounds
    return left + x_shift, bottom + y_shift, right + x_shift, top + y_shift



def _pair_is_candidate(bounds_a, bounds_b, transform, max_shift_pixels: int):
    expanded_a = _expand_bounds(bounds_a, transform, max_shift_pixels)
    expanded_b = _expand_bounds(bounds_b, transform, max_shift_pixels)
    return _intersects(expanded_a, expanded_b)



def _estimate_pairwise_shift(
    ref_data_vrt,
    ref_mask_vrt,
    cur_data_vrt,
    cur_mask_vrt,
    ref_bounds,
    cur_bounds,
    out_transform,
    width,
    height,
    bands,
    max_overview_size: int,
    max_shift_pixels: int,
    min_overlap_pixels: int,
    min_feature_inliers: int,
):
    union_bounds = _union_bounds(ref_bounds, cur_bounds)
    x_range, y_range = _block_range_for_bounds(
        union_bounds,
        out_transform,
        width,
        height,
        max_overview_size,
        padding_pixels=max_shift_pixels,
    )
    x_values = list(x_range)
    y_values = list(y_range)
    if not x_values or not y_values:
        return None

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
        return None

    scale = max(1, int(np.ceil(max(overview_window.width, overview_window.height) / max_overview_size)))
    out_h = max(32, int(np.ceil(overview_window.height / scale)))
    out_w = max(32, int(np.ceil(overview_window.width / scale)))

    ref_block = ref_data_vrt.read(
        indexes=list(range(1, bands + 1)),
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    cur_block = cur_data_vrt.read(
        indexes=list(range(1, bands + 1)),
        window=overview_window,
        out_shape=(bands, out_h, out_w),
        out_dtype=np.float32,
        resampling=Resampling.bilinear,
    )
    ref_mask = ref_mask_vrt.read(
        1,
        window=overview_window,
        out_shape=(out_h, out_w),
        out_dtype=np.uint8,
        resampling=Resampling.nearest,
    ) == 1
    cur_mask = cur_mask_vrt.read(
        1,
        window=overview_window,
        out_shape=(out_h, out_w),
        out_dtype=np.uint8,
        resampling=Resampling.nearest,
    ) == 1

    search_radius_small = max(1, int(np.ceil(max_shift_pixels / scale)))
    ref_feature_mask, cur_feature_mask = _build_feature_candidate_masks(
        existing_mask=ref_mask,
        current_mask=cur_mask,
        search_radius_pixels=search_radius_small,
    )
    if min(np.count_nonzero(ref_feature_mask), np.count_nonzero(cur_feature_mask)) < min_overlap_pixels:
        return None

    direction_results = []
    best_response = 0.0
    best_detector = "geo-only"
    total_inliers = 0

    for direction_name, dir_ref_mask, dir_cur_mask in _build_directional_candidate_masks(
        ref_feature_mask,
        cur_feature_mask,
        search_radius_small,
    ):
        if np.count_nonzero(dir_ref_mask) < min_overlap_pixels:
            continue
        if np.count_nonzero(dir_cur_mask) < min_overlap_pixels:
            continue

        feature_result = _estimate_feature_shift_model(
            ref_block,
            cur_block,
            dir_ref_mask,
            dir_cur_mask,
            overview_window,
            scale,
            max_shift_pixels,
            min_feature_inliers,
        )
        if feature_result is None:
            continue

        _, direction_shifts, inlier_count, response, detector_name = feature_result
        shift_x_values = np.asarray([shift[0] for shift in direction_shifts], dtype=np.float64)
        shift_y_values = np.asarray([shift[1] for shift in direction_shifts], dtype=np.float64)
        direction_results.append(
            {
                "name": direction_name,
                "inliers": inlier_count,
                "response": response,
                "detector": detector_name,
                "shift": (float(np.median(shift_x_values)), float(np.median(shift_y_values))),
            }
        )
        total_inliers += inlier_count
        if response > best_response:
            best_response = response
            best_detector = detector_name

    if not direction_results:
        return None

    edge_results = [result for result in direction_results if result["name"] != "full"]
    selected_results = edge_results if edge_results else direction_results
    horizontal_results = [result for result in selected_results if result["name"] in {"left", "right"}]
    vertical_results = [result for result in selected_results if result["name"] in {"top", "bottom"}]
    full_results = [result for result in direction_results if result["name"] == "full"]

    dx_sources = horizontal_results if horizontal_results else full_results if full_results else selected_results
    dy_sources = vertical_results if vertical_results else full_results if full_results else selected_results

    dx, dx_names = _select_axis_cluster(dx_sources, 0)
    dy, dy_names = _select_axis_cluster(dy_sources, 1)
    desc = f"{best_detector}[dx:{'/'.join(dx_names)};dy:{'/'.join(dy_names)}]"
    return dx, dy, total_inliers, best_response, desc, selected_results



def _select_axis_cluster(direction_results, axis_index: int):
    if not direction_results:
        return 0.0, []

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
    selected_names = [direction_results[idx]["name"] for idx, keep in enumerate(best_mask) if keep]
    return final_value, selected_names



def _solve_global_axis(num_images: int, edges, axis: str, regularization: float = 0.25):
    if num_images == 1:
        return np.zeros(1, dtype=np.float64)

    axis_index = 0 if axis == "x" else 1
    rows = []
    rhs = []
    for edge in edges:
        i = edge["i"]
        j = edge["j"]
        value = edge["shift"][axis_index]
        weight = np.sqrt(max(1e-6, edge["weight"]))
        row = np.zeros(num_images - 1, dtype=np.float64)
        if i > 0:
            row[i - 1] -= weight
        if j > 0:
            row[j - 1] += weight
        rows.append(row)
        rhs.append(value * weight)

    for idx in range(1, num_images):
        row = np.zeros(num_images - 1, dtype=np.float64)
        row[idx - 1] = np.sqrt(regularization)
        rows.append(row)
        rhs.append(0.0)

    if not rows:
        return np.zeros(num_images, dtype=np.float64)

    matrix = np.vstack(rows)
    values = np.asarray(rhs, dtype=np.float64)
    solution, _, _, _ = np.linalg.lstsq(matrix, values, rcond=None)
    shifts = np.zeros(num_images, dtype=np.float64)
    shifts[1:] = solution
    return shifts



def _solve_global_shifts(num_images: int, edges):
    shift_x = _solve_global_axis(num_images, edges, "x")
    shift_y = _solve_global_axis(num_images, edges, "y")
    return shift_x, shift_y



def mosaic_with_geodata_mask_feature_global_stream(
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
    max_alignment_shift: int = 256,
    feature_overview_size: int = 1024,
    min_overlap_pixels: int = 1024,
    min_feature_inliers: int = 8,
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
    if preview_path is not None and preview_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("preview_path must end with .png, .jpg, or .jpeg")

    output_tif.parent.mkdir(parents=True, exist_ok=True)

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

    print(
        f"output grid: {width} x {height}, dtype={out_dtype.name}, approx raw size={approx_gib:.2f} GiB, "
        f"validity={validity_strategy}, profile={output_profile}, resolution_scale={resolution_scale}",
        flush=True,
    )

    with TemporaryDirectory(dir=str(output_tif.parent)) as temp_dir_name:
        temp_dir = Path(temp_dir_name)
        filled_path = temp_dir / f"{output_tif.stem}_filled.tif"
        mask_paths = []
        for index, image_path in enumerate(image_paths):
            with rasterio.open(image_path) as src:
                mask_path = temp_dir / f"valid_mask_{index:04d}.tif"
                print(f"[{index + 1}/{len(image_paths)}] building valid mask: {image_path.name}", flush=True)
                _write_valid_mask_raster(
                    src=src,
                    mask_path=mask_path,
                    validity_strategy=validity_strategy,
                    white_threshold=white_threshold,
                    close_kernel_size=close_kernel_size,
                    fill_holes=fill_holes,
                    tile_size=tile_size,
                )
                mask_paths.append(mask_path)

        edges = []
        with ExitStack() as stack:
            src_datasets = [stack.enter_context(rasterio.open(path)) for path in image_paths]
            mask_datasets = [stack.enter_context(rasterio.open(path)) for path in mask_paths]
            data_vrts = [
                stack.enter_context(
                    WarpedVRT(
                        src,
                        crs=target_crs,
                        transform=out_transform,
                        width=width,
                        height=height,
                        resampling=data_resampling,
                    )
                )
                for src in src_datasets
            ]
            mask_vrts = [
                stack.enter_context(
                    WarpedVRT(
                        mask_ds,
                        crs=target_crs,
                        transform=out_transform,
                        width=width,
                        height=height,
                        resampling=Resampling.nearest,
                        src_nodata=0,
                        nodata=0,
                    )
                )
                for mask_ds in mask_datasets
            ]

            for i in range(len(image_paths)):
                for j in range(i + 1, len(image_paths)):
                    if not _pair_is_candidate(target_bounds_list[i], target_bounds_list[j], out_transform, max_alignment_shift):
                        continue

                    pair_result = _estimate_pairwise_shift(
                        ref_data_vrt=data_vrts[i],
                        ref_mask_vrt=mask_vrts[i],
                        cur_data_vrt=data_vrts[j],
                        cur_mask_vrt=mask_vrts[j],
                        ref_bounds=target_bounds_list[i],
                        cur_bounds=target_bounds_list[j],
                        out_transform=out_transform,
                        width=width,
                        height=height,
                        bands=bands,
                        max_overview_size=feature_overview_size,
                        max_shift_pixels=max_alignment_shift,
                        min_overlap_pixels=min_overlap_pixels,
                        min_feature_inliers=min_feature_inliers,
                    )
                    if pair_result is None:
                        continue

                    dx, dy, samples, response, desc, selected_results = pair_result
                    weight = max(1.0, samples * max(0.05, response))
                    edges.append(
                        {
                            "i": i,
                            "j": j,
                            "shift": (dx, dy),
                            "weight": weight,
                            "desc": desc,
                            "details": selected_results,
                        }
                    )
                    print(
                        f"pair {i + 1}->{j + 1}: {desc}, samples={samples}, response={response:.4f}, dx={dx:.2f}, dy={dy:.2f}",
                        flush=True,
                    )

        shift_x, shift_y = _solve_global_shifts(len(image_paths), edges)
        for index, image_path in enumerate(image_paths):
            print(
                f"global shift [{index + 1}/{len(image_paths)}] {image_path.name}: dx={shift_x[index]:.2f}, dy={shift_y[index]:.2f}",
                flush=True,
            )

        with rasterio.open(output_tif, "w+", **output_meta) as dst, rasterio.open(
            filled_path,
            "w+",
            **filled_meta,
        ) as filled_ds, ExitStack() as stack:
            src_datasets = [stack.enter_context(rasterio.open(path)) for path in image_paths]
            mask_datasets = [stack.enter_context(rasterio.open(path)) for path in mask_paths]
            data_vrts = [
                stack.enter_context(
                    WarpedVRT(
                        src,
                        crs=target_crs,
                        transform=out_transform,
                        width=width,
                        height=height,
                        resampling=data_resampling,
                    )
                )
                for src in src_datasets
            ]
            mask_vrts = [
                stack.enter_context(
                    WarpedVRT(
                        mask_ds,
                        crs=target_crs,
                        transform=out_transform,
                        width=width,
                        height=height,
                        resampling=Resampling.nearest,
                        src_nodata=0,
                        nodata=0,
                    )
                )
                for mask_ds in mask_datasets
            ]

            for index, image_path in enumerate(image_paths):
                print(f"[{index + 1}/{len(image_paths)}] writing mosaic blocks: {image_path.name}", flush=True)
                coeff_x = np.array([0.0, 0.0, float(shift_x[index])], dtype=np.float64)
                coeff_y = np.array([0.0, 0.0, float(shift_y[index])], dtype=np.float64)
                col_shift = int(np.round(shift_x[index]))
                row_shift = int(np.round(shift_y[index]))
                shifted_bounds = _shift_bounds(target_bounds_list[index], out_transform, col_shift, row_shift)
                x_range, y_range = _block_range_for_bounds(
                    target_bounds_list[index],
                    out_transform,
                    width,
                    height,
                    block_size,
                    pixel_shift=(col_shift, row_shift),
                    padding_pixels=0,
                )

                data_vrt = data_vrts[index]
                mask_vrt = mask_vrts[index]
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
                        pred_col_shift, pred_row_shift = _predict_affine_shift(
                            coeff_x,
                            coeff_y,
                            center_x,
                            center_y,
                            max_alignment_shift * 4,
                        )
                        window_info = _source_window_for_shifted_dest(
                            window,
                            pred_col_shift,
                            pred_row_shift,
                            width,
                            height,
                        )
                        if window_info is None:
                            continue

                        src_window, row_slice, col_slice = window_info
                        valid_block = mask_vrt.read(1, window=src_window, out_dtype=np.uint8)
                        if not np.any(valid_block == 1):
                            continue

                        filled_block = filled_ds.read(1, window=window).astype(bool)
                        filled_local = filled_block[row_slice, col_slice]
                        write_mask = (valid_block == 1) & (~filled_local)
                        if not np.any(write_mask):
                            continue

                        data_block = data_vrt.read(
                            indexes=list(range(1, bands + 1)),
                            window=src_window,
                            out_dtype=np.float32,
                        )
                        out_block = dst.read(window=window, out_dtype=np.float32)
                        out_block[:, ~filled_block] = out_nodata
                        out_local = out_block[:, row_slice, col_slice]
                        out_local[:, write_mask] = data_block[:, write_mask]
                        dst.write(out_block.astype(out_dtype, copy=False), window=window)

                        filled_u8 = filled_block.astype(np.uint8)
                        filled_local_u8 = filled_u8[row_slice, col_slice]
                        filled_local_u8[write_mask] = 1
                        filled_ds.write(filled_u8, 1, window=window)

    print(f"mosaic finished: {output_tif}", flush=True)

    if preview_path is not None:
        export_preview_image(
            source_tif=output_tif,
            preview_path=preview_path,
            max_size=preview_max_size,
            jpeg_quality=preview_jpeg_quality,
        )
        print(f"preview finished: {preview_path}", flush=True)


if __name__ == "__main__":
    mosaic_with_geodata_mask_feature_global_stream(
        input_folder=Path(r"C:\xjy\mosaic\data\GA2-stitch-data"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_feature_global_stream_GA2-stitch-data_2.tif"),
        target_crs=None,
        nodata=None,
        block_size=1024,
        resolution_scale=1.0,
        validity_strategy="mask",
        close_kernel_size=0,
        fill_holes=False,
        max_alignment_shift=256,
        feature_overview_size=1024,
        min_overlap_pixels=1024,
        min_feature_inliers=8,
        preview_path=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_feature_global_stream_GA2-stitch-data_preview_2.jpg"),
        preview_max_size=4096,
        preview_jpeg_quality=92,
    )
