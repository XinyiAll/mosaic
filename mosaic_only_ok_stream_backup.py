# -*- coding: utf-8 -*-
"""
Streaming mosaic implementation based on mosaic_only_ok.py semantics.
"""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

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


def _block_range_for_bounds(bounds, transform, width, height, block_size):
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
            col_off=int(np.floor(min(cols))),
            row_off=int(np.floor(min(rows))),
            width=int(np.ceil(max(cols)) - np.floor(min(cols))),
            height=int(np.ceil(max(rows)) - np.floor(min(rows))),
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


def mosaic_with_footprint_stream(
    input_folder: Path,
    output_tif: Path,
    target_crs: str | CRS | None = None,
    nodata: int = 0,
    block_size: int = 1024,
    resolution_scale: float = 1.0,
    white_threshold: int = 248,
    close_kernel_size: int = 1,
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
                    x_range, y_range = _block_range_for_bounds(
                        source_target_bounds,
                        out_transform,
                        width,
                        height,
                        block_size,
                    )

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
                            for y in y_range:
                                for x in x_range:
                                    block_height = min(block_size, height - y)
                                    block_width = min(block_size, width - x)
                                    window = Window(x, y, block_width, block_height)
                                    block_bounds = rasterio.windows.bounds(window, out_transform)

                                    if not _intersects(source_target_bounds, block_bounds):
                                        continue

                                    footprint_block = footprint_vrt.read(
                                        1,
                                        window=window,
                                        out_dtype=np.uint8,
                                    )
                                    if not np.any(footprint_block == 1):
                                        continue

                                    filled_block = filled_ds.read(1, window=window).astype(bool)
                                    write_mask = (footprint_block == 1) & (~filled_block)
                                    if not np.any(write_mask):
                                        continue

                                    data_block = data_vrt.read(
                                        indexes=list(range(1, bands + 1)),
                                        window=window,
                                        out_dtype=np.float32,
                                    )
                                    out_block = dst.read(window=window, out_dtype=np.float32)
                                    out_block[:, write_mask] = data_block[:, write_mask]
                                    dst.write(out_block.astype(out_dtype, copy=False), window=window)

                                    filled_u8 = filled_block.astype(np.uint8)
                                    filled_u8[write_mask] = 1
                                    filled_ds.write(filled_u8, 1, window=window)

    print(f"mosaic finished: {output_tif}")


if __name__ == "__main__":
    mosaic_with_footprint_stream(
        input_folder=Path(r"C:\xjy\mosaic\data\2D-SAR-Strip"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_only_ok_stream_2D-SAR-Strip_1.tif"),
        target_crs=None,
        block_size=1024,
    )
