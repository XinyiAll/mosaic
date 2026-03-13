from __future__ import annotations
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


"""
Streaming mosaic for large georeferenced strip imagery.

Default behavior:
- Use geospatial validity from dataset mask / alpha / nodata.
- Reproject source rasters block by block into a shared output grid.
- Write only valid pixels that have not been written before.
- Keep overlap handling identical to the original script: first image wins.

Recommended usage:
- Control GeoTIFF size with resolution_scale. Larger values produce a smaller GeoTIFF.
- Optionally export a PNG/JPG preview for non-GIS viewers.
"""



def _apply_mask_cleanup(
    valid: np.ndarray,
    close_kernel_size: int = 0,
    fill_holes: bool = False,
) -> np.ndarray:
    if close_kernel_size > 1:
        structure = iterate_structure(
            generate_binary_structure(2, 1),
            max(1, close_kernel_size // 2),
        )
        valid = binary_closing(valid, structure=structure)
    if fill_holes:
        valid = binary_fill_holes(valid)
    return valid.astype(np.uint8)



def _threshold_valid_mask(
    src: rasterio.io.DatasetReader,
    window: Window | None,
    white_threshold: int,
) -> np.ndarray:
    data = src.read(window=window, out_dtype=np.float32)
    if data.shape[0] > 1:
        gray = np.mean(data, axis=0, dtype=np.float32)
    else:
        gray = data[0]
    return (gray < white_threshold).astype(np.uint8)



def _read_valid_mask(
    src: rasterio.io.DatasetReader,
    window: Window | None = None,
    validity_strategy: str = "mask",
    white_threshold: int = 248,
    close_kernel_size: int = 0,
    fill_holes: bool = False,
) -> np.ndarray:
    strategy = validity_strategy.lower()
    if strategy not in {"mask", "threshold"}:
        raise ValueError("validity_strategy must be 'mask' or 'threshold'")

    if strategy == "mask":
        valid = src.dataset_mask(window=window) > 0
    else:
        valid = _threshold_valid_mask(src, window, white_threshold).astype(bool)

    return _apply_mask_cleanup(
        valid=valid,
        close_kernel_size=close_kernel_size,
        fill_holes=fill_holes,
    )



def _write_valid_mask_raster(
    src: rasterio.io.DatasetReader,
    mask_path: Path,
    validity_strategy: str = "mask",
    white_threshold: int = 248,
    close_kernel_size: int = 0,
    fill_holes: bool = False,
    tile_size: int = 1024,
) -> None:
    tile_size = max(16, int(tile_size // 16) * 16)
    meta = src.meta.copy()
    meta.update(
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

    with rasterio.open(mask_path, "w", **meta) as mask_ds:
        for _, window in src.block_windows(1):
            valid = _read_valid_mask(
                src=src,
                window=window,
                validity_strategy=validity_strategy,
                white_threshold=white_threshold,
                close_kernel_size=close_kernel_size,
                fill_holes=fill_holes,
            )
            mask_ds.write(valid, 1, window=window)



def _dataset_target_bounds(src: rasterio.io.DatasetReader, target_crs: CRS):
    if src.crs == target_crs:
        return src.bounds
    return transform_bounds(src.crs, target_crs, *src.bounds, densify_pts=21)



def _resolve_output_nodata(requested_nodata, reference_nodata, dtype: np.dtype):
    if requested_nodata is not None:
        return requested_nodata
    if reference_nodata is not None:
        return reference_nodata
    if np.issubdtype(dtype, np.floating):
        return np.nan
    return 0



def _compute_output_grid(
    image_paths: list[Path],
    target_crs: str | CRS | None,
    resolution_scale: float = 1.0,
):
    with ExitStack() as stack:
        sources = [stack.enter_context(rasterio.open(path)) for path in image_paths]
        ref = sources[0]

        if ref.crs is None:
            raise ValueError(f"Input raster has no CRS: {image_paths[0]}")

        if target_crs is None:
            target_crs = ref.crs
        else:
            target_crs = CRS.from_user_input(target_crs)

        ref_count = ref.count
        ref_dtype = np.dtype(ref.dtypes[0])
        ref_nodata = ref.nodata

        for path, src in zip(image_paths, sources):
            if src.crs is None:
                raise ValueError(f"Input raster has no CRS: {path}")
            if src.count != ref_count:
                raise ValueError(f"Band count mismatch: {path} has {src.count}, expected {ref_count}")
            if np.dtype(src.dtypes[0]) != ref_dtype:
                raise ValueError(f"Dtype mismatch: {path} has {src.dtypes[0]}, expected {ref_dtype.name}")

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
        return meta, bounds_list, ref_nodata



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



def _build_output_creation_options(
    out_dtype: np.dtype,
    out_nodata,
    tile_size: int,
    approx_raw_gib: float,
):
    predictor = 2 if np.issubdtype(out_dtype, np.integer) else 3
    if approx_raw_gib < 3.5:
        return {
            "nodata": out_nodata,
            "compress": "lzw",
            "predictor": predictor,
            "BIGTIFF": "NO",
            "tiled": False,
        }, "geo_tiff"

    return {
        "nodata": out_nodata,
        "compress": "lzw",
        "predictor": predictor,
        "BIGTIFF": "IF_SAFER",
        "SPARSE_OK": "TRUE",
        "tiled": True,
        "blockxsize": tile_size,
        "blockysize": tile_size,
    }, "geo_bigtiff"



def _normalize_to_uint8(data: np.ndarray, valid_mask: np.ndarray | None) -> np.ndarray:
    output = np.zeros(data.shape, dtype=np.uint8)
    finite_mask = np.isfinite(data)
    if valid_mask is None:
        use_mask = finite_mask
    else:
        use_mask = finite_mask & valid_mask

    if not np.any(use_mask):
        return output

    values = data[use_mask]
    low = float(np.percentile(values, 2))
    high = float(np.percentile(values, 98))
    if high <= low:
        low = float(np.min(values))
        high = float(np.max(values))
    if high <= low:
        high = low + 1.0

    scaled = (data - low) * (255.0 / (high - low))
    scaled = np.clip(scaled, 0, 255)
    output[use_mask] = scaled[use_mask].astype(np.uint8)
    return output



def export_preview_image(
    source_tif: Path,
    preview_path: Path,
    max_size: int = 4096,
    jpeg_quality: int = 92,
) -> None:
    preview_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source_tif) as src:
        scale = max(1, int(np.ceil(max(src.width, src.height) / max_size)))
        out_height = max(1, int(np.ceil(src.height / scale)))
        out_width = max(1, int(np.ceil(src.width / scale)))

        if src.count >= 3:
            indexes = [1, 2, 3]
            preview = src.read(
                indexes=indexes,
                out_shape=(3, out_height, out_width),
                resampling=Resampling.bilinear,
                masked=True,
            ).astype(np.float32)
            rgb = np.zeros((out_height, out_width, 3), dtype=np.uint8)
            for i in range(3):
                band = preview[i]
                valid_mask = ~np.ma.getmaskarray(band)
                rgb[:, :, i] = _normalize_to_uint8(np.asarray(band.filled(np.nan)), valid_mask)
            image = rgb[:, :, ::-1]
        else:
            preview = src.read(
                indexes=1,
                out_shape=(out_height, out_width),
                resampling=Resampling.bilinear,
                masked=True,
            ).astype(np.float32)
            valid_mask = ~np.ma.getmaskarray(preview)
            image = _normalize_to_uint8(np.asarray(preview.filled(np.nan)), valid_mask)

    ext = preview_path.suffix.lower()
    params = []
    if ext in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    ok = cv2.imwrite(str(preview_path), image, params)
    if not ok:
        raise RuntimeError(f"Failed to write preview image: {preview_path}")



def mosaic_with_geodata_mask_stream(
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
        f"output grid: {width} x {height}, dtype={out_dtype.name}, "
        f"approx raw size={approx_gib:.2f} GiB, validity={validity_strategy}, "
        f"profile={output_profile}, resolution_scale={resolution_scale}",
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

                    source_target_bounds = target_bounds_list[index]
                    x_range, y_range = _block_range_for_bounds(
                        bounds=source_target_bounds,
                        transform=out_transform,
                        width=width,
                        height=height,
                        block_size=block_size,
                    )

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
                            for y in y_range:
                                for x in x_range:
                                    block_height = min(block_size, height - y)
                                    block_width = min(block_size, width - x)
                                    window = Window(x, y, block_width, block_height)
                                    block_bounds = rasterio.windows.bounds(window, out_transform)

                                    if not _intersects(source_target_bounds, block_bounds):
                                        continue

                                    valid_block = mask_vrt.read(
                                        1,
                                        window=window,
                                        out_dtype=np.uint8,
                                    )
                                    if not np.any(valid_block == 1):
                                        continue

                                    filled_block = filled_ds.read(1, window=window).astype(bool)
                                    write_mask = (valid_block == 1) & (~filled_block)
                                    if not np.any(write_mask):
                                        continue

                                    data_block = data_vrt.read(
                                        indexes=list(range(1, bands + 1)),
                                        window=window,
                                        out_dtype=np.float32,
                                    )

                                    out_block = dst.read(window=window, out_dtype=np.float32)
                                    out_block[:, ~filled_block] = out_nodata
                                    out_block[:, write_mask] = data_block[:, write_mask]
                                    dst.write(out_block.astype(out_dtype, copy=False), window=window)

                                    filled_u8 = filled_block.astype(np.uint8)
                                    filled_u8[write_mask] = 1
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
    mosaic_with_geodata_mask_stream(
        input_folder=Path(r"C:\xjy\mosaic\data\GA2-stitch-data"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_stream_GA2-stitch-data_2.tif"),
        target_crs=None,
        nodata=None,
        block_size=1024,
        resolution_scale=2.0,
        validity_strategy="mask",
        close_kernel_size=0,
        fill_holes=False,
        preview_path=Path(r"C:\xjy\mosaic\out\mosaic_geo_mask_stream_GA2-stitch-data_preview.jpg"),
        preview_max_size=4096,
        preview_jpeg_quality=92,
    )
