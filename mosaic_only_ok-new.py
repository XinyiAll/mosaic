# -*- coding: utf-8 -*-
from pathlib import Path

from mosaic_only_ok_stream_affine import mosaic_with_footprint_stream_affine


if __name__ == "__main__":
    mosaic_with_footprint_stream_affine(
        input_folder=Path(r"C:\xjy\mosaic\data\GA2-stitch-data"),
        output_tif=Path(r"C:\xjy\mosaic\out\mosaic_only_ok_new_GA2-stitch-data_12.tif"),
        target_crs=None,
        block_size=1024,
        resolution_scale=1.0,
        enable_alignment=True,
    )
