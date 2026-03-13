from pathlib import Path

import numpy as np
import rasterio


def main():
    input_paths = sorted(Path(r"data/GA2-stitch-data").glob("*.tif"))
    if not input_paths:
        raise RuntimeError("no input tif found")

    input_path = input_paths[0]
    with rasterio.open(input_path) as src:
        print("INPUT", input_path)
        print("crs", src.crs)
        print("transform", src.transform)
        print("shape", (src.count, src.height, src.width))
        print("dtype", src.dtypes)
        print("nodata", src.nodata)
        sample = src.read(
            window=rasterio.windows.Window(
                0,
                0,
                min(512, src.width),
                min(512, src.height),
            )
        ).astype(np.float32)
        print("sample_min", float(np.nanmin(sample)))
        print("sample_max", float(np.nanmax(sample)))
        print("sample_mean", float(np.nanmean(sample)))
        if sample.shape[0] > 1:
            gray = np.mean(sample, axis=0)
        else:
            gray = sample[0]
        print("gray_lt_248_ratio", float(np.mean(gray < 248)))
        print("gray_lt_4096_ratio", float(np.mean(gray < 4096)))


if __name__ == "__main__":
    main()
