import rasterio

src = rasterio.open('data/2021-12-21rkzs/4002_211221_104129_00021_01_005_0088_036_070200.tif')

print('Bounds:', src.bounds)

print('Transform:', src.transform)

print('CRS:', src.crs)

print('Shape:', src.shape)

print('Resolution:', src.res)