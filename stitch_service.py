"""
拼接与镶嵌服务：负责下载源图、执行 OpenCV stitching 与 rasterio 合并、上传结果并落库
"""
import importlib.util
import logging
import tempfile
from pathlib import Path
from typing import List, Optional, Callable, Dict
from uuid import UUID

import cv2
import numpy as np
import rasterio
from rasterio.merge import merge as rio_merge
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.transform import Affine

from app.services.image_service import get_image_service, ImageService
from app.services.storage_service import get_storage_service
from app.models.enums import ProcessingStatus

logger = logging.getLogger(__name__)

DEFAULT_STITCH_MAX_EDGE = 4096
STITCH_MAX_TOTAL_PIXELS = 80_000_000  # >80MP 会自动再降采样，防止 OOM
STITCH_TARGET_REG_RESOL = 0.4  # Mpx
STITCH_TARGET_SEAM_RESOL = 0.2  # Mpx
STITCH_TARGET_COMPOSITING_RESOL = 1.0  # Mpx

_gdal_spec = importlib.util.find_spec("osgeo")
gdal = None
if _gdal_spec is not None:
    from osgeo import gdal  # type: ignore


class StitchService:
    """图像拼接/镶嵌业务"""

    def __init__(self):
        self.image_service: ImageService = get_image_service()
        self.storage = get_storage_service()

    def _download_images(self, image_records, tmp_dir: Path) -> List[Path]:
        paths = []
        for img in image_records:
            local_path = tmp_dir / f"{img.id}{Path(img.storage_path).suffix}"
            self.storage.download_file_to_path(
                bucket_type="images",
                object_name=img.storage_path,
                file_path=str(local_path),
            )
            paths.append(local_path)
        return paths

    def _upload_result(self, file_path: Path, filename: str, project_id: Optional[UUID], mission_id: Optional[UUID]):
        storage_path = self.image_service.build_storage_path(filename)
        with open(file_path, "rb") as f:
            data = f.read()
        with open(file_path, "rb") as f:
            self.storage.upload_file(
                bucket_type="images",
                object_name=storage_path,
                file_data=f,
                file_size=len(data),
                content_type="image/tiff" if filename.lower().endswith((".tif", ".tiff")) else "image/jpeg",
            )
        return storage_path, len(data)

    def _load_image_with_limit(self, path: Path, max_long_edge: Optional[int]) -> np.ndarray:
        """使用 GDAL 读取影像，并在必要时缩放最长边以降低内存开销"""

        def _normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
            if arr.dtype == np.uint8:
                return arr
            norm = cv2.normalize(arr, None, 0, 255, cv2.NORM_MINMAX)
            return norm.astype(np.uint8)

        try:
            if gdal is None:
                raise ImportError("GDAL 不可用")

            ds = gdal.Open(str(path))
            if ds is None:
                raise ValueError(f"无法读取图像: {path}")

            width, height = ds.RasterXSize, ds.RasterYSize
            long_edge = max(width, height)
            translate_opts = {"format": "MEM"}
            if max_long_edge and max_long_edge > 0 and long_edge > max_long_edge:
                scale = max_long_edge / float(long_edge)
                translate_opts.update({
                    "width": max(1, int(width * scale)),
                    "height": max(1, int(height * scale)),
                    "resampleAlg": "bilinear",
                })
                logger.info("GDAL 缩放 %s: %s -> %s", path, (width, height), (translate_opts["width"], translate_opts["height"]))

            mem_ds = gdal.Translate("", ds, options=gdal.TranslateOptions(**translate_opts))
            if mem_ds is None:
                raise ValueError(f"GDAL Translate 失败: {path}")

            arr = mem_ds.ReadAsArray()
            ds = None
            mem_ds = None
            if arr.ndim == 2:
                arr = np.stack([arr] * 3, axis=-1)
            elif arr.ndim == 3:
                arr = np.transpose(arr, (1, 2, 0))
            else:
                raise ValueError(f"不支持的波段数: {arr.shape}")

            arr = _normalize_to_uint8(arr)
            return arr
        except Exception as e:
            logger.warning("GDAL 读取失败，回退到 OpenCV: %s", e)
            mat = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if mat is None:
                raise ValueError(f"无法读取图像: {path}") from e
            if max_long_edge and max_long_edge > 0:
                h, w = mat.shape[:2]
                long_edge = max(h, w)
                if long_edge > max_long_edge:
                    scale = max_long_edge / float(long_edge)
                    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
                    mat = cv2.resize(mat, new_size, interpolation=cv2.INTER_AREA)
                    logger.info("已按最长边 %.0f 像素缩放 %s -> %s", max_long_edge, (w, h), new_size)
            return mat

    def stitch_images(self, db, image_ids: List[UUID], feature_detector: str = "orb", blend_strength: float = 5.0,
                      project_id: Optional[UUID] = None, mission_id: Optional[UUID] = None,
                      upload_result: bool = True, max_long_edge: Optional[int] = None):
        images = [self.image_service.get_image_by_id(db, img_id) for img_id in image_ids]
        if not all(images):
            missing = [str(img_id) for img, img_id in zip(images, image_ids) if not img]
            raise ValueError(f"图像不存在: {missing}")

        if not max_long_edge or max_long_edge <= 0:
            max_long_edge = DEFAULT_STITCH_MAX_EDGE

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths = self._download_images(images, tmp_dir)
            mats = [self._load_image_with_limit(p, max_long_edge) for p in paths]
            total_pixels = sum(mat.shape[0] * mat.shape[1] for mat in mats)
            if total_pixels > STITCH_MAX_TOTAL_PIXELS:
                scale = (STITCH_MAX_TOTAL_PIXELS / float(total_pixels)) ** 0.5
                scaled = []
                for mat in mats:
                    h, w = mat.shape[:2]
                    nw = max(512, int(w * scale))
                    nh = max(512, int(h * scale))
                    scaled.append(cv2.resize(mat, (nw, nh), interpolation=cv2.INTER_AREA))
                logger.warning(
                    "拼接输入总像素过大，自动降采样: total_pixels=%d -> %d, scale=%.3f",
                    total_pixels,
                    sum(m.shape[0] * m.shape[1] for m in scaled),
                    scale,
                )
                mats = scaled

            if feature_detector.lower() == "sift":
                stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
                stitcher.setPanoConfidenceThresh(0.6)
            else:
                stitcher = cv2.Stitcher_create()
            stitcher.setPanoConfidenceThresh(0.6)
            try:
                stitcher.setRegistrationResol(STITCH_TARGET_REG_RESOL)
                stitcher.setSeamEstimationResol(STITCH_TARGET_SEAM_RESOL)
                stitcher.setCompositingResol(STITCH_TARGET_COMPOSITING_RESOL)
            except AttributeError:
                # 低版本不支持，忽略
                pass
            # 兼容低版本：setBlendStrength/setWaveCorrectKind 可能不存在，保持默认
            try:
                stitcher.setWaveCorrection(True)
            except AttributeError:
                pass
            try:
                stitcher.setBlendStrength(blend_strength)
            except AttributeError:
                pass

            status, pano = stitcher.stitch(mats)
            if status != cv2.Stitcher_OK:
                raise RuntimeError(f"拼接失败, status={status}")

            out_path = tmp_dir / "stitch_result.jpg"
            cv2.imwrite(str(out_path), pano)

            if not upload_result:
                return {
                    "storage_path": None,
                    "file_path": str(out_path),
                    "width": pano.shape[1],
                    "height": pano.shape[0],
                }

            storage_path, file_size = self._upload_result(out_path, "stitch.jpg", project_id, mission_id)

            image = self.image_service.create_image_record(
                db=db,
                filename="stitch.jpg",
                original_filename="stitch.jpg",
                file_size=file_size,
                content_type="image/jpeg",
                storage_path=storage_path,
                width=pano.shape[1],
                height=pano.shape[0],
                project_id=project_id,
                mission_id=mission_id,
                is_cropped=False,
                source_image_id=None,
                metadata={
                    "process": "stitch",
                    "source_image_ids": [str(i.id) for i in images],
                },
            )
            task_id = self.image_service._trigger_processing_tasks(db, image)
            return {"image_id": image.id, "task_id": task_id, "storage_path": storage_path}

    def mosaic_images(
        self,
        db,
        image_ids: List[UUID],
        resampling: str = "bilinear",
        nodata: Optional[float] = None,
        target_crs: Optional[str] = None,
        project_id: Optional[UUID] = None,
        mission_id: Optional[UUID] = None,
        upload_result: bool = True,
        progress_cb: Optional[Callable[[str, Dict], None]] = None,
    ):
        logger.info(
            "开始镶嵌 images=%s target_crs=%s resampling=%s nodata=%s upload_result=%s",
            [str(i) for i in image_ids],
            target_crs,
            resampling,
            nodata,
            upload_result,
        )
        images = [self.image_service.get_image_by_id(db, img_id) for img_id in image_ids]
        if not all(images):
            missing = [str(img_id) for img, img_id in zip(images, image_ids) if not img]
            raise ValueError(f"图像不存在: {missing}")

        resampling_map = {
            "nearest": Resampling.nearest,
            "bilinear": Resampling.bilinear,
            "average": Resampling.average,
        }
        resampling_mode = resampling_map.get(resampling.lower(), Resampling.bilinear)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            paths = self._download_images(images, tmp_dir)
            srcs = [rasterio.open(p) for p in paths]
            if progress_cb:
                progress_cb("downloaded", {"count": len(srcs)})
            logger.info("已下载源影像 %d 个，路径示例: %s", len(paths), str(paths[0]) if paths else "N/A")

            if target_crs and any(str(src.crs) != target_crs for src in srcs if src.crs):
                # 简单策略：保持第一幅的分辨率，重投影后再 merge
                logger.info(
                    "检测到 CRS 不一致，准备重投影至 %s，源 CRS 列表: %s",
                    target_crs,
                    [str(src.crs) for src in srcs],
                )
                reprojected = []
                for src in srcs:
                    dst_path = tmp_dir / f"reproj_{Path(src.name).name}"
                    transform, width, height = rasterio.warp.calculate_default_transform(
                        src.crs, target_crs, src.width, src.height, *src.bounds
                    )
                    kwargs = src.meta.copy()
                    kwargs.update({
                        "crs": target_crs,
                        "transform": transform,
                        "width": width,
                        "height": height,
                        "nodata": nodata if nodata is not None else src.nodata,
                    })
                    with rasterio.open(dst_path, "w", **kwargs) as dst:
                        for i in range(1, src.count + 1):
                            rasterio.warp.reproject(
                                source=rasterio.band(src, i),
                                destination=rasterio.band(dst, i),
                                src_transform=src.transform,
                                src_crs=src.crs,
                                dst_transform=transform,
                                dst_crs=target_crs,
                                resampling=resampling_mode,
                                dst_nodata=nodata if nodata is not None else src.nodata,
                            )
                    src.close()
                    reprojected.append(rasterio.open(dst_path))
                    logger.info("完成重投影: %s -> %s", src.name, dst_path.name)
                srcs = reprojected
                if progress_cb:
                    progress_cb("reprojected", {"count": len(srcs), "target_crs": target_crs})

            # 统一为 north-up（像素高为负），避免 rasterio 对“倒置”影像报错
            warped_vrts = []
            normalized_srcs = []
            for src in srcs:
                if src.transform.e > 0:
                    new_transform = Affine(
                        src.transform.a,
                        src.transform.b,
                        src.transform.c,
                        src.transform.d,
                        -src.transform.e,
                        src.transform.f + src.transform.e * src.height,
                    )
                    vrt = WarpedVRT(
                        src,
                        crs=src.crs,
                        transform=new_transform,
                        width=src.width,
                        height=src.height,
                        resampling=resampling_mode,
                        nodata=nodata if nodata is not None else src.nodata,
                    )
                    warped_vrts.append(vrt)
                    normalized_srcs.append(vrt)
                    logger.info("已对影像翻转为 north-up: %s", src.name)
                else:
                    normalized_srcs.append(src)

            if progress_cb:
                progress_cb("merging", {"count": len(normalized_srcs)})
            logger.info("开始 merge，影像数量=%d，resampling=%s", len(normalized_srcs), resampling_mode)

            try:
                mosaic_arr, mosaic_transform = rio_merge(
                    normalized_srcs,
                    nodata=nodata,
                    resampling=resampling_mode,
                )
                logger.info(
                    "merge 完成，输出 shape=%s transform=%s",
                    mosaic_arr.shape,
                    mosaic_transform,
                )
            finally:
                for vrt in warped_vrts:
                    vrt.close()
                for src in srcs:
                    try:
                        src.close()
                    except Exception:
                        pass

            if progress_cb:
                progress_cb("merged", {"shape": mosaic_arr.shape})

            out_meta = srcs[0].meta.copy()
            out_meta.update({
                "height": mosaic_arr.shape[1],
                "width": mosaic_arr.shape[2],
                "transform": mosaic_transform,
                "nodata": nodata if nodata is not None else out_meta.get("nodata"),
            })
            if target_crs:
                out_meta["crs"] = target_crs

            out_path = tmp_dir / "mosaic.tif"
            with rasterio.open(out_path, "w", **out_meta) as dst:
                dst.write(mosaic_arr)
            logger.info(
                "已写出镶嵌结果，路径=%s width=%s height=%s nodata=%s",
                out_path,
                mosaic_arr.shape[2],
                mosaic_arr.shape[1],
                out_meta.get("nodata"),
            )

            if not upload_result:
                return {
                    "storage_path": None,
                    "file_path": str(out_path),
                    "width": mosaic_arr.shape[2],
                    "height": mosaic_arr.shape[1],
                }

            storage_path, file_size = self._upload_result(out_path, "mosaic.tif", project_id, mission_id)

            image = self.image_service.create_image_record(
                db=db,
                filename="mosaic.tif",
                original_filename="mosaic.tif",
                file_size=file_size,
                content_type="image/tiff",
                storage_path=storage_path,
                width=mosaic_arr.shape[2],
                height=mosaic_arr.shape[1],
                project_id=project_id,
                mission_id=mission_id,
                is_cropped=False,
                source_image_id=None,
                metadata={
                    "process": "mosaic",
                    "source_image_ids": [str(i.id) for i in images],
                    "target_crs": target_crs,
                    "resampling": resampling,
                },
            )
            task_id = self.image_service._trigger_processing_tasks(db, image)
            return {"image_id": image.id, "task_id": task_id, "storage_path": storage_path}


_stitch_service: Optional[StitchService] = None


def get_stitch_service() -> StitchService:
    global _stitch_service
    if _stitch_service is None:
        _stitch_service = StitchService()
    return _stitch_service
