"""Original, streaming experimental image operations; no upstream code copied."""
from __future__ import annotations

import csv
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import BytesIO
import os
from pathlib import Path
import cv2
import numpy as np
import tifffile
from PIL import Image, ImageOps
from meteor_raw_io import RAW_SUFFIXES, image_info as raw_image_info, read_rgb

MODES = {
    "trails": ("星轨叠加", "逐像素取亮。按列表顺序叠加固定机位照片；飞机、热像素也会保留。"),
    "mean": ("已对齐降噪", "平均叠加。请先完成星空对齐，并使用相同尺寸、曝光及色彩处理的照片。"),
    "quality": ("批量画质体检", "输出清晰度、背景亮度和过曝比例。仅比较同机位同曝光素材；不自动删除照片。"),
}
SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"} | RAW_SUFFIXES
_QUALITY_DIMENSION = 1600
_WORKING_BYTES = 4 * 1024 ** 3
_MAX_WORKERS = 4


def read_pixels(path, *, reuse_decode=False, allow_alpha=False):
    path = Path(path)
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"暂不支持此格式：{path.name}")
    if path.suffix.lower() in RAW_SUFFIXES:
        data = read_rgb(path)
    elif path.suffix.lower() in {".tif", ".tiff"}:
        if reuse_decode:
            from shared_photo_cache import cached_tiff_array
            data = cached_tiff_array(path)
        else:
            data = tifffile.imread(path)
    elif path.suffix.lower() == ".png":
        data = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if data is None:
            raise ValueError(f"无法读取：{path.name}")
        if data.ndim == 3 and data.shape[2] == 3:
            data = cv2.cvtColor(data, cv2.COLOR_BGR2RGB)
        elif allow_alpha and data.ndim == 3 and data.shape[2] == 4:
            data = cv2.cvtColor(data, cv2.COLOR_BGRA2RGBA)
    else:
        if reuse_decode:
            from shared_photo_cache import cached_pillow_rgb
            data = cached_pillow_rgb(path)
        else:
            with Image.open(path) as im:
                data = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    if data.ndim == 2:
        data = np.repeat(data[..., None], 3, axis=2)
    channels = (3, 4) if allow_alpha else (3,)
    if data.ndim != 3 or data.shape[2] not in channels or data.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path.name}：需要 8 / 16 位 RGB 或灰度图像")
    if data.dtype == np.uint8:
        data = data.astype(np.uint16)
        data *= 257
    return data


def _scaled_preview(pixels):
    height, width = pixels.shape[:2]
    scale = min(1., _QUALITY_DIMENSION / max(height, width))
    if scale == 1.:
        return pixels
    return cv2.resize(pixels, (max(1, round(width * scale)), max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def _jpeg_preview(image, *, orient=True):
    if max(image.size) > _QUALITY_DIMENSION:
        scale = min(.5, _QUALITY_DIMENSION / max(image.size))
        image.draft("RGB", tuple(max(1, int(value * scale)) for value in image.size))
    image = ImageOps.exif_transpose(image) if orient else image
    return _scaled_preview(np.asarray(image.convert("RGB")))


def _quality_preview(path, allow_alpha):
    import rawpy

    suffix = path.suffix.lower()
    if suffix in RAW_SUFFIXES:
        raw = rawpy.RawPy()
        try:
            raw.open_file(str(path))
            flip = int(raw.sizes.flip)
            thumb = raw.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumb = None
        finally:
            raw.close()
        if thumb is None:
            with rawpy.imread(str(path)) as raw:
                pixels = raw.postprocess(half_size=True, use_camera_wb=True, output_bps=8)
            return _scaled_preview(pixels), "raw_half_size"
        if thumb.format == rawpy.ThumbFormat.JPEG:
            with Image.open(BytesIO(thumb.data)) as image:
                pixels = _jpeg_preview(image, orient=True) if flip == 0 else _jpeg_preview(image, orient=False)
        else:
            pixels = _scaled_preview(np.asarray(thumb.data))
        turns = {3: 2, 5: 1, 6: -1}
        return np.rot90(pixels, turns.get(flip, 0)).copy(), "raw_embedded"
    if suffix in {".jpg", ".jpeg"}:
        with Image.open(path) as image:
            return _jpeg_preview(image), "jpeg_reduced"
    return _scaled_preview(read_pixels(path, allow_alpha=allow_alpha)), "image_reduced"


def _image_shape(path, allow_alpha):
    suffix = path.suffix.lower()
    if suffix in RAW_SUFFIXES:
        width, height, _dtype, channels = raw_image_info(path)
    elif suffix in {".tif", ".tiff"}:
        with tifffile.TiffFile(path) as source:
            shape = source.series[0].shape
        if len(shape) not in (2, 3):
            raise ValueError(f"{path.name}：需要 8 / 16 位 RGB 或灰度图像")
        height, width = shape[:2]
        channels = shape[2] if len(shape) == 3 else 1
    else:
        with Image.open(path) as image:
            width, height = image.size
            if suffix != ".png" and image.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
            channels = 4 if suffix == ".png" and (image.mode in ("RGBA", "LA") or
                                                   "transparency" in image.info) else 3
    return height, width, 4 if allow_alpha and channels == 4 else 3


def _ordered_decode(paths, estimates, decode, token, budget, workers):
    """Admit by estimated decoder peak until the ordered consumer releases each frame."""
    pending = deque()
    cursor = reserved = 0
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="laboratory") as pool:
        try:
            while cursor < len(paths) or pending:
                token.raise_if_cancelled()
                while cursor < len(paths) and len(pending) < workers:
                    size = estimates[cursor]
                    if size > budget:
                        raise ValueError(f"{paths[cursor].name}：按图像尺寸估算解码会超出内存上限")
                    if reserved + size > budget:
                        break
                    pending.append((size, pool.submit(decode, paths[cursor])))
                    cursor += 1
                    reserved += size
                size, job = pending.popleft()
                yield job.result()
                del job
                reserved -= size
        finally:
            for _, job in pending:
                job.cancel()


def quality_metrics(image):
    # Fixed-size analysis prevents full-resolution temporary float images.
    h, w = image.shape[:2]
    scale = min(1, _QUALITY_DIMENSION / max(h, w))
    small = _scaled_preview(image)
    gray = cv2.cvtColor(small[..., :3].astype(np.float32) / 65535, cv2.COLOR_RGB2GRAY)
    # Three channel comparisons avoid the costly generic reduction over RGB's
    # final axis while keeping exactly the same per-pixel clipping predicate.
    clipped = 0
    for y in range(0, h, 128):
        block = image[y:y + 128]
        clipped += np.count_nonzero((block[:, :, 0] >= 65500) |
                                    (block[:, :, 1] >= 65500) |
                                    (block[:, :, 2] >= 65500))
    return dict(width=w, height=h, analysis_scale=scale,
                sharpness=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
                background=float(np.median(gray)),
                clipped_fraction=float(clipped / (w * h)))


def run_experiment(paths, destination, mode, token, progress=lambda *_: None, *, allow_alpha=False,
                   exact_directory=False, quality_precision="exact",
                   memory_budget_bytes=_WORKING_BYTES, max_workers=_MAX_WORKERS):
    if mode not in MODES:
        raise ValueError("未知实验")
    if quality_precision not in ("exact", "quick"):
        raise ValueError("未知体检精度")
    paths = [Path(p).resolve() for p in paths]
    if len(set(paths)) != len(paths) or len(paths) < (1 if mode == "quality" else 2):
        raise ValueError("体检至少需要一张，叠加至少需要两张不重复照片")
    if not str(destination).strip():
        raise ValueError("请选择输出目录")
    for path in paths:
        token.raise_if_cancelled()
        if not path.is_file():
            raise ValueError(f"素材不存在：{path}")
        if path.suffix.lower() not in SUFFIXES:
            raise ValueError(f"暂不支持此格式：{path.name}")
    destination = Path(destination).expanduser().resolve()
    if any(destination == p.parent for p in paths):
        raise ValueError("请选择不同于素材文件夹的输出目录")
    token.raise_if_cancelled()
    destination.mkdir(parents=True, exist_ok=True)
    output = destination if exact_directory else destination / datetime.now().strftime("实验室_%Y%m%d_%H%M%S_%f")
    output.mkdir(exist_ok=exact_directory)
    manifest = {"mode": mode, "sources": [str(p) for p in paths], "status": "running", "algorithm_version": 1}
    if mode == "quality":
        manifest["quality_precision"] = quality_precision
    def save_manifest():
        temporary = output / "experiment.json.tmp"
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(output / "experiment.json")
    save_manifest()
    accumulator = None
    records = []
    try:
        def decode(path):
            token.raise_if_cancelled()
            pixels = read_pixels(path, allow_alpha=True) if allow_alpha else read_pixels(path)
            if mode == "quality":
                return dict(file=str(path), **quality_metrics(pixels), precision="exact", pixel_source="original")
            return pixels

        def quick_diagnosis(path):
            token.raise_if_cancelled()
            pixels, source = _quality_preview(path, allow_alpha)
            if pixels.dtype == np.uint8:
                pixels = pixels.astype(np.uint16)
                pixels *= 257
            return dict(file=str(path), **quality_metrics(pixels), precision="quick", pixel_source=source)

        quick = mode == "quality" and quality_precision == "quick"
        shapes = []
        estimates = []
        progress(0, f"检查 {len(paths)} 张照片")
        for path in paths:
            token.raise_if_cancelled()
            h, w, c = _image_shape(path, allow_alpha)
            shapes.append((h, w, c))
            # LibRaw's unpacked mosaic, intermediates and RGB result all count.
            bytes_per_pixel = 32 if path.suffix.lower() in RAW_SUFFIXES else 4 * c
            estimates.append(h * w * bytes_per_pixel + (96 << 20))
        height, width, channels = shapes[0]
        channels = max(shape[2] for shape in shapes)
        reserved = 0
        if mode != "quality":
            for path, shape in zip(paths, shapes):
                if shape[:2] != (height, width):
                    raise ValueError(f"尺寸不一致：{path.name}；请先对齐，程序不会裁切原图")
            # Mean holds a float32 accumulator plus the final 16-bit result
            # during conversion. Reserve that peak through the whole job.
            reserved = width * height * channels * (6 if mode == "mean" else 2) + (32 << 20)
        workers = max(1, min(int(max_workers), os.cpu_count() or 1, len(paths)))
        decoded = _ordered_decode(paths, estimates, quick_diagnosis if quick else decode,
                                  token, int(memory_budget_bytes) - reserved, workers)
        for index, pixels in enumerate(decoded):
            path = paths[index]
            token.raise_if_cancelled()
            progress(index, f"处理 {index + 1}/{len(paths)} · {path.name}")
            if mode == "quality":
                records.append(pixels)
            else:
                if accumulator is None:
                    accumulator = np.empty((height, width, channels),
                                           dtype=np.float32 if mode == "mean" else np.uint16)
                    accumulator[..., :pixels.shape[2]] = pixels
                    if channels > pixels.shape[2]:
                        accumulator[..., 3] = 65535
                elif pixels.shape[:2] != accumulator.shape[:2]:
                    raise ValueError(f"尺寸不一致：{path.name}；请先对齐，程序不会裁切原图")
                else:
                    for y in range(0, height, 128):
                        token.raise_if_cancelled()
                        block = pixels[y:y + 128]
                        region = accumulator[y:y + 128]
                        if block.shape[2] < channels:
                            block = np.pad(block, ((0, 0), (0, 0), (0, 1)), constant_values=65535)
                        if mode == "trails":
                            np.maximum(region, block, out=region)
                        else:
                            region += (block.astype(np.float32) - region) / (index + 1)
            del pixels
        token.raise_if_cancelled()
        if mode == "quality":
            with (output / "quality.partial.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                # Prevent spreadsheet formula execution through imported filenames.
                writer.writerows({**r, "file": "'" + r["file"] if r["file"].startswith(("=", "+", "-", "@")) else r["file"]} for r in records)
            token.raise_if_cancelled()
            (output / "quality.partial.csv").rename(output / "quality.csv")
        else:
            progress(len(paths), "写入完整分辨率 16 位 TIFF")
            if mode == "mean":
                converted = np.empty(accumulator.shape, dtype=np.uint16)
                for y in range(0, accumulator.shape[0], 128):
                    token.raise_if_cancelled()
                    converted[y:y + 128] = np.rint(accumulator[y:y + 128]).astype(np.uint16)
                accumulator = converted
            tifffile.imwrite(output / "result.partial.tif", accumulator, photometric="rgb",
                             extrasamples=["unassalpha"] if accumulator.shape[2] == 4 else None)
            token.raise_if_cancelled()
            (output / "result.partial.tif").rename(output / "result.tif")
        manifest["status"] = "complete"
        progress(len(paths), "处理完成")
        return output
    except Exception as exc:
        manifest.update(status="cancelled" if token.cancelled else "failed", error=str(exc))
        raise
    finally:
        if "decoded" in locals():
            decoded.close()
        (output / "quality.partial.csv").unlink(missing_ok=True)
        (output / "result.partial.tif").unlink(missing_ok=True)
        save_manifest()
