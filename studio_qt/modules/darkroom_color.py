"""16-bit RGB adjustments and ICC conversion for darkroom photos."""
from __future__ import annotations

import math
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import imagecodecs
import numpy as np
import tifffile
from PIL import Image
from PySide6.QtGui import QColorSpace, QImage

from panorama_composite import iter_base_strips, read_base_roi
from white_balance import RAW_SUFFIXES, read_source, sample_neutral


@dataclass(frozen=True)
class ColorInfo:
    profile: bytes | None = None
    shape: tuple | None = None
    strip_rows: int = 0
    extrasamples: tuple = ()
    resolution: tuple | None = None
    resolutionunit: int | None = None


def signature(path):
    stamp = Path(path).stat()
    return str(path), stamp.st_mtime_ns, stamp.st_size, stamp.st_ctime_ns


@lru_cache(maxsize=128)
def _color_info(stamp):
    path = Path(stamp[0])
    if path.suffix.lower() in RAW_SUFFIXES:
        return ColorInfo()
    if path.suffix.lower() in {".tif", ".tiff"}:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            profile = page.tags.get(34675)
            orientation = page.tags.get(274)
            stream = (page.dtype == np.uint16 and page.photometric == 2 and page.planarconfig == 1 and
                      len(page.shape) == 3 and page.shape[2] in (3, 4) and
                      (orientation is None or orientation.value == 1))
            resolution = tuple(page.resolution)
            if orientation is not None and orientation.value in (5, 6, 7, 8):
                resolution = resolution[::-1]
            return ColorInfo(bytes(profile.value) if profile else None,
                             tuple(page.shape) if stream else None,
                             int(page.tilelength if page.is_tiled else page.rowsperstrip) if stream else 0,
                             tuple(int(item) for item in page.extrasamples), resolution, int(page.resolutionunit))
    with Image.open(path) as image:
        resolution = image.info.get("dpi")
        if resolution and image.getexif().get(274, 1) in (5, 6, 7, 8):
            resolution = resolution[::-1]
        return ColorInfo(image.info.get("icc_profile"), resolution=resolution,
                         resolutionunit=2 if resolution else None)


def color_info(path):
    return _color_info(signature(path))


@lru_cache(maxsize=1)
def srgb_space():
    return QColorSpace(QColorSpace.NamedColorSpace.SRgb)


@lru_cache(maxsize=32)
def profile_space(profile):
    return QColorSpace.fromIccProfile(profile)


def is_non_srgb(profile):
    return bool(profile and profile_space(profile) != srgb_space())


def read_color(path, baseline="camera", *, reuse_decode=False):
    return read_source(path, baseline, reuse_decode=reuse_decode, allow_alpha=True, check_profile=False)


def neutral_sample(path, point, baseline, radius=7):
    x, y = point
    info = color_info(path)
    if info.shape is None:
        return sample_neutral(read_color(path, baseline, reuse_decode=True), x, y, radius)
    h, w = info.shape[:2]
    left, top = max(0, x - radius), max(0, y - radius)
    box = (left, top, min(w, x + radius + 1), min(h, y + radius + 1))
    return sample_neutral(read_base_roi(path, box), x - left, y - top, radius)


def recommend_neutral_samples(path, baseline, token):
    from neutral_candidates import suggest_neutral_points

    info = color_info(path)
    if info.shape is None:
        pixels = read_color(path, baseline, reuse_decode=True)
        if pixels.shape[2] == 3:
            return suggest_neutral_points(pixels, token)
        height, width = pixels.shape[:2]
    else:
        height, width = info.shape[:2]
        pixels = area_preview(path, info, 1500, token)
    rgb = np.ascontiguousarray(pixels[..., :3])
    if pixels.shape[2] == 4:
        rgb[pixels[..., 3] == 0] = 0
    candidates = suggest_neutral_points(rgb, token)
    validated = []
    for point in candidates:
        token.raise_if_cancelled()
        x = min(width - 1, round(point["x"] * width / pixels.shape[1]))
        y = min(height - 1, round(point["y"] * height / pixels.shape[0]))
        try:
            gains = neutral_sample(path, (x, y), baseline)
        except ValueError:
            continue
        validated.append({**point, "x": x, "y": y, "gains": gains})
    return validated


def area_preview(path, info, longest, token=None):
    """Average streamed strips in image coordinates using only visible sample pixels."""
    h, w, channels = info.shape
    factor = min(1, longest / max(w, h))
    width, height = max(1, round(w * factor)), max(1, round(h * factor))
    output = np.zeros((height, width, channels), np.float32)
    step = height / h
    for start, block in iter_base_strips(path):
        for offset in range(0, len(block), 128):
            if token is not None:
                token.raise_if_cancelled()
            pixels = block[offset:offset + 128]
            if channels == 4:
                visible = pixels[..., 3] != 0
                weighted = pixels.astype(np.float32)
                weighted[..., :3] *= visible[..., None]
                weighted[..., 3] = visible
            else:
                weighted = pixels.astype(np.float32)
            horizontal = cv2.resize(weighted, (width, len(pixels)), interpolation=cv2.INTER_AREA)
            begin = (start + offset + np.arange(len(pixels))) * step
            top = begin.astype(int)
            first = np.minimum(step, 1 - (begin - top))
            np.add.at(output, top, horizontal * first[:, None, None])
            split = (first < step) & (top + 1 < height)
            np.add.at(output, top[split] + 1, horizontal[split] * (step - first[split, None, None]))
    if channels == 4:
        coverage = output[..., 3]
        np.divide(output[..., :3], coverage[..., None], out=output[..., :3], where=coverage[..., None] > 0)
        output[..., 3] = np.where(coverage > 0, 65535, 0)
    return np.rint(output).clip(0, 65535).astype(np.uint16)


def transform_srgb(rgb, profile):
    """Use Qt's 16-bit ICC path, keeping the image's own alpha out of the transform."""
    source = profile_space(profile)
    if not source.isValid() or source.colorModel() != QColorSpace.ColorModel.Rgb:
        raise ValueError("无法转换这张照片的 ICC 配置，请使用有效的 RGB 色彩配置")
    h, w = rgb.shape[:2]
    pixels = np.full((h, w, 4), 65535, dtype=np.uint16)
    pixels[..., :3] = rgb
    image = QImage(pixels.data, w, h, w * 8, QImage.Format.Format_RGBX64)
    image.setColorSpace(source)
    converted = image.convertedToColorSpace(srgb_space(), QImage.Format.Format_RGBX64)
    if converted.isNull():
        raise ValueError("无法将这张照片转换为 sRGB")
    return np.frombuffer(converted.constBits(), dtype=np.uint16).reshape(h, w, 4)[..., :3].copy()


def write_color_tiff(source, destination, update_rgb, token, progress, *, baseline="camera", info=None,
                     max_workers=4, strip_memory_budget=384 << 20):
    """Write compressed bounded RGB strips, preserving alpha and print resolution."""
    info = info if info is not None else color_info(source)
    token.raise_if_cancelled()
    if info.shape is not None:
        shape = info.shape
        blocks = iter_base_strips(source)
    else:
        pixels = read_color(source, baseline)
        shape = pixels.shape
    h, w, channels = shape
    extrasamples = (info.extrasamples or (2,)) if channels == 4 else None
    # Include correction's float intermediates, ICC working buffers, alpha,
    # predictor output and the encoded bytes in every admitted strip's budget.
    row_limit = min(128, (int(strip_memory_budget) - (2 << 20)) // (w * 176))
    if row_limit < 1:
        raise ValueError("图像宽度超过 16 位校正的一行内存预算")
    if info.shape is not None:
        # Keep output strips inside the source strip so we decode each once.
        rows = max(rows for rows in range(1, row_limit + 1) if info.strip_rows % rows == 0)
    else:
        rows = row_limit
        blocks = ((start, pixels[start:start + rows]) for start in range(0, h, rows))
    reservation = rows * w * 176 + (2 << 20)
    workers = min(max_workers, os.cpu_count() or 1, math.ceil(h / rows),
                  int(strip_memory_budget) // reservation)
    if workers < 1:
        raise ValueError("图像条带过宽，超过 16 位校正的条带内存预算")

    def compress(region, y):
        token.raise_if_cancelled()
        rgb = region[..., :3]
        alpha = region[..., 3:] if channels == 4 else None
        associated = alpha is not None and extrasamples == (1,)
        if associated:
            straight = np.zeros(rgb.shape, dtype=np.float32)
            np.divide(rgb.astype(np.float32) * 65535, alpha, out=straight, where=alpha != 0)
            rgb = np.rint(straight).clip(0, 65535).astype(np.uint16)
        output = update_rgb(rgb, (h, w), y)
        token.raise_if_cancelled()
        if associated:
            output = np.rint(output.astype(np.float32) * (alpha / 65535)).astype(np.uint16)
        if alpha is not None:
            output = np.concatenate((output, alpha), axis=2)
        encoded = imagecodecs.delta_encode(output, axis=1)
        return imagecodecs.deflate_encode(encoded, level=1)

    def regions():
        for start, block in blocks:
            for offset in range(0, len(block), rows):
                region = block[offset:offset + rows]
                if info.shape is not None and len(block) > rows:
                    region = region.copy()
                yield region, start + offset

    def strips():
        pending = deque()
        source_regions = iter(regions())
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="darkroom-tiff") as pool:
            exhausted = False
            try:
                while not exhausted or pending:
                    while not exhausted and len(pending) < workers:
                        token.raise_if_cancelled()
                        item = next(source_regions, None)
                        if item is None:
                            exhausted = True
                            break
                        region, y = item
                        pending.append((y + len(region), pool.submit(compress, region, y)))
                    if not pending:
                        break
                    end, future = pending.popleft()
                    while True:
                        token.raise_if_cancelled()
                        try:
                            payload = future.result(timeout=.1)
                            break
                        except TimeoutError:
                            if future.done():
                                raise
                    yield payload
                    del payload, future
                    progress(min(99, 100 * end / h), "正在写入 16 位 TIFF…")
            finally:
                source_regions.close()
                for _, future in pending:
                    future.cancel()

    destination = Path(destination)
    partial = destination.with_suffix(".partial.tif")
    compressed = strips()
    try:
        with tifffile.TiffWriter(partial, bigtiff=h * w * channels * 2 >= 4_000_000_000) as writer:
            writer.write(compressed, shape=shape, dtype=np.uint16, photometric="rgb", planarconfig="contig",
                         extrasamples=extrasamples, compression=8, predictor=2, rowsperstrip=rows,
                         iccprofile=bytes(srgb_space().iccProfile()), resolution=info.resolution,
                         resolutionunit=info.resolutionunit, metadata=None)
        token.raise_if_cancelled()
        partial.replace(destination)
    finally:
        compressed.close()
        partial.unlink(missing_ok=True)
        if hasattr(blocks, "close"):
            blocks.close()
    return destination
