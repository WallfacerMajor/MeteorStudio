"""Tk-free MeteorStudio photo compositor: pixels, masks, candidates and export.

The desktop editor re-exports these names. Keep processing in this module so
command-line callers never construct or import a Tk workspace.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import sys
import threading
import uuid
import time
import traceback
import gc
import tempfile
import weakref
from collections import OrderedDict, deque
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from types import SimpleNamespace, MethodType
from typing import Callable, Iterable

import cv2
import numpy as np
import psutil
import tifffile
from PIL import Image, ImageOps
from meteor_blending import BLEND_MODES, blend_kind, blend_signal, remove_mask_stars
from meteor_stroke_groups import connected_components_for_paints, directly_touching_paints, union_group_mask
from meteor_detection import (
    ML_FEATURE_NAMES, calibrate_secondary_candidate_scores, candidate_feature_vector,
    fixed_position_repeat_ids, predict_gradient_boosting, prepare_ml_maps,
)

PROJECT_VERSION = 29
TIFF_SUFFIXES = {'.tif', '.tiff'}
RAW_SUFFIXES = {'.arw', '.nef', '.nrw', '.cr2', '.cr3', '.crw'}
SOURCE_SUFFIXES = TIFF_SUFFIXES | RAW_SUFFIXES
EDIT_HISTORY_LIMIT = 100
_LSD_DETECT_LIMIT = threading.BoundedSemaphore(4)


class _FullImageFlight:
    """One bounded decode or cache-variant publication shared by waiting workers."""

    def __init__(self) -> None:
        self.event = threading.Event()
        self.value: np.ndarray | None = None
        self.error: BaseException | None = None
        self.owners = 0


def preview_memory_budgets() -> tuple[int, int, int]:
    """Choose bounded caches from currently available RAM, not image count."""
    available = available_preview_memory()
    display = int(np.clip(available * 0.12, 96 << 20, 1536 << 20))
    precision = int(np.clip(available * 0.07, 96 << 20, 1024 << 20))
    viewport = int(np.clip(available * 0.02, 32 << 20, 256 << 20))
    return display, precision, viewport


def available_preview_memory() -> int:
    """Limit new allocations by both physical RAM and Windows commit headroom."""
    available = int(psutil.virtual_memory().available)
    if sys.platform == "win32":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total_physical", "available_physical", "total_pagefile",
                        "available_pagefile", "total_virtual", "available_virtual",
                        "available_extended_virtual",
                    )
                ]

            status = MemoryStatus()
            status.length = ctypes.sizeof(status)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                available = min(available, int(status.available_pagefile), int(status.available_virtual))
        except (AttributeError, OSError, ValueError):
            pass
    return max(1, available)


def copy_exact_work_frame(
    base: np.ndarray, scratch: Path, mapped_frames: list[np.memmap] | None = None,
) -> np.ndarray:
    """Keep a 16-bit exact canvas without consuming scarce commit memory."""
    if available_preview_memory() >= max(3 << 30, int(base.nbytes) * 8):
        try:
            return base.copy()
        except MemoryError:
            pass
    try:
        mapped = np.memmap(
            scratch / "exact-canvas.dat", mode="w+", dtype=base.dtype,
            shape=base.shape,
        )
        for y0 in range(0, base.shape[0], 128):
            y1 = min(base.shape[0], y0 + 128)
            mapped[y0:y1] = base[y0:y1]
        if mapped_frames is not None:
            mapped_frames.append(mapped)
        return mapped
    except OSError as exc:
        raise OSError(
            "无法创建精准预览临时工作文件；请检查系统临时目录的可用空间和访问权限。"
        ) from exc


def ordered_prefetch(items: Iterable, loader, workers: int = 2):
    """Yield in source order while decoding a bounded number of future items."""
    sequence = iter(items)
    with ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="meteor-pipeline") as pool:
        pending = deque()
        for _ in range(max(1, workers)):
            try:
                item = next(sequence)
            except StopIteration:
                break
            pending.append((item, pool.submit(loader, item)))
        while pending:
            item, future = pending.popleft()
            try:
                following = next(sequence)
            except StopIteration:
                following = None
            if following is not None:
                pending.append((following, pool.submit(loader, following)))
            yield item, future.result()


@dataclass
class Stroke:
    points: list[tuple[float, float]]
    width: int
    feather: int
    erase: bool = False
    locked: bool = False
    auto_score: int | None = None
    offset_x: float = 0.0
    offset_y: float = 0.0
    rotation: float = 0.0
    length_scale: float = 1.0
    width_scale: float = 1.0
    opacity: float = 1.0
    brightness_override: float | None = None
    background_cleanup_override: float | None = None
    saturation_override: float | None = None
    preserve_brightness_override: bool | None = None
    match_exposure_override: bool | None = None
    blend_mode_override: str | None = None
    auto_blend_enabled: bool = True
    auto_strength: str = "标准"
    auto_black_point: float | None = None
    auto_cleanup: float | None = None
    auto_brightness: float | None = None
    auto_feather: int | None = None
    # A deliberate brush/slider feather wins over automatic mask expansion.
    # Missing in older projects means keep their existing rendered appearance.
    feather_manual: bool = False
    # Pixel source used by this meteor.  Geometry remains independent, so a
    # meteor extracted from the untouched frame can still be moved onto the
    # aligned clean-base canvas without forcing its neighbours back to raw.
    source_mode: str = "aligned"
    star_removal: float = 0.0
    mask_choke: float = 0.0
    black_point_override: float | None = None
    group_id: str | None = None
    group_pivot_x: float | None = None
    group_pivot_y: float | None = None
    group_axis_angle: float | None = None
    # A destination-space circular brush becomes an ellipse in source space
    # when its meteor is stretched.  This optional inverse linear transform
    # preserves the circular footprint after the group's forward transform.
    brush_shape: tuple[float, float, float, float] | None = None
    # Automatic trails can carry a small, source-space ridge profile.  Each
    # item is (along, cross, half_width, confidence, valid), where cross and
    # half_width are normalised by min(image width, image height).  It is
    # deliberately optional: old projects retain their exact corridor mask.
    auto_profile: list[tuple[float, float, float, float, bool]] | None = None


# New meteors receive modest off-axis star cleanup. Keep Stroke's neutral
# default and project-load fallback at zero so existing saved work stays exact.
NEW_METEOR_STAR_REMOVAL = 40.0
CANDIDATE_SCORE_MIN = 1
CANDIDATE_SCORE_MAX = 100


def alignment_tracks_to_strokes(
    tracks: list[dict], width: int, height: int, source_mode: str = "aligned",
) -> list[Stroke]:
    """Convert screening tracks carried by alignment into locked meteor masks."""
    result = []
    mask_width = max(12, round(min(width, height) * 0.004))
    feather = max(6, round(mask_width * 0.55))
    for track in tracks:
        start = track.get("aligned_start_normalized") or track.get("start_normalized")
        end = track.get("aligned_end_normalized") or track.get("end_normalized")
        if not (
            isinstance(start, (list, tuple)) and isinstance(end, (list, tuple))
            and len(start) == 2 and len(end) == 2
        ):
            continue
        points = [
            (float(start[0]), float(start[1])),
            (float(end[0]), float(end[1])),
        ]
        result.append(Stroke(
            points, width=mask_width, feather=feather, locked=True,
            auto_score=int(track.get("score", 100)), source_mode=source_mode,
            star_removal=NEW_METEOR_STAR_REMOVAL,
        ))
    return result


def screening_rejected_track_match(stroke: Stroke, review: dict) -> bool:
    """Match one proposal to an explicitly rejected trail, not its neighbours."""
    if not stroke.points or len(stroke.points) < 2:
        return False
    width = int(review.get("analysis_width", 0))
    height = int(review.get("analysis_height", 0))
    if width < 2 or height < 2:
        return False
    a, b = np.asarray(stroke.points[0], float), np.asarray(stroke.points[-1], float)
    vector = b - a
    length = float(np.linalg.norm(vector))
    if length < 1e-6:
        return False
    axis = vector / length
    for item in review.get("candidates", []):
        if item.get("label") != "not_meteor":
            continue
        aligned_start = item.get("aligned_start_normalized")
        aligned_end = item.get("aligned_end_normalized")
        if aligned_start is not None and aligned_end is not None:
            c, d = np.asarray(aligned_start, float), np.asarray(aligned_end, float)
        else:
            c = np.asarray([item["start"][0] / (width - 1), item["start"][1] / (height - 1)], float)
            d = np.asarray([item["end"][0] / (width - 1), item["end"][1] / (height - 1)], float)
        other = d - c
        other_length = float(np.linalg.norm(other))
        if other_length < 1e-6 or abs(float(np.dot(axis, other / other_length))) < 0.985:
            continue
        # Require the same line and substantial longitudinal overlap. This
        # avoids rejecting a genuine, parallel meteor next to the old residual.
        cross = max(
            abs(float(axis[0] * (c[1] - a[1]) - axis[1] * (c[0] - a[0]))),
            abs(float(axis[0] * (d[1] - a[1]) - axis[1] * (d[0] - a[0]))),
        )
        if cross > 0.003:
            continue
        lo, hi = sorted((float(np.dot(c - a, axis)), float(np.dot(d - a, axis))))
        overlap = max(0.0, min(length, hi) - max(0.0, lo))
        if overlap >= 0.6 * min(length, other_length):
            return True
    return False


def normalized_source_mode(stroke: Stroke) -> str:
    return "original" if stroke.source_mode == "original" else "aligned"


def alignment_status_requires_original(status: object) -> bool:
    """Whether an alignment result has no usable aligned pixel layer."""
    # An output filename alone is not evidence of alignment: failed runs can
    # deliberately export a copy of the untouched source into the project.
    text = str(status or "").replace(" ", "")
    return any(marker in text for marker in (
        "原始状态", "未对齐", "需处理", "对齐失败", "无法对齐",
    ))


def drop_fixed_position_candidate_strokes(found: dict[str, list[Stroke]], files: list[Path]) -> int:
    """Drop automatic batch proposals that recur at one normalized position."""
    fixed_tracks = []
    for sequence, path in enumerate(files):
        key = str(path)
        for stroke in found.get(key, []):
            if len(stroke.points) < 2:
                continue
            fixed_tracks.append({
                "id": (key, id(stroke)), "sequence": sequence,
                "start": stroke.points[0], "end": stroke.points[-1],
                # The helper's normalized floor is conservative enough for
                # candidate masks without coupling this batch worker to a
                # decoded image size.
                "width": 0.0,
            })
    fixed_ids = fixed_position_repeat_ids(fixed_tracks)
    if fixed_ids:
        for key, strokes in tuple(found.items()):
            found[key] = [
                stroke for stroke in strokes if (key, id(stroke)) not in fixed_ids
            ]
            if not found[key]:
                found.pop(key, None)
    return len(fixed_ids)


def stroke_is_transformed(stroke: Stroke, tolerance: float = 1e-4) -> bool:
    """Return whether a meteor has a non-default geometric transform."""
    return (
        abs(float(stroke.offset_x)) > tolerance
        or abs(float(stroke.offset_y)) > tolerance
        or abs(float(stroke.rotation)) > tolerance
        or abs(float(stroke.length_scale) - 1.0) > tolerance
        or abs(float(stroke.width_scale) - 1.0) > tolerance
    )


def reset_stroke_geometry(stroke: Stroke) -> None:
    """Restore only geometry; keep mask, opacity, and per-meteor adjustments."""
    stroke.offset_x = 0.0
    stroke.offset_y = 0.0
    stroke.rotation = 0.0
    stroke.length_scale = 1.0
    stroke.width_scale = 1.0


def scaled_stroke_copy(stroke: Stroke, scale: float) -> Stroke:
    """Scale pixel-valued mask fields while retaining every object/group field."""
    return replace(
        stroke, points=stroke.points.copy(),
        width=max(1, int(round(stroke.width * scale))),
        feather=max(0, int(round(stroke.feather * scale))),
        offset_x=stroke.offset_x * scale, offset_y=stroke.offset_y * scale,
        auto_feather=(None if stroke.auto_feather is None else
                      max(1, int(round(stroke.auto_feather * scale)))),
        auto_profile=(None if stroke.auto_profile is None else list(stroke.auto_profile)),
    )


def valid_brush_shape(value) -> tuple[float, float, float, float] | None:
    """Ignore malformed saved matrices rather than allocating an unbounded ROI."""
    if value is None:
        return None
    try:
        matrix = np.asarray(value, np.float64).reshape(2, 2)
        singular = np.linalg.svd(matrix, compute_uv=False)
        if np.isfinite(matrix).all() and np.all((singular >= 0.05) & (singular <= 20.0)):
            return tuple(float(v) for v in matrix.flat)
    except (ValueError, TypeError, np.linalg.LinAlgError):
        pass
    return None


def brush_shape_extent(stroke: Stroke) -> float:
    matrix = valid_brush_shape(stroke.brush_shape)
    return max(1.0, float(np.linalg.norm(np.asarray(matrix).reshape(2, 2), ord=2))) if matrix else 1.0


def active_stroke_keys(
    strokes: dict[str, list[Stroke]], pairs: dict[str, Path],
) -> list[str]:
    """Return only marked sources that belong to the current input pairing.

    Autosave intentionally remembers masks from earlier batches.  Those masks
    must remain recoverable, but they must never leak into preview or export
    after the user selects a different source set and clean base.
    """
    return [key for key, values in strokes.items() if values and key in pairs]


def normalize_array(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim == 3 and array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"不支持的图像数组形状：{array.shape}")
    return array[..., :3]


def read_image(path: Path) -> np.ndarray:
    if path.suffix.lower() in RAW_SUFFIXES:
        from meteor_raw_io import read_rgb
        return read_rgb(path, output_bps=16)
    if path.suffix.lower() in TIFF_SUFFIXES:
        try:
            return normalize_array(tifffile.imread(path))
        except ValueError as exc:
            if "requires the 'imagecodecs' package" not in str(exc):
                raise
            # OpenCV ships a TIFF decoder for common compressed camera/export
            # files. Preserve native 16-bit pixels and convert its BGR order to
            # the RGB order returned by tifffile.
            decoded = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if decoded is None:
                raise exc
            if decoded.ndim == 3 and decoded.shape[-1] == 3:
                decoded = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            elif decoded.ndim == 3 and decoded.shape[-1] == 4:
                decoded = cv2.cvtColor(decoded, cv2.COLOR_BGRA2RGBA)
            return normalize_array(decoded)
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return np.asarray(image)


def read_image_for_preview(path: Path) -> np.ndarray:
    """Reuse exact TIFF decode for interactive analysis; exports use read_image."""
    path = Path(path)
    if path.suffix.lower() in TIFF_SUFFIXES:
        from shared_photo_cache import cached_tiff_array
        return normalize_array(cached_tiff_array(path, copy=False))
    if path.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
        from shared_photo_cache import cached_pillow_rgb
        return cached_pillow_rgb(path, copy=False)
    return read_image(path)


class _TiffDisplayRoiSource:
    """Read visible pixels from uncompressed TIFF strips without decoding a frame."""

    def __init__(self, path: Path, height: int, width: int) -> None:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            shape = page.shape
            dtype = np.dtype(page.dtype)
            samples = int(page.samplesperpixel)
            rows_per_strip = int(page.rowsperstrip or 0)
            orientation = page.tags.get(274)
            if (
                page.is_tiled or int(page.compression) != 1
                or int(page.photometric) != 2
                or int(page.planarconfig) != 1
                or int(orientation.value if orientation is not None else 1) != 1
                or len(shape) != 3 or shape[:2] != (height, width)
                or samples not in (3, 4) or shape[2] != samples
                or dtype.kind != "u" or dtype.itemsize not in (1, 2)
                or rows_per_strip <= 0
            ):
                raise ValueError("TIFF 不支持按行读取")
            offsets = tuple(int(value) for value in page.dataoffsets)
            byte_counts = tuple(int(value) for value in page.databytecounts)
            row_bytes = width * samples * dtype.itemsize
            if len(offsets) != (height + rows_per_strip - 1) // rows_per_strip or any(
                byte_counts[index] < min(rows_per_strip, height - index * rows_per_strip) * row_bytes
                for index in range(len(offsets))
            ):
                raise ValueError("TIFF 条带布局不支持按行读取")
            self._dtype = dtype.newbyteorder(tif.byteorder)
            self._samples = samples
            self._rows_per_strip = rows_per_strip
            self._row_bytes = row_bytes
            self._offsets = offsets
        self.shape = (height, width, 3)
        self.dtype = np.dtype(np.uint8)
        self._file = path.open("rb")

    def __enter__(self):
        return self

    def __exit__(self, *_args) -> None:
        self._file.close()

    def __getitem__(self, slices: tuple[slice, slice]) -> np.ndarray:
        y_slice, x_slice = slices
        if (not isinstance(y_slice, slice) or not isinstance(x_slice, slice)
                or y_slice.step not in (None, 1) or x_slice.step not in (None, 1)):
            raise IndexError("TIFF 局部读取只支持连续矩形")
        height, width = self.shape[:2]
        y0, y1, _ = y_slice.indices(height)
        x0, x1, _ = x_slice.indices(width)
        result = np.empty((max(0, y1 - y0), max(0, x1 - x0), 3), np.uint8)
        row_size = (x1 - x0) * self._samples * self._dtype.itemsize
        for index, y in enumerate(range(y0, y1)):
            strip = y // self._rows_per_strip
            offset = (self._offsets[strip]
                      + (y % self._rows_per_strip) * self._row_bytes
                      + x0 * self._samples * self._dtype.itemsize)
            self._file.seek(offset)
            data = self._file.read(row_size)
            if len(data) != row_size:
                raise OSError("TIFF 局部读取不完整")
            row = np.frombuffer(data, self._dtype).reshape(x1 - x0, self._samples)
            if self._dtype.itemsize == 2:
                result[index] = np.right_shift(row[:, :3], 8).astype(np.uint8)
            else:
                result[index] = row[:, :3]
        return result


def to_uint16(array: np.ndarray) -> np.ndarray:
    if array.dtype == np.uint16:
        return array.copy()
    if array.dtype == np.uint8:
        return array.astype(np.uint16) * 257
    if np.issubdtype(array.dtype, np.floating):
        maximum = float(np.nanmax(array))
        if not np.isfinite(maximum):
            raise ValueError("图像没有有效像素")
        normalized_linear = maximum <= 1.5
        output = np.empty(array.shape, dtype=np.uint16)
        pixels_per_row = int(np.prod(array.shape[1:])) if array.ndim > 1 else 1
        rows_per_chunk = max(1, 4_000_000 // max(1, pixels_per_row))
        # Work in bounded row chunks: a 7952×5304 float TIFF is ~500 MB, and a
        # whole-frame gamma expression would temporarily allocate several copies.
        for start in range(0, array.shape[0], rows_per_chunk):
            stop = min(array.shape[0], start + rows_per_chunk)
            chunk = np.asarray(array[start:stop], dtype=np.float32).copy()
            np.nan_to_num(chunk, copy=False, nan=0.0, posinf=1.0 if normalized_linear else 65535.0, neginf=0.0)
            if normalized_linear:
                np.clip(chunk, 0.0, 1.0, out=chunk)
                low = chunk <= 0.0031308
                chunk[low] *= 12.92
                high = ~low
                chunk[high] = 1.055 * np.power(chunk[high], 1.0 / 2.4) - 0.055
                chunk *= 65535.0
            else:
                np.clip(chunk, 0.0, 65535.0, out=chunk)
            output[start:stop] = chunk.astype(np.uint16)
        return output
    result = array.astype(np.float32)
    return np.nan_to_num(result, nan=0.0, posinf=65535.0, neginf=0.0).clip(0, 65535).astype(np.uint16)


def display_from_uint16(array16: np.ndarray) -> np.ndarray:
    """Pack a 16-bit RGB frame into its exact 8-bit display without a 16-bit temporary."""
    display = np.empty(array16.shape, dtype=np.uint8)
    np.right_shift(array16, 8, out=display, casting="unsafe")
    return display


def read_uint16_pair(first: Path, second: Path) -> tuple[np.ndarray, np.ndarray]:
    """Decode two independent layers concurrently without decoding duplicates."""
    if first == second:
        image = to_uint16(read_image(first))
        return image, image
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="meteor-decode") as pool:
        future_first = pool.submit(lambda: to_uint16(read_image(first)))
        future_second = pool.submit(lambda: to_uint16(read_image(second)))
        return future_first.result(), future_second.result()


def place_source_on_canvas(image: np.ndarray, target_height: int, target_width: int) -> np.ndarray:
    """Centre an untouched camera frame on a PTGui canvas without stretching it."""
    height, width = image.shape[:2]
    if (height, width) == (target_height, target_width):
        return image
    scale = min(1.0, target_width / max(1, width), target_height / max(1, height))
    if scale < 1.0:
        placed = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        placed = image
    canvas = np.zeros((target_height, target_width, *placed.shape[2:]), dtype=placed.dtype)
    y0 = max(0, (target_height - placed.shape[0]) // 2)
    x0 = max(0, (target_width - placed.shape[1]) // 2)
    canvas[y0:y0 + placed.shape[0], x0:x0 + placed.shape[1]] = placed
    return canvas


def image_info(path: Path) -> tuple[int, int, str, int]:
    if path.suffix.lower() in RAW_SUFFIXES:
        from meteor_raw_io import image_info as raw_image_info
        return raw_image_info(path)
    if path.suffix.lower() in TIFF_SUFFIXES:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            shape = page.shape
            dtype = np.dtype(page.dtype)
        if len(shape) == 2:
            height, width = shape
            channels = 1
        elif shape[-1] in (3, 4):
            height, width, channels = shape
        elif shape[0] in (3, 4):
            channels, height, width = shape
        else:
            raise ValueError(f"无法识别 TIFF 尺寸：{shape}")
        return width, height, str(dtype), channels
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        width, height = image.size
        return width, height, image.mode, len(image.getbands())


def atomic_write_tiff(path: Path, array: np.ndarray) -> None:
    temp = path.with_name(path.stem + ".writing" + path.suffix)
    tifffile.imwrite(temp, array, photometric="rgb", compression="deflate")
    with tifffile.TiffFile(temp) as tif:
        if tif.pages[0].shape[:2] != array.shape[:2]:
            raise IOError("TIFF 写入校验失败")
    os.replace(temp, path)


def atomic_write_jpeg(path: Path, array16: np.ndarray, quality: int = 95) -> None:
    temp = path.with_name(path.stem + ".writing" + path.suffix)
    array8 = (array16 if array16.dtype == np.uint8 else
              np.right_shift(array16, 8).astype(np.uint8))
    Image.fromarray(array8, "RGB").save(temp, quality=quality, subsampling=0)
    with Image.open(temp) as check:
        check.verify()
    os.replace(temp, path)


def meteor_mask_boxes(mask: np.ndarray, preview_limit: int = 2000) -> list[tuple[int, int, int, int]]:
    """Return compact full-resolution boxes for disconnected meteor regions."""
    height, width = mask.shape[:2]
    scale = min(1.0, preview_limit / max(1, width, height))
    if scale < 1.0:
        # OpenCV resize has no float16 implementation. Export masks are kept in
        # float16 to limit 8K memory use, so promote only this small analysis
        # input rather than failing on long/transformed meteor footprints.
        resize_input = mask.astype(np.float32) if mask.dtype == np.float16 else mask
        preview = cv2.resize(
            resize_input, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        preview = mask
    binary = np.where(preview > 0.06, 255, 0).astype(np.uint8)
    if not np.any(binary):
        return []
    kernel_size = max(3, int(round(min(binary.shape[:2]) * 0.003)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    inverse = 1.0 / scale
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if w * h < 4:
            continue
        x0 = max(0, int(np.floor(x * inverse)))
        y0 = max(0, int(np.floor(y * inverse)))
        x1 = min(width, int(np.ceil((x + w) * inverse)))
        y1 = min(height, int(np.ceil((y + h) * inverse)))
        boxes.append((x0, y0, x1, y1))
    return sorted(boxes, key=lambda box: (box[1], box[0]))


def annotate_meteor_sources(
    image16: np.ndarray, annotations: list[dict], *, origin=(0, 0), full_shape=None
) -> tuple[np.ndarray, list[dict]]:
    """Create an 8-bit review copy with source names beside each meteor region."""
    # The export canvas is already uint16. Converting it to uint16 again used
    # to copy an entire 8K frame before the 8-bit review image was made.
    shown = (image16.copy() if image16.dtype == np.uint8 else
             np.right_shift(image16 if image16.dtype == np.uint16 else to_uint16(image16), 8)
             .astype(np.uint8))
    height,width=full_shape or shown.shape[:2]
    class Painter:
        def __getattr__(self,name):
            function=getattr(cv2,name)
            def draw(image,*args,**kwargs):
                args=list(args)
                positions=(1,) if name=='putText' else (0,1)
                for index in positions:
                    point=args[index];args[index]=(int(point[0]-origin[0]),int(point[1]-origin[1]))
                return function(image,*args,**kwargs)
            return draw
    paint=Painter()
    longest = max(width, height)
    font_scale = float(np.clip(longest / 3600.0, 0.65, 2.4))
    thickness = max(1, round(font_scale * 1.6))
    pad = max(4, round(font_scale * 5))
    palette = (
        (255, 190, 45), (80, 220, 255), (255, 105, 190), (120, 255, 120),
        (195, 135, 255), (255, 145, 80),
    )
    label_records = []
    original_count = sum(
        len(annotation.get("boxes", []))
        for annotation in annotations if annotation.get("original_state")
    )
    transformed_count = sum(
        len(annotation.get("boxes", []))
        for annotation in annotations if annotation.get("transformed")
    )
    banner_bottom = 0
    if original_count:
        warning = f"WARNING: RED = ORIGINAL / UNALIGNED SOURCE - CHECK POSITION ({original_count})"
        warning_scale = max(0.55, font_scale * 0.82)
        warning_thickness = max(1, round(thickness * 0.9))
        (warning_width, warning_height), warning_baseline = cv2.getTextSize(
            warning, cv2.FONT_HERSHEY_SIMPLEX, warning_scale, warning_thickness
        )
        banner_height = min(height, warning_height + warning_baseline + pad * 3)
        banner_bottom = banner_height
        paint.rectangle(shown, (0, 0), (min(width - 1, warning_width + pad * 3), banner_height), (145, 0, 0), -1)
        paint.putText(
            shown, warning, (pad, warning_height + pad), cv2.FONT_HERSHEY_SIMPLEX,
            warning_scale, (255, 235, 80), warning_thickness, cv2.LINE_AA,
        )
    if transformed_count:
        notice = f"ORANGE = MANUALLY TRANSFORMED; CYAN DASH = ORIGINAL POSITION ({transformed_count})"
        notice_scale = max(0.52, font_scale * 0.75)
        notice_thickness = max(1, round(thickness * 0.85))
        (notice_width, notice_height), notice_baseline = cv2.getTextSize(
            notice, cv2.FONT_HERSHEY_SIMPLEX, notice_scale, notice_thickness
        )
        notice_top = min(height - 1, banner_bottom)
        notice_bottom = min(height, notice_top + notice_height + notice_baseline + pad * 3)
        if notice_bottom > notice_top:
            paint.rectangle(
                shown, (0, notice_top),
                (min(width - 1, notice_width + pad * 3), notice_bottom), (75, 35, 0), -1,
            )
            paint.putText(
                shown, notice, (pad, min(height - pad, notice_top + notice_height + pad)),
                cv2.FONT_HERSHEY_SIMPLEX, notice_scale, (255, 190, 45),
                notice_thickness, cv2.LINE_AA,
            )

    def dashed_line(start, end, color, line_width):
        start = np.asarray(start, dtype=np.float32)
        end = np.asarray(end, dtype=np.float32)
        distance = float(np.linalg.norm(end - start))
        if distance < 1.0:
            return
        direction = (end - start) / distance
        position = 0.0
        dash = max(5.0, line_width * 4.0)
        while position < distance:
            segment_end = min(distance, position + dash)
            a = start + direction * position
            b = start + direction * segment_end
            paint.line(
                shown, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)),
                color, line_width,
            )
            position += dash * 2.0

    def dashed_rectangle(box, color, line_width):
        x0, y0, x1, y1 = box
        x1, y1 = max(x0, x1 - 1), max(y0, y1 - 1)
        for start, end in (
            ((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)),
            ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0)),
        ):
            dashed_line(start, end, color, line_width)

    for source_index, annotation in enumerate(annotations):
        source_name = str(annotation["source"])
        boxes = annotation.get("boxes", [])
        original_state = bool(annotation.get("original_state", False))
        transformed = bool(annotation.get("transformed", False))
        original_boxes = annotation.get("original_boxes", [])
        color = (
            (255, 45, 45) if original_state
            else ((255, 145, 35) if transformed else palette[source_index % len(palette)])
        )
        for region_index, (x0, y0, x1, y1) in enumerate(boxes, start=1):
            meteor_index = annotation.get("meteor_index")
            suffix = (
                f" #{meteor_index}" if meteor_index is not None
                else (f" #{region_index}" if len(boxes) > 1 else "")
            )
            prefix_parts = []
            if original_state:
                prefix_parts.append("!! ORIGINAL / UNALIGNED !!")
            if transformed:
                prefix_parts.append("!! TRANSFORMED !!")
            prefix = (" ".join(prefix_parts) + " ") if prefix_parts else ""
            label = (prefix + source_name + suffix).encode("ascii", "replace").decode("ascii")
            paint.rectangle(shown, (x0, y0), (max(x0, x1 - 1), max(y0, y1 - 1)), color, thickness)
            original_box = original_boxes[region_index - 1] if region_index <= len(original_boxes) else None
            if transformed and original_box is not None:
                dashed_rectangle(original_box, (55, 230, 255), max(1, thickness))
                ox0, oy0, ox1, oy1 = original_box
                original_center = ((ox0 + ox1) // 2, (oy0 + oy1) // 2)
                transformed_center = ((x0 + x1) // 2, (y0 + y1) // 2)
                if original_center != transformed_center:
                    paint.arrowedLine(
                        shown, original_center, transformed_center, (55, 230, 255),
                        max(1, thickness), cv2.LINE_AA, tipLength=0.12,
                    )
            if original_state:
                inset = max(2, thickness * 2)
                paint.rectangle(
                    shown, (max(0, x0 - inset), max(0, y0 - inset)),
                    (min(width - 1, x1 - 1 + inset), min(height - 1, y1 - 1 + inset)),
                    (255, 230, 40), max(1, thickness),
                )
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            label_x = int(np.clip(x0, 0, max(0, width - text_width - pad * 2)))
            preferred_y = y0 - pad * 2
            if preferred_y - text_height - baseline < 0:
                preferred_y = min(height - baseline - pad, y1 + text_height + pad * 2)
            text_y = int(np.clip(preferred_y, text_height + pad, height - baseline - pad))
            paint.rectangle(
                shown,
                (label_x, text_y - text_height - pad),
                (min(width - 1, label_x + text_width + pad * 2), min(height - 1, text_y + baseline + pad)),
                (10, 10, 10), -1,
            )
            paint.putText(
                shown, label, (label_x + pad, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, color, thickness, cv2.LINE_AA,
            )
            paint.line(shown, (x0, y0), (label_x + pad, text_y + baseline), color, thickness)
            label_records.append({
                "label": label, "source": source_name, "box": [x0, y0, x1, y1],
                "original_state": original_state,
                "transformed": transformed,
                "original_box": list(original_box) if original_box is not None else None,
                "transform": annotation.get("transform"),
                "warning": "original source; verify alignment and position" if original_state else None,
            })
    return shown, label_records


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    counter = 2
    while True:
        candidate = path.with_name(f"{path.stem}_v{counter}{path.suffix}")
        if not candidate.exists():
            return candidate
        counter += 1


def autosave_file_path() -> Path:
    if sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", str(Path.home())))
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support"
    else:
        root = Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local" / "share")))
    return root / "MeteorComposer" / "autosave.json"


def user_model_file_path() -> Path:
    return autosave_file_path().parent / "models" / "meteor_ranker_user.json"


def user_dataset_file_path() -> Path:
    return autosave_file_path().parent / "models" / "candidate_dataset_user.npz"


def bundled_resource_path(name: str) -> Path:
    bundle_root = getattr(sys, "_MEIPASS", None)
    if bundle_root:
        candidate = Path(bundle_root) / name
        if candidate.is_file():
            return candidate
    return Path(__file__).resolve().parent / name


def normalized_auto_profile(stroke: Stroke) -> list[tuple[float, float, float, float, bool]]:
    """Return a defensive copy of a persisted automatic ridge profile.

    Profiles are data from an earlier analysis pass, so malformed/legacy data
    must be ignored rather than turning a usable old mask into an empty one.
    """
    if stroke.erase or stroke.feather_manual or stroke.group_id is not None:
        return []
    result: list[tuple[float, float, float, float, bool]] = []
    for item in stroke.auto_profile or []:
        if not isinstance(item, (list, tuple)) or len(item) < 4:
            continue
        try:
            along = float(item[0])
            cross = float(item[1])
            half = float(item[2])
            confidence = float(item[3])
            valid = bool(item[4]) if len(item) >= 5 else confidence > 0.0
        except (TypeError, ValueError):
            continue
        if (np.isfinite(along) and np.isfinite(cross) and np.isfinite(half)
                and np.isfinite(confidence) and 0.0 <= along <= 1.0
                and half > 0.0):
            result.append((along, cross, half, confidence, valid))
    # A measured ridge is an optional refinement, never permission to erase
    # the old complete corridor. Sparse bright samples are often stars or a
    # local residual, and using them as the entire mask makes a real trail
    # disappear. Require both density and a meaningful continuous span before
    # any caller (bounds, ROI or renderer) can use the profile.
    valid_count = 0
    longest_run = 0
    longest_span = 0.0
    run_start: float | None = None
    run_length = 0
    for along, _cross, _half, _confidence, valid in result:
        if valid:
            valid_count += 1
            if run_length == 0:
                run_start = along
            run_length += 1
            longest_run = max(longest_run, run_length)
            longest_span = max(longest_span, along - float(run_start))
        else:
            run_start = None
            run_length = 0
    sufficient = (
        valid_count >= 8
        and valid_count / max(1, len(result)) >= 0.15
        and longest_run >= 6
        and longest_span >= 0.12
    )
    return result if sufficient else []


def auto_profile_pixel_points(
    stroke: Stroke, width: int, height: int,
) -> list[tuple[np.ndarray, float, float, bool]]:
    """Convert automatic source-profile samples to source-image pixels."""
    profile = normalized_auto_profile(stroke)
    if len(profile) < 2 or len(stroke.points) < 2:
        return []
    start = np.asarray((stroke.points[0][0] * (width - 1), stroke.points[0][1] * (height - 1)), np.float32)
    end = np.asarray((stroke.points[-1][0] * (width - 1), stroke.points[-1][1] * (height - 1)), np.float32)
    vector = end - start
    length = float(np.hypot(*vector))
    if length < 1e-4:
        return []
    normal = np.asarray((-vector[1] / length, vector[0] / length), np.float32)
    unit = float(max(1, min(width, height)))
    return [
        (start + vector * along + normal * (cross * unit), half * unit, confidence, valid)
        for along, cross, half, confidence, valid in profile
    ]


def auto_profile_extent(stroke: Stroke, width: int, height: int) -> float | None:
    """Largest profile reach in pixels, used to keep ROI bounds local."""
    samples = auto_profile_pixel_points(stroke, width, height)
    if not samples:
        return None
    return max((abs(float(point[1])) + float(point[2]) for point in samples if point[3]), default=None)


def auto_profile_bounds_pad(stroke: Stroke, width: int, height: int) -> float | None:
    extent = auto_profile_extent(stroke, width, height)
    if extent is None:
        return None
    feather_ratio = max(0.0, float(stroke.feather) / max(1.0, float(stroke.width)))
    return max(2.0, extent * (1.0 + 2.4 * feather_ratio) + 2.0)


def complete_mask_bounds_pad(stroke: Stroke, width: int, height: int) -> float:
    """Bounds that can contain either a measured profile or its safe fallback."""
    legacy = (stroke.width + stroke.feather * 4) * brush_shape_extent(stroke)
    profile = auto_profile_bounds_pad(stroke, width, height)
    return max(float(legacy), 0.0 if profile is None else float(profile))


def _render_auto_profile_mask(
    layer: np.ndarray, stroke: Stroke, width: int, height: int, x0: int, y0: int,
) -> bool:
    """Render a variable-width, softly feathered source ridge into *layer*."""
    samples = auto_profile_pixel_points(stroke, width, height)
    if len(samples) < 2:
        return False
    # Feather remains a user-visible pixel value.  Its ratio to the old hard
    # width gives a stable soft edge while the measured half-width controls
    # the actual support at each position.
    feather_ratio = max(0.0, float(stroke.feather) / max(1.0, float(stroke.width)))
    used = False
    for (first, first_half, _first_confidence, first_valid), (second, second_half, _second_confidence, second_valid) in zip(samples, samples[1:]):
        if not (first_valid and second_valid):
            continue
        start = first - np.asarray((x0, y0), np.float32)
        end = second - np.asarray((x0, y0), np.float32)
        maximum_half = max(float(first_half), float(second_half), 0.5)
        sigma = max(0.45, maximum_half * feather_ratio * 0.80) if stroke.feather > 0 else 0.0
        reach = maximum_half + max(1.0, 3.0 * sigma)
        sx0 = max(0, int(np.floor(min(start[0], end[0]) - reach)))
        sy0 = max(0, int(np.floor(min(start[1], end[1]) - reach)))
        sx1 = min(layer.shape[1], int(np.ceil(max(start[0], end[0]) + reach + 1)))
        sy1 = min(layer.shape[0], int(np.ceil(max(start[1], end[1]) + reach + 1)))
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
        vector = end - start
        length2 = float(vector @ vector)
        fraction = (np.clip(((xx - start[0]) * vector[0] + (yy - start[1]) * vector[1]) / length2, 0.0, 1.0)
                    if length2 > 1e-8 else np.zeros_like(xx, np.float32))
        nearest_x = start[0] + fraction * vector[0]
        nearest_y = start[1] + fraction * vector[1]
        distance = np.hypot(xx - nearest_x, yy - nearest_y)
        radius = float(first_half) + fraction * (float(second_half) - float(first_half))
        if sigma:
            coverage = np.exp(-0.5 * (np.maximum(distance - radius, 0.0) / sigma) ** 2)
        else:
            coverage = np.clip(radius + 0.5 - distance, 0.0, 1.0)
        np.maximum(layer[sy0:sy1, sx0:sx1], coverage, out=layer[sy0:sy1, sx0:sx1])
        used = True
    return used


def build_mask_crop(
    strokes: Iterable[Stroke], width: int, height: int
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    strokes = list(strokes)
    if not strokes:
        return None
    all_points = [(x * (width - 1), y * (height - 1)) for s in strokes for x, y in s.points]
    if not all_points:
        return None
    pads = []
    for item in strokes:
        # A profile may be rejected after rendering for insufficient alpha.
        # Allocate enough room for its complete fixed-width fallback from the
        # beginning, otherwise the fallback would be clipped to the narrow
        # profile rectangle and still make the meteor disappear.
        pads.append(complete_mask_bounds_pad(item, width, height))
    pad = max(pads)
    xs, ys = zip(*all_points)
    x0 = max(0, int(min(xs) - pad))
    y0 = max(0, int(min(ys) - pad))
    x1 = min(width, int(max(xs) + pad + 1))
    y1 = min(height, int(max(ys) + pad + 1))
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for stroke in strokes:
        layer = np.zeros_like(mask)
        pts = np.array(
            [[int(x * (width - 1)) - x0, int(y * (height - 1)) - y0] for x, y in stroke.points],
            dtype=np.int32,
        )
        shape = valid_brush_shape(stroke.brush_shape)
        profile_drawn = _render_auto_profile_mask(layer, stroke, width, height, x0, y0)
        if profile_drawn:
            # The density test above prevents obviously sparse profiles. Check
            # the actual rendered alpha as well: transformed/profiled data can
            # still produce a narrow dot or sliver. Compare with the original
            # complete automatic corridor and fall back if the refinement
            # covers under 9%. This is deliberately evaluated before the
            # normal legacy branch below, so preview, local ROI and 16-bit
            # export all make the same safe choice.
            legacy = build_mask_crop(
                [replace(stroke, points=stroke.points.copy(), auto_profile=None)], width, height
            )
            profile_area = int(np.count_nonzero(layer > 0.01))
            legacy_area = (
                int(np.count_nonzero(legacy[0] > 0.01)) if legacy is not None else 0
            )
            if legacy_area and profile_area < max(8, int(np.ceil(legacy_area * 0.09))):
                layer.fill(0.0)
                profile_drawn = False
        if profile_drawn:
            pass
        elif shape is not None:
            inverse_shape = np.linalg.inv(np.asarray(shape, np.float64).reshape(2, 2))
            float_points = np.asarray([
                (x * (width - 1) - x0, y * (height - 1) - y0)
                for x, y in stroke.points
            ], np.float64)
            radius = max(0.5, stroke.width * 0.5)
            sigma = max(0.5, stroke.feather / 2.5) if stroke.feather else 0.0
            reach = (radius + max(1.0, 3 * sigma)) * brush_shape_extent(stroke) + 2
            segments = zip(float_points, float_points[1:]) if len(float_points) > 1 else (
                (float_points[0], float_points[0]),
            )
            for start, end in segments:
                sx0 = max(0, int(np.floor(min(start[0], end[0]) - reach)))
                sy0 = max(0, int(np.floor(min(start[1], end[1]) - reach)))
                sx1 = min(layer.shape[1], int(np.ceil(max(start[0], end[0]) + reach + 1)))
                sy1 = min(layer.shape[0], int(np.ceil(max(start[1], end[1]) + reach + 1)))
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                yy, xx = np.mgrid[sy0:sy1, sx0:sx1]
                dx, dy = xx - start[0], yy - start[1]
                mx = inverse_shape[0, 0] * dx + inverse_shape[0, 1] * dy
                my = inverse_shape[1, 0] * dx + inverse_shape[1, 1] * dy
                vector = inverse_shape @ (end - start)
                length2 = float(vector @ vector)
                amount = (np.clip((mx * vector[0] + my * vector[1]) / length2, 0, 1)
                          if length2 > 1e-12 else 0.0)
                distance = np.hypot(mx - amount * vector[0], my - amount * vector[1])
                if sigma:
                    coverage = np.exp(-0.5 * (np.maximum(distance - radius, 0) / sigma) ** 2)
                else:
                    coverage = np.clip(radius + 0.5 - distance, 0, 1)
                np.maximum(layer[sy0:sy1, sx0:sx1], coverage, out=layer[sy0:sy1, sx0:sx1])
        elif len(pts) == 1:
            cv2.circle(layer, tuple(pts[0]), max(1, stroke.width // 2), 1.0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(layer, [pts], False, 1.0, max(1, stroke.width), cv2.LINE_AA)
        if stroke.feather > 0 and shape is None and not profile_drawn:
            sigma = max(0.5, stroke.feather / 2.5)
            layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=sigma, sigmaY=sigma)
        layer = np.clip(layer, 0.0, 1.0)
        if stroke.erase:
            mask *= 1.0 - layer
        else:
            mask = np.maximum(mask, layer)
    return np.clip(mask, 0.0, 1.0), (x0, y0, x1, y1)


def detection_preview(array: np.ndarray, max_dimension: int = 1600) -> tuple[np.ndarray, float]:
    rgb16 = to_uint16(array)
    height, width = rgb16.shape[:2]
    scale = min(1.0, max_dimension / max(width, height))
    if scale < 1.0:
        rgb16 = cv2.resize(rgb16, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return np.right_shift(rgb16, 8).astype(np.uint8), scale


def expand_trail_segment(
    start: tuple[int, int], end: tuple[int, int], width: int, height: int,
    extension_ratio: float = 0.38
) -> tuple[tuple[int, int], tuple[int, int], float]:
    """Expand an automatically detected core line to include its head and faint tail."""
    vector = np.array((end[0] - start[0], end[1] - start[1]), dtype=np.float32)
    length = float(np.hypot(vector[0], vector[1]))
    if length < 1.0:
        return start, end, length
    direction = vector / length
    extra = max(6.0, length * extension_ratio)
    first = np.array(start, dtype=np.float32) - direction * extra
    second = np.array(end, dtype=np.float32) + direction * extra
    first[0], first[1] = np.clip(first[0], 0, width - 1), np.clip(first[1], 0, height - 1)
    second[0], second[1] = np.clip(second[0], 0, width - 1), np.clip(second[1], 0, height - 1)
    first_point = tuple(int(v) for v in np.rint(first))
    second_point = tuple(int(v) for v in np.rint(second))
    return first_point, second_point, length


def estimate_trail_mask_geometry(
    source_preview: np.ndarray, base_preview: np.ndarray,
    start: tuple[int, int], end: tuple[int, int], source_scale: float,
) -> tuple[int, int]:
    """Measure a trail's transverse signal and return full-resolution width/feather.

    Detection lines describe direction and length, not physical thickness.  Sample
    many cross-sections of the positive source/base residual so a long, thin
    meteor stays thin while a genuinely broad head or tail receives more room.
    """
    source = source_preview.astype(np.float32)
    base = base_preview.astype(np.float32)
    if source.shape != base.shape or source.ndim != 3:
        raise ValueError("流星宽度分析要求原图与底图尺寸一致")
    source_luma = source[..., 0] * 0.0722 + source[..., 1] * 0.7152 + source[..., 2] * 0.2126
    base_luma = base[..., 0] * 0.0722 + base[..., 1] * 0.7152 + base[..., 2] * 0.2126
    residual = source_luma - base_luma
    vector = np.asarray((end[0] - start[0], end[1] - start[1]), dtype=np.float32)
    length = float(np.hypot(*vector))
    scale = max(0.001, float(source_scale))
    if length < 2.0:
        return max(8, int(round(4.5 / scale))), max(2, int(round(1.2 / scale)))

    direction = vector / length
    normal = np.asarray((-direction[1], direction[0]), dtype=np.float32)
    half_span = int(np.clip(round(length * 0.10), 12, 42))
    along_count = int(np.clip(round(length / 3.0), 18, 72))
    along = np.linspace(0.08, 0.92, along_count, dtype=np.float32)
    centers = np.asarray(start, dtype=np.float32)[None, :] + along[:, None] * vector[None, :]
    offsets = np.arange(-half_span, half_span + 1, dtype=np.float32)
    sample_points = centers[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    map_x = sample_points[..., 0].astype(np.float32)
    map_y = sample_points[..., 1].astype(np.float32)
    sampled = cv2.remap(
        residual, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=-1000.0,
    )
    valid = sampled > -999.0
    outer = np.abs(offsets) >= half_span * 0.66
    outer_values = sampled[:, outer]
    outer_valid = valid[:, outer]
    finite_outer = outer_values[outer_valid]
    if finite_outer.size < 20:
        # A detector bounding box is not a segmentation mask.  With no
        # trustworthy transverse profile, choose a modest corridor instead of
        # converting a long candidate into a broad painted band.
        fallback_width = float(np.clip(length * 0.018, 4.5, 9.0))
        return (
            int(np.clip(round(fallback_width / scale), 8, 96)),
            int(np.clip(round(max(1.1, fallback_width * 0.20) / scale), 2, 36)),
        )

    background = float(np.median(finite_outer))
    noise = max(0.35, 1.4826 * float(np.median(np.abs(finite_outer - background))))
    normalized = sampled - background
    normalized[~valid] = 0.0
    profile = np.percentile(normalized, 72.0, axis=0).astype(np.float32)
    profile = cv2.GaussianBlur(profile[None, :], (0, 0), sigmaX=1.15)[0]
    central = np.abs(offsets) <= half_span * 0.72
    central_indices = np.flatnonzero(central)
    peak_index = int(central_indices[np.argmax(profile[central])])
    peak = max(0.0, float(profile[peak_index]))
    support_threshold = max(noise * 2.6, peak * 0.075, 0.8)
    support = np.isfinite(profile) & (profile >= support_threshold)
    support = cv2.morphologyEx(
        support.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 3), np.uint8)
    )[0] > 0
    half_threshold = max(noise * 2.2, peak * 0.50, 0.8)
    half = np.isfinite(profile) & (profile >= half_threshold)

    def contiguous_width(values: np.ndarray) -> float:
        if not values[peak_index]:
            return 0.0
        left = right = peak_index
        while left > 0 and values[left - 1]:
            left -= 1
        while right + 1 < values.size and values[right + 1]:
            right += 1
        return float(right - left + 1)

    support_width = contiguous_width(support)
    fwhm = contiguous_width(half)
    if peak < noise * 2.2 or fwhm <= 0.0:
        # No broad default based on line length: keep an uncertain candidate
        # narrow and let the candidate score / user brush decide its extent.
        fwhm = float(np.clip(length * 0.010, 3.5, 6.0))
        support_width = max(support_width, fwhm)

    # The hard brush follows the measured FWHM.  Its small allowance covers
    # registration error, while feather covers the smooth transverse falloff.
    # Longitudinal weak-tail preservation is handled by expanded endpoints,
    # not by inflating this cross-section.
    preview_width = max(fwhm * 1.25, 3.5)
    if support_width > 0.0:
        preview_width = min(preview_width, max(fwhm * 1.65, min(support_width, fwhm * 1.90)))
    preview_width = float(np.clip(preview_width, 3.5, 22.0))
    preview_feather = float(np.clip(max(1.0, fwhm * 0.20), 1.0, 4.5))
    return (
        int(np.clip(round(preview_width / scale), 8, 112)),
        int(np.clip(round(preview_feather / scale), 2, 42)),
    )


def refine_auto_trail_support(
    source_preview: np.ndarray, base_preview: np.ndarray,
    start: tuple[int, int], end: tuple[int, int], source_scale: float,
) -> tuple[list[tuple[float, float, float, float, bool]], int, int]:
    """Trace an automatic candidate's actual bright ridge, section by section.

    The detector only returns a line.  This bounded ROI sampler follows the
    local cross-section peak and records where a continuous ridge really
    exists, instead of painting one fixed-width corridor through unsupported
    endpoints or isolated stars.  It never reads a full-size extra image.
    """
    source = source_preview
    base = base_preview
    if source.shape != base.shape or source.ndim != 3:
        return [], 8, 2
    vector = np.asarray((end[0] - start[0], end[1] - start[1]), np.float32)
    length = float(np.hypot(*vector))
    fallback_width = int(np.clip(round(np.clip(length * .018, 4.5, 9.0) / max(.001, source_scale)), 8, 96))
    fallback_feather = int(np.clip(round(max(1.1, length * .0036) / max(.001, source_scale)), 2, 36))
    if length < 5.0:
        return [], fallback_width, fallback_feather
    direction = vector / length
    normal = np.asarray((-direction[1], direction[0]), np.float32)
    # Limit every section to a small, local corridor.  96 sections x 49
    # offsets is tiny compared with a full-resolution image and remains fast
    # on the 7k source frames.
    count = int(np.clip(round(length / 5.0), 28, 96))
    half_span = int(np.clip(round(max(11.0, min(30.0, length * .055))), 11, 30))
    fractions = np.linspace(0.0, 1.0, count, dtype=np.float32)
    centers = np.asarray(start, np.float32)[None, :] + fractions[:, None] * vector[None, :]
    offsets = np.arange(-half_span, half_span + 1, dtype=np.float32)
    samples = centers[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    map_x, map_y = samples[..., 0], samples[..., 1]
    # Only sample the thin analysis corridor.  Computing a float luma image
    # for an 8k source here used to create another hundreds-of-MB full frame.
    # This stays bounded even for full-resolution remeasurement.
    values = np.zeros(map_x.shape, np.float32)
    for channel, weight in enumerate((.0722, .7152, .2126)):
        values += weight * (
            cv2.remap(source[..., channel], map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
            - cv2.remap(base[..., channel], map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        )
    in_frame = np.all((samples[..., 0] >= 0, samples[..., 0] < source.shape[1],
                       samples[..., 1] >= 0, samples[..., 1] < source.shape[0]), axis=0)
    edge = np.abs(offsets) >= max(5, int(round(half_span * .64)))
    profile: list[tuple[float, float, float, float, bool]] = []
    raw_valid = np.zeros(count, bool)
    widths: list[float] = []
    for index in range(count):
        row = values[index]
        row_valid = in_frame[index]
        outer = row[edge & row_valid]
        if outer.size < 6:
            profile.append((float(fractions[index]), 0.0, 0.0, 0.0, False))
            continue
        baseline = float(np.median(outer))
        noise = max(.40, 1.4826 * float(np.median(np.abs(outer - baseline))))
        signal = row - baseline
        central = np.abs(offsets) <= half_span * .72
        candidates = np.flatnonzero(central & row_valid)
        if candidates.size == 0:
            profile.append((float(fractions[index]), 0.0, 0.0, 0.0, False))
            continue
        # Prefer a nearby ridge; a bright star far off the detector's axis is
        # not permission to move the entire meteor mask toward that star.
        near = candidates[np.abs(offsets[candidates]) <= min(8.0, half_span * .45)]
        search = near if near.size else candidates
        peak_index = int(search[np.argmax(signal[search])])
        peak = max(0.0, float(signal[peak_index]))
        threshold = max(noise * 2.35, peak * .16, .90)
        valid = peak >= max(noise * 2.65, 1.2)
        left = right = peak_index
        while left > 0 and row_valid[left - 1] and signal[left - 1] >= threshold:
            left -= 1
        while right + 1 < signal.size and row_valid[right + 1] and signal[right + 1] >= threshold:
            right += 1
        half_width = max(.65, (right - left + 1) * .50)
        # Reject an isolated one-pixel/star flash.  It will also be removed by
        # the continuity pass below, but rejecting it now keeps its width out
        # of the robust median.
        if right == left and peak < noise * 4.0:
            valid = False
        confidence = float(np.clip((peak / max(noise, .4) - 2.0) / 7.0, 0.0, 1.0))
        cross = float(offsets[peak_index])
        raw_valid[index] = valid
        if valid:
            widths.append(half_width)
        profile.append((float(fractions[index]), cross, half_width, confidence, bool(valid)))

    # Preserve the longest continuous trail, allow one weak missing section
    # inside it, and drop unsupported endpoint extensions / isolated stars.
    bridged = raw_valid.copy()
    for index in range(1, count - 1):
        if not bridged[index] and raw_valid[index - 1] and raw_valid[index + 1]:
            bridged[index] = True
    best_start = best_end = 0
    run_start = None
    for index, valid in enumerate(bridged):
        if valid and run_start is None:
            run_start = index
        if run_start is not None and (not valid or index == count - 1):
            run_end = index if valid and index == count - 1 else index - 1
            if run_end - run_start > best_end - best_start:
                best_start, best_end = run_start, run_end
            run_start = None
    minimum_run = max(4, int(round(count * .09)))
    if best_end - best_start + 1 < minimum_run:
        return [], fallback_width, fallback_feather
    unit = max(1.0, min(source.shape[0], source.shape[1]))
    cleaned: list[tuple[float, float, float, float, bool]] = []
    kept_widths = []
    for index, item in enumerate(profile):
        valid = best_start <= index <= best_end and bridged[index]
        along, cross, half, confidence, _old_valid = item
        if valid and not raw_valid[index]:
            # Interpolated single weak section, keeping the two real ridge
            # centres joined without manufacturing a wide bridge.
            before, after = profile[index - 1], profile[index + 1]
            cross = (before[1] + after[1]) * .5
            half = max(.65, (before[2] + after[2]) * .5)
            confidence = min(before[3], after[3]) * .65
        if valid:
            kept_widths.append(half)
        cleaned.append((along, cross / unit, half / unit, confidence, bool(valid)))
    median_half = float(np.median(kept_widths)) if kept_widths else max(1.75, fallback_width * source_scale * .5)
    measured_width = int(np.clip(round(max(3.0, median_half * 2.25) / max(.001, source_scale)), 8, 112))
    measured_feather = int(np.clip(round(max(1.0, median_half * .45) / max(.001, source_scale)), 2, 42))
    return cleaned, measured_width, measured_feather


def load_meteor_ranker() -> dict | None:
    paths = [user_model_file_path(), bundled_resource_path("meteor_ranker.json")]
    for path in paths:
        if path.is_file():
            try:
                model = json.loads(path.read_text(encoding="utf-8"))
                if (model.get("format") == "meteor-gradient-boosting-v1"
                        and model.get("feature_names") == ML_FEATURE_NAMES):
                    model["_personalized"] = path == user_model_file_path()
                    return model
            except (OSError, ValueError, TypeError):
                pass
    return None


def meteor_model_status(model: dict | None) -> str:
    from pretrained_detection import configured, sky_configured
    if configured():
        return "候选模型：MetDetPy · " + ("天空分割：SkySeg" if sky_configured() else "天空范围：不限定")
    if not model:
        return "本地模型：未找到，使用旧评分"
    metrics = model.get("metrics", {})
    samples = metrics.get("samples")
    learned_at = str(metrics.get("learned_at", ""))[:10]
    kind = "个性化" if model.get("_personalized") else "内置"
    details = [f"{samples}样本" if samples is not None else ""]
    if learned_at:
        details.append(learned_at)
    suffix = " · ".join(value for value in details if value)
    return f"本地模型：{kind}" + (f" · {suffix}" if suffix else "")


def normalize_lsd_lines(lines: np.ndarray | None) -> np.ndarray:
    """Normalize OpenCV LSD output across versions to an (N, 4) array."""
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    values = np.asarray(lines, dtype=np.float32)
    if values.size == 0 or values.size % 4:
        return np.empty((0, 4), dtype=np.float32)
    return values.reshape(-1, 4)


def point_in_padded_bbox(
    x: float, y: float, bbox: tuple[float, float, float, float] | None, padding: float = 0.0
) -> bool:
    if bbox is None:
        return False
    x0, y0, x1, y1 = bbox
    return x0 - padding <= x <= x1 + padding and y0 - padding <= y <= y1 + padding


def content_distance_map(image: np.ndarray) -> np.ndarray:
    """Distance to black projection padding in an aligned source image."""
    signal = np.max(image.astype(np.float32), axis=2)
    valid = (signal > 1.0).astype(np.uint8)
    valid = cv2.morphologyEx(valid, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.distanceTransform(valid, cv2.DIST_L2, 5)


def line_inside_valid_content(
    distance: np.ndarray, start: tuple[int, int], end: tuple[int, int]
) -> bool:
    """Reject lines running on PTGui's black projection/panorama boundary."""
    height, width = distance.shape
    length = max(1.0, float(np.hypot(end[0] - start[0], end[1] - start[1])))
    samples = max(30, int(length))
    xs = np.linspace(start[0], end[0], samples).clip(0, width - 1).astype(int)
    ys = np.linspace(start[1], end[1], samples).clip(0, height - 1).astype(int)
    # A generous inset is intentional: LSD often finds a second line tens of
    # pixels inside a resampled PTGui boundary, not just the zero-valued edge.
    safe_margin = max(8.0, min(height, width) * 0.035)
    return float(np.mean(distance[ys, xs] >= safe_margin)) >= 0.90


def merge_collinear_candidates(candidates: list[tuple]) -> list[tuple]:
    """Join LSD fragments that describe one continuous physical trail.

    A meteor with a weak middle or a saturated core is commonly returned as
    several collinear pieces.  Comparing only segment centres leaves those
    pieces as separate clickable candidates.  This merges their projected
    intervals while retaining parallel but spatially separate trails.
    """
    merged: list[tuple] = []
    for item in sorted(candidates, reverse=True, key=lambda value: value[0]):
        score, length, angle, midpoint, start, end = item
        joined = False
        for index, kept in enumerate(merged):
            kept_score, kept_length, kept_angle, _kept_midpoint, kept_start, kept_end = kept
            delta = angle - kept_angle
            angle_delta = abs(np.arctan2(np.sin(2 * delta), np.cos(2 * delta))) / 2
            if angle_delta > np.deg2rad(7.0):
                continue
            direction = np.asarray([np.cos(kept_angle), np.sin(kept_angle)], np.float32)
            normal = np.asarray([-direction[1], direction[0]], np.float32)
            first = np.asarray([kept_start, kept_end], np.float32)
            second = np.asarray([start, end], np.float32)
            first_normal = float(np.mean(first @ normal))
            second_normal = float(np.mean(second @ normal))
            perpendicular = abs(first_normal - second_normal)
            maximum_width = max(9.0, min(18.0, min(kept_length, length) * 0.10))
            if perpendicular > maximum_width:
                continue
            first_interval = np.sort(first @ direction)
            second_interval = np.sort(second @ direction)
            axial_gap = max(
                0.0,
                float(max(first_interval[0], second_interval[0]) - min(first_interval[1], second_interval[1])),
            )
            # Faint tails often disappear for a distance comparable to the
            # detected bright fragments themselves.  The former 0.55 ratio
            # left DSC08083 as three separate candidates (roughly 25--39 px
            # fragments with 27--32 px gaps).  Perpendicular and angle gates
            # above still keep nearby parallel trails independent.
            maximum_gap = max(20.0, min(80.0, min(kept_length, length) * 1.40))
            if axial_gap > maximum_gap:
                continue
            points = np.concatenate((first, second), axis=0)
            projections = points @ direction
            center_normal = float(np.median(points @ normal))
            new_start = direction * float(np.min(projections)) + normal * center_normal
            new_end = direction * float(np.max(projections)) + normal * center_normal
            new_start_tuple = tuple(int(round(value)) for value in new_start)
            new_end_tuple = tuple(int(round(value)) for value in new_end)
            new_length = float(np.linalg.norm(new_end - new_start))
            new_midpoint = (
                (new_start_tuple[0] + new_end_tuple[0]) * 0.5,
                (new_start_tuple[1] + new_end_tuple[1]) * 0.5,
            )
            merged[index] = (
                max(score, kept_score), new_length, kept_angle, new_midpoint,
                new_start_tuple, new_end_tuple,
            )
            joined = True
            break
        if not joined:
            merged.append(item)

    # A fragment can bridge two groups, so repeat until the result is stable.
    if len(merged) < len(candidates) and len(merged) > 1:
        second_pass = merge_collinear_candidates(merged)
        if len(second_pass) < len(merged):
            return second_pass
    return sorted(merged, reverse=True, key=lambda value: value[0])


def detect_trails(
    source: np.ndarray, base: np.ndarray, ranked: bool = False,
    valid_region: np.ndarray | None = None, *, prefer_directml: bool = False,
):
    # A composite base may have a different horizon/projection from this
    # material. Screening may supply an explicit detection region.
    if valid_region is None:
        from pretrained_detection import detection_sky_mask
        valid_region = detection_sky_mask(source)
        if valid_region is None:
            from valid_pixels import valid_pixel_mask
            valid_region = valid_pixel_mask(source)
    from pretrained_detection import detect_pretrained
    pretrained = (detect_pretrained(source, valid_region, prefer_directml=True)
                  if prefer_directml else detect_pretrained(source, valid_region))
    if pretrained is not None:
        if ranked:
            return pretrained, 0
        return [(start, end) for start, end, score in pretrained if score >= 55], 0
    src = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY).astype(np.float32)
    dst = cv2.cvtColor(base, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s2, s98 = np.percentile(src, (2, 98))
    b2, b98 = np.percentile(dst, (2, 98))
    gain = float((b98 - b2) / max(5.0, s98 - s2))
    mapped = (src - s2) * gain + b2
    difference = mapped - dst
    sigma = max(12.0, min(src.shape) / 45.0)
    residual = difference - cv2.GaussianBlur(difference, (0, 0), sigmaX=sigma, sigmaY=sigma)
    # A meteor adds light. Negative registration/cloud/terrain residuals are
    # useful model features, but must not propose luminous tracks themselves.
    magnitude = np.maximum(residual, 0.0)
    height, width = magnitude.shape
    region = None
    if valid_region is not None:
        if valid_region.shape != magnitude.shape:
            region = cv2.resize(
                valid_region.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST,
            ) > 0
        else:
            region = valid_region > 0
        region = cv2.morphologyEx(
            region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8),
        ) > 0
    content_distance = content_distance_map(source)
    detected_parts = []
    percentile_pairs = ((97.0, 99.90), (93.0, 99.65), (88.0, 99.30), (80.0, 99.00))
    # One partition pass is substantially cheaper than rescanning the complete
    # image for each detector band. Values and detection behavior are unchanged.
    sky_values = magnitude[region]
    if not sky_values.size:
        return [], 0
    percentile_values = np.percentile(sky_values, [value for pair in percentile_pairs for value in pair])
    with _LSD_DETECT_LIMIT:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV)
        for band_index, _pair in enumerate(percentile_pairs):
            low, high = percentile_values[band_index * 2:band_index * 2 + 2]
            enhanced = np.clip(
                (magnitude - low) * 255.0 / max(1.0, high - low), 0, 255,
            ).astype(np.uint8)
            enhanced[~region] = 0
            lines = normalize_lsd_lines(detector.detect(enhanced)[0])
            if len(lines):
                detected_parts.append(lines)
    if not detected_parts:
        return [], 0
    detected = np.concatenate(detected_parts, axis=0)

    # At a 1400px RAW screening proxy, short/faint meteors can be only 14–20px
    # long. The later temporal profile and AI score are safer rejection gates
    # than discarding them here solely by length.
    min_length = max(12.0, max(height, width) * 0.010)
    base_u8 = np.clip(dst, 0, 255).astype(np.uint8)
    structural_edges = cv2.Canny(base_u8, 35, 90)
    structural_edges = cv2.dilate(structural_edges, np.ones((5, 5), np.uint8)) > 0
    bright_limit = float(np.percentile(dst, 97))
    raw_candidates = []
    for raw in detected:
        x1, y1, x2, y2 = (float(v) for v in raw)
        length = float(np.hypot(x2 - x1, y2 - y1))
        if length < min_length:
            continue
        start, end = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        if not line_inside_valid_content(content_distance, start, end):
            continue
        samples = max(30, int(length))
        xs = np.linspace(start[0], end[0], samples).clip(0, width - 1).astype(int)
        ys = np.linspace(start[1], end[1], samples).clip(0, height - 1).astype(int)
        sky_fraction = float(np.mean(region[ys, xs]))
        middle = slice(samples // 4, max(samples // 4 + 1, samples * 3 // 4))
        if sky_fraction < 0.78 or float(np.mean(region[ys[middle], xs[middle]])) < 0.90:
            continue
        edge_fraction = float(np.mean(structural_edges[ys, xs]))
        bright_fraction = float(np.mean(dst[ys, xs] > bright_limit))
        if edge_fraction > 0.92 or bright_fraction > 0.24:
            continue
        dx, dy = end[0] - start[0], end[1] - start[1]
        angle = float(np.arctan2(dy, dx))
        horizontal = abs(np.sin(angle)) < 0.20
        vertical = abs(np.cos(angle)) < 0.20
        midpoint = ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5)
        # JPEG borders and broad tone edits often leave short horizontal residuals.
        if horizontal and (midpoint[0] < width * 0.09 or midpoint[1] < height * 0.055):
            continue
        if vertical and (midpoint[0] < width * 0.015 or midpoint[0] > width * 0.985):
            continue
        # LSD reports the boundary of a line, which can sit outside its faint
        # luminous core. Use the same five-pixel cross-track support as the
        # later temporal profile so weak tail fragments are not discarded.
        support = []
        normal_x, normal_y = -dy / max(1.0, length), dx / max(1.0, length)
        for offset in (-2, -1, 0, 1, 2):
            support_x = np.clip(np.rint(xs + offset * normal_x), 0, width - 1).astype(int)
            support_y = np.clip(np.rint(ys + offset * normal_y), 0, height - 1).astype(int)
            support.append(magnitude[support_y, support_x])
        line_strength = float(np.percentile(np.max(support, axis=0), 60))
        # Truly unsupported geometry must not reach relative zero/zero ranking.
        if not np.isfinite(line_strength) or line_strength <= 0.0:
            continue
        altitude_weight = 1.0 - 0.35 * (midpoint[1] / max(1, height)) ** 2
        score = line_strength * (length ** 2.20) * altitude_weight
        raw_candidates.append((score, length, angle, midpoint, start, end))

    if not raw_candidates:
        return [], 0
    raw_candidates.sort(reverse=True, key=lambda item: item[0])

    # Merge duplicate LSD edges and separated weak/core/tail fragments into one
    # candidate before classification and user interaction.
    candidates = merge_collinear_candidates(raw_candidates)

    meteors = []
    ranked_meteors = []
    planes = 0
    best_score = candidates[0][0]
    global_profile_threshold = float(np.percentile(sky_values, 99.65))
    if os.environ.get("METEOR_DEBUG"):
        print("candidates", [(round(c[0], 1), round(c[1], 1), c[4], c[5]) for c in candidates[:10]])
    for score, length, angle, midpoint, start, end in candidates[:60 if ranked else 20]:
        direction = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-direction[1], direction[0]])
        center = np.array(midpoint)
        span = int(np.hypot(width, height))
        ts = np.arange(-span, span + 1, dtype=np.float32)
        points = center[None, :] + ts[:, None] * direction[None, :]
        inside = ((points[:, 0] >= 0) & (points[:, 0] < width) &
                  (points[:, 1] >= 0) & (points[:, 1] < height))
        points = points[inside]
        profile_parts = []
        for offset in (-2, -1, 0, 1, 2):
            shifted = points + normal[None, :] * offset
            px = shifted[:, 0].clip(0, width - 1).astype(int)
            py = shifted[:, 1].clip(0, height - 1).astype(int)
            profile_parts.append(magnitude[py, px])
        profile = np.max(np.stack(profile_parts), axis=0)
        profile_median = float(np.median(profile))
        profile_threshold = max(
            global_profile_threshold,
            float(profile_median + 6 * np.median(np.abs(profile - profile_median))),
        )
        active = profile > profile_threshold
        active = cv2.morphologyEx(active.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, np.ones((1, 5), np.uint8))[0] > 0
        padded = np.pad(active.astype(np.int8), (1, 1))
        starts = np.flatnonzero(np.diff(padded) == 1)
        ends = np.flatnonzero(np.diff(padded) == -1)
        runs = [(a, b) for a, b in zip(starts, ends) if b - a >= max(9, int(min_length * 0.40))]
        # Three separated core/tail pieces are a known real-meteor pattern.
        # Require at least four pulses before single-frame aircraft rejection;
        # ambiguous shorter sequences are resolved by temporal motion.
        if len(runs) >= 4:
            gaps = np.diff([(a + b) * 0.5 for a, b in runs])
            regular = len(gaps) >= 2 and float(np.std(gaps) / max(1.0, np.mean(gaps))) < 0.55
            coverage = sum(b - a for a, b in runs) / max(1, runs[-1][1] - runs[0][0])
            if regular or coverage < 0.58:
                if os.environ.get("METEOR_DEBUG"):
                    print("plane", start, end, "runs", runs, "coverage", round(coverage, 3), "regular", regular)
                planes += 1
                continue
        if ranked:
            ranked_meteors.append((start, end, score))
            continue
        # One strong trail is guaranteed by the selected TIFF folder. A second is
        # accepted only when it is independently strong, preventing mass false positives.
        if meteors and score < best_score * 0.58:
            continue
        if len(meteors) >= 2:
            break
        meteors.append((start, end))
    if ranked:
        if not ranked_meteors:
            return [], planes
        strongest = max(item[2] for item in ranked_meteors)
        if not np.isfinite(strongest) or strongest <= 0.0:
            return [], planes
        scored = [
            (start, end, int(np.clip(round(100.0 * (score / strongest) ** 0.35), 1, 100)))
            for start, end, score in ranked_meteors
        ]
        return scored, planes
    return meteors, planes


def locally_match(source: np.ndarray, base: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    hard = (alpha > 0.04).astype(np.uint8)
    radius = max(9, int(max(source.shape[:2]) * 0.025))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius | 1, radius | 1))
    ring = (cv2.dilate(hard, kernel) > 0) & (alpha < 0.01)
    if int(ring.sum()) < 300:
        ring = alpha < 0.01
    src = source.astype(np.float32, copy=False)
    corrected = src.copy()
    dst = base.astype(np.float32, copy=False)
    for channel in range(3):
        s = src[..., channel][ring]
        b = dst[..., channel][ring]
        if s.size < 50:
            continue
        sm, bm = float(np.median(s)), float(np.median(b))
        s10, s90 = np.percentile(s, (10, 90))
        b10, b90 = np.percentile(b, (10, 90))
        gain = float((b90 - b10) / max(128.0, s90 - s10))
        gain = float(np.clip(gain, 0.65, 1.55))
        corrected[..., channel] = (src[..., channel] - sm) * gain + bm
    # Exposure matching is estimated from the surrounding sky. If it darkens the
    # patch, restore that lost brightness only where a positive residual against
    # the clean base identifies the meteor core or tail. The matched sky remains
    # unchanged while the meteor keeps most of its original intensity and color.
    src_luminance = src[..., 0] * 0.2126 + src[..., 1] * 0.7152 + src[..., 2] * 0.0722
    corrected_luminance = (
        corrected[..., 0] * 0.2126 + corrected[..., 1] * 0.7152 + corrected[..., 2] * 0.0722
    )
    base_luminance = dst[..., 0] * 0.2126 + dst[..., 1] * 0.7152 + dst[..., 2] * 0.0722
    loss = src_luminance - corrected_luminance
    active = alpha > 0.025
    signal = corrected_luminance - base_luminance
    positive = signal[active & (signal > 0)]
    if positive.size >= 5 and np.any(loss[active] > 0):
        low, high = (float(value) for value in np.percentile(positive, (12.0, 97.0)))
        if high - low < max(1e-3, high * 0.015):
            highlight_weight = (signal > 0).astype(np.float32)
        else:
            x = np.clip((signal - low) / (high - low), 0.0, 1.0)
            highlight_weight = x * x * (3.0 - 2.0 * x)
            # Square root retains more of a faint, gradually fading meteor tail.
            highlight_weight = np.sqrt(highlight_weight)
        darkened = (loss > 0).astype(np.float32)
        blend = np.clip(highlight_weight * np.sqrt(np.clip(alpha, 0.0, 1.0)) * darkened * 0.90, 0.0, 0.90)
        corrected = corrected * (1.0 - blend[..., None]) + src * blend[..., None]
    return np.clip(corrected, 0, 65535)


def apply_meteor_curve(
    source: np.ndarray, alpha: np.ndarray, shadows: float, highlights: float, clip_max: float
) -> np.ndarray:
    """Apply a smooth, endpoint-preserving S-curve to the pasted meteor patch."""
    image = source.astype(np.float32)
    active = alpha > 0.04
    if int(active.sum()) < 20:
        return image
    luminance = image[..., 0] * 0.2126 + image[..., 1] * 0.7152 + image[..., 2] * 0.0722
    values = luminance[active]
    low, high = (float(v) for v in np.percentile(values, (2.0, 99.8)))
    if high - low < max(2.0, clip_max / 4096.0):
        return image
    x = np.clip((luminance - low) / (high - low), 0.0, 1.0)
    shadow_strength = np.clip(float(shadows) / 100.0, 0.0, 1.0)
    highlight_strength = np.clip(float(highlights) / 100.0, 0.0, 1.0)
    curved = x.copy()
    curved -= shadow_strength * 0.8 * x * (1.0 - x) ** 2
    curved += highlight_strength * 0.8 * x ** 2 * (1.0 - x)
    curved = np.clip(curved, 0.0, 1.0)
    target = low + curved * (high - low)
    within = (luminance >= low) & (luminance <= high)
    ratio = np.ones_like(luminance, dtype=np.float32)
    ratio[within] = target[within] / np.maximum(1.0, luminance[within])
    ratio = np.clip(ratio, 0.35, 2.5)
    return np.clip(image * ratio[..., None], 0, clip_max)


def transformed_stroke_points(stroke: Stroke, width: int, height: int) -> list[tuple[float, float]]:
    points = np.asarray([(x * (width - 1), y * (height - 1)) for x, y in stroke.points], dtype=np.float32)
    if not len(points):
        return []
    center = points.mean(axis=0)
    if stroke.group_pivot_x is not None and stroke.group_pivot_y is not None:
        center = np.asarray([
            stroke.group_pivot_x * (width - 1), stroke.group_pivot_y * (height - 1),
        ], dtype=np.float64)
    if len(points) > 1:
        direction = points[-1] - points[0]
        theta = float(np.arctan2(direction[1], direction[0]))
    else:
        theta = 0.0
    if stroke.group_axis_angle is not None:
        theta = float(np.deg2rad(stroke.group_axis_angle))
    def rotation(angle: float) -> np.ndarray:
        return np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float32)
    axis = rotation(theta)
    user = rotation(np.deg2rad(stroke.rotation))
    matrix = user @ axis @ np.diag([max(0.05, stroke.length_scale), max(0.05, stroke.width_scale)]) @ axis.T
    moved = (points - center) @ matrix.T + center + np.asarray([stroke.offset_x, stroke.offset_y], np.float32)
    return [(float(x / max(1, width - 1)), float(y / max(1, height - 1))) for x, y in moved]


def stroke_for_image_crop(
    stroke: Stroke, full_width: int, full_height: int,
    x0: int, y0: int, crop_width: int, crop_height: int,
) -> Stroke:
    """Translate normalized geometry into an ROI without changing pixel transforms.

    ``auto_profile`` transverse offsets and half-widths are normalized against
    the *source frame's* shortest edge, not against the path's bounding box.
    A composite ROI is much smaller than that frame.  Merely copying the
    profile therefore made a 3 px measured trail look like a 0.1 px trail
    inside the ROI.  It was then effectively removed by the local signal gate.
    Re-express those two values for the ROI while keeping the saved profile and
    all user geometry untouched.
    """
    converted = replace(stroke, points=[
        (
            (x * max(1, full_width - 1) - x0) / max(1, crop_width - 1),
            (y * max(1, full_height - 1) - y0) / max(1, crop_height - 1),
        )
        for x, y in stroke.points
    ])
    if (
        stroke.auto_profile is not None
        and not stroke.erase
        and not stroke.feather_manual
        and stroke.group_id is None
    ):
        full_unit = float(max(1, min(full_width, full_height)))
        crop_unit = float(max(1, min(crop_width, crop_height)))
        profile_scale = full_unit / crop_unit
        converted_profile = []
        for sample in stroke.auto_profile:
            # Keep malformed legacy entries intact: normalized_auto_profile()
            # will reject them and the renderer safely falls back to the old
            # full-width corridor.
            if isinstance(sample, (list, tuple)) and len(sample) >= 4:
                item = list(sample)
                try:
                    item[1] = float(item[1]) * profile_scale
                    item[2] = float(item[2]) * profile_scale
                except (TypeError, ValueError):
                    pass
                converted_profile.append(tuple(item))
            else:
                converted_profile.append(sample)
        converted.auto_profile = converted_profile
    if stroke.group_pivot_x is not None and stroke.group_pivot_y is not None:
        converted.group_pivot_x = (
            stroke.group_pivot_x * max(1, full_width - 1) - x0
        ) / max(1, crop_width - 1)
        converted.group_pivot_y = (
            stroke.group_pivot_y * max(1, full_height - 1) - y0
        ) / max(1, crop_height - 1)
    return converted


def strokes_for_composite_crop(
    strokes: Iterable[Stroke], width: int, height: int, auto_enabled: bool,
) -> tuple[list[Stroke], tuple[int, int, int, int]] | None:
    """Limit full-resolution compositing to the union of source and destination ROIs."""
    ordered = list(strokes)
    positive = [item for item in ordered if not item.erase and item.points]
    if not positive:
        return None
    boxes: list[tuple[int, int, int, int]] = []
    for item in positive:
        prepared = auto_optimized_stroke(item, auto_enabled)
        destination = stroke_annotation_box(prepared, width, height)
        if destination is not None:
            boxes.append(destination)
        original = replace(prepared, points=prepared.points.copy())
        reset_stroke_geometry(original)
        source_box = stroke_annotation_box(original, width, height)
        if source_box is not None:
            boxes.append(source_box)
    if not boxes:
        return None
    margin = int(np.ceil(max(
        (auto_optimized_stroke(item, auto_enabled).width
         + auto_optimized_stroke(item, auto_enabled).feather * 4)
        * brush_shape_extent(item)
        for item in positive
    ) + 8))
    x0 = max(0, min(box[0] for box in boxes) - margin)
    y0 = max(0, min(box[1] for box in boxes) - margin)
    x1 = min(width, max(box[2] for box in boxes) + margin)
    y1 = min(height, max(box[3] for box in boxes) + margin)
    relevant: list[Stroke] = []
    for item in ordered:
        if not item.points:
            continue
        if item.erase:
            box = stroke_annotation_box(item, width, height)
            if box is None:
                continue
            ex0, ey0, ex1, ey1 = box
            if not (ex0 < x1 and ex1 > x0 and ey0 < y1 and ey1 > y0):
                continue
        relevant.append(stroke_for_image_crop(
            item, width, height, x0, y0, x1 - x0, y1 - y0
        ))
    return relevant, (x0, y0, x1, y1)


def stroke_annotation_box(stroke: Stroke, width: int, height: int) -> tuple[int, int, int, int] | None:
    points = transformed_stroke_points(stroke, width, height)
    if not points:
        return None
    pixels = np.asarray([
        (x * max(1, width - 1), y * max(1, height - 1)) for x, y in points
    ], dtype=np.float32)
    profile_pad = auto_profile_bounds_pad(stroke, width, height)
    if profile_pad is not None:
        # Profiled objects may fall back to their complete corridor after
        # alpha validation, so their annotation/ROI must contain both forms.
        radius = max(
            2.0,
            complete_mask_bounds_pad(stroke, width, height)
            * max(.05, stroke.width_scale, stroke.length_scale),
        )
    else:
        # Preserve the established compact annotation bounds for ordinary
        # brush strokes; they do not have a profile fallback to accommodate.
        radius = max(
            2.0,
            (stroke.width * max(.05, stroke.width_scale, stroke.length_scale)
             + stroke.feather * 2.0)
            * 0.55 * brush_shape_extent(stroke),
        )
    x0 = max(0, int(np.floor(float(pixels[:, 0].min()) - radius)))
    y0 = max(0, int(np.floor(float(pixels[:, 1].min()) - radius)))
    x1 = min(width, int(np.ceil(float(pixels[:, 0].max()) + radius)) + 1)
    y1 = min(height, int(np.ceil(float(pixels[:, 1].max()) + radius)) + 1)
    return (x0, y0, x1, y1) if x1 > x0 and y1 > y0 else None


def meteor_source_annotations(
    source_name: str, strokes: Iterable[Stroke], width: int, height: int,
    original_state: bool = False, active_mask: np.ndarray | None = None,
    active_mask_origin: tuple[int, int] = (0, 0),
) -> list[dict]:
    """Build per-meteor labels and original references for transformed objects."""
    annotations = []
    meteor_index = 0
    ordered = list(strokes)
    completed_groups: set[str] = set()
    for stroke in ordered:
        if stroke.erase or not stroke.points:
            continue
        if stroke.group_id is not None:
            if stroke.group_id in completed_groups:
                continue
            completed_groups.add(stroke.group_id)
            members = [item for item in ordered if not item.erase and item.points
                       and item.group_id == stroke.group_id]
        else:
            members = [stroke]
        meteor_index += 1
        boxes = [box for item in members if (box := stroke_annotation_box(item, width, height)) is not None]
        if not boxes:
            continue
        box = (min(part[0] for part in boxes), min(part[1] for part in boxes),
               max(part[2] for part in boxes), max(part[3] for part in boxes))
        x0, y0, x1, y1 = box
        if active_mask is not None:
            origin_x, origin_y = active_mask_origin
            mx0 = max(0, x0 - origin_x)
            my0 = max(0, y0 - origin_y)
            mx1 = min(active_mask.shape[1], x1 - origin_x)
            my1 = min(active_mask.shape[0], y1 - origin_y)
            if mx1 <= mx0 or my1 <= my0 or not np.any(
                active_mask[my0:my1, mx0:mx1] > 0.001
            ):
                continue
        transformed = any(stroke_is_transformed(item) for item in members)
        original_box = None
        if transformed:
            original_boxes = []
            for item in members:
                original = replace(item, points=item.points.copy())
                reset_stroke_geometry(original)
                original_part = stroke_annotation_box(original, width, height)
                if original_part is not None:
                    original_boxes.append(original_part)
            if original_boxes:
                original_box = (
                    min(part[0] for part in original_boxes), min(part[1] for part in original_boxes),
                    max(part[2] for part in original_boxes), max(part[3] for part in original_boxes),
                )
        annotations.append({
            "source": source_name,
            "boxes": [box],
            "original_boxes": [original_box] if original_box is not None else [],
            "original_state": original_state or normalized_source_mode(stroke) == "original",
            "source_mode": normalized_source_mode(stroke),
            "transformed": transformed,
            "meteor_index": meteor_index,
            "transform": {
                "offset_x": float(stroke.offset_x), "offset_y": float(stroke.offset_y),
                "rotation": float(stroke.rotation),
                "length_scale": float(stroke.length_scale),
                "width_scale": float(stroke.width_scale),
            } if transformed else None,
        })
    return annotations


def scale_source_annotations(
    annotations: list[dict], scale_x: float, scale_y: float,
) -> list[dict]:
    """Scale source-label boxes for a progressively downsampled preview."""
    scaled = []
    for annotation in annotations:
        item = dict(annotation)
        for field in ("boxes", "original_boxes"):
            item[field] = [
                (
                    int(round(box[0] * scale_x)), int(round(box[1] * scale_y)),
                    int(round(box[2] * scale_x)), int(round(box[3] * scale_y)),
                )
                for box in annotation.get(field, []) if box is not None
            ]
        scaled.append(item)
    return scaled


def transformed_object_crop(
    source: np.ndarray, stroke: Stroke, fast: bool = False, *, bounds_only: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, tuple[int, int, int, int]] | None:
    height, width = source.shape[:2]
    contraction = 1.0 - float(np.clip(stroke.mask_choke, 0, 80))/100.0 if not stroke.erase else 1.0
    original = replace(
        stroke, points=stroke.points.copy(), width=max(1, round(stroke.width * contraction)),
        feather=round(stroke.feather * contraction),
    )
    if not original.points:
        return None
    if bounds_only:
        # Exactly the same padded source rectangle as build_mask_crop, without
        # allocating/blur-filtering a mask or warping pixels just to query bounds.
        pad = complete_mask_bounds_pad(original, width, height)
        xs, ys = zip(*[(x * (width - 1), y * (height - 1)) for x, y in original.points])
        x0, y0 = max(0, int(min(xs) - pad)), max(0, int(min(ys) - pad))
        x1, y1 = min(width, int(max(xs) + pad + 1)), min(height, int(max(ys) + pad + 1))
    else:
        built = build_mask_crop([original], width, height)
        if built is None:
            return None
        alpha, (x0, y0, x1, y1) = built
        patch = source[y0:y1, x0:x1]
        if stroke.star_removal > 0 and not stroke.erase:
            local_points = [(x*(width-1)-x0, y*(height-1)-y0) for x,y in stroke.points]
            patch = remove_mask_stars(patch, alpha, local_points, original.width, stroke.star_removal)
    # Keep affine geometry in double precision so translating an ROI origin
    # cannot change the resampling phase during local edits or undo/redo.
    points = np.asarray([(x * (width - 1), y * (height - 1)) for x, y in stroke.points], dtype=np.float64)
    center = points.mean(axis=0)
    if stroke.group_pivot_x is not None and stroke.group_pivot_y is not None:
        center = np.asarray([
            stroke.group_pivot_x * (width - 1), stroke.group_pivot_y * (height - 1),
        ], dtype=np.float64)
    direction = points[-1] - points[0] if len(points) > 1 else np.asarray([1.0, 0.0], np.float64)
    theta = (
        np.deg2rad(stroke.group_axis_angle) if stroke.group_axis_angle is not None
        else float(np.arctan2(direction[1], direction[0]))
    )
    def rot(angle: float) -> np.ndarray:
        return np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float64)
    axis = rot(theta)
    linear = rot(np.deg2rad(stroke.rotation)) @ axis @ np.diag(
        [max(0.05, stroke.length_scale), max(0.05, stroke.width_scale)]
    ) @ axis.T
    destination_center = center + np.asarray([stroke.offset_x, stroke.offset_y], np.float64)
    translation = destination_center - linear @ center
    full_matrix = np.column_stack((linear, translation)).astype(np.float64)
    corners = np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    warped_corners = corners @ linear.T + translation
    dx0 = max(0, int(np.floor(warped_corners[:, 0].min())) - 2)
    dy0 = max(0, int(np.floor(warped_corners[:, 1].min())) - 2)
    dx1 = min(width, int(np.ceil(warped_corners[:, 0].max())) + 2)
    dy1 = min(height, int(np.ceil(warped_corners[:, 1].max())) + 2)
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    if bounds_only:
        return None, None, None, (dx0, dy0, dx1, dy1)
    integer_shift = np.rint(translation).astype(np.int64)
    if (np.allclose(linear, np.eye(2), rtol=0, atol=1e-10)
            and np.all(np.abs(translation - integer_shift) < 1e-8)):
        return _integer_translated_crop(
            patch, alpha, x0, y0, dx0, dy0, (dx1 - dx0, dy1 - dy0),
            int(integer_shift[0]), int(integer_shift[1]), stroke.opacity,
        )
    local = full_matrix.copy()
    local[:, 2] += linear @ np.asarray([x0, y0], np.float64)
    local[:, 2] -= np.asarray([dx0, dy0], np.float64)
    warped_source = cv2.warpAffine(
        patch, local, (dx1 - dx0, dy1 - dy0),
        flags=cv2.INTER_LINEAR if fast else cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped_alpha = cv2.warpAffine(
        alpha, local, (dx1 - dx0, dy1 - dy0), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped_validity = cv2.warpAffine(
        np.ones(alpha.shape, dtype=np.float32), local, (dx1 - dx0, dy1 - dy0),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    warped_alpha = np.clip(warped_alpha * float(np.clip(stroke.opacity, 0.0, 1.0)), 0.0, 1.0)
    return warped_source, warped_alpha, warped_validity, (dx0, dy0, dx1, dy1)


def _integer_translated_crop(
    patch: np.ndarray, alpha: np.ndarray, source_x0: int, source_y0: int,
    dest_x0: int, dest_y0: int, size: tuple[int, int],
    shift_x: int, shift_y: int, opacity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Paste a source ROI at exact integer coordinates without three affine warps."""
    dest_width, dest_height = size
    result = np.zeros((dest_height, dest_width, *patch.shape[2:]), dtype=patch.dtype)
    result_alpha = np.zeros((dest_height, dest_width), np.float32)
    validity = np.zeros_like(result_alpha)
    target_x = source_x0 + shift_x - dest_x0
    target_y = source_y0 + shift_y - dest_y0
    src_x0, src_y0 = max(0, -target_x), max(0, -target_y)
    src_x1 = min(patch.shape[1], dest_width - target_x)
    src_y1 = min(patch.shape[0], dest_height - target_y)
    if src_x1 > src_x0 and src_y1 > src_y0:
        x0, y0 = target_x + src_x0, target_y + src_y0
        x1, y1 = x0 + src_x1 - src_x0, y0 + src_y1 - src_y0
        result[y0:y1, x0:x1] = patch[src_y0:src_y1, src_x0:src_x1]
        result_alpha[y0:y1, x0:x1] = alpha[src_y0:src_y1, src_x0:src_x1]
        validity[y0:y1, x0:x1] = 1.0
    result_alpha *= float(np.clip(opacity, 0, 1))
    return result, result_alpha, validity, (
        dest_x0, dest_y0, dest_x0 + dest_width, dest_y0 + dest_height,
    )


def transformed_group_crop(
    source: np.ndarray, strokes: list[Stroke], indices: list[int],
    *, bounds_only: bool = False, auto_optimize: bool = True, fast: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, tuple[int, int, int, int]] | None:
    """Warp one connected meteor's ordered paint/erase union about one pivot."""
    height, width = source.shape[:2]
    representative = next((strokes[i] for i in indices if not strokes[i].erase), None)
    if representative is None:
        return None
    prepared = []
    for item in strokes:
        item = auto_optimized_stroke(item, auto_optimize)
        if item.erase:
            prepared.append(item)
        else:
            contraction = 1.0 - float(np.clip(item.mask_choke, 0, 80)) / 100.0
            prepared.append(replace(
                item, width=max(1, round(item.width * contraction)),
                feather=round(item.feather * contraction),
            ))
    if bounds_only:
        source_boxes = []
        for index in indices:
            item = prepared[index]
            if item.erase or not item.points:
                continue
            radius = (item.width + item.feather * 4) * brush_shape_extent(item)
            pixels = [(x * (width - 1), y * (height - 1)) for x, y in item.points]
            source_boxes.append((
                max(0, int(min(x for x, _ in pixels) - radius)),
                max(0, int(min(y for _, y in pixels) - radius)),
                min(width, int(max(x for x, _ in pixels) + radius + 1)),
                min(height, int(max(y for _, y in pixels) + radius + 1)),
            ))
        if not source_boxes:
            return None
        x0, y0 = min(box[0] for box in source_boxes), min(box[1] for box in source_boxes)
        x1, y1 = max(box[2] for box in source_boxes), max(box[3] for box in source_boxes)
    else:
        built = union_group_mask(
            prepared, indices, width, height,
            lambda item, w, h: build_mask_crop([item], w, h),
        )
        if built is None:
            return None
        alpha, (x0, y0, x1, y1) = built
    all_points = [point for i in indices if not strokes[i].erase for point in strokes[i].points]
    points = np.asarray([(x * (width - 1), y * (height - 1)) for x, y in all_points], dtype=np.float64)
    center = np.asarray([
        representative.group_pivot_x * (width - 1), representative.group_pivot_y * (height - 1),
    ], dtype=np.float64) if representative.group_pivot_x is not None and representative.group_pivot_y is not None else points.mean(axis=0)
    direction = points[-1] - points[0] if len(points) > 1 else np.asarray([1.0, 0.0])
    theta = (np.deg2rad(representative.group_axis_angle)
             if representative.group_axis_angle is not None else float(np.arctan2(direction[1], direction[0])))
    def rot(angle: float) -> np.ndarray:
        return np.asarray([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]], np.float64)
    axis = rot(theta)
    linear = rot(np.deg2rad(representative.rotation)) @ axis @ np.diag([
        max(0.05, representative.length_scale), max(0.05, representative.width_scale),
    ]) @ axis.T
    translation = center + np.asarray([representative.offset_x, representative.offset_y]) - linear @ center
    corners = np.asarray([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)
    warped = corners @ linear.T + translation
    dx0 = max(0, int(np.floor(warped[:, 0].min())) - 2)
    dy0 = max(0, int(np.floor(warped[:, 1].min())) - 2)
    dx1 = min(width, int(np.ceil(warped[:, 0].max())) + 2)
    dy1 = min(height, int(np.ceil(warped[:, 1].max())) + 2)
    if dx1 <= dx0 or dy1 <= dy0:
        return None
    if bounds_only:
        return None, None, None, (dx0, dy0, dx1, dy1)
    patch = source[y0:y1, x0:x1]
    if representative.star_removal > 0:
        local_points = [(x * (width - 1) - x0, y * (height - 1) - y0) for x, y in all_points]
        patch = remove_mask_stars(patch, alpha, local_points, representative.width, representative.star_removal)
    size = (dx1 - dx0, dy1 - dy0)
    integer_shift = np.rint(translation).astype(np.int64)
    if (np.allclose(linear, np.eye(2), rtol=0, atol=1e-10)
            and np.all(np.abs(translation - integer_shift) < 1e-8)):
        return _integer_translated_crop(patch, alpha, x0, y0, dx0, dy0, size,
                                        int(integer_shift[0]), int(integer_shift[1]),
                                        representative.opacity)
    local = np.column_stack((linear, translation)).astype(np.float64)
    local[:, 2] += linear @ np.asarray([x0, y0], np.float64) - np.asarray([dx0, dy0], np.float64)
    source_patch = cv2.warpAffine(patch, local, size,
                                  flags=cv2.INTER_LINEAR if fast else cv2.INTER_LANCZOS4,
                                  borderMode=cv2.BORDER_CONSTANT)
    warped_alpha = cv2.warpAffine(alpha, local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    validity = cv2.warpAffine(np.ones(alpha.shape, np.float32), local, size,
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    warped_alpha = np.clip(warped_alpha * float(np.clip(representative.opacity, 0, 1)), 0, 1)
    return source_patch, warped_alpha, validity, (dx0, dy0, dx1, dy1)


def transformed_mask_crop(
    source: np.ndarray, strokes: Iterable[Stroke],
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Build only the small affected mask rectangle, preserving paint order."""
    fragments: list[tuple[Stroke, np.ndarray, tuple[int, int, int, int]]] = []
    for stroke in strokes:
        if not stroke.points:
            continue
        transformed = transformed_object_crop(source, replace(stroke, star_removal=0), fast=True)
        if transformed is None:
            continue
        _patch, alpha, _validity, box = transformed
        fragments.append((stroke, alpha, box))
    if not fragments:
        return None
    x0 = min(box[0] for _stroke, _alpha, box in fragments)
    y0 = min(box[1] for _stroke, _alpha, box in fragments)
    x1 = max(box[2] for _stroke, _alpha, box in fragments)
    y1 = max(box[3] for _stroke, _alpha, box in fragments)
    mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for stroke, alpha, (fx0, fy0, fx1, fy1) in fragments:
        target = mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
        if stroke.erase:
            target *= 1.0 - alpha
        else:
            np.maximum(target, alpha, out=target)
    return np.clip(mask, 0.0, 1.0), (x0, y0, x1, y1)


def automatic_feather_target(stroke: Stroke, proposed: int | float | None = None) -> int:
    """Return the bounded transverse feather for an automatic candidate.

    ``width`` is the measured hard support.  Expanding it again by 38--65% as
    a feather made the visible alpha corridor two to four times wider than the
    source trail.  Manual strokes never call this helper.
    """
    effective_width = max(1.0, float(stroke.width) * max(0.05, float(stroke.width_scale)))
    candidate = stroke.auto_feather if proposed is None else proposed
    if candidate is None:
        candidate = stroke.feather
    # Hand-painted/older strokes have no automatic candidate score and carry
    # no measured transverse profile. Preserve their long-standing automatic
    # feather semantics; only detector proposals receive the narrow profile
    # rule. Explicit ``feather_manual`` is handled by the caller.
    if stroke.auto_score is None:
        return max(
            3, int(round(effective_width * 0.38)), int(round(float(candidate))),
        )
    minimum = max(1, int(round(effective_width * 0.12)))
    maximum = max(minimum, int(round(effective_width * 0.23)))
    return int(np.clip(round(float(candidate)), minimum, maximum))


def auto_optimized_stroke(stroke: Stroke, enabled: bool = True) -> Stroke:
    """Return a non-destructive mask clone with measured automatic feather."""
    if not enabled or not stroke.auto_blend_enabled or stroke.erase or stroke.feather_manual:
        return stroke
    recommended = automatic_feather_target(stroke)
    if stroke.feather == recommended:
        return stroke
    optimized = replace(stroke, points=stroke.points.copy())
    optimized.feather = recommended
    return optimized


def remove_local_background_cast(
    source: np.ndarray, base: np.ndarray, alpha: np.ndarray, strength: float,
    validity: np.ndarray | None = None,
) -> np.ndarray:
    """Remove a smooth RGB sky mismatch estimated outside the meteor mask."""
    amount = float(np.clip(strength / 100.0, 0.0, 1.0))
    if amount <= 0.0:
        return source.astype(np.float32)
    src = source.astype(np.float32, copy=False)
    dst = base.astype(np.float32, copy=False)
    difference = src - dst
    height, width = alpha.shape
    valid = np.ones_like(alpha, dtype=bool) if validity is None else validity > 0.98
    background = (alpha < 0.06) & valid
    if int(background.sum()) < 24:
        background = (alpha < 0.20) & valid
    ys, xs = np.nonzero(background)
    if len(xs) < 12:
        return src

    samples = difference[ys, xs]
    center = np.median(samples, axis=0)
    residual_size = np.linalg.norm(samples - center, axis=1)
    cutoff = float(np.percentile(residual_size, 72.0))
    stable = residual_size <= max(cutoff, 1e-6)
    xs, ys, samples = xs[stable], ys[stable], samples[stable]
    if len(xs) < 12:
        correction = np.broadcast_to(center, difference.shape)
    else:
        nx = (xs.astype(np.float32) / max(1, width - 1) - 0.5) * 2.0
        ny = (ys.astype(np.float32) / max(1, height - 1) - 0.5) * 2.0
        design = np.column_stack((np.ones_like(nx), nx, ny))
        correction = np.empty_like(difference)
        # Solve the same three-channel affine fit from its 3x3 sufficient
        # statistics. A large ROI previously sent hundreds of thousands of
        # rows through SVD and allocated a full HxWx3 coordinate grid.
        design64 = design.astype(np.float64)
        gram = design64.T @ design64
        if np.linalg.cond(gram) < 1e8:
            coefficients = np.linalg.solve(gram, design64.T @ samples.astype(np.float64))
        else:
            coefficients, *_ = np.linalg.lstsq(design, samples, rcond=None)
        grid_x = ((np.arange(width, dtype=np.float32) / max(1, width - 1) - 0.5) * 2.0)[None, :]
        grid_y = ((np.arange(height, dtype=np.float32) / max(1, height - 1) - 0.5) * 2.0)[:, None]
        for channel in range(3):
            predicted = (coefficients[0, channel] + coefficients[1, channel] * grid_x
                         + coefficients[2, channel] * grid_y)
            low, high = np.percentile(samples[:, channel], (8.0, 92.0))
            correction[..., channel] = np.clip(predicted, low, high)
    return src - correction * amount


def source_local_meteor_signal(
    source: np.ndarray, alpha: np.ndarray, validity: np.ndarray | None = None,
) -> np.ndarray:
    """Extract a positive meteor layer from its *own* surrounding sky.

    A meteor is an additive event in the source exposure.  The old natural
    path subtracted the destination RGB channels and clipped each channel at
    zero.  When the two sky frames had a small colour/exposure mismatch, that
    changed a neutral trail into a one-channel green/cyan line.  Estimate the
    source sky from the unpainted ring instead, retain positive *luminance*,
    then apply the source contrast chroma as a bounded colour ratio.  The
    destination is consequently only used for seam/background matching by the
    caller; it cannot dictate the meteor's hue.

    The fit is deliberately local and affine, like ``remove_local_background_cast``.
    It uses only the already-cropped ROI, so it remains safe for 16-bit export
    and for the local-preview compositor.
    """
    src = source.astype(np.float32, copy=False)
    height, width = alpha.shape
    valid = np.ones_like(alpha, dtype=bool) if validity is None else validity > 0.98
    ring = (alpha < 0.04) & valid
    if int(ring.sum()) < 24:
        ring = (alpha < 0.20) & valid
    ys, xs = np.nonzero(ring)
    if len(xs) < 12:
        # A transform clipped at the canvas edge can leave no outer ring. Do
        # not manufacture colour by channel clipping in that case.
        return np.zeros_like(src, dtype=np.float32)

    samples = src[ys, xs]
    center = np.median(samples, axis=0)
    distances = np.linalg.norm(samples - center, axis=1)
    cutoff = float(np.percentile(distances, 72.0))
    stable = distances <= max(cutoff, 1e-6)
    xs, ys, samples = xs[stable], ys[stable], samples[stable]
    if len(xs) < 12:
        background = np.broadcast_to(center, src.shape).astype(np.float32, copy=True)
    else:
        nx = (xs.astype(np.float32) / max(1, width - 1) - 0.5) * 2.0
        ny = (ys.astype(np.float32) / max(1, height - 1) - 0.5) * 2.0
        design = np.column_stack((np.ones_like(nx), nx, ny)).astype(np.float64)
        gram = design.T @ design
        if np.linalg.cond(gram) < 1e8:
            coefficients = np.linalg.solve(gram, design.T @ samples.astype(np.float64))
        else:
            coefficients, *_ = np.linalg.lstsq(design, samples.astype(np.float64), rcond=None)
        grid_x = ((np.arange(width, dtype=np.float32) / max(1, width - 1) - 0.5) * 2.0)[None, :]
        grid_y = ((np.arange(height, dtype=np.float32) / max(1, height - 1) - 0.5) * 2.0)[:, None]
        background = np.empty_like(src, dtype=np.float32)
        for channel in range(3):
            predicted = (
                coefficients[0, channel] + coefficients[1, channel] * grid_x
                + coefficients[2, channel] * grid_y
            )
            low, high = np.percentile(samples[:, channel], (8.0, 92.0))
            background[..., channel] = np.clip(predicted, low, high)

    residual = src - background
    luma = residual[..., 0] * 0.0722 + residual[..., 1] * 0.7152 + residual[..., 2] * 0.2126
    positive_luma = np.maximum(luma, 0.0)

    # Use the source's contrast colour, rather than individual positive RGB
    # residual channels.  Dividing the local source tone by its local sky tone
    # cancels a green/blue frame cast while retaining a real meteor's colour.
    source_luma = src[..., 0] * 0.0722 + src[..., 1] * 0.7152 + src[..., 2] * 0.2126
    sky_luma = background[..., 0] * 0.0722 + background[..., 1] * 0.7152 + background[..., 2] * 0.2126
    source_tone = src / np.maximum(source_luma[..., None], 1.0)
    sky_tone = background / np.maximum(sky_luma[..., None], 1.0)
    contrast_tone = np.clip(source_tone / np.maximum(sky_tone, 1e-4), 0.55, 1.80)
    contrast_luma = (
        contrast_tone[..., 0] * 0.0722
        + contrast_tone[..., 1] * 0.7152
        + contrast_tone[..., 2] * 0.2126
    )
    contrast_tone /= np.maximum(contrast_luma[..., None], 1e-4)
    return positive_luma[..., None] * contrast_tone


def analyze_meteor_blend_parameters(
    source: np.ndarray, base: np.ndarray, stroke: Stroke, strength: str = "标准",
    group_strokes: list[Stroke] | None = None,
) -> dict[str, float | int | str]:
    """Measure one meteor at full resolution and derive non-destructive blend settings."""
    profiles = {
        "保守": {"cleanup": 35.0, "feather": 0.82, "noise": 2.1, "peak_cap": 0.07},
        "标准": {"cleanup": 48.0, "feather": 1.00, "noise": 3.0, "peak_cap": 0.12},
        "强力": {"cleanup": 58.0, "feather": 1.22, "noise": 4.2, "peak_cap": 0.20},
    }
    profile_name = strength if strength in profiles else "标准"
    profile = profiles[profile_name]
    measured = replace(stroke, points=stroke.points.copy())
    measured.auto_blend_enabled = True
    # Auto candidates already carry a source-profile feather. Analysis may
    # refine it slightly, but must not re-expand it from the hard width.
    profile_feather = max(1, int(round(max(1, stroke.feather) * profile["feather"])))
    measured.auto_feather = (
        automatic_feather_target(measured, profile_feather)
        if stroke.auto_score is not None else profile_feather
    )
    if group_strokes and len(group_strokes) > 1:
        measured_group = [replace(
            item, points=item.points.copy(), auto_blend_enabled=True,
            auto_feather=(
                automatic_feather_target(
                    item, max(1, int(round(max(1, item.feather) * profile["feather"])))
                ) if item.auto_score is not None
                else max(1, int(round(max(1, item.feather) * profile["feather"])))
            ),
        ) for item in group_strokes]
        transformed = transformed_group_crop(
            source, measured_group, list(range(len(measured_group))), auto_optimize=True,
        )
    else:
        transformed = transformed_object_crop(source, auto_optimized_stroke(measured, True))
    if transformed is None:
        return {
            "strength": profile_name, "black_point": 0.75,
            "cleanup": profile["cleanup"], "brightness": 100.0,
            "feather": measured.auto_feather, "snr": 0.0,
        }
    source_patch, alpha, validity, (x0, y0, x1, y1) = transformed
    base_patch = base[y0:y1, x0:x1]
    # This profile measures the destination mismatch that cleanup must remove;
    # the compositor itself extracts colour from the source-local signal below.
    # Keep the existing profile statistic stable so an automatic re-analysis
    # does not unexpectedly rewrite every saved object's controls.
    cleaned = remove_local_background_cast(
        source_patch, base_patch, alpha, profile["cleanup"], validity
    )
    positive = np.maximum(cleaned - base_patch.astype(np.float32), 0.0)
    luma = positive[..., 0] * 0.0722 + positive[..., 1] * 0.7152 + positive[..., 2] * 0.2126
    ring = (alpha < 0.04) & (validity > 0.98)
    active = (alpha > 0.10) & (validity > 0.98)
    noise = luma[ring]
    signal = luma[active]
    clip_max = 65535.0 if source.dtype == np.uint16 or base.dtype == np.uint16 else 255.0
    unit = clip_max / 255.0
    if noise.size >= 24:
        center = float(np.median(noise))
        mad = float(np.median(np.abs(noise - center)))
    else:
        center, mad = 0.0, 0.0
    peak = float(np.percentile(signal, 99.0)) if signal.size else unit
    noise_sigma = max(unit * 0.35, 1.4826 * mad)
    snr = max(0.0, (peak - center) / max(noise_sigma, 1e-6))
    proposed_black = max(unit * 0.75, center + profile["noise"] * noise_sigma)
    black = min(proposed_black, max(unit * 0.75, peak * profile["peak_cap"]))
    # A usual well-aligned layer needs modest cleanup.  Raise it beyond that
    # range only for a measured chromatic sky residual; fixed high values cut
    # weak tails even when the source is already clean.
    residual_samples = (source_patch.astype(np.float32) - base_patch.astype(np.float32))[ring]
    if residual_samples.size:
        color_residual = float(np.linalg.norm(np.median(residual_samples, axis=0)) / unit)
    else:
        color_residual = 0.0
    residual_boost = float(np.clip((color_residual - 2.0) * 2.0, 0.0, 12.0))
    if color_residual > 8.0:
        residual_boost += float(np.clip((color_residual - 8.0) * 2.5, 0.0, 12.0))
    # Weak meteors receive gentler cleanup and a small compensation for the
    # adaptive black subtraction; strong meteors can tolerate firmer rejection.
    weak_factor = float(np.clip((snr - 3.0) / 12.0, 0.0, 1.0))
    cleanup = profile["cleanup"] + residual_boost - (1.0 - weak_factor) * 7.0
    cleanup_cap = 80.0 if color_residual > 8.0 else 60.0
    cleanup = float(np.clip(cleanup, 28.0, cleanup_cap))
    compensation = float(np.clip(100.0 + black / max(peak, unit) * 55.0, 100.0, 118.0))
    return {
        "strength": profile_name,
        "black_point": round(black / unit, 3),
        "cleanup": round(cleanup, 1),
        "brightness": round(compensation, 1),
        "feather": int(measured.auto_feather),
        "snr": round(snr, 2),
    }


def dominant_meteor_signal_gate(
    positive_signal: np.ndarray, alpha: np.ndarray, stroke: Stroke,
    cleanup_strength: float = 70.0, *, linked_group: bool = False,
) -> np.ndarray:
    """Keep the meteor while applying an automatic Lighten/Levels-style cutoff."""
    luminance = (
        positive_signal[..., 0] * 0.0722
        + positive_signal[..., 1] * 0.7152
        + positive_signal[..., 2] * 0.2126
    )
    active = alpha > 0.025
    values = luminance[active]
    if values.size < 12 or float(values.max()) <= 0.0:
        return np.zeros_like(alpha, dtype=np.float32)
    # Use sky outside the actual mask as the noise reference. This also works
    # for hard-edged masks with zero feather, where no intermediate-alpha ring
    # exists at all.
    ring = alpha < 0.025
    noise = luminance[ring]
    if noise.size < 24:
        noise = values
    median = float(np.median(noise))
    mad = float(np.median(np.abs(noise - median)))
    floor = 1.0 if float(values.max()) <= 255.0 else 64.0
    active_median = float(np.median(values))
    active_high = float(np.percentile(values, 97.0))
    has_distinct_highlight = active_high > active_median + floor * 4.0
    noise_limit = median + 3.5 * 1.4826 * mad
    threshold = max(
        floor, noise_limit,
        # A broad hand-painted mask usually contains much more sky than meteor.
        # Treat its median positive luminance as the PS Levels black point so a
        # weak RGB cast cannot survive merely because one channel is brighter.
        active_median + floor if has_distinct_highlight else floor,
        float(np.percentile(values, 72.0)) * 0.85,
    )
    seeds = ((luminance > threshold + floor * 0.01) & (alpha > 0.055)).astype(np.uint8)
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(seeds, connectivity=8)
    if count <= 1:
        return np.zeros_like(alpha, dtype=np.float32)
    best_component: tuple[float, int] | None = None
    # Most seeds are compact stars. Their maximum possible score is bounded by
    # their area, the brightest pixel anywhere in the mask, and the maximum
    # core/shape weights. Once that bound loses to the current best component,
    # no smaller component can become the meteor. Keep the exact scoring for
    # every component that can still win.
    score_ceiling_per_pixel = (
        max(1.0, np.sqrt(float(values.max()))) * 1.5 * (0.55 + 4.0 * 0.28)
    )
    indices = np.argsort(-stats[1:, cv2.CC_STAT_AREA], kind="stable") + 1
    for index in indices:
        area = int(stats[index, cv2.CC_STAT_AREA])
        if area < 3:
            break
        if best_component is not None and area * score_ceiling_per_pixel < best_component[0]:
            break
        left, top, width, height = map(int, stats[index, :4])
        region = np.s_[top:top + height, left:left + width]
        component = labels[region] == index
        peak = float(np.percentile(luminance[region][component], 90.0))
        core_overlap = float(np.mean(alpha[region][component]))
        cy, cx = np.nonzero(component)
        elongation = 1.0
        if len(cx) >= 5:
            coordinates = np.column_stack((cx, cy)).astype(np.float32)
            covariance = np.cov(coordinates, rowvar=False)
            eigenvalues = np.linalg.eigvalsh(covariance)
            if float(eigenvalues[-1]) > 1e-6:
                elongation = float(np.sqrt(
                    eigenvalues[-1] / max(float(eigenvalues[0]), 0.25)
                ))
        # Meteor signal should form a continuous elongated component. Compact
        # stars and block fragments are deliberately disadvantaged even when
        # locally bright.
        shape_weight = 0.55 + min(4.0, elongation) * 0.28
        score = (
            area * max(1.0, np.sqrt(peak)) * (0.5 + core_overlap) * shape_weight,
            int(index),
        )
        if best_component is None or score > best_component:
            best_component = score
    if best_component is None:
        return np.zeros_like(alpha, dtype=np.float32)
    dominant_index = best_component[1]
    dominant = (labels == dominant_index).astype(np.uint8)
    # The bright core and a faint taper can be disconnected at the high seed
    # threshold even when the user painted one complete meteor.  Starting from
    # the dominant core, trace a lower-threshold 1-D run along its principal
    # axis. This protects aligned weak head/tail pixels without admitting
    # unrelated blocks elsewhere in a broad hand-painted mask.
    protected = dominant.copy()
    weak_corridor_weight = None
    dominant_y, dominant_x = np.nonzero(dominant)
    if len(stroke.points) >= 2 and len(dominant_x) >= 5:
        coordinates = np.column_stack((dominant_x, dominant_y)).astype(np.float32)
        center = coordinates.mean(axis=0)
        covariance = np.cov(coordinates, rowvar=False)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        axis = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float32)
        grid_y, grid_x = np.mgrid[0:alpha.shape[0], 0:alpha.shape[1]].astype(np.float32)
        along = (grid_x - center[0]) * axis[0] + (grid_y - center[1]) * axis[1]
        across = np.abs(
            (grid_x - center[0]) * (-axis[1]) + (grid_y - center[1]) * axis[0]
        )
        corridor_radius = float(np.clip(
            stroke.width * max(0.05, stroke.width_scale) * 0.24, 3.0, 14.0
        ))
        weak_threshold = max(
            floor,
            median + 2.0 * 1.4826 * mad,
            float(np.percentile(values, 35.0)) * 0.55,
        )
        weak_pixels = (
            (luminance > weak_threshold)
            & (alpha > 0.055)
            & (across <= corridor_radius)
        )
        if np.any(weak_pixels):
            weak_projection = np.rint(along[weak_pixels]).astype(np.int32)
            dominant_projection = np.rint(along[dominant > 0]).astype(np.int32)
            low_projection = int(min(weak_projection.min(), dominant_projection.min()))
            high_projection = int(max(weak_projection.max(), dominant_projection.max()))
            profile = np.zeros(high_projection - low_projection + 1, np.uint8)
            profile[weak_projection - low_projection] = 1
            # Bridge small gaps in a fading trail, then discard isolated stars.
            close_length = int(np.clip(round(
                stroke.width * max(0.05, stroke.width_scale) * 2.20
            ), 7, 161)) | 1
            profile = cv2.morphologyEx(
                profile[None, :], cv2.MORPH_CLOSE,
                np.ones((1, close_length), np.uint8),
            )[0]
            minimum_run = max(4, int(round(corridor_radius * 0.55)))
            padded_profile = np.pad(profile.astype(np.int8), (1, 1))
            run_starts = np.flatnonzero(np.diff(padded_profile) == 1)
            run_ends = np.flatnonzero(np.diff(padded_profile) == -1)
            dominant_low = int(dominant_projection.min() - low_projection)
            dominant_high = int(dominant_projection.max() - low_projection)
            chosen_run = None
            chosen_overlap = -1
            for run_start, run_end in zip(run_starts, run_ends):
                if run_end - run_start < minimum_run:
                    continue
                overlap = max(
                    0, min(int(run_end), dominant_high + 1)
                    - max(int(run_start), dominant_low)
                )
                if overlap > chosen_overlap:
                    chosen_overlap = overlap
                    chosen_run = (int(run_start), int(run_end))
            if chosen_run is not None and chosen_overlap > 0:
                projection_index = np.rint(along).astype(np.int32) - low_projection
                axial_support = (
                    (projection_index >= chosen_run[0])
                    & (projection_index < chosen_run[1])
                )
                protected |= (weak_pixels & axial_support).astype(np.uint8)
                if np.any(protected != dominant):
                    # Only the gain from the weak-tail branch needs this narrow
                    # corridor. The original bright core keeps its normal soft
                    # support, including off-axis pixels already accepted there.
                    trusted_radius = float(np.clip(
                        stroke.width * max(0.05, stroke.width_scale) * 0.14,
                        1.5, 3.0,
                    ))
                    weak_corridor_weight = np.clip(
                        trusted_radius + 0.5 - across, 0.0, 1.0,
                    ).astype(np.float32)
    radius = int(np.clip(round(max(2.0, stroke.width * stroke.width_scale) * 0.32), 2, 18))
    kernel_size = radius * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    sigma = max(0.8, radius * 0.45)
    def soft_support(mask: np.ndarray) -> np.ndarray:
        result = cv2.dilate(mask, kernel).astype(np.float32)
        result = cv2.GaussianBlur(result, (0, 0), sigmaX=sigma, sigmaY=sigma)
        peak = float(result.max())
        if peak > 0:
            result /= peak
        return result
    support = soft_support(dominant)
    # Reproduce the article's "Lighten + Levels + soft black mask" stage. RGB
    # channel-wise positive residuals alone retain weak magenta/green blocks;
    # one luminance gate removes those blocks without changing meteor colour.
    black = max(
        floor * 0.5, noise_limit,
        active_median if has_distinct_highlight else floor * 0.5,
    )
    white = max(black + floor, threshold)
    levels = np.clip((luminance - black) / (white - black), 0.0, 1.0)
    levels = levels * levels * (3.0 - 2.0 * levels)
    # Cleanup is intentionally stronger in the dark end than a linear slider.
    # At the default 70%, only 2.7% of a below-black-point residual survives
    # (the previous quadratic mapping retained 9%, visible on dark skies).
    amount = 1.0 - (1.0 - float(np.clip(cleanup_strength / 100.0, 0.0, 1.0))) ** 3
    # Keep existing projects identical through 100. The extended range tightens
    # only the residual tone gate, never over-subtracts the fitted RGB sky or
    # raises the detection threshold that finds the meteor's faint tail.
    extra = float(np.clip(cleanup_strength / 100.0 - 1.0, 0.0, 2.0))
    if extra > 0:
        levels = levels ** (1.0 + extra)
    tonal_gate = (1.0 - amount) + amount * levels
    baseline_gate = support * tonal_gate
    if weak_corridor_weight is not None:
        support = soft_support(protected)
        tail_floor = cv2.GaussianBlur(
            protected.astype(np.float32), (0, 0), sigmaX=1.15
        )
        if float(tail_floor.max()) > 0:
            tail_floor /= float(tail_floor.max())
        # Aligned weak samples have already passed the noise and continuity
        # checks above. Do not run them through the 2.7%-at-default dark-end
        # gate again, or a complete hand-painted trail becomes core-only.
        tonal_gate = np.maximum(tonal_gate, tail_floor * 0.32)
        extended_gate = support * tonal_gate
        if not linked_group:
            return np.clip(extended_gate, 0.0, 1.0)
        return np.clip(
            baseline_gate + np.maximum(extended_gate - baseline_gate, 0.0)
            * weak_corridor_weight, 0.0, 1.0,
        )
    # Alpha is applied later by the compositor. Geometry and tonal rejection
    # belong here; multiplying alpha again would dim the bright core twice.
    return np.clip(baseline_gate, 0.0, 1.0)


def auto_signal_needs_fallback(
    positive_signal: np.ndarray, alpha: np.ndarray, clip_max: float,
) -> bool:
    """Cheaply identify an auto-optimized mask whose useful signal collapsed."""
    luminance = (
        positive_signal[..., 0] * 0.0722
        + positive_signal[..., 1] * 0.7152
        + positive_signal[..., 2] * 0.2126
    )
    mask_area = int((alpha > 0.01).sum())
    if mask_area < 24:
        return False
    signal_floor = 1.0 if clip_max <= 255.0 else 64.0
    active = int(((luminance > signal_floor) & (alpha > 0.01)).sum())
    # Normal trails occupy several percent of a painted/feathered mask.  A
    # result below 1.5% is suspicious enough to justify the more expensive
    # conservative extraction and retention comparison.
    return active < max(24, int(round(mask_area * 0.015)))


def adjust_composite_base_exposure(
    composite: np.ndarray, base: np.ndarray, exposure_ev: float,
) -> np.ndarray:
    """Adjust only the clean base while preserving the extracted meteor signal."""
    if abs(float(exposure_ev)) < 1e-6:
        # The caller owns the composite. A zero-EV display needs no 8K copy;
        # write paths that need isolation already allocate their own result.
        return composite
    clip_max = 65535.0 if composite.dtype == np.uint16 or base.dtype == np.uint16 else 255.0
    base_float = base.astype(np.float32)
    signal = composite.astype(np.float32) - base_float
    adjusted_base = base_float * float(2.0 ** np.clip(exposure_ev, -4.0, 4.0))
    return np.clip(adjusted_base + signal, 0.0, clip_max).astype(composite.dtype)


def compose_meteor_objects(
    source: np.ndarray,
    base: np.ndarray,
    strokes: Iterable[Stroke],
    match_exposure: bool,
    curve_enabled: bool,
    curve_shadows: float,
    curve_highlights: float,
    blend_mode: str = "natural",
    preserve_brightness: bool = True,
    meteor_brightness: float = 100.0,
    background_cleanup: float = 70.0,
    auto_optimize: bool = True,
    *, background: np.ndarray | None = None,
    canvas_origin: tuple[int, int] | None = None,
    context_base: np.ndarray | None = None,
    signal_sink: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    clip_max = 65535.0 if base.dtype == np.uint16 or source.dtype == np.uint16 else 255.0
    # Keep the full frame in its native dtype. Only small meteor patches become
    # float32, avoiding a 3–4× full-frame allocation for every source layer.
    result = base.copy()
    extraction_base = base if background is None else background
    height, width = base.shape[:2]
    union = np.zeros((height, width), np.float16)
    ordered_strokes = list(strokes)
    # The isolated add/screen formulas are commutative, but each local patch is
    # stored back in the native (often uint16) canvas.  A caller must therefore
    # not get one-LSB differences merely because its object list was reordered.
    # Keep eraser chronology indexed against the original list, while applying
    # positive objects in a stable geometry order.  This also avoids a hidden
    # list/tree ordering change becoming a visible fusion change.
    def composite_order_key(entry: tuple[int, Stroke]) -> tuple:
        _index, item = entry
        return (
            str(item.group_id or ""), normalized_source_mode(item),
            tuple((round(float(x), 8), round(float(y), 8)) for x, y in item.points),
            round(float(item.offset_x), 8), round(float(item.offset_y), 8),
            round(float(item.rotation), 8), round(float(item.length_scale), 8),
            round(float(item.width_scale), 8), int(item.width), int(item.feather),
            round(float(item.opacity), 8),
            -1.0 if item.brightness_override is None else round(float(item.brightness_override), 8),
            -1.0 if item.background_cleanup_override is None else round(float(item.background_cleanup_override), 8),
            -1.0 if item.saturation_override is None else round(float(item.saturation_override), 8),
            str(item.blend_mode_override or ""),
        )
    composite_entries = sorted(
        ((index, stroke) for index, stroke in enumerate(ordered_strokes) if not stroke.erase),
        key=composite_order_key,
    )
    erase_after_cache: dict[tuple[int, ...], tuple[np.ndarray, tuple[int, int, int, int]] | None] = {}
    completed_groups: set[str] = set()
    for stroke_index, stroke in composite_entries:
        group_id = stroke.group_id
        group_indices = (
            [index for index, item in enumerate(ordered_strokes) if item.group_id == group_id]
            if group_id is not None else [stroke_index]
        )
        grouped = group_id is not None and len(group_indices) > 1
        linked_group = sum(
            bool(ordered_strokes[index].points) and not ordered_strokes[index].erase
            for index in group_indices
        ) > 1
        if grouped and group_id in completed_groups:
            continue
        if grouped:
            completed_groups.add(group_id)
            group_points = [point for index in group_indices if not ordered_strokes[index].erase
                            for point in ordered_strokes[index].points]
            composite_stroke = replace(auto_optimized_stroke(stroke, auto_optimize), points=group_points)
            transformed = transformed_group_crop(
                source, ordered_strokes, group_indices, auto_optimize=auto_optimize,
            )
        else:
            composite_stroke = auto_optimized_stroke(stroke, auto_optimize)
            transformed = transformed_object_crop(source, composite_stroke)
        if transformed is None:
            continue
        source_patch, alpha, validity, (x0, y0, x1, y1) = transformed
        object_blend = blend_mode if stroke.blend_mode_override is None else stroke.blend_mode_override
        # Local edits write only their changed rectangle, but fitting and
        # signal gates must see the whole meteor against the clean full base.
        full_context = (
            canvas_origin is not None and context_base is not None
            and blend_kind(object_blend) != 'legacy'
        )
        if full_context:
            origin_x, origin_y = canvas_origin
            if x1 <= origin_x or y1 <= origin_y or x0 >= origin_x + width or y0 >= origin_y + height:
                continue
        elif canvas_origin is not None:
            origin_x, origin_y = canvas_origin
            x0, x1 = x0 - origin_x, x1 - origin_x
            y0, y1 = y0 - origin_y, y1 - origin_y
            # A long transformed trail may only partly overlap a local write
            # ROI. Keep the source, alpha and validity windows aligned with the
            # clipped destination; negative NumPy slices silently wrap instead.
            cx0, cy0 = max(0, x0), max(0, y0)
            cx1, cy1 = min(width, x1), min(height, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            sx0, sy0 = cx0 - x0, cy0 - y0
            sx1, sy1 = sx0 + cx1 - cx0, sy0 + cy1 - cy0
            source_patch = source_patch[sy0:sy1, sx0:sx1]
            alpha = alpha[sy0:sy1, sx0:sx1]
            validity = validity[sy0:sy1, sx0:sx1]
            x0, y0, x1, y1 = cx0, cy0, cx1, cy1
        # Mask edits are chronological, like Photoshop: an eraser affects paint
        # that existed before it, while a later brush stroke can paint the area
        # back. The old implementation combined every eraser last, making it
        # impossible to supplement a mask after any erase operation.
        later_eraser_indices = tuple(
            index for index in range(stroke_index + 1, len(ordered_strokes))
            if ordered_strokes[index].erase and (
                ordered_strokes[index].group_id is None
                or (not grouped and ordered_strokes[index].group_id == group_id)
            )
        )
        if later_eraser_indices:
            cache_key = later_eraser_indices
            if cache_key not in erase_after_cache:
                erase_after_cache[cache_key] = build_mask_crop(
                    [
                        replace(ordered_strokes[index], erase=False,
                                points=ordered_strokes[index].points.copy())
                        for index in later_eraser_indices
                    ],
                    source.shape[1] if canvas_origin is not None else width,
                    source.shape[0] if canvas_origin is not None else height,
                )
            erased = erase_after_cache[cache_key]
            if erased is not None:
                erase_crop, (ex0, ey0, ex1, ey1) = erased
                if canvas_origin is not None and not full_context:
                    ex0, ex1 = ex0 - origin_x, ex1 - origin_x
                    ey0, ey1 = ey0 - origin_y, ey1 - origin_y
                ox0, oy0 = max(x0, ex0), max(y0, ey0)
                ox1, oy1 = min(x1, ex1), min(y1, ey1)
                if ox1 > ox0 and oy1 > oy0:
                    alpha[oy0 - y0:oy1 - y0, ox0 - x0:ox1 - x0] *= 1.0 - erase_crop[
                        oy0 - ey0:oy1 - ey0, ox0 - ex0:ox1 - ex0
                    ]
        if not np.any(alpha > 0.001):
            continue
        # Every meteor must be extracted against the same immutable clean base.
        # Using ``result`` here made local matching and brightness depend on the
        # hidden stroke order whenever two transformed masks overlapped.
        base_patch = (
            context_base[y0:y1, x0:x1] if full_context else
            (extraction_base if blend_kind(object_blend) != 'legacy' else base)[y0:y1, x0:x1]
        )
        raw_source = source_patch.astype(np.float32)
        object_cleanup = (
            stroke.background_cleanup_override
            if stroke.background_cleanup_override is not None
            else (
                stroke.auto_cleanup
                if auto_optimize and stroke.auto_blend_enabled and stroke.auto_cleanup is not None
                else background_cleanup
            )
        )
        cleaned_source = remove_local_background_cast(
            raw_source, base_patch, alpha, object_cleanup, validity
        )
        source_float = cleaned_source.copy()
        object_match = match_exposure if stroke.match_exposure_override is None else stroke.match_exposure_override
        if object_match:
            source_float = locally_match(source_float, base_patch, alpha)
        if curve_enabled:
            source_float = apply_meteor_curve(source_float, alpha, curve_shadows, curve_highlights, clip_max)
        # Brightness is applied only to an isolated source-local meteor signal,
        # so the surrounding sky is not lifted with the meteor.  In particular,
        # do not use ``maximum(source - destination, 0)`` here: per-channel
        # clipping turns a harmless green/cyan frame mismatch into a neon line.
        object_preserve = (
            preserve_brightness
            if stroke.preserve_brightness_override is None
            else stroke.preserve_brightness_override
        )
        processed_positive = source_local_meteor_signal(source_float, alpha, validity)
        if object_preserve:
            original_positive = source_local_meteor_signal(raw_source, alpha, validity)
            processed_luma = (
                processed_positive[..., 0] * 0.0722
                + processed_positive[..., 1] * 0.7152
                + processed_positive[..., 2] * 0.2126
            )
            original_luma = (
                original_positive[..., 0] * 0.0722
                + original_positive[..., 1] * 0.7152
                + original_positive[..., 2] * 0.2126
            )
            # Keep the source version only where matching/curve reduced real
            # emission. This preserves a weak tail without changing its hue.
            positive = np.where((original_luma > processed_luma)[..., None], original_positive, processed_positive)
        else:
            positive = processed_positive
        object_brightness = (
            stroke.brightness_override
            if stroke.brightness_override is not None
            else (
                stroke.auto_brightness
                if auto_optimize and stroke.auto_blend_enabled and stroke.auto_brightness is not None
                else meteor_brightness
            )
        )
        gain = float(np.clip(object_brightness / 100.0, 0.0, 4.0))
        scaled_positive = positive if gain == 1.0 else positive * gain
        object_saturation = 100.0 if stroke.saturation_override is None else stroke.saturation_override
        saturation = float(np.clip(object_saturation / 100.0, 0.0, 3.0))
        if saturation != 1.0:
            signal_luma = (
                scaled_positive[..., 0] * 0.0722
                + scaled_positive[..., 1] * 0.7152
                + scaled_positive[..., 2] * 0.2126
            )[..., None]
            scaled_positive = np.clip(
                signal_luma + (scaled_positive - signal_luma) * saturation, 0.0, clip_max,
            )
        elif gain != 1.0:
            scaled_positive = np.clip(scaled_positive, 0.0, clip_max)
        signal_gate = dominant_meteor_signal_gate(
            scaled_positive, alpha, composite_stroke, object_cleanup,
            linked_group=linked_group,
        )
        scaled_positive *= signal_gate[..., None]
        if auto_optimize or stroke.black_point_override is not None:
            # Fit-to-window display can hide one-level residuals. Estimate a per-object black point from
            # the corrected outer sky, then subtract it from luminance while
            # preserving meteor colour and strong core/tail structure.
            residual = source_local_meteor_signal(raw_source, alpha, validity)
            residual_luma = (
                residual[..., 0] * 0.0722
                + residual[..., 1] * 0.7152
                + residual[..., 2] * 0.2126
            )
            ring = (alpha < 0.04) & (validity > 0.98)
            noise = residual_luma[ring]
            floor = 0.75 if clip_max <= 255.0 else 192.0
            if stroke.black_point_override is not None:
                black_point = float(np.clip(stroke.black_point_override, 0.0, 20.0)) * clip_max / 255.0
            elif (
                stroke.auto_blend_enabled and stroke.auto_black_point is not None
            ):
                black_point = float(stroke.auto_black_point) * clip_max / 255.0
            elif noise.size >= 24:
                noise_center = float(np.median(noise))
                noise_mad = float(np.median(np.abs(noise - noise_center)))
                black_point = max(floor, noise_center + 3.0 * 1.4826 * noise_mad)
            else:
                black_point = floor
            isolated_luma = (
                scaled_positive[..., 0] * 0.0722
                + scaled_positive[..., 1] * 0.7152
                + scaled_positive[..., 2] * 0.2126
            )
            # Soft subtraction is less mechanical than a hard curve cutoff:
            # pixels just above noise fade in smoothly; strong signal loses only
            # a negligible constant and keeps its original colour ratios.
            retained = np.maximum(isolated_luma - black_point, 0.0)
            signal_scale = retained / np.maximum(isolated_luma, 1e-6)
            scaled_positive *= signal_scale[..., None]
        if (
            auto_optimize and stroke.auto_blend_enabled
            and auto_signal_needs_fallback(scaled_positive, alpha, clip_max)
        ):
            # Automatic cleanup is allowed to remove sky residuals, but it must
            # never erase the meteor it was asked to protect.  This matters most
            # after a meteor has been moved: the source sky and destination sky
            # can differ enough that local matching plus a strong cleanup value
            # collapses a long trail to only a few bright pixels.  Build a second,
            # deliberately conservative extraction and use it only when the
            # optimized result has lost nearly all of that coherent signal.
            fallback_cleanup = min(float(object_cleanup), 45.0)
            fallback_cleaned = remove_local_background_cast(
                raw_source, base_patch, alpha, fallback_cleanup, validity
            )
            fallback_source = fallback_cleaned
            if curve_enabled:
                fallback_source = apply_meteor_curve(
                    fallback_source, alpha, curve_shadows, curve_highlights, clip_max
                )
            fallback_processed = source_local_meteor_signal(fallback_source, alpha, validity)
            if object_preserve:
                fallback_original = source_local_meteor_signal(raw_source, alpha, validity)
                fallback_processed_luma = (
                    fallback_processed[..., 0] * 0.0722
                    + fallback_processed[..., 1] * 0.7152
                    + fallback_processed[..., 2] * 0.2126
                )
                fallback_original_luma = (
                    fallback_original[..., 0] * 0.0722
                    + fallback_original[..., 1] * 0.7152
                    + fallback_original[..., 2] * 0.2126
                )
                fallback_positive = np.where(
                    (fallback_original_luma > fallback_processed_luma)[..., None],
                    fallback_original, fallback_processed,
                )
            else:
                fallback_positive = fallback_processed
            fallback_positive *= gain
            fallback_luma = (
                fallback_positive[..., 0] * 0.0722
                + fallback_positive[..., 1] * 0.7152
                + fallback_positive[..., 2] * 0.2126
            )[..., None]
            fallback_positive = np.clip(
                fallback_luma + (fallback_positive - fallback_luma) * saturation,
                0.0, clip_max,
            )
            fallback_gate = dominant_meteor_signal_gate(
                fallback_positive, alpha, composite_stroke, fallback_cleanup,
                linked_group=linked_group,
            )
            fallback_positive *= fallback_gate[..., None]
            fallback_isolated = (
                fallback_positive[..., 0] * 0.0722
                + fallback_positive[..., 1] * 0.7152
                + fallback_positive[..., 2] * 0.2126
            )
            # Keep a small noise floor even in fallback mode.  The fallback is
            # not a raw paste; it is the conservative end of the same isolated
            # meteor pipeline.
            conservative_black = 0.75 if clip_max <= 255.0 else 192.0
            fallback_retained = np.maximum(fallback_isolated - conservative_black, 0.0)
            fallback_positive *= (
                fallback_retained / np.maximum(fallback_isolated, 1e-6)
            )[..., None]

            optimized_luma = (
                scaled_positive[..., 0] * 0.0722
                + scaled_positive[..., 1] * 0.7152
                + scaled_positive[..., 2] * 0.2126
            )
            fallback_luma = (
                fallback_positive[..., 0] * 0.0722
                + fallback_positive[..., 1] * 0.7152
                + fallback_positive[..., 2] * 0.2126
            )
            signal_floor = 1.0 if clip_max <= 255.0 else 64.0
            fallback_active = (fallback_luma > signal_floor) & (alpha > 0.01)
            optimized_active = (optimized_luma > signal_floor) & (alpha > 0.01)
            fallback_count = int(fallback_active.sum())
            optimized_count = int(optimized_active.sum())
            fallback_energy = float(fallback_luma[fallback_active].sum()) if fallback_count else 0.0
            optimized_energy = float(optimized_luma[optimized_active].sum()) if optimized_count else 0.0
            severe_signal_loss = (
                fallback_count >= 24
                and (
                    optimized_count < max(12, int(round(fallback_count * 0.12)))
                    or optimized_energy < fallback_energy * 0.10
                )
            )
            if severe_signal_loss:
                scaled_positive = fallback_positive
        # Never paste the source sky itself. Only the isolated positive meteor
        # residual is allowed into the clean base, preventing stars, trees and
        # projection seams inside a broad feather from appearing in the result.
        source_float = base_patch + scaled_positive
        if object_blend in {"normal", "普通粘贴"}:
            candidate = source_float
        elif object_blend in {"residual", "亮度残差"}:
            positive = np.maximum(source_float - base_patch, 0.0)
            candidate = np.clip(base_patch + positive, 0.0, clip_max)
        else:
            candidate = np.maximum(base_patch, source_float)
        effective_alpha = alpha
        if object_preserve:
            signal_luminance = (
                scaled_positive[..., 0] * 0.0722
                + scaled_positive[..., 1] * 0.7152
                + scaled_positive[..., 2] * 0.2126
            )
            active_signal = signal_luminance[(alpha > 0.01) & (signal_luminance > 0.0)]
            if active_signal.size >= 5:
                low, high = (float(v) for v in np.percentile(active_signal, (55.0, 99.5)))
                if high > low + 1e-6:
                    highlight = np.clip((signal_luminance - low) / (high - low), 0.0, 1.0)
                    highlight = highlight * highlight * (3.0 - 2.0 * highlight)
                else:
                    highlight = (signal_luminance > 0.0).astype(np.float32)
                # Preserve the bright core while leaving the feathered edge and
                # faint tail smooth. This compensates for alpha and resampling loss.
                opacity_ceiling = float(np.clip(stroke.opacity, 0, 1)) if blend_kind(object_blend) != 'legacy' else 1.0
                effective_alpha = alpha + (opacity_ceiling - alpha) * highlight
        if signal_sink is not None and full_context:
            signal_sink((x0, y0, x1, y1), scaled_positive, effective_alpha, object_blend)
        if full_context:
            cx0, cy0 = max(x0, origin_x), max(y0, origin_y)
            cx1, cy1 = min(x1, origin_x + width), min(y1, origin_y + height)
            sx0, sy0 = cx0 - x0, cy0 - y0
            sx1, sy1 = sx0 + cx1 - cx0, sy0 + cy1 - cy0
            scaled_positive = scaled_positive[sy0:sy1, sx0:sx1]
            effective_alpha = effective_alpha[sy0:sy1, sx0:sx1]
            alpha = alpha[sy0:sy1, sx0:sx1]
            x0, y0, x1, y1 = cx0 - origin_x, cy0 - origin_y, cx1 - origin_x, cy1 - origin_y
        if blend_kind(object_blend) == 'legacy':
            a = effective_alpha[..., None]
            blended = base_patch * (1.0 - a) + candidate * a
        # New modes accumulate isolated signal with the chosen blend formula;
        # existing projects retain the original maximum-lighten merge.
        destination = result[y0:y1, x0:x1]
        if blend_kind(object_blend) != 'legacy':
            result[y0:y1, x0:x1] = blend_signal(destination, scaled_positive, effective_alpha, clip_max, object_blend).astype(base.dtype)
        else:
            result[y0:y1, x0:x1] = np.maximum(
                destination, np.clip(blended, 0, clip_max).astype(base.dtype)
            )
        union[y0:y1, x0:x1] = np.maximum(
            union[y0:y1, x0:x1], alpha.astype(np.float16, copy=False)
        )
    return result, union


def compose_meteor_sources(
    aligned_source: np.ndarray,
    original_source: np.ndarray,
    base: np.ndarray,
    strokes: Iterable[Stroke],
    *settings, background: np.ndarray | None = None,
    canvas_origin: tuple[int, int] | None = None,
    context_base: np.ndarray | None = None,
    signal_sink: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite one photograph whose meteors may use different pixel sources.

    The aligned and untouched images share the same canvas dimensions, but each
    positive stroke is evaluated only against the source selected for that
    meteor. Erasers are source-local as well, matching what the user saw while
    painting in either source view.
    """
    ordered = list(strokes)
    result = base.copy()
    union = np.zeros(base.shape[:2], dtype=np.float16)
    sources = {"aligned": aligned_source, "original": original_source}
    global_mode = settings[4] if len(settings) > 4 else 'natural'
    accumulates = any(blend_kind(global_mode if s.blend_mode_override is None else s.blend_mode_override) != 'legacy' for s in ordered if not s.erase)
    for mode in ("aligned", "original"):
        selected = [item for item in ordered if normalized_source_mode(item) == mode]
        if not any(not item.erase and item.points for item in selected):
            continue
        source_result, source_mask = compose_meteor_objects(
            sources[mode], result if accumulates else base, selected, *settings,
            background=base if background is None else background,
            canvas_origin=canvas_origin,
            context_base=context_base,
            **({"signal_sink": signal_sink} if signal_sink is not None else {}),
        )
        result = source_result if accumulates else np.maximum(result, source_result)
        union = np.maximum(union, source_mask)
    return result, union


def compose_source_roi(
    aligned_source_roi: np.ndarray, original_source_roi: np.ndarray,
    destination_roi: np.ndarray, strokes: Iterable[Stroke], settings: tuple,
    clean_background_roi: np.ndarray, *,
    canvas_origin: tuple[int, int] | None = None,
    context_base: np.ndarray | None = None,
    compositor: Callable | None = None,
    signal_sink: Callable | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The shared original-pixel ROI calculation for live, exact and export paths."""
    return (compositor or compose_meteor_sources)(
        aligned_source_roi, original_source_roi, destination_roi, strokes,
        *settings, background=clean_background_roi,
        canvas_origin=canvas_origin, context_base=context_base,
        **({"signal_sink": signal_sink} if signal_sink is not None else {}),
    )


def analyze_composite_candidates(
    source_preview: np.ndarray, base_preview: np.ndarray, base_scale: float,
    ranker_model: dict | None, source_mode: str,
    detector: Callable | None = None,
) -> tuple[list[Stroke], int]:
    """The editor and CLI share the same candidate geometry and score path."""
    trails, planes = (detector or detect_trails)(source_preview, base_preview, ranked=True)
    height, width = source_preview.shape[:2]
    from pretrained_detection import PretrainedTrails
    pretrained = isinstance(trails, PretrainedTrails)
    maps = prepare_ml_maps(source_preview, base_preview) if ranker_model and not pretrained else None
    scored_trails = []
    for start, end, legacy_score in trails:
        score = int(round(100 * predict_gradient_boosting(
            candidate_feature_vector(maps, start, end, legacy_score), ranker_model
        ))) if ranker_model and not pretrained else legacy_score
        scored_trails.append((int(score), start, end, float(legacy_score)))
    ranked = scored_trails if pretrained else calibrate_secondary_candidate_scores(scored_trails)
    candidates = []
    for score, start, end, legacy_score in ranked:
        start, end, _core_length = expand_trail_segment(start, end, width, height)
        profile, full_width, full_feather = refine_auto_trail_support(
            source_preview, base_preview, start, end, base_scale
        )
        points = [
            (start[0] / max(1, width - 1), start[1] / max(1, height - 1)),
            (end[0] / max(1, width - 1), end[1] / max(1, height - 1)),
        ]
        candidates.append(Stroke(
            points, full_width, full_feather, False, False, int(score),
            source_mode=source_mode, star_removal=NEW_METEOR_STAR_REMOVAL,
            auto_profile=profile or None,
        ))
    candidates.sort(key=lambda item: item.auto_score or 0, reverse=True)
    return candidates, planes


def select_candidate_strokes(
    existing: list[Stroke], candidates: list[Stroke], threshold: int,
    review: dict | None = None,
) -> list[Stroke]:
    """Keep manual/locked marks and add eligible proposals before edit history."""
    retained = [stroke for stroke in existing if stroke.auto_score is None or stroke.locked]
    retained_keys = {
        (stroke.auto_score, tuple(map(tuple, stroke.points)), normalized_source_mode(stroke))
        for stroke in retained
    }
    selected = [
        stroke for stroke in candidates
        if (stroke.locked or (stroke.auto_score or 0) >= threshold)
        and (stroke.locked or not screening_rejected_track_match(stroke, review or {}))
        and (stroke.auto_score, tuple(map(tuple, stroke.points)),
             normalized_source_mode(stroke)) not in retained_keys
    ]
    return selected + retained


def apply_auto_blend_parameters(
    stroke: Stroke, parameters: dict, proposed_feather: int,
) -> None:
    """Apply one measured profile without replacing unrelated user overrides."""
    stroke.auto_blend_enabled = True
    stroke.auto_strength = str(parameters['strength'])
    stroke.auto_black_point = float(parameters['black_point'])
    stroke.auto_cleanup = float(parameters['cleanup'])
    stroke.auto_brightness = float(parameters['brightness'])
    stroke.auto_feather = automatic_feather_target(stroke, proposed_feather)
    stroke.feather_manual = False
    stroke.background_cleanup_override = None
    stroke.brightness_override = None
    stroke.black_point_override = None


def export_composite_layers(
        output_dir: Path, marked: dict[Path, list[Stroke]], pairs: dict[str, Path],
        adjustments: dict[str, dict], adjustment_defaults: dict,
        export_tiff: bool, learn_after_export: bool, blend_mode: str,
        original_paths: dict[str, Path], output_mode: str, base_exposure_ev: float = 0.0,
        progress_event: Callable[[tuple], None] | None = None,
        image_reader: Callable[[Path], np.ndarray] | None = None,
        *, exact_directory=False, jpg_quality=95, export_jpg=True, export_annotated=True,
        check_cancelled: Callable[[], None] | None = None,
    ):
    # An injected reader may serve a cache or a special format. Keep its full
    # frame contract; the native TIFF shortcut applies only to the normal path.
    native_reader = image_reader is None
    image_reader = image_reader or read_image

    def source_crop(path: Path, box: tuple[int, int, int, int],
                    canvas_shape: tuple[int, int]) -> np.ndarray:
        x0, y0, x1, y1 = box
        if native_reader and path.suffix.lower() in TIFF_SUFFIXES:
            from ptgui_local_projection import LocalProjectedSource

            projected = LocalProjectedSource.open(path)
            if projected is not None:
                if projected.shape[:2] == canvas_shape:
                    return projected.read(box)
                h, w = projected.shape[:2]
                full = place_source_on_canvas(projected.read((0, 0, w, h)), *canvas_shape)
                return full[y0:y1, x0:x1]
            try:
                mapped = tifffile.memmap(path, mode="r")
            except (ValueError, OSError, TypeError, KeyError):
                mapped = None
            if (mapped is not None and mapped.dtype == np.uint16
                    and mapped.shape[:2] == canvas_shape and mapped.ndim == 3
                    and mapped.shape[2] in (3, 4)):
                return np.array(mapped[y0:y1, x0:x1, :3], copy=True)
        full = to_uint16(image_reader(path))
        if full.shape[:2] != canvas_shape:
            full = place_source_on_canvas(full, *canvas_shape)
        return full[y0:y1, x0:x1]
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = (output_dir if exact_directory else
               unique_path(output_dir / ("meteor_restore_" + datetime.now().strftime("%Y%m%d_%H%M%S"))))
    jpg_dir = run_dir / "final_jpg"
    masks_dir = run_dir / "masks"
    masks_dir.mkdir(parents=True)
    if export_jpg or export_annotated:
        jpg_dir.mkdir()
    tif_dir = run_dir / "final_tiff"
    if export_tiff:
        tif_dir.mkdir()
    report = []
    total = len(marked)
    combined = output_mode == "combined"
    combined_result = None
    combined_clean_base = None
    combined_base_path = None
    combined_outputs: list[str] = []
    combined_annotations: list[dict] = []
    source_label_records: list[dict] = []
    check = check_cancelled or (lambda: None)
    for index, (source_path, strokes) in enumerate(marked.items(), start=1):
        check()
        adjustment = {**adjustment_defaults, **adjustments.get(str(source_path), {})}
        match = bool(adjustment["match_exposure"])
        curve_enabled = bool(adjustment["curve_enabled"])
        curve_shadows = float(adjustment["curve_shadows"])
        curve_highlights = float(adjustment["curve_highlights"])
        if str(source_path) not in pairs:
            raise ValueError(f"找不到同名底图配对：{source_path.name}")
        base_path = pairs[str(source_path)]
        if combined and combined_result is not None:
            base = combined_result
        else:
            # Export owns a bounded working set. Do not feed decoded 16-bit
            # frames back into the interactive preview cache: doing so can
            # retain roughly a gigabyte while OpenCV allocates blend buffers.
            base = to_uint16(image_reader(base_path))
            if combined:
                combined_base_path = base_path
                combined_clean_base = base.copy()
        height, width = base.shape[:2]
        crop_spec = strokes_for_composite_crop(
            strokes, width, height, bool(adjustment.get("auto_optimize", True))
        )
        if crop_spec is None:
            continue
        cropped_strokes, (x0, y0, x1, y1) = crop_spec
        original_path = original_paths.get(str(source_path), source_path)
        if original_path != source_path and not any(normalized_source_mode(stroke) == "original"
                                                    for stroke in cropped_strokes):
            original_path = source_path
        unique_sources = list(dict.fromkeys((source_path, original_path)))
        with ThreadPoolExecutor(
            max_workers=min(2, len(unique_sources)), thread_name_prefix="meteor-export"
        ) as pool:
            decoded = dict(zip(
                unique_sources,
                pool.map(lambda path: source_crop(path, (x0, y0, x1, y1),
                                                  (height, width)), unique_sources),
            ))
        aligned16, original16 = decoded[source_path], decoded[original_path]
        check()
        # With zero base exposure in separate mode, the exported base is owned
        # by this item. The compositor reads its clean ROI before the only
        # write below, so a second full 16-bit frame has no purpose.
        result = (base if (combined and combined_result is not None)
                  or (native_reader and not combined and abs(float(base_exposure_ev)) < 1e-6)
                  else base.copy())
        try:
                composed_crop, mask_crop = compose_source_roi(
                aligned16, original16,
                    result[y0:y1, x0:x1], cropped_strokes,
                    (match, curve_enabled, curve_shadows, curve_highlights, blend_mode,
                     bool(adjustment.get("preserve_brightness", True)),
                     float(adjustment.get("meteor_brightness", 100)),
                     float(adjustment.get("background_cleanup", 70)),
                     bool(adjustment.get("auto_optimize", True))),
                    (combined_clean_base if combined else base)[y0:y1, x0:x1],
            )
        except cv2.error as exc:
            raise RuntimeError(
                f"OpenCV 合成失败：{source_path.name}，局部区域 "
                f"{x1 - x0}×{y1 - y0}。\n{exc}"
            ) from exc
        if not np.any(mask_crop > 0.001):
            continue
        check()
        result[y0:y1, x0:x1] = composed_crop
        local_boxes = meteor_mask_boxes(mask_crop)
        source_boxes = [
            (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
            for bx0, by0, bx1, by1 in local_boxes
        ]
        item_annotations = meteor_source_annotations(
            source_path.stem, strokes, width, height,
            False, mask_crop, (x0, y0),
        )
        if combined:
            combined_annotations.extend(item_annotations)
        # Allocate one full mask, not both float16 and uint16 copies. On an
        # 8K frame this removes an 80+ MB peak before PNG compression.
        mask_full = np.zeros((height, width), dtype=np.uint16)
        mask_full[y0:y1, x0:x1] = np.clip(
            mask_crop.astype(np.float32) * 65535.0, 0, 65535
        ).astype(np.uint16)
        mask_path = masks_dir / f"{source_path.stem}_mask.png"
        try:
            ok, encoded = cv2.imencode(".png", mask_full)
        except cv2.error as exc:
            raise RuntimeError(
                f"OpenCV 蒙版编码失败：{source_path.name}（{width}×{height}）。\n{exc}"
            ) from exc
        if not ok:
            raise IOError(f"蒙版保存失败：{mask_path.name}")
        encoded.tofile(mask_path)
        outputs = []
        if combined:
            combined_result = result
        else:
            result = adjust_composite_base_exposure(result, base, base_exposure_ev)
            if export_jpg:
                check()
                jpg_path = jpg_dir / f"{source_path.stem}.jpg"
                atomic_write_jpeg(jpg_path, result, quality=jpg_quality)
                outputs.append(str(jpg_path))
            if export_annotated:
                check()
                annotated, item_label_records = annotate_meteor_sources(result, item_annotations)
                labeled_path = jpg_dir / f"{source_path.stem}_来源标注.jpg"
                atomic_write_jpeg(labeled_path, annotated, quality=jpg_quality)
                outputs.append(str(labeled_path))
                source_label_records.extend(item_label_records)
            if export_tiff:
                check()
                tif_path = tif_dir / f"{source_path.stem}.tif"
                atomic_write_tiff(tif_path, result)
                outputs.append(str(tif_path))
        report.append({
            "source_tiff": str(source_path), "original_tiff": str(original_path),
            "workspace_layer": str(source_path),
            "original_state": all(
                normalized_source_mode(item) == "original"
                for item in strokes if not item.erase
            ),
            "mixed_source_modes": sorted({
                normalized_source_mode(item) for item in strokes if not item.erase
            }),
            "clean_jpg": str(base_path),
            "strokes": len(strokes), "mask": str(mask_path),
            "local_match": match, "meteor_curve": curve_enabled,
            "meteor_highlight_protection": bool(adjustment.get("preserve_brightness", True)),
            "meteor_brightness_percent": float(adjustment.get("meteor_brightness", 100)),
            "background_cleanup": float(adjustment.get("background_cleanup", 70)),
            "base_exposure_ev": float(base_exposure_ev),
            "curve_shadows": curve_shadows, "curve_highlights": curve_highlights,
            "blend_mode": blend_mode,
            "per_meteor_overrides": [
                {
                    "meteor": meteor_index,
                    "brightness_percent": stroke.brightness_override,
                    "background_cleanup": stroke.background_cleanup_override,
                    "saturation_percent": stroke.saturation_override,
                    "preserve_brightness": stroke.preserve_brightness_override,
                    "match_exposure": stroke.match_exposure_override,
                    "blend_mode": stroke.blend_mode_override,
                    "star_removal": stroke.star_removal, "mask_choke": stroke.mask_choke,
                    "feather": stroke.feather,
                    "source_mode": normalized_source_mode(stroke),
                    "auto_blend": {
                        "enabled": stroke.auto_blend_enabled,
                        "strength": stroke.auto_strength,
                        "black_point_8bit": stroke.auto_black_point,
                        "cleanup": stroke.auto_cleanup,
                        "brightness_percent": stroke.auto_brightness,
                        "effective_feather": stroke.auto_feather,
                    },
                    "manually_transformed": stroke_is_transformed(stroke),
                    "transform": {
                        "offset_x": float(stroke.offset_x),
                        "offset_y": float(stroke.offset_y),
                        "rotation": float(stroke.rotation),
                        "length_scale": float(stroke.length_scale),
                        "width_scale": float(stroke.width_scale),
                    },
                }
                for meteor_index, stroke in enumerate(
                    (item for item in strokes if not item.erase and item.points), start=1
                )
            ],
            "source_regions": [list(box) for box in source_boxes],
            "outputs": outputs,
        })
        del aligned16, original16, mask_full
        if not combined:
            del base, result
        (progress_event or (lambda _event: None))(("progress", index / total * 90, f"正在合成 {index}/{total}：{source_path.name}"))
    if (combined and combined_result is not None and combined_base_path is not None
            and combined_clean_base is not None):
        check()
        combined_result = adjust_composite_base_exposure(
            combined_result, combined_clean_base, base_exposure_ev
        )
        output_stem = f"{combined_base_path.stem}_全部流星"
        if export_jpg:
            jpg_path = jpg_dir / f"{output_stem}.jpg"
            atomic_write_jpeg(jpg_path, combined_result, quality=jpg_quality)
            combined_outputs.append(str(jpg_path))
        if export_tiff:
            check()
            tif_path = tif_dir / f"{output_stem}.tif"
            atomic_write_tiff(tif_path, combined_result)
            combined_outputs.append(str(tif_path))
        if export_annotated:
            check()
            annotated, source_label_records = annotate_meteor_sources(combined_result, combined_annotations)
            labeled_path = jpg_dir / f"{output_stem}_来源标注.jpg"
            atomic_write_jpeg(labeled_path, annotated, quality=jpg_quality)
            combined_outputs.append(str(labeled_path))
        for entry in report:
            entry["outputs"] = combined_outputs.copy()
    check()
    manifest = {
        "version": PROJECT_VERSION,
        "per_image_adjustments": True,
        "meteor_highlight_protection": True,
        "adjustment_defaults": adjustment_defaults,
        "base_exposure_ev": float(base_exposure_ev),
        "export_tiff": export_tiff,
        "output_mode": output_mode,
        "final_outputs": combined_outputs if combined else [],
        "source_labels": source_label_records,
        "items": report,
    }
    (run_dir / "processing_report.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return "exported", run_dir, len(report), learn_after_export, marked, pairs, original_paths, output_mode


def learning_toolkit(screening_feedback_path: Path | None = None) -> dict:
    """Identical feature extraction for editor training and explicit CLI feedback."""
    from meteor_screening_core import screening_preview, temporal_reference
    return {
        'Stroke': Stroke, 'read_image': read_image,
        'detection_preview': detection_preview, 'build_mask_crop': build_mask_crop,
        'detect_trails': detect_trails, 'prepare_ml_maps': prepare_ml_maps,
        'candidate_feature_vector': candidate_feature_vector,
        'screening_feedback_path': screening_feedback_path,
        'screening_preview': screening_preview,
        'temporal_reference': temporal_reference,
        'ML_FEATURE_NAMES': ML_FEATURE_NAMES,
    }





__all__ = [
    'PROJECT_VERSION', 'TIFF_SUFFIXES', 'RAW_SUFFIXES', 'SOURCE_SUFFIXES',
    'EDIT_HISTORY_LIMIT', '_LSD_DETECT_LIMIT', 'NEW_METEOR_STAR_REMOVAL',
    'CANDIDATE_SCORE_MIN', 'CANDIDATE_SCORE_MAX',
] + [name for name, value in globals().items()
     if callable(value) and getattr(value, '__module__', None) == __name__]
