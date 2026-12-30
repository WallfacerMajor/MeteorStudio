from __future__ import annotations

import base64
import copy
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from software_registry import SoftwareRegistry, software_program_path
from platform_utils import external_program_environment, terminate_process_tree
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import tifffile
from PIL import Image, ImageOps
from meteor_raw_io import RAW_SUFFIXES, image_info, read_exif, read_rgb
from alignment_star_cache import catalogue, extractor_identity, sift_features


IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"} | RAW_SUFFIXES
Progress = Callable[[float, str], None]
CancelCheck = Callable[[], None]
PANORAMA_PROJECTIONS = {"rectilinear", "mercator", "equirectangular", "stereographic"}


def needs_alignment_review(status: str) -> bool:
    """Keep one status interpretation for CLI and the desktop review list."""
    return any(word in str(status or "") for word in ("复查", "处理", "原始状态"))


def alignment_batch_status(result: "AlignmentResult") -> str:
    if not result.project_file or any(
        "处理" in item.status or "原始状态" in item.status or
        "对齐失败" in item.status or "无法对齐" in item.status
        for item in result.items
    ):
        return "complete_with_errors"
    return "complete"


@dataclass
class AlignmentItem:
    source: str
    status: str = "等待"
    control_points: int = 0
    median_error: float | None = None
    message: str = ""
    layer_index: int | None = None
    output_layer: str | None = None
    focal_length: float | None = None
    focal_source: str = ""
    sky_coverage: float | None = None
    confirmed_tracks: list[dict] = field(default_factory=list)
    aligned_tracks: list[dict] = field(default_factory=list)
    aligned_review: dict | None = None
    source_size: tuple[int, int] | None = None
    output_size: tuple[int, int] | None = None
    aligned_offset_xy: tuple[int, int] | None = None


@dataclass(frozen=True)
class ImageLensInfo:
    focal_length: float
    sensor_diagonal: float
    equivalent_35mm: float | None
    source: str


@dataclass
class AlignmentResult:
    project_dir: str
    project_file: str
    base_layer: str | None
    duplicate_base_layer: str | None
    items: list[AlignmentItem]
    ptgui_log: str
    siril_version: str
    ptgui_path: str
    siril_path: str
    laboratory: bool = False
    projection: str = "rectilinear"
    canvas_scale: float = 1.0
    screening_handoff: dict | None = None
    base_size: tuple[int, int] | None = None


def load_confirmed_meteor_tracks(folder: Path) -> dict[str, list[dict]]:
    """Load screening-confirmed tracks by exported filename and stem."""
    path = folder / "confirmed_meteor_tracks.json"
    if not path.is_file():
        return {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format") != "meteor-confirmed-tracks-v1":
            return {}
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}
    return confirmed_tracks_from_payload(payload)


def confirmed_tracks_from_payload(payload: dict) -> dict[str, list[dict]]:
    """Retain only explicit per-track judgments from a screening handoff."""
    if payload.get("format") != "meteor-confirmed-tracks-v1":
        return {}
    result: dict[str, list[dict]] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        tracks = [track for track in item.get("tracks", []) if isinstance(track, dict)]
        for name in (item.get("exported_name"), item.get("source_name"), item.get("source_path")):
            if name:
                key = str(name).casefold()
                result[key] = tracks
                result[Path(str(name)).stem.casefold()] = tracks
    return result


def project_confirmed_tracks(
    tracks: list[dict], pairs: list[tuple[np.ndarray, np.ndarray]],
    width: int, height: int, target_width: int | None = None, target_height: int | None = None,
) -> list[dict]:
    """Map normalized screening tracks through the accepted star homography."""
    if not tracks or len(pairs) < 4:
        return []
    source = np.asarray([pair[0] for pair in pairs], np.float32)
    target = np.asarray([pair[1] for pair in pairs], np.float32)
    transform, _mask = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 3.0)
    if transform is None:
        return []
    projected_tracks = []
    for track in tracks:
        try:
            normalized = np.asarray([
                track["start_normalized"], track["end_normalized"],
            ], np.float32)
            points = normalized * np.asarray((max(1, width - 1), max(1, height - 1)), np.float32)
            projected = cv2.perspectiveTransform(points[:, None, :], transform)[:, 0, :]
        except (KeyError, TypeError, ValueError, cv2.error):
            continue
        mapped = dict(track)
        mapped["aligned_start_normalized"] = [
            float(projected[0, 0] / max(1, (target_width or width) - 1)),
            float(projected[0, 1] / max(1, (target_height or height) - 1)),
        ]
        mapped["aligned_end_normalized"] = [
            float(projected[1, 0] / max(1, (target_width or width) - 1)),
            float(projected[1, 1] / max(1, (target_height or height) - 1)),
        ]
        mapped["mapping"] = "star_homography_reference"
        projected_tracks.append(mapped)
    return projected_tracks


def project_screening_review(review: dict, pairs: list[tuple[np.ndarray, np.ndarray]],
                             width: int, height: int,
                             target_width: int | None = None, target_height: int | None = None) -> dict:
    """Keep judgments and supply mapped geometry for an aligned output layer."""
    mapped = dict(review)
    analysis_width = int(review.get("analysis_width", 0))
    analysis_height = int(review.get("analysis_height", 0))
    candidates = []
    for candidate in review.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        point = dict(candidate)
        try:
            start = point["start"]
            end = point["end"]
            if min(analysis_width, analysis_height) < 2:
                raise ValueError("missing analysis size")
            track = {"start_normalized": [float(start[0]) / (analysis_width - 1), float(start[1]) / (analysis_height - 1)],
                     "end_normalized": [float(end[0]) / (analysis_width - 1), float(end[1]) / (analysis_height - 1)]}
            point.update(track)
            transformed = project_confirmed_tracks([track], pairs, width, height, target_width, target_height)
            if transformed:
                point["aligned_start_normalized"] = transformed[0]["aligned_start_normalized"]
                point["aligned_end_normalized"] = transformed[0]["aligned_end_normalized"]
        except (KeyError, IndexError, TypeError, ValueError):
            pass
        candidates.append(point)
    mapped["candidates"] = candidates
    return mapped


def _retain_verified_points(project: dict, verified: list[dict],
                            sky_masks: tuple[np.ndarray, np.ndarray] | None = None,
                            scale: float = 0.25) -> int:
    """Reject changed points and remove PTGui's additional automatic points."""
    points = project.get("controlpoints", [])
    key = lambda point: json.dumps(point, sort_keys=True, separators=(",", ":"))
    available = Counter(map(key, points))
    required = Counter(map(key, verified))
    if any(available[point] < count for point, count in required.items()):
        raise RuntimeError("PTGui批处理改变了已验证控制点；请检查本张独立工程后手动优化")
    if sky_masks is not None:
        remaining = required.copy()
        for point in points:
            identity = key(point)
            if remaining[identity]:
                remaining[identity] -= 1
                continue
            for image_index, mask in enumerate(sky_masks):
                x, y = point[str(image_index)][2:4]
                px, py = round(float(x) * scale), round(float(y) * scale)
                if px < 0 or py < 0 or py >= mask.shape[0] or px >= mask.shape[1] or mask[py, px] == 0:
                    raise RuntimeError("PTGui自动增点落在星区外；保留原始素材供手动优化")
    project["controlpoints"] = verified
    return len(points) - len(verified)


def default_ptgui_path() -> Path | None:
    return SoftwareRegistry().resolve("ptgui")


def default_siril_path() -> Path | None:
    return SoftwareRegistry().resolve("siril")


def list_images(folder: Path) -> list[Path]:
    return sorted(
        (p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda p: p.name.lower(),
    )


def _read_rgb8(path: Path) -> np.ndarray:
    if path.suffix.lower() in RAW_SUFFIXES:
        return read_rgb(path, output_bps=8)
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            from shared_photo_cache import cached_tiff_array
            data = cached_tiff_array(path)
        except (ValueError, RuntimeError):
            with Image.open(path) as image:
                return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
        if data.ndim == 3 and data.shape[0] in (3, 4) and data.shape[-1] not in (3, 4):
            data = np.moveaxis(data, 0, -1)
        if data.ndim == 2:
            data = np.repeat(data[..., None], 3, axis=2)
        data = data[..., :3]
        if data.dtype == np.uint8:
            return data
        if data.dtype == np.uint16:
            return np.right_shift(data, 8).astype(np.uint8)
        finite = data[np.isfinite(data)]
        high = float(np.percentile(finite, 99.9)) if finite.size else 1.0
        scale = 255.0 / max(high, 1e-6)
        return np.nan_to_num(data * scale).clip(0, 255).astype(np.uint8)
    from shared_photo_cache import cached_pillow_rgb
    return cached_pillow_rgb(path)


def _ptgui_input(path: Path, cache_dir: Path) -> Path:
    """Materialize only a requested RAW as an oriented 16-bit TIFF in output."""
    if path.suffix.lower() not in RAW_SUFFIXES:
        return path
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / f"{path.stem}_raw16.tif"
    if target.is_file():
        return target
    # A single uncompressed RGB TIFF needs roughly 6 bytes per pixel. Read
    # dimensions from LibRaw metadata without decoding or touching the source.
    width, height, _dtype, _channels = image_info(path)
    needed = width * height * 6 + 512 * 1024 * 1024
    available = shutil.disk_usage(cache_dir).free
    if available < needed:
        raise OSError(f"输出盘空间不足，{path.name} 的16位TIFF约需 {needed / 2**30:.1f} GiB，当前可用 {available / 2**30:.1f} GiB")
    rgb = read_rgb(path, output_bps=16)
    try:
        tifffile.imwrite(target, rgb, photometric="rgb", compression="zlib")
    except Exception:
        target.unlink(missing_ok=True)
        raise
    return target


def _exif_number(value) -> float | None:
    if isinstance(value, (tuple, list)) and len(value) == 2:
        try:
            denominator = float(value[1])
            number = float(value[0]) / denominator
        except (TypeError, ValueError, ZeroDivisionError):
            return None
        return number if math.isfinite(number) and number > 0 else None
    try:
        number = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        try:
            number = float(value.numerator) / float(value.denominator)
        except (AttributeError, TypeError, ValueError, ZeroDivisionError):
            return None
    return number if math.isfinite(number) and number > 0 else None


def read_lens_info(
    path: Path,
    fallback_focal: float = 14.0,
    fallback_sensor_diagonal: float = 43.2666,
) -> ImageLensInfo:
    """Read per-image focal data without assuming the batch used one zoom setting."""
    focal = None
    equivalent = None
    # Pillow enforces its decompression-bomb limit at Image.open. PTGui
    # panoramas can exceed it by several times; their EXIF IFD can be read
    # through tifffile without opening or decoding the image plane.
    oversized_tiff = False
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            with tifffile.TiffFile(path) as tiff:
                page = tiff.pages[0]
                oversized_tiff = page.imagewidth * page.imagelength > 100_000_000
        except (OSError, ValueError, tifffile.TiffFileError):
            pass
    try:
        if not oversized_tiff:
            with Image.open(path) as image:
                exif = image.getexif()
                focal = _exif_number(exif.get(37386))  # FocalLength
                equivalent = _exif_number(exif.get(41989))  # FocalLengthIn35mmFilm
    except (OSError, ValueError, TypeError):
        pass
    # Lightroom/Photoshop TIFFs commonly retain camera EXIF in tag 34665 while
    # exposing only IFD0 through Pillow. tifffile resolves that child IFD into
    # a dictionary, so read it before declaring the metadata missing.
    if path.suffix.lower() in {".tif", ".tiff"} | RAW_SUFFIXES and (focal is None or equivalent is None):
        try:
            nested = read_exif(path)
            focal = focal or _exif_number(nested.get("FocalLength"))
            equivalent = equivalent or _exif_number(nested.get("FocalLengthIn35mmFilm"))
        except (OSError, ValueError, TypeError, KeyError, tifffile.TiffFileError):
            pass
    sensor = float(fallback_sensor_diagonal)
    if focal is not None and equivalent is not None:
        # EXIF's 35 mm equivalent provides a crop-factor estimate for this
        # particular file and is more useful than a batch-wide sensor guess.
        sensor = 43.2666 * focal / equivalent
    if focal is not None:
        return ImageLensInfo(float(focal), float(sensor), equivalent, "EXIF")
    if equivalent is not None:
        inferred = equivalent * sensor / 43.2666
        return ImageLensInfo(float(inferred), float(sensor), equivalent, "EXIF 35mm等效")
    return ImageLensInfo(float(fallback_focal), float(sensor), None, "兜底值（EXIF缺失）")


def oversized_panorama_reference(path: Path) -> tuple[int, int] | None:
    """Detect a stitched canvas before the legacy two-camera pipeline decodes it."""
    if path.suffix.lower() not in {".tif", ".tiff"}:
        return None
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        width, height = int(page.imagewidth), int(page.imagelength)
    return (width, height) if width * height > 100_000_000 else None


def make_sky_proxy(
    source: Path,
    destination: Path,
    scale: float = 0.25,
    sky_fraction: float | None = None,
    rgb: np.ndarray | None = None,
    *,
    sky_sequence=None,
) -> tuple[int, int]:
    if rgb is None:
        rgb = _read_rgb8(source)
    height, width = rgb.shape[:2]
    proxy = cv2.resize(rgb, (max(32, round(width * scale)), max(32, round(height * scale))), interpolation=cv2.INTER_AREA)
    # ``sky_fraction`` is retained only as a legacy/fallback safety cap. The
    # normal pipeline passes None and builds a different star-driven mask for
    # every image after Siril has measured its PSF catalogue.
    if sky_fraction is not None:
        sky_bottom = int(proxy.shape[0] * float(np.clip(sky_fraction, 0.35, 1.0)))
        fade = max(8, round(proxy.shape[0] * 0.025))
        start = max(0, sky_bottom - fade)
        weights = np.linspace(1.0, 0.0, sky_bottom - start, dtype=np.float32)[:, None, None]
        proxy[start:sky_bottom] = np.clip(proxy[start:sky_bottom].astype(np.float32) * weights, 0, 255).astype(np.uint8)
        proxy[sky_bottom:] = 0
    # Siril needs the original point-spread profile.  Background subtraction is
    # deliberately left to its star finder; sharpening here turns stars into
    # rings and makes the PSF rejection unreliable.
    proxy_rgb = proxy
    from pretrained_detection import write_alignment_sky_sidecar
    if sky_sequence is None:
        write_alignment_sky_sidecar(proxy_rgb, destination)
    else:
        write_alignment_sky_sidecar(proxy_rgb, destination, sequence=sky_sequence.for_image(proxy_rgb))
    destination.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(proxy_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"无法生成星点代理图：{destination}")
    encoded.tofile(destination)
    return width, height


def filter_sky_stars(stars: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Keep the dense astronomical field and reject isolated ground/lamp PSFs."""
    if len(stars) < 6:
        return stars
    height, width = shape
    columns, rows = 20, 14
    cell_x = np.clip((stars[:, 0] / max(1, width) * columns).astype(int), 0, columns - 1)
    cell_y = np.clip((stars[:, 1] / max(1, height) * rows).astype(int), 0, rows - 1)
    counts = np.zeros((rows, columns), dtype=np.float32)
    np.add.at(counts, (cell_y, cell_x), 1)
    density = cv2.boxFilter(counts, -1, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT)
    positive = density[density > 0]
    threshold = max(3.0, float(np.percentile(positive, 28.0))) if positive.size else 3.0
    cells = (density >= threshold).astype(np.uint8)
    cells = cv2.morphologyEx(cells, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(cells, 8)
    best = None
    best_score = -1.0
    for label in range(1, component_count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        center_y = float(centroids[label][1]) / max(1, rows - 1)
        score = area * (1.25 if center_y < 0.72 else 0.65)
        if score > best_score:
            best, best_score = label, score
    if best is None:
        return stars
    accepted_cells = cv2.dilate((labels == best).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    keep = accepted_cells[cell_y, cell_x] > 0
    filtered = stars[keep]
    # Never let an aggressive density estimate destroy an otherwise usable
    # sparse frame. The geometric matcher remains the final acceptance gate.
    return filtered if len(filtered) >= 6 else stars


def make_star_sky_mask(shape: tuple[int, int], stars: np.ndarray, radius: int | None = None) -> np.ndarray:
    height, width = shape
    radius = radius or max(14, round(min(width, height) / 55))
    mask = _star_mask(shape, stars, radius=radius)
    # Join nearby star islands but retain large holes around foreground objects.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, radius // 2 * 2 + 1),) * 2)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def make_ptgui_sky_proxy(
    source: Path,
    destination: Path,
    proxy_mask: np.ndarray,
    rgb: np.ndarray | None = None,
) -> None:
    if rgb is None:
        rgb = _read_rgb8(source)
    mask = cv2.resize(proxy_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    feather = cv2.GaussianBlur(mask, (0, 0), max(2.0, min(rgb.shape[:2]) / 900.0))
    del mask
    output = np.empty_like(rgb)
    for top in range(0, rgb.shape[0], 512):
        bottom = min(rgb.shape[0], top + 512)
        weights = feather[top:bottom].astype(np.float32) / 255.0
        output[top:bottom] = (rgb[top:bottom].astype(np.float32) * weights[:, :, None]).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # These are temporary star-matching pixels, not source photographs. The
    # pipeline reads each original's EXIF before this call and explicitly sets
    # both lenses in the sky and final PTGui projects. Copying an entire TIFF
    # EXIF IFD can exceed JPEG's APP1 limit; copied Orientation would also
    # rotate JPEG pixels already normalized by _read_rgb8.
    Image.fromarray(output, "RGB").save(destination, quality=90, subsampling=0)


def _script_path_text(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def siril_find_stars(
    siril: Path, proxy: Path, work_dir: Path, name: str, max_stars: int = 1600,
    cancel_check: CancelCheck | None = None,
) -> tuple[np.ndarray, str]:
    siril = software_program_path("siril", siril).absolute()
    work_dir.mkdir(parents=True, exist_ok=True)
    list_name = f"{name}_stars.lst"
    script = work_dir / f"{name}_findstars.ssf"
    script.write_text(
        "\n".join(
            [
                "requires 1.2.0",
                f'load "{_script_path_text(proxy)}"',
                # Wide-field PNG proxies are already stretched. Their broad
                # Milky Way/background variation must not set the detection
                # threshold above nearly every small stellar PSF.
                "setfindstar reset -sigma=0.1 -roundness=0.20 -relax=on -radius=3",
                f"findstar -out={list_name} -maxstars={max_stars}",
                "close",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return_code, output = _run_cancellable_process(
        [str(siril), "-o", "-d", str(work_dir), "-s", str(script)],
        work_dir, cancel_check,
    )
    if return_code != 0:
        raise RuntimeError(f"Siril星点检测失败：{proxy.name}\n{output[-1200:]}")
    star_file = work_dir / list_name
    if not star_file.is_file():
        raise RuntimeError(f"Siril没有生成星表：{proxy.name}\n{output[-2000:]}")
    proxy_image = cv2.imdecode(np.fromfile(proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if proxy_image is None:
        raise RuntimeError(f"无法读取Siril星点代理：{proxy.name}")
    proxy_height = proxy_image.shape[0]
    rows = []
    for line in star_file.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line or line.startswith("#"):
            continue
        columns = line.split()
        if len(columns) < 16:
            continue
        try:
            x, y = float(columns[5]), float(columns[6])
            fwhm_x, fwhm_y = float(columns[7]), float(columns[8])
            rmse, saturated = float(columns[12]), int(columns[14])
        except ValueError:
            continue
        # On low-contrast early frames Siril can still locate real stars while
        # reporting a comparatively large PSF fit RMSE.  Keep those candidates
        # for geometric verification; RANSAC and the final reprojection error
        # remain the actual acceptance gate.
        if not (0.5 <= fwhm_x <= 18 and 0.5 <= fwhm_y <= 18) or rmse > 40.0:
            continue
        # Siril exports Dynamic PSF positions relative to the TOP LEFT, even
        # though its FITS pixel buffer uses the other orientation internally.
        # Saturated stars with a valid fitted PSF remain useful for registration.
        # https://siril.readthedocs.io/en/stable/Dynamic-PSF.html
        if np.isfinite([x, y, rmse]).all() and 0 <= x < proxy_image.shape[1] and 0 <= y < proxy_height:
            rows.append((x, y))
    # Three PSF-confirmed stars are sufficient to prove that the sky region is
    # usable.  The actual transform still requires at least six independent
    # RANSAC-filtered SIFT correspondences below, so this does not weaken the
    # geometric acceptance rule on sparse early frames.
    if len(rows) < 3:
        raise RuntimeError(f"Siril仅找到{len(rows)}个可用星点：{proxy.name}")
    return np.asarray(rows, dtype=np.float32), output


def _star_mask(shape: tuple[int, int], stars: np.ndarray, radius: int = 12) -> np.ndarray:
    mask = np.zeros(shape, dtype=np.uint8)
    for x, y in stars:
        cv2.circle(mask, (round(float(x)), round(float(y))), radius, 255, -1, cv2.LINE_AA)
    return mask


def _distributed_pairs(source: np.ndarray, target: np.ndarray, width: int, height: int, limit: int = 48) -> list[tuple[np.ndarray, np.ndarray]]:
    cells: dict[tuple[int, int], list[tuple[np.ndarray, np.ndarray]]] = {}
    for src, dst in zip(source, target):
        cell = (min(5, int(dst[0] / max(1, width) * 6)), min(3, int(dst[1] / max(1, height) * 4)))
        cells.setdefault(cell, []).append((src, dst))
    result = []
    while len(result) < limit and any(cells.values()):
        for key in sorted(cells):
            if cells[key]:
                result.append(cells[key].pop(0))
                if len(result) >= limit:
                    break
    return result


def match_star_pairs(
    meteor_proxy: Path,
    base_proxy: Path,
    meteor_stars: np.ndarray,
    base_stars: np.ndarray,
    full_scale: float,
    excluded_tracks: list[dict] | None = None,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    meteor = cv2.imdecode(np.fromfile(meteor_proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    base = cv2.imdecode(np.fromfile(base_proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if meteor is None or base is None:
        raise RuntimeError("无法读取星点代理图")
    def prepare(image: np.ndarray) -> np.ndarray:
        background = cv2.GaussianBlur(image, (0, 0), 12)
        return cv2.normalize(cv2.subtract(image, background), None, 0, 255, cv2.NORM_MINMAX)

    meteor_features, base_features = prepare(meteor), prepare(base)
    sift = cv2.SIFT_create(nfeatures=16000, contrastThreshold=0.006, edgeThreshold=15, sigma=1.2)
    # Include local star patterns, not just tiny isolated PSF islands. SIFT
    # needs their surrounding structure to distinguish near-identical stars.
    meteor_feature_mask = make_star_sky_mask(meteor.shape, meteor_stars, radius=max(20, round(min(meteor.shape) / 40)))
    base_feature_mask = make_star_sky_mask(base.shape, base_stars, radius=max(20, round(min(base.shape) / 40)))
    from pretrained_detection import constrain_alignment_star_mask
    meteor_feature_mask = constrain_alignment_star_mask(meteor_feature_mask, meteor_proxy)
    base_feature_mask = constrain_alignment_star_mask(base_feature_mask, base_proxy)
    # User-confirmed meteors are not stars and must never contribute SIFT
    # control points. Coordinates are normalized, so the sidecar remains valid
    # for RAW/JPEG/TIFF proxies of different sizes.
    for track in excluded_tracks or []:
        try:
            start = track["start_normalized"]
            end = track["end_normalized"]
            p1 = (
                round(float(start[0]) * max(1, meteor.shape[1] - 1)),
                round(float(start[1]) * max(1, meteor.shape[0] - 1)),
            )
            p2 = (
                round(float(end[0]) * max(1, meteor.shape[1] - 1)),
                round(float(end[1]) * max(1, meteor.shape[0] - 1)),
            )
            thickness = max(12, round(min(meteor.shape) * 0.025))
            cv2.line(meteor_feature_mask, p1, p2, 0, thickness, cv2.LINE_AA)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
    mk, md = sift_features(meteor_features, meteor_feature_mask, sift, algorithm="meteor-sift-v1")
    bk, bd = sift_features(base_features, base_feature_mask, sift, algorithm="meteor-sift-v1")
    if md is None or bd is None:
        raise RuntimeError("Siril星区内没有足够的可匹配特征")
    candidates = cv2.BFMatcher(cv2.NORM_L2).knnMatch(md, bd, k=2)
    good = [pair[0] for pair in candidates if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    if len(good) < 4:
        raise RuntimeError(f"仅找到{len(good)}组候选星点")
    source = mk[[m.queryIdx for m in good]]
    target = bk[[m.trainIdx for m in good]]
    transform, inliers = cv2.findHomography(source, target, cv2.USAC_MAGSAC, 2.5, maxIters=150000, confidence=0.999)
    if transform is None or inliers is None:
        raise RuntimeError("无法建立可靠星空变换")
    keep = inliers.ravel().astype(bool)
    source, target = source[keep], target[keep]
    if len(source) < 4:
        raise RuntimeError(f"稳健筛选后仅剩{len(source)}组星点")
    # Prefer matches supported by Siril's PSF star catalogue. It is a
    # validator, not the sole matcher: very faint stars may be absent from the
    # catalogue but remain valid SIFT correspondences.
    def nearest_distance(points: np.ndarray, catalogue: np.ndarray) -> np.ndarray:
        if not len(catalogue):
            return np.full(len(points), np.inf, np.float32)
        result = np.full(len(points), np.inf, np.float32)
        for start in range(0, len(catalogue), 256):
            block = catalogue[start:start + 256]
            result = np.minimum(result, np.sqrt(((points[:, None, :] - block[None, :, :]) ** 2).sum(axis=2)).min(axis=1))
        return result

    support_radius = max(10.0, min(base.shape) / 80.0)
    supported = (
        (nearest_distance(source, meteor_stars) <= support_radius)
        & (nearest_distance(target, base_stars) <= support_radius)
    )
    # Siril is a sky/PSF validator, not the sole correspondence detector. Two
    # differently processed frames may expose different subsets of faint stars;
    # in that case retain the already mask-limited, MAGSAC-consistent matches.
    # PSF support is a preference, never a destructive second acceptance gate:
    # independent edits can make the catalogues detect different faint stars.
    # Keep geometrically verified points, ordering supported ones first.
    order = np.argsort(~supported, kind="stable")
    source, target = source[order], target[order]
    # SIFT emits several orientations for the same point. These are one
    # correspondence, not independent evidence for a reliable homography.
    source, target = _unique_star_pairs(source, target)
    if len(source) < 6:
        raise RuntimeError(f"去重后仅剩{len(source)}组独立星点")
    # A homography can fit a small, repeated pattern while bending the rest of
    # a wide-field frame.  The actual camera motion in this workflow is a
    # small rigid/affine displacement.  Verify the independent MAGSAC result
    # with that simpler model *after* SIFT orientation duplicates are removed.
    # This is deliberately a separate RANSAC pass: it caught DSC04950's
    # hundreds-of-pixels false points which the first homography kept.
    affine, affine_inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=150000, confidence=0.999, refineIters=20,
    )
    if affine is None or affine_inliers is None:
        raise RuntimeError("独立仿射星点复核失败")
    projected = cv2.transform(source[:, None, :], affine)[:, 0, :]
    errors = np.linalg.norm(projected - target, axis=1)
    # RANSAC's mask can include a boundary point after its least-squares
    # refinement.  Keep the documented proxy-pixel threshold exact.
    keep = affine_inliers.ravel().astype(bool) & (errors <= 2.5)
    source, target, errors = source[keep], target[keep], errors[keep]
    if len(source) < 6:
        raise RuntimeError(f"仿射重投影复核后仅剩{len(source)}组星点")
    median_error = float(np.median(errors) / full_scale)
    distributed = _distributed_pairs(source, target, base.shape[1], base.shape[0])
    return [(src / full_scale, dst / full_scale) for src, dst in distributed], median_error


def _unique_star_pairs(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep independent correspondences in linear expected time, not O(n²)."""
    source_cells, target_cells, indices = {}, {}, []

    def occupied(point, cells):
        x, y = map(math.floor, point)
        return any(
            (point[0]-other[0])**2 + (point[1]-other[1])**2 <= 1.0
            for dx in (-1, 0, 1) for dy in (-1, 0, 1)
            for other in cells.get((x+dx, y+dy), ())
        )

    for index, (src, dst) in enumerate(zip(source, target)):
        if occupied(src, source_cells) or occupied(dst, target_cells):
            continue
        indices.append(index)
        source_cells.setdefault(tuple(map(math.floor, src)), []).append(src)
        target_cells.setdefault(tuple(map(math.floor, dst)), []).append(dst)
    return source[indices], target[indices]


def alignment_solution_quality(control_points: int, median_error: float) -> tuple[bool, bool, str]:
    """Reject exact-looking but unverified four/five-point homographies."""
    if control_points < 6:
        return False, True, f"控制点不足：可靠对齐至少需要6组，当前{control_points}组"
    if median_error > 8.0:
        return False, True, f"星点误差过大：{median_error:.2f}px，{control_points}组"
    review = median_error > 3.0
    reasons = []
    if median_error > 3.0:
        reasons.append(f"星点误差 {median_error:.2f}px")
    message = "、".join(reasons)
    return True, review, message


def ptgui_solution_sanity(project: dict) -> tuple[bool, str]:
    """Reject a numerically fitted pose that sends most of the frame away."""
    groups = project.get("imagegroups", [])
    if len(groups) != 2:
        return False, "PTGui单张工程结构异常"

    # Every independent two-image project has one fixed local coordinate
    # system.  A common absolute offset is meaningless here and was the
    # mechanism behind DSC04950 being exported with both images tilted by
    # seven degrees.  It also makes a later project look healthy when only
    # the relative difference is inspected.
    for key in ("yaw", "pitch", "roll"):
        reference_value = float(groups[0]["position"]["params"].get(key, 0.0))
        if abs(reference_value) > 0.05:
            return False, f"PTGui参考图姿态未归零：{key} {reference_value:.2f}°"

    def delta(key: str) -> float:
        base = float(groups[0]["position"]["params"].get(key, 0.0))
        source = float(groups[1]["position"]["params"].get(key, 0.0))
        return (source - base + 180.0) % 360.0 - 180.0

    yaw, pitch, roll = delta("yaw"), delta("pitch"), delta("roll")
    panorama = project.get("panoramaparams", {})
    hfov = max(1.0, float(panorama.get("hfov", 90.0)))
    vfov = max(1.0, float(panorama.get("vfov", 60.0)))
    if abs(roll) > 45.0:
        return False, f"PTGui姿态异常：相对旋转 {roll:.1f}°"
    if abs(yaw) > hfov * 0.8 + 5.0 or abs(pitch) > vfov * 0.8 + 5.0:
        return False, f"PTGui姿态超出公共画布：yaw {yaw:.1f}° / pitch {pitch:.1f}°"
    sane_points, point_message = _control_point_distribution_sanity(project.get("controlpoints", []))
    if not sane_points:
        return False, point_message
    for lens in project.get("globallenses", []):
        params = lens.get("lens", {}).get("params", {})
        distortion = max(abs(float(params.get(key, 0.0))) for key in ("a", "b", "c"))
        if distortion > 0.25:
            return False, f"PTGui镜头畸变参数失控：{distortion:.3f}"
    return True, ""


def _control_point_distribution_sanity(control_points: list[dict]) -> tuple[bool, str]:
    """Reject a CP set with a small core plus large accidental outliers.

    Coordinates in a two-image PTGui project are not residuals, so a broad
    but consistent camera move is valid.  What is unsafe is a long tail many
    times larger than its median displacement, as present in the bad 04950
    project (median 19 px, p95 330 px).
    """
    deltas = []
    for point in control_points:
        try:
            reference, source = point["0"], point["1"]
            if int(reference[0]) != 0 or int(source[0]) != 1:
                continue
            dx = float(source[2]) - float(reference[2])
            dy = float(source[3]) - float(reference[3])
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if math.isfinite(dx) and math.isfinite(dy):
            deltas.append(math.hypot(dx, dy))
    if len(deltas) < 6:
        return False, f"PTGui有效控制点不足：{len(deltas)}组"
    distances = np.asarray(deltas, np.float64)
    median = float(np.median(distances))
    p95 = float(np.percentile(distances, 95))
    permitted = max(32.0, median * 4.0 + 10.0)
    if p95 > permitted:
        return False, f"PTGui控制点分布异常：中位位移 {median:.1f}px，P95 {p95:.1f}px"
    return True, ""


def _run_cancellable_process(
    command: list[str], cwd: Path, cancel_check: CancelCheck | None = None,
) -> tuple[int, str]:
    import tempfile

    with tempfile.TemporaryFile(mode="w+b") as output_file:
        process = subprocess.Popen(
            command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=output_file, stderr=subprocess.STDOUT,
            env=external_program_environment(command[0]), start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
        )
        try:
            while True:
                try:
                    return_code = process.wait(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    if cancel_check is not None:
                        cancel_check()
        except BaseException:
            terminate_process_tree(process)
            process.wait()
            raise
        output_file.seek(0)
        output = output_file.read().decode("utf-8", errors="replace")
    return return_code, output


def _run(
    command: list[str], cwd: Path, log_file: Path,
    cancel_check: CancelCheck | None = None,
) -> str:
    return_code, output = _run_cancellable_process(command, cwd, cancel_check)
    with log_file.open("a", encoding="utf-8") as handle:
        handle.write("\n$ " + " ".join(command) + "\n" + output + "\n")
    if return_code != 0:
        raise RuntimeError(f"命令失败（{return_code}）：{Path(command[0]).name}\n{output[-1600:]}")
    return output


def _link_all_to_first_lens(project: dict) -> None:
    if not project.get("globallenses"):
        return
    project["globallenses"] = project["globallenses"][:1]
    lens = project["globallenses"][0]
    for group in project["imagegroups"]:
        group["globallens"] = 0
    lens["lens"]["optimizerflags"].update({"fov": False, "a": False, "b": False, "c": False, "fisheyefactor": False})
    lens["shift"]["optimizerflags"].update({"longside": False, "shortside": False})
    lens["shear"]["optimizerflags"].update({"hshear": False, "vshear": False})


def configure_blog_project(
    project_file: Path,
    base_points: Iterable[tuple[float, float]],
    matched: list[tuple[int, list[tuple[np.ndarray, np.ndarray]]]],
    calibration_project: Path | None = None,
    coordinate_scale: float = 1.0,
    optimize_lens: bool = False,
) -> None:
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    if len(project["imagegroups"]) < 3:
        raise RuntimeError("PTGui工程缺少对齐参考图或流星图")
    _link_all_to_first_lens(project)
    if calibration_project is not None:
        calibrated = json.loads(calibration_project.read_text(encoding="utf-8"))["project"]
        project["globallenses"] = json.loads(json.dumps(calibrated["globallenses"][:1]))
        _link_all_to_first_lens(project)
    for index, group in enumerate(project["imagegroups"]):
        flags = index >= 2
        group["position"]["optimizerflags"].update({"yaw": flags, "pitch": flags, "roll": flags})
        group["linkable"]["position"]["optimizerflags"].update({"yaw": flags, "pitch": flags, "roll": flags})
        if index < 2:
            for key in ("yaw", "pitch", "roll"):
                group["position"]["params"][key] = 0
                group["linkable"]["position"]["params"][key] = 0
    control_points = []
    for x, y in list(base_points)[:24]:
        x, y = x * coordinate_scale, y * coordinate_scale
        control_points.append({"t": 0, "0": [0, 0, round(x), round(y)], "1": [1, 0, round(x), round(y)]})
    for image_index, pairs in matched:
        for source, target in pairs:
            control_points.append({
                "t": 0,
                "0": [0, 0, round(float(target[0]) * coordinate_scale), round(float(target[1]) * coordinate_scale)],
                "1": [image_index, 0, round(float(source[0]) * coordinate_scale), round(float(source[1]) * coordinate_scale)],
            })
    project["controlpoints"] = control_points
    align = project["projectsettings"]["alignsettings"]
    align.update(
        {
            "generatecp": False,
            "optimize": True,
            "roughlyalign": True,
            "straighten": False,
            "fit": False,
            "chooseprojection": False,
            "optimizeexposure": False,
            "isprealigned": False,
        }
    )
    project["projectsettings"]["batchstitchersettings"].update({"align": True, "stitch": False, "stitchonlyifcontrolpoints": True})
    project["optimizer"]["simplemodesettings"].update(
        {"anchorimagegroup": 0, "optimizefov": False, "optimizelens": "none"}
    )
    # Use PTGui's advanced optimizer flags so the user-provided focal length
    # remains an anchor.  Letting focal length float across a very long time
    # span is under-constrained and can converge to a visually plausible but
    # physically impossible lens.
    project["optimizer"]["simplemode"] = False
    lens = project["globallenses"][0]
    lens["lens"]["optimizerflags"].update(
        {"fov": False, "a": optimize_lens, "b": optimize_lens, "c": optimize_lens, "fisheyefactor": False}
    )
    lens["shift"]["optimizerflags"].update({"longside": optimize_lens, "shortside": optimize_lens})
    # Control points are already supplied by MeteorStudio. Mark CP generation
    # complete so PTGui's batch optimizer does not add ground/border matches.
    project["autocpdone"] = True
    project["hasbeenoptimized"] = False
    project_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def transfer_proxy_solution(
    full_project_file: Path,
    proxy_project_file: Path,
    base_points: Iterable[tuple[float, float]],
    matched: list[tuple[int, list[tuple[np.ndarray, np.ndarray]]]],
) -> None:
    full_data = json.loads(full_project_file.read_text(encoding="utf-8"))
    proxy_data = json.loads(proxy_project_file.read_text(encoding="utf-8"))
    full = full_data["project"]
    proxy = proxy_data["project"]
    if len(full["imagegroups"]) != len(proxy["imagegroups"]):
        raise RuntimeError("代理工程与完整工程的图层数量不同")
    # Preserve the lens profile solved from the sky-only batch, not merely the
    # yaw/pitch/roll values.  Without a/b/c and optical-centre shift, stars near
    # the edge can miss by 5–10 pixels after the final full-resolution export.
    full["globallenses"] = json.loads(json.dumps(proxy["globallenses"][:1]))
    _link_all_to_first_lens(full)
    for index, group in enumerate(full["imagegroups"]):
        solved = proxy["imagegroups"][index]["position"]["params"]
        for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
            target.update({key: solved[key] for key in ("yaw", "pitch", "roll")})
        group["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
        group["linkable"]["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
    control_points = []
    for x, y in list(base_points)[:24]:
        control_points.append({"t": 0, "0": [0, 0, round(x), round(y)], "1": [1, 0, round(x), round(y)]})
    for image_index, pairs in matched:
        for source, target in pairs:
            control_points.append({
                "t": 0,
                "0": [0, 0, round(float(target[0])), round(float(target[1]))],
                "1": [image_index, 0, round(float(source[0])), round(float(source[1]))],
            })
    full["controlpoints"] = control_points
    full["autocpdone"] = True
    full["hasbeenoptimized"] = True
    full["projectsettings"]["alignsettings"].update({"generatecp": False, "optimize": False, "optimizeexposure": False})
    full["projectsettings"]["batchstitchersettings"].update({"align": False, "stitch": False})
    full_project_file.write_text(json.dumps(full_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def _materialize_pair_template(template: dict, files: tuple[Path, Path], sizes, target: Path) -> None:
    """Clone PTGui's fresh two-image project with metadata for the actual pair."""
    data = copy.deepcopy(template)
    groups = data["project"]["imagegroups"]
    for path, expected, group in zip(files, sizes, groups):
        record = group["images"][0]
        if Path(record["filename"]) == path:
            if list(expected) != group["size"]:
                raise ValueError(f"{path.name}：PTGui 工程尺寸与星点坐标尺寸不一致")
            continue
        stat = path.stat()
        with Image.open(path) as image:
            if image.size != expected or image.getexif().get(274, 1) not in (None, 1):
                raise ValueError(f"{path.name}：照片尺寸或方向与星点坐标不一致")
            profile = image.info.get("icc_profile") or b""
            channels = len(image.getbands())
            bits = image.tag_v2.get(258) if image.format == "TIFF" else None
            sample_bits = bits[0] if isinstance(bits, tuple) and bits else bits
            precision = ("f32" if image.mode == "F" else
                         "u16" if image.mode.startswith("I;16") or sample_bits == 16 else "u8")
        profile_id = hashlib.md5(profile, usedforsecurity=False).hexdigest() if profile else None
        assets = data.setdefault("assets", [])
        if profile_id and not any(asset.get("id") == profile_id for asset in assets):
            encoded = base64.b64encode(profile).decode("ascii")
            assets.append({"id": profile_id, "contenttype": "application/vnd.iccprofile",
                           "size": len(profile), "encodedsize": len(encoded), "data": encoded})
        group["size"] = list(expected)
        record["filename"] = str(path)
        record["metadata"] = {"filetimestamp": int(stat.st_mtime), "filesize": stat.st_size,
                              "pixelformat": {"datatype": precision, "channels": channels},
                              "iccprofile": profile_id}
        record["photometric"]["whitepoint"] = None
        for position in (group["position"], group["linkable"]["position"]):
            position["params"].update({"yaw": 0, "pitch": 0, "roll": 0})
    project = data["project"]
    project["controlpoints"] = []
    project["hasbeenoptimized"] = project["autocpdone"] = False
    target.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def configure_single_star_project(
    project_file: Path,
    pairs: list[tuple[np.ndarray, np.ndarray]],
    base_lens: ImageLensInfo,
    meteor_lens: ImageLensInfo,
    image_width: int,
    image_height: int,
    initial_position: dict[str, float] | None = None,
    panorama_projection: str = "rectilinear",
    canvas_scale: float = 1.0,
) -> None:
    """Configure one base + one meteor project using sky-only control points."""
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    if len(project["imagegroups"]) != 2:
        raise RuntimeError("单张PTGui工程必须包含对齐参考图和一张流星图")
    _set_independent_lenses(
        project,
        [base_lens, meteor_lens],
        image_width,
        image_height,
        # A single base/source pair does not constrain lens distortion safely.
        # Even dozens of accurate star correspondences can trade yaw/pitch for
        # extreme a/b/c values and produce a low CP error but a visibly folded
        # frame. EXIF fixes the physical lens; solve orientation only.
        optimize_distortion=False,
        panorama_projection=panorama_projection,
        canvas_scale=canvas_scale,
    )
    for index, group in enumerate(project["imagegroups"]):
        movable = index == 1
        group["position"]["optimizerflags"].update({"yaw": movable, "pitch": movable, "roll": movable})
        group["linkable"]["position"]["optimizerflags"].update({"yaw": movable, "pitch": movable, "roll": movable})
        if index == 0:
            for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
                target.update({"yaw": 0, "pitch": 0, "roll": 0})
        elif initial_position is not None:
            for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
                target.update({key: float(initial_position[key]) for key in ("yaw", "pitch", "roll")})
    project["controlpoints"] = [
        {
            "t": 0,
            "0": [0, 0, round(float(target[0])), round(float(target[1]))],
            "1": [1, 0, round(float(source[0])), round(float(source[1]))],
        }
        for source, target in pairs
    ]
    project["projectsettings"]["alignsettings"].update(
        {
            # Manual/fallback projects carry only our verified points. The
            # batch-only override below enables PTGui's alignment command;
            # its output is rejected if it changes the control-point count.
            "generatecp": False,
            "optimize": True,
            "roughlyalign": initial_position is None,
            "straighten": False,
            "fit": False,
            "chooseprojection": False,
            "optimizeexposure": False,
            "isprealigned": initial_position is not None,
        }
    )
    project["projectsettings"]["batchstitchersettings"].update(
        {"align": True, "stitch": False, "stitchonlyifcontrolpoints": True}
    )
    project["optimizer"]["simplemodesettings"].update(
        {"anchorimagegroup": 0, "optimizefov": False, "optimizelens": "none"}
    )
    project["optimizer"]["simplemode"] = False
    project["autocpdone"] = True
    project["hasbeenoptimized"] = False
    project_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def _relative_pose(reference: dict, source: dict) -> dict[str, float]:
    """Return PTGui angles as an increment in the reference image's frame."""
    return {
        key: (float(source.get(key, 0.0)) - float(reference.get(key, 0.0)) + 180.0) % 360.0 - 180.0
        for key in ("yaw", "pitch", "roll")
    }


def normalize_single_solution_pose(project_file: Path) -> None:
    """Anchor a solved two-image PTS without changing its relative result.

    PTGui occasionally writes a common non-zero pose to both groups despite an
    anchored optimizer setting.  That shared offset is arbitrary for an
    independent project and changes the output canvas, so normalize it before
    sanity checking and before transferring to the original-resolution PTS.
    """
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    groups = project.get("imagegroups", [])
    if len(groups) != 2:
        raise RuntimeError("单张PTGui工程结构不一致")
    relative = _relative_pose(
        groups[0]["position"]["params"], groups[1]["position"]["params"],
    )
    for index, group in enumerate(groups):
        solved = {key: 0.0 for key in ("yaw", "pitch", "roll")} if index == 0 else relative
        for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
            target.update(solved)
    project_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def transfer_single_solution(full_project_file: Path, proxy_project_file: Path) -> None:
    full_data = json.loads(full_project_file.read_text(encoding="utf-8"))
    proxy = json.loads(proxy_project_file.read_text(encoding="utf-8"))["project"]
    full = full_data["project"]
    if len(full["imagegroups"]) != 2 or len(proxy["imagegroups"]) != 2:
        raise RuntimeError("单张代理工程与原图工程结构不一致")
    full["globallenses"] = json.loads(json.dumps(proxy["globallenses"]))
    relative = _relative_pose(
        proxy["imagegroups"][0]["position"]["params"], proxy["imagegroups"][1]["position"]["params"],
    )

    for index, group in enumerate(full["imagegroups"]):
        group["globallens"] = int(proxy["imagegroups"][index].get("globallens", index))
        solved = {key: 0.0 for key in ("yaw", "pitch", "roll")} if index == 0 else relative
        for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
            target.update(solved)
        group["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
        group["linkable"]["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
    full["controlpoints"] = json.loads(json.dumps(proxy["controlpoints"]))
    full["autocpdone"] = True
    full["hasbeenoptimized"] = True
    full["projectsettings"]["alignsettings"].update({"generatecp": False, "optimize": False, "optimizeexposure": False})
    full["projectsettings"]["batchstitchersettings"].update({"align": False, "stitch": False})
    full_project_file.write_text(json.dumps(full_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def validate_exported_alignment(base: Path, aligned: Path, *, strict_star_residual: bool = False) -> tuple[bool, str]:
    """Check that an exported layer still occupies the reference canvas.

    This intentionally uses a fresh, low-resolution star-feature solve rather
    than PTGui's optimizer state.  A corrupt projection can have a small CP
    residual yet move a corner by a thousand pixels; the compositing workspace
    must then receive the original source and a clear review status.
    """
    try:
        base_rgb, aligned_rgb = _read_rgb8(base), _read_rgb8(aligned)
    except (OSError, ValueError, RuntimeError, tifffile.TiffFileError) as exc:
        return False, f"导出对齐复核无法读取图像：{exc}"
    height, width = base_rgb.shape[:2]
    if aligned_rgb.shape[:2] != (height, width):
        return False, f"导出图层尺寸异常：{aligned_rgb.shape[1]}×{aligned_rgb.shape[0]}，应为{width}×{height}"
    max_side = 1600
    scale = min(1.0, max_side / max(width, height))
    preview_size = (max(64, round(width * scale)), max(64, round(height * scale)))
    def features(rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(cv2.resize(rgb, preview_size, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
        return cv2.normalize(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 10)), None, 0, 255, cv2.NORM_MINMAX)
    try:
        base_keypoints, base_descriptors = cv2.SIFT_create(
            nfeatures=12000, contrastThreshold=0.006, edgeThreshold=15, sigma=1.2,
        ).detectAndCompute(features(base_rgb), None)
        aligned_keypoints, aligned_descriptors = cv2.SIFT_create(
            nfeatures=12000, contrastThreshold=0.006, edgeThreshold=15, sigma=1.2,
        ).detectAndCompute(features(aligned_rgb), None)
        if base_descriptors is None or aligned_descriptors is None:
            return False, "导出对齐复核未找到足够星点"
        candidates = cv2.BFMatcher(cv2.NORM_L2).knnMatch(aligned_descriptors, base_descriptors, k=2)
        good = [pair[0] for pair in candidates if len(pair) == 2 and pair[0].distance < 0.72 * pair[1].distance]
        if len(good) < 8:
            return False, f"导出对齐复核匹配不足：{len(good)}组"
        source = np.float32([aligned_keypoints[item.queryIdx].pt for item in good])
        target = np.float32([base_keypoints[item.trainIdx].pt for item in good])
        direct_errors = np.linalg.norm(source - target, axis=1) / scale
        median_star_error = float(np.median(direct_errors))
        p90_star_error = float(np.percentile(direct_errors, 90))
        affine, inliers = cv2.estimateAffinePartial2D(
            source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5,
            maxIters=150000, confidence=0.999, refineIters=20,
        )
    except cv2.error as exc:
        return False, f"导出对齐复核失败：{exc}"
    if affine is None or inliers is None or int(inliers.sum()) < 8:
        return False, "导出对齐复核没有足够一致星点"
    corners = np.float32([
        [0, 0], [preview_size[0] - 1, 0],
        [preview_size[0] - 1, preview_size[1] - 1], [0, preview_size[1] - 1],
    ])
    projected = cv2.transform(corners[:, None, :], affine)[:, 0, :]
    displacement = float(np.linalg.norm(projected - corners, axis=1).max() / scale)
    rotation = abs(math.degrees(math.atan2(float(affine[1, 0]), float(affine[0, 0]))))
    if displacement > 50.0 or rotation > 1.0:
        return False, f"导出对齐异常：角点位移 {displacement:.1f}px，旋转 {rotation:.2f}°"
    if strict_star_residual and (median_star_error > 5.0 or p90_star_error > 10.0):
        return False, f"导出星点残差过大：中位 {median_star_error:.1f}px，90分位 {p90_star_error:.1f}px"
    return True, (f"导出对齐复核通过：角点位移 {displacement:.1f}px，旋转 {rotation:.2f}°；"
                  f"独立星点残差中位 {median_star_error:.1f}px，90分位 {p90_star_error:.1f}px")


def configure_layer_export(
    project_file: Path, output_base: Path, *, export_reference: bool = True,
) -> None:
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    project["outputcomponents"].update({"ldrpanorama": False, "ldrlayers": True, "ldrblendplanes": False})
    if not export_reference:
        for image in project["imagegroups"][0].get("images", []):
            image["include"] = False
            image["includeinpreview"] = False
    project["panoramaparams"]["outputfile"] = str(output_base)
    project["panoramaparams"]["fileformat"] = "tiff"
    # These are short-lived editable layers, not the final delivery files.
    # Deflate is especially expensive on noisy night photographs and can even
    # make them larger than the raw pixel stream.  An uncompressed 16-bit TIFF
    # is still lossless, opens faster, and removes a long CPU-bound step from
    # every independently aligned photograph.
    project["panoramaparams"]["tiffparams"].update({"datatype": "u16", "compression": "none", "alphatype": "unassociated"})
    project["panoramaparams"]["outputcrop"] = [0, 0, 1, 1]
    project["projectsettings"]["alignsettings"].update({"generatecp": False, "optimize": False, "optimizeexposure": False})
    project["projectsettings"]["batchstitchersettings"].update({"align": False, "stitch": True, "stitchonlyifcontrolpoints": True})
    project_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def _set_independent_lenses(
    project: dict,
    lens_infos: list[ImageLensInfo],
    image_width: int,
    image_height: int,
    optimize_distortion: bool = False,
    panorama_projection: str = "rectilinear",
    canvas_scale: float = 1.0,
) -> None:
    if len(project.get("imagegroups", [])) != len(lens_infos):
        raise RuntimeError("镜头信息数量与PTGui图层数量不一致")
    existing = project.get("globallenses") or []
    if not existing:
        raise RuntimeError("PTGui工程缺少镜头模型")
    templates = []
    for index, info in enumerate(lens_infos):
        source = existing[min(index, len(existing) - 1)]
        lens_group = json.loads(json.dumps(source))
        params = lens_group["lens"]["params"]
        params.update(
            {
                "projection": "rectilinear",
                "focallength": float(info.focal_length),
                "sensordiagonal": float(info.sensor_diagonal),
            }
        )
        flags = lens_group["lens"]["optimizerflags"]
        flags.update(
            {
                "fov": False,
                "a": bool(optimize_distortion and index > 0),
                "b": bool(optimize_distortion and index > 0),
                "c": bool(optimize_distortion and index > 0),
                "fisheyefactor": False,
            }
        )
        lens_group["shift"]["optimizerflags"].update({"longside": False, "shortside": False})
        lens_group["shear"]["optimizerflags"].update({"hshear": False, "vshear": False})
        templates.append(lens_group)
        project["imagegroups"][index]["globallens"] = index
    project["globallenses"] = templates
    base_lens = lens_infos[0]
    aspect = image_width / max(1, image_height)
    sensor_height = base_lens.sensor_diagonal / math.sqrt(aspect * aspect + 1.0)
    sensor_width = sensor_height * aspect
    hfov = math.degrees(2.0 * math.atan(sensor_width / (2.0 * base_lens.focal_length)))
    vfov = math.degrees(2.0 * math.atan(sensor_height / (2.0 * base_lens.focal_length)))
    projection = panorama_projection if panorama_projection in PANORAMA_PROJECTIONS else "rectilinear"
    scale = float(np.clip(canvas_scale, 1.0, 1.8))
    maximum_hfov = 165.0 if projection == "rectilinear" else (300.0 if projection == "stereographic" else 360.0)
    maximum_vfov = 165.0 if projection in {"rectilinear", "stereographic"} else 175.0
    project["panoramaparams"].update({
        "projection": projection,
        "hfov": min(maximum_hfov, hfov * scale),
        "vfov": min(maximum_vfov, vfov * scale),
        "outputcrop": [0, 0, 1, 1],
    })
    project["outputsize"].update({"mode": "relative", "fractionofoptimumsize": 1})


def configure_input_lenses(
    project_file: Path,
    lens_infos: list[ImageLensInfo],
    image_width: int,
    image_height: int,
    panorama_projection: str = "rectilinear",
    canvas_scale: float = 1.0,
) -> None:
    data = json.loads(project_file.read_text(encoding="utf-8"))
    project = data["project"]
    _set_independent_lenses(
        project, lens_infos, image_width, image_height, optimize_distortion=False,
        panorama_projection=panorama_projection, canvas_scale=canvas_scale,
    )
    project_file.write_text(json.dumps(data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


def configure_input_lens(
    project_file: Path,
    focal_length: float,
    sensor_diagonal: float,
    image_width: int,
    image_height: int,
) -> None:
    """Backward-compatible wrapper; new code should pass per-image lens data."""
    data = json.loads(project_file.read_text(encoding="utf-8"))
    count = len(data["project"].get("imagegroups", []))
    info = ImageLensInfo(float(focal_length), float(sensor_diagonal), None, "兼容参数")
    configure_input_lenses(project_file, [info] * count, image_width, image_height)


def _distributed_base_points(stars: np.ndarray, scale: float, width: int, height: int) -> list[tuple[float, float]]:
    full = stars / scale
    pairs = _distributed_pairs(full, full, width, height, limit=24)
    return [(float(dst[0]), float(dst[1])) for _, dst in pairs]


def run_alignment_pipeline(
    base: Path,
    meteor_files: list[Path],
    output_root: Path,
    ptgui: Path,
    siril: Path,
    progress: Progress | None = None,
    sky_fraction: float | None = None,
    focal_length: float = 14.0,
    sensor_diagonal: float = 43.2666,
    export_layers: bool = True,
    laboratory: bool = False,
    panorama_projection: str = "rectilinear",
    canvas_scale: float = 1.0,
    cancel_check: CancelCheck | None = None,
    confirmed_tracks_by_file: dict[str, list[dict]] | None = None,
    reference_focal_length: float | None = None,
    item_progress: Callable[[int, AlignmentItem], None] | None = None,
    screening_handoff: dict | None = None,
    exact_directory: bool = False,
    local_projection: bool = False,
    reference_lens: ImageLensInfo | None = None,
) -> AlignmentResult:
    if not base.is_file() or not meteor_files:
        raise ValueError("请选择对齐参考图和至少一张流星原图")
    if oversized_panorama_reference(base):
        raise ValueError("这是超大 PTGui 银拱底图；请在银拱对齐入口同时选择原 PTGui 工程与底图")
    names: set[str] = set()
    for source in meteor_files:
        if source.stem.casefold() in names:
            raise ValueError(f"同名素材会覆盖控制点工程：{source.name}。请将不同格式放入独立输入文件夹。")
        names.add(source.stem.casefold())
        if not source.is_file():
            raise FileNotFoundError(source)
        if output_root.resolve() == source.parent.resolve():
            raise ValueError("输出目录必须与流星原片目录分开")
    if output_root.resolve() == base.parent.resolve():
        raise ValueError("输出目录必须与参考原片目录分开")
    ptgui = software_program_path("ptgui", ptgui).absolute()
    siril = software_program_path("siril", siril).absolute()
    for executable, label in ((ptgui, "PTGui"), (siril, "Siril")):
        if not executable.is_file():
            raise FileNotFoundError(f"找不到{label}：{executable}")
    if panorama_projection not in PANORAMA_PROJECTIONS:
        raise ValueError(f"不支持的实验投影：{panorama_projection}")
    canvas_scale = float(np.clip(canvas_scale, 1.0, 1.8))
    output_root.mkdir(parents=True, exist_ok=True)
    task_name = (
        f"MeteorStudio_PTGui_Lab_{panorama_projection}_{round(canvas_scale * 100)}"
        if laboratory else "MeteorStudio_PTGui"
    )
    task_name += "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if exact_directory:
        if any(output_root.iterdir()):
            raise ValueError("对齐结果文件夹须为空。")
        task_dir = output_root
    else:
        task_dir = output_root / task_name
        counter = 2
        while task_dir.exists():
            task_dir = output_root / f"{task_name}_v{counter}"
            counter += 1
    proxy_dir = task_dir / "cache" / "sky_proxies"
    mask_dir = task_dir / "cache" / "sky_masks"
    ptgui_proxy_dir = task_dir / "cache" / "ptgui_full_proxies"
    raw_input_dir = task_dir / "cache" / "raw16_inputs"
    siril_dir = task_dir / "cache" / "siril_stars"
    layer_dir = task_dir / "aligned_layers"
    reference_dir = task_dir / "aligned_reference"
    project_dir = task_dir / "ptgui_project"
    for folder in (proxy_dir, mask_dir, ptgui_proxy_dir, raw_input_dir, siril_dir, layer_dir, reference_dir, project_dir):
        folder.mkdir(parents=True, exist_ok=True)
    log_file = task_dir / "pipeline.log"
    manifest_file = task_dir / "alignment_manifest.json"
    scale = 0.25
    report = progress or (lambda _value, _text: None)

    def notify(value: float, text: str) -> None:
        if cancel_check is not None:
            cancel_check()
        report(value, text)
    base_lens = reference_lens or read_lens_info(
        base,
        focal_length if reference_focal_length is None else reference_focal_length,
        sensor_diagonal,
    )
    if reference_focal_length is not None and base_lens.source.startswith("兜底值"):
        base_lens = ImageLensInfo(
            float(reference_focal_length), base_lens.sensor_diagonal,
            base_lens.equivalent_35mm, "用户填写（参考图EXIF缺失）",
        )
    notify(1, f"生成对齐参考图星点代理（{base_lens.focal_length:.1f}mm，{base_lens.source}）…")
    base_proxy = proxy_dir / "base_sky.png"
    # Automatic mode always examines the full frame. A non-None value remains
    # available only for callers explicitly requesting the legacy safety cap.
    from pretrained_detection import filter_alignment_stars, constrain_alignment_star_mask, sky_configured
    from night_sky import resize_long_edge
    from sky_sequence import AlignmentSkySequence
    extractor = extractor_identity(siril)
    decode_lock = threading.Lock()
    sky_sequence = None
    photo_sequence = list(dict.fromkeys((base, *meteor_files)))
    if sky_fraction is None and len(photo_sequence) >= 3 and sky_configured():
        indices = np.linspace(0, len(photo_sequence) - 1, min(5, len(photo_sequence)), dtype=int)
        sample_images = []
        for index in indices:
            if cancel_check is not None:
                cancel_check()
            try:
                image = _read_rgb8(photo_sequence[index])
                sample_images.append(resize_long_edge(image, 640))
                del image
            except (ValueError, OSError, cv2.error):
                break
        if len(sample_images) == len(indices):
            sky_sequence = AlignmentSkySequence(sample_images, cancel_check)
    proxy_spec = ("meteor-sky-v2", scale, sky_fraction, sky_sequence.identity if sky_sequence else None)

    def prepare_stars(path, name, stars_dir):
        proxy = proxy_dir / f"{name}_sky.png"
        semantic = proxy.with_name(proxy.stem + "_semantic_sky.png")
        mask_path = mask_dir / f"{name}_sky_mask.png"
        ptgui_proxy = ptgui_proxy_dir / f"{name}_sky_full.jpg"

        def extract():
            with decode_lock:
                if cancel_check is not None:
                    cancel_check()
                rgb = _read_rgb8(path)
                size = make_sky_proxy(path, proxy, scale, sky_fraction, rgb=rgb, sky_sequence=sky_sequence)
            stars, log = siril_find_stars(siril, proxy, stars_dir, name, cancel_check=cancel_check)
            shape = cv2.imdecode(np.fromfile(proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if shape is None:
                raise RuntimeError("无法读取星点代理")
            stars = filter_alignment_stars(filter_sky_stars(stars, shape.shape), proxy)
            sky_mask = constrain_alignment_star_mask(make_star_sky_mask(shape.shape, stars), proxy)
            cv2.imencode(".png", sky_mask)[1].tofile(mask_path)
            with decode_lock:
                if cancel_check is not None:
                    cancel_check()
                make_ptgui_sky_proxy(path, ptgui_proxy, sky_mask, rgb=rgb)
            from pretrained_detection import skyseg_last_call_status

            sky_status = skyseg_last_call_status() or {}
            return stars, {"size": size, "log": log, "cacheable": sky_status.get("source") != "fallback"}

        stars, meta, hit = catalogue(path, extractor, proxy_spec,
                                      (proxy, semantic, mask_path, ptgui_proxy), extract, cancel_check)
        sky_mask = cv2.imdecode(np.fromfile(mask_path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        return proxy, ptgui_proxy, tuple(meta["size"]), stars, sky_mask, meta["log"], hit

    reference_name = "base" if "base" not in names else "__alignment_reference"
    while reference_name in names:
        reference_name += "_"
    base_proxy, base_ptgui_proxy, (base_width, base_height), base_stars, base_sky_mask, siril_log, base_hit = (
        prepare_stars(base, reference_name, siril_dir))
    if base_hit:
        siril_log += "\n复用对齐参考图星表"
    items: list[AlignmentItem] = []
    matched: list[tuple[int, list[tuple[np.ndarray, np.ndarray]]]] = []
    accepted: list[Path] = []
    accepted_proxies: list[Path] = []
    accepted_lenses: list[ImageLensInfo] = []

    def prepare_one(sequence: int, source: Path):
        track_lookup = confirmed_tracks_by_file or {}
        source_tracks = list(
            track_lookup.get(source.name.casefold())
            or track_lookup.get(source.stem.casefold())
            or []
        )
        item = AlignmentItem(str(source), confirmed_tracks=source_tracks)
        reviews = screening_handoff.get("reviews", {}) if screening_handoff else {}
        source_review = reviews.get(str(source.resolve())) or reviews.get(str(source))
        if isinstance(source_review, dict):
            item.aligned_review = project_screening_review(source_review, [], 1, 1)
        try:
            lens_info = read_lens_info(source, focal_length, sensor_diagonal)
            item.focal_length = lens_info.focal_length
            item.focal_source = lens_info.source
            proxy, ptgui_proxy, (width, height), stars, sky_mask, star_log, cache_hit = prepare_stars(
                source, source.stem, siril_dir / source.stem)
            item.source_size = (width, height)
            item.sky_coverage = float(np.count_nonzero(sky_mask) / sky_mask.size)
            pairs, median_error = match_star_pairs(
                proxy, base_proxy, stars, base_stars, scale,
                excluded_tracks=source_tracks,
            )
            item.control_points = len(pairs)
            item.median_error = median_error
            item.aligned_tracks = project_confirmed_tracks(
                source_tracks, pairs, width, height, base_width, base_height,
            )
            if isinstance(source_review, dict):
                item.aligned_review = project_screening_review(source_review, pairs, width, height, base_width, base_height)
            accepted_solution, needs_review, quality_message = alignment_solution_quality(
                len(pairs), median_error,
            )
            if not accepted_solution:
                raise RuntimeError(quality_message)
            # A 3–8 px solution is still valuable as a basic placement, but it
            # should never be presented as production-ready.  Export it through
            # the same independent PTGui path and let the user fine-tune from
            # that starting point instead of beginning again from zero.
            if needs_review:
                item.status = "需复查"
                item.message = f"已保留基础对齐；{quality_message}，建议100%检查后微调"
            else:
                item.status = "可对齐"
            lens_note = f"焦距 {lens_info.focal_length:.1f}mm（{lens_info.source}），自动星点有效区 {item.sky_coverage * 100:.1f}%"
            item.message = f"{item.message}；{lens_note}" if item.message else lens_note
            if source_tracks:
                track_note = f"已继承筛选确认流星 {len(source_tracks)} 条，并从星点控制区排除"
                item.message = f"{item.message}；{track_note}"
            if cache_hit:
                item.message += "；复用星表与星点代理"
            return item, ptgui_proxy, lens_info, pairs, star_log
        except Exception as exc:
            if cancel_check is not None:
                cancel_check()
            item.status = "需处理"
            item.message = str(exc)
            return item, None, None, None, ""

    prepared = [None] * len(meteor_files)
    # Tiny batches are faster serially on measured 8K inputs because two
    # concurrent SIFT jobs contend for memory bandwidth. Larger batches can
    # overlap Siril I/O with the next photograph's preparation.
    workers = 1 if len(meteor_files) < 5 else 2
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="alignment-stars") as pool:
        futures = {pool.submit(prepare_one, index, source): index - 1
                   for index, source in enumerate(meteor_files, start=1)}
        for completed, future in enumerate(as_completed(futures), start=1):
            if cancel_check is not None:
                cancel_check()
            index = futures[future]
            prepared[index] = future.result()
            item = prepared[index][0]
            if item_progress is not None:
                item_progress(index, item)
            notify(4 + completed / len(meteor_files) * 45,
                   f"星点分析 {completed}/{len(meteor_files)}：{Path(item.source).name} · {item.status}")
            manifest_file.write_text(json.dumps({"items": [asdict(row[0]) for row in prepared if row is not None]}, ensure_ascii=False, indent=2), encoding="utf-8")
    for item, proxy, lens_info, pairs, star_log in prepared:
        items.append(item)
        siril_log += "\n" + star_log
        if proxy is None:
            continue
        source = Path(item.source)
        item.layer_index = len(accepted) + 2
        accepted.append(source)
        accepted_proxies.append(proxy)
        accepted_lenses.append(lens_info)
        matched.append((item.layer_index, pairs))
    if not accepted:
        for item in items:
            if export_layers:
                item.status = "已输出（原始状态）"
                item.output_layer = item.source
                item.output_size = item.source_size
                item.message = (item.message + "；" if item.message else "") + "自动对齐无法建立，已保留原始素材供手动放置"
        result = AlignmentResult(
            str(task_dir), "", str(base), None, items, str(log_file),
            siril_log.splitlines()[1] if len(siril_log.splitlines()) > 1 else "Siril",
            str(ptgui), str(siril), laboratory, panorama_projection, canvas_scale,
            screening_handoff, (base_width, base_height),
        )
        manifest_file.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
        notify(100, "无可靠对齐；已保留原始状态" if export_layers else "未生成可靠控制点，请查看逐张失败原因")
        return result
    notify(52, "按每张EXIF焦距创建独立镜头模型…")
    sky_projects = project_dir / "sky_projects"
    ready_projects = project_dir / "ready_projects"
    sky_projects.mkdir(exist_ok=True)
    ready_projects.mkdir(exist_ok=True)
    # With the normal rectilinear 100% canvas, PTGui's reference layer has the
    # same geometry as the selected reference photograph. Reuse that read-only
    # input directly instead of rendering an identical 16-bit RGBA TIFF. Lab
    # projections still need one rendered reference because their canvas and
    # projection genuinely differ.
    reuse_input_reference = (
        not laboratory and panorama_projection == "rectilinear"
        and abs(canvas_scale - 1.0) < 1e-9
    )
    local_projection = bool(local_projection and reuse_input_reference and export_layers)
    base_layer = str(base) if reuse_input_reference and base.suffix.lower() not in RAW_SUFFIXES else None
    duplicate_layer = None
    first_ready_project: Path | None = None
    pair_template = None
    ptgui_base = None
    source_indexes = {str(path): index for index, path in enumerate(meteor_files)}
    previous_position: dict[str, float] | None = None
    by_source = {item.source: item for item in items}
    for index, (source, proxy, source_lens, (_old_layer_index, pairs)) in enumerate(
        zip(accepted, accepted_proxies, accepted_lenses, matched), start=1
    ):
        item = by_source[str(source)]
        needs_review = item.status == "需复查"
        ready_project = None
        try:
            item_started = time.perf_counter()
            notify(58 + index / len(accepted) * 34, f"PTGui优化位置 {index}/{len(accepted)}：{source.name}")
            if ptgui_base is None:
                ptgui_base = _ptgui_input(base, raw_input_dir / "reference")
                if ptgui_base == base and any(base.resolve() == p.resolve() for p in accepted):
                    # The recommended middle frame can also contain a meteor.
                    # Two separate filenames keep both PTGui image groups intact.
                    copy_dir = raw_input_dir / "reference"
                    copy_dir.mkdir(parents=True, exist_ok=True)
                    ptgui_base = copy_dir / base.name
                    shutil.copy2(base, ptgui_base)
            ptgui_source = _ptgui_input(source, raw_input_dir / "sources")
            # Deliver a real-source, control-point-bearing project even when
            # PTGui's batch optimizer cannot produce a solved pose.
            ready_project = ready_projects / f"{source.stem}_READY.pts"
            geometry = ((base_width, base_height), item.source_size)
            if pair_template is None:
                _run([str(ptgui), "-createproject", str(ptgui_base), str(ptgui_source),
                      "-output", str(ready_project)], project_dir, log_file, cancel_check)
                candidate = json.loads(ready_project.read_text(encoding="utf-8-sig"))
                groups = candidate["project"]["imagegroups"]
                if (len(groups) != 2 or any(len(group["images"]) != 1 for group in groups)):
                    raise ValueError("PTGui 未生成含参考图及流星图的双图工程")
                for group, path, size in zip(groups, (ptgui_base, ptgui_source), geometry):
                    record = group["images"][0]
                    stored = (ready_project.parent / record["filename"]).resolve()
                    # PTGui builds may make the freshly created filenames
                    # relative to the supplied working directory.
                    if stored != path.resolve() and (project_dir / record["filename"]).resolve() != path.resolve():
                        raise ValueError(f"PTGui 改变了照片顺序：{path.name}")
                    if group["size"] != list(size):
                        raise ValueError(f"{path.name}：PTGui 工程尺寸与星点坐标尺寸不一致")
                    record["filename"] = str(path)
                pair_template = candidate
            _materialize_pair_template(pair_template, (ptgui_base, ptgui_source), geometry, ready_project)
            configure_single_star_project(
                ready_project, pairs, base_lens, source_lens, base_width, base_height,
                initial_position=previous_position if needs_review else None,
                panorama_projection=panorama_projection, canvas_scale=canvas_scale,
            )
            first_ready_project = first_ready_project or ready_project
            solve_pairs = pairs
            held_out = []
            if local_projection and item.confirmed_tracks and not needs_review and len(pairs) >= 32:
                # Leave out spatially interleaved, previously matched stars.
                # They are never added to the project used by the optimizer.
                ordered = sorted(pairs, key=lambda pair: (float(pair[1][1]), float(pair[1][0])))
                held_out = ordered[::4]
                solve_pairs = [pair for index, pair in enumerate(ordered) if index % 4]
            sky_project = sky_projects / f"{source.stem}_sky.pts"
            _materialize_pair_template(pair_template, (base_ptgui_proxy, proxy), geometry, sky_project)
            configure_single_star_project(
                sky_project, solve_pairs, base_lens, source_lens, base_width, base_height,
                initial_position=previous_position if needs_review else None,
                panorama_projection=panorama_projection, canvas_scale=canvas_scale,
            )
            # PTGui's batch align gate requires generatecp=True even when
            # autocpdone is already set and verified control points exist.
            # Keep stitch=False: no temporary panorama is needed. Reject any
            # points PTGui adds before the solved pose reaches the real inputs.
            sky_data = json.loads(sky_project.read_text(encoding="utf-8"))
            sky_settings = sky_data["project"]
            verified_points = json.loads(json.dumps(sky_settings["controlpoints"]))
            sky_settings["projectsettings"]["alignsettings"]["generatecp"] = True
            sky_project.write_text(json.dumps(sky_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
            _run([str(ptgui), "-stitchnogui", str(sky_project)], project_dir, log_file, cancel_check)
            deadline = time.monotonic() + 20
            optimized = None
            while time.monotonic() < deadline:
                if cancel_check is not None:
                    cancel_check()
                try:
                    candidate = json.loads(sky_project.read_text(encoding="utf-8"))["project"]
                    if candidate.get("hasbeenoptimized"):
                        optimized = candidate
                        break
                except (OSError, json.JSONDecodeError):
                    pass  # PTGui may be replacing the project file now.
                time.sleep(0.1)
            if optimized is not None:
                normalize_single_solution_pose(sky_project)
                optimized = json.loads(sky_project.read_text(encoding="utf-8"))["project"]
            if optimized is None or not optimized.get("hasbeenoptimized"):
                raise RuntimeError(
                    "PTGui批处理已退出，但单张工程没有完成优化；请打开本张星点工程检查PTGui批处理状态并手动优化"
                )
            source_sky_mask = cv2.imdecode(np.fromfile(mask_dir / f"{source.stem}_sky_mask.png", dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if source_sky_mask is None:
                raise RuntimeError("缺少当前素材星区蒙版")
            added_points = _retain_verified_points(optimized, verified_points,
                                                   (base_sky_mask, source_sky_mask), scale)
            if added_points:
                optimized_data = json.loads(sky_project.read_text(encoding="utf-8"))
                optimized_data["project"] = optimized
                sky_project.write_text(json.dumps(optimized_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
                item.message += f"；PTGui另加{added_points}个点已从输出工程清除，保留全部已验证控制点"
            sane, sanity_message = ptgui_solution_sanity(optimized)
            if not sane:
                raise RuntimeError(sanity_message)
            # A rounded EXIF focal length may leave a consistent 1–5% scale
            # error even with a good orientation solve. Try one bounded source
            # FOV refinement; keep the fixed-lens project as the fallback.
            fixed_project = sky_project
            fov_project = sky_projects / f"{source.stem}_fov.pts"
            fov_data = json.loads(fixed_project.read_text(encoding="utf-8"))
            fov_model = fov_data["project"]
            fov_model["hasbeenoptimized"] = False
            fov_model["globallenses"][1]["lens"]["optimizerflags"]["fov"] = True
            fov_model["projectsettings"]["batchstitchersettings"].update({"align": True, "stitch": False})
            fov_model["projectsettings"]["alignsettings"].update({"generatecp": True, "optimize": True})
            fov_project.write_text(json.dumps(fov_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
            try:
                _run([str(ptgui), "-stitchnogui", str(fov_project)], project_dir, log_file, cancel_check)
                fov_deadline = time.monotonic() + 12
                while time.monotonic() < fov_deadline:
                    if cancel_check is not None:
                        cancel_check()
                    try:
                        refined = json.loads(fov_project.read_text(encoding="utf-8"))["project"]
                        if refined.get("hasbeenoptimized"):
                            break
                    except (OSError, json.JSONDecodeError):
                        pass
                    time.sleep(0.1)
                else:
                    raise RuntimeError("PTGui未完成有界焦距微调")
                refined_focal = float(refined["globallenses"][1]["lens"]["params"]["focallength"])
                refined_base = float(refined["globallenses"][0]["lens"]["params"]["focallength"])
                if not (0.94 <= refined_focal / source_lens.focal_length <= 1.06):
                    raise RuntimeError("焦距微调超过EXIF起点的6%范围")
                if abs(refined_base - base_lens.focal_length) > 1e-6:
                    raise RuntimeError("焦距微调改变了参考镜头或已验证控制点")
                refined_added = _retain_verified_points(refined, verified_points,
                                                        (base_sky_mask, source_sky_mask), scale)
                refined_data = json.loads(fov_project.read_text(encoding="utf-8"))
                refined_data["project"] = refined
                fov_project.write_text(json.dumps(refined_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
                for lens in refined["globallenses"]:
                    if any(abs(float(lens["lens"]["params"][key])) > 1e-9 for key in ("a", "b", "c")):
                        raise RuntimeError("焦距微调改变了镜头畸变")
                sane, sanity_message = ptgui_solution_sanity(refined)
                if not sane:
                    raise RuntimeError(sanity_message)
                normalize_single_solution_pose(fov_project)
                sky_project = fov_project
                added_points += refined_added
                item.message += f"；来源镜头焦距从EXIF {source_lens.focal_length:.2f}mm有界微调至{refined_focal:.2f}mm"
            except Exception as refine_exc:
                if cancel_check is not None:
                    cancel_check()
                item.message += f"；焦距微调未采用（{refine_exc}），保留固定镜头结果"
            solved_position = json.loads(sky_project.read_text(encoding="utf-8"))["project"]["imagegroups"][1]["position"]["params"]
            previous_position = {key: float(solved_position[key]) for key in ("yaw", "pitch", "roll")}
            transfer_single_solution(ready_project, sky_project)
            if not export_layers:
                item.status = "工程已生成（需复查）" if needs_review else "工程已生成"
                item.message += f"；{ready_project}"
            first_ready_project = first_ready_project or ready_project
            if export_layers:
                output_base = layer_dir / f"{source.stem}_aligned.tif"
                if local_projection:
                    if held_out and not added_points:
                        from ptgui_local_projection import render_confirmed_rois

                        notify(58 + index / len(accepted) * 34, f"重投影流星附近区域：{source.name}")
                        try:
                            patch, projected_tracks, metadata = render_confirmed_rois(
                                ready_project, source, item.confirmed_tracks, held_out, output_base,
                                check=cancel_check)
                        except (OSError, ValueError, KeyError, cv2.error) as error:
                            if cancel_check is not None:
                                cancel_check()
                            item.message += f"；局部对齐复核未通过：{error}，改为输出完整对齐图"
                        else:
                            item.output_layer = str(patch)
                            item.output_size = tuple(metadata["canvas_size"])
                            item.aligned_offset_xy = tuple(metadata["patches"][0]["aligned_offset_xy"])
                            item.aligned_tracks = projected_tracks
                            item.status = "已局部对齐"
                            item.message += (f"；保存 {len(projected_tracks)} 个 16 位流星区域，"
                                             f"{metadata['held_out']} 组留出星点 P90 {metadata['p90_px']:.2f}px")
                            base_layer = base_layer or str(ptgui_base)
                            if item_progress is not None:
                                item_progress(source_indexes[item.source], item)
                            continue
                    elif not item.confirmed_tracks:
                        item.message += "；没有已确认流星，按常规输出完整对齐图"
                    else:
                        item.message += "；可独立复核的星点不足，按常规输出完整对齐图"
                export_reference = base_layer is None
                configure_layer_export(
                    ready_project, output_base, export_reference=export_reference
                )
                notify(
                    58 + index / len(accepted) * 34,
                    f"PTGui导出16位流星层 {index}/{len(accepted)}：{source.name}"
                    + (
                        "（同时生成一次投影参考层）" if export_reference
                        else "（直接复用参考图，不重复导出）"
                    ),
                )
                _run([str(ptgui), "-stitchnogui", str(ready_project)], project_dir, log_file, cancel_check)
                generated = sorted(layer_dir.glob(f"{source.stem}_aligned*.tif"))
                if export_reference and len(generated) != 2:
                    raise RuntimeError("PTGui缺少单张导出图层")
                if not export_reference and len(generated) != 1:
                    raise RuntimeError("PTGui没有按预期只导出流星图层")
                if export_reference:
                    generated_base, generated_meteor = generated
                    base_target = reference_dir / "alignment_reference.tif"
                    os.replace(generated_base, base_target)
                    base_layer = str(base_target)
                else:
                    generated_meteor = generated[0]
                target = layer_dir / f"{source.stem}.tif"
                os.replace(generated_meteor, target)
                qa_base = Path(base_layer) if base_layer else ptgui_base
                # PTGui's 100% optimum size can move by a few pixels when a
                # source FOV is refined. Re-render only that rare mismatch at
                # the reference canvas size; retain the first 16-bit output.
                with Image.open(qa_base) as reference_image:
                    expected_width, expected_height = reference_image.size
                with tifffile.TiffFile(target) as rendered:
                    actual_height, actual_width = rendered.pages[0].shape[:2]
                if ((actual_width, actual_height) != (expected_width, expected_height)
                        and abs(actual_width - expected_width) <= 8
                        and abs(actual_height - expected_height) <= 8):
                    exact_data = json.loads(ready_project.read_text(encoding="utf-8"))
                    exact_size = exact_data["project"]["outputsize"]
                    exact_size["fractionofoptimumsize"] *= expected_width / actual_width
                    ready_project.write_text(json.dumps(exact_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")
                    corrected_base = layer_dir / f"{source.stem}_corrected_aligned.tif"
                    configure_layer_export(ready_project, corrected_base, export_reference=False)
                    _run([str(ptgui), "-stitchnogui", str(ready_project)], project_dir, log_file, cancel_check)
                    corrected = sorted(layer_dir.glob(f"{source.stem}_corrected_aligned*.tif"))
                    if len(corrected) == 1:
                        with tifffile.TiffFile(corrected[0]) as rerendered:
                            corrected_height, corrected_width = rerendered.pages[0].shape[:2]
                        if (corrected_width, corrected_height) == (expected_width, expected_height):
                            os.replace(target, layer_dir / f"{source.stem}_uncorrected.tif")
                            os.replace(corrected[0], target)
                            item.message += "；PTGui输出比例已按参考图画幅微调，保留首次未修正16位图层"
                qa_ok, qa_message = validate_exported_alignment(
                    qa_base, target,
                    strict_star_residual=(base.suffix.lower() in RAW_SUFFIXES or source.suffix.lower() in RAW_SUFFIXES),
                )
                if qa_ok:
                    item.output_layer = str(target)
                    item.output_size = (expected_width, expected_height)
                    item.status = "已导出（需复查）" if needs_review else "已导出"
                    item.message += f"；{qa_message}；本张优化与导出 {time.perf_counter() - item_started:.1f}秒"
                else:
                    # Retain the independent PTS and rendered TIFF for an
                    # expert to inspect, but never pass a visibly displaced
                    # layer into automatic meteor compositing.
                    item.output_layer = item.source
                    item.output_size = item.source_size
                    item.status = "需处理（已输出原始状态）"
                    item.message += f"；{qa_message}；已自动使用原始素材，工程与对齐输出已保留供复查"
        except Exception as exc:
            if cancel_check is not None:
                cancel_check()
            item.status = "需处理"
            item.message = str(exc)
            if ready_project is not None and ready_project.is_file():
                item.message += f"；已保留真实原图与控制点的独立工程：{ready_project}"
        if item_progress is not None:
            item_progress(source_indexes[item.source], item)
    project_file = first_ready_project or project_dir
    # A per-image failure must not remove the photograph from the workflow.
    # Keep the read-only original as the editable fallback; successfully
    # aligned items still retain the same original path for the Studio reset.
    for item in items:
        if export_layers and item.output_layer is None:
            previous = item.message
            item.status = "已输出（原始状态）"
            item.output_layer = item.source
            item.output_size = item.source_size
            item.message = (previous + "；" if previous else "") + "已保留原始素材，可在MeteorStudio中手动放置"
    if export_layers and base_layer is None:
        # PTGui may fail every selected pair. Keep the chosen reference and all
        # original sources available for manual placement and later reopening.
        base_layer = str(_ptgui_input(base, raw_input_dir / "reference"))
    result_base_size = (base_width, base_height)
    if base_layer and Path(base_layer) != base:
        with Image.open(base_layer) as image:
            result_base_size = image.size
    result = AlignmentResult(
        str(task_dir), str(project_file), base_layer, duplicate_layer, items,
        str(log_file), siril_log.splitlines()[1] if len(siril_log.splitlines()) > 1 else "Siril",
        str(ptgui), str(siril), laboratory, panorama_projection, canvas_scale,
        screening_handoff, result_base_size,
    )
    manifest_file.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    notify(100, "对齐图层处理完成" if export_layers else "独立控制点工程处理完成")
    return result
