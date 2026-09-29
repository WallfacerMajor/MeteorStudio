from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from toolbox import SoftwareRegistry
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import psutil
import tifffile
from PIL import Image, ImageOps


IMAGE_SUFFIXES = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
Progress = Callable[[float, str], None]
CancelCheck = Callable[[], None]
PANORAMA_PROJECTIONS = {"rectilinear", "mercator", "equirectangular", "stereographic"}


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
    result: dict[str, list[dict]] = {}
    for item in payload.get("items", []):
        if not isinstance(item, dict):
            continue
        tracks = [track for track in item.get("tracks", []) if isinstance(track, dict)]
        for name in (item.get("exported_name"), item.get("source_name")):
            if name:
                key = str(name).casefold()
                result[key] = tracks
                result[Path(str(name)).stem.casefold()] = tracks
    return result


def project_confirmed_tracks(
    tracks: list[dict], pairs: list[tuple[np.ndarray, np.ndarray]],
    width: int, height: int,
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
            float(projected[0, 0] / max(1, width - 1)),
            float(projected[0, 1] / max(1, height - 1)),
        ]
        mapped["aligned_end_normalized"] = [
            float(projected[1, 0] / max(1, width - 1)),
            float(projected[1, 1] / max(1, height - 1)),
        ]
        mapped["mapping"] = "star_homography_reference"
        projected_tracks.append(mapped)
    return projected_tracks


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
    if path.suffix.lower() in {".tif", ".tiff"}:
        try:
            data = tifffile.imread(path)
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
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert("RGB"))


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
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            focal = _exif_number(exif.get(37386))  # FocalLength
            equivalent = _exif_number(exif.get(41989))  # FocalLengthIn35mmFilm
    except (OSError, ValueError, TypeError):
        pass
    # Lightroom/Photoshop TIFFs commonly retain camera EXIF in tag 34665 while
    # exposing only IFD0 through Pillow. tifffile resolves that child IFD into
    # a dictionary, so read it before declaring the metadata missing.
    if path.suffix.lower() in {".tif", ".tiff"} and (focal is None or equivalent is None):
        try:
            with tifffile.TiffFile(path) as tif:
                tag = tif.pages[0].tags.get("ExifTag")
                nested = tag.value if tag is not None and isinstance(tag.value, dict) else {}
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


def make_sky_proxy(
    source: Path,
    destination: Path,
    scale: float = 0.25,
    sky_fraction: float | None = None,
) -> tuple[int, int]:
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
    write_alignment_sky_sidecar(proxy_rgb, destination)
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
) -> None:
    rgb = _read_rgb8(source)
    mask = cv2.resize(proxy_mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    feather = cv2.GaussianBlur(mask, (0, 0), max(2.0, min(rgb.shape[:2]) / 900.0)).astype(np.float32) / 255.0
    rgb = np.clip(rgb.astype(np.float32) * feather[:, :, None], 0, 255).astype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # These are temporary star-matching pixels, not source photographs. The
    # pipeline reads each original's EXIF before this call and explicitly sets
    # both lenses in the sky and final PTGui projects. Copying an entire TIFF
    # EXIF IFD can exceed JPEG's APP1 limit; copied Orientation would also
    # rotate JPEG pixels already normalized by _read_rgb8.
    Image.fromarray(rgb, "RGB").save(destination, quality=90, subsampling=0)


def _script_path_text(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/")


def siril_find_stars(
    siril: Path, proxy: Path, work_dir: Path, name: str, max_stars: int = 1600,
    cancel_check: CancelCheck | None = None,
) -> tuple[np.ndarray, str]:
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
    mk, md = sift.detectAndCompute(meteor_features, meteor_feature_mask)
    bk, bd = sift.detectAndCompute(base_features, base_feature_mask)
    if md is None or bd is None:
        raise RuntimeError("Siril星区内没有足够的可匹配特征")
    candidates = cv2.BFMatcher(cv2.NORM_L2).knnMatch(md, bd, k=2)
    good = [pair[0] for pair in candidates if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    if len(good) < 4:
        raise RuntimeError(f"仅找到{len(good)}组候选星点")
    source = np.float32([mk[m.queryIdx].pt for m in good])
    target = np.float32([bk[m.trainIdx].pt for m in good])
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
    projected = cv2.perspectiveTransform(source[:, None, :], transform)[:, 0, :]
    errors = np.linalg.norm(projected - target, axis=1)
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
    for lens in project.get("globallenses", []):
        params = lens.get("lens", {}).get("params", {})
        distortion = max(abs(float(params.get(key, 0.0))) for key in ("a", "b", "c"))
        if distortion > 0.25:
            return False, f"PTGui镜头畸变参数失控：{distortion:.3f}"
    return True, ""


def _terminate_process_tree(process: subprocess.Popen) -> None:
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        for child in children:
            child.terminate()
        parent.terminate()
        _gone, alive = psutil.wait_procs([*children, parent], timeout=2.0)
        for item in alive:
            item.kill()
    except (psutil.Error, OSError):
        try:
            process.kill()
        except OSError:
            pass


def _run_cancellable_process(
    command: list[str], cwd: Path, cancel_check: CancelCheck | None = None,
) -> tuple[int, str]:
    import tempfile

    with tempfile.TemporaryFile(mode="w+b") as output_file:
        process = subprocess.Popen(
            command, cwd=cwd, stdout=output_file, stderr=subprocess.STDOUT,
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
            _terminate_process_tree(process)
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
            # PTGui's single-project batch "align" gate must remain enabled
            # even with explicit control points. ``autocpdone`` below prevents
            # a new CP search; this flag lets -stitchnogui run the optimizer.
            "generatecp": True,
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


def transfer_single_solution(full_project_file: Path, proxy_project_file: Path) -> None:
    full_data = json.loads(full_project_file.read_text(encoding="utf-8"))
    proxy = json.loads(proxy_project_file.read_text(encoding="utf-8"))["project"]
    full = full_data["project"]
    if len(full["imagegroups"]) != 2 or len(proxy["imagegroups"]) != 2:
        raise RuntimeError("单张代理工程与原图工程结构不一致")
    full["globallenses"] = json.loads(json.dumps(proxy["globallenses"]))
    for index, group in enumerate(full["imagegroups"]):
        group["globallens"] = int(proxy["imagegroups"][index].get("globallens", index))
        solved = proxy["imagegroups"][index]["position"]["params"]
        for target in (group["position"]["params"], group["linkable"]["position"]["params"]):
            target.update({key: solved[key] for key in ("yaw", "pitch", "roll")})
        group["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
        group["linkable"]["position"]["optimizerflags"].update({"yaw": False, "pitch": False, "roll": False})
    full["controlpoints"] = json.loads(json.dumps(proxy["controlpoints"]))
    full["autocpdone"] = True
    full["hasbeenoptimized"] = True
    full["projectsettings"]["alignsettings"].update({"generatecp": False, "optimize": False, "optimizeexposure": False})
    full["projectsettings"]["batchstitchersettings"].update({"align": False, "stitch": False})
    full_project_file.write_text(json.dumps(full_data, ensure_ascii=False, indent="\t") + "\n", encoding="utf-8")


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
) -> AlignmentResult:
    if not base.is_file() or not meteor_files:
        raise ValueError("请选择对齐参考图和至少一张流星原图")
    names: set[str] = set()
    for source in meteor_files:
        if source.stem.casefold() in names:
            raise ValueError(f"同名素材会覆盖控制点工程：{source.name}。请将不同格式放入独立输入文件夹。")
        names.add(source.stem.casefold())
        if not source.is_file():
            raise FileNotFoundError(source)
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
    task_dir = output_root / task_name
    counter = 2
    while task_dir.exists():
        task_dir = output_root / f"{task_name}_v{counter}"
        counter += 1
    proxy_dir = task_dir / "cache" / "sky_proxies"
    mask_dir = task_dir / "cache" / "sky_masks"
    ptgui_proxy_dir = task_dir / "cache" / "ptgui_full_proxies"
    siril_dir = task_dir / "cache" / "siril_stars"
    layer_dir = task_dir / "aligned_layers"
    reference_dir = task_dir / "aligned_reference"
    project_dir = task_dir / "ptgui_project"
    for folder in (proxy_dir, mask_dir, ptgui_proxy_dir, siril_dir, layer_dir, reference_dir, project_dir):
        folder.mkdir(parents=True, exist_ok=True)
    log_file = task_dir / "pipeline.log"
    manifest_file = task_dir / "alignment_manifest.json"
    scale = 0.25
    report = progress or (lambda _value, _text: None)

    def notify(value: float, text: str) -> None:
        if cancel_check is not None:
            cancel_check()
        report(value, text)
    base_lens = read_lens_info(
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
    base_width, base_height = make_sky_proxy(base, base_proxy, scale, sky_fraction)
    base_stars, siril_log = siril_find_stars(
        siril, base_proxy, siril_dir, "base", cancel_check=cancel_check
    )
    base_proxy_image = cv2.imdecode(np.fromfile(base_proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if base_proxy_image is None:
        raise RuntimeError("无法读取对齐参考图星点代理")
    base_stars = filter_sky_stars(base_stars, base_proxy_image.shape)
    from pretrained_detection import filter_alignment_stars, constrain_alignment_star_mask
    base_stars = filter_alignment_stars(base_stars, base_proxy)
    base_sky_mask = make_star_sky_mask(base_proxy_image.shape, base_stars)
    base_sky_mask = constrain_alignment_star_mask(base_sky_mask, base_proxy)
    cv2.imencode(".png", base_sky_mask)[1].tofile(mask_dir / "base_sky_mask.png")
    base_ptgui_proxy = ptgui_proxy_dir / "base_sky_full.jpg"
    make_ptgui_sky_proxy(base, base_ptgui_proxy, base_sky_mask)
    items: list[AlignmentItem] = []
    matched: list[tuple[int, list[tuple[np.ndarray, np.ndarray]]]] = []
    accepted: list[Path] = []
    accepted_proxies: list[Path] = []
    accepted_lenses: list[ImageLensInfo] = []
    for sequence, source in enumerate(meteor_files, start=1):
        track_lookup = confirmed_tracks_by_file or {}
        source_tracks = list(
            track_lookup.get(source.name.casefold())
            or track_lookup.get(source.stem.casefold())
            or []
        )
        item = AlignmentItem(str(source), confirmed_tracks=source_tracks)
        try:
            lens_info = read_lens_info(source, focal_length, sensor_diagonal)
            item.focal_length = lens_info.focal_length
            item.focal_source = lens_info.source
            notify(
                4 + sequence / len(meteor_files) * 45,
                f"Siril寻找星点 {sequence}/{len(meteor_files)}：{source.name}（{lens_info.focal_length:.1f}mm）",
            )
            proxy = proxy_dir / f"{source.stem}_sky.png"
            width, height = make_sky_proxy(source, proxy, scale, sky_fraction)
            stars, star_log = siril_find_stars(
                siril, proxy, siril_dir, source.stem, cancel_check=cancel_check
            )
            siril_log += "\n" + star_log
            proxy_image = cv2.imdecode(np.fromfile(proxy, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if proxy_image is None:
                raise RuntimeError("无法读取当前星点代理")
            stars = filter_sky_stars(stars, proxy_image.shape)
            stars = filter_alignment_stars(stars, proxy)
            sky_mask = make_star_sky_mask(proxy_image.shape, stars)
            sky_mask = constrain_alignment_star_mask(sky_mask, proxy)
            item.sky_coverage = float(np.count_nonzero(sky_mask) / sky_mask.size)
            cv2.imencode(".png", sky_mask)[1].tofile(mask_dir / f"{source.stem}_sky_mask.png")
            pairs, median_error = match_star_pairs(
                proxy, base_proxy, stars, base_stars, scale,
                excluded_tracks=source_tracks,
            )
            item.control_points = len(pairs)
            item.median_error = median_error
            item.aligned_tracks = project_confirmed_tracks(
                source_tracks, pairs, width, height,
            )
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
            item.layer_index = len(accepted) + 2
            accepted.append(source)
            ptgui_proxy = ptgui_proxy_dir / f"{source.stem}_sky_full.jpg"
            make_ptgui_sky_proxy(source, ptgui_proxy, sky_mask)
            accepted_proxies.append(ptgui_proxy)
            accepted_lenses.append(lens_info)
            matched.append((item.layer_index, pairs))
        except Exception as exc:
            if cancel_check is not None:
                cancel_check()
            item.status = "需处理"
            item.message = str(exc)
        items.append(item)
        manifest_file.write_text(json.dumps({"items": [asdict(x) for x in items]}, ensure_ascii=False, indent=2), encoding="utf-8")
    if not accepted:
        for item in items:
            if export_layers:
                item.status = "已输出（原始状态）"
                item.output_layer = item.source
                item.message = (item.message + "；" if item.message else "") + "自动对齐无法建立，已保留原始素材供手动放置"
        result = AlignmentResult(
            str(task_dir), "", str(base), None, items, str(log_file),
            siril_log.splitlines()[1] if len(siril_log.splitlines()) > 1 else "Siril",
            str(ptgui), str(siril), laboratory, panorama_projection, canvas_scale,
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
    base_layer = str(base) if reuse_input_reference else None
    duplicate_layer = None
    first_ready_project: Path | None = None
    previous_position: dict[str, float] | None = None
    by_source = {item.source: item for item in items}
    for index, (source, proxy, source_lens, (_old_layer_index, pairs)) in enumerate(
        zip(accepted, accepted_proxies, accepted_lenses, matched), start=1
    ):
        item = by_source[str(source)]
        needs_review = item.status == "需复查"
        try:
            item_started = time.perf_counter()
            notify(58 + index / len(accepted) * 34, f"PTGui优化位置 {index}/{len(accepted)}：{source.name}")
            sky_project = sky_projects / f"{source.stem}_sky.pts"
            _run([str(ptgui), "-createproject", str(base_ptgui_proxy), str(proxy), "-output", str(sky_project)], project_dir, log_file, cancel_check)
            configure_single_star_project(
                sky_project, pairs, base_lens, source_lens, base_width, base_height,
                initial_position=previous_position if needs_review else None,
                panorama_projection=panorama_projection, canvas_scale=canvas_scale,
            )
            _run([str(ptgui), "-stitchnogui", str(sky_project)], project_dir, log_file, cancel_check)
            optimized = json.loads(sky_project.read_text(encoding="utf-8"))["project"]
            if not optimized.get("hasbeenoptimized"):
                raise RuntimeError("PTGui没有完成单张优化")
            sane, sanity_message = ptgui_solution_sanity(optimized)
            if not sane:
                raise RuntimeError(sanity_message)
            solved_position = optimized["imagegroups"][1]["position"]["params"]
            previous_position = {key: float(solved_position[key]) for key in ("yaw", "pitch", "roll")}
            ready_project = ready_projects / f"{source.stem}_READY.pts"
            _run([str(ptgui), "-createproject", str(base), str(source), "-output", str(ready_project)], project_dir, log_file, cancel_check)
            configure_input_lenses(
                ready_project, [base_lens, source_lens], base_width, base_height,
                panorama_projection=panorama_projection, canvas_scale=canvas_scale,
            )
            transfer_single_solution(ready_project, sky_project)
            if not export_layers:
                item.status = "工程已生成（需复查）" if needs_review else "工程已生成"
                item.message += f"；{ready_project}"
            first_ready_project = first_ready_project or ready_project
            if export_layers:
                output_base = layer_dir / f"{source.stem}_aligned.tif"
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
                item.output_layer = str(target)
                item.status = "已导出（需复查）" if needs_review else "已导出"
                item.message += f"；本张优化与导出 {time.perf_counter() - item_started:.1f}秒"
        except Exception as exc:
            if cancel_check is not None:
                cancel_check()
            item.status = "需处理"
            item.message = str(exc)
    project_file = first_ready_project or project_dir
    # A per-image failure must not remove the photograph from the workflow.
    # Keep the read-only original as the editable fallback; successfully
    # aligned items still retain the same original path for the Studio reset.
    for item in items:
        if export_layers and item.output_layer is None:
            previous = item.message
            item.status = "已输出（原始状态）"
            item.output_layer = item.source
            item.message = (previous + "；" if previous else "") + "已保留原始素材，可在MeteorStudio中手动放置"
    if export_layers and base_layer is None:
        raise RuntimeError("没有任何单张PTGui工程成功导出")
    result = AlignmentResult(
        str(task_dir), str(project_file), base_layer, duplicate_layer, items,
        str(log_file), siril_log.splitlines()[1] if len(siril_log.splitlines()) > 1 else "Siril",
        str(ptgui), str(siril), laboratory, panorama_projection, canvas_scale,
    )
    manifest_file.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")
    notify(100, "对齐图层处理完成" if export_layers else "独立控制点工程处理完成")
    return result
