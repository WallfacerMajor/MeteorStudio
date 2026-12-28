"""Read-only, bounded-memory inputs for aligning RAW meteors to PTGui panoramas.

The original two-photo PTGui pipeline is intentionally separate: a stitched
Mercator canvas is not a rectilinear camera frame.
"""
from __future__ import annotations

from pathlib import Path
import math
import json
import csv
import os
import sys
import hashlib
from datetime import datetime

import cv2
import imagecodecs
import numpy as np
import tifffile
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree


def _catalogue_path(catalogue_path: str | Path | None = None) -> Path:
    if catalogue_path:
        path = Path(catalogue_path)
        if path.is_file():
            return path
    override = os.environ.get("METEOR_SIRIL_CATALOGUE")
    options = []
    if override:
        path = Path(override).expanduser()
        options.append(path if path.is_file() else path / "stars.csv")
    from ptgui_pipeline import default_siril_path
    from platform_utils import mac_application_bundle

    installed = default_siril_path()
    if installed is not None:
        roots = [installed.resolve().parent.parent, installed.parent.parent]
        if sys.platform == "darwin" and (app := mac_application_bundle(installed)):
            roots.insert(0, app / "Contents" / "Resources")
        options.extend(root / "share/siril/catalogue/stars.csv" for root in roots)
    if sys.platform.startswith("linux"):
        options.append(Path("/usr/share/siril/catalogue/stars.csv"))
    found = next((path for path in options if path.is_file()), None)
    if found is None:
        raise FileNotFoundError("未找到 Siril 亮星星表；请指定 stars.csv")
    return found


def list_reference_stars(catalogue_path: str | Path | None = None,
                         max_magnitude: float = 3.5) -> list[dict]:
    """List named bright stars from the installed Siril catalogue."""
    found = []
    with _catalogue_path(catalogue_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                magnitude = float(row["mag"])
                if magnitude > max_magnitude:
                    continue
                aliases = [name.strip() for name in row.get("alias", "").split("/") if name.strip()]
                if not aliases:
                    continue
                found.append({"name": aliases[0], "aliases": aliases,
                              "ra_deg": float(row["ra"]), "dec_deg": float(row["dec"]),
                              "magnitude": magnitude})
            except (KeyError, ValueError):
                continue
    return sorted(found, key=lambda item: (item["magnitude"], item["name"]))


def lookup_star(name: str, catalogue_path: str | Path | None = None) -> dict:
    key = name.casefold().strip()
    matches = [row for row in list_reference_stars(catalogue_path, max_magnitude=8)
               if key == row["name"].casefold() or any(key == alias.casefold() for alias in row["aliases"])]
    if len(matches) != 1:
        raise ValueError(f"亮星名称未找到或不唯一：{name}")
    return matches[0]


def panorama_size(path: Path) -> tuple[int, int]:
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        return int(page.imagewidth), int(page.imagelength)


def _decode_segment(tiff, page, index: int, offset: int, count: int) -> np.ndarray:
    tiff.filehandle.seek(offset)
    encoded = tiff.filehandle.read(count)
    try:
        chunk, _, _ = page.decode(encoded, index)
        if chunk is None:
            raise ValueError("缺少 TIFF 分条数据")
        return np.asarray(chunk).reshape(chunk.shape[-3:])
    except imagecodecs.DeflateError:
        # Some PTGui files pad the final strip to RowsPerStrip, while tifffile
        # requests only the nominal remaining rows from libdeflate.
        if page.is_tiled or page.compression != 8 or page.predictor != 2:
            raise
        raw = imagecodecs.zlib_decode(encoded)
        rows = len(raw) // (page.imagewidth * page.samplesperpixel * page.dtype.itemsize)
        pixels = np.frombuffer(raw, dtype=page.dtype).reshape(rows, page.imagewidth, page.samplesperpixel)
        return np.cumsum(pixels, axis=1, dtype=page.dtype)


def read_tiff_region(path: Path, box: tuple[int, int, int, int]) -> np.ndarray:
    """Read a compressed TIFF rectangle without decoding its full image."""
    x0, y0, x1, y1 = map(int, box)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        width, height = int(page.imagewidth), int(page.imagelength)
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("TIFF 读取区域超出原图")
        if page.planarconfig != 1 or page.samplesperpixel not in (3, 4):
            raise ValueError("银拱底图需要连续 RGB/RGBA TIFF")
        result = np.empty((y1-y0, x1-x0, page.samplesperpixel), page.dtype)
        for index, (offset, count) in enumerate(zip(page.dataoffsets, page.databytecounts)):
            if page.is_tiled:
                tile_y = (index // ((width + page.tilewidth - 1) // page.tilewidth)) * page.tilelength
                if tile_y >= y1 or tile_y + page.tilelength <= y0:
                    continue
            else:
                strip_y = index * page.rowsperstrip
                if strip_y >= y1 or strip_y + page.rowsperstrip <= y0:
                    continue
            row = (index // ((width + page.tilewidth - 1) // page.tilewidth)) * page.tilelength if page.is_tiled else index * page.rowsperstrip
            col = (index % ((width + page.tilewidth - 1) // page.tilewidth)) * page.tilewidth if page.is_tiled else 0
            pixels = _decode_segment(tiff, page, index, offset, count)
            sy0, sy1 = max(y0, row), min(y1, row + pixels.shape[0])
            sx0, sx1 = max(x0, col), min(x1, col + pixels.shape[1])
            if sy0 < sy1 and sx0 < sx1:
                result[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = pixels[sy0-row:sy1-row, sx0-col:sx1-col]
        return result


def make_panorama_proxy(path: Path, output: Path, width: int = 8000) -> tuple[int, int]:
    """Build a visual/star proxy one TIFF strip at a time."""
    source_width, source_height = panorama_size(path)
    factor = min(1.0, width / source_width)
    result_width = max(1, round(source_width * factor))
    result_height = max(1, round(source_height * factor))
    proxy = np.zeros((result_height, result_width, 3), np.uint8)
    with tifffile.TiffFile(path) as tiff:
        page = tiff.pages[0]
        if page.is_tiled or page.planarconfig != 1 or page.samplesperpixel not in (3, 4):
            raise ValueError("当前仅支持连续分条 RGB/RGBA TIFF 底图")
        for index, (offset, count) in enumerate(zip(page.dataoffsets, page.databytecounts)):
            row = index * page.rowsperstrip
            if row >= source_height:
                break
            pixels = _decode_segment(tiff, page, index, offset, count)[..., :3]
            out_start = round(row * factor)
            out_end = min(result_height, round((row + pixels.shape[0]) * factor))
            if out_end <= out_start:
                continue
            scaled = cv2.resize(pixels, (result_width, out_end-out_start), interpolation=cv2.INTER_AREA)
            if scaled.dtype == np.uint16:
                scaled = np.right_shift(scaled, 8).astype(np.uint8)
            proxy[out_start:out_end] = scaled
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded_ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(proxy, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not encoded_ok:
        raise OSError(f"无法写入银拱星点代理：{output}")
    output.write_bytes(encoded.tobytes())
    return result_width, result_height


def _sky_vectors(radec_deg: np.ndarray) -> np.ndarray:
    ra, dec = np.deg2rad(np.asarray(radec_deg, np.float64)).T
    return np.stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)), axis=-1)


def _camera_project(world: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    camera = Rotation.from_rotvec(params[:3]).apply(world)
    x, y = camera[:, 0] / camera[:, 2], camera[:, 1] / camera[:, 2]
    f, cx, cy, k = params[3:]
    radial = 1 + k*(x*x+y*y)
    return np.stack((cx+f*x*radial, cy+f*y*radial), axis=-1), camera[:, 2]


def _camera_inverse(points: np.ndarray, params: np.ndarray) -> np.ndarray:
    f, cx, cy, k = params[3:]
    initial = (np.asarray(points, float)-[cx, cy])/f
    x, y = initial[:, 0].copy(), initial[:, 1].copy()
    for _ in range(8):
        radial = 1+k*(x*x+y*y)
        x, y = initial[:, 0]/radial, initial[:, 1]/radial
    camera = np.stack((x, y, np.ones_like(x)), axis=-1)
    camera /= np.linalg.norm(camera, axis=1)[:, None]
    return Rotation.from_rotvec(params[:3]).inv().apply(camera)


def _catalogue_vectors(catalogue_path: str | Path | None = None,
                       max_magnitude: float = 7) -> tuple[np.ndarray, np.ndarray]:
    values = []
    with _catalogue_path(catalogue_path).open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                if float(row["mag"]) <= max_magnitude:
                    values.append((float(row["ra"]), float(row["dec"])))
            except (KeyError, ValueError):
                continue
    radec = np.asarray(values, float)
    return radec, _sky_vectors(radec)


def _read_proxy_bgr(path: Path) -> np.ndarray | None:
    try:
        return cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8),
                            cv2.IMREAD_COLOR)
    except OSError:
        return None


def _star_rich_crop_centers(proxy: np.ndarray) -> list[tuple[float, float]]:
    """Rank plate-solve windows by compact stars measured across the image.

    These windows only guide WCS search. Full RAW pixels and meteor tracks are
    still projected, including pixels outside every selected window.
    """
    gray = cv2.cvtColor(proxy, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    height, width = gray.shape
    if min(height, width) < 160:
        return []
    signal = cv2.GaussianBlur(gray, (0, 0), 1.2) - cv2.GaussianBlur(gray, (0, 0), 7)
    local_max = signal >= cv2.dilate(signal, np.ones((9, 9), np.uint8))
    compact = np.zeros(gray.shape, np.uint8)
    for ty in range(5):
        y0, y1 = ty*height//5, (ty+1)*height//5
        for tx in range(7):
            x0, x1 = tx*width//7, (tx+1)*width//7
            tile = signal[y0:y1, x0:x1]
            median = float(np.median(tile))
            noise = float(np.median(np.abs(tile-median))) * 1.4826
            compact[y0:y1, x0:x1] = (
                local_max[y0:y1, x0:x1] & (tile > max(.03, median+6*noise)))
    crop_width, crop_height = max(64, round(width*.4)), max(64, round(height*.4))
    xs = np.unique(np.rint(np.linspace(0, width-crop_width, 5)).astype(int))
    ys = np.unique(np.rint(np.linspace(0, height-crop_height, 5)).astype(int))
    regions = ([], [], [])
    for x0 in xs:
        center_x = (x0+crop_width/2)/width
        group = 0 if center_x < .4 else 2 if center_x > .6 else 1
        for y0 in ys:
            count = int(compact[y0:y0+crop_height, x0:x0+crop_width].sum())
            regions[group].append((count, center_x,
                                   (y0+crop_height/2)/height))
    # Prefer central camera rays where a wide-angle lens is less distorted.
    chosen = []
    for group in (1, 0, 2):
        if regions[group]:
            count, cx, cy = max(regions[group])
            if count >= 20:
                chosen.append((cx, cy))
    return chosen


def fit_source_camera(proxy_path: Path, raw_size: tuple[int, int],
                      initial_astap: dict, catalogue_path: str | Path | None = None,
                      *, strict_seed: bool = False) -> dict:
    """Fit full-field lens distortion from catalogue stars in the actual RAW."""
    rgb = _read_proxy_bgr(proxy_path)
    if rgb is None:
        raise ValueError("无法读取当前 RAW 星点代理")
    height, width = rgb.shape[:2]
    from pretrained_detection import alignment_sky_mask
    sky = alignment_sky_mask(cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB))
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    high = cv2.normalize(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 7)),
                         None, 0, 255, cv2.NORM_MINMAX)
    corners = cv2.goodFeaturesToTrack(high, maxCorners=6000, qualityLevel=.008,
                                      minDistance=5, mask=sky)
    if corners is None:
        raise ValueError("RAW 全幅没有可测星点")
    observed = corners[:, 0, :].astype(np.float64)
    radec, world = _catalogue_vectors(catalogue_path)
    predicted, front = radec_to_source_pixels(radec, raw_size, initial_astap)
    predicted *= np.array([width/raw_size[0], height/raw_size[1]])
    central = (front & (predicted[:, 0] > width*.18) & (predicted[:, 0] < width*.82)
               & (predicted[:, 1] > height*.12) & (predicted[:, 1] < height*.68))
    if sky is not None:
        ix = np.clip(np.rint(np.nan_to_num(predicted[:, 0], nan=-1)).astype(int), 0, width-1)
        iy = np.clip(np.rint(np.nan_to_num(predicted[:, 1], nan=-1)).astype(int), 0, height-1)
        central &= sky[iy, ix] > 0
    tree = cKDTree(observed)
    distance, nearest = tree.query(predicted[central],
                                   distance_upper_bound=5 if strict_seed else 12)
    ids = np.flatnonzero(central)[np.isfinite(distance)]
    target = observed[nearest[np.isfinite(distance)]]
    if len(ids) < 12:
        raise ValueError(f"RAW 中央星表对应不足：{len(ids)} 颗")
    # Build a camera orientation from the solved TAN WCS at the centre.
    wcs = initial_astap.get("wcs")
    if wcs is None:
        wcs = initial_astap["reference_astap"]["wcs"]
    crop_scale = float(initial_astap.get("crop", initial_astap["reference_astap"]["crop"])[4]) if initial_astap.get("method") == "verified_reference_homography" else float(initial_astap["crop"][4])
    degrees_per_proxy_pixel = np.linalg.norm([wcs["CD1_1"], wcs["CD2_1"]])*crop_scale
    focal = 1/np.deg2rad(degrees_per_proxy_pixel)
    center_x, center_y = width/2, height/2
    samples = np.array([[center_x, center_y], [center_x+180, center_y],
                        [center_x, center_y+180], [center_x-180, center_y]])
    sample_raw = samples * np.array(raw_size) / [width, height]
    sample_world = _sky_vectors(source_pixels_to_radec(sample_raw, raw_size, initial_astap))
    rays = np.stack(((samples[:, 0]-center_x)/focal,
                     (samples[:, 1]-center_y)/focal, np.ones(len(samples))), axis=-1)
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    rotation, _ = Rotation.align_vectors(rays, sample_world)
    params = np.r_[rotation.as_rotvec(), focal, center_x, center_y, 0.]

    def optimize(identifiers, measurements, start):
        return least_squares(lambda p: (_camera_project(world[identifiers], p)[0]-measurements).ravel(),
                             start, loss="soft_l1", f_scale=2, max_nfev=180).x

    params = optimize(ids, target, params)
    for radius in ((8, 5) if strict_seed else (18, 10)):
        predicted, front = _camera_project(world, params)
        valid = (front > 0) & (predicted[:, 0] > 8) & (predicted[:, 0] < width-8)
        valid &= (predicted[:, 1] > 8) & (predicted[:, 1] < height-8)
        if sky is not None:
            ix = np.clip(np.rint(np.nan_to_num(predicted[:, 0], nan=-1)).astype(int), 0, width-1)
            iy = np.clip(np.rint(np.nan_to_num(predicted[:, 1], nan=-1)).astype(int), 0, height-1)
            valid &= sky[iy, ix] > 0
        distance, nearest = tree.query(predicted[valid], distance_upper_bound=radius)
        ids = np.flatnonzero(valid)[np.isfinite(distance)]
        target = observed[nearest[np.isfinite(distance)]]
        if len(ids) < 12:
            raise ValueError("RAW 全幅星点扩展对应不足")
        params = optimize(ids, target, params)
    projected, _ = _camera_project(world[ids], params)
    errors = np.linalg.norm(projected-target, axis=1)
    good = errors < 3
    ids, target = ids[good], target[good]
    if len(ids) < 25:
        raise ValueError(f"RAW 全幅镜头拟合只有 {len(ids)} 个可靠实星")
    order = np.argsort(projected[good, 0]+projected[good, 1]*.31)
    ids, target = ids[order], target[order]
    train = np.arange(len(ids)) % 4 != 0
    fitted = optimize(ids[train], target[train], params)
    check, _ = _camera_project(world[ids[~train]], fitted)
    held = np.linalg.norm(check-target[~train], axis=1)
    med, p90 = float(np.median(held)), float(np.percentile(held, 90))
    if med > 2.5 or p90 > 5:
        raise ValueError(f"RAW 全幅星点留出误差过大：中位 {med:.2f}px，P90 {p90:.2f}px")
    params = optimize(ids, target, fitted)
    return {"params": params.tolist(), "proxy_size": [width, height],
            "star_matches": len(ids), "holdout_count": int((~train).sum()),
            "holdout_median_proxy_px": med, "holdout_p90_proxy_px": p90,
            "star_spread_proxy_px": np.ptp(projected[good], axis=0).tolist()}


def _mercator_horizontal_geometry(width: int, crop_x: tuple[float, float]) -> tuple[float, float]:
    left, right = crop_x
    if not (0 <= left < right <= 1):
        raise ValueError("PTS 横向裁切范围无效")
    full_width = width / (right-left)
    return full_width/(2*math.pi), (0.5-left)*full_width


def project_sky_mercator(radec_deg: np.ndarray, params: np.ndarray,
                         width: int, crop_x: tuple[float, float] = (0., 1.)) -> np.ndarray:
    """Project celestial coordinates into a full-width 360-degree Mercator."""
    vectors = Rotation.from_rotvec(params[:3]).apply(_sky_vectors(radec_deg))
    focal, center_x = _mercator_horizontal_geometry(width, crop_x)
    longitude = np.arctan2(vectors[:, 0], vectors[:, 2])
    latitude = np.arcsin(np.clip(-vectors[:, 1], -0.999999, 0.999999))
    return np.stack((center_x + focal * longitude,
                     params[3] - focal * np.arcsinh(np.tan(latitude))), axis=-1)


def fit_mercator_from_anchors(radec_deg: np.ndarray, target_xy: np.ndarray,
                              width: int, height: int,
                              crop_x: tuple[float, float] = (0., 1.)) -> dict:
    """Fit a PTGui Mercator orientation from user-identified bright stars.

    Bright-star coordinates are an initial guide only. Final registration must
    be checked against fresh source and target image star measurements.
    """
    world = _sky_vectors(radec_deg)
    target = np.asarray(target_xy, np.float64)
    if len(world) < 4 or target.shape != (len(world), 2):
        raise ValueError("至少提供四颗可靠同名亮星及银拱坐标")
    focal, center_x = _mercator_horizontal_geometry(width, crop_x)
    longitude = (target[:, 0] - center_x) / focal
    best = None
    for y0 in np.linspace(-height * .2, height * 1.5, 18):
        latitude = np.arctan(np.sinh((y0 - target[:, 1]) / focal))
        rays = np.stack((np.cos(latitude)*np.sin(longitude),
                         -np.sin(latitude), np.cos(latitude)*np.cos(longitude)), axis=-1)
        rotation, _ = Rotation.align_vectors(rays, world)
        start = np.r_[rotation.as_rotvec(), y0]
        fit = least_squares(lambda p: (project_sky_mercator(radec_deg, p, width, crop_x)-target).ravel(),
                            start, loss="soft_l1", f_scale=max(2., width / 1000 * 2), max_nfev=250)
        errors = np.linalg.norm(project_sky_mercator(radec_deg, fit.x, width, crop_x)-target, axis=1)
        score = float(np.median(errors) + .3 * np.max(errors))
        if best is None or score < best[0]:
            best = (score, fit.x, errors)
    score, params, errors = best
    return {"params": params.tolist(), "residual_px": errors.tolist(),
            "median_residual_px": float(np.median(errors)), "score": score,
            "width": int(width), "height": int(height), "crop_x": list(crop_x)}


def source_pixels_to_radec(raw_xy: np.ndarray, raw_size: tuple[int, int],
                           astap_solution: dict) -> np.ndarray:
    """Invert a checked ASTAP TAN WCS from exact RAW pixels to ICRS degrees."""
    points = np.asarray(raw_xy, np.float64).reshape(-1, 2)
    if astap_solution.get("camera_fit"):
        fit = astap_solution["camera_fit"]
        proxy_width, proxy_height = fit["proxy_size"]
        proxy = points * np.array([proxy_width/raw_size[0], proxy_height/raw_size[1]])
        world = _camera_inverse(proxy, np.asarray(fit["params"], float))
        return np.stack((np.rad2deg(np.arctan2(world[:, 1], world[:, 0])) % 360,
                         np.rad2deg(np.arcsin(np.clip(world[:, 2], -1, 1)))), axis=-1)
    if astap_solution.get("method") == "verified_reference_homography":
        current_width, current_height = astap_solution["size"]
        current_proxy = points * np.array([current_width/raw_size[0], current_height/raw_size[1]])
        reference_proxy = cv2.perspectiveTransform(
            current_proxy[:, None, :].astype(np.float64),
            np.asarray(astap_solution["homography"], float))[:, 0, :]
        ref_width, ref_height = astap_solution["reference_astap"]["size"]
        reference_raw = reference_proxy * np.array(astap_solution["reference_raw_size"]) / [ref_width, ref_height]
        return source_pixels_to_radec(reference_raw, tuple(astap_solution["reference_raw_size"]),
                                       astap_solution["reference_astap"])
    proxy_width, proxy_height = astap_solution["size"]
    raw_width, raw_height = raw_size
    x0, y0, crop_width, crop_height, scale = astap_solution["crop"]
    x = points[:, 0] * proxy_width / raw_width
    y = points[:, 1] * proxy_height / raw_height
    crop_x, crop_y = (x-x0)*scale, (y-y0)*scale
    wcs = astap_solution["wcs"]
    dx = crop_x - wcs["CRPIX1"] + 1
    dy = crop_height*scale - crop_y - wcs["CRPIX2"]
    xi = np.deg2rad(wcs["CD1_1"]*dx + wcs["CD1_2"]*dy)
    eta = np.deg2rad(wcs["CD2_1"]*dx + wcs["CD2_2"]*dy)
    ra0, dec0 = np.deg2rad([wcs["CRVAL1"], wcs["CRVAL2"]])
    center = np.array([np.cos(dec0)*np.cos(ra0), np.cos(dec0)*np.sin(ra0), np.sin(dec0)])
    east = np.array([-np.sin(ra0), np.cos(ra0), 0.])
    north = np.array([-np.sin(dec0)*np.cos(ra0), -np.sin(dec0)*np.sin(ra0), np.cos(dec0)])
    vectors = center + xi[:, None]*east + eta[:, None]*north
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    return np.stack((np.rad2deg(np.arctan2(vectors[:, 1], vectors[:, 0])) % 360,
                     np.rad2deg(np.arcsin(vectors[:, 2]))), axis=-1)


def radec_to_source_pixels(radec_deg: np.ndarray, raw_size: tuple[int, int],
                           astap_solution: dict) -> tuple[np.ndarray, np.ndarray]:
    """Forward checked TAN WCS to exact RAW pixels and front-hemisphere mask."""
    if astap_solution.get("camera_fit"):
        fit = astap_solution["camera_fit"]
        world = _sky_vectors(radec_deg)
        proxy, front = _camera_project(world, np.asarray(fit["params"], float))
        proxy_width, proxy_height = fit["proxy_size"]
        return proxy * np.array(raw_size) / [proxy_width, proxy_height], front > 0
    if astap_solution.get("method") == "verified_reference_homography":
        ref_size = tuple(astap_solution["reference_raw_size"])
        reference_raw, front = radec_to_source_pixels(radec_deg, ref_size,
                                                       astap_solution["reference_astap"])
        ref_width, ref_height = astap_solution["reference_astap"]["size"]
        reference_proxy = reference_raw * np.array([ref_width/ref_size[0], ref_height/ref_size[1]])
        current_proxy = cv2.perspectiveTransform(
            reference_proxy[:, None, :].astype(np.float64),
            np.linalg.inv(np.asarray(astap_solution["homography"], float)))[:, 0, :]
        current_width, current_height = astap_solution["size"]
        return current_proxy * np.array(raw_size) / [current_width, current_height], front
    ra0, dec0 = np.deg2rad([astap_solution["wcs"]["CRVAL1"], astap_solution["wcs"]["CRVAL2"]])
    ra, dec = np.deg2rad(np.asarray(radec_deg, np.float64).reshape(-1, 2)).T
    delta_ra = (ra-ra0+np.pi) % (2*np.pi)-np.pi
    denominator = np.sin(dec0)*np.sin(dec)+np.cos(dec0)*np.cos(dec)*np.cos(delta_ra)
    safe = np.where(denominator > 1e-8, denominator, np.nan)
    xi = np.rad2deg(np.cos(dec)*np.sin(delta_ra)/safe)
    eta = np.rad2deg((np.cos(dec0)*np.sin(dec)-np.sin(dec0)*np.cos(dec)*np.cos(delta_ra))/safe)
    wcs = astap_solution["wcs"]
    matrix = np.array([[wcs["CD1_1"], wcs["CD1_2"]], [wcs["CD2_1"], wcs["CD2_2"]]])
    dx, dy = np.linalg.solve(matrix, np.stack((xi, eta)))
    x0, y0, crop_width, crop_height, scale = astap_solution["crop"]
    proxy_x = (dx+wcs["CRPIX1"]-1)/scale + x0
    proxy_y = (crop_height*scale-(dy+wcs["CRPIX2"]))/scale + y0
    proxy_width, proxy_height = astap_solution["size"]
    raw_width, raw_height = raw_size
    points = np.stack((proxy_x*raw_width/proxy_width, proxy_y*raw_height/proxy_height), axis=-1)
    return points, denominator > 0


def solve_from_reference_stars(source_proxy: Path, raw_size: tuple[int, int],
                               reference_solution: str | Path,
                               catalogue_path: str | Path | None = None) -> dict:
    """Transfer a known plate solution only when catalogue stars confirm it."""
    reference = json.loads(Path(reference_solution).read_text(encoding="utf-8"))
    reference_raw = Path(reference["source_raw"])
    reference_astap = reference["source_astap"]
    reference_proxy_path = Path(reference_astap["source"])
    source_rgb = _read_proxy_bgr(source_proxy)
    target_rgb = _read_proxy_bgr(reference_proxy_path)
    if source_rgb is None or target_rgb is None:
        raise ValueError("已解参考帧的星点代理不可读取")
    source = cv2.cvtColor(source_rgb, cv2.COLOR_BGR2GRAY)
    target = cv2.cvtColor(target_rgb, cv2.COLOR_BGR2GRAY)
    from pretrained_detection import alignment_sky_mask
    source_sky = alignment_sky_mask(cv2.cvtColor(source_rgb, cv2.COLOR_BGR2RGB))
    target_sky = alignment_sky_mask(cv2.cvtColor(target_rgb, cv2.COLOR_BGR2RGB))

    def enhance(image):
        return cv2.normalize(cv2.subtract(image, cv2.GaussianBlur(image, (0, 0), 9)),
                             None, 0, 255, cv2.NORM_MINMAX)

    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=.006)
    source_keypoints, source_desc = sift.detectAndCompute(enhance(source), source_sky)
    target_keypoints, target_desc = sift.detectAndCompute(enhance(target), target_sky)
    if source_desc is None or target_desc is None:
        raise ValueError("同机已解帧与当前帧无可匹配实星")
    matches = cv2.BFMatcher().knnMatch(source_desc, target_desc, k=2)
    good = [group[0] for group in matches if len(group) == 2 and group[0].distance < .8*group[1].distance]
    if len(good) < 40:
        raise ValueError(f"同机星场只有 {len(good)} 对候选")
    src = np.float32([source_keypoints[match.queryIdx].pt for match in good])
    dst = np.float32([target_keypoints[match.trainIdx].pt for match in good])
    model, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 3, maxIters=50000)
    if model is None or mask is None:
        raise ValueError("同机实星不能形成可靠单应映射")
    inliers = np.flatnonzero(mask.ravel())
    spread = np.ptp(src[inliers], axis=0)
    if len(inliers) < 50 or spread[0] < source.shape[1]*.3 or spread[1] < source.shape[0]*.2:
        raise ValueError(f"同机实星内点或覆盖不足：{len(inliers)} 对")
    ordered = inliers[np.argsort(src[inliers, 0]+src[inliers, 1]*.37)]
    train, holdout = ordered[np.arange(len(ordered)) % 4 != 0], ordered[np.arange(len(ordered)) % 4 == 0]
    fitted, _ = cv2.findHomography(src[train], dst[train], cv2.USAC_MAGSAC, 2.5, maxIters=50000)
    if fitted is None:
        raise ValueError("同机实星留出复核无法拟合")
    checked = cv2.perspectiveTransform(src[holdout, None, :], fitted)[:, 0, :]
    errors = np.linalg.norm(checked-dst[holdout], axis=1)
    median, p90 = float(np.median(errors)), float(np.percentile(errors, 90))
    if median > 1.5 or p90 > 3.5:
        raise ValueError(f"同机星点留出误差过大：中位 {median:.2f}px，P90 {p90:.2f}px")
    transferred = {"ok": True, "method": "verified_reference_homography",
                   "source": str(source_proxy), "size": [source.shape[1], source.shape[0]],
                   "raw_size": list(raw_size), "reference_astap": reference_astap,
                   "reference_raw_size": reference["raw_size"],
                   "reference_source_raw": str(reference_raw), "homography": fitted.tolist(),
                   "star_matches": len(inliers), "star_residual_px": median,
                   "star_p90_px": p90, "holdout_count": len(holdout)}
    # Stationary foreground or sensor structure can yield many excellent SIFT
    # matches while the stars have moved. Require independent Siril catalogue
    # stars across the current RAW before this is a usable celestial solution.
    try:
        transferred["camera_fit"] = fit_source_camera(source_proxy, raw_size,
                                                       transferred, catalogue_path)
    except ValueError as exc:
        raise ValueError(f"同机图案匹配未获当前 RAW 真星表验证：{exc}") from exc
    return transferred


def _raw_capture_metadata(path: Path) -> tuple[datetime, str, str]:
    with tifffile.TiffFile(path) as tiff:
        tags = tiff.pages[0].tags
        if "DateTimeOriginal" not in tags:
            raise ValueError(f"原 RAW 缺少 EXIF DateTimeOriginal：{path}")
        timestamp = datetime.strptime(str(tags["DateTimeOriginal"].value),
                                      "%Y:%m:%d %H:%M:%S")
        make = str(tags["Make"].value).strip() if "Make" in tags else ""
        model = str(tags["Model"].value).strip() if "Model" in tags else ""
    return timestamp, make, model


def solve_from_sidereal_reference_stars(source_proxy: Path, raw_size: tuple[int, int],
                                        source_raw: str | Path,
                                        reference_solution: str | Path,
                                        catalogue_path: str | Path | None = None) -> dict:
    """Use same-camera sidereal rotation only to seed a fresh star catalogue fit."""
    reference = json.loads(Path(reference_solution).read_text(encoding="utf-8"))
    reference_astap = reference["source_astap"]
    reference_fit = reference_astap.get("camera_fit")
    if not reference_fit or reference_fit.get("star_matches", 0) < 25:
        raise ValueError("同机参考帧缺少已验证的全场真星镜头解")
    if tuple(reference["raw_size"]) != tuple(raw_size):
        raise ValueError("同机参考帧与当前原 RAW 尺寸不同")
    proxy = _read_proxy_bgr(source_proxy)
    if proxy is None or list(reference_fit["proxy_size"]) != [proxy.shape[1], proxy.shape[0]]:
        raise ValueError("同机参考帧与当前星点代理尺寸不同")
    current_time, current_make, current_model = _raw_capture_metadata(Path(source_raw))
    reference_time, reference_make, reference_model = _raw_capture_metadata(Path(reference["source_raw"]))
    if not (current_make and current_model and current_make == reference_make
            and current_model == reference_model):
        raise ValueError("恒星时参考仅支持 EXIF 机型完全相同的原 RAW")
    delta_seconds = (current_time-reference_time).total_seconds()
    if abs(delta_seconds) > 24 * 3600:
        raise ValueError("恒星时参考帧相距超过同一夜范围")
    # For a fixed camera, advancing the sky by delta sidereal time maps a
    # current catalogue star to the reference field at RA - delta. The
    # orientation is only a seed: current RAW stars must refit and hold out.
    delta_rad = -delta_seconds / 86164.0905 * 2 * math.pi
    params = np.asarray(reference_fit["params"], float).copy()
    params[:3] = (Rotation.from_rotvec(params[:3])
                  * Rotation.from_rotvec([0, 0, delta_rad])).as_rotvec()
    seed = json.loads(json.dumps(reference_astap))
    seed["source"] = str(source_proxy)
    seed["size"] = [proxy.shape[1], proxy.shape[0]]
    seed["raw_size"] = list(raw_size)
    seed["method"] = "sidereal_verified_camera"
    seed["reference_source_raw"] = str(reference["source_raw"])
    seed["sidereal_delta_seconds"] = delta_seconds
    seed["sidereal_seed_camera_params"] = params.tolist()
    seed["camera_fit"]["params"] = params.tolist()
    seed["camera_fit"] = fit_source_camera(source_proxy, raw_size, seed,
                                           catalogue_path, strict_seed=True)
    return seed


def _source_projection_candidates(astap: dict) -> tuple:
    """Do not reuse an unrotated TAN WCS after sidereal camera fitting."""
    if astap.get("method") == "sidereal_verified_camera":
        return (("full_camera", astap, 256), ("full_camera", astap, 512))
    tan_model = {key: value for key, value in astap.items() if key != "camera_fit"}
    return (("full_camera", astap, 256), ("tan_wcs", tan_model, 256),
            ("full_camera", astap, 512), ("tan_wcs", tan_model, 512))


def target_pixels_to_radec(target_xy: np.ndarray, params: np.ndarray,
                            width: int, crop_x: tuple[float, float] = (0., 1.)) -> np.ndarray:
    points = np.asarray(target_xy, np.float64).reshape(-1, 2)
    focal, center_x = _mercator_horizontal_geometry(width, crop_x)
    longitude = (points[:, 0] - center_x) / focal
    latitude = np.arctan(np.sinh((params[3]-points[:, 1])/focal))
    rays = np.stack((np.cos(latitude)*np.sin(longitude), -np.sin(latitude),
                     np.cos(latitude)*np.cos(longitude)), axis=-1)
    world = Rotation.from_rotvec(params[:3]).inv().apply(rays)
    return np.stack((np.rad2deg(np.arctan2(world[:, 1], world[:, 0])) % 360,
                     np.rad2deg(np.arcsin(np.clip(world[:, 2], -1, 1)))), axis=-1)


def apply_local_affine(points: np.ndarray, affine: np.ndarray,
                       origin: tuple[int, int], inverse: bool = False) -> np.ndarray:
    values = np.asarray(points, np.float64).reshape(-1, 2) - np.asarray(origin, float)
    matrix = np.asarray(affine, np.float64)
    if inverse:
        matrix = cv2.invertAffineTransform(matrix)
    return cv2.transform(values[:, None, :], matrix)[:, 0, :] + np.asarray(origin, float)


def read_panorama_source(path, *, output_bps=16):
    from meteor_composer_core import RAW_SUFFIXES, read_image, to_uint16
    from meteor_raw_io import read_rgb

    path = Path(path)
    if path.suffix.lower() in RAW_SUFFIXES:
        return read_rgb(path, output_bps=output_bps)
    pixels = to_uint16(read_image(path))
    return np.right_shift(pixels, 8).astype(np.uint8) if output_bps == 8 else pixels


def _star_centroids(rgb: np.ndarray, excluded: np.ndarray, limit: int = 1200) -> np.ndarray:
    gray = rgb[..., :3].astype(np.float32).mean(axis=2) / 65535
    signal = cv2.GaussianBlur(gray, (0, 0), 1.2) - cv2.GaussianBlur(gray, (0, 0), 7)
    median = float(np.median(signal))
    mad = float(np.median(np.abs(signal-median)))
    threshold = max(median + 5*1.4826*mad, .0015)
    peaks = (signal >= cv2.dilate(signal, np.ones((9, 9), np.uint8))) & (signal > threshold)
    peaks[:8] = False
    peaks[-8:] = False
    peaks[:, :8] = False
    peaks[:, -8:] = False
    peaks &= ~excluded
    ys, xs = np.nonzero(peaks)
    if len(xs) > limit:
        selected = np.argsort(signal[ys, xs])[-limit:]
        ys, xs = ys[selected], xs[selected]
    centers = []
    for x, y in zip(xs, ys):
        patch = np.maximum(0, signal[y-3:y+4, x-3:x+4])
        mass = patch.sum()
        if mass <= 0:
            continue
        yy, xx = np.mgrid[y-3:y+4, x-3:x+4]
        centers.append(((xx*patch).sum()/mass, (yy*patch).sum()/mass))
    return np.asarray(centers, np.float32).reshape(-1, 2)


def refine_local_star_alignment(base_tiff: Path, aligned_rgb16: Path,
                                offset_xy: tuple[int, int],
                                target_endpoints_xy: np.ndarray) -> dict:
    """Measure a local source->target correction with held-out real stars."""
    ox, oy = map(int, offset_xy)
    with tifffile.TiffFile(aligned_rgb16) as tiff:
        height, width = tiff.pages[0].shape[:2]
    base = read_tiff_region(base_tiff, (ox, oy, ox+width, oy+height))
    source = tifffile.imread(aligned_rgb16)
    if source.shape[:2] != base.shape[:2]:
        raise ValueError("源与底图局部像素网格不一致")
    line = np.rint(np.asarray(target_endpoints_xy)-[ox, oy]).astype(np.int32)
    excluded = np.zeros((height, width), np.uint8)
    cv2.line(excluded, tuple(line[0]), tuple(line[1]), 255, 35)
    excluded = excluded > 0

    def enhanced(rgb):
        gray = (rgb[..., :3].astype(np.float32).mean(axis=2) / 257).astype(np.uint8)
        return cv2.normalize(cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 10)),
                             None, 0, 255, cv2.NORM_MINMAX)

    sift = cv2.SIFT_create(nfeatures=10000, contrastThreshold=.006)
    target_keypoints, target_features = sift.detectAndCompute(enhanced(base), (~excluded).astype(np.uint8)*255)
    source_keypoints, source_features = sift.detectAndCompute(enhanced(source), (~excluded).astype(np.uint8)*255)
    if target_features is None or source_features is None:
        raise ValueError("局部 ROI 没有足够恒星特征")
    candidates = cv2.BFMatcher().knnMatch(source_features, target_features, k=2)
    pairs = [group[0] for group in candidates if len(group) == 2 and group[0].distance < .8*group[1].distance]
    if len(pairs) < 8:
        raise ValueError(f"局部星场只有 {len(pairs)} 对 SIFT 候选")
    source_points = np.float32([source_keypoints[pair.queryIdx].pt for pair in pairs])
    target_points = np.float32([target_keypoints[pair.trainIdx].pt for pair in pairs])
    seed, seed_mask = cv2.estimateAffinePartial2D(source_points, target_points,
        method=cv2.RANSAC, ransacReprojThreshold=6, maxIters=50000, refineIters=20)
    seed_count = int(seed_mask.sum()) if seed_mask is not None else 0
    if seed is None or seed_count < 6:
        raise ValueError(f"局部星场几何内点不足：{seed_count}")
    target_centers = _star_centroids(base, excluded)
    source_centers = _star_centroids(source, excluded)
    if min(len(target_centers), len(source_centers)) < 100:
        raise ValueError("局部星场可测星心不足")
    predicted = cv2.transform(source_centers[:, None, :], seed)[:, 0, :]
    tree = cKDTree(target_centers)
    distance, nearest = tree.query(predicted, distance_upper_bound=5)
    matched = np.flatnonzero(np.isfinite(distance))
    # Count a target star at most once and require a strong excess over null
    # displacements. Dense-field chance neighbours otherwise look plausible.
    matched = sorted(matched, key=lambda index: distance[index])
    used = set()
    unique = []
    for index in matched:
        target_index = int(nearest[index])
        if target_index not in used:
            used.add(target_index)
            unique.append(index)
    null_counts = []
    for shift in ((70, 0), (0, 70), (-70, -70)):
        null_distance, _ = tree.query(predicted + shift, distance_upper_bound=5)
        null_counts.append(int(np.isfinite(null_distance).sum()))
    if len(unique) < max(40, 2.5*max(null_counts)):
        raise ValueError(f"局部星心对应不显著：{len(unique)} 对；平移空检最多 {max(null_counts)} 对")
    unique = np.asarray(sorted(unique, key=lambda index: (source_centers[index, 0], source_centers[index, 1])))
    train, test = unique[np.arange(len(unique)) % 4 != 0], unique[np.arange(len(unique)) % 4 == 0]
    corrected, inlier_mask = cv2.estimateAffinePartial2D(
        source_centers[train], target_centers[nearest[train]], method=cv2.RANSAC,
        ransacReprojThreshold=3, maxIters=50000, refineIters=20)
    if corrected is None or inlier_mask is None:
        raise ValueError("局部星心修正模型失败")
    held = np.linalg.norm(cv2.transform(source_centers[test, None, :], corrected)[:, 0, :]
                          - target_centers[nearest[test]], axis=1)
    median, p90 = float(np.median(held)), float(np.percentile(held, 90))
    if int(inlier_mask.sum()) < 30 or len(test) < 20 or median > 5 or p90 > 10:
        raise ValueError(f"局部星点留出误差过大：{len(test)} 颗，中位 {median:.1f}px，P90 {p90:.1f}px")
    return {"affine": corrected.tolist(), "origin_xy": [ox, oy],
            "sift_inliers": seed_count, "star_matches": len(unique),
            "null_counts": null_counts, "train_inliers": int(inlier_mask.sum()),
            "holdout_count": len(test), "median_residual_px": median,
            "p90_residual_px": p90}


def render_aligned_track_roi(solution_path: str | Path, source_raw: str | Path,
                              track_id: str, output_dir: str | Path,
                              *, allow_provisional: bool = False,
                              replacement_path: str | Path | None = None,
                              declared_color_space: str = "") -> dict:
    """Regenerate an untouched RGB16 source ROI from the original RAW for export."""
    solution = json.loads(Path(solution_path).read_text(encoding="utf-8"))
    raw_path = Path(source_raw).resolve()
    if raw_path != Path(solution["source_raw"]).resolve():
        raise ValueError("解算记录与流星原片路径不一致")
    track = next((item for item in solution["tracks"] if item["id"] == track_id), None)
    if track is None:
        raise KeyError(f"解算记录中没有轨迹 {track_id}")
    if track.get("geometry_status", track.get("status")) != "verified" and not allow_provisional:
        raise ValueError(f"轨迹尚未验证星点对齐：{track_id}")
    width, height = map(int, solution["base_size"])
    endpoints = np.asarray(track["target_endpoints_xy"], np.float64)
    margin = int(track.get("roi_margin_px", 256))
    x0, y0 = np.maximum(0, np.floor(endpoints.min(axis=0)-margin).astype(int))
    x1, y1 = np.minimum((width, height), np.ceil(endpoints.max(axis=0)+margin).astype(int))
    if x1 <= x0 or y1 <= y0:
        raise ValueError("轨迹投影落在银拱画布外")
    if (x1-x0)*(y1-y0) > 24_000_000:
        raise ValueError("单轨局部范围过大，需拆分或人工复核后导出")
    raw_size = tuple(solution["raw_size"])
    if replacement_path:
        from panorama_replacement import validate_replacement
        geometry = validate_replacement(raw_path, replacement_path, declared_color_space)
        source_pixels = tifffile.imread(replacement_path)
        if tuple(geometry["raw_size"]) != raw_size:
            raise ValueError("替换素材对应的 RAW 与解算原片尺寸不一致")
    else:
        source_pixels = read_panorama_source(raw_path, output_bps=16)
        if (source_pixels.shape[1], source_pixels.shape[0]) != raw_size:
            raise ValueError("RAW 尺寸与星图解算时不一致")
    rows, cols = np.mgrid[y0:y1, x0:x1]
    target_xy = np.stack((cols.ravel(), rows.ravel()), axis=-1)
    if track.get("local_affine"):
        target_xy = apply_local_affine(target_xy, track["local_affine"], track["affine_origin_xy"], inverse=True)
    radec = target_pixels_to_radec(target_xy, np.asarray(solution["target_params"], float), width,
                                   tuple(solution.get("crop_x", (0., 1.))))
    source_xy, front = radec_to_source_pixels(radec, raw_size,
                                               track.get("source_astap", solution["source_astap"]))
    if replacement_path:
        source_xy = cv2.transform(source_xy[:, None, :],
                                  np.asarray(geometry["raw_to_replacement_affine"], float))[:, 0, :]
        pixel_size = tuple(geometry["replacement_size"])
    else:
        pixel_size = raw_size
    map_x = np.nan_to_num(source_xy[:, 0], nan=-1).reshape(rows.shape).astype(np.float32)
    map_y = np.nan_to_num(source_xy[:, 1], nan=-1).reshape(rows.shape).astype(np.float32)
    valid = front & np.isfinite(source_xy).all(axis=1)
    valid &= (source_xy[:, 0] >= 0) & (source_xy[:, 0] < pixel_size[0]-1)
    valid &= (source_xy[:, 1] >= 0) & (source_xy[:, 1] < pixel_size[1]-1)
    aligned = cv2.remap(source_pixels, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    aligned.reshape(-1, 3)[~valid] = 0
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{track_id}_aligned_rgb16.tif"
    tifffile.imwrite(target, aligned, photometric="rgb", compression="zlib")
    return {"aligned_rgb16": str(target), "aligned_offset_xy": [int(x0), int(y0)],
            "aligned_size": [int(x1-x0), int(y1-y0)], "support_fraction": float(valid.mean())}


def solve_panorama_alignment(base_tiff: str | Path, reference_pts: str | Path,
                             source_raw: str | Path, tracks: list[dict],
                             output_dir: str | Path, *, anchors: list[dict] | None = None,
                             catalogue_path: str | Path | None = None,
                             reference_source_solution: str | Path | None = None,
                             sidereal_reference_solution: str | Path | None = None,
                             target_transfer_manifest: str | Path | None = None,
                             cancel_event=None, check_cancelled=lambda: None) -> dict:
    """Align one RAW's confirmed tracks to a user-anchored PTGui Mercator.

    Each source is plate-solved afresh. Original RAW, PTS and base are read-only.
    Tracks with insufficient local star evidence remain review items.
    """
    from experiments.winter_milky_way.winter_astrometry import solve as solve_astap
    base_tiff, reference_pts, source_raw = map(lambda path: Path(path).resolve(),
                                               (base_tiff, reference_pts, source_raw))
    for path in (base_tiff, reference_pts, source_raw):
        if not path.is_file():
            raise FileNotFoundError(path)
    base_width, base_height = panorama_size(base_tiff)
    pts_bytes = reference_pts.read_bytes()
    project = json.loads(pts_bytes.decode("utf-8-sig"))["project"]
    panorama = project.get("panoramaparams", {})
    if panorama.get("projection") != "mercator" or abs(float(panorama.get("hfov", 0))-360) > 1:
        raise ValueError("当前银拱模式要求原 PTS 为 360° Mercator 投影")
    crop = panorama.get("outputcrop", [])
    if len(crop) != 4:
        raise ValueError("原 PTS 缺少横向裁切信息")
    crop_x = (float(crop[0]), float(crop[2]))
    _mercator_horizontal_geometry(base_width, crop_x)
    if not tracks:
        raise ValueError("没有已确认的流星轨迹；请选择具体轨迹或手动补标")
    if target_transfer_manifest is not None:
        from panorama_anchor_transfer import load_transfer
        transferred = load_transfer(target_transfer_manifest, base_tiff, reference_pts)
        if not np.allclose(transferred["target_crop_x"], crop_x, atol=1e-12):
            raise ValueError("目标真星传递的 PTS 裁切与当前底图不一致")
        checked_anchors = transferred["anchors"]
        params = np.asarray(transferred["params"], float)
        holdout = transferred["holdout"]
        hold_world = np.array([[row["ra_deg"], row["dec_deg"]] for row in holdout])
        hold_xy = np.array([[row["x"], row["y"]] for row in holdout])
        hold_error = np.linalg.norm(project_sky_mercator(hold_world, params,
                                                         base_width, crop_x) - hold_xy, axis=1)
        if np.median(hold_error) > 8 or np.percentile(hold_error, 90) > 15:
            raise ValueError("目标原底真星留出重新复核未通过")
        target_fit = {"params": params.tolist(), "width": base_width, "height": base_height,
                      "crop_x": list(crop_x), "method": "original_panorama_star_transfer",
                      "transfer_manifest": str(Path(target_transfer_manifest).resolve()),
                      "holdout_count": len(holdout),
                      "holdout_median_px": float(np.median(hold_error)),
                      "holdout_p90_px": float(np.percentile(hold_error, 90))}
    elif anchors is not None:
        if len(anchors) < 4:
            raise ValueError("银拱需要至少四颗已辨认亮星作初始定位")
        checked_anchors = []
        for anchor in anchors:
            name = str(anchor["name"])
            star = lookup_star(name, catalogue_path)
            ra, dec = float(anchor.get("ra_deg", star["ra_deg"])), float(anchor.get("dec_deg", star["dec_deg"]))
            if abs(ra-star["ra_deg"]) > .01 or abs(dec-star["dec_deg"]) > .01:
                raise ValueError(f"亮星 {name} 的天球坐标与 Siril 星表不符")
            x, y = float(anchor["x"]), float(anchor["y"])
            if not (0 <= x < base_width and 0 <= y < base_height):
                raise ValueError(f"亮星 {name} 坐标超出底图")
            checked_anchors.append({"name": name, "ra_deg": ra, "dec_deg": dec, "x": x, "y": y})
        radec = np.array([[star["ra_deg"], star["dec_deg"]] for star in checked_anchors])
        target_points = np.array([[star["x"], star["y"]] for star in checked_anchors])
        target_fit = fit_mercator_from_anchors(radec, target_points, base_width, base_height, crop_x)
        if target_fit["median_residual_px"] > 120:
            raise ValueError(f"银拱亮星位置互相冲突，中位误差 {target_fit['median_residual_px']:.0f}px；请核对星名和点击位置")

    check_cancelled()
    output_root = Path(output_dir).resolve()
    if output_root == base_tiff.parent or output_root == source_raw.parent or output_root == reference_pts.parent:
        raise ValueError("输出目录必须与底图、原片及原 PTS 分开")
    run_dir = output_root / ("panorama_align_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir(parents=True)
    rgb = read_panorama_source(source_raw, output_bps=8)
    raw_height, raw_width = rgb.shape[:2]
    proxy_width = min(raw_width, 1400)
    proxy_height = round(raw_height*proxy_width/raw_width)
    proxy = cv2.resize(rgb, (proxy_width, proxy_height), interpolation=cv2.INTER_AREA)
    del rgb
    proxy_path = run_dir / "source_stars.jpg"
    encoded = cv2.imencode(".jpg", cv2.cvtColor(proxy, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
    proxy_path.write_bytes(encoded.tobytes())
    astap = None
    attempts = []
    if sidereal_reference_solution is not None:
        try:
            astap = solve_from_sidereal_reference_stars(
                proxy_path, (raw_width, raw_height), source_raw,
                sidereal_reference_solution, catalogue_path)
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            attempts.append(f"恒星时同机真星引导：{type(exc).__name__}: {exc}")
    if astap is None and reference_source_solution is not None:
        try:
            astap = solve_from_reference_stars(
                proxy_path, (raw_width, raw_height), reference_source_solution,
                catalogue_path)
        except (OSError, ValueError, KeyError, cv2.error) as exc:
            attempts.append(f"同机参考星点引导：{type(exc).__name__}: {exc}")
    if astap is None:
        for crop_width, crop_height, fovs in (
            (.8, .75, (55, 60, 65, 70, 45, 40, 35, 80)),
            (.8, .45, (35, 40, 45, 50, 55, 60)),
            (.65, .45, (35, 45, 55, 65, 75)),
            (.9, .5, (35, 45, 55, 65, 75)),
        ):
            check_cancelled()
            candidate = solve_astap(proxy_path, fovs=fovs,
                                    crop_fraction=crop_width, height_fraction=crop_height, cancel=cancel_event)
            attempts.extend(candidate.get("attempts", []))
            if candidate.get("ok"):
                astap = candidate
                break
    if astap is None:
        for center in _star_rich_crop_centers(proxy):
            check_cancelled()
            candidate = solve_astap(proxy_path, fovs=(20, 25, 30, 35, 40), timeout=15,
                                    crop_fraction=.4, height_fraction=.4,
                                    crop_center_xy=center, cancel=cancel_event)
            attempts.extend(candidate.get("attempts", []))
            if candidate.get("ok"):
                astap = candidate
                break
    if astap is None:
        astap = {"ok": False, "attempts": attempts}
    if not astap.get("ok"):
        reference_attempts = [item for item in attempts if item.startswith("同机参考星点引导：")]
        recent_blind = [item for item in attempts if not item.startswith("同机参考星点引导：")][-3:]
        raise ValueError("原 RAW 星图盲解失败；请检查 ASTAP/W08 安装或改用人工同星初始引导："
                         + "；".join(reference_attempts[-1:] + recent_blind))
    if not astap.get("camera_fit"):
        astap["camera_fit"] = fit_source_camera(proxy_path, (raw_width, raw_height),
                                                 astap, catalogue_path)
    if anchors is None and target_transfer_manifest is None:
        from panorama_relative_alignment import _gray, match_panorama_stars

        check_cancelled()
        base_proxy = run_dir / "base_proxy.jpg"
        pw, ph = make_panorama_proxy(base_tiff, base_proxy, width=8000)
        stars = match_panorama_stars(cv2.cvtColor(proxy, cv2.COLOR_RGB2GRAY), _gray(base_proxy),
                                     check_cancelled)
        source_xy = np.asarray(stars["source_star_xy"]) * [raw_width/proxy_width, raw_height/proxy_height]
        target_xy = np.asarray(stars["base_star_xy"]) * [base_width/pw, base_height/ph]
        radec = source_pixels_to_radec(source_xy, (raw_width, raw_height), astap)
        target_fit = fit_mercator_from_anchors(radec, target_xy, base_width, base_height, crop_x)
        if target_fit["median_residual_px"] > max(8, 4 * base_width / pw):
            raise ValueError("自动定位的银拱星点偏差过大，请手动配对锚星")
        target_fit["method"] = "matched_base_stars"
        checked_anchors = [{"ra_deg": float(ra), "dec_deg": float(dec), "x": float(x), "y": float(y)}
                           for (ra, dec), (x, y) in zip(radec, target_xy)]
    solution = {"format": "MeteorStudioPanoramaAlignment", "version": 1,
                "base_path": str(base_tiff), "base_size": [base_width, base_height],
                "reference_pts": str(reference_pts),
                "reference_pts_sha256": hashlib.sha256(pts_bytes).hexdigest(),
                "projection": "mercator", "crop_x": list(crop_x),
                "target_params": target_fit["params"],
                "target_anchor_fit": target_fit, "anchors": checked_anchors,
                "source_raw": str(source_raw), "raw_size": [raw_width, raw_height],
                "source_astap": astap, "tracks": []}
    for item in tracks:
        check_cancelled()
        track_id = str(item["id"])
        endpoints = item.get("raw_endpoints_xy") or item.get("source_endpoints_xy") or item.get("endpoints_xy")
        source_points = np.asarray(endpoints, float)
        if source_points.shape != (2, 2) or not np.isfinite(source_points).all():
            raise ValueError(f"轨迹 {track_id} 的 RAW 端点无效")
        if not ((source_points[:, 0] >= 0).all() and (source_points[:, 0] < raw_width).all()
                and (source_points[:, 1] >= 0).all() and (source_points[:, 1] < raw_height).all()):
            raise ValueError(f"轨迹 {track_id} 的 RAW 端点超出原片")
        sky_points = source_pixels_to_radec(source_points, (raw_width, raw_height), astap)
        target_xy = project_sky_mercator(sky_points, np.asarray(target_fit["params"]), base_width, crop_x)
        within = ((target_xy[:, 0] >= 0) & (target_xy[:, 0] < base_width)
                  & (target_xy[:, 1] >= 0) & (target_xy[:, 1] < base_height))
        status = "provisional" if within.all() else "out_of_frame"
        solution["tracks"].append({"id": track_id, "raw_endpoints_xy": source_points.tolist(),
                                    "radec_endpoints_deg": sky_points.tolist(),
                                    "target_endpoints_xy": target_xy.tolist(),
                                    "status": status, "geometry_status": status,
                                    "visibility_status": "unknown", "target_sky_fraction": None,
                                    "reason": "" if within.all() else "轨迹投影超出底图，保留待处理",
                                    "roi_margin_px": 256})
    solution_path = run_dir / "alignment_solution.json"
    solution_path.write_text(json.dumps(solution, ensure_ascii=False, indent=2), encoding="utf-8")
    results = []
    for track in solution["tracks"]:
        check_cancelled()
        result = {"id": track["id"], "source_raw": str(source_raw),
                  "raw_size": [raw_width, raw_height], "raw_endpoints_xy": track["raw_endpoints_xy"],
                  "base_size": [base_width, base_height], "target_endpoints_xy": track["target_endpoints_xy"],
                  "alignment_solution": str(solution_path), "status": track["status"],
                  "geometry_status": track["geometry_status"],
                  "visibility_status": "unknown", "target_sky_fraction": None,
                  "reason": track["reason"], "residual_px": None}
        errors = []
        # The direct TAN WCS can be better around its measured centre than a
        # radial whole-frame fit. Both paths must pass the same independent
        # target-star holdout gate; retain the first accepted result.
        candidates = _source_projection_candidates(astap)
        for model_name, source_model, margin in candidates:
            source_points = np.asarray(track["raw_endpoints_xy"], float)
            sky_points = source_pixels_to_radec(source_points, (raw_width, raw_height), source_model)
            target_xy = project_sky_mercator(sky_points, np.asarray(target_fit["params"]), base_width, crop_x)
            track["radec_endpoints_deg"] = sky_points.tolist()
            track["target_endpoints_xy"] = target_xy.tolist()
            track["source_astap"] = source_model
            track["source_model"] = model_name
            track["roi_margin_px"] = margin
            track.pop("local_affine", None)
            track.pop("affine_origin_xy", None)
            within = ((target_xy[:, 0] >= 0) & (target_xy[:, 0] < base_width)
                      & (target_xy[:, 1] >= 0) & (target_xy[:, 1] < base_height))
            if not within.all():
                errors.append(f"{model_name}: 轨迹投影超出底图")
                continue
            track["status"] = "provisional"
            track["geometry_status"] = "provisional"
            solution_path.write_text(json.dumps(solution, ensure_ascii=False, indent=2), encoding="utf-8")
            try:
                preview = render_aligned_track_roi(solution_path, source_raw, track["id"],
                                                    run_dir / "coarse_rois" / f"{model_name}_{margin}",
                                                    allow_provisional=True)
                refinement = refine_local_star_alignment(base_tiff, Path(preview["aligned_rgb16"]),
                                                          tuple(preview["aligned_offset_xy"]),
                                                          np.asarray(track["target_endpoints_xy"]))
                track["target_endpoints_xy"] = apply_local_affine(
                    track["target_endpoints_xy"], refinement["affine"], refinement["origin_xy"]).tolist()
                track["local_affine"] = refinement["affine"]
                track["affine_origin_xy"] = refinement["origin_xy"]
                track["star_evidence"] = refinement
                track["geometry_status"] = result["geometry_status"] = "verified"
                track["status"] = result["status"] = "review_visibility"
                track["reason"] = result["reason"] = "几何已验证；目标地景遮挡尚未审核"
                result["target_endpoints_xy"] = track["target_endpoints_xy"]
                result["residual_px"] = refinement["median_residual_px"]
                result["source_model"] = model_name
                solution_path.write_text(json.dumps(solution, ensure_ascii=False, indent=2), encoding="utf-8")
                result.update(render_aligned_track_roi(solution_path, source_raw, track["id"],
                                                       run_dir / "aligned_rois"))
                if result["support_fraction"] < .95:
                    track["reason"] = result["reason"] = "源投影局部有无效像素，需审核画外与边缘"
                break
            except Exception as exc:
                errors.append(f"{model_name}: {exc}")
        else:
            track["status"] = result["status"] = "review"
            track["geometry_status"] = result["geometry_status"] = "review"
            track["reason"] = result["reason"] = "；".join(errors)
            result["target_endpoints_xy"] = track["target_endpoints_xy"]
        results.append(result)
    solution_path.write_text(json.dumps(solution, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {"format": "MeteorStudioPanoramaAlignmentManifest", "version": 1,
                "base_path": str(base_tiff), "base_size": [base_width, base_height],
                "reference_pts": str(reference_pts), "alignment_solution": str(solution_path),
                "tracks": results}
    manifest_path = run_dir / "alignment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "solution_path": str(solution_path),
            "tracks": results, "target_anchor_fit": target_fit}


def solve_panorama_alignment_batch(base_tiff: str | Path, reference_pts: str | Path,
                                   sources: list[dict], output_dir: str | Path, *,
                                   anchors: list[dict],
                                   catalogue_path: str | Path | None = None,
                                   target_transfer_manifest: str | Path | None = None) -> dict:
    """Continue other RAW frames when one frame cannot be solved."""
    if not sources:
        raise ValueError("批量对齐需要至少一张原 RAW")
    output_root = Path(output_dir).resolve()
    protected = {Path(base_tiff).resolve().parent, Path(reference_pts).resolve().parent}
    protected.update(Path(item.get("source_raw") or ".").resolve().parent for item in sources)
    if output_root in protected:
        raise ValueError("批量输出目录必须与底图、原 PTS 和全部原 RAW 目录分开")
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / ("panorama_batch_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    run_dir.mkdir()
    all_tracks = []
    frames = []
    for index, item in enumerate(sources):
        source_raw = str(item.get("source_raw") or "")
        tracks = item.get("tracks") or []
        try:
            result = solve_panorama_alignment(base_tiff, reference_pts, source_raw,
                                              tracks, run_dir / "frames", anchors=anchors,
                                              catalogue_path=catalogue_path,
                                              reference_source_solution=item.get("reference_source_solution"),
                                              sidereal_reference_solution=item.get("sidereal_reference_solution"),
                                              target_transfer_manifest=target_transfer_manifest)
            frame = {"source_raw": source_raw, "status": "completed",
                     "manifest_path": result["manifest_path"], "solution_path": result["solution_path"],
                     "direct_astap": json.loads(Path(result["solution_path"]).read_text(encoding="utf-8"))
                         ["source_astap"].get("method") not in
                         ("verified_reference_homography", "sidereal_verified_camera"),
                     "tracks": len(result["tracks"])}
            all_tracks.extend(result["tracks"])
        except Exception as exc:
            frame = {"source_raw": source_raw, "status": "failed", "reason": str(exc),
                     "tracks": len(tracks)}
            for track in tracks:
                all_tracks.append({"id": str(track.get("id") or f"frame_{index}"),
                                   "source_raw": source_raw, "status": "failed_source_alignment",
                                   "geometry_status": "failed", "visibility_status": "unknown",
                                   "target_sky_fraction": None, "reason": str(exc)})
        frames.append(frame)
    manifest = {"format": "MeteorStudioPanoramaAlignmentManifest", "version": 1,
                "base_path": str(Path(base_tiff).resolve()), "reference_pts": str(Path(reference_pts).resolve()),
                "tracks": all_tracks, "frames": frames}
    manifest_path = run_dir / "alignment_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"manifest_path": str(manifest_path), "frames": frames, "tracks": all_tracks,
            "completed_frames": sum(frame["status"] == "completed" for frame in frames),
            "failed_frames": sum(frame["status"] == "failed" for frame in frames)}
