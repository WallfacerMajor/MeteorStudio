"""Local, read-only plate solving and review locations for the winter workspace.

ASTAP runs on a disposable RGB16 crop. Catalogue coordinates identify candidates;
they never provide pixel brightness or a finished enhancement mask.
"""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
import subprocess
import tempfile
from dataclasses import dataclass

import cv2
import numpy as np
import tifffile


@dataclass(frozen=True)
class Target:
    name: str
    catalogue: str
    ra: float
    dec: float
    radius_deg: float
    layer: str = "emission"


# Approximate review envelopes, deliberately wider than bright cores. They are
# clipped by measured emission/galaxy signal before becoming editable masks.
TARGETS = (
    Target("巴纳德环", "Sh2-276", 81.86715, -3.965235, 10.0),
    Target("玫瑰星云", "NGC 2237", 98.0, 4.98, 1.1),
    Target("猎户座大星云", "NGC 1976", 83.822, -5.391, 1.1),
    Target("加州星云", "NGC 1499", 60.84, 36.37, 2.8),
    Target("北美洲星云", "NGC 7000", 314.70, 44.33, 2.8),
    Target("心脏星云", "IC 1805", 38.0, 61.45, 2.5),
    Target("灵魂星云", "IC 1848", 42.0, 60.43, 2.3),
    Target("Lambda Orionis 环", "Sh2-264", 83.802195, 9.933444, 5.0),
    Target("面纱星云", "NGC 6992", 312.8, 31.7, 2.0),
    Target("仙王座象鼻星云", "IC 1396", 324.75, 57.5, 2.4),
)


def astap_install():
    home = Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share")
    root = Path(os.environ.get("METEOR_ASTAP_HOME", home / "MeteorStudio" / "WinterMilkyWay" / "astap-w08"))
    executable = Path(os.environ.get("METEOR_ASTAP_CLI", root / ("astap_cli.exe" if os.name == "nt" else "astap_cli")))
    database = Path(os.environ.get("METEOR_ASTAP_DATABASE", root))
    if not executable.is_file() or not list(database.glob("w08_*.001")):
        raise FileNotFoundError("未找到本机 ASTAP CLI 或 W08 星表；设置 METEOR_ASTAP_CLI/METEOR_ASTAP_DATABASE")
    return executable, database


def siril_catalogue():
    value = os.environ.get("METEOR_SIRIL_CATALOGUE")
    options = [Path(value)] if value else []
    options += [Path("C:/Program Files/Siril/share/siril/catalogue"),
                Path("/usr/share/siril/catalogue"), Path("/opt/homebrew/share/siril/catalogue")]
    return next((p for p in options if (p / "stars.csv").is_file()), None)


def _read_rgb(path):
    image = (tifffile.imread(path) if Path(path).suffix.lower() in (".tif", ".tiff")
             else cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8),
                               cv2.IMREAD_UNCHANGED))
    if image is None or image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("解算需要已显影的 RGB 照片")
    if image.shape[2] > 3:
        image = image[:, :, :3]
    if Path(path).suffix.lower() not in (".tif", ".tiff"):
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def _prepare_crop(image, fraction=.46, height_fraction=.54, scale=2,
                  center_xy=(.5, .5)):
    h, w = image.shape[:2]
    cw, ch = max(64, round(w*fraction)), max(64, round(h*height_fraction))
    cw, ch = min(cw, w), min(ch, h)
    cx, cy = map(float, center_xy)
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (cx, cy)):
        raise ValueError("星场裁切中心须位于图像范围内")
    x0 = max(0, min(w-cw, round(cx*w-cw/2)))
    y0 = max(0, min(h-ch, round(cy*h-ch/2)))
    crop = image[y0:y0+ch, x0:x0+cw]
    crop = cv2.resize(crop, (cw*scale, ch*scale), interpolation=cv2.INTER_CUBIC)
    if crop.dtype != np.uint16:
        if crop.dtype == np.uint8:
            crop = crop.astype(np.uint16)*257
        else:
            crop = np.rint(np.clip(crop, 0, 1)*65535).astype(np.uint16)
    return crop, (x0, y0, cw, ch, scale)


def parse_ini(path):
    values = {}
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip().upper()] = value.strip()
    if values.get("PLTSOLVD", "").upper() != "T":
        raise ValueError("ASTAP 未找到可信星图")
    names = ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CD1_1", "CD1_2", "CD2_1", "CD2_2")
    result = {name: float(values[name]) for name in names}
    if not all(math.isfinite(v) for v in result.values()):
        raise ValueError("ASTAP 星图坐标无效")
    return result


def sky_to_crop(ra, dec, wcs, crop_height):
    """ICRS degrees to top-left crop pixels through FITS TAN, with FITS y flipped."""
    ra0, dec0 = np.deg2rad([wcs["CRVAL1"], wcs["CRVAL2"]])
    ra, dec = np.deg2rad(np.asarray(ra, float)), np.deg2rad(np.asarray(dec, float))
    dra = (ra-ra0+np.pi) % (2*np.pi)-np.pi
    denominator = np.sin(dec0)*np.sin(dec)+np.cos(dec0)*np.cos(dec)*np.cos(dra)
    xi = np.cos(dec)*np.sin(dra)/denominator * 180/np.pi
    eta = (np.cos(dec0)*np.sin(dec)-np.sin(dec0)*np.cos(dec)*np.cos(dra))/denominator * 180/np.pi
    matrix = np.array([[wcs["CD1_1"], wcs["CD1_2"]], [wcs["CD2_1"], wcs["CD2_2"]]])
    dx, dy = np.linalg.solve(matrix, np.stack((xi, eta)).reshape(2, -1))
    x = dx+wcs["CRPIX1"]-1
    y = crop_height-(dy+wcs["CRPIX2"])
    return x, y, denominator


def _catalogue_stars(folder):
    with (folder / "stars.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                mag = float(row["mag"])
                if mag <= 6.8:
                    yield float(row["ra"]), float(row["dec"]), mag
            except (KeyError, ValueError):
                continue


def _unique_matches(predicted, observed, threshold=10):
    pairs = []
    for start in range(0, len(predicted), 100):
        block = predicted[start:start+100]
        d2 = ((block[:, None, :]-observed[None, :, :])**2).sum(axis=2)
        nearest = d2.argmin(axis=1)
        for j, index in enumerate(nearest):
            distance = math.sqrt(float(d2[j, index]))
            if distance < threshold:
                pairs.append((distance, start+j, int(index)))
    pairs.sort()
    used_predictions, used_observations, distances = set(), set(), []
    for distance, prediction, observation in pairs:
        if prediction not in used_predictions and observation not in used_observations:
            distances.append(distance)
            used_predictions.add(prediction)
            used_observations.add(observation)
    return len(distances), float(np.median(distances)) if distances else float("inf")


def _verify_stars(crop, wcs, folder):
    if folder is None:
        return 0, float("inf")
    mono = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY).astype(np.float32)
    small = cv2.GaussianBlur(mono, (0, 0), 2.0)
    peaks = small-cv2.GaussianBlur(small, (0, 0), 12.0)
    cutoff = max(float(np.percentile(peaks, 99.3)), float(np.std(peaks))*1.4)
    points = cv2.goodFeaturesToTrack(peaks, 1000, .015, 6, mask=(peaks > cutoff).astype(np.uint8))
    if points is None:
        return 0, float("inf")
    observed = points.reshape(-1, 2)
    stars = np.asarray(list(_catalogue_stars(folder)), float)
    x, y, valid = sky_to_crop(stars[:, 0], stars[:, 1], wcs, crop.shape[0])
    visible = (valid > 0) & (x > 10) & (y > 10) & (x < crop.shape[1]-10) & (y < crop.shape[0]-10)
    predicted = np.stack((x[visible], y[visible]), axis=1)
    if len(predicted) == 0:
        return 0, float("inf")
    matches, residual = _unique_matches(predicted, observed)
    null_counts = [_unique_matches(predicted+np.array(offset), observed)[0]
                   for offset in ((47, 31), (-53, 29), (41, -61), (-37, -43))]
    if matches < max(10, np.median(null_counts)*1.7):
        return 0, float("inf")
    return matches, residual


def _target_catalogue(folder):
    found = {}
    if folder:
        for filename in ("sh2.csv", "ngc.csv", "ic.csv"):
            path = folder / filename
            if not path.is_file():
                continue
            with path.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    found[row["name"].replace(" ", "").upper()] = row
    return found


def located_targets(wcs, crop_info, image_size, catalogue=None):
    x0, y0, cw, ch, scale = crop_info
    w, h = image_size
    records = _target_catalogue(catalogue)
    result = []
    for target in TARGETS:
        record = records.get(target.catalogue.replace(" ", "").upper())
        ra, dec = (float(record["ra"]), float(record["dec"])) if record else (target.ra, target.dec)
        x, y, valid = sky_to_crop([ra], [dec], wcs, ch*scale)
        px, py = x0+x[0]/scale, y0+y[0]/scale
        degrees_per_pixel = np.linalg.norm([wcs["CD1_1"], wcs["CD2_1"]])*scale
        radius = target.radius_deg/max(degrees_per_pixel, 1e-8)
        if valid[0] > 0 and -radius < px < w+radius and -radius < py < h+radius:
            result.append(dict(name=target.name, catalogue=target.catalogue, layer=target.layer,
                               x=float(px), y=float(py), radius=float(radius), ra=ra, dec=dec))
    return result


def galactic_centerline(wcs, crop_info, image_size):
    """Projected IAU galactic equator, as an optional editable line suggestion."""
    # J2000 ICRS -> Galactic rotation; transpose converts back to ICRS.
    rotation = np.array([[-.0548755604, -.8734370902, -.4838350155],
                         [.4941094279, -.4448296300, .7469822445],
                         [-.8676661490, -.1980763734, .4559837762]])
    longitude = np.deg2rad(np.arange(0, 360, .25))
    xyz = np.stack((np.cos(longitude), np.sin(longitude), np.zeros_like(longitude)))
    equatorial = rotation.T @ xyz
    ra = np.rad2deg(np.arctan2(equatorial[1], equatorial[0])) % 360
    dec = np.rad2deg(np.arcsin(equatorial[2]))
    x0, y0, cw, ch, scale = crop_info
    w, h = image_size
    x, y, valid = sky_to_crop(ra, dec, wcs, ch*scale)
    x, y = x0+x/scale, y0+y/scale
    inside = (valid > 0) & (x >= 0) & (x < w) & (y >= 0) & (y < h)
    # Circular sequence may straddle longitude zero.
    doubled = np.r_[inside, inside]
    starts = np.flatnonzero(doubled & ~np.r_[False, doubled[:-1]])
    spans = [(s, min(len(doubled), np.flatnonzero(~doubled[s:])[0]+s) if (~doubled[s:]).any() else len(doubled)) for s in starts]
    spans = [(s, min(e, s+len(inside))) for s, e in spans if s < len(inside)]
    if not spans:
        return []
    start, end = max(spans, key=lambda span: span[1]-span[0])
    if end-start < 8:
        return []
    indexes = list(dict.fromkeys(np.linspace(start, end-1, min(24, end-start)).astype(int) % len(inside)))
    return [[float(x[i]/w), float(y[i]/h)] for i in indexes]


def solve(path, *, fovs=(35, 38, 30, 45), timeout=45, crop_fraction=.46, height_fraction=.54,
          crop_center_xy=(.5, .5), cancel=None):
    """Solve only a temporary crop. Returns locations when ASTAP and star checks agree."""
    source = Path(path)
    image = _read_rgb(source)
    crop, info = _prepare_crop(image, crop_fraction, height_fraction,
                               center_xy=crop_center_xy)
    executable, database = astap_install()
    catalogue = siril_catalogue()
    attempts = []
    with tempfile.TemporaryDirectory(prefix="meteor-astrometry-") as directory:
        temp = Path(directory)
        input_path = temp / "crop.tif"
        tifffile.imwrite(input_path, crop, photometric="rgb", compression=None)
        for index, fov in enumerate(fovs):
            if cancel is not None and cancel.is_set():
                raise InterruptedError("解算已取消")
            stem = temp / f"solve{index}"
            command = [str(executable), "-d", str(database), "-D", "W08", "-f", str(input_path),
                       "-r", "180", "-fov", str(float(fov)), "-s", "450", "-t", "0.018",
                       "-threads", "4", "-o", str(stem)]
            try:
                process = subprocess.Popen(command, cwd=temp, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           text=True, encoding="utf-8", errors="replace",
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                try:
                    remaining = float(timeout)
                    while process.poll() is None:
                        if cancel is not None and cancel.is_set():
                            raise InterruptedError("解算已取消")
                        if remaining <= 0:
                            raise subprocess.TimeoutExpired(command, timeout)
                        import time
                        time.sleep(min(.2, remaining))
                        remaining -= .2
                    process.communicate(timeout=2)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.communicate()
                ini = stem.with_suffix(".ini")
                if not ini.is_file():
                    attempts.append(f"视场 {fov}°：未返回解算文件 ({process.returncode})")
                    continue
                wcs = parse_ini(ini)
                matches, residual = _verify_stars(crop, wcs, catalogue)
                if catalogue is None or matches < 8 or residual > 7:
                    attempts.append(f"视场 {fov}°：星点核验不足 ({matches} 颗，中位差 {residual:.1f} px)")
                    continue
                targets = located_targets(wcs, info, (image.shape[1], image.shape[0]), catalogue)
                return dict(ok=True, source=str(source.resolve()), size=[image.shape[1], image.shape[0]],
                            wcs=wcs, crop=list(info), fov=fov, star_matches=matches,
                            star_residual_px=residual, targets=targets,
                            galactic_centerline=galactic_centerline(wcs, info, (image.shape[1], image.shape[0])),
                            attempts=attempts)
            except (subprocess.TimeoutExpired, ValueError, KeyError) as exc:
                attempts.append(f"视场 {fov}°：{type(exc).__name__}: {exc}")
    return dict(ok=False, source=str(source.resolve()), size=[image.shape[1], image.shape[0]],
                targets=[], attempts=attempts, message="自动定位置信不足；请手动绘制范围或使用 AI 蒙版")
