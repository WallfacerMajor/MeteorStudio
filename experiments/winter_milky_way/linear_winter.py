"""Dual-branch development of linear Siril nightscapes."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from numpy.polynomial.chebyshev import chebvander
import tifffile
from scipy.interpolate import PchipInterpolator
from PIL import ImageCms

from . import starnet_cli


class LinearWinterCancelled(RuntimeError):
    pass


@dataclass(frozen=True)
class LinearWinterInputs:
    root: Path
    settings: Path
    manifest: Path
    stack: Path
    reference: Path
    ground: Path
    crop_xywh: tuple[int, int, int, int]
    sensor_shape: tuple[int, int]
    frame_count: int
    exif: dict

    @property
    def shape(self):
        return self.crop_xywh[3], self.crop_xywh[2]


@dataclass(frozen=True)
class PreparedLinearWinter:
    inputs: LinearWinterInputs
    source: Path
    starless: Path
    diagnostics: dict
    emission_regions: tuple = ()
    b_source: Path | None = None
    b_starless: Path | None = None
    matte: Path | None = None
    _preview: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def shape(self):
        return self.inputs.shape


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_project(project: str | Path) -> LinearWinterInputs:
    """Load Siril assets and, when available, the local reference lens metadata."""
    project = Path(project).resolve()
    settings = project / "winter-stack.json" if project.is_dir() else project
    if settings.name != "winter-stack.json":
        raise ValueError("Please select a Siril winter-stack.json or its folder")
    root = settings.parent
    manifest = root / "input-manifest.json"
    meta = _read_json(settings)
    records = _read_json(manifest)["sources"]
    crop = tuple(map(int, meta["crop_xywh"]))
    sensor_shape = tuple(map(int, meta["source_shape"]))
    x, y, w, h = crop
    sh, sw = sensor_shape
    index = int(meta.get("reference_index_current", meta["reference_index_1based"]))
    if not (w >= 2 and h >= 2 and 0 <= x < x+w <= sw and 0 <= y < y+h <= sh
            and 1 <= index <= len(records)):
        raise ValueError("Invalid Siril crop or reference frame")
    if len(records) != len(meta["sources"]):
        raise ValueError("Siril project and input manifest disagree on the number of frames")
    ground_name = Path(meta.get("default_ground_mask", "ground-mask-crop.tif"))
    if ground_name.name != str(ground_name) or ground_name.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError("Ground mask must be a TIFF in the Siril project folder")
    stack = root / "siril-work" / "siril-min-linear.tif"
    reference = root / "siril-work" / f"light_{index:05d}.tif"
    ground = root / ground_name
    assets = [(stack, ((h, w, 3),), np.uint16), (reference, ((sh, sw, 3),), np.uint16)]
    if ground.is_file():
        assets.append((ground, ((h, w),), np.uint8))
    for path, shapes, dtype in assets:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            if page.shape not in shapes or page.dtype != dtype:
                raise ValueError(f"Incompatible Siril image dimensions or bit depth: {path}")
    record = records[index - 1]
    exif = dict(record["exif"])
    if not any(exif.get(name) for name in ("lens_model", "lens", "LensModel")):
        _fill_lens_metadata(record, root, exif)
    return LinearWinterInputs(root, settings, manifest, stack, reference, ground, crop,
                              sensor_shape, len(records), exif)


def _fill_lens_metadata(record, root, exif):
    source = Path(record.get("source", ""))
    if source.drive.startswith(("\\", "//")) or "://" in str(source):
        return
    if not source.is_absolute():
        source = root / source
    try:
        stat = source.stat()
        if record.get("source_size", stat.st_size) != stat.st_size:
            return
        if record.get("source_mtime_ns", stat.st_mtime_ns) != stat.st_mtime_ns:
            return
        with tifffile.TiffFile(source) as tif:
            tag = tif.pages[0].tags.get("ExifTag")
            if tag is not None and isinstance(tag.value, dict) and tag.value.get("LensModel"):
                exif["lens_model"] = tag.value["LensModel"]
    except (OSError, ValueError, IndexError):
        pass


_LCP_NS = "{http://ns.adobe.com/photoshop/1.0/camera-profile}"
_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
_LUMA = np.array([.2126, .7152, .0722], np.float32)


def _key(s):
    return "".join(c for c in str(s).casefold() if c.isalnum())


def _lens_key(s):
    # Adobe and EXIF use both product-line abbreviations and long names.
    return _key(re.sub(r"\b(?:art|contemporary|sports)\b", "", str(s), flags=re.I))


def _lcp_candidates():
    roots = [
        Path("/Library/Application Support/Adobe/CameraRaw/LensProfiles/1.0"),
        Path.home() / "Library/Application Support/Adobe/CameraRaw/LensProfiles/1.0",
    ]
    for name in ("ProgramData", "APPDATA"):
        base = os.environ.get(name)
        if base:
            roots.append(Path(base) / "Adobe/CameraRaw/LensProfiles/1.0")
    for folder in roots:
        if folder.is_dir():
            yield from sorted(folder.rglob("*.lcp"))


def _raw_profile(path, exif, lens="", explicit=False):
    root = ET.parse(path).getroot()
    st = _LCP_NS
    target_f = float(exif.get("focal_mm") or 0)
    f_number = float(exif.get("f_number") or 1.4)
    target_a = 2 * math.log2(f_number)
    camera = _key(exif.get("model", ""))
    make = _key(exif.get("make", ""))
    if camera.startswith(("ilce", "ilca", "dslr", "nex")):
        make = "sony"
    choices = []
    for entry in root.iter():
        a = entry.attrib
        if not a.get(st + "ApertureValue") or a.get(st + "CameraRawProfile", "").lower() != "true":
            continue
        profile_make = _key(a.get(st + "Make", ""))
        profile_lens = [_lens_key(a.get(st + name, "")) for name in ("Lens", "LensPrettyName", "ProfileName")]
        sensor_factor = float(a.get(st + "SensorFormatFactor", 1))
        camera_factor = 1.5 if camera.startswith(("ilce6", "ilce5", "nex", "zve10")) else 1.0
        if make and profile_make and profile_make != make:
            continue
        if not explicit:
            if not lens or not any(lens in label for label in profile_lens):
                continue
            if not make and not camera:
                continue
            if not make and camera not in _key(a.get(st + "Model", a.get(st + "CameraPrettyName", ""))):
                continue
            if camera.startswith(("ilce", "nex", "zve10")) and abs(sensor_factor - camera_factor) > .18:
                continue
        model = entry.find(".//" + st + "VignetteModel")
        if model is None or not len(model):
            continue
        pars = model[0].attrib
        try:
            k = tuple(float(pars[st + f"VignetteModelParam{i}"]) for i in range(1, 4))
            focal = float(a[st + "FocalLength"])
            aperture = float(a[st + "ApertureValue"])
            focus = float(a.get(st + "FocusDistance", "10000"))
        except (ValueError, KeyError):
            continue
        if target_f and abs(focal - target_f) > max(1, target_f * .25):
            continue
        radius2 = np.linspace(0, 1, 2001)
        curve = 1 + radius2 * (k[0] + radius2 * (k[1] + radius2 * k[2]))
        if not np.isfinite(curve).all() or curve.min() < .15 or np.max(np.diff(curve)) > 1e-6:
            continue
        camera_match = camera and camera == _key(a.get(st + "Model", ""))
        score = (not camera_match, abs(focal - target_f) if target_f else 0,
                 abs(aperture - target_a), -focus)
        profile = dict(mode="adobe-lcp", path=str(path), coefficient=list(k), focal_mm=focal,
                       apex_aperture=aperture, focus_distance=focus, corner_gain=float(1/curve[-1]),
                       radius_normalization="uncropped_sensor_half_diagonal")
        choices.append((score, profile))
    return min(choices, key=lambda item: item[0]) if choices else None


def _resolve_flat(inputs, lcp_path, lens_model):
    if lcp_path is not None:
        profile = _raw_profile(Path(lcp_path).resolve(), inputs.exif, explicit=True)
        if profile is None:
            raise ValueError("Selected LCP has no compatible monotonic RAW vignetting calibration")
        return profile[1]
    lens = _lens_key(lens_model or inputs.exif.get("lens_model") or inputs.exif.get("lens") or
                inputs.exif.get("LensModel") or "")
    if lens:
        candidates = []
        available = list(_lcp_candidates())
        likely = [path for path in available if lens in _lens_key(path.stem)]
        # Adobe lens aliases can match an XML property without appearing in the
        # filename. Search those profiles only when the filename shortlist fails.
        likely_set = set(likely)
        for batch in (likely, [path for path in available if path not in likely_set]):
            for path in batch:
                try:
                    model = _raw_profile(path, inputs.exif, lens)
                except (ET.ParseError, OSError, ValueError):
                    continue
                if model:
                    candidates.append(model)
            if candidates:
                return min(candidates, key=lambda item: item[0])[1]
    return {"mode": "monotonic-radial-spline"}


def _radius2(inputs, ys, xs):
    sh, sw = inputs.sensor_shape
    x, y, _, _ = inputs.crop_xywh
    cx, cy = (sw - 1) / 2, (sh - 1) / 2
    return (((xs + x - cx) ** 2)[None, :] + ((ys + y - cy) ** 2)[:, None]) / (cx*cx + cy*cy)


def _flat_gain(inputs, flat, ys, xs):
    r = _radius2(inputs, ys, xs)
    if flat["mode"] == "adobe-lcp":
        k1, k2, k3 = flat["coefficient"]
        return 1 / (1 + r * (k1 + r * (k2 + r * k3)))
    return 1 / np.interp(r, flat["r2"], flat["transmission"]).astype(np.float32)


def _soft_floor(value, floor, width):
    # C1 soft maximum, exact outside the toe. The protected floor follows scene texture.
    offset = value - floor
    t = np.clip((offset / width + 1) * .5, 0, 1)
    return np.where(offset >= width, value, floor + width * t*t)


def _basis(x, y):
    x, y = np.broadcast_arrays(x, y)
    xx, yy = x*x, y*y
    return [np.ones_like(x), x, y, xx, x*y, yy, x*yy, y*yy, xx*y, xx*yy,
            x*xx, x*xx*y, yy*yy, x*yy*y, x*yy*yy, yy*yy*y, xx*yy*y]


def _surface(coefficients, x, y):
    basis = _basis(x, y)
    return sum(term[..., None] * coef for term, coef in zip(basis, coefficients))


def _fit_global(x, y, rgb, ridge=.00022):
    terms = np.column_stack(_basis(x, y))
    # Penalize unsupported curvature without flattening the measured plane.
    penalty = np.diag([0, 0, 0, 1, 1, 1, 3, 3, 3, 6, 3, 6, 6, 6, 9, 9, 9]) * (ridge*len(x))
    weight = np.ones(len(x))
    for _ in range(7):
        fit = np.linalg.solve(terms.T @ (weight[:, None]*terms) + penalty,
                              terms.T @ (weight[:, None]*rgb))
        residual = rgb - terms @ fit
        scale = np.maximum(1.4826*np.median(abs(residual - np.median(residual, axis=0)), axis=0), 8e-5)
        z = np.max(abs(residual)/scale, axis=1)
        weight = 1 / (1 + np.square(z/2.8))
    return fit



_FIELD_TERMS = [(ix,iy) for ix in range(7) for iy in range(8) if ix+iy <= 11]


def _background_surface(coefficients, x, y):
    """Evaluate the global sky surface on either a rectangular grid or points."""
    if np.ndim(x) == np.ndim(y) == 2 and x.shape[0] == 1 and y.shape[1] == 1:
        bx = chebvander(x.ravel(), 6).astype(np.float32)
        by = chebvander(y.ravel(), 7).astype(np.float32)
        c = np.asarray(coefficients, np.float32)
        return np.stack([(by @ c[...,k].T) @ bx.T for k in range(3)], axis=-1)
    bx, by = chebvander(x, 6), chebvander(y, 7)
    return np.einsum("...i,...j,ijc->...c", bx, by, coefficients, optimize=True)


def _fit_background(x, y, rgb):
    """Regularized Chebyshev fit with extra weight on the measured low sky."""
    x_terms, y_terms = chebvander(x, 6), chebvander(y, 7)
    design = np.column_stack([x_terms[:,i]*y_terms[:,j] for i,j in _FIELD_TERMS])
    order = np.array([i+j for i,j in _FIELD_TERMS])
    penalty = np.diag(2.5e-5*len(x)*np.maximum(0,order-1)**3)
    low_sky = 1 + 5*np.maximum(y,0)**1.8
    robust = np.ones(len(x))
    for _ in range(6):
        weighted = design*(low_sky*robust)[:,None]
        fit = np.linalg.solve(weighted.T @ design+penalty, weighted.T @ rgb)
        residual = rgb - design @ fit
        scale = np.maximum(1.4826*np.median(abs(residual-np.median(residual, axis=0)),axis=0), .00015)
        z = np.max(abs(residual)/scale,axis=1)
        robust = .42 + .58/(1+(z/3.5)**2)
    result = np.zeros((7,8,3),np.float64)
    for (i,j), value in zip(_FIELD_TERMS, fit):
        result[i,j] = value
    # A weakly constrained band can overshoot below zero on unusual crops.
    # Blend back toward a global plane only enough to keep the fitted field positive.
    grid = np.linspace(-1,1,128)
    field_min = _background_surface(result,grid[None,:],grid[:,None]).min(axis=(0,1))
    mean = np.maximum(np.median(rgb,axis=0),.0003)
    safe = np.minimum(1,(mean-1e-5)/np.maximum(mean-field_min,1e-6))
    result *= safe
    result[0,0] += (1-safe)*mean
    return result


def _screen_tiles(stack, reference, mask, step, inputs, exclude):
    h, w = inputs.shape
    tile = max(9, round(min(h, w) / (37*step)))
    out = []
    def centers(length):
        points = list(range(tile//2, length-tile//2, tile))
        last = length-tile//2-1
        if points and last-points[-1] >= tile*.61:
            points.append(last)
        return points

    for y in centers(stack.shape[0]):
        for x in centers(stack.shape[1]):
            xn, yn = x*step/(w-1), y*step/(h-1)
            if any(((xn-cx)/rx)**2 + ((yn-cy)/ry)**2 <= 1 for cx, cy, rx, ry in exclude):
                continue
            a = slice(y-tile//2, y+tile//2+1)
            b = slice(x-tile//2, x+tile//2+1)
            # A clear margin rejects exact trees and the entire antialiased transition.
            clear_y = slice(max(0, y-tile//2-2), y+tile//2+3)
            clear_x = slice(max(0, x-tile//2-2), x+tile//2+3)
            if np.any(mask[clear_y, clear_x] > 0):
                continue
            chunk = stack[a,b].reshape(-1,3)
            ref_chunk = reference[a,b].reshape(-1,3)
            luma = chunk @ _LUMA
            ref_luma = ref_chunk @ _LUMA
            q10, q40, q75 = np.quantile(luma, (.10, .40, .75))
            # Lower-middle quantile removes stars without deliberately picking dark voids.
            sky = (luma >= q10) & (luma <= q40)
            lo, hi = np.quantile(ref_luma, (.15, .45))
            ref_sky = (ref_luma >= lo) & (ref_luma <= hi)
            if q10 <= 0 or np.count_nonzero(sky) < 10 or np.count_nonzero(ref_sky) < 10:
                continue
            match = np.median(chunk,axis=0) - np.median(ref_chunk,axis=0)
            out.append([xn, yn, *np.median(chunk[sky], axis=0), *match, (q75-q40)/q40])
    return np.asarray(out, np.float64)


def _monotonic_flat(inputs, xy, signal):
    # Solve log background = sky plane + radial attenuation. Estimate from screened sky only.
    from scipy.optimize import lsq_linear

    h, w = inputs.shape
    x, y = xy.T
    sh, sw = inputs.sensor_shape
    px, py, _, _ = inputs.crop_xywh
    hw, hh = (sw-1)/2, (sh-1)/2
    r2 = ((x*(w-1)+px-hw)**2 + (y*(h-1)+py-hh)**2)/(hw*hw+hh*hh)
    knots = np.linspace(0, 1, 6)
    intervals = np.clip((r2[:, None] - knots[:-1]) / np.diff(knots), 0, 1)
    A = np.column_stack([np.ones(len(x)), y, y*y, x, x*y, -intervals])
    regularize = np.zeros((4, A.shape[1]))
    regularize[:, 5:] = np.diff(np.eye(5), axis=0)*1.7
    fit = lsq_linear(np.vstack([A, regularize]),
                     np.r_[np.log(np.maximum(signal, 1e-6)), np.zeros(4)],
                     bounds=(np.r_[np.full(5, -np.inf), np.zeros(5)],
                             np.r_[np.full(5, np.inf), np.full(5, .27)]))
    dense = np.linspace(0, 1, 513)
    trans = np.exp(PchipInterpolator(knots, -np.r_[0, np.cumsum(fit.x[5:])])(dense))
    return dict(mode="monotonic-radial-spline", r2=dense.tolist(), transmission=trans.tolist(),
                corner_gain=float(1/trans[-1]), radius_normalization="uncropped_sensor_half_diagonal")


def _memmap(path):
    try:
        return tifffile.memmap(path, mode="r")
    except ValueError:
        return tifffile.imread(path)


def _sample_background(inputs, flat, stack, reference, ground, exclude, cancel=None):
    h, w = inputs.shape
    step = max(1, min(h, w)//855)
    ys, xs = np.arange(0, h, step, dtype=np.float32), np.arange(0, w, step, dtype=np.float32)
    small = stack[::step, ::step].astype(np.float32) / 65535
    ref = reference[::step, ::step].astype(np.float32) / 65535
    if "corner_gain" not in flat:
        rows = _screen_tiles(small, ref, ground[::step, ::step], step, inputs, exclude)
        if len(rows) < 35:
            raise ValueError("Insufficient clean sky samples for the optical flat")
        quiet = rows[:, -1] <= np.quantile(rows[:, -1], .62)
        flat = _monotonic_flat(inputs, rows[quiet, :2], rows[quiet, 2:5] @ _LUMA)
    stars = _detect_bright_stars(inputs, flat, stack, ground, cancel)
    clean_sky = ground[::step, ::step].copy()
    for x, y, radius, _ in stars:
        cv2.circle(clean_sky, (round(x/step), round(y/step)), max(1, math.ceil(radius/step)), 255, -1)
    gain = _flat_gain(inputs, flat, ys, xs)
    small *= gain[..., None]
    ref *= gain[..., None]
    rows = _screen_tiles(small, ref, clean_sky, step, inputs, exclude)
    if len(rows) < 35:
        raise ValueError("Insufficient clean sky samples for global background extraction")
    xn, yn = (rows[:, :2]*2-1).T
    rgb = rows[:, 2:5]
    # Quiet samples have lower projected star density and less unresolved dust structure.
    quiet = rows[:, -1] <= max(.075, np.quantile(rows[:, -1], .90))
    clean = quiet.copy()
    for _ in range(3):
        initial = _fit_background(xn[clean], yn[clean], rgb[clean])
        residual = rgb - _background_surface(initial, xn, yn)
        residual -= np.median(residual[clean], axis=0)
        scale = np.maximum(1.4826*np.median(abs(residual[clean]), axis=0), 1e-4)
        red_residual = residual[:, 0] - residual[:, 1:3].mean(axis=1)
        red_scale = max(1.4826*np.median(abs(red_residual[clean])), 1e-4)
        selection = clean & (red_residual <= 2.7*red_scale)
        selection &= np.all((residual > -4.0*scale) & (residual < 3.0*scale), axis=1)
        if np.count_nonzero(selection) < 30:
            break
        clean = selection
    coefficients = _fit_background(xn[clean], yn[clean], rgb[clean])
    ref_difference = rows[clean, 5:8]
    ref_offset = _fit_global(xn[clean], yn[clean], ref_difference, ridge=.0015)
    ygrid = np.linspace(-1, 1, 61)
    xgrid = np.linspace(-1, 1, 89)
    field_grid = _background_surface(coefficients, xgrid[None, :], ygrid[:, None])
    # A single positive pedestal below the fitted field. Keeping it low leaves the
    # render room to reveal actual channels above a dark, subtly cool baseline.
    field_minimum = field_grid.min(axis=(0, 1))
    ref_level = np.maximum(field_minimum*.84, 2.5e-4)
    wb = np.clip(ref_level[1] / ref_level, .22, 2.1) * np.array([1.02, 1, 1.04])
    sky_scale = float(np.mean(ref_level*wb))
    measured = np.maximum(rgb[clean] @ _LUMA, 1e-5)
    # The natural branch uses a much stiffer monochrome field than DBE. It
    # meters the exposure and compresses broad overexposure without removing
    # the low horizon's colour, glow, or fine pixel texture.
    broad = _fit_global(xn[clean], yn[clean], np.log(measured[:,None]), ridge=.055)
    broad_scale = float(np.quantile(measured, .42))
    post = rgb[clean] - np.maximum(_background_surface(coefficients, xn[clean], yn[clean]) - ref_level, 0)
    return dict(flat=flat, coefficient=coefficients.tolist(), reference_level=ref_level.tolist(),
                field_minimum=field_minimum.tolist(), field_maximum=field_grid.max(axis=(0,1)).tolist(),
                field_samples_considered=len(rows), field_samples_retained=int(clean.sum()),
                background_pre_p05_p95=np.quantile(rgb[clean], [.05,.95], axis=0).tolist(),
                background_post_p05_p95=np.quantile(post, [.05,.95], axis=0).tolist(),
                reference_match_coefficient=ref_offset.tolist(), white_balance=wb.tolist(),
                sky_scale=sky_scale, natural_coefficient=broad.ravel().tolist(),
                natural_scale=broad_scale, bright_stars=list(stars),
                background_samples=rows[clean, :2].tolist(),
                background_sample_residual_median=np.median(abs(rgb[clean] - _background_surface(
                    coefficients, xn[clean], yn[clean])), axis=0).tolist(),
                excluded_ellipses=exclude)


def _ground_support(reference, coarse):
    """Measure a reference sky level and locate foreground search regions."""
    h, w = reference.shape[:2]
    size = (max(2, round(w*min(1,1080/w))), max(2, round(h*min(1,1080/w))))
    gray = cv2.cvtColor(cv2.resize(reference, size, interpolation=cv2.INTER_AREA),
                        cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Closing follows smooth sky illumination across short dark interruptions.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    clean = cv2.medianBlur(gray, 3)
    local_sky = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    dark = clean < .59*np.maximum(local_sky,1)
    if coarse is None:
        dark |= clean < .41*np.quantile(clean,.64)
    dark = dark.astype(np.uint8)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    hint = cv2.resize(coarse, size, interpolation=cv2.INTER_AREA) >= 245 if coarse is not None else False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    edges = np.unique(np.r_[labels[0], labels[-1], labels[:,0], labels[:,-1]])
    roots = np.unique(labels[hint]) if coarse is not None and np.any(hint) else edges
    roots = [label for label in roots if label > 0 and stats[label, cv2.CC_STAT_AREA] >= 5]
    detected = np.isin(labels, roots).astype(np.uint8)
    detected = cv2.dilate(detected, np.ones((5, 5), np.uint8))
    if coarse is not None:
        # This field nominates a search area. Every pixel, including those
        # deep inside it, must still show evidence of a foreground silhouette.
        search = detected | (cv2.resize(coarse,size,interpolation=cv2.INTER_AREA)>4)
    else:
        search = detected
    # Close at a wider scale to find sky holes left between large branches.
    # This is a luminance estimator only; it never expands a matte.
    local_sky = cv2.morphologyEx(clean,cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(47,47)))
    local_sky = cv2.GaussianBlur(local_sky,(0,0),2.1)
    return (cv2.resize(search.astype(np.uint8), (w,h), interpolation=cv2.INTER_NEAREST),
            np.rint(np.clip(cv2.resize(local_sky,(w,h),interpolation=cv2.INTER_LINEAR),0,65535)).astype(np.uint16))


def _detect_bright_stars(inputs, flat, stack, ground, cancel=None):
    """Measure compact luminous peaks and their wider native-resolution PSFs."""
    h, w = stack.shape[:2]
    step = max(1, math.ceil(min(h,w)/1500))
    rows = []
    columns = np.arange(w,dtype=np.float32)
    for top in range(0, h, step*100):
        _tick(cancel)
        end = min(h, top+step*100)
        a, b = max(0, top-8), min(h, end+8)
        gain = _flat_gain(inputs,flat,np.arange(a,b,dtype=np.float32),columns)
        values = stack[a:b]
        gray = cv2.cvtColor(values,cv2.COLOR_RGB2GRAY).astype(np.float32)
        light = (.85*gray + .15*values.max(axis=2))*(gain.astype(np.float32)/65535)
        light = cv2.GaussianBlur(light, (0,0), .85)
        core = cv2.dilate(light, np.ones((step|1, step|1), np.uint8))
        calm = cv2.GaussianBlur(light, (0,0), 5)
        rows.append(np.stack((core[top-a:end-a:step,::step], calm[top-a:end-a:step,::step]), axis=-1))
    peak, backdrop = np.moveaxis(np.concatenate(rows), -1, 0)
    # A broad shoulder keeps saturated or slightly defocused cores eligible
    # even when their center is as wide as the compact local reference.
    broad = cv2.GaussianBlur(backdrop,(0,0),max(2,29/step))
    excess = np.maximum(peak-backdrop,.66*(peak-broad))
    open_sky = ground[::step,::step] == 0
    if not np.any(open_sky):
        return ()
    observed = excess[open_sky]
    noise = max(float(1.4826*np.median(abs(observed-np.median(observed)))), 3/65535)
    threshold = max(np.quantile(observed, .9985), 13*noise)
    window = np.ones((5,5),np.uint8)
    local = cv2.dilate(excess,window)
    compact = (excess >= local) & (excess > threshold) & (excess > .33*backdrop)
    intense = (peak >= cv2.dilate(peak,window)) & (peak > np.quantile(peak[open_sky],.9993))
    intense &= peak > 1.16*broad
    ys,xs = np.where((compact | intense) & open_sky)
    score = excess[ys,xs] + .46*peak[ys,xs]
    order = np.argsort(score)[::-1]
    stars = []
    max_radius = max(8, min(220, round(min(h,w)*.042)))
    for i in order:
        x, y = xs[i]*step, ys[i]*step
        if any(math.hypot(x-xx, y-yy) < max(5, .69*r) for xx,yy,r,_ in stars):
            continue
        a,b = max(0,y-max_radius), min(h,y+max_radius+1)
        c,d = max(0,x-max_radius), min(w,x+max_radius+1)
        gain = _flat_gain(inputs,flat,np.arange(a,b,dtype=np.float32),columns[c:d])
        values = stack[a:b,c:d]
        gray = cv2.cvtColor(values,cv2.COLOR_RGB2GRAY).astype(np.float32)
        light = (.85*gray+.15*values.max(axis=2))*(gain.astype(np.float32)/65535)
        quiet = cv2.GaussianBlur(light, (0,0), 1.1)
        core = quiet[max(0,y-a-step):y-a+step+1,max(0,x-c-step):x-c+step+1]
        dy,dx = np.unravel_index(core.argmax(), core.shape)
        x = max(c,x-step)+dx
        y = max(a,y-step)+dy
        r = np.hypot(np.arange(a,b)[:,None]-y, np.arange(c,d)[None,:]-x)
        open_patch = ground[a:b,c:d] == 0
        outer = quiet[(r > .76*max_radius) & open_patch]
        if len(outer) < 5:
            continue
        floor = float(np.median(outer))
        halo_noise = max(float(1.4826*np.median(abs(outer-floor))), noise*.55)
        radius = min(max_radius, max(5, round(2*step)))
        rings = np.geomspace(2,max_radius,13)
        for inner, outer_r in zip(rings[:-1],rings[1:]):
            band = quiet[(r >= inner) & (r < outer_r) & open_patch]
            if len(band) >= 5 and np.quantile(band, .62) > floor+max(1.6*halo_noise, .013*core.max()):
                radius = outer_r
            elif inner > 1.6*radius:
                break
        strength = max(float(_smooth(excess[ys[i],xs[i]]/threshold,1,2.7)),
                       float(_smooth(core.max()/max(floor,1e-6),2.2,6)))
        stars.append((int(x),int(y),round(min(max_radius,max(6,1.26*radius))),.45+.55*strength))
    return tuple(stars)


def _star_protection(stars, width, top, end, *, exclude=False, inner=.47):
    mask = np.zeros((end-top,width), np.float32)
    for x,y,r,strength in stars:
        a,b = max(top,y-r), min(end,y+r+1)
        c,d = max(0,x-r), min(width,x+r+1)
        if b <= a or d <= c:
            continue
        r2 = ((np.arange(a,b,dtype=np.float32)[:,None]-y)**2 +
              (np.arange(c,d,dtype=np.float32)[None,:]-x)**2)/r**2
        footprint = 1-_smooth(r2,inner,1)
        view = mask[a-top:b-top,c:d]
        np.maximum(view, footprint*(1 if exclude else strength), out=view)
    return mask


def _coords(inputs, top, end):
    h,w = inputs.shape
    xs = np.arange(w,dtype=np.float32)
    ys = np.arange(top,end,dtype=np.float32)
    return xs, ys, 2*xs[None,:]/(w-1)-1, 2*ys[:,None]/(h-1)-1


def _natural_gain(diag, x, y):
    broad = np.exp(_surface(np.asarray(diag["natural_coefficient"], np.float32), x, y)[..., 0])
    rel = broad / diag["natural_scale"]
    # Compress exposure only where actual broad sky measurements are bright.
    # The long knee is spatially continuous and retains the horizon gradient.
    over = np.maximum(rel-1.03,0)
    return 1/(1+.63*over**2/(over+.52))


def _stretch_scene(rgb, scale, *, slope=.24):
    light = rgb @ _LUMA
    z = np.arcsinh(light/(max(scale,1e-5)*.80))
    grade = -np.expm1(-slope*z-.029*z*z)
    stretched = rgb*(grade/np.maximum(light,1e-7))[...,None]
    # Fit highlights into gamut by reducing chroma just enough. Neutral white
    # stays neutral while the hue of a coloured stellar halo remains continuous.
    excess = np.maximum(stretched.max(axis=2)-grade,1e-7)
    mix = np.minimum(1,(1-grade)/excess)
    return np.clip(grade[...,None] + (stretched-grade[...,None])*mix[...,None], 0, 1)


def _stellar_highlights(rgb, sensor, strength):
    """Use observed channel clipping to keep the brightest stellar cores neutral."""
    clipped = _smooth(sensor.astype(np.float32)*(1/65535),.86,.998)
    stellar = _smooth(strength,1.9,6.5)[...,None]
    peak = rgb.max(axis=2,keepdims=True)
    return rgb + (peak-rgb)*clipped*stellar


def _sky_recovery_guide(inputs, diag, stack, search, reference=None):
    """Estimate local sky radiance from clean registered and single-frame pixels."""
    h,w = inputs.shape
    width = min(w,1000)
    height = max(2,round(h*width/w))
    size = (width,height)
    proxy = cv2.resize(stack,size,interpolation=cv2.INTER_AREA).astype(np.float32)/65535
    nx = (np.arange(width,dtype=np.float32)+.5)*w/width-.5
    ny = (np.arange(height,dtype=np.float32)+.5)*h/height-.5
    flat = _flat_gain(inputs,diag["flat"],ny,nx).astype(np.float32)
    sx = 2*nx[None,:]/(w-1)-1
    sy = 2*ny[:,None]/(h-1)-1
    field = _background_surface(np.asarray(diag["coefficient"],np.float32),sx,sy)
    terrain = cv2.resize(search.astype(np.float32),size,interpolation=cv2.INTER_AREA)
    sky = 1-terrain
    for x,y,r,_ in diag["bright_stars"]:
        cv2.circle(sky,(round(x*width/w),round(y*height/h)),max(1,math.ceil(r*width/w)),0,-1)
    stack_rgb = proxy*flat[...,None]
    ratio = stack_rgb/np.maximum(field,1e-5)
    sigma = max(3,width*.033)
    delta = np.clip(ratio,.60,1.62)
    fallback = field*np.stack([_normal_blur(delta[...,c],sky,sigma) for c in range(3)],axis=-1)
    if reference is not None:
        ref_rgb = cv2.resize(reference,size,interpolation=cv2.INTER_AREA).astype(np.float32)/65535
        ref_rgb *= flat[...,None]
        ref_rgb = cv2.medianBlur(ref_rgb,3)
        ref_l = ref_rgb @ _LUMA
        field_l = np.maximum(field @ _LUMA,1e-5)
        local = cv2.morphologyEx(ref_l,cv2.MORPH_CLOSE,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11)))
        # Broader support is used strictly for estimating sky colour. Reject
        # dark branches, solid foreground, and optical stellar footprints.
        clear = _smooth(ref_l/field_l,.52,.83)*_smooth(ref_l/np.maximum(local,1e-5),.67,.89)
        for x,y,r,_ in diag["bright_stars"]:
            cv2.circle(clear,(round(x*width/w),round(y*height/h)),max(1,math.ceil(r*width/w)),0,-1)
        reliable = sky*clear
        color_ratio = np.clip(stack_rgb/np.maximum(ref_rgb,1e-5),.73,1.35)
        match = np.stack([_normal_blur(color_ratio[...,c],reliable,sigma) for c in range(3)],axis=-1)
        ref_rgb *= match
        focus = max(2,width*.009)
        ref_sky = np.stack([_normal_blur(ref_rgb[...,c],clear,focus) for c in range(3)],axis=-1)
        confidence = _smooth(cv2.GaussianBlur(clear,(0,0),focus),.065,.39)
        fallback += (ref_sky-fallback)*confidence[...,None]
    # This weight smooths the low-frequency reconstruction only. The separate
    # opacity mask still comes from native reference transmittance.
    support = cv2.GaussianBlur(terrain,(0,0),max(1.7,width*.008))
    return np.concatenate((fallback,_smooth(support,.07,.69)[...,None]),axis=-1)


def _line_support(value):
    """Require native-pixel continuity in at least one direction."""
    line = np.array([[0,0,0],[1,1,1],[0,0,0]],np.uint8)
    diagonals = np.eye(3,dtype=np.uint8)
    supported = cv2.erode(value,line)
    for footprint in (line.T,diagonals,diagonals[:,::-1]):
        np.maximum(supported,cv2.erode(value,footprint),out=supported)
    return supported


def _develop_sources(inputs, diag, stack, reference, search, optical_sky, top, end, recovery=None):
    xs,ys,x,y = _coords(inputs,top,end)
    flat = (_flat_gain(inputs,diag["flat"],ys,xs)/65535).astype(np.float32)[...,None]
    raw = stack[top:end].astype(np.float32)*flat
    ref = reference[top:end].astype(np.float32)*flat
    b = np.maximum(_background_surface(np.asarray(diag["coefficient"],np.float32),x,y),1e-6)
    b_ref = np.asarray(diag["reference_level"],np.float32)
    wb = np.asarray(diag["white_balance"],np.float32)
    b_l = b @ _LUMA
    ref_delta = _surface(np.asarray(diag["reference_match_coefficient"],np.float32),x,y)
    ref_l = ref @ _LUMA
    reference_sky = np.maximum((b-ref_delta) @ _LUMA, 2e-5)
    alpha = np.zeros_like(ref_l)
    in_search = search[top:end]
    if np.any(in_search):
        # The broad support is never used as opacity. Estimate subpixel
        # transmittance from the actual reference edge after a small luminance
        # denoise. Use the fitted sky in large openings and a local sky estimate
        # at fine branches, where the gradients are measured at full resolution.
        # The closing guide uses the very same reference, so a bright sky
        # opening cannot become ground because a different frame or wider
        # background surface sees a slightly brighter horizon.
        optical = optical_sky[top:end].astype(np.float32)*flat[...,0]
        fine = cv2.GaussianBlur(ref_l,(3,3),.67)
        nearby = cv2.morphologyEx(fine,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
        near_sky = cv2.GaussianBlur(nearby,(7,7),1.1)
        local_sky = np.clip(near_sky,.69*optical,1.04*optical)
        # An almost transparent silhouette must differ from its immediate
        # surroundings in both measured brightness and spatial support.
        level = cv2.bilateralFilter(ref_l,5,.0038,1.43)
        ratio = level/np.maximum(local_sky,1e-5)
        native_deficit = np.maximum(1-ref_l/np.maximum(local_sky,1e-5),0)
        continuous = _line_support(native_deficit)
        thin = 1-_smooth(ratio,.40,.77)
        thin *= _smooth(continuous,.12,.30)
        # A subpixel edge that remains dark along a native line retains its
        # original alpha even when the denoise softened the narrow branch.
        detail = (1-_smooth(1-native_deficit,.42,.76))*_smooth(continuous,.19,.43)
        np.maximum(thin,detail,out=thin)
        solid = 1-_smooth(near_sky/np.maximum(reference_sky,1e-5),.41,.60)
        solid *= 1-_smooth(level/np.maximum(reference_sky,1e-5),.36,.65)
        alpha = np.maximum(thin,solid)*in_search
    if recovery is not None:
        # A minimum stack can depress sky between branches even when the
        # reference frame is also dark there. Restore the local sky floor
        # measured in adjacent clean stack pixels, and keep the sharp
        # stack's positive high-frequency signal on top of that floor.
        restoration = _guide_band(recovery,inputs.shape,top,end)
        if np.any(restoration[...,3]):
            target = restoration[...,:3]
            low = cv2.GaussianBlur(raw,(0,0),5)
            missing = target-low
            deficit = (missing @ _LUMA)/np.maximum(target @ _LUMA,1e-5)
            repair = _smooth(deficit,.023,.20)*restoration[...,3]
            raw = np.maximum(raw+missing*repair[...,None],0)
    gain = _natural_gain(diag,x,y)
    # Both sky branches use the sharp stack. Ground is developed separately
    # from the reference with a restrained white balance and darker exposure.
    strength = np.maximum(raw.max(axis=2)/(np.maximum(b.max(axis=2),1e-5))-1,0)
    lift = _smooth(strength,1.25,10)
    natural = raw*(gain+(1-gain)*lift)[...,None]
    balanced = _stellar_highlights(natural*wb,stack[top:end],strength)
    scene = _stretch_scene(balanced,diag["natural_scale"],slope=.255)
    dark = ref*wb
    if np.any(alpha):
        luminance = dark @ _LUMA
        quiet = cv2.bilateralFilter(luminance,5,.0015,1.5)
        chroma = dark-luminance[...,None]
        chroma = cv2.GaussianBlur(cv2.medianBlur(chroma,5),(9,9),1.9)
        # Translucent edge pixels contain a mixture of sky and foreground.
        # Sample their immediate dark-side radiance before compositing to
        # keep the branch sharp without a bright fringe or purple noise.
        edge = _smooth(alpha,.03,.39)*(1-_smooth(alpha,.57,.96))
        dark_side = cv2.erode(quiet,np.ones((3,3),np.uint8))
        quiet += (dark_side-quiet)*edge*.82
        dark = np.maximum(quiet[...,None]+chroma*.30,0)
    ground_rgb = _stretch_scene(dark,diag["natural_scale"]*.48,slope=.214)
    # We intentionally keep the star-removal source continuous at the horizon.
    # Only the exact foreground and its antialias edge are composited.
    scene += (ground_rgb-scene)*alpha[...,None]

    # DBE applies uniformly in space. A photometric shoulder progressively
    # leaves the original star flux intact above the fitted atmosphere.
    # Shadows have a continuous transmittance toe instead of a black clip.
    pedestal = np.minimum(b_ref,b)
    transmission = pedestal/b
    shoulder = _smooth(strength,1.25,12)
    excess = _soft_floor(raw-b,0,max(float(np.mean(b_ref))*.15,1e-5))
    corrected = raw*transmission + (1-transmission)*excess
    corrected += (raw-corrected)*shoulder[...,None]
    # Inside the opaque terrain StarNet receives the scene foreground to avoid
    # artifacts from artificial black boundaries; this area is gated out of B.
    extracted = _stretch_scene(corrected*wb,diag["sky_scale"],slope=.195)
    extracted += (ground_rgb-extracted)*alpha[...,None]
    return scene, extracted, alpha


def _tick(cancel):
    if cancel and cancel():
        raise LinearWinterCancelled("已取消冬季星空处理")


def _report(report, message):
    if report:
        report(message)


def _validate_output(path, inputs):
    path = Path(path).resolve()
    if path == inputs.root or inputs.root in path.parents:
        raise ValueError("Keep winter processing outputs outside the input project")
    return path


def _encode16(rgb):
    return np.rint(np.clip(rgb,0,1)*65535).astype(np.uint16)


def prepare_linear_winter(inputs, cache_dir, *, lcp_path=None, lens_model=None,
                          background_exclusions=(), emission_regions=(), starnet_path=None,
                          report=None, cancel=None):
    """Develop the natural and DBE branches and remove stars from each independently."""
    info = starnet_cli.read_local_license(starnet_path)
    if not starnet_cli.has_consent(info):
        raise PermissionError("请先阅读并同意本机 StarNet2 许可")
    _tick(cancel)
    flat = _resolve_flat(inputs,lcp_path,lens_model)
    exclude = [tuple(map(float,ellipse)) for ellipse in background_exclusions]
    emission = tuple(tuple(map(float,ellipse)) for ellipse in emission_regions)
    if any(len(z) != 4 or not all(map(math.isfinite,z)) or min(z[2:]) <= 0 for z in [*exclude,*emission]):
        raise ValueError("Protection regions require finite ellipse centers and positive radii")
    identity = ["linear-winter-dual-6",flat,exclude]
    for p in (inputs.stack,inputs.reference,inputs.ground,inputs.settings,inputs.manifest):
        if p.is_file():
            stat = p.stat()
            identity.append([str(p),stat.st_size,stat.st_mtime_ns])
    stem = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:24]
    root = _validate_output(cache_dir,inputs)
    cache = root / stem
    cache.mkdir(parents=True,exist_ok=True)
    a_source, b_source, matte, stats = (cache / name for name in
        ("natural.tif","extract.tif","ground-matte.tif","background.json"))
    if all(path.is_file() for path in (a_source,b_source,matte,stats)):
        diag = _read_json(stats)
    else:
        _report(report,"正在识别地景与亮星、校正镜头暗角")
        stack = _memmap(inputs.stack)
        x,y,w,h = inputs.crop_xywh
        reference = _memmap(inputs.reference)[y:y+h,x:x+w]
        coarse = _memmap(inputs.ground) if inputs.ground.is_file() else None
        search, optical_sky = _ground_support(reference,coarse)
        diag = _sample_background(inputs,flat,stack,reference,search,exclude,cancel)
        recovery = _sky_recovery_guide(inputs,diag,stack,search,reference)
        diag.update(frames=inputs.frame_count,crop_xywh=inputs.crop_xywh,sensor_shape=inputs.sensor_shape)
        _report(report,"正在生成自然夜空与星云提取两套全尺寸底图")
        with tempfile.TemporaryDirectory(prefix="develop-",dir=cache) as folder:
            work = Path(folder)
            a = tifffile.memmap(work/a_source.name,shape=(h,w,3),dtype=np.uint16,
                                photometric="rgb",iccprofile=_SRGB)
            b = tifffile.memmap(work/b_source.name,shape=(h,w,3),dtype=np.uint16,
                                photometric="rgb",iccprofile=_SRGB)
            m = tifffile.memmap(work/matte.name,shape=(h,w),dtype=np.uint8)
            try:
                for top in range(0,h,128):
                    _tick(cancel)
                    end = min(h,top+128)
                    start,stop = max(0,top-22),min(h,end+22)
                    natural,extracted,alpha = _develop_sources(
                        inputs,diag,stack,reference,search,optical_sky,start,stop,recovery)
                    rows = slice(top-start,end-start)
                    a[top:end], b[top:end] = _encode16(natural[rows]), _encode16(extracted[rows])
                    m[top:end] = np.rint(alpha[rows]*255).astype(np.uint8)
                a.flush()
                b.flush()
                m.flush()
            finally:
                del a,b,m
            (work/stats.name).write_text(json.dumps(diag,ensure_ascii=False),encoding="utf-8")
            for path in (a_source,b_source,matte,stats):
                (work/path.name).replace(path)

    class Cancellation:
        def raise_if_cancelled(self):
            _tick(cancel)

    def remove_stars(source, branch, label):
        _report(report,f"正在准备{label}的去星图")
        return starnet_cli.run(source,executable=info.executable,cache_root=root / "starless" / branch,
                              token=Cancellation(),progress=lambda _,msg: _report(report,f"{label}：{msg}"))

    a_starless = remove_stars(a_source,"natural","自然夜空")
    b_starless = remove_stars(b_source,"extract","星云提取")
    return PreparedLinearWinter(inputs,a_source,a_starless,diag,emission,b_source,b_starless,matte)

def _smooth(a, lo, hi):
    t = np.clip((a-lo)/(hi-lo), 0, 1)
    return t*t*(3-2*t)


def _display_denoise(rgb, *, proxied=False, foreground=False):
    """Denoise chroma aggressively and leave luminance edges intact."""
    ycc = cv2.cvtColor(rgb,cv2.COLOR_RGB2YCrCb)
    lum = ycc[...,0].copy()
    if proxied:
        ycc[...,0] = cv2.GaussianBlur(lum,(5,5),.8)
    else:
        quiet = cv2.bilateralFilter(lum,9,.038,2.3) if foreground else cv2.bilateralFilter(lum,7,.024,2.1)
        ycc[...,0] = (.18 if foreground else .23)*lum + (.82 if foreground else .77)*quiet
    for channel in (1,2):
        median = cv2.medianBlur(ycc[...,channel],5)
        ycc[...,channel] = cv2.GaussianBlur(median,(11,11),2.4)
    return np.clip(cv2.cvtColor(ycc,cv2.COLOR_YCrCb2RGB),0,1)


def _emission_guide(starless, ground=None, regions=(), *, open_sky=None):
    """Measure local red emission only where both continuum comparisons agree."""
    h,w = starless.shape[:2]
    proxy_w = min(w,1250)
    proxy_h = max(1,round(h*proxy_w/w))
    scaled = cv2.resize(starless,(proxy_w,proxy_h),interpolation=cv2.INTER_AREA)
    proxy = scaled.astype(np.float32)/65535 if scaled.dtype == np.uint16 else scaled
    if open_sky is None:
        open_sky = np.ones((proxy_h,proxy_w),np.float32)
        if ground is not None:
            open_sky *= 1-cv2.resize(ground,(proxy_w,proxy_h),interpolation=cv2.INTER_AREA)/255
    r,g,b = np.moveaxis(proxy,-1,0)
    sigma = max(1.0,proxy_w*.002)
    broad = max(4.0,proxy_w*.062)
    detail = lambda plane: _normal_blur(plane,open_sky,sigma)
    background = lambda plane: _normal_blur(plane,open_sky,broad)
    rg,rb = detail(r-g),detail(r-b)
    above_continuum = np.minimum(rg-background(r-g),rb-background(r-b))
    dominance = _smooth(np.minimum(rg,rb),.001,.018)
    excess = np.maximum(above_continuum-.0018,0)
    result = -np.expm1(-36*excess) * dominance * open_sky
    if regions:
        xx = np.linspace(0,1,proxy_w,dtype=np.float32)[None,:]
        yy = np.linspace(0,1,proxy_h,dtype=np.float32)[:,None]
        inside = np.zeros_like(result)
        for cx,cy,rx,ry in regions:
            r2 = ((xx-cx)/rx)**2 + ((yy-cy)/ry)**2
            np.maximum(inside,1-_smooth(r2,.45,1),out=inside)
        result *= inside
    return result


def _normal_blur(plane, weight, sigma):
    blurred = cv2.GaussianBlur(weight,(0,0),sigma)
    value = cv2.GaussianBlur(plane*weight,(0,0),sigma)
    default = np.median(plane[weight>.5]) if np.any(weight>.5) else 0
    normalized = value/np.maximum(blurred,1e-5)
    return default + (normalized-default)*_smooth(blurred,.020,.067)


def _proxy_shape(prepared):
    h,w = prepared.shape
    width = min(w,1250)
    height = max(1,round(h*width/w))
    return height,width


def _proxy_sky(ground, prepared, stars, *, soft=False):
    h,w = prepared.shape
    height,width = _proxy_shape(prepared)
    terrain = cv2.resize(ground,(width,height),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    stellar = np.ones((height,width),np.float32)
    for x,y,rad,_ in stars:
        cv2.circle(stellar,(round(x*width/w),round(y*height/h)),max(1,math.ceil(rad*width/w)),0,-1)
    if soft:
        stellar = cv2.GaussianBlur(stellar,(0,0),1.35)
    return stellar*(1-terrain),terrain


def _local_continuum(starless, sky):
    height,width = sky.shape
    proxy = cv2.resize(starless,(width,height),interpolation=cv2.INTER_AREA).astype(np.float32)/65535
    clean = _display_denoise(proxy,proxied=True)
    halo = max(3,width*.028)
    continuum = np.stack([_normal_blur(clean[...,c],sky,halo) for c in range(3)],axis=-1)
    return clean,continuum


def _ground_sky_correction(clean, terrain):
    """Continuously match low-frequency chroma to adjacent open sky."""
    width = clean.shape[1]
    distance = cv2.distanceTransform(np.uint8(terrain<.20),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    proximity = 1-_smooth(distance,max(1.25,width*.004),max(4,width*.054))
    sky = 1-terrain
    untouched = sky*_smooth(distance,max(2,width*.017),max(3,width*.032))
    support = _smooth(cv2.GaussianBlur(untouched,(0,0),max(4,width*.035)),.075,.38)
    channels = []
    for channel in range(3):
        value = clean[...,channel]
        nearby = _normal_blur(value,sky,max(1.5,width*.0046))
        expected = _normal_blur(value,untouched,max(4,width*.035))
        channels.append(expected-nearby)
    chroma = np.stack(channels,axis=-1)
    chroma -= (chroma @ _LUMA)[...,None]
    magnitude = np.maximum(abs(chroma).max(axis=2),1e-6)
    bound = np.minimum(1,.032/magnitude)
    return chroma*(proximity*support*bound*.78)[...,None]


def _starless_footprints(a_starless, b_starless, stars, *, broad=False):
    """Measure remaining PSF wings in the two outputs before extracting diffuse flux."""
    h,w = a_starless.shape[:2]
    resolved = []
    for x,y,r,strength in stars:
        wide = broad and r >= max(12,round(.0047*min(h,w)))
        window = max(round(r*3.8),round(.065*min(h,w))) if wide else max(round(r*2.7),r+9)
        if r < 8 or window < 12:
            resolved.append((x,y,r,strength))
            continue
        a,b = max(0,y-window),min(h,y+window+1)
        c,d = max(0,x-window),min(w,x+window+1)
        rr = np.hypot(np.arange(a,b)[:,None]-y,np.arange(c,d)[None,:]-x)
        outer = (rr > .79*window) & (rr <= window)
        if outer.sum() < 20:
            resolved.append((x,y,r,strength))
            continue
        rings = np.linspace(max(3,.51*r),.81*window,13)
        shells = [(rr >= inner) & (rr < outer_r) for inner,outer_r in zip(rings[:-1],rings[1:])]
        extent = r
        radial_peak = np.zeros(rr.shape,np.float32)
        radial_noise = .0034
        for values in (a_starless,b_starless):
            rgb = values[a:b,c:d].astype(np.float32)/65535
            quiet = cv2.GaussianBlur(rgb,(0,0),1.2)
            color = np.median(quiet[outer],axis=0)
            if not broad:
                departure = np.max(abs(quiet-color),axis=2)
                radial_noise = max(radial_noise,2.4*float(np.quantile(departure[outer],.63)))
                np.maximum(radial_peak,departure,out=radial_peak)
                continue
            outer_near = (rr > .81*window) & (rr < .90*window)
            outer_far = (rr > .91*window) & (rr <= window)
            if np.any(outer_near) and np.any(outer_far):
                scatter = np.max(abs(np.median(quiet[outer_near],axis=0)-
                                     np.median(quiet[outer_far],axis=0)))
            else:
                scatter = 0
            noise = max(.005,2.2*scatter)
            active = [shell.sum() >= 10 and np.max(abs(np.median(quiet[shell],axis=0)-color))>noise
                      for shell in shells]
            # A stable radial excess across consecutive rings distinguishes
            # an optical wing from one unrelated nebula or line through it.
            for index in range(1,len(active)):
                if active[index] and active[index-1]:
                    extent = max(extent,float(rings[index+1]))
        if not broad:
            for index,shell in enumerate(shells):
                if shell.sum() >= 10 and np.quantile(radial_peak[shell],.44)>radial_noise:
                    extent = max(extent,float(rings[index+1]))
        # Leave a continuous transition outside the measured wing so that an
        # outer ridge cannot leak past the protected PSF.
        extent = round(min(window,max(1.18*r,1.33*extent)))
        resolved.append((x,y,extent,strength))
    return tuple(resolved)


def _radial_halo_profiles(starless, footprints):
    """Measure only the circular positive flux above each PSF's outer sky."""
    h,w = starless.shape[:2]
    profiles = []
    for x,y,r,_ in footprints:
        if r < max(13,.004*min(h,w)):
            continue
        step = max(1,r//85)
        yy = np.arange(max(0,y-r),min(h,y+r+1),step)
        xx = np.arange(max(0,x-r),min(w,x+r+1),step)
        rr = np.hypot(xx[None,:]-x,yy[:,None]-y)
        image = starless[yy[:,None],xx[None,:]].astype(np.float32)/65535
        outer = (rr >= .91*r) & (rr <= r)
        if outer.sum() < 12:
            continue
        floor = np.median(image[outer],axis=0)
        rings = np.linspace(0,r,26,dtype=np.float32)
        middle = .5*(rings[1:]+rings[:-1])
        levels = np.asarray([np.median(image[use],axis=0) if np.any(use) else floor
                             for use in ((rr >= low) & (rr < high)
                                         for low,high in zip(rings[:-1],rings[1:]))],np.float32)
        levels = cv2.GaussianBlur(levels[:,None,:],(1,5),.85).reshape(-1,3)
        positive = np.maximum(levels-floor,0)
        positive *= (1-_smooth(middle,.74*r,r))[:,None]
        if float(positive.max()) > .004:
            profiles.append((x,y,r,middle,positive,floor))
    return tuple(profiles)


def _subtract_halo_flux(rgb, profiles, native_shape, target_shape, top=0):
    """Subtract measured radial flux, retaining nonradial structure in every pixel."""
    h,w = native_shape
    target_h,target_w = target_shape
    sy,sx = target_h/h,target_w/w
    end = top+rgb.shape[0]
    suppression = np.zeros_like(rgb)
    for x,y,r,samples,flux,floor in profiles:
        a,b = max(top,math.floor((y-r)*sy)),min(end,math.ceil((y+r+1)*sy))
        c,d = max(0,math.floor((x-r)*sx)),min(target_w,math.ceil((x+r+1)*sx))
        if b <= a or d <= c:
            continue
        yy = (np.arange(a,b,dtype=np.float32)+.5)/sy-.5
        xx = (np.arange(c,d,dtype=np.float32)+.5)/sx-.5
        rr = np.hypot(xx[None,:]-x,yy[:,None]-y)
        measured = np.stack([np.interp(rr,samples,flux[:,channel],right=0)
                             for channel in range(3)],axis=-1).astype(np.float32)
        crop = rgb[a-top:b-top,c:d]
        measured = np.minimum(measured,np.maximum(crop-.91*floor,0))
        present = suppression[a-top:b-top,c:d]
        np.maximum(present,measured,out=present)
    return rgb-suppression


def _b_guides(clean, sky, terrain, prepared):
    height,width = sky.shape
    light = clean @ _LUMA
    clear = sky > .95
    if not np.any(clear):
        clear = np.ones(sky.shape,bool)
    baseline = float(np.quantile(light[clear],.34))
    smooth = _normal_blur(light,sky,max(5,width*.045))
    low_frequency = np.maximum(smooth,baseline)
    fine = _normal_blur(light,sky,max(1.3,width*.0034))
    scatter = float(1.4826*np.median(abs(fine[clear]-light[clear])))
    excess = _emission_guide(clean,regions=prepared.emission_regions,open_sky=sky)
    # Smooth bright structures in contact with terrain belong to atmosphere.
    # Use the measured foreground silhouette and broad luminance, not image
    # y or distance from the frame edge, to suppress those residuals.
    distance = cv2.distanceTransform(np.uint8(terrain<.35),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    contact = 1-_smooth(distance,max(2,width*.005),max(5,width*.094))
    illumination = _smooth(smooth-baseline,.006,.065)
    reliability = np.square(1-contact*illumination)
    border = 1-_smooth(distance,max(1.4,width*.0035),max(4,width*.027))
    reliability *= 1-.94*border
    low_frequency += contact*illumination*np.maximum(fine-low_frequency,0)
    # Broad chroma wash lacks the local spatial coherence of faint gas. Leave
    # neutral diffuse contrast available in those same pixels.
    total_red = _normal_blur(excess,sky,max(7,width*.063))
    excess *= 1-.73*_smooth(total_red,.070,.24)
    return np.stack((low_frequency,fine,excess,reliability),axis=-1), max(.0028,2.1*scatter)


def _guide_band(guide, shape, top, end):
    h,w = shape
    gx = (np.arange(w,dtype=np.float32)+.5)*guide.shape[1]/w-.5
    gy = (np.arange(top,end,dtype=np.float32)+.5)*guide.shape[0]/h-.5
    return cv2.remap(guide,np.broadcast_to(gx,(end-top,w)),
                     np.broadcast_to(gy[:,None],(end-top,w)),cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)


def _atmosphere(base, matte, star_strength, diag, x, y):
    """Restore part of the scene's measured glow by relaxing its exposure curve."""
    light = base @ _LUMA
    pressure = -np.log1p(-np.minimum(light,.9999))
    z = (-.255 + np.sqrt(.255**2 + 4*.029*pressure))/(2*.029)
    inverse = np.sinh(z)
    gain = _natural_gain(diag,x,y)
    original_z = np.arcsinh(inverse/np.maximum(gain,.125))
    original_level = -np.expm1(-.255*original_z-.029*original_z**2)
    restored = base*(original_level/np.maximum(light,1e-6))[...,None]
    keep = (1-matte)*(1-_smooth(star_strength,.15,.49))
    return (np.minimum(restored,1)-base).clip(0)*keep[...,None]


def _extract_diffuse(rgb, guide, scatter, matte, bright):
    """Return positive celestial flux only, with exact zero for empty sky."""
    quiet = _display_denoise(rgb)
    light = quiet @ _LUMA
    baseline, coherent, red, reliability = np.moveaxis(guide,-1,0)
    sky = (1-matte)*(1-bright)*reliability
    # Require structure at more than one scale: a sharp StarNet residual or a
    # smooth unmodelled atmospheric lobe is insufficient on its own.
    narrow = cv2.GaussianBlur(light,(0,0),2.7)
    positive = np.maximum(np.minimum(narrow-baseline,coherent-baseline+.004)-scatter,0)
    excess = positive**2/(positive+.012)
    stretch = _midtone(excess,.100)
    color = quiet/np.maximum(light,1e-6)[...,None]
    color = np.clip(.68+.32*color,.68,1.33)
    diffuse = stretch[...,None]*color
    # Add locally coherent red flux over both green and blue continua. The
    # same footprint gate excludes the actual bright-star halo and foreground.
    red_gain = red*(_smooth(narrow-baseline,-.023,.005)*.70+.30)
    diffuse += red_gain[...,None]*np.array([.168,.039,.055],np.float32)
    return np.clip(diffuse*sky[...,None],0,.88)


def _natural_color(rgb, matte):
    # Keep naturally coloured airglow in the brighter sky, with a cleaner
    # neutral-to-blue midtone where the unmodified camera image warms shadows.
    light = rgb @ _LUMA
    sky = 1-matte
    clear = _smooth(light,.15,.30)*(1-_smooth(light,.46,.77))*sky
    grade = light+.037*clear
    saturation = (1-sky*(.34-.15*_smooth(light,.23,.45)))[...,None]
    cool = ((1-_smooth(light,.19,.49))*sky*light)[...,None]
    return np.clip(grade[...,None] + (rgb-light[...,None])*saturation +
                   cool*np.array([-.065,.005,.141],np.float32),0,1)


def _midtone(value, midpoint):
    """Power-one normalized hyperbolic stretch parameterized by its midtone.

    For D = 1 / midpoint - 2 this is (1 - (1 + D*x)**-1) normalized
    to reach one at x=1. The rational form remains stable at D=0.
    """
    value = np.clip(value,0,1)
    return (1-midpoint)*value / (midpoint+(1-2*midpoint)*value)


def _stars_for_screen(source, starless, base, matte, bright):
    delta = np.maximum(source-starless,0)
    light = delta.max(axis=2)
    around = cv2.GaussianBlur(light,(5,5),.9)
    peak = cv2.dilate(around,np.ones((5,5),np.uint8))
    # Require PSF support from neighbouring pixels or very high excess. Flat
    # grain and isolated Bayer-colour noise stay out of the stellar layer.
    neighbours = cv2.filter2D(light,-1,np.array([[0,.25,0],[.25,0,.25],[0,.25,0]],np.float32))
    psf_support = _smooth(neighbours/np.maximum(light,1e-5),.09,.30)
    gate = _smooth(light,.006,.020)*_smooth(around,.007,.031)*psf_support
    gate = np.maximum(gate,bright*_smooth(light,.0025,.016)*psf_support)
    residual = delta*(gate*(1-matte))[...,None]
    neutral = residual @ _LUMA
    saturation = (residual.max(axis=2)-residual.min(axis=2))/np.maximum(residual.max(axis=2),1e-5)
    chroma_compression = .51*_smooth(saturation,.29,.91)*(1-bright)
    residual += (neutral[...,None]-residual)*chroma_compression[...,None]
    # Correct magenta in measured blue wings without changing the warm-star
    # family or desaturating the brightness of the protected stellar halo.
    red,green,blue = np.moveaxis(residual,-1,0)
    cool_star = _smooth(blue-np.maximum(red,green),.007,.075)*bright
    purple = .80*cool_star*np.maximum(red-green,0)
    residual[...,0] -= purple
    residual[...,1] += purple*(_LUMA[0]/_LUMA[1])
    residual *= (1+.23*_smooth(light,.025,.115)*(1-bright))[...,None]
    stars = np.minimum(residual/np.maximum(1-base,1e-5),1)
    # Erosion changes PSF width as well as opacity. Compact stars retain a
    # smaller core, medium stars retain more weight and broad bright stars,
    # including their actual wings, get continuous protection.
    eroded = cv2.erode(light,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3,3)))
    inward = np.clip(eroded/np.maximum(light,1e-5),0,1)
    contrast = _smooth(peak,.025,.25)
    shrink = (1-bright)*(.82-.57*contrast)*(.24+.76*(1-inward))
    return stars,stars*shrink[...,None],light


def _decode_starless(path):
    # StarNet2 may use LZW. The shared reader can also use OpenCV when
    # tifffile's optional codecs are unavailable in a packaged installation.
    from .winter_workflow import read_rgb16_tiff
    return read_rgb16_tiff(path)


def _layer_bands(prepared, *, cancel=None):
    source = _memmap(prepared.source)
    a_starless = _decode_starless(prepared.starless)
    b_starless = _decode_starless(prepared.b_starless)
    ground = _memmap(prepared.matte)
    h,w = prepared.shape
    diag = prepared.diagnostics
    a_footprints = _starless_footprints(a_starless,b_starless,diag["bright_stars"])
    b_footprints = _starless_footprints(a_starless,b_starless,diag["bright_stars"],broad=True)
    b_halos = _radial_halo_profiles(b_starless,b_footprints)
    a_sky,terrain = _proxy_sky(ground,prepared,a_footprints)
    b_sky,_ = _proxy_sky(ground,prepared,diag["bright_stars"],soft=True)
    a_proxy,a_guide = _local_continuum(a_starless,a_sky)
    sky_match = _ground_sky_correction(a_proxy,terrain)
    b_height,b_width = b_sky.shape
    b_proxy = cv2.resize(b_starless,(b_width,b_height),interpolation=cv2.INTER_AREA).astype(np.float32)/65535
    b_proxy = _subtract_halo_flux(b_proxy,b_halos,(h,w),(b_height,b_width))
    b_guide,scatter = _b_guides(_display_denoise(b_proxy,proxied=True),b_sky,terrain,prepared)
    for top in range(0,h,128):
        _tick(cancel)
        end = min(h,top+128)
        a,b = max(0,top-14),min(h,end+14)
        _,_,x,y = _coords(prepared.inputs,a,b)
        src = source[a:b].astype(np.float32)/65535
        a_raw = a_starless[a:b].astype(np.float32)/65535
        b_raw = b_starless[a:b].astype(np.float32)/65535
        matte = ground[a:b].astype(np.float32)/255
        bright = _star_protection(diag["bright_stars"],w,a,b)
        strict = _star_protection(a_footprints,w,a,b,exclude=True)
        base = _display_denoise(a_raw)
        # StarNet2 can leave saturated central pixels or a little halo in its
        # background. Correct only flux on the measured stellar footprint.
        continuum = _guide_band(a_guide,(h,w),a,b)
        correct = (strict*(1-matte))[...,None]
        base += (continuum-base)*correct
        a_raw += (continuum-a_raw)*correct
        correction = _guide_band(sky_match,(h,w),a,b)*(1-matte)[...,None]
        base = np.clip(base+correction,0,1)
        if np.any(matte):
            foreground = _display_denoise(src,foreground=True)
            solid = _smooth(matte,.90,.9999)
            foreground += (src-foreground)*(1-solid)[...,None]
            base += (foreground-base)*matte[...,None]
        graded = _natural_color(base,matte)
        stars,reduce,light = _stars_for_screen(src,a_raw,graded,matte,bright)
        atmosphere = _atmosphere(base,matte,light,diag,x,y)
        atmosphere = (_natural_color(base+atmosphere,matte)-graded).clip(0)
        guides = _guide_band(b_guide,(h,w),a,b)
        b_raw = _subtract_halo_flux(b_raw,b_halos,(h,w),(h,w),a)
        reject_stellar = _star_protection(diag["bright_stars"],w,a,b,exclude=True,inner=.09)
        diffuse = _extract_diffuse(b_raw,guides,scatter,matte,reject_stellar)
        keep = slice(top-a,end-a)
        yield top,end,graded[keep],atmosphere[keep],diffuse[keep],stars[keep],reduce[keep]


def _layer_file(prepared, *, report=None, cancel=None):
    if prepared.b_starless is None or prepared.matte is None:
        raise ValueError("Dual-branch prepared sources are required")
    identity = hashlib.sha256(repr((prepared.starless,prepared.b_starless,prepared.emission_regions)).encode()).hexdigest()[:20]
    path = prepared.source.parent / f"dual-layers-9-{identity}.npy"
    if path.is_file():
        return path
    _report(report,"正在降噪并分离自然天空、星云和星点")
    h,w = prepared.shape
    with tempfile.TemporaryDirectory(prefix="winter-layers-",dir=path.parent) as folder:
        temporary = Path(folder)/path.name
        result = np.lib.format.open_memmap(temporary,mode="w+",dtype=np.uint16,shape=(h,w,5,3))
        try:
            for top,end,*layers in _layer_bands(prepared,cancel=cancel):
                for index, layer in enumerate(layers):
                    result[top:end,:,index,:] = _encode16(layer)
            result.flush()
        finally:
            del result
        _tick(cancel)
        try:
            temporary.replace(path)
        except PermissionError:
            # Another viewer may have built and opened the identical cache.
            if not path.is_file():
                raise
    return path


def _read_layers(prepared, *, report=None, cancel=None):
    return np.load(_layer_file(prepared,report=report,cancel=cancel),mmap_mode="r")


def _weight(value, label):
    weight = float(value)/100
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError(f"{label} must be in 0–100%")
    return weight


def _weights(lp_reblend, nebula_strength, star_reduction):
    return (_weight(lp_reblend,"Natural light pollution"),_weight(nebula_strength,"Nebula strength"),
            _weight(star_reduction,"Star reduction"))


def _render_pixels(data, weights):
    lp,nebula,reduction = weights
    base,glow,signal,stars,shrink = np.moveaxis(data.astype(np.float32)/65535,2,0)
    sky = base + lp*glow
    sky += nebula*signal*(1-sky)
    stellar = stars-reduction*shrink
    return sky + stellar*(1-sky)


def _preview_shape(prepared,width):
    h,w = prepared.shape
    width = min(w,max(1,int(width)))
    return max(1,round(h*width/w)),width


def _accumulate_area(destination, pixels, top, end, height):
    """Integrate source rows over exact destination pixel footprints."""
    h,w = destination.shape[:2]
    a,b = int(top*h/height),min(h,math.ceil(end*h/height))
    bounds = np.clip(np.arange(a,b+1,dtype=np.float64)*height/h-top,0,end-top)
    strip = cv2.resize(pixels,(w,end-top),interpolation=cv2.INTER_AREA)
    strip = strip.reshape(end-top,w,3)
    cumulative = np.concatenate((np.zeros_like(strip[:1]),np.cumsum(strip,axis=0)))
    i = np.minimum(bounds.astype(int),end-top-1)
    running = cumulative[i] + (bounds-i).astype(np.float32)[:,None,None]*strip[i]
    destination[a:b] += np.diff(running,axis=0)*np.float32(h/height)


def _preview_terms(prepared, data, h, w):
    cached = prepared._preview.get((h,w))
    if cached is not None:
        return cached
    height = prepared.shape[0]
    groups = np.zeros((8,h,w,3),np.float32)
    for top in range(0,height,128):
        end = min(height,top+128)
        base,glow,signal,stars,shrink = np.moveaxis(data[top:end].astype(np.float32)/65535,2,0)
        sky_room = 1-base
        star_room = 1-stars
        nebula_room = signal*sky_room
        nebula_glow = -signal*glow
        terms = (base+stars*sky_room,glow*star_room,nebula_room*star_room,nebula_glow*star_room,
                 -sky_room*shrink,glow*shrink,nebula_room*shrink,nebula_glow*shrink)
        for result,term in zip(groups,terms):
            _accumulate_area(result,term,top,end,height)
    prepared._preview.clear()
    prepared._preview[(h,w)] = groups
    return groups


def render_preview(prepared, lp_reblend=25, *, nebula_strength=65, star_reduction=45,
                   max_width=1800, roi=None, bit_depth=8):
    """Render the shared layers. A native rectangle is (x, y, width, height)."""
    weights = _weights(lp_reblend,nebula_strength,star_reduction)
    if bit_depth not in (8,16):
        raise ValueError("Preview bit depth must be 8 or 16")
    image_h,image_w = prepared.shape
    h,w = _preview_shape(prepared,max_width)
    if roi is not None:
        x,y,w,h = map(int,roi)
        if min(x,y) < 0 or min(w,h) <= 0 or x+w > image_w or y+h > image_h:
            raise ValueError("Native preview rectangle lies outside the image")
    else:
        x=y=0
    data = None
    if roi is not None or w == image_w:
        data = _read_layers(prepared)
        rgb = np.empty((h,w,3),np.uint16)
        for row in range(0,h,128):
            end = min(h,row+128)
            rgb[row:end] = _encode16(_render_pixels(data[y+row:y+end,x:x+w],weights))
    else:
        terms = prepared._preview.get((h,w))
        if terms is None:
            data = _read_layers(prepared)
            terms = _preview_terms(prepared,data,h,w)
        lp,nebula,reduction = weights
        a,p,n,pn,s,ps,ns,pns = terms
        rgb = _encode16(a + lp*p + nebula*(n+lp*pn) + reduction*(s+lp*ps+nebula*(ns+lp*pns)))
    return rgb if bit_depth == 16 else np.rint(rgb.astype(np.float32)/257).astype(np.uint8)


def render_branch_diagnostics(prepared, lp_reblend=25, *, nebula_strength=65, star_reduction=45,
                              max_width=1600):
    """Return downsampled native components as RGB float arrays for visual QA."""
    lp,_,reduction = _weights(lp_reblend,nebula_strength,star_reduction)
    data = _read_layers(prepared)
    h,w = _preview_shape(prepared,max_width)
    height,width = prepared.shape
    keys = ("a_starless","b_signal","a_stars_reduced","bright_star_protection")
    parts = {key: np.zeros((h,w,3),np.float32) for key in keys}
    for top in range(0,height,128):
        end = min(height,top+128)
        base,glow,signal,stars,shrink = np.moveaxis(data[top:end].astype(np.float32)/65535,2,0)
        bright = _star_protection(prepared.diagnostics["bright_stars"],width,top,end)
        layers = (base+lp*glow,signal,stars-reduction*shrink,np.repeat(bright[...,None],3,axis=2))
        for key,layer in zip(keys,layers):
            _accumulate_area(parts[key],layer,top,end,height)
    return parts


def export_linear_winter(prepared, output_path, lp_reblend=25, *, nebula_strength=65, star_reduction=45,
                         report=None, cancel=None):
    """Export the exact rendered full-resolution RGB as 16-bit sRGB TIFF."""
    weights = _weights(lp_reblend,nebula_strength,star_reduction)
    output_path = _validate_output(output_path,prepared.inputs)
    if output_path.suffix.lower() not in {".tif",".tiff"}:
        raise ValueError("Linear winter rendering exports a 16-bit TIFF")
    if output_path in (prepared.source,prepared.starless,prepared.b_source,prepared.b_starless,prepared.matte):
        raise ValueError("Export path overlaps a prepared component")
    _tick(cancel)
    data = _read_layers(prepared,report=report,cancel=cancel)
    h,w = prepared.shape
    output_path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="winter-render-",dir=output_path.parent) as folder:
        temporary = Path(folder)/"render.tif"
        result = tifffile.memmap(temporary,shape=(h,w,3),dtype=np.uint16,
                                 photometric="rgb",iccprofile=_SRGB)
        _report(report,"正在写入全尺寸 16 位冬季星空 TIFF")
        try:
            for top in range(0,h,128):
                _tick(cancel)
                end = min(h,top+128)
                result[top:end] = _encode16(_render_pixels(data[top:end],weights))
            result.flush()
        finally:
            del result
        _tick(cancel)
        temporary.replace(output_path)
    return output_path
