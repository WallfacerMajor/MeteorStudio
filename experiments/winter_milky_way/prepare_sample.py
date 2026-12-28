"""Read-only RAW sampling and sky-aligned reference stack for winter experiments.

All generated files are written below an explicit review directory, never beside RAWs.
"""

from __future__ import annotations

import argparse
import io
import json
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import rawpy
import tifffile
from scipy.spatial import cKDTree


def list_raws(source: Path) -> list[Path]:
    return sorted(source.glob("*.ARW"))


def thumbnail(path: Path) -> Image.Image:
    with rawpy.imread(str(path)) as raw:
        thumb = raw.extract_thumb()
        if thumb.format == rawpy.ThumbFormat.JPEG:
            return Image.open(io.BytesIO(thumb.data)).convert("RGB")
        return Image.fromarray(thumb.data).convert("RGB")


def contact(source: Path, output: Path, step: int = 5) -> None:
    raws = list_raws(source)
    picks = sorted(set([0, len(raws) - 1] + list(range(0, len(raws), step))))
    tile_w, tile_h, columns = 400, 300, 5
    sheet = Image.new("RGB", (tile_w * columns, tile_h * ((len(picks) + columns - 1) // columns)), "#171a20")
    draw = ImageDraw.Draw(sheet)
    rows = []
    for index, pos in enumerate(picks):
        path = raws[pos]
        im = thumbnail(path)
        im.thumbnail((tile_w, tile_h - 38))
        x, y = (index % columns) * tile_w, (index // columns) * tile_h
        sheet.paste(im, (x + (tile_w - im.width) // 2, y))
        stamp = datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        draw.text((x + 8, y + tile_h - 32), f"{path.stem}  {stamp}", fill="white")
        rows.append({"name": path.name, "mtime": stamp, "thumb_size": list(im.size), "size_bytes": path.stat().st_size})
    output.mkdir(parents=True, exist_ok=True)
    sheet.save(output / "contact.jpg", quality=92)
    (output / "contact.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"count": len(raws), "sampled": len(rows), "contact": str(output / "contact.jpg")}, ensure_ascii=False))


def exif(path: Path) -> dict:
    """Read capture metadata; missing tags (e.g. manual lenses) never abort the run."""
    path = Path(path)

    def ratio(value):
        if isinstance(value, tuple) and len(value) == 2 and value[1]:
            return value[0] / value[1]
        return value

    tags, page_tags = {}, {}
    try:
        with tifffile.TiffFile(path) as f:
            page_tags = f.pages[0].tags
            exif_tag = page_tags.get("ExifTag")
            if exif_tag is not None and isinstance(exif_tag.value, dict):
                tags = dict(exif_tag.value)
            model_tag = page_tags.get("Model")
            model = model_tag.value if model_tag is not None else None
    except Exception:  # RAW containers that are not TIFF-based (CR3, RAF, ...)
        model = None
    captured = tags.get("DateTimeOriginal")
    if not captured:
        # Stable, order-preserving fallback: the file's modification time.
        captured = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y:%m:%d %H:%M:%S")
    return {"model": model, "lens_model": tags.get("LensModel"), "captured": captured,
            "exposure_s": ratio(tags.get("ExposureTime")), "f_number": ratio(tags.get("FNumber")),
            "iso": tags.get("ISOSpeedRatings"), "focal_mm": ratio(tags.get("FocalLength"))}


def raw_linear(path: Path, half: bool) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(half_size=half, output_bps=16, gamma=(1, 1),
                              no_auto_bright=True, use_camera_wb=True,
                              output_color=rawpy.ColorSpace.sRGB)
        factor = 2 if half else 1
        sizes = raw.sizes
        y = sizes.crop_top_margin // factor
        x = sizes.crop_left_margin // factor
        h = sizes.crop_height // factor
        w = sizes.crop_width // factor
        return rgb[y:y+h, x:x+w].copy()


DEVELOP_VERSION = 2
DEVELOP_GAMMA = .52
DEVELOP_SKY_TARGET = .18   # display level of the sky-background median (0..1)
DEVELOP_BLACK = .08        # common black point, fraction of the sky median level
DEVELOP_SHOULDER = .80


def reduce_linear(linear, factor: int = 8) -> np.ndarray:
    """Block-mean a (possibly memory-mapped) linear frame in row strips -> float32 16-bit units."""
    h, w = linear.shape[:2]
    rows, cols = h // factor, w // factor
    out = np.empty((rows, cols, 3), np.float32)
    step = 16  # output rows per strip
    for top in range(0, rows, step):
        end = min(rows, top + step)
        strip = np.asarray(linear[top*factor:end*factor, :cols*factor], np.float32)
        out[top:end] = strip.reshape(end-top, factor, cols, factor, 3).mean(axis=(1, 3))
    return out


def estimate_develop(reduced: np.ndarray, sky_weight: np.ndarray | None = None) -> np.ndarray:
    """Adaptive development parameters from measured sky, not from fixed constants.

    Returns ``[gain_r, gain_g, gain_b, black_r, black_g, black_b, scale]``: gains equalise the
    sky median across channels (RAW already carries the camera white balance), the black point
    is a small common pedestal, and ``scale`` is an exposure gain placing the sky-background
    median at a fixed display level, so the result adapts to the exposure of each set.
    """
    h, w = reduced.shape[:2]
    mask = None
    if sky_weight is not None and sky_weight.shape == (h, w):
        mask = sky_weight > .9
        mask = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    if mask is None or np.count_nonzero(mask) < max(64, h*w*.02):
        mask = np.zeros((h, w), bool)
        mask[h//8:h//2, w//8:7*w//8] = True
    sky = reduced[mask]
    # Multiplicative sky-median equalisation (neutral background, no invented tint). A single
    # global additive pedestal would imprint colour on any light-pollution gradient, so only a
    # small common black point is removed and the rest of the glow stays as photographed.
    medians = np.maximum(np.median(sky, axis=0), 1.0)
    gains = np.clip(medians[1] / medians, .35, 2.5)
    reference = float(medians[1])
    black = DEVELOP_BLACK * reference
    median = max((reference - black) / 65535, 2e-4)
    scale = float(np.clip(DEVELOP_SKY_TARGET ** (1 / DEVELOP_GAMMA) / median, 1.0, 8.0))
    return np.array([*gains, black, black, black, scale], np.float64)


def auto_params(linear, check_cancelled=None) -> np.ndarray:
    """Two-pass estimate: provisional develop -> SkySeg open-sky weight -> final parameters."""
    reduced = reduce_linear(linear)
    if check_cancelled is not None:
        check_cancelled()
    provisional = estimate_develop(reduced)
    try:
        if __package__:
            from .engine import analyze_sky
        else:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from experiments.winter_milky_way.engine import analyze_sky
        scope = analyze_sky(_develop_adaptive(reduced, provisional))
        if scope.available:
            return estimate_develop(reduced, np.asarray(scope.weight))
    except Exception:
        pass
    return provisional


def _develop_adaptive(linear: np.ndarray, p: np.ndarray) -> np.ndarray:
    v = np.maximum(linear.astype(np.float32) * p[:3].astype(np.float32) - p[3:6].astype(np.float32), 0)
    v = np.power(v * np.float32(p[6] / 65535.), DEVELOP_GAMMA)
    # Hue-preserving soft shoulder: compress by the brightest channel so a saturated star
    # keeps its measured colour instead of clipping channel by channel.
    peak = v.max(axis=2, keepdims=True)
    s = DEVELOP_SHOULDER
    soft = np.where(peak > s, s + (1-s) * np.tanh((peak-s) / (1-s)), peak)
    v = v * (soft / np.maximum(peak, 1e-6))
    return np.uint16(np.rint(np.clip(v, 0, 1) * 65535))


def develop(linear: np.ndarray, gains: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Develop linear RAW RGB16. ``gains`` may be the legacy 3-vector or adaptive 7-vector."""
    if gains is None:
        gains = auto_params(linear)
    gains = np.asarray(gains, np.float64)
    if gains.size == 7:
        return _develop_adaptive(linear, gains), gains
    # Legacy fixed curve, kept so previously saved stacks reblend identically.
    v = np.maximum(linear.astype(np.float32) * gains.reshape(1, 1, 3) - 60., 0.)
    v = np.power(np.clip(v * 2.15 / 65535., 0, 1), .52)
    v = v + .009 * (1 - v) ** 3
    return np.uint16(np.rint(v * 65535)), gains


def save_preview(rgb: np.ndarray, path: Path) -> None:
    h, w = rgb.shape[:2]
    step = max(1, int(np.ceil(w / 1400)))
    im = Image.fromarray(np.right_shift(rgb[::step, ::step], 8).astype(np.uint8))
    im.thumbnail((1400, 1400))
    im.save(path, quality=92)


def reference(source: Path, output: Path, stem: str, half: bool) -> None:
    path = source / f"{stem}.ARW"
    linear = raw_linear(path, half)
    rgb, gains = develop(linear)
    suffix = "half" if half else "full"
    output.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(output / f"reference-{suffix}.tif", rgb, photometric="rgb")
    save_preview(rgb, output / f"reference-{suffix}.jpg")
    data = {"source": str(path), "exif": exif(path), "shape": list(rgb.shape),
            "dtype": str(rgb.dtype), "channel_gains": gains.tolist(),
            "curve": "linear RAW -> channel WB -> subtract 60 -> gain 2.15 -> gamma 0.52"}
    (output / f"reference-{suffix}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False))


def stars(rgb: np.ndarray) -> np.ndarray:
    preview = (rgb / 257).astype(np.uint8)
    gray = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY)
    hp = cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 3))
    mask = np.zeros_like(gray)
    mask[80:int(gray.shape[0] * .52), 80:-80] = 255
    points = cv2.goodFeaturesToTrack(hp, maxCorners=1500, qualityLevel=.045,
                                      minDistance=10, mask=mask, blockSize=5)
    return points.reshape(-1, 2) if points is not None else np.empty((0, 2), np.float32)


def terms(points: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    x = (points[..., 0] / w - .5) * 2
    y = (points[..., 1] / h - .5) * 2
    return np.stack((np.ones_like(x), x, y, x*x, x*y, y*y,
                     x*x*x, x*x*y, x*y*y, y*y*y), axis=-1)


def alignment(ref_points: np.ndarray, image_points: np.ndarray,
              size: tuple[int, int]) -> tuple[np.ndarray, dict]:
    # RANSAC tolerates unrelated stars and bright transients. Reject weak fits.
    tree = cKDTree(ref_points)
    scale = size[0] / 3976
    distances, indices = tree.query(image_points, distance_upper_bound=55 * scale)
    matched = np.isfinite(distances)
    current = image_points[matched].astype(np.float32)
    target = ref_points[indices[matched]].astype(np.float32)
    matrix, inliers = cv2.estimateAffinePartial2D(current, target, method=cv2.RANSAC,
                                                   ransacReprojThreshold=2.5 * scale,
                                                   maxIters=6000, confidence=.999)
    count = int(np.count_nonzero(inliers)) if inliers is not None else 0
    if matrix is None or count < 35:
        raise ValueError(f"insufficient star matches: {count}")
    predicted = cv2.transform(current.reshape(1, -1, 2), matrix).reshape(-1, 2)
    residual = np.linalg.norm(predicted - target, axis=1)
    rms = float(np.sqrt(np.mean(residual[inliers[:, 0] != 0] ** 2)))
    if rms > 1.7 * scale:
        raise ValueError(f"star residual too large: {rms:.2f}px")
    # Inverse cubic field captures wide-angle sky rotation while keeping the
    # reference canvas and its ground perfectly fixed.
    selected = inliers[:, 0] != 0
    basis = terms(target, size)
    coefficients = np.linalg.lstsq(basis[selected], current[selected], rcond=None)[0]
    for _ in range(4):
        error = np.linalg.norm(basis @ coefficients - current, axis=1)
        selected = error < 2.0 * scale
        if np.count_nonzero(selected) < 35:
            break
        coefficients = np.linalg.lstsq(basis[selected], current[selected], rcond=None)[0]
    error = np.linalg.norm(basis @ coefficients - current, axis=1)
    field_rms = float(np.sqrt(np.mean(error[selected] ** 2)))
    p95 = float(np.quantile(error[selected], .95))
    if field_rms > 1.15 * scale or p95 > 2.1 * scale:
        raise ValueError(f"cubic registration residual {field_rms:.2f}/{p95:.2f}px")
    return coefficients, {"matches": len(current), "inliers": int(np.count_nonzero(selected)),
                          "affine_rms_px": rms, "rms_px": field_rms,
                          "p95_px": p95, "coefficients": coefficients.tolist()}


def warp_cubic(image: np.ndarray, coefficients: np.ndarray,
               output: np.ndarray) -> None:
    h, w = image.shape[:2]
    xx = np.arange(w, dtype=np.float32)[None, :]
    for y in range(0, h, 128):
        end = min(y + 128, h)
        yy = np.arange(y, end, dtype=np.float32)[:, None]
        points = np.empty((end-y, w, 2), np.float32)
        points[..., 0] = xx
        points[..., 1] = yy
        basis = terms(points, (w, h))
        mx = np.sum(basis * coefficients[:, 0], axis=-1).astype(np.float32)
        my = np.sum(basis * coefficients[:, 1], axis=-1).astype(np.float32)
        output[y:end] = cv2.remap(image, mx, my, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT)


def max_registered_motion(sequence: Path, shape: tuple[int, int]) -> float:
    """Maximum measured corner displacement in Siril's homographies."""
    h, w = shape
    corners = np.array([[0, w-1, 0, w-1], [0, 0, h-1, h-1], [1, 1, 1, 1]], np.float64)
    largest = 0.
    if not sequence.is_file():
        return largest
    for line in sequence.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("R1 ") or " H " not in line:
            continue
        try:
            matrix = np.array([float(v) for v in line.split(" H ")[1].split()[:9]]).reshape(3, 3)
            mapped = matrix @ corners
            mapped = mapped[:2] / mapped[2:3]
            largest = max(largest, float(np.max(np.linalg.norm(mapped-corners[:2], axis=0))))
        except (ValueError, ZeroDivisionError):
            continue
    return largest


def sky_weight(reference_rgb: np.ndarray, scope, motion_px: float) -> np.ndarray:
    """Semantic open sky, buffered by real star-registration displacement.

    Ground/branch pixels remain exactly zero; feather exists only on the sky
    side of the measured boundary. No image-height cutoff is involved.
    """
    h, w = reference_rgb.shape[:2]
    if not scope.available:
        return np.zeros((h, w), np.float32)
    support = np.asarray(scope.support > 0, np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
    roots = set(np.unique(labels[:max(1, labels.shape[0]//50)]).tolist()) - {0}
    keep = [label for label in roots if stats[label, cv2.CC_STAT_AREA] >= support.size*.01]
    if not keep:
        return np.zeros((h, w), np.float32)
    connected = np.isin(labels, keep).astype(np.uint8)
    distance_small = cv2.distanceTransform(connected, cv2.DIST_L2, 5)
    scale = connected.shape[1] / w
    buffer_small = (motion_px + 12) * scale
    feather_small = max(3., 30 * scale)
    effective = np.clip((distance_small-buffer_small)/feather_small, 0, 1)
    effective = effective*effective*(3-2*effective)
    weight = cv2.resize(effective, (w, h), interpolation=cv2.INTER_LINEAR)
    # Recover narrow, dark tree branches omitted by low-res SkySeg. Only dark
    # components actually attached to semantic ground are allowed to cut sky.
    gray = cv2.cvtColor(np.right_shift(reference_rgb, 8).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    local = cv2.GaussianBlur(gray, (0, 0), 60)
    near = cv2.resize(np.uint8(distance_small < buffer_small+80), (w, h),
                      interpolation=cv2.INTER_NEAREST) > 0
    candidate = np.uint8((gray.astype(np.float32) < local.astype(np.float32)*.78) & near)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, branch_labels, branch_stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    ground_seed = cv2.dilate(1-cv2.resize(connected, (w, h), interpolation=cv2.INTER_NEAREST),
                             np.ones((5, 5), np.uint8)) > 0
    touching = np.unique(branch_labels[ground_seed & (candidate > 0)])
    touching = [int(v) for v in touching if v > 0 and branch_stats[v, cv2.CC_STAT_AREA] >= 20]
    if touching:
        branches = np.isin(branch_labels, touching).astype(np.uint8)
        branch_distance = cv2.distanceTransform(1-branches, cv2.DIST_L2, 5)
        branch_weight = np.clip((branch_distance-(motion_px+12))/30., 0, 1)
        branch_weight = branch_weight*branch_weight*(3-2*branch_weight)
        weight *= branch_weight
    return np.asarray(weight, np.float32)


def blend_display(sky_rgb: np.ndarray, ground_rgb: np.ndarray,
                  weight: np.ndarray) -> np.ndarray:
    """Blend already-developed RGB16 images; zero-weight ground is exact."""
    result = np.uint16(np.rint(sky_rgb * weight[..., None] +
                                ground_rgb * (1-weight[..., None])))
    result[weight <= 0] = ground_rgb[weight <= 0]
    return result


def stack(source: Path, output: Path, start: int, stop: int, stem: str, half: bool) -> None:
    output.mkdir(parents=True, exist_ok=True)
    paths = [source / f"DSC{i:05d}.ARW" for i in range(start, stop + 1)]
    reference_path = source / f"{stem}.ARW"
    reference_linear = raw_linear(reference_path, half)
    ref_rgb, gains = develop(reference_linear)
    ref_points = stars(ref_rgb)
    h, w = reference_linear.shape[:2]
    suffix = "half" if half else "full"
    work = output / f"aligned-{suffix}.dat"
    mapped = np.memmap(work, dtype=np.uint16, mode="w+", shape=(len(paths), h, w, 3))
    records = []
    accepted = []
    for index, path in enumerate(paths):
        row = {"name": path.name, "exif": exif(path)}
        try:
            linear = reference_linear if path == reference_path else raw_linear(path, half)
            if path == reference_path:
                coefficients = None
                metrics = {"inliers": len(ref_points), "rms_px": 0., "coefficients": None}
            else:
                frame_rgb, _ = develop(linear, gains)
                coefficients, metrics = alignment(ref_points, stars(frame_rgb), (w, h))
            if coefficients is None:
                mapped[index] = linear
            else:
                warp_cubic(linear, coefficients, mapped[index])
            accepted.append(index)
            row.update(metrics)
            row["accepted"] = True
        except Exception as exc:
            row.update({"accepted": False, "reason": str(exc)})
        records.append(row)
        print(json.dumps({"frame": index + 1, "total": len(paths), "name": path.name,
                          "accepted": row["accepted"], "rms": row.get("rms_px"),
                          "reason": row.get("reason")}, ensure_ascii=False), flush=True)
    mapped.flush()
    if len(accepted) < 8:
        raise ValueError(f"only {len(accepted)} registered frames")
    result = np.empty_like(reference_linear)
    for y in range(0, h, 96):
        end = min(y + 96, h)
        block = np.asarray(mapped[accepted, y:end], dtype=np.float32)
        # A robust, clipped mean removes aircraft/meteor trails and outliers.
        median = np.median(block, axis=0)
        mad = np.median(np.abs(block - median), axis=0)
        good = np.abs(block - median) <= np.maximum(3.5 * 1.4826 * mad, 90.)
        good &= block > 0
        numerator = np.sum(np.where(good, block, 0.), axis=0)
        denominator = np.maximum(np.sum(good, axis=0), 1)
        result[y:end] = np.uint16(np.clip(numerator / denominator, 0, 65535))
    del mapped
    work.unlink()
    result_rgb, _ = develop(result, gains)
    weight = sky_weight(ref_rgb)[..., None]
    combined = np.uint16(np.rint(result_rgb * weight + ref_rgb * (1. - weight)))
    tifffile.imwrite(output / f"sky-stack-{suffix}.tif", combined, photometric="rgb")
    save_preview(combined, output / f"sky-stack-{suffix}.jpg")
    summary = {"reference": str(reference_path), "start": start, "stop": stop,
               "accepted": len(accepted), "frames": records, "shape": list(combined.shape),
               "dtype": str(combined.dtype), "blend": "sky robust mean with soft reference-ground mask"}
    (output / f"sky-stack-{suffix}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"accepted": len(accepted), "output": str(output / f"sky-stack-{suffix}.tif")}, ensure_ascii=False))


def siril_inputs(source: Path, output: Path, start: int, stop: int, stem: str) -> None:
    """Create a disposable linear TIFF sequence for Siril from read-only RAWs."""
    work = output / "siril-work"
    work.mkdir(parents=True, exist_ok=True)
    entries = []
    for index, number in enumerate(range(start, stop + 1), 1):
        src = source / f"DSC{number:05d}.ARW"
        dest = work / f"light_{index:05d}.tif"
        if not dest.exists():
            tifffile.imwrite(dest, raw_linear(src, False), photometric="rgb")
        entries.append({"index": index, "source": str(src), "temp": str(dest),
                        "exif": exif(src), "source_size": src.stat().st_size,
                        "source_mtime_ns": src.stat().st_mtime_ns})
        print(f"linear {index}/{stop-start+1} {src.name}", flush=True)
    (output / "siril-inputs.json").write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
    ref_index = int(stem.removeprefix("DSC")) - start + 1
    script = "\n".join(("requires 1.4.4", "convert lights -fitseq", f"setref lights {ref_index}",
                        "register lights -2pass -transf=homography -maxstars=2000",
                        "seqapplyreg lights -framing=current -interp=lanczos4",
                        "stack r_lights rej mad 3 3 -norm=addscale -out=siril-stack-linear.fit",
                        "load siril-stack-linear.fit", "savetif siril-stack-linear", "exit", ""))
    (work / "stack.ssf").write_text(script, encoding="ascii")
    print(json.dumps({"siril_work": str(work), "reference_index": ref_index,
                      "script": str(work / "stack.ssf")}, ensure_ascii=False))


def siril_finish(output: Path, reference_index: int, crop: tuple[int, int, int, int],
                 frame_count: int | None = None, ground_path: Path | None = None, *,
                 check_cancelled=None, quiet: bool = False, require_sky: bool = False,
                 compact: bool = False, preserve_frame: bool = False) -> Path:
    if __package__:
        from .engine import analyze_sky, sky_weight_view
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from experiments.winter_milky_way.engine import analyze_sky, sky_weight_view
    work = output / "siril-work"
    reference = tifffile.memmap(work / f"light_{reference_index:05d}.tif")
    full_linear = tifffile.memmap(work / "siril-fixed-linear.tif")
    min_linear = full_linear if preserve_frame else tifffile.memmap(work / "siril-min-linear.tif")
    h, w = reference.shape[:2]
    x, y, cw, ch = crop
    if full_linear.shape != reference.shape or min_linear.shape[:2] != (ch, cw):
        raise ValueError("Siril output size differs from input or proposed crop")
    gains = auto_params(reference, check_cancelled)
    ref_out = tifffile.memmap(output / "reference-full.tif", shape=reference.shape,
                              dtype=np.uint16, photometric="rgb")
    for top in range(0, h, 128):
        if check_cancelled is not None:
            check_cancelled()
        end = min(top + 128, h)
        ref_out[top:end], _ = develop(reference[top:end], gains)
    ref_out.flush()
    ground_out = ref_out
    if ground_path is not None:
        ground_linear = tifffile.memmap(ground_path)
        if ground_linear.shape != reference.shape or ground_linear.dtype != np.uint16:
            raise ValueError("独立地景须为参考坐标 RGB16 线性 TIFF")
        ground_out = tifffile.memmap(output / "ground-full.tif", shape=reference.shape,
                                     dtype=np.uint16, photometric="rgb")
        for top in range(0, h, 128):
            if check_cancelled is not None:
                check_cancelled()
            end = min(top + 128, h)
            ground_out[top:end], _ = develop(ground_linear[top:end], gains)
        ground_out.flush()
        save_preview(ground_out, output / "ground-full.jpg")
    scope = analyze_sky(ref_out)
    motion_px = max_registered_motion(work / "lights.seq", (h, w))
    ground_guard = sky_weight(ref_out, scope, motion_px)
    if require_sky and not np.any(ground_guard[y:y+ch, x:x+cw]):
        raise ValueError("无法在公共裁切内区分可用天空，不能自动冻结地景。请改用已显影的叠图。")
    outputs = [("siril-crop-full.tif", min_linear, (x, y), ground_out[y:y+ch, x:x+cw])]
    if not compact:
        outputs.insert(0, ("siril-full.tif", full_linear, (0, 0), ground_out))
    for name, source_linear, origin, ground in outputs:
        oh, ow = source_linear.shape[:2]
        target = tifffile.memmap(output / name, shape=(oh, ow, 3),
                                 dtype=np.uint16, photometric="rgb")
        is_crop = name == "siril-crop-full.tif"
        if is_crop:
            pure_sky = tifffile.memmap(output / "siril-sky-crop-full.tif", shape=(oh, ow, 3),
                                       dtype=np.uint16, photometric="rgb")
            ground_mask = tifffile.memmap(output / "ground-mask-crop.tif", shape=(oh, ow),
                                          dtype=np.uint8, photometric="minisblack")
        for top in range(0, oh, 128):
            if check_cancelled is not None:
                check_cancelled()
            end = min(top + 128, oh)
            sky, _ = develop(source_linear[top:end], gains)
            if preserve_frame:
                empty = np.all(source_linear[top:end] == 0, axis=2)
                if np.any(empty):
                    sky[empty] = ground[top:end][empty]
            weight = ground_guard[origin[1]+top:origin[1]+end, origin[0]:origin[0]+ow]
            if is_crop:
                mask_bytes = np.uint8(np.rint((1-weight)*255))
                weight = 1-mask_bytes.astype(np.float32)/255
            target[top:end] = blend_display(sky, ground[top:end], weight)
            if is_crop:
                pure_sky[top:end] = sky
                ground_mask[top:end] = mask_bytes
        target.flush()
        if is_crop:
            pure_sky.flush()
            ground_mask.flush()
        save_preview(target, output / name.replace(".tif", ".jpg"))
        if not quiet:
            print(f"developed {name} {target.shape}", flush=True)
    crop_ref = tifffile.memmap(output / "reference-crop-full.tif", shape=(ch, cw, 3),
                               dtype=np.uint16, photometric="rgb")
    crop_ref[:] = ref_out[y:y+ch, x:x+cw]
    crop_ref.flush()
    save_preview(crop_ref, output / "reference-crop-full.jpg")
    info = {"siril_version": "1.4.4", "reference_index_1based": reference_index,
            "source_shape": [h, w], "crop_xywh": list(crop), "sky_status": scope.status,
            "gains": gains.tolist(), "registered": frame_count,
            "ground_linear": str(ground_path) if ground_path else "reference frame",
            "max_registered_motion_px": motion_px,
            "stack": "Siril winsorized sigma clipping 3/3, homography, Lanczos4"}
    (output / "siril-result.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest_path = output / "input-manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        sources = [entry["source"] for entry in manifest["sources"]]
    elif (output / "siril-inputs.json").is_file():
        sources = [entry["source"] for entry in json.loads((output / "siril-inputs.json").read_text(encoding="utf-8"))]
    else:
        sources = []
    sidecar = {"schema": 1, "kind": "winter_siril_stack", "crop_xywh": list(crop),
               "source_shape": [h, w], "sources": sources,
               "reference_index_1based": reference_index, "reference_index_current": reference_index,
               "gains": gains.tolist(), "sky_layer": "siril-sky-crop-full.tif",
               "reference_layer": "reference-crop-full.tif",
               "default_ground_mask": "ground-mask-crop.tif",
               "current_ground_mask": "ground-mask-crop.tif",
               "base_image": "siril-crop-full.tif", "current_image": "siril-crop-full.tif",
               "mask_semantics": "uint8 0=sky stack, 255=frozen reference ground, gray=transition",
               "versions": []}
    (output / "winter-stack.json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False), encoding="utf-8")
    return output / "siril-crop-full.tif"


def mask_proposal(output: Path) -> None:
    if __package__:
        from .engine import analyze_sky
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from experiments.winter_milky_way.engine import analyze_sky
    ref = tifffile.memmap(output / "reference-full.tif")
    h, w = ref.shape[:2]
    scope = analyze_sky(ref)
    motion = max_registered_motion(output / "siril-work" / "lights.seq", (h, w))
    weight = sky_weight(ref, scope, motion)
    ground = np.uint8(np.rint((1-weight)*255))
    width = 1200
    height = round(h*width/w)
    small_mask = cv2.resize(ground, (width, height), interpolation=cv2.INTER_AREA)
    Image.fromarray(small_mask, "L").save(output / "ground-mask-proposal-1200.png")
    small_image = cv2.resize(np.right_shift(ref, 8).astype(np.uint8), (width, height),
                             interpolation=cv2.INTER_AREA)
    alpha = small_mask.astype(np.float32)/255*.38
    overlay = small_image.astype(np.float32)
    overlay[..., 0] = overlay[..., 0]*(1-alpha)+alpha*235
    overlay[..., 1] *= 1-alpha*.7
    overlay[..., 2] *= 1-alpha*.7
    Image.fromarray(np.uint8(np.rint(overlay)), "RGB").save(output / "ground-overlay-proposal-1200.jpg", quality=93)
    print(json.dumps({"scope": scope.status, "motion_px": motion,
                      "ground_fraction": float(np.mean(ground==255)),
                      "proposal": str(output / "ground-overlay-proposal-1200.jpg")}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["contact", "reference", "stack", "siril-inputs", "siril-finish", "mask-proposal"])
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--stem")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--crop")
    args = parser.parse_args()
    if args.mode in ("contact", "reference", "stack", "siril-inputs") and args.source is None:
        parser.error("此操作需要 --source 指定只读 RAW 素材目录")
    if args.mode in ("reference", "stack", "siril-inputs", "siril-finish") and not args.stem:
        parser.error("此操作需要 --stem 指定参考帧主文件名")
    if args.mode in ("stack", "siril-inputs", "siril-finish") and args.start is None:
        parser.error("此操作需要 --start")
    if args.mode in ("stack", "siril-inputs") and args.stop is None:
        parser.error("此操作需要 --stop")
    if args.mode == "siril-finish" and not args.crop:
        parser.error("此操作需要 --crop x,y,width,height")
    if args.mode == "contact":
        contact(args.source, args.output, args.step)
    elif args.mode == "reference":
        reference(args.source, args.output, args.stem, not args.full)
    elif args.mode == "stack":
        stack(args.source, args.output, args.start, args.stop, args.stem, not args.full)
    elif args.mode == "siril-inputs":
        siril_inputs(args.source, args.output, args.start, args.stop, args.stem)
    elif args.mode == "siril-finish":
        siril_finish(args.output, int(args.stem.removeprefix("DSC"))-args.start+1,
                     tuple(int(value) for value in args.crop.split(",")))
    elif args.mode == "mask-proposal":
        mask_proposal(args.output)


if __name__ == "__main__":
    main()
