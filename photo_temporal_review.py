"""Independent, advisory photo review from three real consecutive exposures."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import math
import os
from pathlib import Path
import re

import cv2
import numpy as np


ANALYSIS_EDGE = 3000
CACHE_REVISION = b"temporal-gray-reviewed-v2"


@dataclass(frozen=True)
class Exposure:
    captured: datetime | None
    camera: tuple
    optics: tuple


@dataclass(frozen=True)
class Frame:
    path: Path
    gray: np.ndarray
    width: int
    height: int


@dataclass(frozen=True)
class Sequence:
    previous: Path | None
    following: Path | None
    reason: str = ""


def exposure(path: Path) -> Exposure:
    """Read the camera identity and capture metadata without decoding pixels."""
    from PIL import Image
    try:
        with Image.open(path) as image:
            base = image.getexif()
            child = base.get_ifd(34665)
            captured = child.get(36867) or base.get(36867) or base.get(306)
            captured = datetime.strptime(str(captured), "%Y:%m:%d %H:%M:%S")
            make, model = (str(base.get(key, "")) for key in (271, 272))
            serial = str(child.get(42033) or child.get(42034) or "")
            optics = []
            for tag in (33434, 33437, 34855, 37386):
                value = child.get(tag, base.get(tag))
                optics.append(round(float(value), 5) if value is not None else None)
            return Exposure(captured, (make, model, serial), tuple(optics))
    except (OSError, ValueError, TypeError, ZeroDivisionError):
        # CR3 and some damaged headers do not work with Pillow. Continue with
        # a conservative numeric neighborhood and independently verify pixels.
        from meteor_screening_core import capture_sort_key
        value, _ = capture_sort_key(path)
        try:
            captured = datetime.strptime(value, "%Y:%m:%d %H:%M:%S")
        except ValueError:
            captured = None
        return Exposure(captured, (), ())


def _number(path: Path) -> tuple[str, int, int] | None:
    match = re.fullmatch(r"(.*?)(\d+)", path.stem)
    if match is None:
        return None
    prefix, digits = match.groups()
    return prefix.casefold(), int(digits), len(digits)


def _sequential(before: Path, after: Path) -> bool:
    left, right = _number(before), _number(after)
    if left is None or right is None or left[0] != right[0] or left[2] != right[2]:
        return False
    return right[1] == left[1] + 1 or (
        left[1] == 10 ** left[2] - 1 and right[1] in (0, 1))


def sequence_neighbors(canonical: list[Path], *, metadata=exposure, stopped=None) -> dict[Path, Sequence]:
    groups = defaultdict(list)
    for path in canonical:
        number = _number(path)
        if number:
            groups[(path.parent, path.suffix.casefold(), number[0], number[2])].append(path)
    output = {path: Sequence(None, None, "缺少可验证的前后连拍") for path in canonical}
    for group in groups.values():
        if stopped is not None and stopped():
            break
        if len(group) < 3:
            continue
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(3, len(group)), thread_name_prefix="temporal-exif") as pool:
            records = list(pool.map(metadata, group))
        signatures = dict(zip(group, records))
        if all(value.captured is not None for value in records):
            group.sort(key=lambda path: (signatures[path].captured, _number(path)[1]))
        else:
            group.sort(key=lambda path: _number(path)[1])
            # Use filename wrap only if explicit camera chronology can verify it.
        gaps = []
        for a, b in zip(group[:-1], group[1:]):
            left, right = signatures[a].captured, signatures[b].captured
            if _sequential(a, b) and left is not None and right is not None:
                jump = (right - left).total_seconds()
                if jump > 0:
                    gaps.append(jump)
        cadence = float(np.median(gaps)) if gaps else None
        allowance = max(2.5, 1.75 * cadence) if cadence else 30.

        def valid(left, right):
            if not _sequential(left, right):
                return False
            a, b = signatures[left], signatures[right]
            overlap = _number(right)[1] < _number(left)[1]
            if overlap and (a.captured is None or b.captured is None):
                return False
            if (a.camera and b.camera and a.camera != b.camera) or (
                a.optics and b.optics and a.optics != b.optics
            ):
                return False
            if a.captured is not None and b.captured is not None:
                interval = (b.captured - a.captured).total_seconds()
                if not 0. <= interval <= allowance:
                    return False
            # Unknown capture metadata must still pass actual optical alignment.
            return True

        for a, b, c in zip(group[:-2], group[1:-1], group[2:]):
            if valid(a, b) and valid(b, c):
                output[b] = Sequence(a, c)
    return output


class FrameCache:
    """Keep a rolling three-frame set and an explicit optional on-disk cache."""

    def __init__(self, directory: Path | None = None, *, native: bool = False):
        self.directory = directory
        self.native = native
        self.recent = OrderedDict()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def cached_path(self,path:Path) -> Path | None:
        if self.directory is None:
            return None
        stat = path.stat()
        stamp = sha256(CACHE_REVISION + os.fsencode(path) +
                       str((stat.st_size, stat.st_mtime_ns, ANALYSIS_EDGE, self.native)).encode()).hexdigest()
        return self.directory/f"{stamp}.npz"

    def get(self, path: Path) -> Frame:
        if path in self.recent:
            self.recent.move_to_end(path)
            return self.recent[path]
        cache = self.cached_path(path)
        frame = None
        if cache is not None and cache.is_file():
            try:
                with np.load(cache, allow_pickle=False) as data:
                    gray = data["gray"]
                    height, width = data["source_size"]
                if gray.ndim == 2 and gray.dtype == np.uint8 and min(gray.shape) > 1:
                    frame = Frame(path, gray, int(width), int(height))
            except (OSError, ValueError, KeyError):
                pass
        if frame is None:
            from meteor_raw_io import image_info, RAW_SUFFIXES
            from meteor_screening_core import read_screening_image, screening_fast_preview

            if path.suffix.casefold() in RAW_SUFFIXES:
                width, height, _, _ = image_info(path)
                if self.native:
                    rgb = read_screening_image(path, max_dimension=None)
                else:
                    rgb = screening_fast_preview(path, max_dimension=ANALYSIS_EDGE, retain_raw_preview=False)
                    # Only a near-analysis-size embedded view is useful. A
                    # 1200px embedded preview is never upscaled for detection.
                    if max(rgb.shape[:2]) < .92 * min(max(width,height),ANALYSIS_EDGE):
                        rgb = read_screening_image(path, max_dimension=ANALYSIS_EDGE)
            else:
                rgb = read_screening_image(path, max_dimension=None)
                height, width = rgb.shape[:2]
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            del rgb
            edge = max(gray.shape) if self.native else ANALYSIS_EDGE
            scale = min(1., edge / max(gray.shape))
            if scale < 1.:
                h, w = gray.shape
                gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            frame = Frame(path, np.ascontiguousarray(gray), int(width), int(height))
            if cache is not None:
                from tempfile import NamedTemporaryFile

                with NamedTemporaryFile(dir=self.directory, suffix=".npz", delete=False) as handle:
                    temporary = Path(handle.name)
                    np.savez(handle, gray=frame.gray, source_size=(frame.height, frame.width))
                try:
                    os.replace(temporary, cache)
                finally:
                    temporary.unlink(missing_ok=True)
        self.recent[path] = frame
        while len(self.recent) > 3:
            self.recent.popitem(last=False)
        return frame


def _detail(gray: np.ndarray) -> np.ndarray:
    values = gray.astype(np.float32)
    return values - cv2.GaussianBlur(values, (0, 0), 3.0)


def _phase_pair(before, center):
    """Recover a translation and verify independent optical structure."""
    if before.shape != center.shape:
        return None, 0.
    h, w = center.shape
    strength = min(1., 1120. / max(w, h))
    size = (round(w * strength), round(h * strength))
    a, b = (cv2.resize(image, size, interpolation=cv2.INTER_AREA) for image in (before, center))
    a, b = _detail(a), _detail(b)
    window = cv2.createHanningWindow(size, cv2.CV_32F)
    displacement, response = cv2.phaseCorrelate(a.copy(), b.copy(), window)
    dx, dy = (float(value / strength) for value in displacement)
    if not math.isfinite(response) or response < .10 or math.hypot(dx, dy) > .025 * max(h, w):
        return None, 0.
    solution = np.array(((1., 0., dx), (0., 1., dy)), dtype=np.float32)
    aligned = cv2.warpAffine(a, np.asarray(((1., 0., displacement[0]), (0., 1., displacement[1])),
                                          dtype=np.float32), size, flags=cv2.INTER_LINEAR)
    crop = (slice(12, -12, 3), slice(12, -12, 3))
    v, u = aligned[crop].ravel(), b[crop].ravel()
    norms = float(np.linalg.norm(v) * np.linalg.norm(u))
    similarity = float(v @ u) / norms if norms > 1e-5 else 0.
    return (solution, min(1., max(0., similarity))) if similarity >= .22 else (None, 0.)


def _warp(image, transform, shape):
    height, width = shape
    return cv2.warpAffine(image, transform, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT101)


def _residuals(before, current, after):
    """Suppress persistent ridges using exposure-balanced local differences."""
    orig = current.astype(np.float32)
    background = float(np.median(current[::16, ::16]))
    neighbors = []
    for frame in (before, after):
        other = float(np.median(frame[::16, ::16]))
        gain = float(np.clip((background + 5.) / (other + 5.), .80, 1.25))
        neighbors.append(frame.astype(np.float32) * gain)
    previous, following = neighbors
    unique = orig - np.maximum(previous, following)
    return (
        unique - cv2.GaussianBlur(unique, (0, 0), 3.0),
        previous - np.maximum(orig, following),
        following - np.maximum(orig, previous),
    )


def _line_map(matrix, start, end, offsets):
    a, b = np.asarray(start, np.float32), np.asarray(end, np.float32)
    displacement = b-a
    length = float(np.linalg.norm(displacement))
    if length < 3:
        return None
    normal = np.array((-displacement[1], displacement[0])) / length
    points = np.linspace(a, b, int(np.clip(length, 16, 200)), dtype=np.float32)
    coords = points[:, None, :] + np.asarray(offsets, np.float32)[None, :, None] * normal
    return cv2.remap(matrix, coords[:, :, 0], coords[:, :, 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def ridge_signal(matrix, start, end):
    sample = _line_map(matrix, start, end, np.arange(-12, 13, dtype=np.float32))
    if sample is None:
        return {"snr": 0., "coverage": 0., "width": 0., "positive_fraction": 0., "coherence": 0.}
    left, right = np.median(sample[:, :8], axis=1), np.median(sample[:, -8:], axis=1)
    outer = np.concatenate((sample[:, :8]-left[:, None], sample[:, -8:]-right[:, None]), axis=1)
    noise = max(.42, 1.4826 * float(np.median(np.abs(outer))))
    core = np.median(sample[:, 10:15], axis=0)
    peak_column = 10 + int(np.argmax(core))
    lane = sample[:, peak_column] - np.maximum(left, right)
    snr = float(np.median(lane)) / noise
    supported = lane >= max(.7, noise * 1.15)
    bands = np.array_split(supported, 6)
    coherence = np.mean([np.mean(band) >= .32 for band in bands])
    profile = np.median(sample - (left+right)[:, None] / 2., axis=0)
    threshold = .5 * max(float(profile[peak_column]), .2)
    lo = hi = peak_column
    while lo and profile[lo-1] > threshold:
        lo -= 1
    while hi < len(profile)-1 and profile[hi+1] > threshold:
        hi += 1
    return {"snr": round(snr, 4), "coverage": round(float(np.mean(supported)), 4),
            "width": float(hi-lo+1), "positive_fraction": round(float(np.mean(lane > .5)), 4),
            "coherence": round(float(coherence), 4)}


def _line_similarity(a, b, c, d):
    a,b,c,d = np.asarray((a,b,c,d), np.float32)
    u, v = b-a, d-c
    length, other = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if min(length, other) < 3.:
        return False
    unit = u / length
    if abs(float(unit @ (v / other))) < .96:
        return False
    normal = np.asarray((-unit[1], unit[0]))
    if abs(float(((c+d)/2.-a) @ normal)) > max(4., min(9., .09 * min(length,other))):
        return False
    low, high = sorted(((c-a) @ unit, (d-a) @ unit))
    return min(length, high) - max(0., low) >= .42 * min(length, other)


def _oriented_response(normalized):
    signal = np.clip(normalized, -3., 4.).astype(np.float32)
    best = np.zeros_like(signal)
    for angle in np.arange(0., np.pi, np.pi/16):
        offset = np.asarray((math.cos(angle), math.sin(angle))) * 6.
        kernel = np.zeros((17, 17), np.uint8)
        cv2.line(kernel, tuple(np.rint(8-offset).astype(int)), tuple(np.rint(8+offset).astype(int)),
                 255, 1, cv2.LINE_AA)
        weights = kernel.astype(np.float32) / float(kernel.sum())
        cv2.max(best, cv2.filter2D(signal, -1, weights), best)
    return best


def _evenly_sample_proposals(guide, lines, lengths, candidates):
    """Hold a few strongest lines per source neighborhood before detailed checks."""
    if not len(candidates):
        return []
    selected = lines[candidates]
    starts, ends = selected[:, :2], selected[:, 2:]
    unit = (ends-starts) / lengths[candidates, None]
    normal = np.stack((-unit[:,1],unit[:,0]), axis=1)
    points = starts[:,None,:] + (ends-starts)[:,None,:] * np.linspace(.1,.9,13,dtype=np.float32)[None,:,None]
    def sample(offset):
        xy = points + normal[:,None,:]*offset
        return np.concatenate([
            cv2.remap(guide, coords[:,:,0].astype(np.float32), coords[:,:,1].astype(np.float32),
                      cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)
            for coords in np.array_split(xy, max(1, math.ceil(len(xy)/8000)))
        ])
    spine = np.maximum.reduce([sample(-1.5), sample(0.), sample(1.5)])
    side = np.maximum(sample(-4.5), sample(4.5))
    ridge = spine-side
    rank = (np.maximum(0., np.median(ridge,axis=1)) * np.mean(ridge>.6,axis=1)
            * np.sqrt(lengths[candidates]))
    order = np.argsort(rank)[::-1]
    local = defaultdict(int)
    result = []
    for i in order:
        if rank[i] <= 0:
            break
        cell = tuple(np.floor((starts[i]+ends[i])/480).astype(int))
        if local[cell] >= 5:
            continue
        result.append(candidates[i])
        local[cell] += 1
        if len(result) >= 185:
            break
    return result


def independent_ridges(delta):
    """Discover narrow residual line segments independent of image-model boxes."""
    from meteor_composer_core import normalize_lsd_lines, merge_collinear_candidates, _LSD_DETECT_LIMIT

    height, width = delta.shape
    size = (width, height)
    found = []
    for fraction in (1., .57):
        res = delta if fraction == 1. else cv2.resize(
            delta, (round(width*fraction), round(height*fraction)), interpolation=cv2.INTER_AREA)
        noise = max(.45, 1.48 * float(np.median(np.abs(res[::7, ::7]))))
        # Reduce star- and branch-rich regions without requiring any sky mask.
        texture = cv2.blur(np.abs(res), (29, 29))
        normalized = res / np.maximum(noise, texture * .95)
        if fraction == 1.:
            enhanced = np.clip((normalized - .55) * 55., 0, 255).astype(np.uint8)
        else:
            enhanced = np.clip((_oriented_response(normalized) - .45) * 120., 0, 255).astype(np.uint8)
        with _LSD_DETECT_LIMIT:
            raw = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(enhanced)[0]
        lines = normalize_lsd_lines(raw).reshape(-1, 4)
        if not len(lines):
            continue
        lines = lines / fraction
        lengths = np.linalg.norm(lines[:, 2:] - lines[:, :2], axis=1)
        keep = np.flatnonzero((lengths >= 12) & (lengths <= .50 * max(size)))
        top = _evenly_sample_proposals(delta,lines,lengths,keep)
        for index in top:
            x, y, ex, ey = lines[index]
            one, two = (round(float(x)), round(float(y))), (round(float(ex)), round(float(ey)))
            signal = ridge_signal(delta, one, two)
            if (signal["snr"] < .7 or signal["coverage"] < .32 or signal["coherence"] < .5
                    or signal["width"] > 8):
                continue
            strength = (signal["snr"] * signal["coherence"]
                        * math.sqrt(float(lengths[index])) * signal["coverage"])
            found.append((strength, float(lengths[index]), math.atan2(ey-y, ex-x),
                          ((x+ex)*.5, (y+ey)*.5), one, two))
    combined = merge_collinear_candidates(sorted(found, key=lambda item: item[0], reverse=True)[:70])
    output = []
    for strength, _length, _angle, _center, a, b in combined:
        signal = ridge_signal(delta, a, b)
        if (signal["coverage"] < .34 or signal["coherence"] < .5 or signal["snr"] < .73
                or signal["width"] > 8):
            continue
        if not any(_line_similarity(a, b, prior[0], prior[1]) for prior in output):
            output.append((a, b, signal, float(strength)))
    return sorted(output, key=lambda row: row[3], reverse=True)[:18]


def _motion_fit(start, end, neighbors, shape):
    """Look axially beyond this exposure's track in both true neighbors."""
    a,b = np.asarray((start,end), dtype=np.float32)
    d = b-a
    length = float(np.linalg.norm(d))
    if length < 8. or min(shape) < 32:
        return None
    unit = d / length
    normal = np.array((-unit[1], unit[0]), dtype=np.float32)
    # Rectify one long narrow strip once per neighbor, rather than repeatedly
    # rotating whole rectangles. A gap or border is explicit missing evidence.
    pad = int(min(.145 * max(shape), max(110., 3.2 * length)))
    width = int(min(600., max(10., length)))
    sample_step = length / width
    along = np.arange(-pad, width+pad+1, dtype=np.float32) * sample_step
    points = a[None, :] + along[:, None] * unit
    offsets = np.arange(-12, 13, dtype=np.float32)
    coords = points[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    inside = ((points[:, 0] >= 3) & (points[:, 0] <= shape[1]-4)
              & (points[:, 1] >= 3) & (points[:, 1] <= shape[0]-4)).astype(np.float32)
    measurements = []
    window = max(8, round(.65 * width))
    for neighbor in neighbors:
        tile = cv2.remap(neighbor, coords[:, :, 0], coords[:, :, 1], cv2.INTER_LINEAR)
        background = np.maximum(np.median(tile[:, :5],axis=1), np.median(tile[:, -5:],axis=1))
        robust = max(.6, 1.4826 * float(np.median(np.abs(tile[:,:5] - background[:,None]))))
        peaks = []
        for offset in (-5, -2, 0, 2, 5):
            sample = tile[:, 12+offset] - background
            support = (sample > max(1.15, 1.65 * robust)).astype(np.float32) * inside
            strength = np.clip(sample, 0., 6. * robust) * inside
            coverage = np.convolve(support, np.ones(window,dtype=np.float32)/window, "valid")
            power = np.convolve(strength, np.ones(window,dtype=np.float32)/window, "valid") / robust
            shift = (np.arange(len(power)) + window/2 - pad - width/2) * sample_step
            valid = (coverage >= .52) & (power >= 1.8) & (np.abs(shift) > max(9., .32*length))
            for sign in (-1., 1.):
                valid_sign = valid & (shift*sign > 0)
                if np.any(valid_sign):
                    index = int(np.argmax(np.where(valid_sign, power*coverage, -1)))
                    peaks.append((float(power[index]*coverage[index]), float(shift[index]), offset,
                                  float(coverage[index])))
        measurements.append(peaks)
    pairs = [(x,y) for x in measurements[0] for y in measurements[1]
             if x[1]*y[1] < 0 and abs(x[2]-y[2]) <= 5 and
             .43 <= abs(x[1]/y[1]) <= 2.3]
    if not pairs:
        return None
    previous, following = max(pairs,key=lambda pair: min(pair[0][0],pair[1][0]))
    return {"before_shift": round(previous[1], 2), "after_shift": round(following[1],2),
            "before_coverage": round(previous[3],3), "after_coverage": round(following[3],3),
            "strength": round(min(previous[0], following[0]),3)}


def original_candidates(raw, frame):
    if raw is None:
        return []
    height, width = frame.gray.shape
    dims = (raw.get("analysis_width"), raw.get("analysis_height"))
    if not all(isinstance(value, (int, float)) for value in dims) or min(dims) < 2:
        return []
    denominator = (dims[0]-1, dims[1]-1)
    rows = []
    for i, item in enumerate(raw.get("candidates", ())):
        try:
            points = np.asarray((item["start"], item["end"]), dtype=np.float64)
            if points.shape != (2, 2) or not np.isfinite(points).all():
                continue
            points /= denominator
            if np.any(points < -.01) or np.any(points > 1.01):
                continue
            points = points.clip(0., 1.)
            local = points * (width-1, height-1)
            score = float(item["score"])
            if not math.isfinite(score):
                continue
        except (ValueError, TypeError, KeyError):
            continue
        rows.append({"candidate_index": i, "source": "existing", "original_score": score,
                     "detection_score": item.get("detection_score"),
                     "original_temporal_status": item.get("temporal_status"),
                     "existing_decision": item.get("label"), "original_model_label": item.get("model_label"),
                     "track_normalized": points.tolist(), "analysis_xy": local.tolist()})
    return rows


def _new_row(frame, a, b, signal, strength):
    width, height = frame.gray.shape[1], frame.gray.shape[0]
    points = np.asarray((a,b), np.float64) / (width-1,height-1)
    return {"candidate_index": None, "source": "independent_residual", "original_score": None,
            "track_normalized": points.tolist(), "analysis_xy": [list(a),list(b)],
            "support": signal, "discovery_strength": strength}


def _persistent_signal(before, current, after, start, end, residual, quality):
    # Demand the same narrow optical mark in all three aligned exposures,
    # plus absence of a current-only excess. Missing evidence stays neutral.
    if (min(quality) < .30 or residual["snr"] > .74 or residual["coverage"] > .29):
        return None
    signals = [ridge_signal(image, start, end) for image in (before,current,after)]
    if not all(value["snr"] >= 1.55 and value["coverage"] >= .54 and 1 <= value["width"] <= 7
               for value in signals):
        return None
    snrs = [value["snr"] for value in signals]
    if max(snrs)/min(snrs) > 2.6:
        return None
    return {"before_snr": snrs[0], "current_snr": snrs[1], "after_snr": snrs[2]}


def _ranking(row, support, moving, persistent, model):
    # Original score is a stable reserved slot; uncertain model outputs give
    # neutral evidence and never discard an existing candidate.
    base = row.get("original_score")
    if base is None:
        base = (24. + 3.8 * min(7., support["snr"]) +
                14. * support["coverage"] + 7. * support["coherence"])
    if support and row["source"] == "existing" and support["snr"] >= 2.2 and support["coherence"] >= .66:
        base += 3.
    probability = model.get("meteor_probability", model.get("probability")) if model else None
    if probability is not None and math.isfinite(probability):
        base += 16. * (float(probability) - .5)
    if moving:
        base -= 32. if moving["strength"] >= 1.6 else 20.
    if persistent:
        base -= 24.
    return round(float(np.clip(base, 0., 100.)), 4)


def _existing_model_rank(primary, result, key):
    value = result.get(key) if result else None
    if primary is None or value is None or not math.isfinite(value):
        return primary
    return round(float(np.clip(primary + 16. * (value-.5), 0., 100.)), 4)


def review_center(frame: Frame, before: Frame | None, after: Frame | None, raw=None, model=None,
                  *, discover=True, missing_reason="", model_lock=None):
    rows = original_candidates(raw, frame)
    inventory = []
    used = None
    if before is not None and after is not None and before.gray.shape == frame.gray.shape == after.gray.shape:
        if model is None:
            first, rp = _phase_pair(before.gray, frame.gray)
            last, rn = _phase_pair(after.gray, frame.gray)
        else:
            from photo_temporal_model import estimate_temporal_alignment

            alignment = estimate_temporal_alignment(before.gray, frame.gray, after.gray)
            first, last = alignment.before_matrix, alignment.after_matrix
            rp, rn = alignment.before_response, alignment.after_response
        if first is not None and last is not None:
            registered_before = _warp(before.gray, first, frame.gray.shape)
            registered_after = _warp(after.gray, last, frame.gray.shape)
            used = (first,last, float(rp),float(rn))
            unique, first_delta, last_delta = _residuals(registered_before, frame.gray, registered_after)
            if discover:
                for a,b,signal,strength in independent_ridges(unique):
                    proposal = _new_row(frame,a,b,signal,strength)
                    original_matches = [row["candidate_index"] for row in rows
                                        if row["source"]=="existing" and _line_similarity(a,b,*row["analysis_xy"])]
                    inventory.append({"track_normalized":proposal["track_normalized"],
                                      "old_candidate_matches":original_matches,"strength":float(strength)})
                    if not original_matches and not any(_line_similarity(a,b,*row["analysis_xy"]) for row in rows
                                                         if row["source"]=="independent_residual"):
                        rows.append(proposal)
    for row in rows:
        a, b = row["analysis_xy"]
        primary = row.get("original_score")
        model_score = motion = persistent = support = None
        if used is not None:
            support = row.get("support") or ridge_signal(unique, a, b)
            if support["coverage"] >= .30 and support["positive_fraction"] >= .43 and min(used[2:]) >= .15:
                motion = _motion_fit(a,b,(first_delta,last_delta), frame.gray.shape)
            persistent = _persistent_signal(registered_before, frame.gray, registered_after,
                                            a,b,support, used[2:])
            if model is not None:
                if model_lock is None:
                    result = model.score(before.gray, frame.gray, after.gray, a,b,alignment=alignment)
                else:
                    from photo_temporal_model import prepare_temporal_track

                    prepared = prepare_temporal_track(before.gray,frame.gray,after.gray,a,b,alignment=alignment)
                    with model_lock:
                        result = model.score_prepared(prepared)
                if result is not None:
                    model_score = {key: value for key,value in result.items()
                                   if key in ("meteor_probability","probability","single_probability",
                                               "kind_probabilities","reason","usable","backend","alignment","evidence")}
            row["physics_rank"] = _ranking(row, support, motion, persistent, None)
            row["temporal_rank"] = _ranking(row, support, motion, persistent, model_score)
        else:
            row["physics_rank"] = row["temporal_rank"] = primary
        row["support"] = support
        row["continuous_motion"] = motion
        row["persistent_aligned_optics"] = persistent
        row["model_review"] = model_score
        row["single_probability"] = model_score.get("single_probability") if model_score else None
        row["meteor_probability"] = model_score.get("probability") if model_score else None
        row["single_rank"] = _existing_model_rank(primary, model_score, "single_probability")
        row["temporal_model_rank"] = _existing_model_rank(primary, model_score, "probability")
        normalized = np.asarray(row["track_normalized"])
        row["track_xy"] = (normalized * (frame.width-1,frame.height-1)).tolist()
        del row["analysis_xy"]
    rows.sort(key=lambda item: (-item["temporal_rank"], item["source"] != "existing"))
    return {"path": str(frame.path), "source_size": [frame.width,frame.height],
            "analysis_size": list(frame.gray.shape[::-1]),
            "before": str(before.path) if before else None, "after": str(after.path) if after else None,
            "alignment": ({"before_matrix":used[0].tolist(),"after_matrix":used[1].tolist(),
                           "before_quality":used[2],"after_quality":used[3]} if used else None),
            "status": "reviewed" if used else (missing_reason or "相邻画面不能可靠对齐"),
            "candidates": rows, "discovery_inventory": inventory}
