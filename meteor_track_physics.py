"""Small, shared measurements for a proposed optical track.

The arrays used here are corridor crops. No detector allocates a frame-sized
feature tensor, and missing colour or temporal calibration stays explicit.
"""
from __future__ import annotations

from itertools import combinations

import cv2
import numpy as np


_SPATIAL_BINS = 48
_TIME_BINS = 16
_LUMA = np.array((.299, .587, .114), dtype=np.float32)
_OFFSETS = np.arange(-10, 11, dtype=np.float32)
_CENTER = 10


def _sample(image, x, y):
    left, top = max(0, int(x.min()) - 2), max(0, int(y.min()) - 2)
    right, bottom = min(image.shape[1], int(x.max()) + 3), min(image.shape[0], int(y.max()) + 3)
    return cv2.remap(image[top:bottom, left:right].astype(np.float32), x - left, y - top,
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _corridor_maps(segment, width, height):
    points = np.asarray(segment, dtype=np.float32).reshape(2, 2) * (width - 1, height - 1)
    vector = points[1] - points[0]
    length = float(np.linalg.norm(vector))
    if length < 4:
        return None
    axis = vector / length
    normal = np.array((-axis[1], axis[0]), dtype=np.float32)
    centers = np.linspace(*points, _SPATIAL_BINS, dtype=np.float32)
    grids = centers[None] + _OFFSETS[:, None, None] * normal
    inside = ((grids[..., 0] >= 0) & (grids[..., 0] <= width - 1) &
              (grids[..., 1] >= 0) & (grids[..., 1] <= height - 1))
    return points, axis, length, grids[..., 0].copy(), grids[..., 1].copy(), inside


def _luminance(values):
    return values if values.ndim == 2 else values @ _LUMA


def fit_point_psf(patch, *, velocity=None):
    """Fit a 2-D brightness-weighted PSF at one head or star.

    The independently observed displacement defines the transverse projection.
    Round heads have no reliable oriented shape and do not get an angle veto.
    """
    residual = np.asarray(patch, dtype=np.float32)
    if min(residual.shape) < 5:
        return None
    border = np.concatenate((residual[0], residual[-1], residual[1:-1, 0], residual[1:-1, -1]))
    residual = residual - np.median(border)
    peak = float(residual.max())
    if peak < 3.0:
        return None
    weights = np.maximum(residual - .10 * peak, 0.)
    y, x = np.indices(weights.shape, dtype=np.float32)
    coordinates = np.column_stack((x.ravel(), y.ravel()))
    weight = weights.ravel()
    origin = np.average(coordinates, axis=0, weights=weight)
    offsets = coordinates - origin
    covariance = (offsets * weight[:, None]).T @ offsets / weight.sum()
    values, axes = np.linalg.eigh(covariance)
    major = float(values[-1])
    minor = float(values[0])
    fwhm = 2.355 * np.sqrt(max(0.0, minor))
    result = {"psf_fwhm_px": round(float(fwhm), 3), "psf_elongation": round(
        float(np.sqrt((major + .12) / (minor + .12))), 3)}
    if velocity is not None:
        direction = np.asarray(velocity, dtype=np.float32)
        norm = float(np.linalg.norm(direction))
        if norm > .1:
            direction /= norm
            normal = np.array([-direction[1], direction[0]])
            result["psf_cross_fwhm_px"] = round(float(2.355 * np.sqrt(max(0., normal @ covariance @ normal))), 3)
            if result["psf_elongation"] >= 1.35:
                result["psf_axis_match"] = round(abs(float(direction @ axes[:, -1])), 3)
    return result


def _star_fwhm(background):
    """Robust transverse reference from compact local stellar point sources."""
    gray = cv2.cvtColor(background, cv2.COLOR_RGB2GRAY) if background.ndim == 3 else background
    if min(gray.shape) < 13:
        return None
    gray = gray.astype(np.float32, copy=False)
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 2.0)
    threshold = max(3., float(np.percentile(residual, 98)))
    y, x = np.nonzero((residual >= threshold) & (residual == cv2.dilate(residual, None)))
    order = np.argsort(residual[y, x])[-28:][::-1]
    widths = []
    for i in order:
        row, col = y[i], x[i]
        if min(row, col, gray.shape[0] - 1 - row, gray.shape[1] - 1 - col) < 4:
            continue
        fit = fit_point_psf(gray[row - 4:row + 5, col - 4:col + 5])
        if fit and fit["psf_elongation"] <= 1.48 and .7 <= fit["psf_fwhm_px"] <= 5.:
            widths.append(fit["psf_fwhm_px"])
    return round(float(np.median(widths)), 3) if len(widths) >= 3 else None


def _resized_time(matrix):
    if matrix.shape[0] == _TIME_BINS:
        return matrix
    # Area averaging would erase narrow flight onsets after downsampling.
    return cv2.resize(matrix, (matrix.shape[1], _TIME_BINS), interpolation=cv2.INTER_LINEAR)


def _feature_vector(channels):
    """Compact multiscale features of standardized t-by-s channels."""
    out = []
    for channel in channels:
        scaled = _resized_time(channel)
        out.extend(cv2.resize(scaled, (8, 4), interpolation=cv2.INTER_AREA).ravel())
        flattened = np.sort(scaled, axis=None)
        by_time = np.sort(scaled.max(axis=1))
        by_distance = np.sort(scaled.max(axis=0))
        out.extend(flattened[[77, 384, 652, 744]])
        out.extend(by_time[[4, 8, 11, 14]])
        out.extend(by_distance[[12, 24, 35, 42]])
    return [round(float(v), 4) for v in out]


CORRIDOR_FEATURES = 5 * (32 + 12)


def measure_track(frames, line, reference, *, current_index=None, ground=None, rgb=False,
                  star_width=None, estimate_stars=True):
    """Measure a bounded t×s corridor and the PSF of the proposed line.

    Frames and reference share geometry. Values are RGB for photo input and
    BGR for OpenCV video input. A grayscale sequence still measures shape.
    """
    height, width = reference.shape[:2]
    maps = _corridor_maps(line, width, height)
    if maps is None or not frames:
        return None
    points, axis, length, x, y, inside = maps
    sampled_reference = _sample(reference, x, y)
    raw = [_sample(frame, x, y) if frame is not None else sampled_reference for frame in frames]
    if not rgb and sampled_reference.ndim == 3:
        raw = [sample[..., ::-1] for sample in raw]
        sampled_reference = sampled_reference[..., ::-1]
    delta = [sample - sampled_reference for sample in raw]
    current_index = len(frames) // 2 if current_index is None else current_index
    luma = np.asarray([_luminance(sample) for sample in delta])
    current = luma[current_index]
    valid = np.flatnonzero(np.all(inside[3:-3], axis=0))
    if valid.size < 8:
        valid = np.flatnonzero(inside[_CENTER])
    if valid.size < 8:
        return None
    cross_at = np.argmax(current[7:14, valid], axis=0) + 7
    ridge = current[cross_at, valid]
    left = np.median(current[1:5, valid], axis=0)
    right = np.median(current[-5:-1, valid], axis=0)
    ridge_excess = ridge - np.maximum(left, right)
    noise = float(np.median(np.abs(np.r_[left - np.median(left), right - np.median(right)])))
    bright = ridge >= max(1.5, float(np.percentile(ridge, 60)) * .52, noise * 2.3)
    strength = max(1.5, float(np.median(ridge[bright])) if bright.any() else 0.)
    support = float(np.mean(ridge_excess >= max(1.25, strength * .27, noise * 1.9)))
    use_column = valid[bright]
    centers = cross_at[bright]
    result = {"ridge_support": round(support, 3), "peak_delta": round(strength, 3),
              "length_px": round(length, 2)}
    if use_column.size >= 6:
        shifts = np.arange(-5, 6)[:, None]
        profile = np.median(current[centers[None] + shifts, use_column], axis=1)
        half = (profile[5] + min(np.median(profile[[0, 1, 9, 10]]), .5 * profile[5])) * .5
        consecutive = np.cumprod(profile[5::-1] >= half).sum() + np.cumprod(profile[5:] >= half).sum() - 1
        result["psf_fwhm_px"] = float(max(1, consecutive))
        # Independent per-column barycenters expose tracks that follow a
        # ridge at an angle. The line proposal itself is not the fitted PSF.
        axis_centers = (use_column.astype(np.float32) / (_SPATIAL_BINS - 1)) * length
        slope = np.polyfit(axis_centers, centers.astype(np.float32), 1)[0]
        result["psf_axis_match"] = round(float(1. / np.sqrt(1. + slope**2)), 3)
        flank = np.maximum(left[bright], right[bright])
        result["wing_ratio"] = round(float(np.median(np.maximum(flank, 0.))) / strength, 3)
        opposite = (np.minimum(left[bright], right[bright]) < -max(1.5, strength * .40))
        result["opposite_lobe"] = round(float(np.mean(opposite)), 3)
        bg = _luminance(sampled_reference)
        bg_grad = bg[15:18, use_column].mean(axis=0) - bg[3:6, use_column].mean(axis=0)
        result["fixed_edge"] = round(float(max(np.mean(bg_grad >= max(2., strength * .37)),
                                                np.mean(bg_grad <= -max(2., strength * .37)))), 3)
        gradient = np.abs(bg[5:16, use_column] - bg[4:15, use_column])
        positions = 4.5 + np.argmax(gradient, axis=0)
        aligned = ((np.abs(positions - centers) <= 2.5) &
                   (gradient.max(axis=0) >= max(1.2, strength * .13)))
        result["fixed_edge_alignment"] = round(float(np.mean(aligned)), 3)
        ridge_peak = np.maximum(current[centers, use_column], 1.5)
        side = np.maximum(current[np.minimum(centers + 3, 20), use_column],
                          current[np.maximum(centers - 3, 0), use_column])
        result["near_wing_ratio"] = round(float(np.median(np.maximum(side, 0.) / ridge_peak)), 3)

    if star_width is None and estimate_stars and result.get("psf_fwhm_px", 0) >= 4:
        center_x, center_y = points.mean(axis=0).astype(int)
        box = np.s_[max(0, center_y-60):min(height, center_y+61),
                    max(0, center_x-60):min(width, center_x+61)]
        patch = reference[box]
        star_width = _star_fwhm(patch if rgb or patch.ndim == 2 else patch[..., ::-1])
    if star_width is not None:
        result["stellar_fwhm_px"] = float(star_width)
    if ground is not None:
        gh, gw = ground.shape[:2]
        gx = x[[_CENTER]] * (gw - 1) / max(1, width - 1)
        gy = y[[_CENTER]] * (gh - 1) / max(1, height - 1)
        ground_along = _sample(ground, gx, gy)[0, valid]
        result["ground_probability"] = round(float(np.mean(ground_along)), 3)
        result["ground_min"] = round(float(np.percentile(ground_along, 10)), 3)
        if use_column.size >= 6:
            result["ground_core"] = round(float(np.mean(_sample(ground, gx, gy)[0, use_column])), 3)

    # Robust medians across the two background wings; clip in contrast
    # units, with an absolute noise floor so blank chroma stays neutral.
    flank = np.median(np.concatenate((luma[:, 1:5], luma[:, -5:-1]), axis=1), axis=1)
    core = np.max(luma[:, 7:14], axis=1)
    scale = max(2.5, float(np.percentile(np.abs(core - flank), 93)))
    signal = np.clip((core - flank) / scale, -2., 3.)
    wing = np.clip(flank / scale, -2., 3.)
    color = np.zeros((*signal.shape, 3), dtype=np.float32)
    if sampled_reference.ndim == 3:
        for i, values in enumerate(delta):
            winner = np.argmax(luma[i, 7:14], axis=0) + 7
            rgb_core = values[winner, np.arange(_SPATIAL_BINS)]
            rgb_wing = np.median(np.r_[values[1:5], values[-5:-1]], axis=0)
            rgb_signal = np.maximum(rgb_core - rgb_wing, 0.)
            total = rgb_signal.sum(axis=-1, keepdims=True)
            color[i] = (rgb_signal - total / 3.) / np.maximum(total, 6.)
        chroma = color[current_index, valid]
        active = signal[current_index, valid] > .30
        if np.count_nonzero(active) >= 5:
            rgb = chroma[active]
            red, green, blue = rgb.T
            result["sodium_like"] = round(float(np.mean((red > .09) & (red > green) & (blue < -.20))), 3)
            result["green_excess"] = round(float(np.percentile(green, 80)), 3)
            result["orange_white_support"] = round(float(np.mean((red > -.08) & (blue > -.15))), 3)
        weights = np.maximum(signal - .3, 0.)
        tint = np.sum((color[..., 0] - color[..., 1]) * weights, axis=1) / np.maximum(weights.sum(axis=1), 1.)
        signs = np.sign(tint[np.abs(tint) >= .19])
        result["red_green_switches"] = int(np.count_nonzero(signs[:-1] * signs[1:] < 0))
    result["vector"] = _feature_vector([signal, wing, *color.transpose(2, 0, 1)])
    return result


def physical_penalty(evidence, *, mode):
    """Return a bounded loss of confidence from corroborating evidence."""
    if not evidence:
        return 0.
    ground = evidence.get("ground_probability") or 0.
    fully_ground = evidence.get("ground_min") or 0.
    core_ground = evidence.get("ground_core")
    core_ground = ground if core_ground is None else core_ground
    width = evidence.get("psf_cross_fwhm_px", evidence.get("psf_fwhm_px", 0.))
    stars = evidence.get("stellar_fwhm_px", 0.)
    broad = width >= max(4.5, 1.85 * stars) if stars else width >= 6.0
    width_or_axis = broad or evidence.get("psf_axis_match", 1.) < .78
    wings = evidence.get("wing_ratio", 0.)
    close_wings = evidence.get("near_wing_ratio", wings)
    lobe = evidence.get("opposite_lobe", 0.)
    edge = evidence.get("fixed_edge", 0.)
    repeat_color = evidence.get("red_green_switches", 0) >= 2
    sodium = evidence.get("sodium_like", 0.) >= .58
    if repeat_color and (broad or evidence.get("ridge_support", 1.) < .36 or fully_ground > .65):
        return .76
    if (fully_ground >= .72 and core_ground >= .78 and ground >= .82
            and (width_or_axis or edge >= .65 or wings >= .28 or lobe >= .40 or sodium)):
        return .91
    aligned_edge = evidence.get("fixed_edge_alignment", 0.)
    if mode == "timelapse" and (
            (edge >= .66 and (aligned_edge >= .40 or close_wings >= .40))
            or (edge >= .84 and (ground >= .28 or sodium or (aligned_edge >= .16 and wings >= .07)))
            or (edge >= .35 and aligned_edge >= .52 and close_wings >= .10)
            or (edge >= .35 and (wings >= .23 or (core_ground >= .24 and close_wings >= .38)))
            or (edge >= .32 and core_ground >= .18 and aligned_edge >= .42 and close_wings >= .56)
            or (edge >= .62 and aligned_edge >= .30 and lobe >= .55)
            or (fully_ground >= .82 and core_ground >= .85 and edge >= .48 and aligned_edge >= .75)
            or (width_or_axis and close_wings >= .72 and (core_ground >= .45 or edge >= .22))):
        return .92
    if (edge >= .70 and lobe >= .47 and
            (wings >= .18 or width_or_axis or core_ground >= .5)):
        return .68
    if width_or_axis and (wings >= .26 or sodium):
        return .47
    if repeat_color or (sodium and wings >= .2):
        return .22
    return 0.


def apparent_track(line, width, height, seconds, focal_pixels=None):
    """Project geometrically calibrated tracks, or use a common camera-scale proxy."""
    if seconds <= 0. or min(width, height) <= 0.:
        return None
    try:
        endpoints = np.asarray(line, dtype=np.float64).reshape(2, 2)
    except (ValueError, TypeError):
        return None
    if not np.isfinite(endpoints).all() or np.linalg.norm(endpoints[0] - endpoints[1]) <= 1e-6:
        return None
    length = focal_pixels if focal_pixels and focal_pixels > 0 else width
    points = (endpoints - .5) * (width / length, height / length)
    rays = np.column_stack((points, np.ones(2)))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    angle = float(np.arctan2(np.linalg.norm(np.cross(rays[0], rays[1])), rays[0] @ rays[1]))
    return {"line": points.ravel(), "speed": angle / seconds}


def radiant_bonuses(tracks, *, min_seeds=5):
    """Robust image-space intersection, with camera-angle speed validation.

    Input lines and speeds must be in a common tangent-plane projection and
    time basis. Only lower-confidence tracks receive a bonus.
    """
    tracks = list(tracks)
    if len(tracks) < min_seeds:
        return {}
    seeds = sorted((row for row in tracks if row.get("seed") and row.get("speed", 0.) > 0.),
                   key=lambda row: row["speed"])[:48]
    if len(seeds) < min_seeds:
        return {}
    segments = np.asarray([row["line"] for row in seeds]).reshape(-1, 2, 2)
    axes = segments[:, 1] - segments[:, 0]
    axes /= np.maximum(np.linalg.norm(axes, axis=1, keepdims=True), 1e-6)
    normals = axes[:, ::-1].copy()
    normals[:, 0] *= -1.
    offsets = (normals * segments[:, 0]).sum(axis=1)
    centers = segments.mean(axis=1)
    speeds = np.asarray([row["speed"] for row in seeds])
    def support(point):
        positions = centers - point
        distance = np.linalg.norm(positions, axis=1)
        error = np.abs(normals @ point - offsets) / np.maximum(.02, distance)
        # Shower angular speed scales with sine of radiant separation.
        ratios = speeds / np.maximum(.10, distance / np.sqrt(1. + distance**2))
        aligned = (error < .15) & (distance > .04)
        if np.count_nonzero(aligned) < min_seeds:
            return aligned & False, 0.
        typical = float(np.median(ratios[aligned]))
        return aligned & (ratios >= .50 * typical) & (ratios <= 1.85 * typical), typical

    best_count, best_point, best_typical = 0, None, 0.
    for a, b in combinations(range(len(seeds)), 2):
        matrix = normals[[a, b]]
        if abs(float(np.linalg.det(matrix))) < .19:
            continue
        point = np.linalg.solve(matrix, offsets[[a, b]])
        if np.linalg.norm(point) > 4.:
            continue
        matching, typical = support(point)
        count = int(np.count_nonzero(matching))
        if count > best_count:
            best_count, best_point, best_typical = count, point, typical
    if best_count < min_seeds or best_count < .6 * len(seeds):
        return {}
    bonuses = {}
    for row in tracks:
        if row.get("seed") or not row.get("speed", 0.) > 0.:
            continue
        ends = np.asarray(row["line"]).reshape(2, 2)
        movement = ends[1] - ends[0]
        relative = ends.mean(axis=0) - best_point
        distance = float(np.linalg.norm(relative))
        if distance <= .04:
            continue
        direction = float(movement @ relative) / max(1e-8, np.linalg.norm(movement) * distance)
        if not row.get("directed"):
            direction = abs(direction)
        expected = best_typical * max(.10, distance / np.sqrt(1. + distance**2))
        if direction >= .985 and .58 <= row["speed"] / expected <= 1.62:
            bonuses[row["id"]] = min(.18, (direction - .98) * 8.)
    return bonuses
