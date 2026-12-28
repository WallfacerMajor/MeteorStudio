"""Shared fixed-camera sky/ground evidence for photos and video."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from night_sky import resize_long_edge


@dataclass(frozen=True)
class GroundEvidence:
    sky: np.ndarray
    ground: np.ndarray
    light_variance: np.ndarray
    star_support: np.ndarray
    frames: int


def _luminance(rgb):
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _structure(gray):
    low = cv2.GaussianBlur(gray, (0, 0), 1.2)
    gradient = low - cv2.GaussianBlur(low, (0, 0), 4.)
    return np.clip(gradient, -12., 12.)


def fixed_camera(grays, sky=None):
    """Reject measured camera shifts, cuts or zooms before combining frames."""
    if len(grays) < 3:
        return False
    anchor = _structure(grays[len(grays) // 2])
    shape = anchor.shape[::-1]
    mask = np.ones(anchor.shape, np.float32)
    if sky is not None:
        scaled = cv2.resize(sky.astype(np.uint8), shape, interpolation=cv2.INTER_NEAREST)
        # The ground's persistent high-pass structure anchors the camera.
        # Use the full scene when the semantic result contains no landmarks.
        if np.mean(scaled == 0) >= .08:
            mask = (scaled == 0).astype(np.float32)
    anchor *= mask
    anchor_energy = float(np.sqrt(np.mean(anchor * anchor)))
    if min(anchor.shape) < 16:
        return False
    height, width = anchor.shape
    window = cv2.createHanningWindow(shape, cv2.CV_32F)
    for sample in (grays[0], grays[-1]):
        other = _structure(sample) * mask
        delta = anchor - other
        if float(np.sqrt(np.mean(delta * delta))) < max(.36, anchor_energy * .35):
            continue
        if anchor_energy < .4:
            # Blank/low-SNR fields provide no positive structure match.
            if float(np.mean(cv2.absdiff(grays[len(grays) // 2], sample))) > 6.:
                return False
            continue
        shift, response = cv2.phaseCorrelate(anchor.copy(), other, window)
        if response < .16 or abs(shift[0]) > max(1.3, width * .005) or abs(shift[1]) > max(1.3, height * .005):
            return False
    return True


def _stack_rgb(samples):
    cube = np.stack(samples).astype(np.float32)
    median = np.median(cube, axis=0)
    deviations = np.abs(cube - median)
    mad = np.median(deviations, axis=0)
    accepted = deviations <= np.maximum(3.0, 3.5 * 1.4826 * mad)
    averaged = np.sum(cube * accepted, axis=0) / np.maximum(accepted.sum(axis=0), 1)
    return np.rint(averaged).astype(np.uint8)


def _star_occurrences(grays):
    """Compact PSFs plus coherent inter-frame drift support astronomical sky."""
    occurrences = []
    for gray in grays:
        local = cv2.GaussianBlur(gray, (0, 0), 2.2)
        high = gray - local
        noise = cv2.GaussianBlur(np.abs(high), (0, 0), 3.0)
        points = (high >= cv2.dilate(high, np.ones((3, 3), np.uint8))) & (high > np.maximum(2.4, 3.5 * noise))
        # Long bright edges and clipped lamps are invalid star cues.
        points &= (gray < 247) & (cv2.boxFilter((high > 2).astype(np.float32), -1, (5, 5)) < .35)
        occurrences.append(np.ascontiguousarray(points, dtype=np.float32))
    first, last = occurrences[0], occurrences[-1]
    overlap = np.minimum(first, last)
    repeated = np.mean(occurrences, axis=0)
    drift = np.zeros_like(first)
    if min(first.sum(), last.sum()) >= 8:
        (dx, dy), reliability = cv2.phaseCorrelate(first, last)
        length = float(np.hypot(dx, dy))
        if reliability > .15 and .65 < length < max(3., min(first.shape) * .08):
            shift = np.float32(((1, 0, -dx), (0, 1, -dy)))
            shifted = cv2.warpAffine(last, shift, first.shape[::-1])
            drift = np.minimum(cv2.dilate(shifted, np.ones((3, 3), np.uint8)), first)
    apparent = np.maximum(0, repeated - .8 * overlap)
    density = cv2.GaussianBlur(apparent + 2.5 * drift, (0, 0), max(1.8, min(first.shape) * .021))
    return np.clip(density * 65, 0, 1)


def _light_heat(variance):
    # Relative luma standard deviation alone also responds to cloud bands and
    # exposure flicker. Map localized excess above the broad common signal.
    sigma = np.sqrt(np.maximum(variance, 0))
    sigma = cv2.GaussianBlur(sigma, (0, 0), 1.4)
    broad = cv2.GaussianBlur(sigma, (0, 0), max(3., min(sigma.shape) * .045))
    excess = np.maximum(0., sigma - .62 * broad - 1.5)
    return np.clip(np.log1p(excess) / np.log(16.), 0, 1).astype(np.float32)


def _continuous_edge_path(score):
    """Find the strongest continuous vertical intensity transition."""
    height, width = score.shape
    rows = np.arange(height)
    state = np.zeros(height, np.float32)
    previous = []
    for column in score.T:
        options = np.full((9, height), -1e5, np.float32)
        for i, step in enumerate(range(-4, 5)):
            start, end = max(0, step), min(height, height + step)
            options[i, start:end] = state[max(0, -step):min(height, height - step)] - .16 * abs(step) - .066 * step**2
        winner = np.argmax(options, axis=0)
        previous.append(winner - 4)
        state = options[winner, rows] + column
    row = int(np.argmax(state))
    path = np.empty(width, np.int32)
    for column in range(width - 1, -1, -1):
        path[column] = row
        row -= previous[column][row]
    return path


def _refine_static_skyline(stack, sky, texture, correlation, stars):
    """Locally relocate a weak night skyline only with measured persistent edges."""
    if np.median(stack[::5, ::5]) > 26 or np.mean(sky) < .62:
        return sky
    preview = resize_long_edge(stack, 320)
    gray = _luminance(preview)
    height, width = gray.shape
    if min(height, width) < 48:
        return sky
    guide = np.arcsinh(gray / 5)
    smooth = cv2.GaussianBlur(guide, (0, 0), 1.35)

    def difference(source, span):
        return np.pad(source[:-2 * span] - source[2 * span:], ((span, span), (0, 0)))

    near = difference(smooth, 2)
    far = difference(cv2.GaussianBlur(smooth, (0, 0), 1.2), 5)
    energy = cv2.medianBlur(np.minimum(near, .82 * far), 5)
    noise = np.maximum(.08, cv2.GaussianBlur(np.abs(guide - smooth), (0, 0), 3.2))
    score = np.clip(energy / noise, 0, 3.2)
    score[:5] = score[-5:] = 0
    cols = np.arange(0, width, 3)
    path = _continuous_edge_path(score[:, cols])
    strength = score[path, cols]
    if np.mean(strength >= .55) < .68 or np.median(strength) < 1.25:
        return sky
    # The semantic model still has to agree with the existence and orientation
    # of the boundary. This rejects dark stripes or cloud bands in open sky.
    reference = cv2.resize(sky, (width, height), interpolation=cv2.INTER_NEAREST)
    span = max(4, round(height * .045))
    sky_above = reference[np.maximum(0, path - span), cols] > 0
    anchor_ground = reference[:, cols] == 0
    ground_below = anchor_ground & (np.arange(height)[:, None] >= path[None, :] - 2)
    supported = np.mean(np.any(ground_below, axis=0)) >= .07
    if (np.mean(sky_above) < .57 or not supported
            or np.count_nonzero(ground_below) < .15 * np.count_nonzero(anchor_ground)):
        return sky
    x_full = np.linspace(0, width - 1, sky.shape[1])
    boundary = np.interp(x_full, cols, path) * sky.shape[0] / height
    corrected_ground = (np.arange(sky.shape[0])[:, None] >= boundary[None, :])
    # Keep anchored structures taller than the continuous edge. They need
    # both stable local detail and model support or a connection to terrain.
    texture_limit = max(1.15, float(np.percentile(texture, 70)) * 1.8)
    detail = (texture > texture_limit) & (correlation >= .38) & (stars <= .55)
    outline = cv2.morphologyEx(detail.astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    outline = cv2.dilate(outline, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(outline, connectivity=8)
    anchored = np.bincount(labels[corrected_ground], minlength=count) > 0
    overlap = np.bincount(labels[sky == 0], minlength=count)
    areas = stats[:, cv2.CC_STAT_AREA]
    kept = (anchored | (overlap >= .32 * areas)) & (areas >= max(12, round(sky.size * .00012)))
    kept[0] = False
    corrected_ground |= kept[labels]
    # If a model already agrees with the measured local edge, keep the
    # source-pixel fit of the prediction rather than imposing a coarse line.
    difference_map = (sky == 0) != corrected_ground
    near_boundary = np.abs(np.arange(sky.shape[0])[:, None] - boundary[None, :]) < max(2., sky.shape[0] * .009)
    corrected_ground[difference_map & near_boundary] = sky[difference_map & near_boundary] == 0
    return np.uint8(~corrected_ground)


def estimate_ground(frames_rgb, segment=None, *, semantic_sky=None, light_variance=None,
                    maximum=800, confirm_camera=True, check=None):
    """Measure a soft ground map. None means there is no usable skyline.

    Callers may supply an independently observed sky as a camera stability
    reference. The denoised stack is segmented using the same night model.
    """
    if len(frames_rgb) < 3:
        return None
    shape = frames_rgb[0].shape
    if not all(image.shape == shape for image in frames_rgb):
        return None
    # Bound the stack for a long video and keep observation times distributed
    # across its duration. The variance input can cover all decoded frames.
    indices = np.linspace(0, len(frames_rgb) - 1, min(len(frames_rgb), 9), dtype=int)
    frames = [resize_long_edge(frames_rgb[i], maximum) for i in indices]
    grays = [_luminance(image) for image in frames]
    if check is not None:
        check()
    if confirm_camera and semantic_sky is not None and not fixed_camera(grays, semantic_sky):
        return None
    stack = _stack_rgb(frames)
    if segment is None:
        from pretrained_detection import sky_mask
        segment = sky_mask
    mask = segment(stack)
    if mask is None or not np.any(mask):
        return None
    size = stack.shape[:2][::-1]
    sky = cv2.resize(np.asarray(mask > 0, np.uint8), size, interpolation=cv2.INTER_NEAREST)
    if not np.any(sky == 0):
        return None
    if semantic_sky is not None and np.any(semantic_sky) and np.any(semantic_sky == 0):
        observed = cv2.resize(np.asarray(semantic_sky > 0, np.uint8), size, interpolation=cv2.INTER_NEAREST)
        union = np.count_nonzero(sky | observed)
        if np.count_nonzero(sky & observed) < .65 * union:
            return None
        # A credible sky observation protects a possibly intermittently
        # hidden skyline, especially bright aurora and thin moving cloud.
        sky |= observed
    if np.mean(sky) < .035 or np.mean(sky) > .995:
        return None
    if confirm_camera and semantic_sky is None and not fixed_camera(grays, sky):
        return None
    stars = _star_occurrences(grays)
    texture = _structure(_luminance(stack))
    texture_energy = cv2.GaussianBlur(texture * texture, (0, 0), 3.)
    stable = np.zeros_like(stars)
    for image in grays:
        error = _structure(image) - texture
        stable += cv2.GaussianBlur(error * error, (0, 0), 3.)
    stable /= len(grays)
    correlation = np.clip(1 - stable / (texture_energy + 2.), 0, 1)
    sky = _refine_static_skyline(stack, sky, np.sqrt(texture_energy), correlation, stars)
    from_sky = cv2.distanceTransform((1 - sky), cv2.DIST_L2, 5)
    edge_width = max(2., min(sky.shape) * .017)
    interior = np.clip(from_sky / edge_width, 0, 1)
    if light_variance is None:
        changes = [gray - float(np.median(gray[::4, ::4])) for gray in grays]
        light_variance = np.var(changes, axis=0, dtype=np.float32)
    elif light_variance.shape != sky.shape:
        light_variance = cv2.resize(light_variance, size, interpolation=cv2.INTER_LINEAR)
    heat = _light_heat(light_variance)
    ground = interior * np.clip(.84 + .10 * correlation + .18 * heat - .33 * stars, 0, .995)
    return GroundEvidence(sky * 255, ground.astype(np.float32), heat, stars, len(grays))


class AlignmentSkySequence:
    """Reuse a verified fixed-camera stack when a source matches its scene."""

    def __init__(self, images, check=None):
        import hashlib

        self.images = tuple(resize_long_edge(image, 640) for image in images)
        self.evidence = estimate_ground(self.images, check=check, maximum=640)
        self.identity = None
        if self.evidence is not None:
            digest = hashlib.sha256(self.evidence.sky.tobytes())
            for image in self.images:
                digest.update(np.ascontiguousarray(image).data)
            self.identity = digest.hexdigest()

    def for_image(self, rgb):
        if self.evidence is None:
            return None
        sample = resize_long_edge(rgb, 640)
        if sample.shape != self.images[0].shape:
            return None
        anchor = _luminance(self.images[len(self.images) // 2])
        if fixed_camera((anchor, _luminance(sample), anchor), self.evidence.sky):
            return self.evidence
        return None


class SceneLightVariance:
    """Streaming Welford variance in camera coordinates with bounded memory."""

    def __init__(self, maximum=256):
        self.maximum = maximum
        self.count = 0
        self.mean = None
        self.sum_sq = None

    def update(self, frame, *, bgr=False):
        sample = resize_long_edge(frame, self.maximum)
        conversion = cv2.COLOR_BGR2GRAY if bgr else cv2.COLOR_RGB2GRAY
        gray = (sample if sample.ndim == 2 else cv2.cvtColor(sample, conversion)).astype(np.float32)
        gray -= float(np.median(gray[::4, ::4]))
        self.count += 1
        if self.mean is None:
            self.mean = gray
            self.sum_sq = np.zeros_like(gray)
            return
        delta = gray - self.mean
        self.mean += delta / self.count
        self.sum_sq += delta * (gray - self.mean)

    def variance(self):
        return self.sum_sq / max(1, self.count - 1) if self.sum_sq is not None else None


def track_ground_evidence(ground, normalized_line, count=31):
    """Sample soft ground probabilities at equidistant points along a track."""
    if ground is None:
        return None
    line = np.asarray(normalized_line, dtype=np.float32).reshape(-1)
    if line.shape != (4,) or not np.isfinite(line).all():
        return None
    height, width = ground.shape
    points = np.linspace(line[:2], line[2:], count)
    xs = np.clip(points[:, 0] * (width - 1), 0, width - 1).astype(np.float32)[None, :]
    ys = np.clip(points[:, 1] * (height - 1), 0, height - 1).astype(np.float32)[None, :]
    return cv2.remap(ground.astype(np.float32, copy=False), xs, ys, cv2.INTER_LINEAR).ravel()
