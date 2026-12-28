"""Model-independent night views and source-pixel refinement for sky masks."""
from __future__ import annotations

import cv2
import numpy as np


SKY_REFINEMENT_VERSION = "sky-night-asinh-clahe-guided-v8-ridges"
_GUIDE_SCALE = np.float32(np.arcsinh(12.))


def resize_long_edge(image, maximum):
    height, width = image.shape[:2]
    if max(height, width) <= maximum:
        return image
    factor = maximum / max(height, width)
    return cv2.resize(image, (max(1, round(width * factor)), max(1, round(height * factor))),
                      interpolation=cv2.INTER_AREA)


def _replace_luminance(rgb, luminance, target):
    # Luma is changed while hue is retained. Bound chroma gain in the very
    # darkest pixels so sensor colour noise does not become false structure.
    gain = np.minimum(target / np.maximum(luminance, 1), 3)[..., None]
    result = target[..., None] + (rgb.astype(np.float32) - luminance[..., None]) * gain
    return np.clip(result, 0, 255).astype(np.uint8)


def night_views(rgb):
    """Return two complementary, bounded night exposures if shadows dominate."""
    preview = resize_long_edge(rgb, 960)
    if min(preview.shape[:2]) < 32:
        return ()
    luminance = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sample = luminance[::4, ::4]
    valid = sample[sample > 0]
    if valid.size < sample.size * .08:
        return ()
    low, middle, high = np.percentile(valid, (3, 50, 96))
    if middle > 62 or high - low < 3:
        return ()
    level = max(6.0, (high - low) * .24)
    stretch = np.arcsinh(np.maximum(luminance - low * .6, 0) / level)
    stretch *= 164 / np.arcsinh(max(16.0, high - low * .6) / level)
    stretch = np.clip(stretch, 0, 255)
    lifted = _replace_luminance(preview, luminance, stretch)
    local = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(stretch.astype(np.uint8))
    awake = _replace_luminance(preview, luminance, .50 * local + .50 * stretch)
    return lifted, awake


def _probability(prediction):
    values = np.asarray(prediction, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("invalid sky probabilities")
    return np.clip(values, 0, 1)


def multiview_probability(rgb, predict):
    """Fuse model probabilities, protecting confident original sky pixels."""
    original = _probability(predict(rgb))
    views = night_views(rgb)
    if not views:
        return original
    height, width = original.shape
    lifted, local = (cv2.resize(_probability(predict(view)), (width, height),
                                interpolation=cv2.INTER_LINEAR) for view in views)
    views = (original, lifted, local)
    weights = []
    for probability, weight in zip(views, (.52, .30, .18)):
        present = np.mean(probability >= .5)
        # A near-uniform enhancement carries little position information.
        # Keep an all-sky day/night result when all three agree.
        bias = 1. if .014 <= present <= .986 else .08
        weights.append(weight * bias)
    fused = sum(weight * view for weight, view in zip(weights, views)) / sum(weights)
    # An enhancement may brighten a cloud, the Milky Way or an auroral
    # curtain. Do not turn good original sky into a foreground island.
    fused = np.where((original >= .64) & (np.maximum(lifted, local) >= .28),
                     np.maximum(fused, .55), fused)
    # Recover a dark silhouette only where the two styles independently
    # agree. A lone enhanced view is insufficient to invent night sky.
    recovery = np.minimum(lifted, local)
    fused = np.where(recovery >= .74, np.maximum(fused, .51 + .65 * (recovery - .74)), fused)
    return fused.astype(np.float32, copy=False)


def _remove_isolated_regions(probability):
    binary = np.ascontiguousarray(probability >= .5, dtype=np.uint8)
    area_floor = max(5, round(binary.size * .00045))
    for value in (0, 1):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            np.ascontiguousarray(binary == value, dtype=np.uint8), connectivity=8)
        if count <= 1:
            continue
        small = stats[:, cv2.CC_STAT_AREA] < area_floor
        small[0] = False
        # Leave pieces connected to an image boundary intact.
        small[np.unique(np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1])))] = False
        replace = small[labels]
        probability[replace] = .56 if value == 0 else .44
        binary[replace] = 1 - value
    return probability


def _guided_coefficients(rgb, probability):
    guide = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1. / 255)
    guide = np.arcsinh(guide * 12) / _GUIDE_SCALE
    size = max(5, (round(min(guide.shape) * .022) | 1))

    def mean(source):
        return cv2.boxFilter(source, -1, (size, size), borderType=cv2.BORDER_REFLECT)

    avg_guide = mean(guide)
    avg_probability = mean(probability)
    covariance = mean(guide * probability) - avg_guide * avg_probability
    variance = np.maximum(mean(guide * guide) - avg_guide * avg_guide, 0)
    gx = cv2.Sobel(guide, cv2.CV_32F, 1, 0, scale=.125)
    gy = cv2.Sobel(guide, cv2.CV_32F, 0, 1, scale=.125)
    gradient = mean(gx * gx + gy * gy)
    slope = np.clip(covariance / (variance + .0007 / (1 + 40 * gradient)), -4, 4)
    return mean(slope), mean(avg_probability - slope * avg_guide)


def _main_sky_and_envelope(prior):
    """Find broad sky regions and gaps enclosed by foreground silhouettes."""
    binary = np.asarray(prior >= .5, dtype=np.uint8)
    height, width = binary.shape
    short = min(height, width)
    cut = max(2, round(short * .008))
    # Knock out thin bridges before selecting broad connected sky regions.
    # They otherwise link a bright patch of snow or lamp to the true sky.
    eroded = cv2.erode(binary, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cut * 2 + 1, cut * 2 + 1)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)
    if count <= 1:
        return None, None, None
    sizes = stats[1:, cv2.CC_STAT_AREA]
    main_index = int(np.argmax(sizes)) + 1
    areas = np.zeros(count, dtype=bool)
    areas[main_index] = True
    # Large separated windows of sky can occur between buildings, in a
    # canyon, or behind an object that crosses the entire picture.
    areas[1:] |= sizes >= max(binary.size * .06, sizes.max() * .16)
    main = np.uint8(areas[labels])
    weak_sky = (prior > .38).astype(np.uint8)
    main = cv2.dilate(main, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cut * 2 + 1, cut * 2 + 1))) & weak_sky
    radius = max(cut * 3, round(short * .060))
    open_space = cv2.distanceTransform(np.uint8(1 - main), cv2.DIST_L2, 5)
    grown = np.uint8(open_space <= radius)
    closed = cv2.distanceTransform(grown, cv2.DIST_L2, 5) >= radius - cut
    detached = np.bincount(labels.ravel(), weights=(~closed).ravel(), minlength=count)
    # Compact separated islands outside the envelope contrast with genuine
    # gaps between branches, which lie inside or touch the open sky envelope.
    islands = np.zeros(count, dtype=bool)
    islands[1:] = (~areas[1:] & (sizes > binary.size * .002)
                   & (detached[1:] >= .88 * sizes))
    detached_pixels = cv2.dilate(islands[labels].astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cut * 2 + 1, cut * 2 + 1)))
    return main, closed, detached_pixels.astype(bool)


def _sky_colour_model(rgb, prior, main, envelope):
    """Learn local sky colour from nearby model-supported open sky pixels."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Smooth over pixel noise while retaining the silhouette seed colours.
    colors = rgb.astype(np.float32)
    features = cv2.merge((np.arcsinh(gray / 12) * 22, colors[..., 0] - colors[..., 1],
                          colors[..., 2] - colors[..., 1]))
    seeds = np.asarray((prior >= .60) & (main > 0), dtype=np.float32)
    sigma = max(3., min(prior.shape) * .035)

    def blur(data):
        return cv2.GaussianBlur(data, (0, 0), sigma)

    support = blur(seeds)
    inv = 1 / np.maximum(support, .001)
    mean = blur(features * seeds[..., None]) * inv[..., None]
    variance = blur(features * features * seeds[..., None]) * inv[..., None] - mean * mean
    # A minimum noise model prevents thin stars and sky texture from
    # becoming pinholes in an otherwise reliable semantic sky region.
    tolerance = np.sqrt(np.maximum(variance, 0) + np.float32([16, 8, 8]))
    distance_main = cv2.distanceTransform(main, cv2.DIST_L2, 5)
    distance_outside = cv2.distanceTransform(np.uint8(1 - main), cv2.DIST_L2, 5)
    boundary = distance_main < max(5., min(prior.shape) * .055)
    # Weak semantic ground can be restored only in an enclosed or nearby
    # gap. Confident sky can only change near a measured silhouette.
    allowed = boundary & (support > .050) & (envelope | (distance_outside <= sigma * .85))
    reflections = (main == 0) & ~envelope & (prior >= .5) & (support > .045)
    return (mean.astype(np.float32), tolerance.astype(np.float32),
            allowed.astype(np.float32), reflections.astype(np.float32))


def _recover_canopy_gaps(rgb, mask):
    """Recover openings in intricate silhouettes from local colour evidence."""
    preview = resize_long_edge(rgb, 760)
    height, width = preview.shape[:2]
    shape = width, height
    binary = np.asarray(cv2.resize(mask, shape, interpolation=cv2.INTER_NEAREST) > 0, np.uint8)
    if min(shape) < 70 or not .09 < float(np.mean(binary)) < .96:
        return
    gray = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY)
    if np.median(gray[::5, ::5]) < 30:
        return
    small_kernel = np.ones((3, 3), np.uint8)
    edge = cv2.morphologyEx(binary, cv2.MORPH_GRADIENT, small_kernel)
    edge_count = cv2.countNonZero(edge)
    if edge_count < max(shape) * 8:
        return
    smoothed = np.uint8(cv2.GaussianBlur(binary.astype(np.float32), (0, 0), 4.) >= .5)
    coarse_edge = cv2.morphologyEx(smoothed, cv2.MORPH_GRADIENT, small_kernel)
    if edge_count < 2.2 * cv2.countNonZero(coarse_edge):
        return
    band = cv2.dilate(edge, np.ones((9, 9), np.uint8)) > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    raised = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    contrast = raised.astype(np.float32) - gray
    if float(np.mean(contrast[band] > 12)) < .18:
        return

    short = min(shape)
    main, enclosed, _ = _main_sky_and_envelope(binary.astype(np.float32))
    if main is None:
        return
    inside = cv2.distanceTransform(main, cv2.DIST_L2, 5)
    outside = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    sure_sky = inside > short * .075
    sure_ground = (main == 0) & ~enclosed & (outside >= short * .10)
    if np.count_nonzero(sure_sky) < 20 or np.count_nonzero(sure_ground) < 20:
        return
    marks = np.where(binary, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    marks[sure_sky] = cv2.GC_FGD
    marks[sure_ground] = cv2.GC_BGD
    models = [np.zeros((1, 65), np.float64) for _ in range(2)]
    try:
        # OpenCV initializes GrabCut's two mixtures by k-means. Seed the
        # calling worker's RNG so repeat runs produce identical silhouettes.
        cv2.setRNGSeed(26)
        cv2.grabCut(preview, marks, None, models[0], models[1], 2, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return
    new_sky = ((marks == cv2.GC_FGD) | (marks == cv2.GC_PR_FGD)) & (binary == 0)
    # Preserve narrow, dark foreground ridges even when the mixture model
    # assigns their colour to the surrounding dim sky.
    thin_branch = gray < .64 * raised.astype(np.float32) - 3
    new_sky &= ~thin_branch
    count, labels, stats, _ = cv2.connectedComponentsWithStats(new_sky.astype(np.uint8), connectivity=8)
    large = stats[:, cv2.CC_STAT_AREA] >= 5
    large[0] = False
    if count > 1 and np.any(large):
        small = large[labels].astype(np.uint8) * 255
        recovered = cv2.resize(small, mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
        mask[recovered >= 128] = 255


def _trace_silhouettes(rgb, mask, coefficients, semantic, envelope):
    """Trace source-visible dark branches and sky openings near a semantic edge."""
    preview = resize_long_edge(rgb, 1440)
    height, width = preview.shape[:2]
    short = min(height, width)
    if short < 90:
        return
    size = width, height
    binary = np.uint8(cv2.resize(mask, size, interpolation=cv2.INTER_NEAREST) > 0)
    if not .08 < cv2.countNonZero(binary) / binary.size < .985:
        return
    gray = cv2.cvtColor(preview, cv2.COLOR_RGB2GRAY)
    # Separate a narrow dark line from broad shadow and sensor noise. The
    # closing sizes scale in scene coordinates, including on large RAWs.
    def close(fraction):
        width = max(3, round(short * fraction) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        return cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel).astype(np.float32)

    near = close(.017)
    far = close(.040)
    surface = gray.astype(np.float32)
    dark = (near - surface > 3. + .075 * near) & (far - surface > 5. + .12 * far)
    valley = np.zeros_like(surface)
    blurred = cv2.GaussianBlur(surface, (3, 3), 0)
    span = max(1, round(short * .004))
    for step in (span, 2 * span):
        pad = cv2.copyMakeBorder(blurred, step, step, step, step, cv2.BORDER_REFLECT)
        for dy, dx in ((0, step), (step, 0), (step, step), (step, -step)):
            a = pad[step + dy:step + dy + height, step + dx:step + dx + width]
            b = pad[step - dy:step - dy + height, step - dx:step - dx + width]
            np.maximum(valley, np.minimum(a, b) - blurred, out=valley)
    ridge_pixels = (valley > 3. + .05 * near) & (near - surface > .10 * near)
    if not np.any(dark):
        return
    inside = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    # The dark structures must lead to existing foreground. This also
    # protects isolated stellar PSFs, faint clouds and sky dust.
    foreground = binary == 0
    ridge = ridge_pixels & (inside < short * .17)
    connected = cv2.morphologyEx(np.uint8((dark & (inside < short * .17)) | foreground),
                               cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    count, labels = cv2.connectedComponents(connected, connectivity=8)
    attached = np.bincount(labels[foreground], minlength=count) > 0
    attached[0] = False
    remove = ridge & attached[labels] & ~foreground

    data = cv2.resize(coefficients, size, interpolation=cv2.INTER_LINEAR)
    prior = cv2.resize(semantic, size, interpolation=cv2.INTER_LINEAR)
    red, green, blue = (preview[..., channel].astype(np.float32) for channel in range(3))
    features = cv2.merge((np.arcsinh(surface / 12) * 22, red - green, blue - green))
    deviations = (features - data[..., 3:6]) / np.maximum(data[..., 6:9], .01)
    chroma = np.sqrt(np.mean(deviations[..., 1:] ** 2, axis=2))
    brightness = np.abs(deviations[..., 0])
    outside = cv2.distanceTransform(1 - binary, cv2.DIST_L2, 5)
    band = outside < short * .11
    # Do not restore smooth bright patches unless the model also sees sky
    # and nearby ground ridges indicate a broken canopy.
    grain = cv2.boxFilter(np.float32(dark), -1, (max(5, round(short * .035) | 1),) * 2)
    chromatic_gap = (chroma < 1.15) & (near - surface >= 4.) & (far - near > 4.)
    recover = (foreground & band & (grain >= .09)
               & ((prior >= .56) | ((prior >= .40) & chromatic_gap))
               & (chroma < 1.64) & (brightness < 1.8)
               & (near - surface < 4. + .18 * near) & (valley < 2. + .05 * near))
    remove &= (((grain < .38) & (valley > .10 * near)) |
               ((near - surface > .28 * near) & (chroma > 2.)))
    remove &= (prior < .82) | ((near - surface > .31 * near) & (chroma > 1.1))
    # A bright patch entirely enclosed by terrain can survive colour or
    # threshold refinement. Reject sizeable islands outside the broad sky
    # envelope when their appearance also differs from supported sky.
    outside_envelope = cv2.resize(np.uint8(~envelope), size, interpolation=cv2.INTER_NEAREST)
    count, islands, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    enclosed_ground = np.bincount(islands.ravel(), weights=outside_envelope.ravel(), minlength=count)
    semantic_support = np.bincount(islands.ravel(), weights=prior.ravel(), minlength=count)
    unsuited = (deviations[..., 0] < -.85) | (chroma > 1.65) | (prior < .08)
    inconsistent = np.bincount(islands.ravel(), weights=unsuited.ravel(), minlength=count)
    suspicious = (areas >= max(10, binary.size * .00025)) & (inconsistent >= .60 * areas)
    unsupported = (semantic_support < .025 * areas) & (enclosed_ground >= .99 * areas)
    surrounded = ((suspicious | unsupported) & (areas < binary.size * .035)
                  & (enclosed_ground >= .94 * areas) & (semantic_support < .65 * areas))
    surrounded[0] = False
    surrounded[np.unique(np.r_[islands[0], islands[-1], islands[:, 0], islands[:, -1]])] = False
    remove |= surrounded[islands]
    changes = np.zeros((height, width), np.uint8)
    changes[remove] = 1
    changes[recover] = 2
    if changes.shape != mask.shape:
        changes = cv2.resize(changes, mask.shape[::-1], interpolation=cv2.INTER_NEAREST)
    mask[changes == 1] = 0
    mask[changes == 2] = 255


def refine_sky(rgb, probability, *, verify_threshold=False, soft=False):
    """Fast guided filter evaluated against the original luminance.

    Large images process the full-resolution guidance in strips while
    calculating the linear model at a smaller scale.
    """
    height, width = rgb.shape[:2]
    if min(height, width) < 32:
        full = cv2.resize(probability, (width, height), interpolation=cv2.INTER_LINEAR)
        uncertain = verify_threshold and bool(np.any(np.abs(full - .5) <= .0001))
        return (full if soft else (full >= .5).astype(np.uint8) * 255), uncertain
    preview = resize_long_edge(rgb, 960)
    ph, pw = preview.shape[:2]
    prior = _remove_isolated_regions(cv2.resize(probability, (pw, ph), interpolation=cv2.INTER_LINEAR))
    if float(np.max(prior)) < .5:
        return np.zeros((height, width), np.float32 if soft else np.uint8), False
    main, envelope, detached = _main_sky_and_envelope(prior)
    colors = None
    if main is not None and not np.all(main):
        colors = _sky_colour_model(preview, prior, main, envelope)
        semantic = prior.copy()
        prior[detached & ~envelope & (prior >= .5)] = .37
    slope, intercept = _guided_coefficients(preview, prior)
    coefficients = cv2.merge((prior, slope, intercept, *colors)) if colors else cv2.merge((prior, slope, intercept))
    result = np.empty((height, width), dtype=np.float32 if soft else np.uint8)
    xs = (np.arange(width, dtype=np.float32) + .5) * (pw / width) - .5
    uncertain = False
    step = max(1, min(256, 524_288 // width))
    for y in range(0, height, step):
        stop = min(height, y + step)
        ys = (np.arange(y, stop, dtype=np.float32) + .5) * (ph / height) - .5
        mx, my = np.meshgrid(xs, ys)
        bands = cv2.remap(coefficients, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        base, a, b = (bands[..., i] for i in range(3))
        pixels = rgb[y:stop]
        gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY).astype(np.float32)
        guide = np.arcsinh(gray * (12. / 255)) / _GUIDE_SCALE
        boundary_weight = np.clip(1 - np.abs(base - .5) / .32, 0, 1)
        refined = np.clip(base + boundary_weight * (a * guide + b - base), 0, 1)
        if colors is not None:
            red, green, blue = (pixels[..., i].astype(np.float32) for i in range(3))
            features = cv2.merge((np.arcsinh(gray / 12) * 22, red - green, blue - green))
            deviations = (features - bands[..., 3:6]) / np.maximum(bands[..., 6:9], .01)
            mismatch = np.sqrt(np.mean(deviations * deviations, axis=2))
            candidate = bands[..., 9] >= .80
            gap = candidate & (mismatch < 1.10)
            refined[gap] = np.maximum(refined[gap], .50 + .12 * (1.10 - mismatch[gap]))
            thin_dark = candidate & (base < .77) & (deviations[..., 0] < -2.5)
            refined[thin_dark] = np.minimum(refined[thin_dark], .47)
            # Suppress a disconnected bright ground patch only with
            # corroborating chroma. Distance alone can cut a canopy gap.
            chroma = np.sqrt(np.mean(deviations[..., 1:] ** 2, axis=2))
            reflections = (bands[..., 10] >= .84) & (chroma > 1.9) & (mismatch > 1.7)
            refined[reflections] = np.minimum(refined[reflections], .45)
        if verify_threshold and not uncertain:
            uncertain = bool(np.any(np.abs(refined - .5) <= .0001))
        result[y:stop] = refined if soft else (refined >= .5).astype(np.uint8) * 255
    if not soft:
        _recover_canopy_gaps(rgb, result)
        if colors is not None:
            _trace_silhouettes(rgb, result, coefficients, semantic, envelope)
    return result, uncertain
