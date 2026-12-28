"""Fit a smooth two-dimensional night-sky background in linear light."""
from __future__ import annotations

import cv2
import numpy as np

from white_balance import decode_srgb, encode_srgb


LUMA = np.array([.2126, .7152, .0722], np.float32)
DEFAULT_LP_GRADIENT = dict(enabled=False, auto=True, start_xy=[.88, .82],
                           end_xy=[.35, .28], exposure=-.60, temp=0., feather=65.)


def validate_lp_gradient(settings=None):
    """Normalize the filter parameters shared by the canvas and renderer."""
    if settings is not None and not isinstance(settings, dict):
        raise ValueError("光害渐变须为参数对象")
    data = {**DEFAULT_LP_GRADIENT, **(settings or {})}
    for key in ("enabled", "auto"):
        data[key] = bool(data[key])
    for key, label in (("start_xy", "起点"), ("end_xy", "终点")):
        point = np.asarray(data[key], dtype=np.float64)
        if point.shape != (2,) or not np.isfinite(point).all() or np.any((point < 0) | (point > 1)):
            raise ValueError(f"光害渐变{label}须为 0–1 的图像坐标")
        data[key] = point.tolist()
    if np.linalg.norm(np.subtract(data["start_xy"], data["end_xy"])) < .0001:
        raise ValueError("光害渐变起点和终点不能重合")
    for key, low, high in (("exposure", -2., .5), ("temp", -50., 50.), ("feather", 0., 100.)):
        value = float(data[key])
        if not np.isfinite(value) or not low <= value <= high:
            raise ValueError(f"光害渐变 {key} 须在 {low:g}–{high:g} 之间")
        data[key] = value
    return data


def locate_lp_gradient(rgb, sky, galaxy, emission, *, halo=None, foreground=None):
    """Place a ramp from the brightest broad clean-sky region toward dark sky."""
    h, w = sky.shape
    extent = min(h, w)
    interior = _distance(sky > .85) > max(2., .018*extent)
    blocked = (galaxy > .005) | (emission > .0004)
    if halo is not None:
        blocked |= halo > .08
    if foreground is not None:
        blocked |= foreground > .1
    clean = interior & (_distance(~blocked) > max(1., .004*extent))
    light = cv2.transform(decode_srgb(rgb), LUMA[None, :])
    local = cv2.medianBlur(light, 5)
    clean &= (np.abs(light-local) < np.maximum(.0004, .16*local)) & (local > 0)
    if np.count_nonzero(clean) < max(32, .03*light.size):
        return None
    # Median bins favor broad illumination over a surviving compact source.
    # Keep their coordinates centered on eligible sky, including near the skyline.
    points, values = [], []
    rows = np.linspace(0, h, min(19, h//4)+1, dtype=int)
    cols = np.linspace(0, w, min(25, w//4)+1, dtype=int)
    for y0, y1 in zip(rows[:-1], rows[1:]):
        for x0, x1 in zip(cols[:-1], cols[1:]):
            cell = np.s_[y0:y1, x0:x1]
            selected = clean[cell]
            if np.count_nonzero(selected) < max(6, .25*selected.size):
                continue
            yy, xx = np.nonzero(selected)
            points.append(((x0+xx.mean())/(w-1), (y0+yy.mean())/(h-1)))
            values.append(float(np.median(local[cell][selected])))
    if len(values) < 12:
        return None
    points = np.asarray(points)
    values = np.asarray(values)
    dim, bright = np.percentile(values, [30, 84])
    if bright-dim < max(.00035, dim*.08):
        return None
    bright_weights = np.maximum(values-bright, 0)**2
    if not np.any(bright_weights):
        bright_weights = (values >= bright).astype(np.float64)
    start = np.average(points, axis=0, weights=bright_weights)
    dark_weights = np.maximum(dim-values, 0) * np.linalg.norm(points-start, axis=1)
    if not np.any(dark_weights):
        dark_weights = (values <= dim).astype(np.float64)
    end = np.average(points, axis=0, weights=dark_weights)
    if np.linalg.norm(start-end) < .12:
        return None
    return tuple(map(float, start)), tuple(map(float, end))


def lp_gradient_weight(settings, image_shape, view_shape, origin=(0, 0), step=1):
    """Evaluate a 1D ramp in original-pixel coordinates at any viewport scale."""
    size = np.array((image_shape[1]-1, image_shape[0]-1), np.float32)
    start = np.asarray(settings["start_xy"], np.float32)*size
    vector = np.asarray(settings["end_xy"], np.float32)*size-start
    x = origin[0] + np.arange(view_shape[1], dtype=np.float32)*step - start[0]
    y = origin[1] + np.arange(view_shape[0], dtype=np.float32)*step - start[1]
    projected = (x[None, :]*vector[0]+y[:, None]*vector[1])/(vector @ vector)
    width = .20 + .80*settings["feather"]/100
    return 1-_smoothstep((projected-.5)/width+.5)


def lp_gradient_gains(weight, exposure, temp):
    """Multiplicative linear-light exposure and restrained temperature shift."""
    chroma = np.array([.30, 0., -.30], np.float32)*float(temp)/50
    color = np.exp2(chroma)
    stops = float(exposure)+chroma-np.log2(color @ LUMA)
    return np.exp2(weight[..., None]*stops)


def _smoothstep(values):
    values = np.clip(values, 0, 1)
    return values*values*(3 - 2*values)


def _distance(mask):
    return cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)


def _red_evidence(linear, sky_interior, known_objects):
    """Find actual red excess on the starless image at several nebula scales."""
    red = linear[..., 0] - .5*(linear[..., 1]+linear[..., 2])
    detection = np.zeros_like(sky_interior)
    fine_residual = np.zeros_like(red)
    reference = sky_interior & ~known_objects
    if not np.any(reference):
        return detection
    pixels = sky_interior.astype(np.float32)
    extent = min(red.shape)

    def context(sigma):
        blur = lambda image: cv2.GaussianBlur(image, (0, 0), max(.75, sigma))
        return blur(red*pixels)/np.maximum(blur(pixels), .01)

    # Compare nearby, valid starless sky only. A long-scale color cast is
    # admissible background and a coherent positive red residual is not.
    for fraction in (.004, .011, .026):
        smooth = context(extent*fraction)
        residual = smooth-context(extent*fraction*3)
        values = residual[reference]
        center = np.median(values)
        mad = 1.4826*np.median(np.abs(values-center))
        significant = residual > center+np.maximum(max(.00028, 2.7*mad), .030*np.abs(smooth))
        if fraction < .02:
            fine_residual = np.maximum(fine_residual, residual-center)
        else:
            significant &= fine_residual > .40*(residual-center)
        detection |= significant
    return detection & sky_interior


def _background_samples(linear, sky, galaxy, star_density, emission, halo, foreground):
    height, width = sky.shape
    extent = min(height, width)
    # This strict eligibility is evaluated before selecting any values from a
    # cell. A cell median can never incorporate a mixed skyline pixel.
    interior = sky >= .96
    if foreground is not None:
        interior &= foreground < .05
    distance = _distance(interior)
    sky_interior = distance > max(2., .022*extent)
    galaxy_mask = (galaxy >= .004) | (star_density >= .24)
    emission_mask = emission >= .000002
    red_context_mask = galaxy_mask | emission_mask
    if halo is not None:
        red_context_mask |= halo >= .08
    red = _red_evidence(linear, sky_interior, red_context_mask)
    # Grow the diffuse evidence further than the compact halo footprints.
    # The halo input already measures the star wings at this resolution.
    protected = _distance(~(galaxy_mask | emission_mask | red)) <= max(1., .005*extent)
    if halo is not None:
        protected |= _distance(halo < .08) <= max(1., .0013*extent)
    clean = sky_interior & ~protected
    luminance = linear @ LUMA
    local = cv2.medianBlur(luminance, 5)
    clean &= (np.abs(luminance-local) < np.maximum(.00025, .14*local)) & (local > 0)
    rows = np.linspace(0, height, min(24, height//5)+1, dtype=int)
    columns = np.linspace(0, width, min(34, width//5)+1, dtype=int)
    samples = []
    contributions = np.zeros_like(clean)
    for y0, y1 in zip(rows[:-1], rows[1:]):
        for x0, x1 in zip(columns[:-1], columns[1:]):
            cell = np.s_[y0:y1, x0:x1]
            selected = clean[cell]
            count = np.count_nonzero(selected)
            if count < max(8, .09*selected.size):
                continue
            values = luminance[cell][selected]
            lo, hi = np.quantile(values, [.19, .81])
            middle = selected & (luminance[cell] >= lo) & (luminance[cell] <= hi)
            points = np.argwhere(middle)
            if not len(points):
                continue
            contributions[cell] = middle
            # Plot an actual clean pixel nearest the sample's center so the
            # visual diagnostic never puts a dot in an excluded mask hole.
            dy, dx = points[np.argmin(np.sum((points-points.mean(axis=0))**2, axis=1))]
            samples.append(((x0+dx)/(width-1), (y0+dy)/(height-1),
                            *np.median(linear[cell][middle], axis=0), count/selected.size))
    return np.asarray(samples).reshape(-1, 6), clean, contributions, red, ~sky_interior, protected


def _background_terms(x, y):
    xn, yn = 2*x-1, 2*y-1
    r2 = (xn*xn+yn*yn)/2
    return np.stack([np.ones_like(xn), xn, yn, xn*xn, xn*yn, yn*yn,
                     xn**3, xn*xn*yn, xn*yn*yn, yn**3, r2*r2], axis=-1)


def _fit_background(samples, rgb=None):
    xy, coverage = samples[:, :2], samples[:, 5]
    basis = _background_terms(*xy.T)
    values = samples[:, 2:5] if rgb is None else rgb
    luminance = values @ LUMA
    scale = np.maximum(luminance, max(.0005, .28*np.median(luminance)))
    # Preserve leverage from lower sky, where the additive dome is visible.
    # Relative exposure weighting keeps dark cells in the fit as well.
    weights = coverage*(np.median(scale)/scale)**.60
    if rgb is not None:
        weights *= 1+3*xy[:, 1]**3
    robust = np.ones_like(weights)
    ridge = np.diag([1e-10, 1e-8, 1e-8, .00008, .00008, .00008,
                     .00022, .00022, .00022, .00022, .00042])*weights.sum()
    for _ in range(5):
        fit_weights = weights*robust
        weighted = basis.T*fit_weights
        coefficients = np.linalg.solve(weighted @ basis+ridge, weighted @ values)
        residual = (values-basis @ coefficients)/scale[:, None]
        error = np.sqrt(np.mean(residual**2, axis=1))
        robust = 1/(1+(error/max(.28, 3*np.median(error)))**4)
    return coefficients, fit_weights


def _corner_strength(samples):
    """Measure paired falloff in actual upper-row sky, at matched heights."""
    x, y = samples[:, :2].T
    y0 = np.quantile(y, .015)
    stops = np.linspace(y0, min(.26, y0+.25), 7)
    luminance = samples[:, 2:5] @ LUMA

    def compare(side, inner):
        median = np.median(luminance[side])
        inner_luma = np.median(luminance[inner])
        radius = _flat_gain(np.median(x[side]), np.median(y[side]), 1.)
        inner_radius = _flat_gain(np.median(x[inner]), np.median(y[inner]), 1.)
        return (inner_luma/max(median, 1e-6)-1)/max(radius-inner_radius, .10)

    def edge_compare(row, distance):
        # When a protected stellar ridge spans the whole middle of the
        # frame, both actual edge strips may still show the optical falloff.
        cells = np.flatnonzero(row & (distance < .19))
        if len(cells) < 3:
            return None
        cells = cells[np.argsort(distance[cells])]
        count = max(1, len(cells)//3)
        outer, inner = cells[:count], cells[-count:]
        if np.median(distance[inner])-np.median(distance[outer]) < .038:
            return None
        return compare(outer, inner)

    paired, edge_pairs = [], []
    for lo, hi in zip(stops[:-1], stops[1:]):
        row = (y >= lo) & (y < hi)
        left = row & (x < .16)
        center = row & (np.abs(x-.5) < .11)
        right = row & (x > .84)
        inner_left = row & (x >= .16) & (x < .36)
        inner_right = row & (x <= .84) & (x > .64)
        if np.count_nonzero(center) >= 2:
            inner_left = inner_right = center
        if min(np.count_nonzero(side) for side in (left, right, inner_left, inner_right)) >= 2:
            paired.append(min(compare(left, inner_left), compare(right, inner_right)))
        left_edge, right_edge = edge_compare(row, x), edge_compare(row, 1-x)
        if left_edge is not None and right_edge is not None:
            edge_pairs.append(min(left_edge, right_edge))

    # The short baseline of an edge strip demands stronger, repeated
    # evidence than the center-to-edge comparison. Never infer from one side.
    if len(paired) >= 2:
        gain = np.median(paired)
        return float(np.clip(gain, 0., 1.6)*_smoothstep((gain-.032)/.07))
    if len(edge_pairs) >= 2:
        gain = np.median(edge_pairs)
        return float(np.clip(gain, 0., 1.6)*_smoothstep((gain-.18)/.35))
    return 0.


def _flat_gain(x, y, strength):
    # The r^4 contribution is relative to the centerline of the upper sky.
    # Keep the flat out of the foreground and lower sky-dome fit.
    xn2, yn2 = (2*x-1)**2, .55*(2*y-1)**2
    outer_radius = xn2*(xn2+2*yn2)/2.1
    upper = 1-_smoothstep(y/.72)
    return 1+strength*outer_radius*upper


def analyze_sky_balance(continuum, sky, galaxy, star_density, emission, *, halo=None,
                        foreground=None, diagnostics=None):
    """Cache a protected global DBE evaluated on the same grid as its evidence."""
    height, width = sky.shape
    if min(height, width) < 5 or np.count_nonzero(sky >= .96) < .08*sky.size:
        return None
    samples, clean, contributions, red, boundary, protected = _background_samples(
        decode_srgb(continuum), sky, galaxy, star_density, emission, halo, foreground)
    if diagnostics is not None:
        diagnostics.update(clean_mask=clean, sample_mask=contributions, measured_red_mask=red,
                           samples=samples, boundary_exclusion=boundary, signal_exclusion=protected)
    if len(samples) < 18 or np.ptp(samples[:, 0]) < .34 or np.ptp(samples[:, 1]) < .22:
        return None
    original, _ = _fit_background(samples)
    xy, rgb = samples[:, :2], samples[:, 2:5]
    flat_strength = _corner_strength(samples)
    input_gain = _flat_gain(*xy.T, flat_strength)
    corrected_rgb = rgb*input_gain[:, None]
    fitted, weights = _fit_background(samples, corrected_rgb)
    upper, lower = np.quantile(xy[:, 1], [.02, .95])
    sky_depth = lower-upper
    reference = ((xy[:, 0] >= .035) & (xy[:, 0] <= .965) &
                 (xy[:, 1] >= upper+.12*sky_depth) & (xy[:, 1] <= upper+.59*sky_depth))
    if np.count_nonzero(reference) < 8:
        return None
    reference_colors = corrected_rgb[reference]
    reference_luminances = reference_colors @ LUMA
    # A severe optical loss is evidence that the center is noticeably
    # brighter than the upper edges. Use a lower clean floor in that case.
    # A strong lateral illumination difference at the same height is
    # another reason to choose the darker part of the observed sky.
    row_edges = np.linspace(upper+.10*sky_depth, upper+.43*sky_depth, 6)
    asymmetry = []
    for lo, hi in zip(row_edges[:-1], row_edges[1:]):
        row = (xy[:, 1] >= lo) & (xy[:, 1] < hi)
        if np.count_nonzero(row) >= 8:
            low, high = np.quantile(corrected_rgb[row] @ LUMA, [.25, .80])
            asymmetry.append(high/max(low, 1e-7))
    lateral = np.median(asymmetry) if asymmetry else 1.
    dark_reference = max(_smoothstep((flat_strength-.48)/.9), _smoothstep((lateral-1.18)/.48))
    rank = .52-.32*dark_reference
    baseline = np.quantile(reference_luminances, rank)
    lo, hi = np.quantile(reference_luminances, [.12, .39])
    selected = (reference_luminances >= lo) & (reference_luminances <= hi)
    color = np.median(reference_colors[selected] / np.maximum(reference_luminances[selected, None], 1e-7),
                      axis=0)
    reference_rgb = baseline*color/max(color @ LUMA, 1e-7)

    # Evaluate a single smooth frame-scale polynomial for the measured
    # background. Interpolation is only image resampling of that polynomial.
    gx, gy = np.meshgrid(np.linspace(0, 1, min(width, 384)),
                         np.linspace(0, 1, min(height, 256)))
    basis = _background_terms(gx, gy)
    background = np.maximum(basis @ fitted, 0)
    before = np.maximum(basis @ original, 1e-7)
    gain = _flat_gain(gx, gy, flat_strength)
    # Only subtract positive illumination above the retained sky color.
    # A smooth knee prevents the zero-excess contour from becoming a ridge.
    excess = np.maximum(background-reference_rgb, 0)
    measured_luma = corrected_rgb @ LUMA
    lo, hi = np.quantile(measured_luma, [.15, .85])
    relative_span = (hi-lo)/max(baseline, 1e-7)
    knee_factor = .12+.35*_smoothstep((relative_span-.75)/1.25)
    knee = np.maximum(.000025, knee_factor*reference_rgb)
    subtraction = excess**3/(excess**2+knee**2)

    # Nearly isophotal backgrounds can carry a measurable broadband tint in
    # opposite directions across channels. Apply that chromatic correction
    # at constant luminance, separate from positive skyglow subtraction.
    sample_chroma = corrected_rgb/np.maximum(measured_luma[:, None], 1e-7)
    spread = np.diff(np.quantile(sample_chroma, [.15, .85], axis=0), axis=0).max()
    chroma_weight = ((1-_smoothstep((relative_span-.24)/.20)) *
                     _smoothstep((spread-.035)/.065))
    if chroma_weight > 0:
        cast = (background-(background @ LUMA)[..., None]*(reference_rgb/max(baseline, 1e-7)))
        cast *= chroma_weight
        subtraction *= 1-chroma_weight

    # Confidence may taper at an unsupported frame side. It depends on the
    # overall extent of the evidence, never on the nearest sample or object.
    unobserved = np.maximum(xy[:, 0].min()-gx, gx-xy[:, 0].max())
    confidence = 1-_smoothstep((unobserved-.07)/.24)

    def resize(grid):
        return cv2.resize(grid.astype(np.float32), (width, height), interpolation=cv2.INTER_LINEAR)

    floor = np.full_like(gain, max(reference_rgb @ LUMA, 1e-7))
    layers = (subtraction, before @ LUMA, gain-1, confidence, floor)
    if chroma_weight > 0:
        layers = (*layers, cast)
    field = resize(np.dstack(layers))
    field.flags.writeable = False
    if diagnostics is not None:
        diagnostics.update(sample_weights=weights, background_linear=resize(background),
                           background_before_flat_linear=resize(before), flat_gain=resize(gain),
                           subtraction_linear=field[..., :3], reference_rgb_linear=reference_rgb,
                           flat_strength=flat_strength, background_coefficients=fitted,
                           background_before_flat_coefficients=original)
        if chroma_weight > 0:
            diagnostics["chromatic_cast_linear"] = field[..., 7:10]
    return field


def correct_sky_balance(continuum, field, support, level):
    """Apply the cached DBE and paired-corner flat independently per pixel."""
    if field is None or level <= 0:
        return continuum
    linear = decode_srgb(continuum)
    luminance = linear @ LUMA
    # Preset levels 32--42 subtract about 76--83% of measured excess.
    strength = min(level, 1)
    strength /= strength+.145*(1-strength)
    confidence = field[..., 5]
    sky_like = _smoothstep((luminance/field[..., 3]-.18)/.44)
    # Positive gain is conservative below the predicted sky background,
    # where a large lift would reveal noise or mixed foreground pixels.
    flat_weight = _smoothstep((luminance/field[..., 3]-.54)/.30)
    # Keep the flat and subtractive step ordered in linear light. The
    # caller supplies the feathered sky support at the requested scale.
    weight = strength*support*confidence*sky_like
    flattened = linear*(1+weight*field[..., 4]*flat_weight)[..., None]
    # A biased fit can overestimate the excess in the already-dark zenith.
    # Fade subtraction through the measured clean floor without dimming the
    # optical gain or creating a hard black threshold.
    positive = _smoothstep(((flattened @ LUMA)/field[..., 6]-.60)/.70)
    delta = flattened-linear-(weight*positive)[..., None]*field[..., :3]
    if field.shape[-1] > 7:
        delta -= weight[..., None]*field[..., 7:10]
    # Apply one RGB scale only near out-of-range values. Bright sky is
    # corrected even in the upper display shoulder; there is no luma cutoff.
    over = np.max(delta/np.maximum(1-linear, 1e-7), axis=-1)
    under = np.max(-delta/np.maximum(.94*linear, 1e-7), axis=-1)
    limit = 1/np.maximum(np.maximum(over, under), 1e-7)
    knee = np.clip((limit-.9)/.2, 0, 1)
    scale = np.minimum(limit, .9) + .2*knee*(1-.5*knee)
    adjusted = encode_srgb(linear+delta*scale[..., None])
    return np.where(np.any(delta != 0, axis=-1)[..., None], adjusted, continuum)
