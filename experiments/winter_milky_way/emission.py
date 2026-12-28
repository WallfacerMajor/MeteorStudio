"""Measured broadband red-excess enhancement for developed night-sky RGB.

This is not a hydrogen-alpha reconstruction. It only amplifies coherent red
structure already recorded in the photograph. The returned RGB delta is cached
by the caller and sampled in original-image coordinates for preview/export.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
try:
    from .signal_protection import bright_star_halo, paired_halo
except ImportError:
    from signal_protection import bright_star_halo, paired_halo


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def _smoothstep(values):
    values = np.clip(values, 0, 1)
    return values*values*(3-2*values)


def halpha_evidence(rgb, sky, halo=None):
    """Measure coherent local Lab a* excess weighted by red emission hue."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)
    _, red, yellow = cv2.split(lab)
    extent = min(sky.shape)
    keep = (sky > .7).astype(np.float32)
    if halo is not None:
        keep *= 1-np.clip(halo, 0, 1)

    def nearby(channel, sigma):
        count = cv2.GaussianBlur(keep, (0, 0), sigma)
        avg = cv2.GaussianBlur(channel*keep, (0, 0), sigma)/np.maximum(count, .04)
        return np.where(count >= .04, avg, channel)

    fine_sigma = max(1.3, extent*.004)
    medium_sigma = max(2.4, extent*.013)
    broad_sigma = max(7., extent*.079)
    fine = nearby(red, fine_sigma)
    medium = nearby(red, medium_sigma)
    broad = nearby(red, broad_sigma)
    local_excess = .62*fine+.38*medium-broad
    highpass = (red-fine)[keep > .6]
    noise = np.median(np.abs(highpass-np.median(highpass))) if highpass.size else 0.
    floor = max(.20, 2.3*noise)
    # Compare both chroma axes to the same local background so a smooth
    # yellow cast cannot hide a real red arc. Warm dust and light pollution
    # carry positive b* structure alongside a*, unlike Hα.
    local_yellow = (.62*nearby(yellow, fine_sigma)+.38*nearby(yellow, medium_sigma)-
                    nearby(yellow, broad_sigma))
    hue = np.arctan2(local_yellow, np.maximum(local_excess, .01))
    hue_support = _smoothstep((.86-hue)/.47)*_smoothstep((hue+1.23)/.48)
    absolute_hue = np.arctan2(yellow, np.maximum(red, .01))
    hue_support *= .52+.48*_smoothstep((1.09-absolute_hue)/.49)
    chroma = _smoothstep((red-.12)/1.55)
    signal = np.maximum(local_excess-floor, 0)*hue_support*chroma*sky
    return np.minimum(signal, 22).astype(np.float32)


def stretch_halpha(rgb, signal, strength, saturation, hue):
    """Expand measured red chroma and gently lift lightness inside the mask."""
    threshold = .20 + .91*hue/100
    faint = _smoothstep((signal-threshold)/1.42)
    distinct = _smoothstep((signal-threshold-.70)/1.75)
    # Retain a continuous response to weak gas while opening up contrast at
    # intermediate evidence. The bend joins the existing strong response
    # with a continuous slope.
    pivot = 4.45
    t = np.clip(signal/pivot, 0, 1)
    evidence = signal + (6.4*pivot)*t**4*(1-t)**2
    amount = 20*np.tanh(evidence*.249)*(.42*faint+.58*distinct)*strength
    if not np.any(amount > 0):
        return rgb
    lab = cv2.cvtColor(rgb, cv2.COLOR_LRGB2Lab)
    # Already detected emission can have blue alongside its red component.
    # Give that observed magenta more separation without adding a blue cast
    # or boosting neutral and yellow continuum.
    red, yellow = lab[..., 1], lab[..., 2]
    blue_fraction = -yellow/np.maximum(np.hypot(red, yellow), 5.)
    confidence = _smoothstep((blue_fraction-.08)/.15)*_smoothstep((signal-1.8)/1.05)
    lab[..., 0] += amount*.25*(1-_smoothstep((lab[..., 0]-65)/28))
    lab[..., 1] += amount*(.18+1.22*saturation/100)*(1+.34*confidence)
    result = cv2.cvtColor(lab, cv2.COLOR_Lab2LRGB)
    np.copyto(result, rgb, where=(amount <= 0)[..., None])
    return result


def _background(red_excess: np.ndarray, luminosity: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Robust cubic color-baseline fit from dim sky, excluding emission peaks."""
    h, w = red_excess.shape
    samples = []
    for y0 in range(0, h, max(24, h//22)):
        for x0 in range(0, w, max(24, w//30)):
            y1, x1 = min(h, y0+max(24,h//22)), min(w, x0+max(24,w//30))
            good = (sky[y0:y1, x0:x1] > .7) & (luminosity[y0:y1, x0:x1] < .72)
            if np.count_nonzero(good) < 40:
                continue
            value = float(np.percentile(red_excess[y0:y1, x0:x1][good], 34))
            xn, yn = (x0+x1)/w-1, (y0+y1)/h-1
            samples.append((xn, yn, value))
    if len(samples) < 18:
        # No reliable semantic sky: return a neutral baseline; caller's sky
        # scope will still decide whether the result may be applied.
        return cv2.GaussianBlur(red_excess, (0, 0), max(25, min(h, w)*.12))
    points = np.asarray(samples, np.float64)
    x, y, z = points.T
    design = np.stack((np.ones_like(x), x, y, x*x, x*y, y*y, x*x*x, x*x*y, x*y*y, y*y*y), axis=1)
    weight = np.ones(len(z))
    coefficients = np.zeros(design.shape[1])
    for _ in range(4):
        coefficients = np.linalg.lstsq(design*weight[:, None], z*weight, rcond=None)[0]
        error = z-design@coefficients
        scale = max(.002, 1.4826*np.median(np.abs(error-np.median(error))))
        weight = np.clip(scale*2.5/np.maximum(np.abs(error), 1e-6), .1, 1)
        # Positive tile deviations are more likely real emission than baseline.
        weight[error > scale] *= .55
    xx = np.linspace(-1, 1, w, dtype=np.float32)[None, :]
    yy = np.linspace(-1, 1, h, dtype=np.float32)[:, None]
    background = (coefficients[0] + coefficients[1]*xx + coefficients[2]*yy +
                  coefficients[3]*xx*xx + coefficients[4]*xx*yy + coefficients[5]*yy*yy +
                  coefficients[6]*xx**3 + coefficients[7]*xx*xx*yy +
                  coefficients[8]*xx*yy*yy + coefficients[9]*yy**3)
    return background.astype(np.float32)


def _star_halo_mask(rgb: np.ndarray, luminosity: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Mark only bright compact stars, whose broad colored PSF can mimic gas."""
    local = cv2.GaussianBlur(luminosity, (0, 0), 10.0)
    highpass = luminosity-local
    valid = sky > .6
    noise = float(1.4826*np.median(np.abs(highpass[valid]-np.median(highpass[valid])))) if np.any(valid) else .003
    threshold = max(.14, 10*noise)
    seeds = ((highpass > threshold) & (luminosity > .45) & valid).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seeds, 8)
    compact = np.zeros_like(seeds)
    wide = np.zeros_like(seeds)
    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]
        if area <= 25:
            compact[labels == index] = 255
        elif area <= 300:
            wide[labels == index] = 255
    # Strong saturated stars get a larger guard, while faint clustered stars
    # remain measurable as part of the source field.
    bright = ((luminosity > .70) & (highpass > .20) & valid).astype(np.uint8)*255
    ordinary = cv2.dilate(compact, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23)))
    extended = cv2.dilate(wide, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (75, 75)))
    strong = cv2.dilate(bright, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (49, 49)))
    return cv2.max(cv2.max(ordinary, extended), strong)


def _coherent_signal(excess: np.ndarray, luminosity: np.ndarray, sky: np.ndarray,
                     keep: np.ndarray, *, floor_min: float) -> np.ndarray:
    """Extract continuous local color structure after excluding stellar PSFs."""
    h, w = excess.shape
    residual = excess-_background(excess, luminosity, sky)
    smooth_keep = cv2.GaussianBlur(keep, (0, 0), 10.0)
    surrounding = cv2.GaussianBlur(residual*keep, (0, 0), 10.0) / np.maximum(smooth_keep, .05)
    residual = residual*keep + surrounding*(1-keep)
    residual = cv2.medianBlur(residual.astype(np.float32), 5)
    # Subtract airglow/sky cast after replacing stellar PSFs. Doing it first
    # would make false red annuli around negative blue-star residuals.
    residual -= cv2.GaussianBlur(residual, (0, 0), max(28.0, min(h, w)*.075))
    fine = cv2.GaussianBlur(residual, (0, 0), 1.5)
    medium = cv2.GaussianBlur(residual, (0, 0), 4.0)
    broad = cv2.GaussianBlur(residual, (0, 0), 13.0)
    highpass = residual-cv2.GaussianBlur(residual, (0, 0), 5.0)
    valid = sky > .6
    noise = float(1.4826*np.median(np.abs(highpass[valid]-np.median(highpass[valid])))) if np.any(valid) else .003
    floor = max(floor_min, noise*1.6)
    signal = np.maximum(.20*fine+.65*medium+.15*broad-floor, 0)
    support = (signal > max(.0012, floor*.55)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, 8)
    coherent = np.zeros((h, w), np.float32)
    min_area = max(18, round(h*w/80000))
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= min_area:
            coherent[labels == index] = 1
    signal *= cv2.GaussianBlur(coherent, (0, 0), 2.0)
    return signal


def analyze_emission(rgb_small: np.ndarray, sky_weight: np.ndarray, token=None) -> np.ndarray:
    """Return float32 RGB delta (encoded-light 0..1) at analysis resolution.

    Red is measured relative to local green/blue continuum. Smooth background
    color, isolated stars/halos, random red specks and ground are suppressed.
    """
    rgb = np.asarray(rgb_small, np.float32)
    sky = np.asarray(sky_weight, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or sky.shape != rgb.shape[:2]:
        raise ValueError("发射星云分析需要 RGB 图与同尺寸天空权重")
    if not np.isfinite(rgb).all() or not np.isfinite(sky).all():
        raise ValueError("发射星云分析输入存在无效数值")
    h, w = sky.shape
    _check(token)
    if not np.any(sky > .05):
        return np.zeros((h, w, 3), np.float32)
    luminosity = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # The green/blue mean is a local broadband continuum reference, not a
    # spectral-line estimate. The robust surface removes vignette/sky cast.
    excess = rgb[..., 0] - .55*rgb[..., 1] - .45*rgb[..., 2]
    # M42-like broadband structures can carry both red and blue above the
    # green continuum. This independent channel retains their measured wings;
    # neither an orange star (blue deficit) nor a blue star (red deficit)
    # satisfies the minimum of both excesses.
    magenta_excess = np.minimum(rgb[..., 0]-rgb[..., 1], rgb[..., 2]-rgb[..., 1])
    _check(token)
    halo = _star_halo_mask(rgb, luminosity, sky)
    keep = 1-(halo.astype(np.float32)/255)
    signal = _coherent_signal(excess, luminosity, sky, keep, floor_min=.0018)
    _check(token)
    magenta_signal = _coherent_signal(magenta_excess, luminosity, sky, keep, floor_min=.0025)
    # Measured faint red regions get a strong but bounded lift. The added
    # channels retain a warm red hue rather than making blue/magenta halos.
    red_delta = np.minimum(np.maximum(signal*14.0, magenta_signal*5.0), .15)
    output = np.empty((h, w, 3), np.float32)
    output[..., 0] = red_delta
    output[..., 1] = red_delta*.12
    output[..., 2] = red_delta*.035
    # Tree crowns and lit horizon edges often have red chromatic transitions.
    # Keep the measured gas well inside semantic sky; this only attenuates the
    # boundary and never uses a fixed image-height cutoff.
    distance = cv2.distanceTransform((sky > .6).astype(np.uint8), cv2.DIST_L2, 3)
    edge = np.clip((distance-max(8, min(h, w)*.012))/max(18, min(h, w)*.032), 0, 1)
    output *= (sky*edge)[..., None]
    _check(token)
    return output


@dataclass(frozen=True)
class EmissionDetails:
    """Cached photographic evidence for independent reach and color controls."""
    core: np.ndarray  # close, source-measured red/magenta structure
    weak: np.ndarray  # large and faint corroborating source structure
    source_color: np.ndarray  # locally measured RGB residual proportions
    red_support: np.ndarray | None = None
    red_core: np.ndarray | None = None
    red_weak: np.ndarray | None = None


def _star_fill_mask(rgb: np.ndarray, lum: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """Compact bright PSFs only; do not remove dense faint-star fields."""
    return (bright_star_halo(lum, sky, feather=0) > 0).astype(np.uint8)


def _weighted_blur(field: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    weight = valid.astype(np.float32)
    return (cv2.GaussianBlur(field*weight, (0, 0), sigma) /
            np.maximum(cv2.GaussianBlur(weight, (0, 0), sigma), .04))


def _softstep(value):
    x = np.clip(value, 0, 1)
    return x*x*(3-2*x)


def _measured_ridge(color, lum, keep, short):
    """A ridge must have positive chroma and contrast to both local scales."""
    color = cv2.medianBlur(color, 3)
    residual = color-_background(color, lum, keep)
    fine = _weighted_blur(residual, keep, max(1.1, .0025*short))
    medium = _weighted_blur(residual, keep, max(2.5, .006*short))
    flank = _weighted_blur(residual, keep, max(10, .032*short))
    context = _weighted_blur(residual, keep, max(28, .10*short))
    local = .68*fine+.32*medium
    wide_contrast = np.maximum(local-context, 0)
    ridge = np.minimum(local-flank-.23*wide_contrast, local)
    # Estimate grain from the chroma before smoothing. Use a global robust
    # floor and a local floor to protect noisy/underexposed frame regions.
    grain = np.abs(residual-fine)
    sample = grain[keep]
    global_noise = float(np.median(sample))*1.48 if sample.size else 0.
    # Stacked and interpolated frames also have correlated chroma grain. Its
    # variance is larger at ridge scales than the pixel high-pass suggests.
    ridge_sample = ridge[keep]
    ridge_noise = 1.4826*float(np.median(np.abs(ridge_sample-np.median(ridge_sample))))
    local_noise = _weighted_blur(grain, keep, max(8, .027*short))
    floor = np.maximum(max(.00048, .85*global_noise, 1.75*ridge_noise), .72*local_noise)
    return ridge, floor, fine


def _coherent_ridge(ridge, floor, keep, *, resolved_clouds=False):
    """Keep connected evidence, including weak pixels attached to a ridge."""
    candidate = (ridge > floor) & keep
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate.astype(np.uint8), 8)
    if count <= 1:
        return np.zeros_like(ridge)
    short = min(ridge.shape)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    area = stats[:, cv2.CC_STAT_AREA]
    accepted = (span >= max(11, .042*short)) & (area >= max(20, .00015*ridge.size))
    if resolved_clouds:
        cross = np.minimum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
        # A resolved cloud has extent on both axes; it need not reach the
        # length required of a faint filament with much narrower support.
        accepted |= ((cross >= max(8, .007*short)) &
                     (area >= max(38, .000046*ridge.size)))
    accepted[0] = False
    return cv2.GaussianBlur(accepted[labels].astype(np.float32), (0, 0), max(.75, .0018*short))


def _paired_red_cloud(red, sky, visible, star_lum, lum):
    """Measure red cloud ridges independently of the broadband stellar mask."""
    short = min(red.shape)
    distance = cv2.distanceTransform((sky > .65).astype(np.uint8), cv2.DIST_L2, 3)
    interior = _softstep((distance-.07*short)/(.11*short))
    # Work from a robust local red measurement. Reject remaining high
    # compact stellar residuals, rather than erasing broad parts of a nebula
    # because unrelated stars happen to overlap it.
    keep = (interior > .15) & (visible > .65)
    if not np.any(keep):
        return np.zeros_like(red), np.zeros_like(red)
    raw = cv2.medianBlur(red, 5)
    fine = _weighted_blur(raw, keep, max(1.5, .0017*short))
    flank = _weighted_blur(raw, keep, max(8, .021*short))
    wide = _weighted_blur(raw, keep, max(30, .072*short))
    ridge = np.minimum(fine-flank, fine-wide)
    samples = ridge[keep]
    floor = max(.0022, .82*float(np.median(np.abs(samples-np.median(samples)))))
    coherence = _coherent_ridge(ridge, floor, keep, resolved_clouds=True)
    compact = _softstep((star_lum-lum-.31)/.14)*_softstep((star_lum-.80)/.15)
    support = interior*visible*coherence*(1-.7*compact)
    close = .085*np.tanh(np.maximum(ridge-floor, 0)*2.35/.085)*support
    weak = .031*np.tanh(np.maximum(ridge-.66*floor, 0)*1.65/.031)*support
    return close, weak


def analyze_emission_details(rgb_small: np.ndarray, sky_weight: np.ndarray, token=None,
                             starfield_rgb=None) -> EmissionDetails:
    """Extract fine arc and weak extended emission without any spatial template."""
    rgb = np.asarray(rgb_small, np.float32)
    sky = np.asarray(sky_weight, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or sky.shape != rgb.shape[:2]:
        raise ValueError("发射星云分析需要 RGB 图与同尺寸天空权重")
    h, w = sky.shape
    zeros = np.zeros((h, w), np.float32)
    if not np.any(sky > .05):
        return EmissionDetails(zeros, zeros.copy(), np.ones((h, w, 3), np.float32))
    _check(token)
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    red = rgb[..., 0]-.55*rgb[..., 1]-.45*rgb[..., 2]
    magenta = np.minimum(rgb[..., 0]-rgb[..., 1], rgb[..., 2]-rgb[..., 1])
    valid = sky > .65
    starfield = rgb if starfield_rgb is None else np.asarray(starfield_rgb, np.float32)
    if starfield.shape != rgb.shape:
        raise ValueError("原星场尺寸与去星底图不一致")
    star_lum = cv2.cvtColor(starfield, cv2.COLOR_RGB2GRAY)
    if starfield_rgb is not None and not np.array_equal(rgb, starfield):
        # Many faint stars over a bright nebula can look like one enormous
        # source halo. Seed the guard from actual separated stellar contrast.
        mask = paired_halo(star_lum, lum, sky) > 0
    else:
        mask = _star_fill_mask(starfield, star_lum, sky) > 0
    # The red/green ratio grows unstable where the source is near black.
    # Retain confidence in the actual visible continuum, including dim sky.
    visible = _softstep((cv2.medianBlur(lum, 5)-.062)/.09)
    keep = valid & ~mask & (visible > .5)
    if np.count_nonzero(keep) < max(16, .005*keep.size):
        return EmissionDetails(zeros, zeros.copy(), np.ones((h, w, 3), np.float32))
    _check(token)
    short = min(h, w)
    ridge, floor, measured_red = _measured_ridge(red, lum, keep, short)
    if starfield_rgb is not None:
        core_scale = _weighted_blur(red, keep, max(2, .0035*short))
        flank_scale = _weighted_blur(red, keep, max(11, .028*short))
        wide_scale = _weighted_blur(red, keep, max(30, .076*short))
        local_ridge = np.minimum(core_scale-flank_scale, core_scale-wide_scale)
        ridge = np.maximum(ridge, local_ridge*.90)
    # A separate color guard allows red-only enhancement to reject coherent
    # blue/magenta structure when there is no accompanying red ridge.
    red_support = _softstep((ridge/np.maximum(floor, 1e-6)-.68)/.60)
    magenta_ridge, magenta_floor, _ = _measured_ridge(magenta, lum, keep, short)
    _check(token)
    # A measured magenta cloud can have weak R-G/B contrast. Retain its
    # independent color evidence while avoiding the warm halo of an orange star.
    ridge = np.maximum(ridge, .80*magenta_ridge)
    floor = np.maximum(floor, .65*magenta_floor)
    neighborhoods = _coherent_ridge(ridge, floor, keep)
    point_guard = _softstep(cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 3)/max(2.5, .005*short))
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    edge = _softstep((distance-max(6, .018*short))/max(12, .044*short))
    evidence = sky*edge*point_guard*neighborhoods*visible
    core_raw = np.maximum(ridge-1.55*floor, 0)
    # Reach can bring up a recorded faint continuation. Both terms still
    # require each pixel to clear its own signed color contrast floor.
    weak_raw = np.maximum(ridge-.86*floor, 0)
    core = .095*np.tanh(core_raw*8/.095)*evidence
    weak = .035*np.tanh(weak_raw*4/.035)*evidence
    # The same narrow spatial support measures the relative red and blue
    # excesses. Neutral broadband contrast is excluded from the tint vector.
    blue = rgb[..., 2]-rgb[..., 1]
    measured_blue = _weighted_blur(blue, keep, max(1.7, .004*short)) - _weighted_blur(blue, keep, max(10, .032*short))
    red_color = np.maximum(np.maximum(measured_red, ridge), 0)
    blue_color = np.maximum(measured_blue, 0)
    reference = np.maximum(np.maximum(red_color, blue_color), .0004)
    color = np.clip(cv2.merge((red_color/reference, np.full_like(ridge, .09), blue_color/reference)), .04, 1.)
    red_core = red_weak = None
    if starfield_rgb is not None:
        red_core, red_weak = _paired_red_cloud(red, sky, visible, star_lum, lum)
        red_core.flags.writeable = red_weak.flags.writeable = False
    for field in (core, weak, color, red_support):
        field.flags.writeable = False
    _check(token)
    return EmissionDetails(core, weak, color, red_support, red_core, red_weak)
