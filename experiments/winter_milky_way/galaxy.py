"""Broadband Milky Way evidence from source pixels, with no spatial template."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
try:
    from .signal_protection import bright_star_halo, paired_halo
except ImportError:
    from signal_protection import bright_star_halo, paired_halo


_LUMA = np.array([[.2126, .7152, .0722]], np.float32)


def stretch_linear_structure(rgb, broad, detail, dust, weight, broad_amount, detail_amount):
    """Apply measured clarity and a midtone S curve through a common Y ratio."""
    luma = cv2.transform(rgb, _LUMA)
    # Compress the signed structure gains before they can lift the sky floor
    # or make the bottom of a dark dust lane featureless.
    wide = np.tanh(broad/.039)*broad_amount
    medium = np.tanh(detail/.030)*detail_amount
    trough = np.tanh(dust/.030)*detail_amount
    selected = _smoothstep((broad+detail+dust)/.045)
    mid = luma/(luma+.035)
    shoulder = 4*mid*(1-mid)
    curve = (2*mid-1)*shoulder*selected * .12*detail_amount
    broad_ev = weight*1.11*wide*shoulder
    detail_ev = weight*(shoulder*(.68*medium-.39*trough)+curve)
    broad_rgb = rgb*np.exp2(broad_ev)[..., None]
    return broad_rgb, broad_rgb*np.exp2(detail_ev)[..., None]


@dataclass(frozen=True)
class GalaxyFeatures:
    diffuse: np.ndarray  # positive source-measured encoded-light excess
    starfield: np.ndarray  # broad normalized density of compact real peaks
    tint: np.ndarray  # local source RGB/luminance ratio
    background: np.ndarray  # fitted low-frequency illumination
    starless: np.ndarray  # point-suppressed source luminance
    broad: np.ndarray | None = None
    detail: np.ndarray | None = None
    dust: np.ndarray | None = None  # positive amplitude of measured negative detail
    band_support: np.ndarray | None = None  # coherent stellar continuum away from the skyline
    depth: np.ndarray | None = None  # mesoscopic troughs within the measured stellar band


def _smoothstep(value):
    x = np.clip(value, 0, 1)
    return x*x*(3-2*x)


def _blur_valid(field, valid, sigma):
    support = valid.astype(np.float32)
    numerator = cv2.GaussianBlur(field*support, (0, 0), sigma)
    denominator = cv2.GaussianBlur(support, (0, 0), sigma)
    return numerator/np.maximum(denominator, .03)


def _remove_bright_star_wings(starless, mask):
    """Fill only compact bright PSFs from their surrounding measured sky."""
    if not np.any(mask):
        return starless
    weight = (1-mask).astype(np.float32)
    filled = cv2.GaussianBlur(starless*weight, (0, 0), 22) / np.maximum(cv2.GaussianBlur(weight, (0, 0), 22), .05)
    return np.where(mask > 0, .55*filled+.45*starless, starless).astype(np.float32)


def _fit_illumination(starless, valid, token=None):
    """Robust quadratic sky fit using many local medians, not galaxy pixels."""
    h, w = starless.shape
    rows, targets, weights = [], [], []
    ys = np.linspace(0, h, 27, dtype=int)
    xs = np.linspace(0, w, 37, dtype=int)
    for j in range(len(ys)-1):
        if token is not None:
            token.raise_if_cancelled()
        for i in range(len(xs)-1):
            y0, y1, x0, x1 = ys[j], ys[j+1], xs[i], xs[i+1]
            selection = valid[y0:y1, x0:x1]
            coverage = float(selection.mean()) if selection.size else 0
            if coverage < .75:
                continue
            values = starless[y0:y1, x0:x1][selection]
            if values.size < 16:
                continue
            x, y = (x0+x1)/(2*w)*2-1, (y0+y1)/(2*h)*2-1
            rows.append((1, x, y, x*x, x*y, y*y))
            targets.append(float(np.median(values)))
            weights.append(coverage)
    if len(rows) < 30:
        return cv2.GaussianBlur(starless, (0, 0), max(20, min(h, w)*.23))
    design = np.asarray(rows, np.float64)
    target = np.asarray(targets, np.float64)
    base_weight = np.asarray(weights, np.float64)
    weight = base_weight.copy()
    coefficients = np.zeros(6, np.float64)
    for _ in range(5):
        root = np.sqrt(weight)
        coefficients = np.linalg.lstsq(design*root[:, None], target*root, rcond=None)[0]
        residual = target-design@coefficients
        median = np.median(residual)
        spread = max(.001, 1.4826*np.median(np.abs(residual-median)))
        # Positive broad glow is more likely galaxy/light pollution than the
        # lower illumination envelope; avoid fitting it away wholesale.
        excess = np.maximum(residual-median, 0)
        weight = base_weight/(1+(excess/(2.5*spread))**2)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    x, y = xx/max(1, w-1)*2-1, yy/max(1, h-1)*2-1
    background = (coefficients[0]+coefficients[1]*x+coefficients[2]*y+
                  coefficients[3]*x*x+coefficients[4]*x*y+coefficients[5]*y*y)
    return np.maximum(background, .002).astype(np.float32)


def _dust_lanes(residual, luma, valid, interior, occlusion, density):
    """Keep supported local troughs in the observed broadband continuum."""
    height, width = residual.shape
    short = min(height, width)
    keep = valid & (occlusion < .5)
    near = _blur_valid(residual, keep, max(1.2, .003*short))
    flank = _blur_valid(residual, keep, max(5, .024*short))
    context = _blur_valid(residual, keep, max(16, .068*short))
    wide_deficit = np.maximum(context-near, 0)
    # Smooth illumination has a similar curvature at both scales. The
    # narrower flank comparison rejects its broad shoulders and sky domes.
    # A lane can be darker than both adjacent clouds and still brighter than
    # sky farther away. Only the local deficit is required to be positive.
    deficit = flank-near-.19*wide_deficit
    # A high-pass filter also has a negative lobe just outside a bright band.
    # Demand measured brighter flanks in opposing directions to reject it.
    radius = max(5, round(.017*short))
    diagonal = round(radius/np.sqrt(2))
    padded = cv2.copyMakeBorder(near, radius, radius, radius, radius, cv2.BORDER_REFLECT_101)
    two_flanks = np.zeros_like(near)
    for dx, dy in ((radius, 0), (0, radius), (diagonal, diagonal), (-diagonal, diagonal)):
        left = padded[radius+dy:radius+dy+height, radius+dx:radius+dx+width]
        right = padded[radius-dy:radius-dy+height, radius-dx:radius-dx+width]
        two_flanks = np.maximum(two_flanks, np.minimum(left, right)-near)
    deficit = np.minimum(deficit, two_flanks)
    grain = (luma-cv2.medianBlur(luma, 5))[keep]
    noise = float(1.4826*np.median(np.abs(grain-np.median(grain)))) if grain.size else 0.
    floor = max(.0008, noise*.6)
    interior = interior*keep
    seed = (deficit > floor*1.4) & (interior > .85)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), 8)
    long_side = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    short_side = np.maximum(1, np.minimum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]))
    area = stats[:, cv2.CC_STAT_AREA]
    supported = ((long_side >= max(11, .035*short)) & (area >= max(20, .0002*residual.size)) &
                 ((long_side >= 1.5*short_side) | (area < .57*long_side*short_side)))
    supported[0] = False
    if count == 1 or not supported.any():
        return np.zeros_like(residual)
    coherence = cv2.GaussianBlur(supported[labels].astype(np.float32), (0, 0), max(1., .003*short))
    return np.clip(np.maximum(deficit-floor, 0)*coherence*interior*(.72+.4*density), 0, .045)


def analyze_galaxy(rgb_small: np.ndarray, sky_weight: np.ndarray, token=None,
                   starfield_rgb=None) -> GalaxyFeatures:
    """Extract continuous light and star-group evidence once for slider reuse.

    Inputs are sRGB float32 0..1 and a semantic sky soft weight at the same
    resolution.  A flat/noisy sky is inert; no fixed Milky Way coordinates.
    """
    rgb = np.asarray(rgb_small, np.float32)
    sky = np.asarray(sky_weight, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != sky.shape:
        raise ValueError("银河输入与天空权重尺寸不一致")
    h, w = sky.shape
    # Base the galaxy luminance on the green/blue continuum so a red gas
    # arc cannot brighten via both controls. Cap blue-only departures from
    # the broad color balance as well to avoid doubling magenta knots.
    color_valid = sky > .7
    blue_offset = _blur_valid(rgb[..., 2]-rgb[..., 1], color_valid, max(18, .12*min(h, w)))
    blue_continuum = np.minimum(rgb[..., 2], rgb[..., 1]+blue_offset+.0015)
    luma = .8*rgb[..., 1]+.2*blue_continuum
    luma_weights = np.array([[.2126, .7152, .0722]], np.float32)
    point_rgb = rgb if starfield_rgb is None else np.asarray(starfield_rgb, np.float32)
    if point_rgb.shape != rgb.shape:
        raise ValueError("原星场尺寸与去星底图不一致")
    point_luma = cv2.transform(point_rgb, luma_weights).reshape(h, w)
    continuum_luma = cv2.transform(rgb, luma_weights).reshape(h, w)
    paired = starfield_rgb is not None and not np.array_equal(rgb, point_rgb)
    star_occlusion = (paired_halo(point_luma, continuum_luma, sky) if paired
                      else bright_star_halo(point_luma, sky, feather=0))
    starless = cv2.GaussianBlur(cv2.medianBlur(luma, 5), (0, 0), 3)
    starless = _remove_bright_star_wings(starless, star_occlusion > 0)
    valid = sky > .9
    if valid.sum() < max(128, h*w*.02):
        zeros = np.zeros((h, w), np.float32)
        tint = np.ones((h, w, 3), np.float32)
        return GalaxyFeatures(zeros, zeros, tint, starless.copy(), starless, zeros, zeros, zeros, zeros, zeros)
    median_sky = float(np.median(starless[valid]))
    valid &= starless > max(.003, median_sky*.32)
    # A dynamic distance from the actual skyline avoids using tree silhouettes
    # and ground as point-source evidence; no fixed image-height crop.
    distance = cv2.distanceTransform(valid.astype(np.uint8), cv2.DIST_L2, 3)
    interior = _smoothstep((distance-.003*min(h, w))/(max(3, .022*min(h, w))))
    # The preserved source star field can locate a broadband stellar band;
    # all light and color that will actually be changed comes from starless.
    points = point_luma-continuum_luma if paired else point_luma
    highpass = points-cv2.GaussianBlur(points, (0, 0), 2.1)
    local_noise = cv2.GaussianBlur(np.abs(highpass), (0, 0), 20)
    noise_floor = max(.0007, float(np.median(local_noise[valid]))*.65)
    maxima = highpass >= cv2.dilate(highpass, np.ones((3, 3), np.uint8))
    point_threshold = np.maximum(.008, local_noise*(1.7 if paired else 3.2))
    peaks = (maxima & (highpass > point_threshold)).astype(np.float32)*interior
    peak_fraction = float(peaks.sum()/max(1, interior.sum()))
    if peak_fraction < .001:
        density = np.zeros((h, w), np.float32)
    else:
        density_raw = _blur_valid(peaks, valid, max(16, min(h, w)*.043))
        density_context = _blur_valid(peaks, valid, max(26, min(h, w)*.095))
        reference = float(np.median(density_raw[interior > .9])) if np.any(interior > .9) else 0
        context_reference = float(np.median(density_context[interior > .9])) if np.any(interior > .9) else 0
        local_evidence = _smoothstep((density_raw/max(reference, .0005)-1.03)/.42)
        extended_evidence = _smoothstep((density_context/max(context_reference, .0005)-1.04)/.35)
        # A measured large star group can carry a dim section between local
        # clusters, provided the starless continuum also has positive excess.
        density = np.maximum(local_evidence, extended_evidence*.72).astype(np.float32)*interior
    background_fit = valid & (interior > .25) & (density < .55)
    background = _fit_illumination(starless, background_fit, token)
    if token is not None:
        token.raise_if_cancelled()
    residual = starless-background
    # Broadband glow and diffuse knots are measured relative to the fitted
    # illumination after screening out the concentrated stellar population.
    broad = _blur_valid(residual, valid, max(14, min(h, w)*.055))
    meso = (_blur_valid(residual, valid, max(5, min(h, w)*.012)) -
            _blur_valid(residual, valid, max(20, min(h, w)*.085)))
    # Broad residual alone can be skyglow; require source star-group evidence
    # for most of its gain.  Small emission knots retain a modest independent
    # path so red nebulae with few resolved stars are not silently erased.
    broad_positive = np.maximum(broad-max(.0012, noise_floor*.55), 0)
    meso_positive = np.maximum(meso-max(.0008, noise_floor*.38), 0)
    # The broad term identifies the region; mesoscopic source variations carry
    # most of the visible texture.  This avoids a uniform gray cloud.
    broad_component = broad_positive*(.06+.62*density)
    detail_component = meso_positive*(.50+1.70*density)
    # A bright horizon without extra resolved stars is scattered illumination.
    # Real emission without stars is handled by the independent color channel.
    gx = cv2.Sobel(background, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(background, cv2.CV_32F, 0, 1, ksize=3)
    background_gradient = cv2.magnitude(gx, gy)
    reference = max(1e-6, float(np.median(background_gradient[interior > .5]))) if np.any(interior > .5) else 1e-6
    illumination_gate = 1-_smoothstep((background_gradient/reference-1.2)/1.2)
    confidence = interior*(.32+.68*_smoothstep(density/.35))*(.25+.75*np.maximum(density, illumination_gate))
    broad_component = np.clip(broad_component*confidence, 0, .08).astype(np.float32)
    detail_component = np.clip(detail_component*confidence, 0, .08).astype(np.float32)
    # Stars occlude the continuum evidence beneath their measured PSFs. Only
    # interpolate that small occluded area from neighboring observed diffuse
    # signal, so a band does not acquire black circular holes at bright stars.
    if np.any(star_occlusion):
        unoccluded = (star_occlusion < .5) & valid
        radius = max(8, min(h, w)*.014)
        for component in (broad_component, detail_component):
            filled = _blur_valid(component, unoccluded, radius)
            component[:] = component*(1-star_occlusion)+filled*star_occlusion
    # Darkening requires actual band light and distance from protected ground.
    # Star over-density corroborates a dim section of the band, while a
    # strongly measured broad excess can qualify even with few visible stars.
    short = min(h, w)
    sky_interior = _smoothstep((distance-.09*short)/(.10*short))
    band_light = _smoothstep((broad_positive-max(.0007, .26*noise_floor))/.005)
    band_support = sky_interior*np.maximum(band_light*(.92+.08*density), _smoothstep((density-.52)/.34))
    lane_occlusion = (paired_halo(point_luma, continuum_luma, sky, sample_fit=True)
                      if paired else star_occlusion)
    dust = _dust_lanes(cv2.medianBlur(luma, 3)-background, luma, valid, interior, lane_occlusion, density)
    # Broader recorded troughs do not always have a single connected core.
    # Require a good stellar-band measurement and substrate at both flanks,
    # then compare at matched scales, away from the low-frequency sky surface.
    meso_floor = max(.0008, noise_floor*.26)
    small_dust = _blur_valid(residual, valid, max(2, .0022*short))
    flank_dust = _blur_valid(residual, valid, max(7, .017*short))
    wide_dust = _blur_valid(residual, valid, max(18, .058*short))
    meso_dark = np.maximum(flank_dust-small_dust-.17*np.maximum(wide_dust-small_dust, 0)-meso_floor, 0)
    # Broader depressions count only across an observed stellar concentration.
    dust = np.maximum(dust, np.minimum(meso_dark, .025)*_smoothstep((density-.28)/.48)*(1-lane_occlusion))
    dust *= band_support
    # Preserve the shape of deeper recorded foreground dust within the
    # stellar band. The paired density is a broad location cue only; small
    # scale contrast comes from the median-filtered starless continuum.
    dust_source = cv2.medianBlur(luma, 5)-background
    dust_near = _blur_valid(dust_source, valid, max(2.5, .003*short))
    dust_flank = _blur_valid(dust_source, valid, max(10, .025*short))
    dust_context = _blur_valid(dust_source, valid, max(20, .064*short))
    deficit = dust_flank-dust_near-.12*np.maximum(dust_context-dust_near, 0)
    band_density = _blur_valid(density, valid, max(5, .027*short))
    depth_gate = _smoothstep((band_density-.35)/.37)*sky_interior
    depth = .028*np.tanh(np.maximum(deficit-max(.0014, .30*noise_floor), 0)/.028)*depth_gate
    diffuse = np.clip(broad_component+detail_component, 0, .08).astype(np.float32)
    red_offset = _blur_valid(rgb[..., 0]-luma, color_valid, max(18, .12*min(h, w)))
    continuum_rgb = cv2.merge((np.minimum(rgb[..., 0], luma+red_offset+.0015), rgb[..., 1], blue_continuum))
    local_rgb = cv2.GaussianBlur(continuum_rgb, (0, 0), 18)
    local_luma = cv2.transform(local_rgb, luma_weights)[..., None]
    tint = np.clip(local_rgb/np.maximum(local_luma, .025), .72, 1.28).astype(np.float32)
    for field in (diffuse, density, tint, background, starless, broad_component, detail_component, dust, band_support, depth):
        field.flags.writeable = False
    return GalaxyFeatures(diffuse, density, tint, background, starless, broad_component, detail_component,
                          dust, band_support, depth)
