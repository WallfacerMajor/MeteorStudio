"""Adjustable, photographic winter Milky Way enhancement experiment.

All RGB arrays are sRGB-encoded uint16.  The model contains only measured,
low-resolution image structure; rendering never inserts synthetic stars or bands.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import json
import uuid

import cv2
import numpy as np
import tifffile
from PIL import ImageCms

from star_reduction import STAR_REDUCE_HALO, reduce_stars_array
from white_balance import decode_srgb, encode_srgb, read_source
try:
    from .galaxy import analyze_galaxy, stretch_linear_structure
    from .emission import analyze_emission, analyze_emission_details, halpha_evidence, stretch_halpha
    from .paired_star_reduction import PAIRED_STAR_HALO, reduce_paired_stars
    from .stellar_glow import analyze_stellar_glow
    from .signal_protection import bright_star_halo, paired_halo
    from .sky_balance import (DEFAULT_LP_GRADIENT, analyze_sky_balance, correct_sky_balance,
                              locate_lp_gradient, lp_gradient_gains, lp_gradient_weight, validate_lp_gradient)
    from .star_layers import separate_stars
except ImportError:  # app.py also launches this module from its own directory
    from galaxy import analyze_galaxy, stretch_linear_structure
    from emission import analyze_emission, analyze_emission_details, halpha_evidence, stretch_halpha
    from paired_star_reduction import PAIRED_STAR_HALO, reduce_paired_stars
    from stellar_glow import analyze_stellar_glow
    from signal_protection import bright_star_halo, paired_halo
    from sky_balance import (DEFAULT_LP_GRADIENT, analyze_sky_balance, correct_sky_balance,
                             locate_lp_gradient, lp_gradient_gains, lp_gradient_weight, validate_lp_gradient)
    from star_layers import separate_stars


DEFAULT_SETTINGS = dict(strength=75, band=0, dust=0, color=0, galaxy=70,
                        galaxy_hue=50, galaxy_saturation=50, galaxy_transition=50,
                        galaxy_broad=50, galaxy_detail=50,
                        emission=45, emission_reach=50, emission_hue=55,
                        emission_saturation=50, emission_transition=50,
                        emission_target="#FFFFFF", emission_target_mix=0,
                        stars=50, sky_balance=0, sky_exposure=0, glow_enabled=False, glow=20,
                        protect_sky_shadows=False, emission_red_excess=False,
                        scope="auto", points=[], width=.18, masks=[],
                        lp_gradient=DEFAULT_LP_GRADIENT, ground_blend=0, lp_reblend=0)
PRESETS = {
    "自然": dict(strength=70, band=0, dust=0, color=0, galaxy=58, emission=35, emission_reach=35, emission_hue=55, emission_saturation=45, stars=50, glow_enabled=False, glow=20),
    "立体": dict(strength=88, band=0, dust=0, color=0, galaxy=85, emission=65, emission_reach=55, emission_hue=55, emission_saturation=55, stars=50, glow_enabled=False, glow=20),
    "星云": dict(strength=92, band=0, dust=0, color=0, galaxy=78, emission=100, emission_reach=75, emission_hue=62, emission_saturation=70, stars=50, glow_enabled=False, glow=20),
    "高动态": dict(strength=100, band=0, dust=0, color=0, galaxy=100, emission=100, emission_reach=85, emission_hue=60, emission_saturation=68, stars=50, glow_enabled=False, glow=20),
}
for _preset in PRESETS.values():
    _preset["sky_exposure"] = 80
    for _key in ("galaxy_hue", "galaxy_saturation", "galaxy_transition", "galaxy_broad", "galaxy_detail", "emission_transition", "emission_target_mix"):
        _preset.setdefault(_key, DEFAULT_SETTINGS[_key])


@dataclass(frozen=True)
class SkyScope:
    shape: tuple[int, int]
    analysis_shape: tuple[int, int]
    weight: np.ndarray
    support: np.ndarray
    available: bool
    status: str
    semantic: np.ndarray | None = None


@dataclass(frozen=True)
class FeatureMaps:
    band: np.ndarray
    dust: np.ndarray
    chroma: np.ndarray
    reliability: np.ndarray
    halo: np.ndarray
    star_density: np.ndarray
    noise: float
    galaxy: np.ndarray
    galaxy_starfield: np.ndarray
    galaxy_tint: np.ndarray
    emission: np.ndarray
    stellar_glow: np.ndarray
    galaxy_broad: np.ndarray | None = None
    galaxy_detail: np.ndarray | None = None
    foreground_guard: np.ndarray | None = None
    galaxy_dust: np.ndarray | None = None
    galaxy_depth: np.ndarray | None = None


@dataclass(frozen=True)
class SkyExposureMeter:
    # Rows correspond to evenly spaced sky balance settings from 0 to 100.
    # The second column measures the balanced continuum's peak near each P40.
    references: np.ndarray


@dataclass(frozen=True)
class SkyCorrectionGeometry:
    horizon_y: float | None
    semantic_matte: np.ndarray | None = None
    padded_sky_reference: np.ndarray | None = None
    bright_cutoff_y: float | None = None
    padded_reference_y: float | None = None
    bright_protection_fade: np.ndarray | None = None


@dataclass(frozen=True)
class Model:
    shape: tuple[int, int]
    analysis_shape: tuple[int, int]
    sky_available: bool
    status: str
    sky: np.ndarray
    band: np.ndarray
    dust: np.ndarray
    chroma: np.ndarray
    reliability: np.ndarray
    halo: np.ndarray
    star_density: np.ndarray
    noise: float
    galaxy: np.ndarray
    galaxy_starfield: np.ndarray
    galaxy_tint: np.ndarray
    emission: np.ndarray
    stellar_glow: np.ndarray
    emission_core: np.ndarray
    emission_weak: np.ndarray
    emission_source_color: np.ndarray
    starless_analysis: np.ndarray
    starless_native: np.ndarray
    source_native: np.ndarray
    starless_status: str
    galaxy_soft: np.ndarray
    emission_core_soft: np.ndarray
    emission_weak_soft: np.ndarray
    galaxy_broad: np.ndarray | None = None
    galaxy_detail: np.ndarray | None = None
    foreground_guard: np.ndarray | None = None
    sky_balance_field: np.ndarray | None = None
    sky_exposure_p40: float | None = None
    skyline_field: np.ndarray | None = None
    sky_exposure_meter: SkyExposureMeter | None = None
    galaxy_dust: np.ndarray | None = None
    ground_mask: np.ndarray | None = None
    emission_red_support: np.ndarray | None = None
    compact_highlights: np.ndarray | None = None
    galaxy_interior: np.ndarray | None = None
    bright_star_wings: np.ndarray | None = None
    bright_star_background: np.ndarray | None = None
    emission_red_core: np.ndarray | None = None
    emission_red_weak: np.ndarray | None = None
    emission_red_soft: np.ndarray | None = None
    continuum_color: np.ndarray | None = None
    galaxy_depth: np.ndarray | None = None
    sky_correction: SkyCorrectionGeometry | None = None
    lp_endpoints: tuple | None = None
    contact_y: np.ndarray | None = None
    halpha: np.ndarray | None = None
    halpha_soft: np.ndarray | None = None
    darkroom_sky: np.ndarray | None = None
    hard_ground: bool = False
    darkroom_diffuse: np.ndarray | None = None
    darkroom_structure: np.ndarray | None = None
    darkroom_band: np.ndarray | None = None
    darkroom_crown_y: float | None = None
    darkroom_saturated_psfs: np.ndarray | None = None


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def validate(settings):
    data = dict(DEFAULT_SETTINGS)
    if settings:
        data.update(settings)
        # Old saved r3 parameter sets contain only these controls.  Preserve
        # their look until the user explicitly selects an r4 preset/control.
        if (any(key in settings for key in ("band", "dust", "color")) and
                "galaxy" not in settings and "emission" not in settings):
            data["galaxy"] = 0
            data["emission"] = 0
        if ("emission" in settings and not any(key in settings for key in
                ("emission_reach", "emission_hue", "emission_saturation"))):
            data.update(emission_reach=0, emission_hue=0, emission_saturation=50)
    for key in ("strength", "band", "dust", "color", "stars", "galaxy", "emission",
                "galaxy_hue", "galaxy_saturation", "galaxy_transition", "galaxy_broad", "galaxy_detail",
                "emission_reach", "emission_hue", "emission_saturation", "emission_transition", "emission_target_mix",
                "sky_balance", "sky_exposure", "glow", "ground_blend", "lp_reblend"):
        value = float(data[key])
        if not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"{key} 须在 0–100 之间")
        data[key] = value
    data["glow_enabled"] = bool(data["glow_enabled"])
    data["protect_sky_shadows"] = bool(data["protect_sky_shadows"])
    data["emission_red_excess"] = bool(data["emission_red_excess"])
    data["emission_target"] = _hex_color(data["emission_target"])
    data["lp_gradient"] = validate_lp_gradient(data["lp_gradient"])
    version = (settings or {}).get("processing_version", 2 if settings and
                                ("lp_gradient" in settings or "ground_blend" in settings) else 1)
    if version not in (1, 2):
        raise ValueError("不支持的冬季银河处理版本")
    data["processing_version"] = 2 if data["lp_gradient"]["enabled"] or data["ground_blend"] else version
    if data["scope"] not in ("auto", "full"):
        raise ValueError("scope 须为 auto 或 full")
    width = float(data["width"])
    if not np.isfinite(width) or not .005 <= width <= 1:
        raise ValueError("手动银河带宽度无效")
    data["width"] = width
    points = np.asarray(data["points"], dtype=np.float32)
    if points.size:
        if points.ndim != 2 or points.shape[1] != 2 or len(points) > 100 or not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1):
            raise ValueError("银河中心线点须为归一化坐标")
        data["points"] = points.tolist()
    else:
        data["points"] = []
    if not isinstance(data["masks"], list):
        raise ValueError("局部蒙版须为列表")
    for mask in data["masks"]:
        if not isinstance(mask, dict) or mask.get("layer") not in ("galaxy", "emission"):
            raise ValueError("局部蒙版图层无效")
        for key, value in mask.get("values", {}).items():
            if key not in ("strength", "hue", "saturation", "transition", "broad", "detail") or not np.isfinite(float(value)) or not 0 <= float(value) <= 100:
                raise ValueError("局部蒙版参数须在 0–100 之间")
        if "target_color" in mask:
            _hex_color(mask["target_color"])
        if "target_mix" in mask:
            mix = float(mask["target_mix"])
            if not np.isfinite(mix) or not 0 <= mix <= 100:
                raise ValueError("局部目标颜色混合须在 0–100 之间")
    return data


def resolve_lp_gradient(model: Model, lp_gradient=None):
    """Return the actual normalized endpoints used by a preview or export."""
    settings = validate_lp_gradient(lp_gradient)
    if settings["auto"] and model.lp_endpoints is not None:
        settings["start_xy"], settings["end_xy"] = map(list, model.lp_endpoints)
    return settings


def _hex_color(value):
    if not isinstance(value, str) or len(value) != 7 or value[0] != "#" or any(c not in "0123456789abcdefABCDEF" for c in value[1:]):
        raise ValueError("目标颜色须为 #RRGGBB")
    return value.upper()


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x*x*(3-2*x)


_LUMA = np.array([[.2126, .7152, .0722]], np.float32)
_EXPOSURE_TARGET = .22
_DEEP_SKY_TARGET = .205
_LIFT_SHOULDER = float(decode_srgb(.76))


def _analyze_sky_exposure(starless_rgb, peak, scope, features, balance_field, skyline, token):
    """Measure open-sky light after the possible DBE corrections once per image."""
    luma = cv2.transform(starless_rgb, _LUMA)
    diffuse = cv2.medianBlur(luma, 5)
    short_side = min(scope.analysis_shape)
    distance = cv2.distanceTransform(scope.support, cv2.DIST_L2, 3)
    open_sky = (scope.weight > .85) & (distance > max(4, .06*short_side))
    # Reject compact peaks still present in the continuum. The enhancement
    # halo guard intentionally covers much wider PSF wings and can reject an
    # entire bright star field, which would bias this measurement toward dark.
    open_sky &= ((luma-diffuse < .035) & (features.foreground_guard < .1) &
                 (diffuse > .005) & (peak < .94))
    if np.count_nonzero(open_sky) < max(32, .003*diffuse.size):
        return None
    # Subsample a common lattice so all settings use the same sky pixels.
    # Keep the meter compact regardless of the viewport or export tile size.
    stride = max(1, int(np.ceil(max(scope.analysis_shape)/192)))
    grid = np.s_[::stride, ::stride]
    selected = open_sky[grid]
    if np.count_nonzero(selected) < 32:
        grid, selected = np.s_[:, :], open_sky
    continuum = (starless_rgb[grid][selected])[:, None, :]
    support = _balance_meter_support(scope.weight[grid][selected, None],
                                     skyline[grid][selected, None, :] if skyline is not None else None)
    field_samples = None if balance_field is None else balance_field[grid][selected, None, :]
    levels = (0.,) if field_samples is None else np.linspace(0., 1., 11)
    references = []
    for level in levels:
        _check(token)
        balanced = correct_sky_balance(continuum, field_samples, support, level) if level else continuum
        linear_y = cv2.transform(decode_srgb(balanced), _LUMA).ravel()
        samples_peak = balanced.max(axis=2).ravel()
        low, measured, high = np.percentile(linear_y, (35, 40, 45))
        near_reference = (linear_y >= low) & (linear_y <= high)
        # A percentile can fall between adjacent values even in the bounded
        # sample; select a nearest observation in that case.
        typical_peak = (np.median(samples_peak[near_reference]) if np.any(near_reference)
                        else samples_peak[np.argmin(np.abs(linear_y-measured))])
        references.append((float(encode_srgb(measured)), typical_peak))
    references = np.asarray(references)
    references.flags.writeable = False
    return SkyExposureMeter(references)


def _analyze_skyline(starless_rgb, scope, features, *, padded_matte=False):
    """Keep the V4 open-sky exposure and color calibration weights."""
    if np.all(scope.support) or not np.any(scope.support):
        return None
    luma = cv2.transform(starless_rgb, _LUMA)
    diffuse = cv2.medianBlur(luma, 5)
    short_side = min(scope.analysis_shape)
    # Fill only tiny segmentation holes. A source-luma guide distinguishes a
    # dark twig from sky within this narrow band at render time.
    radius = max(1, round(.004*short_side))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1))
    closed = cv2.morphologyEx(scope.support, cv2.MORPH_CLOSE, kernel)
    # Exclude exterior background, even if it occupies a few border pixels.
    _, labels, stats, _ = cv2.connectedComponentsWithStats(1-scope.support, connectivity=8)
    small_holes = stats[:, cv2.CC_STAT_AREA] <= max(16, (radius*4)**2)
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    small_holes[border] = False
    small_holes[0] = False
    holes = closed & small_holes[labels]
    known_sky = (scope.support | holes).astype(bool)
    distance = cv2.distanceTransform(known_sky.astype(np.uint8), cv2.DIST_L2, 5)
    fast_edge = _smoothstep((distance-.15)/max(1.4, .0025*short_side))
    slow_edge = _smoothstep((distance-.80)/max(4, .020*short_side)) * scope.support
    sigma = max(3, .018*short_side)
    support = scope.weight.copy()
    support *= 1-features.foreground_guard
    coverage = cv2.GaussianBlur(support, (0, 0), sigma)
    reference = cv2.GaussianBlur(diffuse*support, (0, 0), sigma) / np.maximum(coverage, 1e-5)
    # A supplied foreground matte can include a deliberately padded band of
    # visible sky. Spread the change across that horizon so its contour never
    # becomes a bright outline when the open sky is darkened.
    fade_width = .116 if padded_matte else .17
    horizon_fade = _smoothstep((distance-.02*short_side)/(fade_width*short_side))
    fade_sigma = .041 if padded_matte else .048
    horizon_fade = cv2.GaussianBlur(horizon_fade, (0, 0), max(2, fade_sigma*short_side))
    horizon_fade *= _smoothstep(distance/max(3, .04*short_side))
    # Compare nearby bands of measured sky and exterior across the contour.
    # Averaging over both bands stops individual branch pixels from claiming
    # distant open sky and projecting their silhouette into the correction.
    edge_sigma = max(2., .068*short_side)
    exterior = (~known_sky).astype(np.float32)
    edge_coverage = cv2.GaussianBlur(exterior, (0, 0), edge_sigma)
    exterior_luma = cv2.GaussianBlur(luma*exterior, (0, 0), edge_sigma)
    exterior_ratio = exterior_luma/np.maximum(edge_coverage*np.maximum(reference, .012), 1e-8)
    dark_edge = ((1-_smoothstep((exterior_ratio-.39)/.34)) *
                 _smoothstep(edge_coverage/.00004))
    if padded_matte:
        # This matte is deliberately padded into visible airglow. Follow a
        # smooth transition from the padding, independent of individual trees.
        dark_edge.fill(0)
    field = np.stack((fast_edge, slow_edge, reference, horizon_fade, dark_edge), axis=2)
    field.flags.writeable = False
    return field


def _exposure_adjustment(model, settings):
    """Interpolate the cached post-balance meter and solve a linear-light EV."""
    if model.sky_exposure_meter is None:
        return None, 0., .54
    references = model.sky_exposure_meter.references
    index = settings["sky_balance"]*(len(references)-1)/100 if settings["strength"] else 0.
    low = int(index)
    high = min(low+1, len(references)-1)
    p40, peak = references[low] + (index-low)*(references[high]-references[low])
    darkroom = settings["processing_version"] == 2
    shadow_margin = max(.18-p40, 0.)
    bright_margin = max(p40-(.31 if darkroom else .24), 0.)
    shoulder_start = float(np.clip(peak, .54, .86))
    strength = settings["sky_exposure"]/100
    if not strength or not settings["strength"] or shadow_margin+bright_margin == 0:
        return float(p40), 0., shoulder_start
    measured = max(float(decode_srgb(p40)), 1e-5)
    target = (.306 if darkroom and p40 > .31 else
              _DEEP_SKY_TARGET if settings["protect_sky_shadows"] else _EXPOSURE_TARGET)
    ratio = float(decode_srgb(target))/measured
    if ratio > 1:
        shoulder = float(np.clip(decode_srgb(peak)/_LIFT_SHOULDER, 0, 1))
        # Invert the same highlight shoulder used for lifts at render time.
        room = max((1-shoulder)**2 - (ratio-1)*shoulder, 1e-5)
        # Sensor noise and very low signal limit lifts below an ordinary sky.
        max_lift = 2.4*_smoothstep((p40-.025)/.075)
        ev = min(max_lift, np.log2(1+(ratio-1)/room))
    else:
        ev = max(-4., np.log2(ratio))
    ev *= strength * _smoothstep(shadow_margin/.05 + bright_margin/.04)
    return float(p40), float(ev), shoulder_start


def _measure_continuum_color(starless_rgb, scope, balance_field, skyline):
    """Measure the broad chromatic cast of the same DBE-corrected sky."""
    support = _balance_meter_support(scope.weight, skyline)
    balanced = correct_sky_balance(starless_rgb, balance_field, support, .36)
    height, width = scope.analysis_shape
    size = max(4, width//4), max(4, height//4)
    rgb = decode_srgb(cv2.resize(balanced, size, interpolation=cv2.INTER_AREA))
    weight = cv2.resize(support, size, interpolation=cv2.INTER_AREA)
    y = cv2.transform(rgb, _LUMA)
    weight *= _smoothstep((y-.006)/.021)
    sigma = max(2., .055*min(size))
    light = cv2.GaussianBlur(rgb*weight[..., None], (0, 0), sigma)
    y = cv2.transform(light, _LUMA)
    ratios = light/np.maximum(y[..., None], 1e-7)
    reliability = _smoothstep(y/.011)
    gains = 1+(1/np.clip(ratios, .63, 1.52)-1)*reliability[..., None]
    gains.flags.writeable = False
    return gains


def _neutralize_continuum(rgb, gains, scope, level):
    if gains is None:
        return rgb
    linear = decode_srgb(rgb)
    y = cv2.transform(linear, _LUMA)
    weight = scope*_smoothstep((y-.003)/.022)*min(.80, 1.35*level+.22)
    neutralized = linear*(1+(gains-1)*weight[..., None])
    neutralized *= (y/np.maximum(cv2.transform(neutralized, _LUMA), 1e-7))[..., None]
    return np.where((weight > 0)[..., None], encode_srgb(neutralized), rgb)


def sky_exposure_report(model, settings):
    """Original and post-DBE display luma, plus the commanded linear-light EV."""
    data = validate(settings)
    if data["processing_version"] == 2:
        data["sky_balance"] = 0
    post_balance_p40, ev, _ = _exposure_adjustment(model, data)
    return {"sky_p40": model.sky_exposure_p40, "sky_p40_post_balance": post_balance_p40,
            "applied_ev": ev}


def _sky_from_small(small, shape, sky_mask=None, ground_mask=None):
    size = (small.shape[1], small.shape[0])
    if ground_mask is not None:
        # Reject the soft protection band from structure/background analysis.
        # Keep the original matte for native-pixel compositing.
        ground = cv2.resize(ground_mask, size, interpolation=cv2.INTER_AREA)
        segmented = ground <= .06*np.iinfo(ground.dtype).max
        if sky_mask is not None:
            segmented &= cv2.resize(np.asarray(sky_mask, dtype=np.uint8), size,
                                    interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(segmented):
            weight = np.zeros(size[::-1], np.float32)
            support = np.zeros(size[::-1], np.uint8)
            weight.flags.writeable = support.flags.writeable = False
            return SkyScope(shape, size[::-1], weight, support, False, "地景保护蒙版未留出可分析的天空")
    elif sky_mask is None:
        from pretrained_detection import sky_mask as detect_sky
        try:
            segmented = detect_sky(np.right_shift(small, 8).astype(np.uint8))
        except Exception:
            segmented = None
    else:
        segmented = np.asarray(sky_mask)
    semantic = None
    if segmented is not None and segmented.ndim == 2 and np.any(segmented > 0):
        native_binary = (segmented > 0).astype(np.uint8)
        binary = cv2.resize(native_binary, size, interpolation=cv2.INTER_NEAREST)
        if ground_mask is None:
            semantic = native_binary
            semantic.flags.writeable = False
        distance = cv2.distanceTransform(binary, cv2.DIST_L2, 3)
        weight = _smoothstep(distance / max(10, .03*min(size))).astype(np.float32)
        available = True
        status = "使用地景保护蒙版限定天空" if ground_mask is not None else "SkySeg 天空范围可用"
    else:
        weight = np.zeros(size[::-1], np.float32)
        binary = np.ones(size[::-1], np.uint8)
        available, status = False, "SkySeg 未给出天空；自动范围不增强，可手动选择整图"
    weight.flags.writeable = False
    binary.flags.writeable = False
    return SkyScope(shape, size[::-1], weight, binary, available, status, semantic)


def _horizon_baseline(sky, original_height):
    # Use the lowest visible sky in each column, then the lower skyline
    # across the frame. Tall trees only affect the upper skyline percentiles.
    valid = np.any(sky, axis=0) & ~sky[-1].astype(bool)
    if np.count_nonzero(valid) < .15*sky.shape[1]:
        return None
    deepest = sky.shape[0]-1-np.argmax(sky[::-1], axis=0)
    return float(np.percentile(deepest[valid], 90)) * (original_height-1)/(sky.shape[0]-1)


def _ground_contact(scope, ground_mask, small, geometry):
    """Estimate a smooth skyline underneath the fine branches and holes."""
    if not scope.available:
        return None
    h, w = scope.analysis_shape
    if ground_mask is None:
        sky = scope.support > 0
    else:
        resized = cv2.resize(ground_mask, (w, h), interpolation=cv2.INTER_AREA)
        sky = resized < .75*np.iinfo(ground_mask.dtype).max
    count, labels = cv2.connectedComponents(sky.astype(np.uint8), connectivity=8)
    if count > 1:
        top = np.unique(labels[0])
        sky &= np.isin(labels, top[top != 0]) if np.any(top != 0) else sky
    if np.all(sky) or not np.any(sky):
        return None
    deepest = h-1-np.argmax(sky[::-1], axis=0)
    deepest[~np.any(sky, axis=0)] = 0
    reach = .07
    if geometry is not None and geometry.padded_sky_reference is not None and geometry.horizon_y is not None:
        # Recover illuminated sky completely enclosed by branches before
        # measuring contact, so the attenuation cannot end inside the crown.
        radiance = cv2.transform(small.astype(np.float32)/65535, _LUMA)
        expected = cv2.transform(geometry.padded_sky_reference, _LUMA)
        horizon = geometry.horizon_y*(h-1)/(scope.shape[0]-1)
        gaps = ((resized < .992*np.iinfo(ground_mask.dtype).max) &
                (radiance > .74*expected) & (expected > .055) &
                (np.arange(h)[:, None] <= horizon+.012*h))
        valid_gaps = cv2.morphologyEx(gaps.astype(np.uint8), cv2.MORPH_OPEN,
                                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        lower = np.where(np.any(valid_gaps, axis=0), h-1-np.argmax(valid_gaps[::-1], axis=0), 0)
        deepest = np.maximum(deepest, lower)
        reach = .13
    radius = max(2, round(w*reach))
    row = deepest[None, :].astype(np.float32)
    # A thick tree may hide the contact in some columns. Follow adjacent
    # measured sky openings across the whole crown before feathering down.
    envelope = cv2.dilate(row, np.ones((1, 2*radius+1), np.uint8))
    contact = cv2.GaussianBlur(envelope, (2*radius+1, 1), max(1., radius*.45))
    if ground_mask is not None and np.count_nonzero(deepest < .96*h) > .65*w:
        # Fold isolated gaps in a painted ground matte back into the nearby
        # physical contact instead of extending correction to the bottom.
        contact = np.minimum(contact, np.percentile(deepest[deepest < .96*h], 90)+.025*h)
    contact *= (scope.shape[0]-1)/(h-1)
    contact.flags.writeable = False
    return contact


def _darkroom_sky_matte(scope, ground_mask):
    if not scope.available:
        return scope.weight, None
    h, w = scope.analysis_shape
    if ground_mask is None:
        solid = 1-scope.support
    else:
        raw = cv2.resize(ground_mask, (w, h), interpolation=cv2.INTER_AREA)
        solid = (raw >= .66*np.iinfo(ground_mask.dtype).max).astype(np.uint8)
    radius = max(2, round(.013*min(h, w)))
    crown = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1)))
    # Find foreground connected to the base of the frame. Small isolated
    # holes in the semantic sky cannot move the horizontal crown transition.
    _, labels = cv2.connectedComponents(crown, connectivity=8)
    roots = np.unique(labels[-1])
    foreground = np.isin(labels, roots[roots > 0])
    occupied = np.flatnonzero(foreground.sum(axis=1) >= max(2, round(.0025*w)))
    crown_y = float(occupied[0])*(scope.shape[0]-1)/(h-1) if occupied.size else None
    distance = cv2.distanceTransform(1-crown, cv2.DIST_L2, 3)
    weight = _smoothstep(distance/max(4., .016*min(h, w)))
    weight.flags.writeable = False
    return weight, crown_y


def _darkroom_fields(starless, scope, features):
    """Cache sky texture and the slower, wide support for the LP filter."""
    height, width = scope.analysis_shape
    short = min(height, width)
    sky = (scope.weight > .7).astype(np.float32) if scope.available else np.ones((height, width), np.float32)
    y = cv2.transform(decode_srgb(starless), _LUMA)
    # Median rejection followed by a smooth local reference keeps a surviving
    # stellar core out of its own diffuse light estimate.
    median = cv2.medianBlur(y, 5)

    def nearby(value, sigma):
        count = cv2.GaussianBlur(sky, (0, 0), sigma)
        light = cv2.GaussianBlur(value*sky, (0, 0), sigma)
        return light/np.maximum(count, .035)

    sigma = max(14., .020*short)
    # A row reference supplies the diffuse scale where the semantic mask
    # rejects the halo of an entire tree. A low denominator must not turn
    # clear sky in that collar into a bright-peak detection.
    count = cv2.GaussianBlur(sky, (0, 0), sigma)
    row_weight = cv2.GaussianBlur(sky.sum(axis=1, keepdims=True), (1, 0), sigma)
    row_light = cv2.GaussianBlur((median*sky).sum(axis=1, keepdims=True), (1, 0), sigma)
    row_reference = row_light/np.maximum(row_weight, 1.)
    reliability = _smoothstep((count-.10)/.52)
    low = row_reference+(nearby(median, sigma)-row_reference)*reliability
    diffuse = row_reference+(nearby(np.minimum(median, 1.32*low+.003), sigma)-row_reference)*reliability
    detail = nearby(features.galaxy_detail, max(2., .009*short))
    broad = nearby(features.galaxy_broad, max(4., .024*short))
    dust = nearby(np.maximum(features.galaxy_dust, features.galaxy_depth), max(2., .006*short))
    structure = cv2.merge((broad, detail, dust))
    band = nearby(broad+.55*detail+.22*dust, max(3., .06*width))
    measured = band[sky > 0]
    if measured.size:
        floor, high = np.percentile(measured, (45, 98))
        band = _smoothstep((band-float(floor))/max(.003, float(high-floor)))
    else:
        band.fill(0)
    diffuse.flags.writeable = structure.flags.writeable = band.flags.writeable = False
    return diffuse, structure, band


def _bright_cutoff(sky, luma, original_height):
    # A hard, deliberately padded matte can run through continuous bright
    # airglow with usable sky on both sides. This is a frame-wide cutoff,
    # not the dark silhouette of a tree. Only the former needs a fade to 0.
    height, width = sky.shape
    extent = max(3, round(.018*height))
    columns = np.arange(width)
    edge = height-1-np.argmax(sky[::-1], axis=0)
    valid = (edge >= extent) & (edge < height-extent-1) & np.any(sky, axis=0)
    above = luma[np.maximum(edge-extent, 0), columns]
    below = luma[np.minimum(edge+extent, height-1), columns]
    bright = valid & (above > .20) & (np.abs(above-below) < .13*above)
    if np.count_nonzero(bright) < .7*width:
        return None
    return float(edge[bright].min())*(original_height-1)/(height-1)


def _smooth_sky_reference(continuum, evidence, sigma):
    coverage = cv2.GaussianBlur(evidence, (0, 0), sigma)
    light = cv2.GaussianBlur(continuum*evidence[..., None], (0, 0), sigma)
    measured = coverage > .06
    if not np.any(measured):
        return None
    _, labels = cv2.distanceTransformWithLabels((~measured).astype(np.uint8), cv2.DIST_L2, 5,
                                                 labelType=cv2.DIST_LABEL_PIXEL)
    values = np.zeros((labels.max()+1, 3), np.float32)
    values[labels[measured]] = light[measured]/coverage[measured, None]
    return cv2.GaussianBlur(values[labels], (0, 0), sigma*.22)


def _bright_protection_fade(raw, maximum, luma, reference, horizon):
    if horizon is None:
        return None
    y = np.arange(raw.shape[0])[:, None]
    # A wide matte can freeze actual bright holes inside a crown. Preserve
    # those original pixels and roll off around only contiguous bright holes.
    frozen_sky = ((raw >= .98*maximum) & (luma > np.maximum(.32, reference*.79)) &
                  (y < horizon-.025*raw.shape[0]))
    core = cv2.morphologyEx(frozen_sky.astype(np.uint8), cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    if not np.any(core):
        return None
    distance = cv2.distanceTransform(1-core, cv2.DIST_L2, 5)
    keep = _smoothstep(distance/max(7., .023*raw.shape[0]))
    keep = cv2.GaussianBlur(keep, (0, 0), max(1., .0025*raw.shape[0]))
    keep.flags.writeable = False
    return keep


def _sky_correction_geometry(image, small, scope, ground_mask):
    if not scope.available:
        return None
    luma = cv2.transform(small.astype(np.float32)/65535, _LUMA)
    if ground_mask is None:
        # Feather only the inner rim of the supplied semantic raster. Leave
        # small visible gaps open and never grow the mask into foreground.
        sky = scope.semantic.copy()
        cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        surrounded = cv2.filter2D(sky, -1, cross, borderType=cv2.BORDER_CONSTANT) == 4
        isolated_hole = surrounded & (sky == 0)
        if np.any(isolated_hole):
            native = (image if image.shape[:2] == sky.shape else
                      cv2.resize(image, sky.shape[::-1], interpolation=cv2.INTER_AREA))
            native_luma = cv2.transform(native.astype(np.float32)/65535, _LUMA)
            reference = cv2.medianBlur(native_luma, 3)
            # An isolated classification miss can leave one bright sky pixel
            # uncorrected. Dark foreground detail stays outside the mask.
            sky[isolated_hole & (native_luma > .8*reference) & (reference > .035)] = 1
        interior = cv2.erode(sky, cross)
        matte = sky*251+interior*4
        matte.flags.writeable = False
        cutoff = _bright_cutoff(scope.support, luma, scope.shape[0])
        return SkyCorrectionGeometry(_horizon_baseline(sky, scope.shape[0]), matte,
                                     bright_cutoff_y=cutoff)

    maximum = np.iinfo(ground_mask.dtype).max
    raw = cv2.resize(ground_mask, scope.analysis_shape[::-1], interpolation=cv2.INTER_AREA)
    provisional_sky = raw <= .5*maximum
    partial = (raw > .08*maximum) & (raw < .92*maximum)
    width = cv2.distanceTransform(partial.astype(np.uint8), cv2.DIST_L2, 3)
    if np.count_nonzero(partial) < .01*partial.size or width.max() < .008*min(raw.shape):
        cutoff = _bright_cutoff(provisional_sky, luma, scope.shape[0])
        return SkyCorrectionGeometry(_horizon_baseline(provisional_sky, scope.shape[0]),
                                     bright_cutoff_y=cutoff)

    # The branch-stack matte can carry a broad band of partial opacity in
    # otherwise unobstructed sky. Form a smoothly extrapolated sky reference
    # from open sky and optically clear gaps inside that band.
    clean = np.asarray(raw <= .06*maximum, np.float32)
    sigma = max(2., .026*min(raw.shape))
    continuum = cv2.medianBlur(small, 5).astype(np.float32)/65535
    reference = _smooth_sky_reference(continuum, clean, sigma)
    if reference is None:
        return SkyCorrectionGeometry(_horizon_baseline(provisional_sky, scope.shape[0]))
    reference_luma = cv2.transform(reference, _LUMA)
    physical_sky = (raw <= .06*maximum) | ((raw < .98*maximum) & (luma > reference_luma*.75))
    horizon = _horizon_baseline(physical_sky, scope.shape[0])
    horizon_small = horizon*(raw.shape[0]-1)/(scope.shape[0]-1) if horizon is not None else None
    diffuse_luma = cv2.transform(continuum, _LUMA)
    radius = max(2, round(.014*min(raw.shape)))
    envelope = cv2.morphologyEx(diffuse_luma, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius*2+1, radius*2+1)))
    gap = ((raw < .99*maximum) & (diffuse_luma >= .87*reference_luma) &
           (diffuse_luma >= .93*envelope))
    if horizon_small is not None:
        gap &= np.arange(raw.shape[0])[:, None] <= horizon_small
    reference = _smooth_sky_reference(continuum, np.maximum(clean, gap*.78).astype(np.float32), sigma)
    reference.flags.writeable = False
    protection_fade = _bright_protection_fade(raw, maximum, diffuse_luma, cv2.transform(reference, _LUMA), horizon_small)
    first_padded_row = np.flatnonzero(partial.mean(axis=1) > .006)[0]
    return SkyCorrectionGeometry(horizon,
                                 padded_sky_reference=reference,
                                 padded_reference_y=first_padded_row*(scope.shape[0]-1)/(raw.shape[0]-1),
                                 bright_protection_fade=protection_fade)


def analyze_sky(image: np.ndarray, sky_mask=None) -> SkyScope:
    """One reusable semantic sky analysis; explicit masks bypass SkySeg."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16:
        raise ValueError("需要 RGB 16 位原图")
    h, w = image.shape[:2]
    scale = min(1., 1600 / max(h, w))
    size = (max(16, round(w*scale)), max(16, round(h*scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    return _sky_from_small(small, (h, w), sky_mask)


def sky_weight_view(scope: SkyScope, shape, origin=(0, 0), step=1):
    """Sample the cached sky weight in original image coordinates as uint8."""
    return np.rint(np.clip(_sample(scope.weight, scope, shape[:2], origin, step), 0, 1)*255).astype(np.uint8)


def extract_features(image: np.ndarray, scope: SkyScope, token=None, starless_image=None,
                     *, separated_stars=True) -> FeatureMaps:
    """Extract reusable diffuse and point-source evidence with a cached sky scope."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16 or image.shape[:2] not in (scope.shape, scope.analysis_shape):
        raise ValueError("特征输入与天空范围尺寸不一致")
    _check(token)
    small = cv2.resize(image, scope.analysis_shape[::-1], interpolation=cv2.INTER_AREA) if image.shape[:2] != scope.analysis_shape else image
    source_rgb = small.astype(np.float32) / 65535
    rgb = (np.asarray(starless_image, np.float32) if starless_image is not None
           else source_rgb)
    if rgb.shape != source_rgb.shape:
        raise ValueError("去星底图尺寸与原图不一致")
    sky, binary, available = scope.weight, scope.support, scope.available
    lum = cv2.transform(rgb, np.array([[.2126, .7152, .0722]], np.float32)).reshape(rgb.shape[:2])
    # Median removes compact point sources before diffuse decomposition.  A
    # broad sky glow has nearly zero response to the centered 5–43px bands.
    diffuse = cv2.medianBlur(lum, 5)
    support = binary.astype(np.float32)
    def sky_blur(field, sigma):
        weighted = cv2.GaussianBlur(field*support, (0, 0), sigma)
        coverage = cv2.GaussianBlur(support, (0, 0), sigma)
        return weighted/np.maximum(coverage, .01)
    fine = sky_blur(diffuse, 5)
    medium = sky_blur(diffuse, 13)
    broad = sky_blur(diffuse, 43)
    _check(token)
    source_lum = cv2.transform(source_rgb, np.array([[.2126, .7152, .0722]], np.float32)).reshape(rgb.shape[:2])
    highpass = source_lum - cv2.GaussianBlur(source_lum, (0, 0), 2.5)
    noise = float(1.4826 * np.median(np.abs(highpass - np.median(highpass))))
    # Thresholds are in encoded-light units.  Coherent structure must clear
    # the measured noise and an absolute floor; random sky noise stays inert.
    signed = .72*(medium-broad) + .28*(fine-medium)
    # A smooth quadratic illumination field has a nearly constant DoG
    # response.  Remove that slow component before making any local gain.
    signed -= cv2.GaussianBlur(signed, (0, 0), 80)
    band_floor = max(.0006, noise * .16)
    dust_floor = max(.0006, noise * .16)
    local_reference = np.maximum(broad+.025, .035)
    band = np.clip((signed-band_floor) / local_reference, 0, .35).astype(np.float32)
    dust = np.clip((-signed-dust_floor) / local_reference, 0, .35).astype(np.float32)
    # Compact peaks, normalized by *local* high-frequency noise, identify
    # broad star-rich sky without treating an isolated bright star as a band.
    local_noise = cv2.GaussianBlur(np.abs(highpass), (0, 0), 20)
    peak_level = np.maximum(.015, local_noise*3.5)
    maxima = source_lum >= cv2.dilate(source_lum, np.ones((3, 3), np.uint8))
    sky_luma = lum[sky > .8]
    sky_reference = float(np.median(sky_luma)) if sky_luma.size else float(np.median(lum))
    density_valid = (binary > 0) & (diffuse > sky_reference*.52)
    edge_distance = cv2.distanceTransform(density_valid.astype(np.uint8), cv2.DIST_L2, 3)
    density_interior = _smoothstep((edge_distance-.15*min(rgb.shape[:2]))/(.12*min(rgb.shape[:2])))
    points = ((highpass > peak_level) & maxima & (source_lum < .7) & (sky > .995)).astype(np.float32)*density_interior
    density = sky_blur(points, 36)
    interior_values = density[density_interior > .9]
    density_reference = float(np.median(interior_values)) if interior_values.size else 0.
    overdensity = np.clip((density/max(density_reference, .0005)-1.08)/.5, 0, 1).astype(np.float32)
    if points.sum()/max(1, support.sum()) < .001:
        overdensity.fill(0)
    overdensity *= density_interior
    # Star density changes the gain on measured diffuse contrast; it is never
    # added as luminance, so a density map cannot paint a gray ribbon.
    band = np.clip(band*(1+3*overdensity), 0, .4)
    dust = np.clip(dust*(1+1.2*overdensity), 0, .4)
    # Require smooth, spatially persistent signal.  This is continuous, not a
    # binary band detector, and does not assume an orientation or sky position.
    coherent = cv2.GaussianBlur(np.abs(signed), (0, 0), 13)
    reliability = _smoothstep((coherent-max(.0005, noise*.10)) / max(.0015, noise*.3)).astype(np.float32)
    illumination = sky_blur(diffuse, 125)
    gx = cv2.Sobel(illumination, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(illumination, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    gradient_reference = max(1e-6, float(np.median(gradient[sky > .5])) if available and np.any(sky > .5) else float(np.median(gradient)))
    gradient_gate = 1-_smoothstep((gradient/gradient_reference-1.15)/.7)
    reliability *= gradient_gate
    band *= gradient_gate
    reliability = np.maximum(reliability, overdensity*.75*gradient_gate)
    smooth_rgb = cv2.GaussianBlur(rgb*support[..., None], (0, 0), 5) / np.maximum(cv2.GaussianBlur(support, (0, 0), 5)[..., None], .01)
    broad_rgb = cv2.GaussianBlur(rgb*support[..., None], (0, 0), 20) / np.maximum(cv2.GaussianBlur(support, (0, 0), 20)[..., None], .01)
    difference = smooth_rgb-broad_rgb
    difference -= cv2.transform(difference, np.array([[.2126, .7152, .0722]], np.float32))[..., None]
    chroma = np.clip(difference / np.maximum(broad[..., None], .035), -.3, .3).astype(np.float32)
    # Guard the measured PSF wings of isolated bright stars, not just cores.
    # Broad nebulae are excluded by requiring a compact high-pass peak.
    halo = (paired_halo(source_lum, lum, sky, feather=3) if starless_image is not None and separated_stars
            else bright_star_halo(source_lum, sky, feather=11))
    # Source-only dark, fine structure near the measured skyline is likely a
    # branch or silhouette. Smooth edges instead of dimming the whole horizon.
    sky_distance = cv2.distanceTransform((sky > .85).astype(np.uint8), cv2.DIST_L2, 3)
    near_skyline = 1-_smoothstep((sky_distance-3)/max(18, .085*min(rgb.shape[:2])))
    local_source = cv2.GaussianBlur(source_lum, (0, 0), 5)
    dark_detail = _smoothstep((local_source-source_lum)/np.maximum(local_source*.24, .012))
    foreground_guard = np.clip(cv2.GaussianBlur(dark_detail*near_skyline, (0, 0), 2)*.9, 0, .9).astype(np.float32)
    # SkySeg's empty result means "no automatic limit", not "no usable pixels".
    # Keep the cached auto weight at zero, while retaining measured features
    # for a user's explicit full-image or manual-line scope.
    feature_sky = sky if available else np.ones_like(sky)
    galaxy_features = analyze_galaxy(rgb, feature_sky, token, starfield_rgb=source_rgb)
    # The legacy signed-contrast slider needs the same negative evidence and
    # distance gate as the newer measured dust control.
    dust *= galaxy_features.band_support
    emission = analyze_emission(rgb, feature_sky, token)
    glow_continuum = rgb if starless_image is not None and separated_stars else None
    stellar_glow = (analyze_stellar_glow(source_rgb, sky, continuum=glow_continuum)
                    if available else np.zeros_like(source_rgb))
    for arr in (band, dust, chroma, reliability, halo, overdensity, emission, stellar_glow, foreground_guard):
        arr.flags.writeable = False
    return FeatureMaps(band, dust, chroma, reliability, halo, overdensity, noise,
                       galaxy_features.diffuse, galaxy_features.starfield,
                       galaxy_features.tint, emission, stellar_glow,
                       galaxy_features.broad, galaxy_features.detail, foreground_guard,
                       galaxy_features.dust, galaxy_features.depth)


def analyze(image: np.ndarray, token=None, sky_mask=None, starless=None, *, preview_starless=False,
            ground_mask=None, balance_diagnostics=None) -> Model:
    """Analyze once; reusable for any number of parameter or viewport renders."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint16:
        raise ValueError("需要 RGB 16 位原图")
    h, w = image.shape[:2]
    if min(h, w) < 16:
        raise ValueError("图片太小")
    _check(token)
    scale = min(1., 1600 / max(h, w))
    size = (max(16, round(w*scale)), max(16, round(h*scale)))
    small = cv2.resize(image, size, interpolation=cv2.INTER_AREA) if scale < 1 else image
    if ground_mask is not None:
        ground_mask = np.asarray(ground_mask)
        if ground_mask.shape != (h, w) or ground_mask.dtype not in (np.uint8, np.uint16):
            raise ValueError("地景保护蒙版须为与原图同尺寸的单通道 8/16 位图")
        if ground_mask.flags.writeable:
            ground_mask = ground_mask.copy()
            ground_mask.flags.writeable = False
    scope = _sky_from_small(small, (h, w), sky_mask, ground_mask)
    emission_scale = min(1., 2200/max(h, w))
    emission_size = (max(16, round(w*emission_scale)), max(16, round(h*emission_scale)))
    if starless is None:
        starless_native = image
        starless_status = "未启用去星；按原图处理弥散层"
    else:
        starless_native = np.asarray(starless)
        if (starless_native.shape != image.shape or starless_native.dtype != np.uint16):
            raise ValueError("无星底图须与原图同尺寸、RGB 16 位且处于相同色域")
        starless_status = "已导入同尺寸无星底图；原星残差可逆回加"
    emission_small = (cv2.resize(image, emission_size, interpolation=cv2.INTER_AREA)
                      if emission_scale < 1 else image)
    emission_rgb = emission_small.astype(np.float32)/65535
    emission_sky = (cv2.resize(scope.weight, emission_size, interpolation=cv2.INTER_LINEAR)
                    if scope.available else np.ones(emission_size[::-1], np.float32))
    approximate = preview_starless and starless is None
    if approximate:
        continuum = separate_stars(emission_rgb, emission_sky, token).starless
        starless_native = np.rint(continuum*65535).astype(np.uint16)
        del continuum
        starless_small_native = starless_native
        starless_status = "预览使用快速去星估算"
    else:
        starless_small_native = (cv2.resize(starless_native, emission_size, interpolation=cv2.INTER_AREA)
                                 if emission_scale < 1 else starless_native)
    starless_analysis = starless_small_native.astype(np.float32)/65535
    starless_small = cv2.resize(starless_analysis, scope.analysis_shape[::-1], interpolation=cv2.INTER_AREA)
    features = extract_features(small, scope, token, starless_small, separated_stars=approximate or starless is not None)
    emission_details = analyze_emission_details(starless_analysis, emission_sky, token,
                                                starfield_rgb=emission_rgb)
    _check(token)
    balance_field = exposure_meter = skyline_field = continuum_color = lp_endpoints = None
    if scope.available:
        emission_evidence = cv2.resize(emission_details.core+emission_details.weak,
                                       scope.analysis_shape[::-1], interpolation=cv2.INTER_AREA)
        galaxy_evidence = np.maximum(features.galaxy, features.galaxy_dust)
        # Fit around observed wings. The much wider feather used to suppress
        # color enhancement can cover entire constellations of nearby stars.
        source_luma = cv2.transform(small.astype(np.float32)/65535, _LUMA)
        if approximate or starless is not None:
            continuum_luma = cv2.transform(starless_small, _LUMA)
            sampled_halos = paired_halo(source_luma, continuum_luma, scope.weight, sample_fit=True)
        else:
            sampled_halos = bright_star_halo(source_luma, scope.weight, feather=0)
        lp_endpoints = locate_lp_gradient(starless_small, scope.weight, galaxy_evidence,
                                          emission_evidence, halo=sampled_halos,
                                          foreground=features.foreground_guard)
        diagnostics_arg = {"diagnostics": balance_diagnostics} if balance_diagnostics is not None else {}
        balance_field = analyze_sky_balance(starless_small, scope.weight, galaxy_evidence,
                                            np.maximum(features.star_density, features.galaxy_starfield), emission_evidence,
                                            halo=sampled_halos, foreground=features.foreground_guard,
                                            **diagnostics_arg)
        skyline_field = _analyze_skyline(starless_small, scope, features, padded_matte=ground_mask is not None)
        exposure_meter = _analyze_sky_exposure(
            starless_small, small.max(axis=2).astype(np.float32)/65535, scope, features,
            balance_field, skyline_field, token)
        if balance_field is not None:
            continuum_color = _measure_continuum_color(starless_small, scope, balance_field, skyline_field)
    exposure_p40 = float(exposure_meter.references[0, 0]) if exposure_meter is not None else None
    # Even a clipped star can be left partially in the imported continuum.
    # Detect its observed compact peak independently from the separation.
    original_luma = cv2.transform(small.astype(np.float32)/65535, _LUMA)
    surround = cv2.GaussianBlur(original_luma, (0, 0), 14)
    compact_highlights = _smoothstep((original_luma-surround-.045)/.125)
    compact_highlights = cv2.dilate(compact_highlights, np.ones((5, 5), np.uint8))
    interior_distance = cv2.distanceTransform(scope.support, cv2.DIST_L2, 3)
    compact_highlights *= _smoothstep((interior_distance/min(scope.analysis_shape)-.068)/.035)
    resolved_cores = ((small.max(axis=2) >= 65000) & (small.min(axis=2) > 56700) &
                      (original_luma-surround > .18) & (interior_distance > 3.))
    compact_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    resolved_cores = cv2.morphologyEx(resolved_cores.astype(np.uint8), cv2.MORPH_OPEN, compact_kernel)
    # A broad, clipped PSF can remain split in the imported starless layer.
    # Protect its whole center and taper smoothly through the observed wings.
    expanded = cv2.dilate(resolved_cores, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    bright_star_wings = _smoothstep(cv2.GaussianBlur(expanded.astype(np.float32), (0, 0), 4.5)*1.28)
    bright_star_background = None
    if np.any(resolved_cores):
        lit = _smoothstep((original_luma-surround-.08)/.12)
        keep = scope.weight*(1-lit)
        weight = cv2.GaussianBlur(keep, (0, 0), 16.)
        bright_star_background = (cv2.GaussianBlur(starless_small*keep[..., None], (0, 0), 16.) /
                                  np.maximum(weight[..., None], .01))
        bright_star_background.flags.writeable = False
    compact_highlights.flags.writeable = False
    bright_star_wings.flags.writeable = False
    galaxy_interior = _smoothstep((interior_distance/min(scope.analysis_shape)-.10)/.15)
    galaxy_interior.flags.writeable = False
    emission_red_soft = None
    if emission_details.red_core is not None:
        emission_red_soft = cv2.merge((cv2.GaussianBlur(emission_details.red_core, (0, 0), 5),
                                       cv2.GaussianBlur(emission_details.red_weak, (0, 0), 8)))
        emission_red_soft.flags.writeable = False
    effect_sky = scope.weight.copy()
    effect_sky.flags.writeable = False
    halpha = halpha_evidence(starless_small, scope.weight if scope.available else
                            np.ones(scope.analysis_shape, np.float32), features.halo*.84)
    halpha_soft = cv2.GaussianBlur(halpha, (0, 0), max(1.2, min(scope.analysis_shape)*.006))
    halpha.flags.writeable = halpha_soft.flags.writeable = False
    diffuse, structure, lp_band = _darkroom_fields(starless_small, scope, features)
    darkroom_sky, crown_y = _darkroom_sky_matte(scope, ground_mask)
    # Support the full optical wings of observed clipped sources. Both width
    # and confidence taper continuously in original-pixel coordinates.
    psf_radius = max(5, round(.022*min(scope.analysis_shape)))
    clipped_cores = ((small.max(axis=2) >= 65000) & (original_luma-surround > .16) &
                     (interior_distance > 3.)).astype(np.uint8)
    clip_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*psf_radius+1, 2*psf_radius+1))
    spread = cv2.dilate(cv2.morphologyEx(clipped_cores, cv2.MORPH_OPEN, compact_kernel), clip_kernel)
    psf_support = _smoothstep(cv2.GaussianBlur(spread.astype(np.float32), (0, 0),
                                              max(2.5, .33*psf_radius))*1.23)
    psf_support.flags.writeable = False
    _check(token)
    geometry = _sky_correction_geometry(image, small, scope, ground_mask)
    return Model((h, w), scope.analysis_shape, scope.available, scope.status, effect_sky,
                 features.band, features.dust, features.chroma, features.reliability,
                 features.halo, features.star_density, features.noise,
                 features.galaxy, features.galaxy_starfield,
                 features.galaxy_tint, features.emission, features.stellar_glow,
                 emission_details.core, emission_details.weak,
                 emission_details.source_color, starless_analysis,
                 starless_native, image, starless_status,
                 cv2.GaussianBlur(features.galaxy, (0, 0), max(6, .035*min(scope.analysis_shape))),
                 cv2.GaussianBlur(emission_details.core, (0, 0), 5),
                 cv2.GaussianBlur(emission_details.weak, (0, 0), 8),
                 features.galaxy_broad, features.galaxy_detail, features.foreground_guard,
                 balance_field, exposure_p40, skyline_field, exposure_meter, features.galaxy_dust,
                 ground_mask, emission_details.red_support, compact_highlights, galaxy_interior,
                 bright_star_wings, bright_star_background, emission_details.red_core, emission_details.red_weak,
                 emission_red_soft, continuum_color, features.galaxy_depth,
                 geometry, lp_endpoints, _ground_contact(scope, ground_mask, small, geometry), halpha, halpha_soft,
                 darkroom_sky,
                 ground_mask is not None and not np.any((ground_mask > 0) &
                                                         (ground_mask < np.iinfo(ground_mask.dtype).max)),
                 diffuse, structure, lp_band, crown_y, psf_support)


def _sample(field, model, shape, origin, step):
    h, w = shape
    field_h, field_w = field.shape[:2]
    sx = (origin[0] + np.arange(w, dtype=np.float32)*step) * (field_w-1) / max(1, model.shape[1]-1)
    sy = (origin[1] + np.arange(h, dtype=np.float32)*step) * (field_h-1) / max(1, model.shape[0]-1)
    mx, my = np.broadcast_arrays(sx[None, :], sy[:, None])
    return cv2.remap(field, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def mask_view(model: Model, settings, shape, origin=(0, 0), step=1):
    """Return uint8 effective scope mask in original-image coordinates."""
    data = validate(settings)
    h, w = shape[:2]
    if data["scope"] == "auto":
        if not model.sky_available:
            return np.zeros((h, w), np.uint8)
        weight = _sample(model.sky, model, (h, w), origin, step)
    else:
        weight = np.ones((h, w), np.float32)
    points = data["points"]
    if points:
        x = (origin[0]+np.arange(w, dtype=np.float32)*step)[None, :]
        y = (origin[1]+np.arange(h, dtype=np.float32)*step)[:, None]
        radius = data["width"] * min(model.shape) / 2
        distance2 = np.full((h, w), np.inf, np.float32)
        pixels = np.asarray(points, np.float32) * [max(1, model.shape[1]-1), max(1, model.shape[0]-1)]
        pairs = zip(pixels[:-1], pixels[1:]) if len(pixels) > 1 else [(pixels[0], pixels[0])]
        for a, b in pairs:
            vx, vy = b-a
            t = np.clip(((x-a[0])*vx+(y-a[1])*vy)/max(1e-8, vx*vx+vy*vy), 0, 1)
            d2 = (x-a[0]-t*vx)**2+(y-a[1]-t*vy)**2
            np.minimum(distance2, d2, out=distance2)
        distance = np.sqrt(distance2)
        # Center is flat; outer 35% of radius fades continuously.
        weight *= _smoothstep((radius-distance)/max(1, radius*.35))
    return np.rint(np.clip(weight, 0, 1)*255).astype(np.uint8)


def ground_weight_view(ground_mask, model: Model, shape, origin=(0, 0), step=1):
    """White ground is protected, gray fades; accepts full image or crop mask."""
    ground_mask = model.ground_mask if ground_mask is None else ground_mask
    if ground_mask is None:
        return None
    mask = np.asarray(ground_mask)
    if mask.ndim != 2 or mask.dtype not in (np.uint8, np.uint16):
        raise ValueError("地景蒙版须为单通道 8/16 位图")
    if mask.shape == model.shape:
        if mask.shape == shape[:2] and origin == (0, 0) and step == 1:
            sampled = mask
        else:
            yy = origin[1]+np.arange(shape[0], dtype=np.float32)*step
            xx = origin[0]+np.arange(shape[1], dtype=np.float32)*step
            mx, my = np.broadcast_arrays(xx[None, :], yy[:, None])
            sampled = cv2.remap(mask, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    elif mask.shape == tuple(shape[:2]):
        sampled = mask
    else:
        raise ValueError("地景蒙版尺寸须与原图或当前画幅一致")
    return sampled.astype(np.float32) / np.iinfo(mask.dtype).max


def _layer_controls(model, data, layer, shape, origin, step, ground_mask=None):
    """Resolve independent layer scope and ordered local absolute overrides."""
    h, w = shape
    base = data[layer]
    keys = ("strength", "hue", "saturation", "transition") + (("broad", "detail") if layer == "galaxy" else ())
    values = {key: np.full(shape, data[f"{layer}_{key}"] if key != "strength" else base,
                           np.float32) for key in keys}
    if layer == "emission":
        values["target_mix"] = np.full(shape, data["emission_target_mix"], np.float32)
        target = _target_rgb(data["emission_target"])
        values["target_rgb"] = np.broadcast_to(target, (*shape, 3)).copy()
    if data["scope"] == "auto":
        scope = (_sample(model.sky, model, shape, origin, step) if model.sky_available
                 else np.zeros(shape, np.float32))
    else:
        scope = np.ones(shape, np.float32)
    # The old manually drawn centerline is a galaxy-selection tool only.
    if layer == "galaxy" and data["points"]:
        scope *= mask_view(model, {**data, "scope": "full"}, shape, origin, step).astype(np.float32)/255
    for mask in data["masks"]:
        if not mask.get("enabled", True) or mask["layer"] != layer:
            continue
        try:
            from .region_masks import rasterize
        except ImportError:
            from region_masks import rasterize
        alpha = np.clip(rasterize(mask, shape, origin=origin, step=step), 0, 1)
        overrides = mask.get("values", {})
        for key, field in values.items():
            if key == "target_rgb":
                if "target_color" in mask:
                    target = _target_rgb(mask["target_color"])
                    field *= 1-alpha[..., None]
                    field += target*alpha[..., None]
                continue
            if key in overrides:
                field *= 1-alpha
                field += float(overrides[key])*alpha
        if layer == "emission" and "target_mix" in mask:
            field = values["target_mix"]
            field *= 1-alpha
            field += float(mask["target_mix"])*alpha
    # Transition changes semantic/manual scope falloff before applying the
    # ground protection. A white ground pixel must remain exactly frozen.
    scope = np.power(np.clip(scope, 0, 1), 2.0**((50-values["transition"])/50)).astype(np.float32)
    ground = ground_weight_view(ground_mask, model, shape, origin, step)
    if ground is not None:
        scope *= 1-ground
    if model.foreground_guard is not None:
        scope *= 1-.9*_sample(model.foreground_guard, model, shape, origin, step)
    return np.clip(scope, 0, 1), values


def _color_shift(color, hue, saturation):
    """Adjust measured RGB chroma around neutral luminance without new light."""
    neutral = np.mean(color, axis=2, keepdims=True)
    # Rotation in a red-green / blue-yellow opponent plane; 50 is source hue.
    angle = (hue-50)*(np.pi/150)
    u = color[..., 0]-color[..., 1]
    v = color[..., 2]-.5*(color[..., 0]+color[..., 1])
    u2 = u*np.cos(angle)-v*np.sin(angle)
    v2 = u*np.sin(angle)+v*np.cos(angle)
    shifted = np.stack((neutral[..., 0]+.5*u2-v2/3,
                        neutral[..., 0]-.5*u2-v2/3,
                        neutral[..., 0]+2*v2/3), axis=-1)
    mix = np.clip(saturation/50, 0, 2)
    return np.clip(neutral+(shifted-neutral)*mix[..., None], 0, 2).astype(np.float32)


def _target_rgb(value):
    return np.array([int(value[index:index+2], 16) for index in (1, 3, 5)], np.float32)/255


def _mix_target_keep_luma(color, controls):
    mix = np.clip(controls["target_mix"]/100, 0, 1)[..., None]
    if not np.any(mix):
        return color
    weights = np.array([.2126, .7152, .0722], np.float32)
    target = controls["target_rgb"]
    color_luma = np.sum(color*weights, axis=2, keepdims=True)
    target = target * color_luma / np.maximum(np.sum(target*weights, axis=2, keepdims=True), .01)
    return color*(1-mix)+target*mix


def _emission_signal(model: Model, data, shape, origin, step, controls=None):
    """Source-measured scalar support, unaffected by hue or saturation."""
    if data["emission_red_excess"] and model.emission_red_core is not None:
        core = _sample(model.emission_red_core, model, shape, origin, step)
        weak = _sample(model.emission_red_weak, model, shape, origin, step)
        if controls is not None and model.emission_red_soft is not None:
            softness = controls["transition"]/100
            soft_core, soft_weak = cv2.split(_sample(model.emission_red_soft, model, shape, origin, step))
            core = core*(1-softness)+soft_core*softness
            weak = weak*(1-softness)+soft_weak*softness
        reach = data["emission_reach"]/100
        return np.minimum(core+weak*reach*reach, .11)
    core = _sample(model.emission_core, model, shape, origin, step)
    weak = _sample(model.emission_weak, model, shape, origin, step)
    if controls is not None:
        softness = controls["transition"]/100
        core = core*(1-softness)+_sample(model.emission_core_soft, model, shape, origin, step)*softness
        weak = weak*(1-softness)+_sample(model.emission_weak_soft, model, shape, origin, step)*softness
    reach = data["emission_reach"]/100
    signal = np.minimum(core + weak*reach*reach, .18)
    if data["emission_red_excess"] and model.emission_red_support is not None:
        signal *= _sample(model.emission_red_support, model, shape, origin, step)
    return signal


def _emission_delta(model: Model, data, shape, origin, step, controls=None):
    """Recompose cached source signal and local color without re-analysis."""
    signal = _emission_signal(model, data, shape, origin, step, controls)
    source = _sample(model.emission_source_color, model, shape, origin, step)
    if controls is not None:
        if data["emission_red_excess"]:
            # Red-excess evidence sets the amplitude. Limit the blue share
            # so its display does not turn orange-red clouds magenta.
            source = cv2.merge((np.ones_like(signal), np.full_like(signal, .16),
                                np.clip(source[..., 2], .06, .19)))
        color = _color_shift(source, controls["hue"], controls["saturation"])
        color = _mix_target_keep_luma(color, controls)
        color_luma = cv2.transform(color, np.array([[.2126, .7152, .0722]], np.float32))[..., None]
        return signal[..., None]*color*(.35/np.maximum(color_luma, .08))
    hue = data["emission_hue"]/100
    target = np.array([1., .22-.04*hue, .02+.88*hue], np.float32)
    blend = .35+.35*abs(hue-.5)*2
    color = source*(1-blend)+target*blend
    luma_weights = np.array([.2126, .7152, .0722], np.float32)
    neutral = cv2.transform(color, luma_weights[None, :])[..., None]
    chroma_gain = .25+1.5*data["emission_saturation"]/100
    color = np.clip(neutral+(color-neutral)*chroma_gain, .03, 1.5)
    color_luma = cv2.transform(color, luma_weights[None, :])[..., None]
    color *= .35/np.maximum(color_luma, .08)
    return signal[..., None]*color


def _view_layers(image, model, origin, step, ground_mask=None, layers=None):
    """Reversible star/continuum split for a viewport or halo-padded tile."""
    rgb = image.astype(np.float32)/65535
    if step <= 1:
        continuum = _sample(model.starless_native, model, image.shape[:2], origin, step).astype(np.float32)/65535
        # Ground edits can be changed without re-analyzing the sky. A frozen
        # ground pixel remains exactly the current original in both layers.
        ground = ground_weight_view(ground_mask, model, image.shape[:2], origin, step)
        if ground is not None:
            continuum = continuum*(1-ground[..., None])+rgb*ground[..., None]
        return continuum, rgb-continuum
    if step > 1:
        continuum = _sample(model.starless_analysis, model, image.shape[:2], origin, step)
        continuum = np.clip(continuum, 0, 1).astype(np.float32)
        ground = ground_weight_view(ground_mask, model, image.shape[:2], origin, step)
        if ground is not None:
            continuum = continuum*(1-ground[..., None])+rgb*ground[..., None]
        stars = rgb-continuum
        return continuum, stars
    raise AssertionError("不可达的视口采样步长")


def layer_view(image: np.ndarray, model: Model, kind="starless", *, origin=(0, 0),
               step=1, ground_mask=None) -> np.ndarray:
    """Return a read-only view of measured continuum or positive original stars."""
    if kind not in ("starless", "stars"):
        raise ValueError("图层须为 starless 或 stars")
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("需要 RGB 16 位图像")
    continuum, stars = _view_layers(image, model, origin, step, ground_mask)
    display = continuum if kind == "starless" else np.maximum(stars, 0)
    return np.rint(np.clip(display, 0, 1)*65535).astype(np.uint16)


def _signal_view(signal, depth):
    clipped = np.clip(signal/.05, 0, 1)
    if depth == 32:
        return clipped.astype(np.float32)
    if depth == 16:
        return np.rint(clipped*65535).astype(np.uint16)
    if depth == 8:
        return np.rint(clipped*255).astype(np.uint8)
    raise ValueError("作用层位深须为 8、16 或 32")


def _galaxy_signals(model, shape, origin, step, transition, *, measured_depth=False):
    glow = _sample(model.galaxy, model, shape, origin, step)
    soft = _sample(model.galaxy_soft, model, shape, origin, step)
    combined = glow*(1-transition/100)+soft*transition/100
    dust = 0. if model.galaxy_dust is None else _sample(model.galaxy_dust, model, shape, origin, step)
    if measured_depth and model.galaxy_depth is not None:
        dust = np.maximum(dust, _sample(model.galaxy_depth, model, shape, origin, step))
    if model.galaxy_broad is None or model.galaxy_detail is None:
        return combined*.5, combined*.5, dust
    broad = _sample(model.galaxy_broad, model, shape, origin, step)
    detail = _sample(model.galaxy_detail, model, shape, origin, step)
    fraction = broad/np.maximum(broad+detail, 1e-7)
    return combined*fraction, combined*(1-fraction), dust


def _darkroom_galaxy_signals(model, shape, origin, step, transition):
    broad, detail, dust = cv2.split(_sample(model.darkroom_structure, model, shape, origin, step))
    # Favor the wide structure as the transition is softened. Use the
    # independently measured medium scale for the clarity slider.
    mix = transition/100
    return broad*(.88+.24*mix), detail*(1.16-.32*mix), dust


def emission_view(model: Model, settings, shape, origin=(0, 0), step=1, ground_mask=None, depth=8):
    """Visible source-derived emission layer as a uint8 scalar preview mask."""
    data = validate(settings)
    h, w = shape[:2]
    if data["strength"] == 0:
        return _signal_view(np.zeros((h, w), np.float32), depth)
    scope, controls = _layer_controls(model, data, "emission", (h, w), origin, step, ground_mask)
    if data["processing_version"] == 2:
        size = (h, w)
        signal = _halpha_signal(model, data, size, origin, step, controls)
        open_sky = _darkroom_open_sky(model, size, origin, step,
                                      ground_weight_view(ground_mask, model, size, origin, step))
        halo = _sample(model.halo, model, size, origin, step)
        return _signal_view(.012*signal*scope*open_sky*(1-.22*halo)*
                            controls["strength"]*data["strength"]/10000, depth)
    source_signal = _emission_signal(model, data, (h, w), origin, step, controls)
    halo = _sample(model.halo, model, (h, w), origin, step)
    guard = 1-halo*(.28 if data["emission_red_excess"] else .82)
    signal = 1.45*source_signal*scope*guard*controls["strength"]*data["strength"]/10000
    return _signal_view(signal, depth)


def galaxy_view(model: Model, settings, shape, origin=(0, 0), step=1, ground_mask=None, depth=8):
    """Effective measured galaxy contribution for UI/CLI overlays."""
    data = validate(settings)
    h, w = shape[:2]
    if data["strength"] == 0:
        return _signal_view(np.zeros((h, w), np.float32), depth)
    scope, controls = _layer_controls(model, data, "galaxy", (h, w), origin, step, ground_mask)
    halo = _sample(model.halo, model, (h, w), origin, step)
    if data["processing_version"] == 2:
        broad, detail, dust = _darkroom_galaxy_signals(model, (h, w), origin, step, controls["transition"])
        open_sky = _darkroom_open_sky(model, (h, w), origin, step,
                                      ground_weight_view(ground_mask, model, (h, w), origin, step))
        signal = broad*controls["broad"]/50+(detail+dust)*controls["detail"]/50
        signal *= scope*open_sky*(1-.30*halo)*controls["strength"]*data["strength"]/10000
        return _signal_view(signal, depth)
    broad, detail, dust = _galaxy_signals(model, (h, w), origin, step, controls["transition"],
                                         measured_depth=data["protect_sky_shadows"])
    signal = broad*controls["broad"]/50+detail*controls["detail"]/50
    if data["protect_sky_shadows"] and model.galaxy_interior is not None:
        signal *= _sample(model.galaxy_interior, model, (h, w), origin, step)
        signal += 1.23*dust*controls["detail"]/50
    else:
        signal = (signal+dust*controls["detail"]/50)*(1-halo*.75)
    signal *= 3.8*scope*controls["strength"]*data["strength"]/10000
    return _signal_view(signal, depth)


def local_mask_view(mask, shape, origin=(0, 0), step=1, depth=32):
    """Pure feathered selection, independent of layer/global strength or signal."""
    try:
        from .region_masks import rasterize
    except ImportError:
        from region_masks import rasterize
    selected = np.clip(rasterize(mask, shape, origin=origin, step=step), 0, 1)
    if depth == 32:
        return selected.astype(np.float32)
    if depth == 16:
        return np.rint(selected*65535).astype(np.uint16)
    if depth == 8:
        return np.rint(selected*255).astype(np.uint8)
    raise ValueError("蒙版位深须为 8、16 或 32")


def effective_mask_view(model, settings, mask, shape, origin=(0, 0), step=1,
                        ground_mask=None, depth=8):
    """Actual source-supported editable extent of one ordered local mask.

    The range is deliberately independent of hue, saturation, and target color.
    It is an alpha/selection only; render deltas already include this weight.
    """
    data = validate(settings)
    size = tuple(shape[:2])
    zero = np.zeros(size, np.float32)
    if not mask.get("enabled", True) or data["strength"] == 0:
        return _selection_depth(zero, depth)
    layer = mask.get("layer")
    if layer not in ("galaxy", "emission"):
        raise ValueError("局部蒙版图层无效")
    scope, controls = _layer_controls(model, data, layer, size, origin, step, ground_mask)
    selected = local_mask_view(mask, size, origin, step, 32)
    seen = False
    for subsequent in data["masks"]:
        if subsequent is mask or (mask.get("id") is not None and subsequent.get("id") == mask.get("id")):
            seen = True
            continue
        if seen and subsequent.get("enabled", True) and subsequent.get("layer") == layer:
            selected *= 1-local_mask_view(subsequent, size, origin, step, 32)
    halo = _sample(model.halo, model, size, origin, step)
    if data["processing_version"] == 2:
        if layer == "galaxy":
            broad, detail, dust = _galaxy_signals(model, size, origin, step, controls["transition"],
                                                 measured_depth=True)
            signal = broad*controls["broad"]/50+(detail+dust)*controls["detail"]/50
            guard = 1-.70*halo
        else:
            signal = .006*_halpha_signal(model, data, size, origin, step, controls)
            guard = 1-.22*halo
        scope *= _darkroom_open_sky(model, size, origin, step,
                                    ground_weight_view(ground_mask, model, size, origin, step))
    elif layer == "galaxy":
        broad, detail, dust = _galaxy_signals(model, size, origin, step, controls["transition"],
                                             measured_depth=data["protect_sky_shadows"])
        signal = broad*controls["broad"]/50+detail*controls["detail"]/50
        if data["protect_sky_shadows"] and model.galaxy_interior is not None:
            signal *= _sample(model.galaxy_interior, model, size, origin, step)
            signal += 1.23*dust*controls["detail"]/50
            guard = 1.
        else:
            signal += dust*controls["detail"]/50
            guard = 1-halo*.75
    else:
        signal = _emission_signal(model, data, size, origin, step, controls)
        guard = 1-halo*(.28 if data["emission_red_excess"] else .82)
    confidence = _smoothstep(signal/.018)
    effective = np.clip(selected*scope*guard*confidence*np.clip(controls["strength"]/50, 0, 1), 0, 1)
    return _selection_depth(effective, depth)


def _selection_depth(value, depth):
    if depth == 32:
        return value.astype(np.float32)
    if depth in (8, 16):
        maximum = 255 if depth == 8 else 65535
        return np.rint(np.clip(value, 0, 1)*maximum).astype(np.uint8 if depth == 8 else np.uint16)
    raise ValueError("蒙版位深须为 8、16 或 32")


def _balance_meter_support(sky, skyline):
    """V4 support for calibration only. It must not gate rendered pixels."""
    weight = (sky > 0).astype(np.float32)
    if skyline is not None:
        horizon, dark_edge = skyline[..., 3], skyline[..., 4]
        weight *= horizon + (1-horizon)*dark_edge
    return weight


def _horizon_weight(model, y):
    horizon = model.sky_correction.horizon_y
    if horizon is None:
        return np.ones(y.shape, np.float32)
    altitude = (horizon-y)/(.24*(model.shape[0]-1))
    return .70+.30*_smoothstep(altitude)


def _sky_correction_support(model, shape, origin, step, ground, protection_fade=None):
    """Apply one sky field at native coordinates without a tree-shaped falloff."""
    geometry = model.sky_correction
    if geometry is None:
        return np.zeros(shape, np.float32)
    if ground is None:
        weight = _sample(geometry.semantic_matte, model, shape, origin, step).astype(np.float32)/255
    else:
        weight = 1-ground
    if geometry.horizon_y is not None:
        y = origin[1] + np.arange(shape[0], dtype=np.float32)*step
        weight *= _horizon_weight(model, y)[:, None]
        if geometry.bright_cutoff_y is not None:
            width = min(72., .19*model.shape[0])
            weight *= _smoothstep((geometry.bright_cutoff_y-y)/width)[:, None]
    if protection_fade is not None:
        weight *= protection_fade
    return weight


def _padded_reference_view(model, shape, origin, step, ground, ground_mask, protection_fade):
    geometry = model.sky_correction
    if geometry is None or geometry.padded_sky_reference is None:
        return None, None, None
    height = model.shape[0]
    y = origin[1] + np.arange(shape[0], dtype=np.float32)*step
    width = .085*height
    mix = _smoothstep((y-geometry.padded_reference_y+width)/width)[:, None]
    if geometry.horizon_y is not None:
        mix *= (1-_smoothstep((y-geometry.horizon_y)/(.045*height)))[:, None]
    if not np.any(mix):
        return None, None, None
    mix = mix*(ground < 1)
    if ground_mask is not None:
        # Keep explicit overrides at their painted opacity.
        mix *= ground == ground_weight_view(None, model, shape, origin, step)
    if not np.any(mix):
        return None, None, None
    reference = _sample(geometry.padded_sky_reference, model, shape, origin, step)
    support = np.broadcast_to(_horizon_weight(model, y)[:, None], shape)
    if protection_fade is not None:
        support = support*protection_fade
    return reference, support, mix


def _reference_tone(continuum, reference, toned, ordinary, mix):
    """Transfer the smooth sky correction without making dark branches brighter than sky."""
    black = .008  # Linear-light floor protects deep foreground detail.
    linear = decode_srgb(continuum)
    before = decode_srgb(reference)
    after = decode_srgb(toned)
    ratio = np.clip((after-black)/np.maximum(before-black, .0002), .08, 2.)
    ratio[before <= black] = 1
    corrected = linear + np.maximum(linear-black, 0)*(ratio-1)
    return ordinary+(encode_srgb(corrected)-ordinary)*mix[..., None]


def _expose_continuum(continuum, rgb, source_stars, weight, ev, shoulder_start, protect_shadows=False):
    # Tone the actual balanced continuum. Protect the core of a separated star
    # using its original intensity and residual, including clipped channels.
    peak = continuum.max(axis=2)
    star_core = (_smoothstep((rgb.max(axis=2)-.72)/.22) *
                 _smoothstep((source_stars.max(axis=2)-.04)/.06))
    amplitude = np.exp2(ev)-1
    if ev > 0:
        visible = _smoothstep((peak-.015)/.04)
        peak = np.clip(decode_srgb(peak)/_LIFT_SHOULDER, 0, 1)
        shoulder = visible*(1-peak)**2/(1+amplitude*peak)
    elif protect_shadows:
        # Tone the full diffuse sky, including a bright horizon. A shadow
        # toe preserves the restored signal in formerly vignetted corners.
        shoulder = _smoothstep((peak-.065)/.18)
    else:
        shoulder = 1-_smoothstep((peak-shoulder_start)/(.94-shoulder_start))
    gain = 1 + amplitude*weight*shoulder*(1-star_core)
    linear = decode_srgb(continuum)
    linear *= gain[..., None]
    exposed = encode_srgb(linear)
    np.copyto(exposed, continuum, where=(gain == 1)[..., None])
    return exposed


def _darkroom_open_sky(model, shape, origin, step, ground):
    """Keep all texture replacement and stellar processing outside the crown."""
    weight = (_sample(model.darkroom_sky if model.darkroom_sky is not None else model.sky,
                      model, shape, origin, step) if model.sky_available
              else np.ones(shape, np.float32))
    if ground is not None:
        weight *= 1-_smoothstep((ground-.72)/.27)
    if model.darkroom_crown_y is not None:
        height = model.shape[0]
        y = origin[1]+np.arange(shape[0], dtype=np.float32)*step
        weight *= _smoothstep((model.darkroom_crown_y-.020*height-y)/(.095*height))[:, None]
    return weight


def _darkroom_contact_weight(model, shape, origin, step, blend):
    if model.contact_y is None:
        return np.ones(shape, np.float32)
    height = model.shape[0]
    y = origin[1] + np.arange(shape[0], dtype=np.float32)*step
    contact = float(np.percentile(model.contact_y, 85))
    if model.hard_ground and model.darkroom_crown_y is not None:
        contact = min(contact, model.darkroom_crown_y-.01*height)
    feather = max(2., height*(.11+.34*blend/100))
    weight = _smoothstep((contact-y)/feather)
    return np.broadcast_to(weight[:, None], shape)


def _halpha_signal(model, data, shape, origin, step, controls):
    if model.halpha is None:
        return np.zeros(shape, np.float32)
    core = _sample(model.halpha, model, shape, origin, step)
    soft = _sample(model.halpha_soft, model, shape, origin, step)
    reach = data["emission_reach"]/100
    softness = controls["transition"]/100
    # Feather strength while retaining red-range evidence at the current pixel.
    signal = (1-softness)*core+softness*np.minimum(soft, core*1.4)
    return np.maximum(signal - .85*(1-reach), 0) * (.58+.42*reach)


def _bounded_continuum(original, edited, stars):
    """Limit only the diffuse change when the original stellar layer uses headroom."""
    change = edited-original
    # Leave more than half a 16-bit code of encoded headroom on initially
    # unsaturated channels, including when a new color runs out of gamut.
    room = np.maximum(.99996-stars-original, 0)
    scale = np.minimum(room/np.maximum(change, 1e-12), 1)
    scale = np.min(np.where(change > 0, scale, 1), axis=2)
    return original+change*scale[..., None]


def _darkroom_highlights(continuum, original, model, shape, origin, step):
    """Separate smooth bright-peak rolloff from the finer clarity exclusion."""
    luma = cv2.transform(continuum, _LUMA)
    diffuse = _sample(model.darkroom_diffuse, model, shape, origin, step)
    excess = np.maximum(luma-1.60*diffuse-.034, 0)
    ratio = excess/np.maximum(.046, .95*diffuse)
    shoulder = 1/(1+ratio**2)
    saturated = _sample(model.darkroom_saturated_psfs, model, shape, origin, step)
    observed = cv2.transform(original, _LUMA)
    observed_peak = original.max(axis=2)
    observed_near = cv2.GaussianBlur(observed, (0, 0), max(.65, 3.2/step))
    compact_clip = (_smoothstep((observed_peak-.981)/.019) *
                    _smoothstep((observed-observed_near-.075)/.24))
    core = np.maximum(compact_clip, _smoothstep((observed-.90)/.095))*_smoothstep((luma-diffuse-.06)/.20)
    saturated = np.maximum(saturated, core)
    # The affine segment fixes clipped white while varying the diffuse floor.
    # Its linearity preserves fractional peak heights through the PSF wings.
    protection = diffuse*(1-observed)/np.maximum(1-diffuse, .1)
    protection *= 1-compact_clip
    base_shoulder = 1+saturated*(np.clip(protection/np.maximum(observed, 1e-6), 0, 1)-1)
    stellar_shoulder = np.clip(protection/np.maximum(luma, 1e-6), 0, 1)
    shoulder += saturated*(stellar_shoulder-shoulder)
    # Compact peaks have both substantial positive light and a steep local
    # slope. Spread the fine-scale cue across the middle of the same peak.
    near = cv2.GaussianBlur(luma, (0, 0), max(.65, 3.2/step))
    sharp = _smoothstep((luma-near-.007)/.047)
    sharp = cv2.GaussianBlur(sharp, (0, 0), max(.6, 2./step))
    compact = np.maximum(np.maximum(_smoothstep((sharp-.022)/.15), _smoothstep((ratio-.40)/1.9)), saturated)
    broad_shoulder = 1+saturated*(stellar_shoulder-1)
    return shoulder, base_shoulder, broad_shoulder, 1-compact, 1-core, saturated


def _apply_darkroom(image, model, data, origin, step, ground_mask, components):
    """Render the five tools in linear light and composite the observed stars once."""
    shape = image.shape[:2]
    ground = ground_weight_view(ground_mask, model, shape, origin, step)
    open_sky = _darkroom_open_sky(model, shape, origin, step, ground)
    rgb = image.astype(np.float32)/65535
    original = decode_srgb(rgb)
    starless_view = _sample(model.starless_native, model, shape, origin, step).astype(np.float32)/65535 \
        if step <= 1 else _sample(model.starless_analysis, model, shape, origin, step)
    stars = np.maximum(original-decode_srgb(starless_view), 0)
    # If an external continuum is locally brighter than the source, that
    # excess belongs to neither layer. Keep a neutral render source-exact.
    continuum = original-stars
    edited = continuum
    base = original
    strength = data["strength"]/100
    contact_weight = _darkroom_contact_weight(model, shape, origin, step, data["ground_blend"])
    encoded = rgb if components is not None else None
    (shoulder_weight, base_shoulder, broad_shoulder, detail_weight, core_weight,
     saturated) = _darkroom_highlights(continuum, original, model, shape, origin, step)
    tone_source = continuum*shoulder_weight[..., None]
    base_tone_source = original*base_shoulder[..., None]
    lp_gains = 1.
    base_lp_gains = 1.

    def composite():
        sky = _bounded_continuum(continuum, edited, stars)+stars
        return encode_srgb(base+(sky-base)*open_sky[..., None])

    def record(name, support, shares=None):
        nonlocal encoded
        if components is None:
            return
        result = composite()
        delta = (result-encoded).astype(np.float64)
        parts = {name: 1.} if shares is None else shares
        for label, share in parts.items():
            factor = np.asarray(share, np.float32)
            components[label] = {"delta": delta*factor[..., None],
                                 "mask": np.clip(support*factor, 0, 1)}
        encoded = result

    lp = resolve_lp_gradient(model, data["lp_gradient"])
    if lp["enabled"] and (lp["exposure"] or lp["temp"]):
        band = _sample(model.darkroom_band, model, shape, origin, step)
        weight = lp_gradient_weight(lp, model.shape, shape, origin, step)*contact_weight*strength*(1-.50*band)
        gains = lp_gradient_gains(weight, lp["exposure"], lp["temp"])
        # Crown and contact use the same smooth field as the open sky, on
        # original pixels. A positive filter is confined to the continuum.
        lp_gains = gains
        edited = continuum+(gains-1)*tone_source
        base_lp_gains = gains/np.maximum(1, gains.max(axis=2, keepdims=True))
        base = original+(base_lp_gains-1)*base_tone_source
        record("光害渐变", weight)

    _, ev, shoulder = _exposure_adjustment(model, {**data, "sky_balance": 0})
    if ev < 0:
        gains = np.exp2(contact_weight[..., None]*ev)
        edited = continuum+(gains*lp_gains-1)*tone_source
        base = original+(base_lp_gains*gains-1)*base_tone_source
        record("自动夜空曝光", contact_weight)
    elif ev > 0:
        displayed = encode_srgb(edited)
        exposed = _expose_continuum(displayed, displayed, np.zeros_like(stars),
                                    contact_weight*shoulder_weight, ev, shoulder, data["protect_sky_shadows"])
        edited = decode_srgb(exposed)
        record("自动夜空曝光", contact_weight*open_sky)

    halo = _sample(model.halo, model, shape, origin, step)
    scope, controls = _layer_controls(model, data, "galaxy", shape, origin, step, ground_mask)
    if np.any(controls["strength"]):
        broad, detail, dust = _darkroom_galaxy_signals(model, shape, origin, step, controls["transition"])
        weight = controls["strength"]/100*strength*scope*(1-halo*.30)*core_weight
        edited, full = stretch_linear_structure(edited, broad, detail, dust, weight,
                                                controls["broad"]/50*broad_shoulder,
                                                controls["detail"]/50*detail_weight)
        record("银河宽尺度", scope*open_sky*_smoothstep(broad/.018))
        edited = full
        record("银河细节", scope*open_sky*_smoothstep((detail+dust)/.018))

    scope, controls = _layer_controls(model, data, "emission", shape, origin, step, ground_mask)
    if np.any(controls["strength"]):
        signal = _halpha_signal(model, data, shape, origin, step, controls)
        # The paired star layer is already isolated. A broad halo map is
        # only a soft confidence cue here, not a veto over crowded red gas.
        weight = controls["strength"]/100*strength*scope*(1-halo*.22)*core_weight
        edited = stretch_halpha(edited, signal, weight, controls["saturation"], controls["hue"])
        if components is not None:
            remaining = np.ones(shape, np.float32)
            shares = {}
            for index, local in reversed(list(enumerate(data["masks"]))):
                if not local.get("enabled", True) or local["layer"] != "emission":
                    continue
                alpha = local_mask_view(local, shape, origin, step, 32)
                shares[f"发射星云:{local.get('id') or index}"] = alpha*remaining
                remaining *= 1-alpha
            shares["发射星云:全局"] = remaining
            record("发射星云", open_sky*scope*_smoothstep(signal/3), shares)

    if data["stars"] < 50 and np.any(stars):
        observed = np.maximum(rgb-encode_srgb(continuum), 0)
        # Classify PSFs in encoded units, then apply the measured percentage
        # reduction to the original linear RGB residual with one shared gain.
        star_scope = mask_view(model, {**data, "points": []}, shape, origin, step).astype(np.float32)/255
        fraction = reduce_paired_stars(observed, rgb, (50-data["stars"])/50,
                                      weight=star_scope*strength, step=step, dense_field=True,
                                      attenuation_only=True, protect_landmarks=True)
        if model.bright_star_wings is not None:
            fraction *= 1-_sample(model.bright_star_wings, model, shape, origin, step)
        fraction *= 1-saturated
        stars = stars*(1-fraction[..., None])
        record("星点", star_scope*open_sky)

    result = composite()
    if data["glow_enabled"] and data["glow"]:
        extension = _sample(model.stellar_glow, model, shape, origin, step)
        guard = (1-_smoothstep((rgb.max(axis=2)-.44)/.26))*(1-_smoothstep(stars.max(axis=2)/.012))
        amount = .37*strength*data["glow"]/100 * open_sky * guard
        delta = np.minimum(extension*amount[..., None], np.maximum(.99998-np.maximum(rgb, result), 0))
        result += delta
        if components is not None:
            components["星晕"] = {"delta": delta.astype(np.float64), "mask": amount}
    output = np.rint(np.clip(result, 0, 1)*65535).astype(np.uint16)
    if components is not None:
        components["量化余量"] = {"delta": output.astype(np.float64)/65535-result,
                                  "mask": np.maximum(contact_weight, open_sky)}
    return output


def apply(image: np.ndarray, model: Model, settings=None, *, origin=(0, 0), step=1,
          ground_mask=None, _components=None):
    """Enhance an RGB16 crop or preview sampled at a uniform original-pixel step."""
    data = validate(settings)
    if image.dtype != np.uint16 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("需要 RGB 16 位图像")
    if _components is not None:
        _components["base"] = {"image": image.copy()}
    if data["strength"] == 0 or (data["scope"] == "auto" and not model.sky_available):
        if _components is not None:
            _components["result"] = {"image": image.copy()}
        return image.copy()
    if data["processing_version"] == 2:
        result = _apply_darkroom(image, model, data, origin, step, ground_mask, _components)
        if _components is not None:
            _components["result"] = {"image": result.copy()}
        return result
    shape = image.shape[:2]
    scope = mask_view(model, data, shape, origin, step).astype(np.float32) / 255
    base_scope = mask_view(model, {**data, "points": []}, shape, origin, step).astype(np.float32) / 255
    ground = ground_weight_view(ground_mask, model, shape, origin, step)
    if ground is not None:
        scope *= 1-ground
        base_scope *= 1-ground
    _, exposure_ev, shoulder_start = _exposure_adjustment(model, data)
    rgb = image.astype(np.float32) / 65535
    balance = data["sky_balance"] and model.sky_balance_field is not None
    sky_support = protection_fade = None
    if exposure_ev or balance:
        if model.sky_correction is not None and model.sky_correction.bright_protection_fade is not None:
            protection_fade = _sample(model.sky_correction.bright_protection_fade, model, shape, origin, step)
        sky_support = _sky_correction_support(model, shape, origin, step, ground, protection_fade)
    exposure_scope = sky_support if exposure_ev else None
    balance_scope = sky_support if balance else None
    if not (np.any(base_scope) or (sky_support is not None and np.any(sky_support))):
        if _components is not None:
            _components["result"] = {"image": image.copy()}
        return image.copy()
    def record(name, delta, support):
        if _components is not None:
            _components[name] = {"delta": np.asarray(delta, np.float64).copy(),
                                 "mask": np.clip(np.asarray(support, np.float32), 0, 1).copy()}
    halo = _sample(model.halo, model, shape, origin, step)
    reliable = _sample(model.reliability, model, shape, origin, step) * (1-halo*.98) * scope * data["strength"] / 100
    band = _sample(model.band, model, shape, origin, step) * reliable * data["band"] / 100
    dust = _sample(model.dust, model, shape, origin, step) * reliable * data["dust"] / 100
    diffuse_rgb, source_stars = _view_layers(image, model, origin, step, ground_mask)
    balance_delta = None
    exposure_delta = None
    continuum_gains = None
    reference = reference_balanced = reference_exposed = None
    if sky_support is not None:
        reference, reference_scope, reference_mix = _padded_reference_view(
            model, shape, origin, step, ground, ground_mask, protection_fade)
        reference_balanced = reference

    def balance_tone(continuum, support):
        balanced = correct_sky_balance(continuum, balance_field, support, data["sky_balance"]/100)
        if continuum_gains is not None:
            balanced = _neutralize_continuum(balanced, continuum_gains, support, data["sky_balance"]/100)
        return balanced

    if balance_scope is not None:
        balance_field = _sample(model.sky_balance_field, model, shape, origin, step)
        if data["protect_sky_shadows"] and model.continuum_color is not None:
            continuum_gains = _sample(model.continuum_color, model, shape, origin, step)
        balanced = balance_tone(diffuse_rgb, balance_scope)
        if reference is not None:
            reference_balanced = balance_tone(reference, reference_scope)
            balanced = _reference_tone(diffuse_rgb, reference, reference_balanced, balanced, reference_mix)
        if _components is not None:
            balance_delta = balanced-diffuse_rgb
            record("光害柔衡", balance_delta, balance_scope)
        diffuse_rgb = balanced
    if exposure_scope is not None:
        exposed = _expose_continuum(diffuse_rgb, rgb, source_stars, exposure_scope,
                                    exposure_ev, shoulder_start, data["protect_sky_shadows"])
        if reference_balanced is not None:
            reference_exposed = _expose_continuum(reference_balanced, reference_balanced,
                                                  np.zeros_like(reference_balanced), reference_scope,
                                                  exposure_ev, shoulder_start, data["protect_sky_shadows"])
            transferred = _reference_tone(diffuse_rgb, reference_balanced, reference_exposed,
                                          exposed, reference_mix)
            peak = _smoothstep((rgb.max(axis=2)-.72)/.22)
            star_core = peak*_smoothstep((source_stars.max(axis=2)-.04)/.06)
            exposed = transferred+(exposed-transferred)*star_core[..., None]
        if _components is not None:
            exposure_delta = exposed-diffuse_rgb
            record("自动夜空曝光", exposure_delta, exposure_scope)
        diffuse_rgb = exposed
    # Every diffuse operation below reads and writes the starless continuum.
    # The signed original star layer is re-added exactly once at the end.
    lum = cv2.transform(diffuse_rgb, np.array([[.2126, .7152, .0722]], np.float32)).reshape(shape)
    local = cv2.GaussianBlur(lum, (0, 0), max(.8, 2.3/step))
    star_signal = np.maximum(lum-local, 0)
    star_guard = _smoothstep(star_signal / np.maximum(local*.12, .018))
    highlight = 1-_smoothstep((lum-.72)/.22)
    # The upper slider range intentionally reaches a high-dynamic treatment;
    # the default remains restrained.  Bound darkening so dust never crushes
    # measured source texture into featureless black.
    gain = np.clip(1 + 9.5*np.power(band, .72) - 6.4*np.power(dust, .72), .30, 2.5) * highlight + (1-highlight)
    gain = 1+(gain-1)*(1-star_guard*.92)
    result = diffuse_rgb*gain[..., None]
    if _components is not None:
        basic_delta = result-rgb
        if balance_delta is not None:
            basic_delta -= balance_delta
        if exposure_delta is not None:
            basic_delta -= exposure_delta
        record("基础修正", basic_delta, base_scope)
    # Broadband enhancement is an additive measurement above a fitted sky
    # illumination, so an empty sky or a gradient cannot acquire a new band.
    # Star and ground masks only limit the measured delta; neither creates it.
    galaxy_scope, galaxy_controls = _layer_controls(model, data, "galaxy", shape, origin, step, ground_mask)
    if np.any(galaxy_controls["strength"]):
        measured_depth = data["protect_sky_shadows"]
        broad, detail, dust_lane = _galaxy_signals(model, shape, origin, step, galaxy_controls["transition"],
                                                  measured_depth=measured_depth)
        source_tint = _sample(model.galaxy_tint, model, shape, origin, step)
        source_tint = _color_shift(source_tint, galaxy_controls["hue"], galaxy_controls["saturation"])
        galaxy_weight = 3.8 * galaxy_controls["strength"] * data["strength"] / 10000 * galaxy_scope
        broad_gain = broad*galaxy_controls["broad"]/50*galaxy_weight
        detail_gain = detail*galaxy_controls["detail"]/50*galaxy_weight
        positive_guard = 1-halo*.75
        if data["protect_sky_shadows"] and model.galaxy_interior is not None:
            # Stretch only the safely interior diffuse texture. A soft
            # shoulder prevents compact residuals, even ones left by a
            # star-removal model, from growing into luminous patches.
            positive_guard = _sample(model.galaxy_interior, model, shape, origin, step)
            broad_gain = .047*np.tanh(broad_gain/.047)
            detail_gain = .026*np.tanh(detail_gain/.026)
        broad_delta = (broad_gain*positive_guard)[..., None]*source_tint
        detail_delta = (detail_gain*positive_guard)[..., None]*source_tint
        result += broad_delta
        record("银河宽尺度", broad_delta, galaxy_scope*_smoothstep(broad/.018)*positive_guard)
        result += detail_delta
        faint_field = _sample(model.galaxy_starfield, model, shape, origin, step)
        faint_gain = (.32 * galaxy_controls["detail"]/50 * galaxy_controls["strength"] * data["strength"] / 10000 *
                     galaxy_scope * faint_field * (1-halo) * (1-_smoothstep((lum-.30)/.15)))
        if data["protect_sky_shadows"]:
            faint_gain *= positive_guard*.25
        green = diffuse_rgb[..., 1]
        texture = np.maximum(green-cv2.GaussianBlur(green, (0, 0), max(.8, 2.3/step)), 0)
        texture_delta = (texture*faint_gain)[..., None]*source_tint
        # Dust lowers the measured continuum together in all three channels.
        # Limit the local change so an enhanced lane keeps its tonal detail.
        dust_guard = 1. if measured_depth else 1-halo*.75
        amount = dust_lane*galaxy_controls["detail"]/50*galaxy_weight*dust_guard
        if measured_depth:
            amount *= 1.23
        lane_gain = np.minimum(amount/np.maximum(lum, .015), .25)
        texture_delta -= diffuse_rgb*lane_gain[..., None]
        result += texture_delta
        detail_delta += texture_delta
        record("银河细节", detail_delta, galaxy_scope*_smoothstep((detail+dust_lane+faint_field*.01)/.018)*
               np.maximum(positive_guard, _smoothstep(dust_lane/.018)*dust_guard))
    emission_scope, emission_controls = _layer_controls(model, data, "emission", shape, origin, step, ground_mask)
    if np.any(emission_controls["strength"]):
        source_emission = _emission_delta(model, data, shape, origin, step, emission_controls)
        emission_guard = 1-halo*(.28 if data["emission_red_excess"] else .82)
        emission_weight = (1.45 * emission_controls["strength"] * data["strength"] / 10000 *
                           emission_scope * emission_guard)
        emission_delta = source_emission*emission_weight[..., None]
        result += emission_delta
        emission_support = emission_scope*_smoothstep(_emission_signal(model, data, shape, origin, step, emission_controls)/.018)*emission_guard
        if _components is not None:
            remaining = np.ones(shape, np.float32)
            local_parts = []
            for index, local in reversed(list(enumerate(data["masks"]))):
                if not local.get("enabled", True) or local.get("layer") != "emission":
                    continue
                alpha = local_mask_view(local, shape, origin, step, 32)
                share = alpha*remaining
                remaining *= 1-alpha
                local_parts.append((index, local, share))
            record("发射星云:全局", emission_delta*remaining[..., None], emission_support*remaining)
            for index, local, share in reversed(local_parts):
                if not np.any(share*emission_support):
                    continue
                identifier = str(local.get("id") or index)
                name = f"发射星云:{identifier}"
                record(name, emission_delta*share[..., None], emission_support*share)
    # Amplify only color already present in smoothed source pixels, and only
    # where measured diffuse structure supports it.
    if data["color"]:
        before = result.copy() if _components is not None else None
        chroma = _sample(model.chroma, model, shape, origin, step)
        color_weight = reliable * data["color"] / 100
        result *= 1 + 6*chroma*color_weight[..., None]*(1-star_guard[..., None]*.8)
        record("色彩修正", result-before if before is not None else 0, base_scope)
    stars = data["stars"]
    stars_added = result + source_stars
    if stars < 50:
        star_weight = base_scope*data["strength"]/100
        if model.starless_native is model.source_native:
            stars_added = reduce_stars_array(np.clip(stars_added, 0, 1), result, (50-stars)/50,
                                             mask=star_weight, step=step)
        else:
            stars_added = result + reduce_paired_stars(source_stars, rgb, (50-stars)/50,
                                                     weight=star_weight, step=step,
                                                     dense_field=data["protect_sky_shadows"])
    elif stars > 50:
        # Lift measured shoulders gently. A common headroom cap preserves
        # chromaticity and rolls the gain off at the original star core.
        signal = np.maximum(source_stars, 0)
        peak = stars_added.max(axis=2)
        protection = 1-_smoothstep((peak-.58)/.40)
        lift = .24*(stars-50)/50*base_scope*data["strength"]/100*protection
        lift = np.minimum(lift, np.maximum(1-peak, 0)/np.maximum(signal.max(axis=2), 1e-7))
        stars_added += signal*lift[..., None]
    if data["protect_sky_shadows"] and model.compact_highlights is not None:
        protected = (_sample(model.compact_highlights, model, shape, origin, step) *
                     _smoothstep((rgb.max(axis=2)-.81)/.172))
        protected *= base_scope
        stars_added += (rgb-stars_added)*protected[..., None]
        if model.bright_star_background is not None and (balance or exposure_ev or stars < 50):
            wing = _sample(model.bright_star_wings, model, shape, origin, step)*base_scope
            if np.any(wing > 0):
                # Inside a measured bright PSF, tone a smooth local sky
                # estimate and apply just that offset to the original PSF.
                # StarNet residual holes and a protection ring cannot imprint
                # their shapes on the profile when the background is changed.
                nearby = _sample(model.bright_star_background, model, shape, origin, step)
                toned = balance_tone(nearby, balance_scope) if balance_scope is not None else nearby
                if reference is not None and balance_scope is not None:
                    toned = _reference_tone(nearby, reference, reference_balanced, toned, reference_mix)
                if exposure_scope is not None:
                    ordinary = _expose_continuum(toned, toned, np.zeros_like(toned), exposure_scope,
                                                 exposure_ev, shoulder_start, True)
                    toned = (_reference_tone(toned, reference_balanced, reference_exposed, ordinary, reference_mix)
                             if reference_exposed is not None else ordinary)
                core = _smoothstep((rgb.max(axis=2)-.69)/.295)
                repaired = rgb+(toned-nearby)*(1-core[..., None])
                stars_added += (repaired-stars_added)*wing[..., None]
                clipped = (rgb.min(axis=2) >= .992) & (wing > .08)
                stars_added[clipped] = rgb[clipped]
    if _components is not None:
        record("星点", stars_added-result, base_scope)
    result = stars_added
    if data["glow_enabled"] and data["glow"]:
        source_extension = _sample(model.stellar_glow, model, shape, origin, step)
        level = data["glow"]/100
        glow_gain = .55*np.sqrt(level)+.8*level*level
        source_lum = cv2.transform(rgb, np.array([[.2126, .7152, .0722]], np.float32)).reshape(shape)
        core_guard = 1-_smoothstep((source_lum-.72)/.20)
        glow_delta = source_extension*(glow_gain*data["strength"]/100*base_scope*core_guard)[..., None]
        result += glow_delta
        record("星晕", glow_delta, base_scope)
    result = np.rint(np.clip(result, 0, 1)*65535).astype(np.uint16)
    frozen = base_scope == 0
    if exposure_scope is not None:
        frozen &= exposure_scope == 0
    if balance_scope is not None:
        frozen &= balance_scope == 0
    result[frozen] = image[frozen]
    if _components is not None:
        summed = image.astype(np.float64)/65535
        for item in _components.values():
            if "delta" in item:
                summed += item["delta"]
        correction = result.astype(np.float64)/65535-summed
        if np.any(np.abs(correction) > 1e-12):
            record("量化余量", correction, base_scope)
        _components["result"] = {"image": result.copy()}
    return result


def render_components(image, model, settings=None, *, origin=(0, 0), step=1, ground_mask=None):
    """Return ordered, already weighted signed RGB deltas and the exact result.

    Masks describe editable evidence; do not multiply them into deltas again.
    """
    components = {}
    apply(image, model, settings, origin=origin, step=step, ground_mask=ground_mask,
          _components=components)
    return components


def render_halo(settings):
    # The compact-star operator reads neighbors after the diffuse render.
    if validate(settings)["processing_version"] == 2:
        return 110
    return 12 + (max(PAIRED_STAR_HALO, STAR_REDUCE_HALO) if settings.get("stars", 50) < 50 else 0)


def export_image(source, destination, model: Model, settings=None, token=None, progress=None, ground_mask=None):
    """Read the source again and publish an original-size RGB16 TIFF in a new folder."""
    data = validate(settings)
    source = Path(source).resolve()
    if destination is None or not str(destination).strip():
        raise ValueError("请选择输出目录")
    destination = Path(destination).expanduser().resolve()
    if destination.exists() and not destination.is_dir():
        raise ValueError("输出根目录是文件，请选择文件夹")
    _check(token)
    try:
        pixels = read_source(source)
    except Exception as exc:
        if source.suffix.lower() not in (".tif", ".tiff") or "imagecodecs" not in str(exc).lower():
            raise
        # Workflow import happens only at export time; it cannot affect the
        # analysis import graph and uses the same ICC-aware LZW RGB16 reader.
        try:
            from .winter_workflow import read_rgb16_tiff
        except ImportError:
            from winter_workflow import read_rgb16_tiff
        pixels = read_rgb16_tiff(source)
    if pixels.shape[:2] != model.shape:
        raise ValueError("原片尺寸与分析模型不一致")
    if not np.array_equal(pixels, model.source_native):
        raise ValueError("原片内容已变化；请重新打开并分析后导出")
    _check(token)
    try:
        destination.mkdir(parents=True, exist_ok=True)
    except (FileExistsError, NotADirectoryError) as exc:
        raise ValueError("输出根目录是文件，请选择文件夹") from exc
    # The selected path is only a root.  Every export gets a separate child,
    # even when the root equals the source folder or is nested beneath it.
    for _ in range(5):
        folder = destination / (datetime.now().strftime("冬季银河_%Y%m%d_%H%M%S_%f") + "_" + uuid.uuid4().hex[:12])
        try:
            folder.mkdir()
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError("无法创建唯一导出目录，请重试")
    source_stat = source.stat()
    record = dict(source=str(source), source_identity={"path": str(source),
                  "size": source_stat.st_size, "modified_ns": source_stat.st_mtime_ns},
                  settings=data, sky_available=model.sky_available,
                  sky_status=model.status, starless_status=model.starless_status,
                  sky_exposure=sky_exposure_report(model, data),
                  color_space="sRGB", status="running")
    if data["processing_version"] == 2:
        record["lp_gradient"] = resolve_lp_gradient(model, data["lp_gradient"])
    record_path = folder / "winter_milky_way.json"
    def write_record():
        pending = record_path.with_suffix(".json.tmp")
        pending.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(record_path)
    write_record()
    output = None
    try:
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        partial = folder / "result.partial.tif"
        output = tifffile.memmap(partial, shape=pixels.shape, dtype=np.uint16,
                                photometric="rgb", extratags=[(34675, "B", len(profile), profile, False)])
        halo = render_halo(data)
        for y in range(0, len(pixels), 128):
            _check(token)
            low, high = max(0, y-halo), min(len(pixels), y+128+halo)
            ground_chunk = ground_mask[low:high] if ground_mask is not None and np.shape(ground_mask) == model.shape else ground_mask
            tile = pixels[low:high]
            rendered = apply(tile, model, data, origin=(0, low), ground_mask=ground_chunk)
            output[y:min(y+128, len(pixels))] = rendered[y-low:min(y+128, len(pixels))-low]
            if progress:
                progress(min(99, round(100*(y+128)/len(pixels))), "写入 16 位 TIFF…")
        output.flush()
        output._mmap.close()
        output = None
        _check(token)
        partial.rename(folder / "result.tif")
        record["status"] = "complete"
        if progress:
            progress(100, "导出完成")
        return folder
    except Exception as exc:
        record.update(status="cancelled" if getattr(token, "cancelled", False) else "failed", error=str(exc))
        raise
    finally:
        if output is not None:
            output._mmap.close()
        write_record()
