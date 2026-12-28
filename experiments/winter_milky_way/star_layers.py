"""Reversible, local star/continuum separation for developed RGB sky images.

Only compact positive sources are replaced in the starless layer. The signed
star layer is always the exact source minus that layer; adding both restores
the original pixels. This is a photographic continuum estimate, not a learned
starless reconstruction, and it never borrows texture from another image.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


# The broadest isolated-star guard reaches 65px; a 160px tile halo also covers
# the surrounding source samples used for its normalized local fill.
TILE_HALO = 160


@dataclass(frozen=True)
class StarLayers:
    starless: np.ndarray
    stars: np.ndarray
    mask: np.ndarray


def _check(token):
    if token is not None:
        token.raise_if_cancelled()


def _normalized_fill(rgb: np.ndarray, keep: np.ndarray, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    weight = cv2.GaussianBlur(keep, (0, 0), sigma)
    numerator = cv2.GaussianBlur(rgb*keep[..., None], (0, 0), sigma)
    return numerator/np.maximum(weight[..., None], .005), weight


def _extended_color_support(rgb: np.ndarray) -> np.ndarray:
    """Locate asymmetric red/magenta gas on a scale wider than stellar cores."""
    red = rgb[..., 0]-.55*rgb[..., 1]-.45*rgb[..., 2]
    magenta = np.minimum(rgb[..., 0]-rgb[..., 1], rgb[..., 2]-rgb[..., 1])
    # Sigma 24 keeps the widest dependency inside TILE_HALO on native tiles.
    local = np.maximum(red-cv2.GaussianBlur(red, (0, 0), 24),
                       magenta-cv2.GaussianBlur(magenta, (0, 0), 24))
    local = cv2.GaussianBlur(local, (0, 0), 7)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((local > .0035).astype(np.uint8), 8)
    accepted = np.zeros(count, np.float32)
    for index in range(1, count):
        _, _, width, height, area = stats[index]
        if area < 100:
            continue
        ratio = max(width/height, height/width)
        fill = area/(width*height)
        if max(width, height) >= 20 and (ratio >= 1.22 or fill < .62):
            accepted[index] = 1
    return cv2.GaussianBlur(accepted[labels], (0, 0), 5)


def separate_stars(rgb_small: np.ndarray, sky_weight: np.ndarray, token=None) -> StarLayers:
    """Split float32 RGB 0..1 into a locally interpolated continuum and stars.

    The caller may supply a whole analysis image or an original-pixel tile with
    ``TILE_HALO`` overlap. The signed star layer makes reconstruction exact.
    Sky weights outside 0..1 are rejected, and non-sky pixels are unchanged.
    """
    rgb = np.asarray(rgb_small, dtype=np.float32)
    sky = np.asarray(sky_weight, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or sky.shape != rgb.shape[:2]:
        raise ValueError("星层分离需要 RGB 图和同尺寸天空权重")
    if not np.isfinite(rgb).all() or not np.isfinite(sky).all():
        raise ValueError("星层分离输入存在无效数值")
    if np.any(rgb < 0) or np.any(rgb > 1) or np.any(sky < 0) or np.any(sky > 1):
        raise ValueError("星层分离输入须在 0..1 之间")
    _check(token)
    h, w = sky.shape
    zeros = np.zeros_like(rgb)
    if h < 16 or w < 16 or not np.any(sky > .5):
        return StarLayers(rgb.copy(), zeros, np.zeros((h, w), np.float32))

    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fine = cv2.GaussianBlur(lum, (0, 0), 1.2)
    broad = cv2.GaussianBlur(lum, (0, 0), 6.0)
    peak = np.maximum(fine-broad, 0)
    # A local noise/texture floor avoids interpreting grain and narrow nebula
    # filaments as stars; no whole-frame statistic changes between tiles.
    local_noise = cv2.GaussianBlur(np.abs(lum-fine), (0, 0), 12.0)
    threshold = np.maximum(.014, local_noise*3.0)
    candidate = ((peak > threshold) & (lum > broad+.02) & (sky > .6)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, 8)
    if count <= 1:
        return StarLayers(rgb.copy(), zeros, np.zeros((h, w), np.float32))
    _check(token)
    areas = stats[:, cv2.CC_STAT_AREA]
    widths = np.maximum(stats[:, cv2.CC_STAT_WIDTH], 1)
    heights = np.maximum(stats[:, cv2.CC_STAT_HEIGHT], 1)
    ratio = np.maximum(widths/heights, heights/widths)
    peak_by_component = np.zeros(count, np.float32)
    lum_by_component = np.zeros(count, np.float32)
    np.maximum.at(peak_by_component, labels.ravel(), peak.ravel())
    np.maximum.at(lum_by_component, labels.ravel(), lum.ravel())
    accepted = (areas <= 260) & (ratio <= 2.7) & (peak_by_component >= .018)
    # Very bright wide stellar cores are allowed, but broad M42-like diffuse
    # components are excluded by the requirement of a high compact peak.
    accepted |= ((areas <= 900) & (ratio <= 2.2) &
                 (lum_by_component > .78) & (peak_by_component > .22))
    accepted[0] = False
    classes = np.zeros(count, np.uint8)
    classes[accepted & (areas <= 10) & (peak_by_component < .09)] = 1
    classes[accepted & (classes == 0) & (areas <= 65) & (peak_by_component < .23)] = 2
    classes[accepted & (classes == 0)] = 3
    classes[accepted & (lum_by_component > .82) & (peak_by_component > .35)] = 4
    classes[0] = 0
    categories = classes[labels]
    if not np.any(categories):
        return StarLayers(rgb.copy(), zeros, np.zeros((h, w), np.float32))
    masks = []
    feathered = []
    for category, diameter, feather in ((1, 7, 1.4), (2, 15, 2.2),
                                        (3, 29, 4.0), (4, 131, 15.0)):
        seed = (categories == category).astype(np.uint8)
        area = cv2.dilate(seed, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                                         (diameter, diameter)))
        masks.append(area)
        feathered.append(cv2.GaussianBlur(area.astype(np.float32), (0, 0), feather))
    # Do not remove sources across the sky/ground boundary. Feather only the
    # actual selected stellar footprints, leaving diffuse background intact.
    mask = np.maximum.reduce(feathered)*sky
    mask = np.clip(mask, 0, 1).astype(np.float32)
    _check(token)
    # Repeated local 5px medians suppress point-source peaks while retaining
    # diffuse nebula texture. Unlike inpainting, this still has valid source
    # evidence when hundreds of stars overlap in the Milky Way field.
    median = rgb.copy()
    for _ in range(6):
        median = cv2.medianBlur(median, 5)
    continuum = median
    if np.any(categories == 4):
        # Median filtering removes compact stars without flattening crowded
        # nebulosity. A few saturated stars need a much wider, feathered local
        # fill so their warm/blue optical wings move into the signed star layer.
        bright_keep = 1-masks[3].astype(np.float32)
        bright_fill, support = _normalized_fill(median, bright_keep, 28.0)
        broad_fill = cv2.GaussianBlur(median, (0, 0), 42.0)
        bright_fill = np.where((support > .015)[..., None], bright_fill, broad_fill)
        # Keep the local median where it still contains extended gas. Inside
        # the bright stellar core the median retains the peak, so keep the
        # broad fill there and taper its contribution outside the core.
        diffuse = _extended_color_support(median)
        core = cv2.GaussianBlur((categories == 4).astype(np.float32), (0, 0), 3.0)
        blend = (feathered[3] * (1 - diffuse * (1 - core)))[..., None]
        continuum = continuum*(1-blend)+bright_fill*blend
    continuum = np.clip(continuum, 0, 1)
    starless = (rgb*(1-mask[..., None])+continuum*mask[..., None]).astype(np.float32)
    stars = rgb-starless
    _check(token)
    return StarLayers(starless, stars, mask)


def separate_tile(rgb_crop: np.ndarray, sky_weight: np.ndarray, token=None) -> StarLayers:
    """Tile version; callers trim ``TILE_HALO`` pixels after processing."""
    return separate_stars(rgb_crop, sky_weight, token)
