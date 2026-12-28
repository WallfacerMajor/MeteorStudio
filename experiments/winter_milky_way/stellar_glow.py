"""Optional source-derived, restrained PSF extension for bright real stars."""
from __future__ import annotations

import cv2
import numpy as np


_LUMA = np.array([.2126, .7152, .0722], np.float32)


def analyze_stellar_glow(rgb_small: np.ndarray, sky_weight: np.ndarray,
                         *, continuum: np.ndarray | None = None) -> np.ndarray:
    """Return a cached RGB additive map; zero outside compact bright sources."""
    rgb = np.asarray(rgb_small, np.float32)
    sky = np.asarray(sky_weight, np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != sky.shape:
        raise ValueError("星晕输入与天空范围尺寸不一致")
    if continuum is not None and continuum.shape != rgb.shape:
        raise ValueError("星晕输入与去星底图尺寸不一致")
    lum = rgb @ _LUMA
    point_signal = lum-cv2.GaussianBlur(lum, (0, 0), 3.)
    maxima = lum >= cv2.dilate(lum, np.ones((5, 5), np.uint8))
    bright = (lum > .55) | ((rgb.max(axis=2) > .80) & (lum > .38))
    seeds = bright & (point_signal > .12) & maxima & (sky > .88)
    if continuum is not None:
        seeds &= (lum - continuum @ _LUMA) > .12
    impulses = np.zeros_like(rgb)
    if np.any(seeds):
        _, _, _, centers = cv2.connectedComponentsWithStats(seeds.astype(np.uint8))
        yy, xx = np.ogrid[-10:11, -10:11]
        radius2 = xx*xx+yy*yy
        rgb_pad = cv2.copyMakeBorder(rgb, 10, 10, 10, 10, cv2.BORDER_REFLECT_101)
        base_pad = (cv2.copyMakeBorder(continuum, 10, 10, 10, 10, cv2.BORDER_REFLECT_101)
                    if continuum is not None else None)
        sky_pad = cv2.copyMakeBorder(sky, 10, 10, 10, 10, cv2.BORDER_REFLECT_101)
        for cx, cy in centers[1:]:
            x, y = round(cx), round(cy)
            box = np.s_[y:y+21, x:x+21]
            patch = rgb_pad[box]
            open_sky = sky_pad[box] > .88
            outer = (radius2 >= 64) & (radius2 <= 100) & open_sky
            if np.count_nonzero(outer) < 15:
                continue
            background = np.median(patch[outer], axis=0)
            contrast = float((rgb[y, x]-background) @ _LUMA)
            if contrast < .20:
                continue
            # A white clipped core carries little color. Recover chromaticity
            # from its measured unsaturated 2–7 px shoulder, above background.
            residual = np.maximum(patch - (base_pad[box] if base_pad is not None else background), 0)
            shoulder_lum = residual @ _LUMA
            shoulder = ((radius2 >= 4) & (radius2 <= 49) & open_sky &
                        (patch.max(axis=2) < .97) & (shoulder_lum > .012))
            core_rgb = np.maximum(rgb[y, x]-background, 0)
            core_color = core_rgb / max(float(core_rgb @ _LUMA), .001)
            if np.count_nonzero(shoulder) >= 4:
                shoulder_color = np.median(residual[shoulder] / shoulder_lum[shoulder, None], axis=0)
                core_clipped = np.max(rgb[y, x]) > .96
                share = .92 if core_clipped else .72
                core_color = (1-share)*core_color + share*shoulder_color
            color = np.clip(.24 + .76*core_color, .54, 1.7)
            impulses[y, x] = color * min(contrast, .85)
    # Two finite PSF scales retain tight star color and a weaker outer glow.
    inner = cv2.GaussianBlur(impulses, (15, 15), 2.1)*1.55
    outer = cv2.GaussianBlur(impulses, (41, 41), 5.7)*2.15
    extension = np.clip(inner+outer, 0, .052)*sky[..., None]
    extension.flags.writeable = False
    return extension
