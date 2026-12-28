"""Image-measured bright-star and skyline safeguards for diffuse signals."""
from __future__ import annotations

import cv2
import numpy as np


def paired_halo(star_luma, continuum_luma, sky, *, feather=0, sample_fit=False):
    """Restrict the guard to resolved stellar PSFs in the signed pair."""
    residual = star_luma-continuum_luma
    contrast = residual-cv2.GaussianBlur(residual, (0, 0), 5)
    seeds = ((residual > .21) & (contrast > .13) & (star_luma > .71) & (sky > .65))
    strong = seeds & (residual > .36) & (star_luma > .84)
    guard = cv2.dilate(seeds.astype(np.float32),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    if sample_fit:
        # For sampling, follow nearby residual wings rather than blanketing
        # every bright seed with an analysis-scale color guard.
        wider = cv2.dilate(strong.astype(np.float32),
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        wing = ((residual > .018) | (contrast > .014))
        guard = np.maximum(guard, wider*wing)
    else:
        guard = np.maximum(guard, cv2.dilate(strong.astype(np.float32),
                                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))))
    if feather:
        return np.clip(cv2.GaussianBlur(guard, (0, 0), feather)*1.35, 0, 1)
    return guard


def bright_star_halo(luma, sky, *, feather=7):
    """Protect observed PSF extent, including wings of large bright stars.

    Compact local peaks seed measured connected wings. A diffuse bright cloud
    without a peak cannot seed a protection circle.
    """
    field = np.asarray(luma, np.float32)
    background = cv2.GaussianBlur(field, (0, 0), 17)
    contrast = np.maximum(field-background, 0)
    highpass = field-cv2.GaussianBlur(field, (0, 0), 2.5)
    maxima = field >= cv2.dilate(field, np.ones((5, 5), np.uint8))
    seeds = np.argwhere(maxima & (field > .68) & (highpass > .13) & (sky > .5))
    if not len(seeds):
        return np.zeros(field.shape, np.float32)
    wings = ((contrast > .018) & (field > .2)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(wings, 8)
    output = np.zeros(field.shape, np.uint8)
    h, w = field.shape
    for y, x in seeds:
        component = labels[y, x]
        if component == 0 or component >= count:
            continue
        sx, sy, sw, sh, area = stats[component]
        if area > 5000 or max(sw, sh) > min(h, w)*.22:
            continue
        radius = min(90, max(7, int(max(sw, sh)*.60+4)))
        cv2.circle(output, (int(x), int(y)), radius, 255, -1)
    if feather:
        return np.clip(cv2.GaussianBlur(output.astype(np.float32)/255, (0, 0), feather)*1.3, 0, 1)
    return output.astype(np.float32)/255
