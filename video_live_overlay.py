"""Photometry confined to measured real-time meteor residuals."""
from __future__ import annotations

import math

import cv2
import numpy as np


_BGR_LUMA = np.asarray((.114, .587, .299), np.float32)


def local_source_difference(delta, source, distance, thickness):
    """Remove a supported local brightness/color offset before isolating the track."""
    step = max(1, math.ceil(math.sqrt(distance.size / 12000)))
    nearby = distance[::step, ::step]
    ring = (nearby >= thickness) & (nearby <= 3 * thickness)
    if np.count_nonzero(ring) < 48:
        return None
    differences = delta[::step, ::step][ring]
    chromatic_offset = np.median(differences, axis=0)
    variation = np.median(np.abs(differences - chromatic_offset), axis=0)
    if np.max(np.abs(chromatic_offset)) > 55 or np.max(variation) > 16:
        return None
    delta -= chromatic_offset
    background = np.median(source[::step, ::step][ring], axis=0)
    return tuple(float(value) for value in background)


def remove_shifted_starlight(delta, luma, reference, distance, thickness, threshold):
    """Subtract compact, displaced reference stars with positive and negative evidence."""
    negative_pixels = luma < -max(2., .65 * threshold)
    if not np.any(negative_pixels):
        return
    radius = max(4, min(8, round(thickness / 5)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 3, 2 * radius + 3))
    clean = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pattern = cv2.morphologyEx(clean, cv2.MORPH_TOPHAT, kernel)
    candidates = (pattern >= max(9., threshold * 1.5)) & (distance < 3 * thickness)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(candidates.astype(np.uint8), 8)
    height, width = luma.shape
    negative = np.bincount(labels[negative_pixels], minlength=count)
    suspects = [i for i in range(1, count) if negative[i] and 3 <= stats[i, cv2.CC_STAT_AREA] <= 4 * radius ** 2]
    suspects.sort(key=lambda i: -negative[i])
    if not suspects:
        return
    observed = cv2.morphologyEx(clean + luma, cv2.MORPH_TOPHAT, kernel)
    for index in suspects[:48]:
        x, y, w, h, _ = stats[index]
        if max(w, h) > 1.7 * min(w, h) or max(w, h) > 2 * radius + 1:
            continue
        cx, cy = (round(value) for value in centers[index])
        if not radius * 2 <= cx < width - radius * 2 or not radius * 2 <= cy < height - radius * 2:
            continue
        left, top = cx - 2 * radius, cy - 2 * radius
        reference_roi = pattern[top:cy + 2 * radius + 1, left:cx + 2 * radius + 1]
        source_roi = observed[top:cy + 2 * radius + 1, left:cx + 2 * radius + 1]
        template = reference_roi[radius:3 * radius + 1, radius:3 * radius + 1].copy()
        peak = float(template.max())
        template[template < .16 * peak] = 0.
        matched = cv2.matchTemplate(source_roi, template, cv2.TM_CCOEFF_NORMED)
        _, confidence, _, (ox, oy) = cv2.minMaxLoc(matched)
        if confidence < .82 or (ox == radius and oy == radius):
            continue
        shift = math.hypot(ox - radius, oy - radius)
        if not .75 <= shift <= radius:
            continue
        side = template.shape[0]
        original_point = np.zeros_like(reference_roi)
        shifted_point = np.zeros_like(reference_roi)
        original_point[radius:radius + side, radius:radius + side] = template
        shifted_point[oy:oy + side, ox:ox + side] = template
        point_difference = shifted_point - original_point
        positive = np.maximum(point_difference, 0.)
        core = positive >= max(2., .22 * peak)
        region = luma[top:top + reference_roi.shape[0], left:left + reference_roi.shape[1]]
        if not np.any(core & (region > threshold)):
            continue
        if np.count_nonzero((point_difference < -.22 * peak) & (region < -.65 * threshold)) < 3:
            continue
        outskirts = (original_point == 0) & (shifted_point == 0)
        if np.count_nonzero(outskirts) < 8:
            continue
        within_track = distance[top:top + reference_roi.shape[0], left:left + reference_roi.shape[1]] == 0
        near_light = outskirts & within_track & (region > threshold)
        level = float(np.median(region[outskirts]))
        if np.count_nonzero(near_light) >= 5:
            level = max(level, float(np.quantile(region[near_light], .35)))
        gain = float(np.quantile((region[core] - max(0., level)) / positive[core], .70))
        if not .12 <= gain <= 1.6:
            continue
        modified = np.maximum(region - positive * gain, np.minimum(region, max(0., level)))
        ratio = np.where(region > 0, modified / np.maximum(region, .0001), 1)
        delta[top:top + region.shape[0], left:left + region.shape[1]] *= ratio[..., None]
        region[:] = modified


def extend_measured_glow(luma, keep, distance, recent, threshold, thickness):
    """Admit fainter current-frame pixels connected to a known source trace."""
    if not np.any(keep):
        return keep
    measured = (luma > max(2.25, .58 * threshold)) & (distance <= 2.6 * thickness)
    adjacent = cv2.distanceTransform(np.uint8(~keep), cv2.DIST_L2, cv2.DIST_MASK_5) <= thickness
    support = adjacent | recent if recent is not None else adjacent
    measured &= support
    count, labels = cv2.connectedComponents(np.uint8(measured | keep), connectivity=8)
    linked = np.bincount(labels[keep], minlength=count) > 0
    linked[0] = False
    return linked[labels]


def _linear(value):
    value = np.clip(value / 255., 0., 1.)
    return np.where(value <= .04045, value / 12.92, ((value + .055) / 1.055) ** 2.4)


def _encoded(value):
    return 255. * np.where(value <= .0031308, 12.92 * value, 1.055 * value ** (1 / 2.4) - .055)


def _destination_background(source, x0, y0, x1, y1, residual):
    height, width = source.shape[:2]
    radius = 14
    left, right = max(0, x0 - radius), min(width, x1 + radius)
    top, bottom = max(0, y0 - radius), min(height, y1 + radius)
    ring = (source[top:y0:2, left:right:2], source[y1:bottom:2, left:right:2],
            source[y0:y1:2, left:x0:2], source[y0:y1:2, x1:right:2])
    quiet = np.max(residual[::3, ::3], axis=2) < 1.
    inner = source[y0:y1:3, x0:x1:3][quiet]
    samples = np.concatenate([*(part.reshape(-1, 3) for part in ring), inner[::max(1, len(inner) // 1500)]])
    if len(samples) < 24:
        return None
    samples = samples[::max(1, len(samples) // 2200)]
    value = np.median(samples, axis=0)
    if np.median(np.abs(samples - value), axis=0).max() > 28:
        return None
    return value


def add_live_overlay(frame, source, layer):
    """Match the inserted light to the destination frame without caching target pixels."""
    x0, y0, x1, y1 = layer.x0, layer.y0, layer.x1, layer.y1
    region = frame[y0:y1, x0:x1]
    signal = layer.residual
    target_background = _destination_background(source, x0, y0, x1, y1, signal)
    if target_background is None:
        region[:] = np.clip(region.astype(np.float32) + signal, 0, 255).astype(np.uint8)
        return
    donor_background = np.asarray(layer.live_background, np.float32)
    source_light = _linear(donor_background)
    target_light = _linear(target_background)
    old_luma = float(source_light @ _BGR_LUMA)
    new_luma = float(target_light @ _BGR_LUMA)
    ratio = (new_luma + .008) / (old_luma + .008)
    exposure = min(1.35, max(.74, ratio ** .32))
    color = ((target_light + .012) / (new_luma + .012) /
             ((source_light + .012) / (old_luma + .012)))
    chroma = np.clip(color ** .19, .88, 1.12)

    active = np.any(signal > 0., axis=2)
    if not np.any(active):
        return
    raw = signal[active]
    original = region[active].astype(np.float32)
    flash = np.clip((raw.max(axis=1, keepdims=True) - 65.) / 108., 0., 1.)
    incident = _linear(donor_background + raw) - source_light
    adapted = incident * (1. + (exposure * chroma - 1.) * (1. - .82 * flash))
    floor = _linear(original)
    # Compress only the overshooting light, with a single hue-preserving gain.
    allowed = np.divide(1. - floor, adapted, out=np.full_like(adapted, np.inf), where=adapted > 1e-7)
    limited = adapted * np.minimum(1., allowed.min(axis=1, keepdims=True))
    adjusted = np.maximum(_encoded(floor + limited) - original, 0.)
    # A true saturated source flash keeps most of its original contrast.
    increment = adjusted * (1. - .72 * flash) + raw * (.72 * flash)
    headroom = np.divide(255. - original, increment, out=np.full_like(increment, np.inf), where=increment > 1e-7)
    result = original + increment * np.minimum(1., headroom.min(axis=1, keepdims=True))
    region[active] = np.clip(np.rint(result), 0, 255).astype(np.uint8)
