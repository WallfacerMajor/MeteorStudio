"""Optional low-priority short ridge review on first-pass proxy pixels.

The returned regions are unverified proposals, never meteor labels. No model,
RAW decode, filename, or fixed sky cut is used here.
"""
from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np


def _gray(rgb: np.ndarray) -> np.ndarray:
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)


def _sorted_percentile(sorted_values: np.ndarray, fraction: float) -> float:
    position = (len(sorted_values) - 1) * fraction
    lower = int(position)
    return float(sorted_values[lower] * (1 - (position - lower))
                 + sorted_values[min(lower + 1, len(sorted_values) - 1)] * (position - lower))


def _translate_neighbor(gray: np.ndarray, center: np.ndarray) -> tuple[np.ndarray, tuple[float, float], float]:
    # Work at quarter scale. Both stars and static terrain contribute to the
    # registration, with no feature detector or model invocation.
    tiny_neighbor = cv2.resize(gray, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    tiny_center = cv2.resize(center, None, fx=.25, fy=.25, interpolation=cv2.INTER_AREA)
    edge_neighbor = tiny_neighbor - cv2.GaussianBlur(tiny_neighbor, (0, 0), 3)
    edge_center = tiny_center - cv2.GaussianBlur(tiny_center, (0, 0), 3)
    (dx, dy), response = cv2.phaseCorrelate(edge_neighbor, edge_center)
    dx, dy = float(dx * 4), float(dy * 4)
    if not np.isfinite(dx + dy) or abs(dx) > 32 or abs(dy) > 32 or response < .025:
        dx = dy = 0.0
    transform = np.float32([[1, 0, dx], [0, 1, dy]])
    return (cv2.warpAffine(gray, transform, (center.shape[1], center.shape[0]),
                           flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101),
            (dx, dy), float(response))


def _component_regions(joint: np.ndarray, threshold: float) -> list[dict[str, Any]]:
    # A 2 px gap is tolerated along any orientation. Connectivity is used for
    # proposal generation; all strength checks use the original difference.
    ridge = np.uint8(joint >= threshold)
    ridge = cv2.morphologyEx(ridge, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(ridge, 8)
    regions: list[dict[str, Any]] = []
    for label in range(1, count):
        x, y, width, height, area = [int(v) for v in stats[label]]
        if area < 7 or max(width, height) < 8 or max(width, height) > 90:
            continue
        yy, xx = np.nonzero(labels[y:y + height, x:x + width] == label)
        xy = np.column_stack((xx + x, yy + y)).astype(np.float32)
        weights = joint[yy + y, xx + x].clip(min=0) + .1
        midpoint = np.average(xy, axis=0, weights=weights)
        centered = xy - midpoint
        covariance = (centered * weights[:, None]).T @ centered / weights.sum()
        values, vectors = np.linalg.eigh(covariance)
        values = np.maximum(values, 0)
        direction = vectors[:, 1]
        along = centered @ direction
        across = centered @ vectors[:, 0]
        sorted_along = np.sort(along)
        p5 = _sorted_percentile(sorted_along, .05)
        p95 = _sorted_percentile(sorted_along, .95)
        length = p95 - p5
        spread = float(np.sqrt(values[0]))
        if length < 8 or spread > 2.5 or values[1] / max(values[0], .05) < 7:
            continue
        # Longitudinal support and local side-band veto prevent a compact star
        # residual or a single hot pixel from becoming a short-line proposal.
        bins = np.linspace(float(along.min()), float(along.max()), max(4, int(length / 2) + 1))
        coverage = len(np.unique(np.clip(np.digitize(along, bins), 0, len(bins)))) / (len(bins) + 1)
        if coverage < .55:
            continue
        sample_t = np.linspace(p5, p95,
                               max(10, round(length * 1.5))).astype(np.float32)
        base = midpoint[None, :] + sample_t[:, None] * direction[None, :]
        normal = vectors[:, 0]
        offsets = np.arange(-6, 7, dtype=np.float32)
        xy_sample = base[:, None, :] + offsets[None, :, None] * normal[None, None, :]
        intensities = cv2.remap(joint, xy_sample[..., 0], xy_sample[..., 1], cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT101)
        core = np.max(intensities[:, 5:8], axis=1)
        side = np.median(np.concatenate((intensities[:, :3], intensities[:, -3:]), axis=1), axis=1)
        contrast = _sorted_percentile(np.sort(core - side), .7)
        if contrast < 2.5:
            continue
        start = midpoint + p5 * direction
        end = midpoint + p95 * direction
        strength = float(np.mean(weights))
        score = contrast * min(length, 30) ** .5 * min(coverage, 1.0) / (1 + spread)
        regions.append({"start": start.tolist(), "end": end.tolist(),
                        "midpoint": midpoint.tolist(), "length": length,
                        "width_sigma": spread, "coverage": coverage,
                        "contrast": contrast, "strength": strength,
                        "score": score})
    regions.sort(key=lambda item: item["score"], reverse=True)
    return regions


def analyze_three(prev_rgb: np.ndarray, center_rgb: np.ndarray, next_rgb: np.ndarray,
                  valid_region: np.ndarray | None = None) -> dict[str, Any]:
    start_time = time.perf_counter()
    prev, center, next_ = map(_gray, (prev_rgb, center_rgb, next_rgb))
    if prev.shape != center.shape or next_.shape != center.shape:
        raise ValueError("All proxies must share the same dimensions")
    prev_aligned, prev_shift, prev_response = _translate_neighbor(prev, center)
    next_aligned, next_shift, next_response = _translate_neighbor(next_, center)
    joint = np.maximum(np.minimum(center - prev_aligned, center - next_aligned), 0)
    valid = None
    if valid_region is not None:
        valid = cv2.resize(valid_region.astype(np.uint8),
                           (center.shape[1], center.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        if not np.any(valid):
            return {"regions": [], "threshold": 2.5, "lit_fraction": 0.0,
                    "registration": [prev_shift, next_shift],
                    "response": [prev_response, next_response],
                    "seconds": time.perf_counter() - start_time,
                    "skipped_dense": False}
        joint *= valid
    threshold = 2.5
    # When >5% of the effective field lights up, local translation is not
    # reliable enough for a cheap short-line decision. Fail closed for this
    # optional revisit path instead of inspecting thousands of residuals.
    lit_fraction = (float(np.mean(joint[valid] >= threshold)) if valid is not None
                    else float(np.mean(joint >= threshold)))
    if lit_fraction > .05:
        return {"regions": [], "threshold": threshold, "lit_fraction": lit_fraction,
                "registration": [prev_shift, next_shift],
                "response": [prev_response, next_response],
                "seconds": time.perf_counter() - start_time,
                "skipped_dense": True}
    regions = _component_regions(joint, threshold)
    # Reject crowded registration residuals and one-sided brightness changes.
    # A nearby endpoint star is tolerated: density only discounts the score.
    prev_diff = center - prev_aligned
    next_diff = center - next_aligned
    for region in regions:
        x, y = [round(v) for v in region["midpoint"]]
        local = joint[max(0, y - 35):min(center.shape[0], y + 36),
                      max(0, x - 35):min(center.shape[1], x + 36)]
        region["local_density"] = float(np.mean(local > threshold))
        a, b = np.asarray(region["start"]), np.asarray(region["end"])
        xy = (a[None, :] + np.linspace(0, 1, max(10, round(region["length"] * 1.5)))[:, None]
              * (b - a)[None, :]).astype(np.float32)
        values_prev = cv2.remap(prev_diff, xy[:, 0:1], xy[:, 1:2], cv2.INTER_LINEAR)[:, 0]
        values_next = cv2.remap(next_diff, xy[:, 0:1], xy[:, 1:2], cv2.INTER_LINEAR)[:, 0]
        region["difference_agreement"] = float(
            np.mean(np.minimum(values_prev, values_next))
            / max(1, np.mean(np.maximum(values_prev, values_next))))
    return {"regions": regions, "threshold": threshold, "lit_fraction": lit_fraction,
            "registration": [prev_shift, next_shift],
            "response": [prev_response, next_response],
            "seconds": time.perf_counter() - start_time,
            "skipped_dense": False}


def _same_track(a: dict, b: dict) -> bool:
    midpoint_distance = float(np.linalg.norm(np.asarray(a["midpoint"]) - b["midpoint"]))
    if midpoint_distance > 45:
        return False
    va = np.asarray(a["end"]) - a["start"]
    vb = np.asarray(b["end"]) - b["start"]
    cosine = abs(float(np.dot(va, vb) / max(np.linalg.norm(va) * np.linalg.norm(vb), 1e-6)))
    return cosine >= .85 and max(a["length"], b["length"]) / min(a["length"], b["length"]) <= 2


def _has_consistent_motion(index: int, proposal: dict, features: dict[int, tuple]) -> tuple[bool, bool]:
    nearby = []
    p_midpoint = np.asarray(proposal["midpoint"])
    p_line = np.asarray(proposal["end"]) - proposal["start"]
    p_direction = p_line / max(np.linalg.norm(p_line), 1e-6)
    p_length = proposal["length"]
    for step in (-3, -2, -1, 1, 2, 3):
        feature = features.get(index + step)
        if feature is None:
            continue
        mids, directions, lengths = feature
        if not len(mids):
            continue
        distances = np.linalg.norm(mids - p_midpoint, axis=1)
        ratios = np.maximum(lengths, p_length) / np.minimum(lengths, p_length)
        valid = (distances <= 45) & (np.abs(directions @ p_direction) >= .85) & (ratios <= 2)
        if np.any(valid):
            nearest = np.argmin(np.where(valid, distances, np.inf))
            nearby.append((step, mids[nearest]))
    velocities = [(midpoint - p_midpoint) / step for step, midpoint in nearby]
    motion = any(4 < np.linalg.norm(v1) < 40 and np.linalg.norm(v1 - v2) < 4
                 for k, v1 in enumerate(velocities) for v2 in velocities[k + 1:])
    return bool(motion), bool(nearby)


def compact_regions(regions: list[dict], limit: int = 96) -> list[list[float]]:
    """Bound checkpoint/cache footprint; keep only what sequence scoring uses."""
    return [[round(float(value), 5) for value in (
        *region["start"], *region["end"], *region["midpoint"],
        region["length"], region["score"], region["local_density"],
        region["difference_agreement"])]
        for region in regions[:limit]]


def rank_short_summaries(summaries: list[list[list[float]]],
                         eligible_indices: set[int],
                         image_shapes: list[tuple[int, int]]) -> dict[str, Any]:
    """Score ordered first-pass summaries without reading an image or model."""
    if len(summaries) != len(image_shapes):
        raise ValueError("Summary and frame shape counts must match")
    tick = time.perf_counter()
    by_index = {}
    for index in sorted(eligible_indices):
        if index < 0 or index >= len(summaries):
            continue
        rows = summaries[index]
        regions = []
        for row in rows[:96]:
            if len(row) != 10 or not all(np.isfinite(value) for value in row):
                continue
            sx, sy, ex, ey, mx, my, length, score, density, agreement = row
            regions.append({"start": [sx, sy], "end": [ex, ey],
                            "midpoint": [mx, my], "length": length,
                            "score": score, "local_density": density,
                            "difference_agreement": agreement})
        by_index[index] = {"regions": regions}
    features = {}
    for index, detail in by_index.items():
        regions = detail["regions"]
        if regions:
            mids = np.asarray([region["midpoint"] for region in regions], dtype=np.float32)
            lines = np.asarray([np.asarray(region["end"]) - region["start"]
                                for region in regions], dtype=np.float32)
            lengths = np.asarray([region["length"] for region in regions], dtype=np.float32)
            directions = lines / np.maximum(np.linalg.norm(lines, axis=1, keepdims=True), 1e-6)
        else:
            mids = np.empty((0, 2), np.float32)
            directions = np.empty((0, 2), np.float32)
            lengths = np.empty(0, np.float32)
        features[index] = mids, directions, lengths
    features_by_shape = {}
    for index, feature in features.items():
        features_by_shape.setdefault(image_shapes[index], {})[index] = feature
    frame_rows = []
    for index, details in by_index.items():
        height, width = image_shapes[index]
        for region in details["regions"]:
            motion, nearby = _has_consistent_motion(
                index, region, features_by_shape[(height, width)])
            x, y = region["midpoint"]
            factor = .04 if motion else (.7 if nearby else 1.0)
            if min(x, y, width - x, height - y) < 30:
                factor *= .25
            if region["difference_agreement"] < .72:
                factor *= .25
            region["consistent_motion"] = motion
            region["rank_score"] = (region["score"]
                                    * float(np.clip(region["difference_agreement"], 0, 1))
                                    * factor / (1 + 8 * region["local_density"]))
        winner = max(details["regions"], key=lambda p: p["rank_score"], default=None)
        frame_rows.append({"index": index, "score": winner["rank_score"] if winner else 0.0,
                           "proposal": winner, "proposals": len(details["regions"]),
                           "seconds": 0.0, "skipped_dense": False})
    selected = []
    for block_start in range(0, len(summaries), 32):
        block = [row for row in frame_rows if block_start <= row["index"] < block_start + 32]
        if not block:
            continue
        scores = np.asarray([row["score"] for row in block])
        floor = max(6.5, float(np.median(scores) + 1.5 *
                             (np.percentile(scores, 75) - np.percentile(scores, 25))))
        winner = max(block, key=lambda row: row["score"])
        if winner["score"] >= floor:
            selected.append({"index": winner["index"], "score": winner["score"],
                             "proposal": winner["proposal"], "block_floor": floor})
    return {"selected": selected, "frames": frame_rows,
            "scan_seconds": time.perf_counter() - tick}
