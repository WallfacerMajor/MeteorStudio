"""Validate ambiguous short gaps between meteor tracks from local source pixels.

Only a geometric shortlist reaches the decoder. This module never scans or
classifies the whole video and never changes candidate decisions itself.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np


def _value(item, name, default=None):
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def _line(item, width: int, height: int) -> np.ndarray | None:
    lines = _value(item, "lines") or []
    if not lines:
        return None
    try:
        line = max(lines, key=lambda part: math.hypot((part[2] - part[0]) * width,
                                                       (part[3] - part[1]) * height))
        points = np.asarray(line[:4], np.float32) * (width, height, width, height)
    except (IndexError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(points)) or not np.all((points >= 0) &
            (points <= np.asarray((width, height, width, height)))):
        return None
    return points.reshape(2, 2)


def short_gap_geometry(left, right, fps: float, width: int, height: int) -> bool:
    """Conservative prefilter; original pixel motion must still pass."""
    first_end = int(_value(left, "last_frame", _value(left, "frame"))) + 1
    second_start = int(_value(right, "frame"))
    gap = second_start - first_end
    if not 2 <= gap <= max(3, round(1.2 * fps)):
        return False
    a, b = _line(left, width, height), _line(right, width, height)
    if a is None or b is None:
        return False
    av, bv = a[1] - a[0], b[1] - b[0]
    an, bn = float(np.linalg.norm(av)), float(np.linalg.norm(bv))
    if min(an, bn) < 8 or abs(float(np.dot(av, bv) / (an * bn))) < .965:
        return False
    centers = np.asarray((a.mean(axis=0), b.mean(axis=0)))
    travel = centers[1] - centers[0]
    travel_length = float(np.linalg.norm(travel))
    if travel_length < 12 or travel_length > max(110.0, 6.0 * gap * width / 960):
        return False
    axis = travel / travel_length
    points = np.concatenate((a, b))
    offsets = points - centers[0]
    sideways = np.abs(offsets[:, 0] * axis[1] - offsets[:, 1] * axis[0])
    if float(sideways.max()) > max(20.0, .035 * min(width, height)):
        return False
    endpoint_distance = min(float(np.linalg.norm(x - y)) for x in a for y in b)
    if endpoint_distance > max(110.0, 4.0 * gap * width / 960):
        return False
    return True


def verify_short_gap(video_path: str | Path, left, right, fps: float,
                     width: int, height: int, cancel_event=None,
                     debug: dict | None = None, excluded_mask=None) -> bool:
    """Require a thin, advancing, nearly continuous source-pixel signal."""
    if not short_gap_geometry(left, right, fps, width, height):
        return False
    first = max(int(_value(left, "frame")),
                int(_value(left, "last_frame", _value(left, "frame"))) - 2)
    gap_start = int(_value(left, "last_frame", first)) + 1
    gap_end = int(_value(right, "frame"))
    last = min(int(_value(right, "last_frame", gap_end)), gap_end + 2)
    a, b = _line(left, width, height), _line(right, width, height)
    centers = np.asarray((a.mean(axis=0), b.mean(axis=0)))
    axis = (centers[1] - centers[0]).astype(np.float32)
    axis /= np.linalg.norm(axis)
    points = np.concatenate((a, b))
    origin = points.mean(axis=0)
    margin = max(28, round(.015 * min(width, height)))
    x0 = max(0, math.floor(float(points[:, 0].min())) - margin)
    y0 = max(0, math.floor(float(points[:, 1].min())) - margin)
    x1 = min(width, math.ceil(float(points[:, 0].max())) + margin + 1)
    y1 = min(height, math.ceil(float(points[:, 1].max())) + margin + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        return False
    cursor = None
    def read(index):
        nonlocal cursor
        index = max(0, index)
        if cursor != index:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        cursor = index + 1
        return cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) if ok else None
    try:
        before = read(first - 3)
        after = read(last + 3)
        if before is None or after is None:
            return False
        clean = np.minimum(before, after).astype(np.float32)
        yy, xx = np.indices(clean.shape, dtype=np.float32)
        x, y = xx + x0 - origin[0], yy + y0 - origin[1]
        along = x * axis[0] + y * axis[1]
        across = np.abs(x * axis[1] - y * axis[0])
        corridor = across <= max(14.0, .008 * min(width, height))
        if excluded_mask is not None:
            native_mask = cv2.resize(excluded_mask, (width, height),
                                     interpolation=cv2.INTER_NEAREST)[y0:y1, x0:x1]
            corridor &= native_mask == 0
        positions = []
        active_gap = 0
        for frame_number in range(first, last + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("扫描已取消")
            frame = read(frame_number)
            if frame is None:
                return False
            residual = np.maximum(frame.astype(np.float32) - clean, 0)
            strong = (residual >= 24) & corridor
            count, labels, stats, _ = cv2.connectedComponentsWithStats(strong.astype(np.uint8), 8)
            components = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 6]
            if not components:
                positions.append(float("nan"))
                continue
            component = max(components, key=lambda i: float(residual[labels == i].sum()))
            selected = labels == component
            positions.append(float(np.percentile(along[selected], 85)))
            if gap_start <= frame_number < gap_end:
                active_gap += 1
        gap_length = gap_end - gap_start
        if active_gap < max(3, math.ceil(.75 * gap_length)):
            return False
        valid = [(frame, pos) for frame, pos in zip(range(first, last + 1), positions)
                 if math.isfinite(pos)]
        if len(valid) < 6:
            return False
        times = np.asarray([row[0] for row in valid], np.float32)
        locations = np.asarray([row[1] for row in valid], np.float32)
        correlation = float(np.corrcoef(times, locations)[0, 1])
        if (not math.isfinite(correlation) or correlation < .8 or
                locations[-1] - locations[0] < max(20.0, .08 * np.linalg.norm(centers[1] - centers[0]))):
            return False
        gap_positions = positions[gap_start - first:gap_end - first]
        steps = [right - left for left, right in zip(gap_positions, gap_positions[1:])
                 if math.isfinite(left) and math.isfinite(right)]
        if debug is not None:
            debug.update(first=first, gap_start=gap_start, gap_end=gap_end,
                         positions=positions, gap_steps=steps, correlation=correlation,
                         active_gap=active_gap)
        # Many cameras encode pairs of effectively duplicate temporal frames.
        if (len(steps) < max(2, gap_length - 3) or
                sum(step > 1.5 for step in steps) < max(4, math.ceil(.4 * len(steps))) or
                min(steps) < -8):
            return False
        positive = [step for step in steps if step > 1.5]
        if max(steps) > max(80.0, 4 * float(np.median(positive))):
            return False
        if any(not math.isfinite(positions[i]) and not math.isfinite(positions[i + 1]) and
               not math.isfinite(positions[i + 2]) for i in range(len(positions) - 2)):
            return False
        return True
    finally:
        capture.release()
