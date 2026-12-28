"""Evidence of a warm light moving down the same axis in three exposures."""
from itertools import product
from datetime import datetime

import cv2
import numpy as np


def _warm_segments(delta, valid):
    red, green, blue = np.moveaxis(delta, -1, 0)
    warmth = red - .60 * green - .40 * blue
    luminance = .45 * red + .45 * green + .10 * blue
    warm_ridge = np.where(luminance[3:-3] >= 14, warmth[3:-3], 0).max(axis=0)
    warm_wings = np.maximum(warmth[:3].mean(axis=0), warmth[-3:].mean(axis=0))
    illuminated = (warm_ridge >= 11) & ((warm_ridge - np.maximum(warm_wings, 0)) >= 9) & valid
    # Several separated pulses or a warm steady line can support motion. A
    # cluster of isolated bright stars cannot supply sufficient axial density.
    density = np.convolve(illuminated, np.ones(11, dtype=np.int16), mode="same")
    supported = density >= 7
    edges = np.flatnonzero(np.diff(np.r_[False, supported, False]))
    return [(left + right - 1, right - left) for left, right in edges.reshape(-1, 2)
            if right - left >= 12]


def moving_warm_light(frames, current_index, start, end, capture_time):
    """Confirm narrow warm signal at separated, speed-consistent positions.

    The candidate supplies only the search axis. Adjacent exposures do not
    need their own model proposals. Samples stay within a short optical strip.
    """
    if len(frames) < 4 or not 0 <= current_index < len(frames) or frames[current_index] is None:
        return False
    image = frames[current_index]
    if image.ndim != 3 or image.shape[-1] != 3:
        return False
    first, last = np.asarray((start, end), dtype=np.float32)
    vec = last - first
    length = float(np.linalg.norm(vec))
    if length < 14:
        return False
    height, width = image.shape[:2]
    axis = vec / length
    normal = np.array([-axis[1], axis[0]])
    extent = round(min(length * 5.4, .17 * np.hypot(width, height), 220))
    middle = (first + last) / 2
    offsets = np.arange(-extent, extent + 1, dtype=np.float32)
    points = middle + offsets[:, None] * axis
    locations = (points[None] + np.arange(-8, 9, dtype=np.float32)[:, None, None] * normal).astype(np.float32)
    inside = ((locations[..., 0] >= 0) & (locations[..., 0] < width - 1)
              & (locations[..., 1] >= 0) & (locations[..., 1] < height - 1))
    valid = np.all(inside, axis=0)
    if np.count_nonzero(valid) < 3 * length:
        return False
    x0, y0 = np.maximum(np.floor(locations.min(axis=(0, 1))).astype(int) - 1, 0)
    x1, y1 = np.minimum(np.ceil(locations.max(axis=(0, 1))).astype(int) + 2, [width, height])
    grid = locations - np.array((x0, y0), dtype=np.float32)
    inputs = {i: cv2.remap(frame[y0:y1, x0:x1], grid, None, cv2.INTER_LINEAR)
              for i, frame in enumerate(frames) if frame is not None and frame.shape == image.shape}
    if len(inputs) < 4:
        return False
    reference = np.median(np.stack(list(inputs.values())), axis=0).astype(np.float32)
    # Segment centers use primary-sample units (one pixel per two integer values).
    tracks = {i: [(mid / 2 - extent, span) for mid, span in _warm_segments(strip - reference, valid)]
              for i, strip in inputs.items()}
    selected = [(at, span) for at, span in tracks[current_index]
                if abs(at) <= (length + span) * .45 and span >= min(24, .42 * length)]
    if not selected:
        return False
    for beginning in range(max(0, current_index - 2), min(current_index, len(frames) - 3) + 1):
        exposures = [selected if i == current_index else tracks.get(i, ())
                     for i in range(beginning, beginning + 3)]
        for (a, na), (b, nb), (c, nc) in product(*exposures):
            v1, v2 = b - a, c - b
            speed = max(abs(v1), abs(v2))
            if (v1 * v2 > 0 and min(abs(v1), abs(v2)) >= max(12, .60 * min(na, nb, nc))
                    and speed <= max(length * 2.8, 40) and abs(v1 - v2) <= .26 * speed
                    and min(na, nb, nc) >= .36 * max(na, nb, nc)):
                try:
                    ta, tb, tc = [datetime.strptime(capture_time(i), "%Y:%m:%d %H:%M:%S")
                                  for i in range(beginning, beginning + 3)]
                except (TypeError, ValueError):
                    # Unknown cadence cannot distinguish a photographic stack
                    # from near-consecutive frames of a single real meteor.
                    break
                dt1, dt2 = (tb - ta).total_seconds(), (tc - tb).total_seconds()
                if min(dt1, dt2) < 6:
                    break
                va, vb = v1 / dt1, v2 / dt2
                if abs(va - vb) <= .30 * max(abs(va), abs(vb)):
                    return True
    return False
