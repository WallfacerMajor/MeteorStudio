"""Local mask geometry for connected meteor paint strokes.

The caller supplies its normal single-stroke mask builder. Connectivity uses
only the unfeathered paint core; compositing uses the original feathered masks.
All arrays are bounded by stroke/group rectangles, never by the full canvas.
"""

from __future__ import annotations

from copy import copy
from dataclasses import is_dataclass, replace
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np


Box = tuple[int, int, int, int]
MaskCrop = Callable[[object, int, int], tuple[np.ndarray, Box] | None]


def _clone(stroke: object, **changes: object) -> object:
    if is_dataclass(stroke):
        return replace(stroke, **changes)
    result = copy(stroke)
    for name, value in changes.items():
        setattr(result, name, value)
    return result


def _core_crop(stroke: object, width: int, height: int, mask_crop: MaskCrop):
    built = mask_crop(_clone(stroke, feather=0, erase=False), width, height)
    if built is None:
        return None
    alpha, box = built
    core = np.asarray(alpha) > 0.5
    if not core.any():
        return None
    # The mask builder may include padding. Trim it before pair comparisons.
    ys, xs = np.nonzero(core)
    x0, y0, _x1, _y1 = box
    sx0, sy0 = int(xs.min()), int(ys.min())
    sx1, sy1 = int(xs.max()) + 1, int(ys.max()) + 1
    return core[sy0:sy1, sx0:sx1], (x0 + sx0, y0 + sy0, x0 + sx1, y0 + sy1)


def _expanded_core(a):
    core, (x0, y0, x1, y1) = a
    dilated = cv2.dilate(
        np.pad(core.astype(np.uint8), 1), np.ones((3, 3), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return dilated, (x0 - 1, y0 - 1, x1 + 1, y1 + 1)


def _touches_eight_neighbors(a, b, expanded_a=None) -> bool:
    a_core, (ax0, ay0, ax1, ay1) = a
    b_core, (bx0, by0, bx1, by1) = b
    # Half-open boxes: equality of one's end and the other's start means that
    # their boundary pixels are immediate neighbors, not that they overlap.
    if ax0 > bx1 or bx0 > ax1 or ay0 > by1 or by0 > ay1:
        return False
    dilated_a, (dx0, dy0, dx1, dy1) = expanded_a if expanded_a is not None else _expanded_core(a)
    x0, y0 = max(dx0, bx0), max(dy0, by0)
    x1, y1 = min(dx1, bx1), min(dy1, by1)
    if x0 >= x1 or y0 >= y1:
        return False
    return bool(np.any(
        dilated_a[y0 - dy0:y1 - dy0, x0 - dx0:x1 - dx0]
        & b_core[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
    ))


def connected_components_for_paints(
    strokes: Sequence[object], width: int, height: int,
    eligible: Callable[[int, object], bool] | None,
    mask_crop: MaskCrop,
    compatible: Callable[[object, object], bool] | None = None,
) -> list[list[int]]:
    """Return ordered index components of eligible paints touching in 8-neighbor pixels.

    ``eligible(index, stroke)`` gates each paint. ``compatible(a, b)`` can
    prevent different sources or editing states from joining even when touching.
    Every eligible isolated paint appears as a one-item component. Erasers are
    excluded; pass relevant eraser indices to ``union_group_mask`` separately.
    """
    if width <= 0 or height <= 0:
        raise ValueError("canvas dimensions must be positive")
    prepared = []
    for index, stroke in enumerate(strokes):
        if getattr(stroke, "erase", False) or not getattr(stroke, "points", None):
            continue
        if eligible is not None and not eligible(index, stroke):
            continue
        core = _core_crop(stroke, width, height, mask_crop)
        if core is not None:
            prepared.append((index, stroke, core))

    parent = {index: index for index, _stroke, _core in prepared}

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for position, (index, stroke, core) in enumerate(prepared):
        for other_index, other_stroke, other_core in prepared[:position]:
            if compatible is not None and not compatible(stroke, other_stroke):
                continue
            if _touches_eight_neighbors(core, other_core):
                parent[root(index)] = root(other_index)

    grouped: dict[int, list[int]] = {}
    for index, _stroke, _core in prepared:
        grouped.setdefault(root(index), []).append(index)
    return sorted(grouped.values(), key=lambda indices: indices[0])


def directly_touching_paints(
    strokes: Sequence[object], fresh_index: int, width: int, height: int,
    eligible: Callable[[int, object], bool] | None,
    mask_crop: MaskCrop,
) -> list[int]:
    """Return existing paints directly touching one new paint's unfeathered core.

    This deliberately does not follow transitive connections through other
    strokes. ``eligible(index, stroke)`` filters existing candidates only.
    """
    if width <= 0 or height <= 0:
        raise ValueError("canvas dimensions must be positive")
    fresh = strokes[fresh_index]
    if getattr(fresh, "erase", False) or not getattr(fresh, "points", None):
        return []
    fresh_core = _core_crop(fresh, width, height, mask_crop)
    if fresh_core is None:
        return []
    expanded_fresh = _expanded_core(fresh_core)
    touching = []
    for index, stroke in enumerate(strokes):
        if index == fresh_index or getattr(stroke, "erase", False) or not getattr(stroke, "points", None):
            continue
        if eligible is not None and not eligible(index, stroke):
            continue
        core = _core_crop(stroke, width, height, mask_crop)
        if core is not None and _touches_eight_neighbors(fresh_core, core, expanded_fresh):
            touching.append(index)
    return touching


def union_group_mask(
    strokes: Sequence[object], indices: Iterable[int], width: int, height: int,
    mask_crop: MaskCrop,
) -> tuple[np.ndarray, Box] | None:
    """Apply paint and erase masks in original stroke order within a local ROI.

    Paints use per-pixel maximum; erasers subtract only paint already present.
    Each stroke keeps its own width and feather. Erasers cannot expand the ROI.
    """
    if width <= 0 or height <= 0:
        raise ValueError("canvas dimensions must be positive")
    ordered = sorted(set(indices))
    layers = []
    paint_boxes = []
    for index in ordered:
        stroke = strokes[index]
        if not getattr(stroke, "points", None):
            continue
        built = mask_crop(_clone(stroke, erase=False), width, height)
        if built is None:
            continue
        alpha, box = built
        layers.append((bool(getattr(stroke, "erase", False)), np.asarray(alpha), box))
        if not getattr(stroke, "erase", False):
            paint_boxes.append(box)
    if not paint_boxes:
        return None
    x0 = min(box[0] for box in paint_boxes)
    y0 = min(box[1] for box in paint_boxes)
    x1 = max(box[2] for box in paint_boxes)
    y1 = max(box[3] for box in paint_boxes)
    union = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for erase, alpha, (sx0, sy0, sx1, sy1) in layers:
        ix0, iy0 = max(x0, sx0), max(y0, sy0)
        ix1, iy1 = min(x1, sx1), min(y1, sy1)
        if ix0 >= ix1 or iy0 >= iy1:
            continue
        dest = union[iy0 - y0:iy1 - y0, ix0 - x0:ix1 - x0]
        src = alpha[iy0 - sy0:iy1 - sy0, ix0 - sx0:ix1 - sx0]
        if erase:
            dest *= 1.0 - src
        else:
            np.maximum(dest, src, out=dest)
    return np.clip(union, 0.0, 1.0), (x0, y0, x1, y1)
