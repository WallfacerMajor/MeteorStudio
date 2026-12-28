"""Qt compositing state and original-pixel preview/export adapters.

The shared core owns extraction, mask union, source transforms and blending.
This module indexes layers and restricts interactive writes to dirty regions.
"""
from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import tifffile

from meteor_blending import BLEND_MODES, blend_kind, blend_signal
from meteor_composer_core import (
    RAW_SUFFIXES, TIFF_SUFFIXES, Stroke, adjust_composite_base_exposure,
    analyze_composite_candidates, auto_optimized_stroke, build_mask_crop,
    compose_source_roi, detection_preview, export_composite_layers, load_meteor_ranker,
    meteor_source_annotations, place_source_on_canvas, read_image, read_image_for_preview,
    reset_stroke_geometry, stroke_is_transformed, to_uint16, transformed_group_crop,
    transformed_object_crop,
)
from meteor_stroke_groups import directly_touching_paints
from output_paths import output_parent
from ptgui_local_projection import LocalProjectedSource
from studio_qt.modules.composite_cache import (
    MAX_SIGNAL_BYTES, NAMESPACE, LocalSource, PendingPatches, cached_thumbnail, file_identity,
    patch_key, patch_store, unpack,
)


IMAGE_SUFFIXES = RAW_SUFFIXES | TIFF_SUFFIXES | {".jpeg", ".jpg", ".png"}
DEFAULTS = {
    "match_exposure": True, "curve_enabled": False, "curve_shadows": 15,
    "curve_highlights": 25, "preserve_brightness": True, "meteor_brightness": 100,
    "background_cleanup": 70, "auto_optimize": True,
}
BLEND = BLEND_MODES[1]
SETTINGS = (
    DEFAULTS["match_exposure"], DEFAULTS["curve_enabled"], DEFAULTS["curve_shadows"],
    DEFAULTS["curve_highlights"], BLEND, DEFAULTS["preserve_brightness"],
    DEFAULTS["meteor_brightness"], DEFAULTS["background_cleanup"], DEFAULTS["auto_optimize"],
)
GEOMETRY = ("offset_x", "offset_y", "rotation", "length_scale", "width_scale",
            "group_pivot_x", "group_pivot_y", "group_axis_angle")
STYLE = (
    "brightness_override", "background_cleanup_override", "saturation_override",
    "preserve_brightness_override", "match_exposure_override", "blend_mode_override",
    "source_mode", "star_removal", "mask_choke", "black_point_override", "auto_blend_enabled",
    "auto_strength", "auto_black_point", "auto_cleanup", "auto_brightness", "auto_feather",
)


@dataclass(frozen=True)
class MeteorLayer:
    id: str
    source: str
    strokes: tuple[Stroke, ...]
    visible: bool = True
    locked: bool = False
    original_points: tuple = ()
    aligned_points: tuple = ()
    alignment_pending: bool = False
    panorama_exposure_ev: float = 0.0
    panorama_erasures: tuple = ()

    @property
    def primary(self):
        return self.strokes[0]

    @classmethod
    def create(cls, path, stroke):
        key = uuid4().hex
        return cls(key, path, (replace(stroke, group_id=key),), locked=stroke.locked)

    def changed(self, **fields):
        return replace(self, strokes=tuple(
            replace(stroke, **fields) if not stroke.erase else replace(
                stroke, **{k: v for k, v in fields.items() if k in GEOMETRY or k == "source_mode"})
            for stroke in self.strokes
        ))

    def restored(self):
        strokes = tuple(replace(stroke) for stroke in self.strokes)
        for stroke in strokes:
            reset_stroke_geometry(stroke)
        return replace(self, strokes=strokes)

    def switched_source(self, mode):
        if mode == self.primary.source_mode or self.alignment_pending:
            return self
        if not self.original_points or not self.aligned_points:
            return self.changed(source_mode=mode)
        source, target = ((self.aligned_points, self.original_points) if mode == "original"
                          else (self.original_points, self.aligned_points))
        a, b = [complex(*point) for point in source]
        c, d = [complex(*point) for point in target]
        if a == b or c == d:
            return self
        ratio = (d - c) / (b - a)

        def remap(points):
            mapped = [c + (complex(*point) - a) * ratio for point in points]
            return [(point.real, point.imag) for point in mapped]

        strokes = []
        for stroke in self.strokes:
            pivot_x, pivot_y = stroke.group_pivot_x, stroke.group_pivot_y
            if pivot_x is not None and pivot_y is not None:
                pivot_x, pivot_y = remap([(pivot_x, pivot_y)])[0]
            strokes.append(replace(stroke, points=remap(stroke.points), source_mode=mode,
                                   group_pivot_x=pivot_x, group_pivot_y=pivot_y, group_axis_angle=None))
        return replace(self, strokes=tuple(strokes))

    def record(self):
        return asdict(self)

    @classmethod
    def from_record(cls, value):
        return cls(value["id"], value["source"], tuple(Stroke(**s) for s in value["strokes"]),
                   value["visible"], value["locked"], tuple(map(tuple, value.get("original_points", ()))),
                   tuple(map(tuple, value.get("aligned_points", ()))), value.get("alignment_pending", False),
                   value.get("panorama_exposure_ev", 0.0),
                   tuple(tuple(map(tuple, polygon)) for polygon in value.get("panorama_erasures", ())))


def pair_paths(sources, base_paths, mode):
    if mode in ("combined", "panorama"):
        return dict.fromkeys(sources, base_paths[0]) if base_paths else {}
    pairs = {}
    for path in sorted(base_paths, key=lambda name: (Path(name).suffix.lower() not in TIFF_SUFFIXES, name)):
        pairs.setdefault(Path(path).stem.casefold(), path)
    return {source: pairs[Path(source).stem.casefold()] for source in sources
            if Path(source).stem.casefold() in pairs}


def joined(boxes):
    boxes = [box for box in boxes if box is not None]
    if not boxes:
        return None
    return (min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes))


def intersection(a, b):
    if a is None or b is None:
        return None
    box = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return box if box[2] > box[0] and box[3] > box[1] else None


def changed_regions(boxes):
    """Merge overlapping rectangles without filling the gap after a long move."""
    result = []
    for box in filter(None, boxes):
        while any(intersection(box, other) for other in result):
            overlap = [other for other in result if intersection(box, other)]
            result = [other for other in result if not intersection(box, other)]
            box = joined([box, *overlap])
        result.append(box)
    return result


def _shape_image(width, height):
    return np.broadcast_to(np.zeros((1, 1, 3), np.uint8), (height, width, 3))


def preview_strokes(layer, transformed):
    if transformed:
        return layer.strokes
    return tuple(replace(s, offset_x=0., offset_y=0., rotation=0., length_scale=1.,
                         width_scale=1.) for s in layer.strokes)


def layer_crop(layer, width, height, *, transformed=True, bounds_only=False):
    """Provide geometry and alpha using the same mask and warp as the engine."""
    strokes = preview_strokes(layer, transformed)
    shape = _shape_image(width, height)
    if len(strokes) == 1:
        stroke = replace(auto_optimized_stroke(strokes[0]), star_removal=0.)
        return transformed_object_crop(shape, stroke, fast=True, bounds_only=bounds_only)
    clean = [replace(s, star_removal=0.) for s in strokes]
    return transformed_group_crop(shape, clean, list(range(len(clean))), fast=True, bounds_only=bounds_only)


def layer_box(layer, width, height, transformed=True):
    if not layer.visible:
        return None
    result = layer_crop(layer, width, height, transformed=transformed, bounds_only=True)
    return result[3] if result is not None else None


def _rotation(angle):
    angle = np.deg2rad(angle)
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def frame_geometry(layer, width, height):
    stroke = layer.primary
    scale = np.array([max(1, width - 1), max(1, height - 1)])
    points = np.array([p for item in layer.strokes if not item.erase for p in item.points]) * scale
    pivot = (np.array([stroke.group_pivot_x, stroke.group_pivot_y]) * scale
             if stroke.group_pivot_x is not None else points.mean(axis=0))
    axis = stroke.group_axis_angle
    if axis is None:
        delta = points[-1] - points[0]
        axis = np.rad2deg(np.arctan2(delta[1], delta[0]))
    basis = _rotation(axis)
    oriented = (points - pivot) @ basis
    extent = max(item.width for item in layer.strokes if not item.erase) / 2 + 5
    minimum = oriented.min(axis=0) - extent
    maximum = oriented.max(axis=0) + extent
    shift = np.array([stroke.offset_x, stroke.offset_y])
    linear = _rotation(stroke.rotation) @ basis @ np.diag([stroke.length_scale, stroke.width_scale]) @ basis.T
    return scale, pivot, axis, minimum, maximum, shift, linear


def layer_frame(layer, width, height, zoom):
    _, pivot, axis, minimum, maximum, shift, linear = frame_geometry(layer, width, height)
    x0, y0 = minimum
    x1, y1 = maximum
    xm, ym = (minimum + maximum) / 2
    scale_x = max(.01, zoom * layer.primary.length_scale)
    scale_y = max(.01, zoom * layer.primary.width_scale)
    left, right = min(x0, xm - 12 / scale_x), max(x1, xm + 12 / scale_x)
    top, bottom = min(y0, ym - 12 / scale_y), max(y1, ym + 12 / scale_y)
    oriented = {
        "tl": (x0, y0), "tr": (x1, y0), "br": (x1, y1), "bl": (x0, y1),
        "left": (left, ym), "right": (right, ym), "top": (xm, top), "bottom": (xm, bottom),
        "rotate": (xm, top - 25 / scale_y),
    }
    return {name: tuple(pivot + shift + linear @ _rotation(axis) @ point)
            for name, point in oriented.items()}


def transformed_layer(layer, width, height, kind, start, end):
    _, pivot, axis, minimum, maximum, shift, _ = frame_geometry(layer, width, height)
    start, end = np.array(start), np.array(end)
    stroke = layer.primary
    if kind == "move":
        x, y = shift + end - start
        return layer.changed(offset_x=float(x), offset_y=float(y))
    if kind == "rotate":
        before, after = start - pivot - shift, end - pivot - shift
        delta = np.arctan2(after[1], after[0]) - np.arctan2(before[1], before[0])
        rotation = (stroke.rotation + np.rad2deg(delta) + 180) % 360 - 180
        return layer.changed(rotation=float(rotation))
    axis_basis = _rotation(axis + stroke.rotation)
    if kind in ("left", "right"):
        field, current, dimension = "length_scale", stroke.length_scale, 0
    else:
        field, current, dimension = "width_scale", stroke.width_scale, 1
    trailing = kind in ("right", "bottom")
    fixed = minimum[dimension] if trailing else maximum[dimension]
    moving = maximum[dimension] if trailing else minimum[dimension]
    delta = (end - start) @ axis_basis
    scale = float(np.clip(current + delta[dimension] / (moving - fixed), .05, 20.))
    x, y = shift + axis_basis[:, dimension] * fixed * (current - scale)
    return layer.changed(**{field: scale, "offset_x": float(x), "offset_y": float(y)})


def _stroke_points(points, w, h):
    size = np.array([max(1, w - 1), max(1, h - 1)])
    return [(float(x), float(y)) for x, y in np.clip(np.array(points) / size, 0., 1.)]


def add_to_layer(layer, points, width, feather, w, h, *, erase=False, transformed=True):
    if transformed:
        scale, pivot, axis, _, _, shift, linear = frame_geometry(layer, w, h)
        inverse = np.linalg.inv(linear)
        source_points = (np.array(points) - pivot - shift) @ inverse.T + pivot
    else:
        scale = np.array([max(1, w - 1), max(1, h - 1)])
        _, pivot, axis, _, _, _, _ = frame_geometry(layer, w, h)
        source_points, inverse = np.array(points), np.eye(2)
    fresh = replace(layer.primary, points=_stroke_points(source_points, w, h),
                    width=width, feather=feather, erase=erase, auto_score=None,
                    auto_profile=None, brush_shape=tuple(float(v) for v in inverse.ravel()),
                    feather_manual=True)
    # Editing may restore an erased part of this meteor. Include its painted
    # footprint in addition to its currently visible alpha when testing contact.
    existing = tuple(item for item in layer.strokes if not item.erase)
    if not directly_touching_paints(
            [*existing, fresh if not erase else replace(fresh, erase=False)], len(existing), w, h,
            None, lambda stroke, x, y: build_mask_crop([stroke], x, y)):
        return layer
    px, py = pivot / scale
    # If one painted segment becomes a group, keep the old transform pivot
    # and axis instead of letting the new point change earlier placement.
    strokes = tuple(replace(item, group_pivot_x=float(px), group_pivot_y=float(py),
                            group_axis_angle=float(axis)) for item in (*layer.strokes, fresh))
    return replace(layer, strokes=strokes)


def paint_layer(layers, source, points, width, feather, w, h, source_mode="aligned"):
    fresh = Stroke(_stroke_points(points, w, h), width, feather, feather_manual=True, source_mode=source_mode)
    defaults = tuple(getattr(fresh, field) for field in STYLE)
    eligible = [layer for layer in layers if layer.source == source and layer.visible and not layer.locked
                and layer.primary.auto_score is None and not stroke_is_transformed(layer.primary)
                and tuple(getattr(layer.primary, field) for field in STYLE) == defaults]
    owners, paints = [], []
    fresh_box = build_mask_crop([fresh], w, h)[1]
    for layer in eligible:
        box = layer_box(layer, w, h, False)
        if intersection(box, (fresh_box[0] - 1, fresh_box[1] - 1, fresh_box[2] + 1, fresh_box[3] + 1)):
            for stroke in layer.strokes:
                if not stroke.erase:
                    owners.append(layer.id)
                    paints.append(stroke)
    indices = directly_touching_paints(
        [*paints, fresh], len(paints), w, h, None,
        lambda stroke, x, y: build_mask_crop([stroke], x, y))
    touching = {owners[index] for index in indices}
    if not touching:
        layer = MeteorLayer.create(source, fresh)
        return [*layers, layer], layer.id
    group = [layer for layer in eligible if layer.id in touching]
    lead = group[0]
    all_strokes = [stroke for layer in group for stroke in layer.strokes]
    strokes = tuple(replace(stroke, group_id=lead.id, group_pivot_x=None,
                            group_pivot_y=None, group_axis_angle=None) for stroke in (*all_strokes, fresh))
    return [replace(layer, strokes=strokes) if layer.id == lead.id else layer
            for layer in layers if layer.id not in touching or layer.id == lead.id], lead.id


class FrameCache:
    """Read-only memory-mapped TIFFs and a bounded LRU for decoded frames."""

    def __init__(self, budget=512 * 1024**2):
        self.budget = budget
        self.frames = OrderedDict()
        self.total = 0

    def discard_except(self, filenames):
        retained = set(filenames)
        for key in tuple(self.frames):
            if key[0] not in retained:
                _, cost = self.frames.pop(key)
                self.total -= cost

    def frame(self, filename, shape=None, *, save_thumbnail=False):
        stat = Path(filename).stat()
        key = (filename, shape, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
        if key in self.frames:
            value, cost = self.frames.pop(key)
            self.frames[key] = value, cost
            return value
        path = Path(filename)
        array = None
        projected = LocalProjectedSource.open(path)
        if projected is not None:
            height, width = projected.shape[:2]
            array = projected.read((0, 0, width, height))
        elif path.suffix.lower() in TIFF_SUFFIXES:
            try:
                mapped = tifffile.memmap(path, mode="r")
                if mapped.dtype == np.uint16 and mapped.ndim == 3 and mapped.shape[2] in (3, 4):
                    array = mapped[..., :3]
            except (ValueError, OSError, TypeError, KeyError):
                pass
        if array is None:
            array = to_uint16(read_image_for_preview(path))
        if save_thumbnail:
            cached_thumbnail(filename, array)
        if shape and shape != array.shape[:2]:
            array = place_source_on_canvas(array, *shape)
        cost = 1024**2 if isinstance(array, np.memmap) else array.nbytes
        while self.frames and self.total + cost > self.budget:
            _, (_, old_cost) = self.frames.popitem(last=False)
            self.total -= old_cost
        if cost <= self.budget:
            self.frames[key] = array, cost
            self.total += cost
        return array


class CompositePreview:
    def __init__(self, base, sources, originals, cache, base_exposure):
        self.cache = cache
        self.clean = cache.frame(base)
        self.sources = sources
        self.originals = originals
        self.local_sources = {path: projected for path in sources if (projected := LocalProjectedSource.open(path))}
        self.exposure = None
        self._full_exposure = None
        self._overview_exposure = None
        self._overview_rgb = None
        self.height, self.width = self.clean.shape[:2]
        scale = min(1., 2048 / max(self.width, self.height))
        self.clean_overview = (cv2.resize(self.clean, (round(self.width * scale), round(self.height * scale)),
                                         interpolation=cv2.INTER_AREA) if scale < 1. else self.clean)
        self.update_exposure(base_exposure)
        self.boxes = {}
        self.patch_store = patch_store([base, *sources, *originals.values()])
        self.base_identity = file_identity(base) if self.patch_store else None
        self.saved_signals = OrderedDict()
        self.signal_bytes = 0
        self.pending_patches = PendingPatches()
        self.pending_signals = {}

    def update_exposure(self, exposure, *, overview=False):
        self.exposure = exposure
        if overview and exposure == self._overview_exposure:
            return self._overview_rgb
        if not overview and exposure == self._full_exposure:
            return self.base_rgb
        clean = self.clean_overview if overview else self.clean
        result = clean
        if abs(exposure) >= 1e-6:
            values = np.arange(65536, dtype=np.float32)
            lut = np.clip(values * (2. ** np.clip(exposure, -4., 4.)), 0, 65535).astype(np.uint16)
            result = lut[clean]
        if overview:
            self._overview_exposure, self._overview_rgb = exposure, result
        else:
            self._full_exposure, self.base_rgb = exposure, result
        return result

    def flush_patches(self):
        self.pending_patches.flush(self.patch_store)
        self.pending_signals.clear()

    def original_path(self, path):
        return self.originals.get(path, path)

    def source(self, path, source_mode):
        filename = self.original_path(path) if source_mode == "original" else path
        return self.cache.frame(filename, self.clean.shape[:2])

    def _source_for_composition(self, path, mode):
        local = self.local_sources.get(path) if mode == "aligned" else None
        if local is not None and local.shape[:2] == self.clean.shape[:2]:
            return local
        return self.source(path, mode)

    def bounds(self, layers):
        previous = self.boxes
        self.boxes = {item.id: previous[item.id] if item.id in previous and previous[item.id][0] is item
                      else (item, layer_box(item, self.width, self.height)) for item in layers}
        return {key: box for key, (_, box) in self.boxes.items()}

    def _signal_key(self, layer):
        mode = layer.primary.source_mode
        filename = self.original_path(layer.source) if mode == "original" else layer.source
        stroke_records = []
        for stroke in layer.strokes:
            fields = asdict(stroke)
            for key in ("group_id", "locked", "auto_score"):
                fields.pop(key, None)
            stroke_records.append(fields)
        return patch_key("signal", self.base_identity, file_identity(filename), mode,
                         self.clean.shape, stroke_records)

    def _remember_signals(self, signals):
        for key, payload in signals.items():
            _, old_signal, old_alpha = self.saved_signals.pop(key, (None, np.empty(0), np.empty(0)))
            self.signal_bytes += payload[1].nbytes + payload[2].nbytes - old_signal.nbytes - old_alpha.nbytes
            self.saved_signals[key] = payload
        while len(self.saved_signals) > 1 and self.signal_bytes > 48 << 20:
            _, payload = self.saved_signals.popitem(last=False)
            self.signal_bytes -= payload[1].nbytes + payload[2].nbytes

    def _load_signals(self, keys):
        payloads = self.patch_store.get_many(NAMESPACE, keys)
        signals = {key: unpack(payload, "box", "signal", "alpha") for key, payload in payloads.items()}
        self._remember_signals({key: value for key, value in signals.items() if value is not None})

    def prime(self, layers):
        if self.patch_store:
            keys = [self._signal_key(item) for item in layers if item.visible]
            self._load_signals(keys)

    def _compose_cached(self, layers, box, clean, cancelled):
        items = sorted(layers, key=lambda item: (self.sources.index(item.source),
                                                 item.primary.source_mode == "original", item.id))
        keys = {item.id: self._signal_key(item) for item in items}
        missing = [key for key in keys.values() if key not in self.saved_signals]
        if missing:
            self._load_signals(missing)
        result = clean.copy()
        x0, y0, x1, y1 = box

        for layer in items:
            if cancelled is not None and cancelled.is_set():
                return None
            key = keys[layer.id]
            cached = self.saved_signals.get(key)
            if cached is not None:
                self.saved_signals.move_to_end(key)
                bounds, signal, alpha = cached
                region = intersection(box, bounds)
                if region:
                    bx, by, _, _ = bounds
                    a, b, c, d = region
                    target = result[b-y0:d-y0, a-x0:c-x0]
                    target[:] = blend_signal(target, signal[b-by:d-by, a-bx:c-bx],
                                             alpha[b-by:d-by, a-bx:c-bx], 65535.0,
                                             layer.primary.blend_mode_override or BLEND).astype(np.uint16)
                continue
            mode = layer.primary.source_mode
            filename = self.original_path(layer.source) if mode == "original" else layer.source
            source = LocalSource(self.clean.shape[:2], lambda: self._source_for_composition(layer.source, mode),
                                 self.patch_store, (file_identity(filename), mode), self.pending_patches)

            def remember(bounds, signal, alpha, _mode):
                if signal.nbytes + alpha.nbytes <= MAX_SIGNAL_BYTES:
                    self._remember_signals({key: (bounds, signal, alpha)})
                    prior = self.pending_signals.get(layer.id)
                    if prior and prior != key:
                        self.pending_patches.discard(prior)
                    self.pending_signals[layer.id] = key
                    self.pending_patches.remember(key, box=bounds, signal=signal, alpha=alpha)

            result, _mask = compose_source_roi(source, source, result, layer.strokes, SETTINGS, clean,
                                                canvas_origin=(x0, y0), context_base=self.clean,
                                                signal_sink=remember)
        return adjust_composite_base_exposure(result, clean, self.exposure)

    def compose(self, layers, box, *, cancelled=None):
        x0, y0, x1, y1 = box
        clean = self.clean[y0:y1, x0:x1]
        result = clean
        per_source = {}
        boxes = self.bounds(layers)
        intersecting = [item for item in layers if intersection(box, boxes[item.id])]
        if (self.patch_store and self.patch_store.reason == "ready"
                and all(item.source in self.sources and all(
                    blend_kind(stroke.blend_mode_override or BLEND) != "legacy"
                    and stroke.source_mode == item.primary.source_mode
                    for stroke in item.strokes) for item in intersecting)):
            return self._compose_cached(intersecting, box, clean, cancelled)
        for item in intersecting:
            per_source.setdefault(item.source, []).extend(item.strokes)
        for path in self.sources:
            if cancelled is not None and cancelled.is_set():
                return None
            strokes = per_source.get(path)
            if not strokes:
                continue
            modes = {s.source_mode for s in strokes}
            aligned = self._source_for_composition(path, "aligned") if "aligned" in modes else None
            original = self._source_for_composition(path, "original") if "original" in modes else aligned
            if aligned is None:
                aligned = original
            result, _mask = compose_source_roi(
                aligned, original, result, strokes, SETTINGS, clean,
                canvas_origin=(x0, y0), context_base=self.clean,
            )
        return adjust_composite_base_exposure(result, clean, self.exposure)


def detect_source(source, base_preview):
    from functools import partial
    from meteor_composer_core import detect_trails

    preview, scale = detection_preview(source)
    proposals, _planes = analyze_composite_candidates(
        preview, base_preview, scale, load_meteor_ranker(), "aligned",
        detector=partial(detect_trails, prefer_directml=True),
    )
    return proposals


def annotations(layers, w, h):
    by_path = OrderedDict()
    for layer in layers:
        if layer.visible:
            by_path.setdefault(layer.source, []).extend(layer.strokes)
    return [mark for path, strokes in by_path.items()
            for mark in meteor_source_annotations(Path(path).stem, strokes, w, h)]


def export_layers(snapshot, directory, options, progress, cancel_event=None):
    from background_tasks import CancellationToken

    token = (CancellationToken("qt-composite-export", 1, cancel_event) if cancel_event is not None else
             CancellationToken("qt-composite-export", 1))
    token.raise_if_cancelled()
    sources, base_paths = snapshot["sources"], snapshot["base_paths"]
    pairs = pair_paths(sources, base_paths, snapshot["mode"])
    layers = [MeteorLayer.from_record(layer) for layer in snapshot["layers"]]
    ordered = {Path(path): [] for path in sources}
    for layer in layers:
        if layer.visible:
            ordered[Path(layer.source)].extend(layer.strokes)
    marked = {path: strokes for path, strokes in ordered.items() if strokes}
    if not marked:
        raise ValueError("请先标记至少一颗可见流星。")
    missing = [path.name for path in marked if str(path) not in pairs]
    if missing:
        raise ValueError("为以下照片选择同名底图后再导出：" + "、".join(missing))
    original_paths = {source: Path(path) for source, path in snapshot.get("originals", {}).items()}
    target = output_parent(str(directory), [*sources, *base_paths, *original_paths.values()])

    def on_progress(event):
        if progress:
            progress(event[1], 100, event[2])

    _, folder, count, *_ = export_composite_layers(
        target, marked, {path: Path(base) for path, base in pairs.items()}, {}, DEFAULTS,
        options.get("tiff", False), False, BLEND, original_paths, snapshot["mode"],
        snapshot["base_exposure"], progress_event=on_progress,
        exact_directory=options.get("exact_directory", False), jpg_quality=options.get("jpg_quality", 95),
        export_jpg=options.get("jpg", True), export_annotated=options.get("annotated", True),
        check_cancelled=token.raise_if_cancelled,
    )
    if not count:
        raise ValueError("可见流星均在画面外或已被擦除，请调整后导出。")
    manifest_path = folder / "processing_report.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = [manifest.get("final_outputs", []), *(item["outputs"] for item in manifest["items"])]
    if progress:
        progress(100, 100, "合成导出完成")
    delivered = list(dict.fromkeys(name for group in entries for name in group))
    return {"directory": folder,
            "tiff": [name for name in delivered if Path(name).suffix.lower() in TIFF_SUFFIXES],
            "jpg": [name for name in delivered if Path(name).suffix.lower() == ".jpg"
                    and not Path(name).stem.endswith("_来源标注")]}
