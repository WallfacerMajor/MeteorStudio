"""Independent, serializable soft selections for galaxy and emission controls."""
from __future__ import annotations

import base64
import re
from collections import OrderedDict
from copy import deepcopy
import uuid
import zlib
from threading import RLock

import cv2
import numpy as np


LAYERS = ("galaxy", "emission")
FIELDS = ("strength", "hue", "saturation", "transition")
_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_CACHE_BYTES = 0
_CACHE_LIMIT = 512 * 1024 * 1024
_CACHE_LOCK = RLock()


def _size(mask):
    size = mask.get("geometry", {}).get("size")
    if (not isinstance(size, (tuple, list)) or len(size) != 2 or
            any(type(v) is not int or v < 1 or v > 20000 for v in size) or
            size[0] * size[1] > 100_000_000):
        raise ValueError("蒙版原图尺寸无效")
    return tuple(size)


def validate_mask(mask):
    if not isinstance(mask, dict) or not isinstance(mask.get("id"), str) or not mask["id"]:
        raise ValueError("蒙版 ID 无效")
    if mask.get("layer") not in LAYERS or not isinstance(mask.get("name"), str):
        raise ValueError("蒙版图层或名称无效")
    _size(mask)
    for field in FIELDS:
        value = mask.get("values", {}).get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 100:
            raise ValueError(f"蒙版 {field} 须在 0–100")
    if "target_color" in mask and (not isinstance(mask["target_color"], str) or
                                    re.fullmatch(r"#[0-9a-fA-F]{6}", mask["target_color"]) is None):
        raise ValueError("目标色须为 #RRGGBB")
    mix = mask.get("target_mix", 0)
    if isinstance(mix, bool) or not isinstance(mix, (int, float)) or not np.isfinite(mix) or not 0 <= mix <= 100:
        raise ValueError("目标色混合量须在 0–100")
    for field in ("broad", "detail"):
        if field in mask.get("values", {}):
            value = mask["values"][field]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or not 0 <= value <= 100:
                raise ValueError(f"蒙版 {field} 须在 0–100")
    geometry = mask["geometry"]
    if not isinstance(geometry.get("ops", []), list) or len(geometry.get("ops", [])) > 10000:
        raise ValueError("蒙版操作无效")
    for op in geometry.get("ops", []):
        if not isinstance(op, dict) or op.get("kind") not in ("brush", "polygon") or op.get("mode") not in ("add", "erase"):
            raise ValueError("蒙版绘制操作无效")
        points = np.asarray(op.get("points"), dtype=np.float64)
        if (points.ndim != 2 or points.shape[1] != 2 or not 1 <= len(points) <= 100000 or
                not np.isfinite(points).all() or np.any(points < 0) or np.any(points > 1)):
            raise ValueError("蒙版操作坐标无效")
        if op["kind"] == "brush" and not 0 < float(op.get("radius", 0)) <= 1:
            raise ValueError("画笔半径无效")
        if op["kind"] == "polygon" and len(points) < 3:
            raise ValueError("多边形至少需要三点")
        opacity = op.get("opacity", 1)
        if not isinstance(opacity, (int, float)) or not np.isfinite(opacity) or not 0 <= opacity <= 1:
            raise ValueError("笔画不透明度无效")
    return mask


def new_mask(name, layer, size, values=None):
    data = {"id": uuid.uuid4().hex, "name": str(name), "layer": layer, "enabled": True,
            "values": {field: 50 for field in FIELDS},
            "geometry": {"size": list(size), "raster": None, "ops": []}}
    if values:
        data["values"].update(values)
    return validate_mask(data)


def add_brush(mask, points, radius, mode="add", opacity=1):
    result = deepcopy(validate_mask(mask))
    result["geometry"]["ops"].append(dict(kind="brush", mode=mode, points=[list(p) for p in points],
                                           radius=float(radius), opacity=float(opacity)))
    return validate_mask(result)


def add_polygon(mask, points, mode="add", opacity=1):
    result = deepcopy(validate_mask(mask))
    result["geometry"]["ops"].append(dict(kind="polygon", mode=mode, points=[list(p) for p in points],
                                           opacity=float(opacity)))
    return validate_mask(result)


def set_raster(mask, raster):
    result = deepcopy(validate_mask(mask))
    image = np.asarray(raster)
    w, h = _size(result)
    if image.shape != (h, w) or image.dtype not in (np.dtype("uint8"), np.dtype("uint16"), np.dtype("float32")):
        raise ValueError("局部蒙版须为与原图同尺寸的单通道 8/16 位或 float32 图")
    if image.dtype == np.float32:
        if not np.isfinite(image).all() or np.any((image < 0) | (image > 1)):
            raise ValueError("float32 蒙版须在 0–1")
        image = np.rint(image * 65535).astype("<u2")
    elif image.dtype == np.uint16:
        image = image.astype("<u2", copy=False)
    result["geometry"]["raster"] = base64.b64encode(zlib.compress(image.tobytes(), 6)).decode("ascii")
    result["geometry"]["raster_depth"] = 16 if image.dtype.itemsize == 2 else 8
    result["geometry"]["ops"] = []
    return result


def _render(mask):
    w, h = _size(mask)
    encoded = mask["geometry"].get("raster")
    if encoded:
        try:
            decoder = zlib.decompressobj()
            depth = geometry_depth = mask["geometry"].get("raster_depth", 8)
            if depth not in (8, 16):
                raise ValueError("蒙版栅格精度无效")
            raw = decoder.decompress(base64.b64decode(encoded, validate=True), w*h*(depth//8)+1)
            if not decoder.eof or decoder.unconsumed_tail or len(raw) != w*h*(depth//8):
                raise ValueError("蒙版栅格尺寸不符")
        except (ValueError, zlib.error) as exc:
            raise ValueError("蒙版栅格损坏") from exc
        dtype = np.uint8 if geometry_depth == 8 else np.dtype("<u2")
        result = np.frombuffer(raw, dtype).reshape(h, w).astype(np.float32) / (255 if geometry_depth == 8 else 65535)
    else:
        result = np.zeros((h, w), np.float32)
    for op in mask["geometry"].get("ops", []):
        plane = np.zeros((h, w), np.uint8)
        points = np.asarray(op["points"], np.float64)
        points[:, 0] *= w-1
        points[:, 1] *= h-1
        coords = np.rint(points).astype(np.int32)
        if op["kind"] == "polygon":
            cv2.fillPoly(plane, [coords], 255, lineType=cv2.LINE_AA)
        else:
            radius = max(1, round(op["radius"]*min(w, h)))
            for p in coords:
                cv2.circle(plane, tuple(p), radius, 255, -1, lineType=cv2.LINE_AA)
            for a, b in zip(coords[:-1], coords[1:]):
                cv2.line(plane, tuple(a), tuple(b), 255, radius*2+1, lineType=cv2.LINE_AA)
        opacity = float(op.get("opacity", 1))
        coverage = plane.astype(np.float32) * (opacity / 255)
        if op["mode"] == "add":
            result = np.maximum(result, coverage)
        else:
            result *= 1 - coverage
    return result


def _cached_raster(mask):
    global _CACHE_BYTES
    validate_mask(mask)
    geometry = mask["geometry"]
    import json
    from hashlib import sha256
    digest = sha256(json.dumps((geometry, mask["values"]["transition"]), sort_keys=True,
                               separators=(",", ":")).encode()).hexdigest()
    key = (mask["id"], digest)
    with _CACHE_LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
        result = _render(mask)
        transition = float(mask["values"]["transition"])
        if transition > 0:
            # Blur on the complete native grid once, so adjacent export tiles agree.
            sigma = min(24., transition * min(result.shape) / 25000.)
            if sigma >= .35:
                result = cv2.GaussianBlur(result, (0, 0), sigmaX=sigma)
        # Cache 16-bit selection values. Rendering and feathering use float32,
        # but keeping four 8K float32 planes would evict and rebuild each one
        # on every tiled export/preview. Quantization here matches saved 16-bit
        # rasters and avoids that repeated full-frame work.
        cached = np.rint(np.clip(result, 0, 1)*65535).astype(np.uint16)
        if cached.nbytes <= _CACHE_LIMIT:
            while _CACHE and _CACHE_BYTES + cached.nbytes > _CACHE_LIMIT:
                _, old = _CACHE.popitem(last=False)
                _CACHE_BYTES -= old.nbytes
            cached.flags.writeable = False
            _CACHE[key] = cached
            _CACHE_BYTES += cached.nbytes
        return cached


def full_raster(mask, *, effective=True):
    """Return a native copy; effective=False omits transition blur for editing."""
    validate_mask(mask)
    if effective:
        return np.rint(_cached_raster(mask).astype(np.float32)*(255/65535)).astype(np.uint8)
    return np.rint(np.clip(_render(mask), 0, 1)*255).astype(np.uint8)


def full_raster_float(mask, *, effective=True):
    """Return the native soft selection in [0, 1] without 8-bit rounding."""
    return _cached_raster(mask).astype(np.float32)/65535 if effective else _render(mask).copy()


def transform_mask(mask, operation, *, other=None, amount=0):
    """Apply a reversible raster edit; callers keep the previous mask for undo."""
    source = full_raster_float(mask, effective=False)
    if operation == "invert":
        result = 1 - source
    elif operation in ("intersect", "subtract"):
        if other is None or other["layer"] != mask["layer"] or _size(other) != _size(mask) or other["id"] == mask["id"]:
            raise ValueError("须选择同层、同尺寸的另一张蒙版")
        second = full_raster_float(other, effective=False)
        result = np.minimum(source, second) if operation == "intersect" else source * (1 - second)
    elif operation in ("expand", "contract"):
        radius = int(round(float(amount)))
        if radius < 1 or radius > min(source.shape):
            raise ValueError("扩张/收缩像素数无效")
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
        result = cv2.dilate(source, kernel) if operation == "expand" else cv2.erode(source, kernel)
    elif operation == "feather":
        sigma = float(amount)
        if not np.isfinite(sigma) or not 0 < sigma <= min(source.shape):
            raise ValueError("羽化像素数无效")
        result = cv2.GaussianBlur(source, (0, 0), sigmaX=sigma)
    elif operation == "midtone":
        midpoint = float(amount)
        if not np.isfinite(midpoint) or not 1 <= midpoint <= 99:
            raise ValueError("中间调须在 1–99")
        pivot = midpoint / 100
        result = np.where(source <= pivot, .5*source/pivot, .5+.5*(source-pivot)/(1-pivot))
    else:
        raise ValueError("未知蒙版操作")
    return set_raster(mask, np.clip(result, 0, 1).astype(np.float32))


def rasterize(mask, shape, origin=(0, 0), step=1):
    """Sample soft mask at original pixel coordinates; origin is (x,y)."""
    h, w = map(int, shape[:2])
    if h < 1 or w < 1 or not np.isfinite(step) or step <= 0:
        raise ValueError("蒙版采样范围无效")
    source = _cached_raster(mask)
    if step == 1 and all(float(v).is_integer() for v in origin):
        x0, y0 = map(int, origin)
        if 0 <= x0 and 0 <= y0 and x0+w <= source.shape[1] and y0+h <= source.shape[0]:
            return source[y0:y0+h, x0:x0+w].astype(np.float32)/65535
    x = np.asarray(origin[0] + np.arange(w, dtype=np.float32)*step, np.float32)
    y = np.asarray(origin[1] + np.arange(h, dtype=np.float32)*step, np.float32)
    mx, my = np.broadcast_arrays(x[None, :], y[:, None])
    return cv2.remap(source, mx, my, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)/65535
