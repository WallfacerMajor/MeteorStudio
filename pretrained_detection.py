"""Shared, offline SkySeg/MetDetPy inference for screening and composition.

Models and third-party notices are described in docs/PRETRAINED_MODELS.md.
Model loading only happens on demand in the existing analysis workers.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VERSION = "2026-09-29-skyseg-metdetpy-v1"
_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_ASSETS = _ROOT / "model_assets"
_sky_lock = threading.RLock()
_meteor_lock = threading.RLock()
_sky_net = None
_meteor_net = None
_sky_cache: OrderedDict[str, np.ndarray] = OrderedDict()
_meteor_cache: OrderedDict[str, tuple] = OrderedDict()
_reported: set[str] = set()


@dataclass(frozen=True)
class ModelEvidence:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


class PretrainedTrails(list):
    """Existing trail tuples, with explicit model provenance (not user labels)."""
    def __init__(self, values=(), evidence=None):
        super().__init__(values)
        self.evidence = dict(evidence or {})


def _log_once(key: str, text: str) -> None:
    if key in _reported:
        return
    _reported.add(key)
    from runtime_log import append_runtime_log
    append_runtime_log(text)


def _enabled() -> bool:
    return os.environ.get("METEOR_DISABLE_PRETRAINED", "") != "1"


def configured() -> bool:
    """UI availability hint only; loading/checksums remain worker responsibilities."""
    return (_enabled()
            and not {"sky-fallback", "meteor-fallback"} & _reported
            and all((_ASSETS / name).is_file() for name in (
                "manifest.json", "skysegsmall_sim-opt-fp16.param",
                "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx"))
            and all(importlib.util.find_spec(name) is not None for name in ("ncnn", "onnxruntime")))


def backend_signature() -> str:
    """Cheap checkpoint identity; does not import runtimes or load weights."""
    parts = [VERSION, str(_enabled())]
    for name in ("manifest.json", "skysegsmall_sim-opt-fp16.param",
                 "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx"):
        try:
            stat = (_ASSETS / name).stat()
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
        except OSError:
            parts.append(f"{name}:missing")
    for module in ("ncnn", "onnxruntime"):
        parts.append(f"{module}:{importlib.util.find_spec(module) is not None}")
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _verified(name: str) -> Path:
    manifest = json.loads((_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["models"][name]
    path = _ASSETS / name
    if path.stat().st_size != expected["size"]:
        raise ValueError(f"模型文件大小不符：{name}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected["sha256"]:
        raise ValueError(f"模型校验失败：{name}")
    return path


def _key(image: np.ndarray) -> str:
    digest = hashlib.blake2b(digest_size=16)
    digest.update(str((image.shape, image.dtype.str)).encode())
    digest.update(np.ascontiguousarray(image).data)
    return digest.hexdigest()


def _put(cache: OrderedDict, key: str, value, capacity: int) -> None:
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > capacity:
        cache.popitem(last=False)


def sky_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Return a uint8 0/255 mask; None means use the established fallback."""
    global _sky_net
    if not _enabled():
        return None
    key = _key(rgb)
    with _sky_lock:
        if key in _sky_cache:
            _sky_cache.move_to_end(key)
            return _sky_cache[key].copy()
        try:
            import ncnn
            if _sky_net is None:
                net = ncnn.Net()
                net.opt.use_vulkan_compute = False
                net.opt.num_threads = 2
                if net.load_param(str(_verified("skysegsmall_sim-opt-fp16.param"))) != 0:
                    raise ValueError("SkySeg 参数加载失败")
                if net.load_model(str(_verified("skysegsmall_sim-opt-fp16.bin"))) != 0:
                    raise ValueError("SkySeg 权重加载失败")
                _sky_net = net
                _log_once("sky-ready", "天空分割：SkySeg，CPU 离线推理")
            h, w = rgb.shape[:2]
            image = np.ascontiguousarray(rgb, dtype=np.uint8)
            mat = ncnn.Mat.from_pixels_resize(
                image, ncnn.Mat.PixelType.PIXEL_RGB, w, h, 384, 384)
            mat.substract_mean_normalize(
                [.485 * 255, .456 * 255, .406 * 255],
                [1 / .229 / 255, 1 / .224 / 255, 1 / .225 / 255])
            with _sky_net.create_extractor() as extractor:
                extractor.set_light_mode(True)
                if extractor.input("input.1", mat) != 0:
                    raise ValueError("SkySeg 输入失败")
                code, output = extractor.extract("1959")
                if code != 0:
                    raise ValueError("SkySeg 推理失败")
                probability = np.asarray(output).squeeze().copy()
            if probability.ndim != 2 or not np.isfinite(probability).all():
                raise ValueError("SkySeg 输出无效")
            probability = cv2.resize(probability, (w, h), interpolation=cv2.INTER_LINEAR)
            mask = (probability >= .5).astype(np.uint8) * 255
            _put(_sky_cache, key, mask, 5)
            return mask.copy()
        except Exception as error:
            _log_once("sky-fallback", f"SkySeg 不可用，使用原天空算法：{error}")
            return None


def alignment_sky_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Semantic sky for star workflows, excluding invalid PTGui projection pixels."""
    mask = sky_mask(rgb)
    if mask is None:
        return None
    return cv2.bitwise_and(mask, ((rgb.max(axis=2) > 1) * 255).astype(np.uint8))


def write_alignment_sky_sidecar(rgb: np.ndarray, proxy: Path) -> None:
    """Store one worker-computed sky region beside the temporary Siril proxy."""
    mask = alignment_sky_mask(rgb)
    if mask is not None:
        sidecar = proxy.with_name(proxy.stem + "_semantic_sky.png")
        ok, encoded = cv2.imencode(".png", mask)
        if not ok:
            raise IOError(f"无法保存天空区域：{sidecar}")
        encoded.tofile(sidecar)


def alignment_sky_sidecar(proxy: Path) -> np.ndarray | None:
    sidecar = proxy.with_name(proxy.stem + "_semantic_sky.png")
    if not sidecar.is_file():
        return None
    return cv2.imdecode(np.fromfile(sidecar, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def filter_alignment_stars(stars: np.ndarray, proxy: Path) -> np.ndarray:
    mask = alignment_sky_sidecar(proxy)
    if mask is None or len(stars) == 0:
        return stars
    xy = np.rint(stars[:, :2]).astype(int)
    x = np.clip(xy[:, 0], 0, mask.shape[1] - 1)
    y = np.clip(xy[:, 1], 0, mask.shape[0] - 1)
    filtered = stars[mask[y, x] > 0]
    if len(filtered) < 3:
        _log_once(f"sparse-sky:{proxy}", f"天空分割后有效星点不足：{proxy.name}，需人工复查")
    return filtered


def constrain_alignment_star_mask(star_mask: np.ndarray, proxy: Path) -> np.ndarray:
    mask = alignment_sky_sidecar(proxy)
    if mask is None:
        return star_mask
    mask = cv2.resize(mask, (star_mask.shape[1], star_mask.shape[0]), interpolation=cv2.INTER_NEAREST)
    return cv2.bitwise_and(star_mask, mask)


def smoke_report() -> dict:
    """Read-only bundled-runtime check used by the packaged EXE."""
    image = np.zeros((544, 960, 3), dtype=np.uint8)
    image[:] = (12, 16, 26)
    cv2.line(image, (190, 170), (610, 230), (210, 215, 210), 2)
    segmented = sky_mask(image)
    if segmented is None or _sky_net is None:
        raise RuntimeError("SkySeg 实际推理未完成")
    proposals = detect_pretrained(image, np.ones(image.shape[:2], dtype=np.uint8) * 255)
    if proposals is None or _meteor_net is None:
        raise RuntimeError("MetDetPy 实际推理未完成")
    return {
        "backend": VERSION,
        "skyseg": {"runtime": "ncnn", "mask_shape": list(segmented.shape),
                   "sky_pixels": int(np.count_nonzero(segmented))},
        "metdetpy": {"runtime": "onnxruntime", "candidate_count": len(proposals)},
        "verified_assets": {name: hashlib.sha256(_verified(name).read_bytes()).hexdigest()
                            for name in ("skysegsmall_sim-opt-fp16.param",
                                         "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx")},
    }


def _line_from_box(rgb: np.ndarray, box: tuple[int, int, int, int]):
    """Measure an actual luminous ridge; never use a rectangle's diagonal as a mask."""
    x1, y1, x2, y2 = box
    # A small context border lets LSD see endpoints rather than a crop boundary.
    x1, y1 = max(0, x1 - 4), max(0, y1 - 4)
    x2, y2 = min(rgb.shape[1], x2 + 4), min(rgb.shape[0], y2 + 4)
    crop = cv2.cvtColor(rgb[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    if min(crop.shape) < 3:
        return None
    residual = crop - cv2.GaussianBlur(crop, (0, 0), 3)
    highpass = np.maximum(residual, 0)
    scale = max(1., float(np.percentile(highpass, 99.4)))
    enhanced = np.clip(highpass * (255 / scale), 0, 255).astype(np.uint8)
    detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = detector.detect(enhanced)[0]
    if lines is None:
        return None
    measured = []
    for raw in lines.reshape(-1, 4):
        a, b = raw[:2], raw[2:]
        length = float(np.linalg.norm(b - a))
        if length < max(5., min(14., .10 * max(crop.shape))):
            continue
        direction = (b - a) / length
        normal = np.array([-direction[1], direction[0]])
        points = np.linspace(a, b, max(10, int(length)))
        support = []
        for offset in (-1.5, 0, 1.5):
            samples = np.rint(points + offset * normal).astype(int)
            sx = np.clip(samples[:, 0], 0, crop.shape[1] - 1)
            sy = np.clip(samples[:, 1], 0, crop.shape[0] - 1)
            support.append(highpass[sy, sx])
        strength = float(np.percentile(np.max(support, axis=0), 55))
        measured.append((length ** 1.5 * max(.1, strength), a, b, direction, length))
    if not measured:
        return None
    _, a, b, direction, length = max(measured, key=lambda item: item[0])
    normal = np.array([-direction[1], direction[0]])
    bounds = [0., length]
    # A network box can contain several disconnected parts of one faint tail.
    # Only collinear, nearby supports extend this measured trajectory.
    for _, c, d, other_direction, other_length in measured:
        if abs(float(np.dot(direction, other_direction))) < .985:
            continue
        distance = max(abs(float(np.dot(c - a, normal))), abs(float(np.dot(d - a, normal))))
        projected = sorted((float(np.dot(c - a, direction)), float(np.dot(d - a, direction))))
        if distance <= 3.5 and projected[0] <= max(bounds) + max(12, length * .45) and projected[1] >= min(bounds) - max(12, length * .45):
            bounds.extend(projected)
    # Extend a measured core into its weaker continuous tail. Unlike extending
    # to the box corners, this requires local luminous support and stops at gaps.
    extent = int(np.hypot(*crop.shape))
    along = np.arange(-extent, extent + 1, dtype=np.float32)
    centers = a[None, :] + along[:, None] * direction
    inside = ((centers[:, 0] >= 0) & (centers[:, 0] <= crop.shape[1] - 1)
              & (centers[:, 1] >= 0) & (centers[:, 1] <= crop.shape[0] - 1))
    along, centers = along[inside], centers[inside]
    def profile(offset):
        points = centers + normal * offset
        return cv2.remap(residual, points[:, 0].astype(np.float32).reshape(1, -1),
                         points[:, 1].astype(np.float32).reshape(1, -1),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)[0]
    ridge = np.max([profile(offset) for offset in (-1.5, 0, 1.5)], axis=0)
    ridge -= np.maximum(profile(-5), profile(5))
    ridge = cv2.GaussianBlur(ridge.reshape(1, -1), (5, 1), .8)[0]
    noise = 1.4826 * float(np.median(np.abs(residual - np.median(residual))))
    core = (along >= min(bounds)) & (along <= max(bounds))
    threshold = max(.75, noise * .8, float(np.percentile(ridge[core], 65)) * .12)
    supported = ridge > threshold
    for first, step in ((int(np.searchsorted(along, min(bounds))), -1),
                        (min(len(along) - 1, int(np.searchsorted(along, max(bounds)))), 1)):
        gap = 0
        for index in range(first, -1 if step < 0 else len(along), step):
            gap = 0 if supported[index] else gap + 1
            if gap > 3:
                break
            if supported[index]:
                bounds.append(float(along[index]))
    origin = np.array([x1, y1])
    start = tuple(int(v) for v in np.rint(origin + a + direction * min(bounds)))
    end = tuple(int(v) for v in np.rint(origin + a + direction * max(bounds)))
    return start, end


def _same_track(first, second) -> bool:
    a, b = np.asarray(first[0], float), np.asarray(first[1], float)
    c, d = np.asarray(second[0], float), np.asarray(second[1], float)
    length, other = np.linalg.norm(b - a), np.linalg.norm(d - c)
    if min(length, other) < 1:
        return False
    direction = (b - a) / length
    if abs(float(np.dot(direction, (d - c) / other))) < .985:
        return False
    normal = np.array([-direction[1], direction[0]])
    if max(abs(float(np.dot(c - a, normal))), abs(float(np.dot(d - a, normal)))) > 5:
        return False
    lo, hi = sorted((float(np.dot(c - a, direction)), float(np.dot(d - a, direction))))
    return max(0., min(length, hi) - max(0., lo)) >= .5 * min(length, other)


def detect_pretrained(rgb: np.ndarray, valid_region: np.ndarray | None = None) -> PretrainedTrails | None:
    """Return candidates, including ambiguous plane/satellite tracks for review.

    Empty results are successful inference, not a reason to rerun the old detector.
    The model class is evidence only and never a user feedback/training label.
    """
    global _meteor_net
    if not _enabled():
        return None
    if valid_region is None:
        valid_region = sky_mask(rgb)
    h, w = rgb.shape[:2]
    valid = rgb.max(axis=2) > 1
    if valid_region is not None:
        sky = cv2.resize(valid_region.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    else:
        sky = valid
    key = _key(rgb) + _key(sky)
    with _meteor_lock:
        if key in _meteor_cache:
            _meteor_cache.move_to_end(key)
            values, evidence = _meteor_cache[key]
            return PretrainedTrails(values, evidence)
        try:
            if _meteor_net is None:
                from metdetpy_inference import YOLOModel
                _meteor_net = YOLOModel(str(_verified("yolov5s_v2.onnx")), dtype="float32",
                                       nms=True, warmup=True, multiscale_pred=2,
                                       multiscale_partition=2, providers_key="cpu")
                _log_once("meteor-ready", "流星候选：MetDetPy，CPU 离线推理；分类结果需复核")
            boxes, predictions = _meteor_net.forward(np.ascontiguousarray(rgb[..., ::-1]))
            values, evidence = [], {}
            proposals = sorted(zip(boxes, predictions), key=lambda item: float(np.max(item[1])), reverse=True)
            for raw_box, scores in proposals:
                label = int(np.argmax(scores))
                confidence = float(np.max(scores))
                if label not in (0, 1) or confidence < .3:
                    continue
                x1, y1, x2, y2 = (int(v) for v in raw_box)
                x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
                x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
                if float(sky[y1:y2, x1:x2].mean()) < .35:
                    continue
                box = (x1, y1, x2, y2)
                line = _line_from_box(rgb, box)
                if line is None:
                    continue
                start, end = line
                samples = np.rint(np.linspace(start, end, max(16, int(np.linalg.norm(np.subtract(end, start)))))).astype(int)
                sx, sy = np.clip(samples[:, 0], 0, w - 1), np.clip(samples[:, 1], 0, h - 1)
                if float(valid[sy, sx].mean()) < .95 or float(sky[sy, sx].mean()) < .6:
                    continue
                # Do not silently drop a meteor because the image-only network
                # calls it a plane. Keep it below the default automatic threshold.
                score = round(confidence * 100) if label == 0 else min(54, round(confidence * 75))
                item = (start, end, score)
                duplicate = next((i for i, existing in enumerate(values) if _same_track(item, existing)), None)
                model_evidence = ModelEvidence("METEOR" if label == 0 else "PLANE/SATELLITE", confidence, box)
                if duplicate is not None:
                    if score > values[duplicate][2]:
                        old = values[duplicate]
                        evidence.pop((old[0], old[1]), None)
                        values[duplicate] = item
                        evidence[(start, end)] = model_evidence
                    continue
                values.append(item)
                evidence[(start, end)] = model_evidence
            values.sort(key=lambda item: item[2], reverse=True)
            values = values[:72]
            evidence = {(a, b): evidence[(a, b)] for a, b, _ in values}
            _put(_meteor_cache, key, (tuple(values), evidence), 12)
            return PretrainedTrails(values, evidence)
        except Exception as error:
            _log_once("meteor-fallback", f"MetDetPy 不可用，使用原候选算法：{error}")
            return None
