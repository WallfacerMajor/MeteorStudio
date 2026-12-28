"""Shared, offline SkySeg/MetDetPy inference for screening and composition.

Models and third-party notices are described in docs/PRETRAINED_MODELS.md.
Model loading only happens on demand in the existing analysis workers.
"""
from __future__ import annotations

import hashlib
import atexit
import importlib.util
from importlib import metadata
import json
import os
import sys
import threading
import time
from contextlib import nullcontext
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from inference_runtime import native_library_paths
from night_sky import SKY_REFINEMENT_VERSION, multiview_probability, refine_sky
from sky_onnx import model_identity as sky_onnx_identity
from sky_onnx import requested_backend as sky_onnx_requested_backend

VERSION = "2026-12-29-skyseg-metdetpy-v4-night-semantic"
_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
_ASSETS = _ROOT / "model_assets"
_sky_lock = threading.RLock()
_sky_thread_status = threading.local()
_sky_thread_identity = threading.local()
_meteor_lock = threading.RLock()
_sky_net = None
_sky_nets: dict[str, object] = {}
_sky_net_backend = None
_sky_last_backend = None
_sky_edge_verified_cpu = False
_sky_device_failure = False
_sky_adaptive_cpu_shapes: set[tuple[int, int]] = set()
_sky_edge_streaks: dict[tuple[int, int], int] = {}
_sky_adaptive_cpu = False
_sky_result_source = None
_sky_gpu_executed = False
_sky_disk_fingerprints: dict[str, str] = {}
_sky_onnx_failed_device = None
_sky_gpu_unavailable = False
_sky_gpu_initialized = False
_meteor_net = None
_meteor_gpu_net = None
_sky_net_version = None
_meteor_net_version = None
_sky_cache: OrderedDict[str, tuple[tuple[int, int], str, bytes]] = OrderedDict()
_sky_cache_budget = 64 << 20
_sky_cache_bytes = 0
_sky_cache_entries = 0
_meteor_cache: OrderedDict[tuple, tuple] = OrderedDict()
_meteor_prediction_cache: OrderedDict[tuple, tuple] = OrderedDict()
_meteor_disk_fingerprints: dict[tuple, str] = {}
_meteor_cache_counts = {"hits": 0, "misses": 0, "forwards": 0}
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
    # The desktop keeps its selectable in-app log. Headless analyses must not
    # load Tk just to report a model fallback.
    if "tkinter" in sys.modules:
        from runtime_log import append_runtime_log
        append_runtime_log(text)
    else:
        import logging
        logging.getLogger(__name__).warning("%s", text)


def _enabled() -> bool:
    return os.environ.get("METEOR_DISABLE_PRETRAINED", "") != "1"


def configured() -> bool:
    """MetDetPy UI hint; a SkySeg failure does not disable meteor detection."""
    return (_enabled()
            and "meteor-fallback" not in _reported
            and all((_ASSETS / name).is_file() for name in ("manifest.json", "yolov5s_v2.onnx"))
            and importlib.util.find_spec("onnxruntime") is not None)


def sky_configured() -> bool:
    """UI hint for an available sky segmenter, independent of MetDetPy."""
    if _enabled() and sky_onnx_identity() is not None and importlib.util.find_spec("onnxruntime") is not None:
        return True
    return (_enabled() and "sky-fallback" not in _reported
            and all((_ASSETS / name).is_file() for name in (
                "manifest.json", "skysegsmall_sim-opt-fp16.param", "skysegsmall_sim-opt-fp16.bin"))
            and importlib.util.find_spec("ncnn") is not None)


def backend_signature(*, force_cpu=False) -> str:
    """Cheap checkpoint identity; does not import runtimes or load weights."""
    parts = [VERSION, SKY_REFINEMENT_VERSION, str(_enabled()), repr(sky_onnx_identity()),
             f"sky_vulkan_fp32:{_sky_gpu_requested()}"]
    if sky_onnx_identity() is not None and sky_onnx_requested_backend() == "ONNXDirectML":
        parts.append("sky_onnx_provider:ONNXDirectML")
    if sky_onnx_identity() is not None and getattr(sys, "frozen", False):
        from sky_onnx import frozen_runtime_fingerprint

        parts.append(repr(frozen_runtime_fingerprint()))
    try:
        from screening_inference_backend import requested_provider
        parts.append(f"meteor_provider:{requested_provider(force_cpu=force_cpu)}")
    except Exception:
        parts.append("meteor_provider:unavailable")
    try:
        manifest = json.loads((_ASSETS / "manifest.json").read_text(encoding="utf-8"))
        parts.append(json.dumps(manifest.get("models", {}), sort_keys=True))
    except (OSError, ValueError):
        parts.append("manifest:unavailable")
    for name in ("manifest.json", "skysegsmall_sim-opt-fp16.param",
                 "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx"):
        try:
            stat = (_ASSETS / name).stat()
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
        except OSError:
            parts.append(f"{name}:missing")
    for module in ("ncnn", "onnxruntime"):
        parts.append(_runtime_fingerprint(module))
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def _runtime_fingerprint(module: str) -> str:
    """Identify a local inference runtime without importing it or probing GPU."""
    try:
        spec = importlib.util.find_spec(module)
        if spec is None or spec.origin is None:
            return f"{module}:missing"
        origin = Path(spec.origin).resolve()
        directory = origin.parent / "capi" if module == "onnxruntime" else origin.parent
        files = native_library_paths(directory)
        if origin.is_file() and origin not in files:
            files.append(origin)
        if not files:
            return f"{module}:unavailable"
        records = [(str(path), path.stat().st_size, path.stat().st_mtime_ns)
                   for path in sorted(files)]
        try:
            version = metadata.version(module)
        except metadata.PackageNotFoundError:
            version = "unknown"
        return json.dumps((module, version, records), separators=(",", ":"))
    except (OSError, ValueError):
        return f"{module}:unavailable"


def _sky_disk_fingerprint(backend: str, ncnn) -> str:
    """Verify the weights once per process before trusting persistent masks."""
    existing = _sky_disk_fingerprints.get(backend)
    if existing is not None:
        return existing
    names = ("skysegsmall_sim-opt-fp16.param", "skysegsmall_sim-opt-fp16.bin")
    for name in names:
        _verified(name)
    manifest = json.loads((_ASSETS / "manifest.json").read_text(encoding="utf-8"))
    device = "CPU"
    if backend == "VulkanFP32":
        info = ncnn.get_gpu_info(0)
        device = (info.device_name(), str(info.device_id()),
                  str(info.driver_version()), str(info.pipeline_cache_uuid()))
    payload = (SKY_REFINEMENT_VERSION,
               [(name, manifest["models"][name]["sha256"]) for name in names],
               _runtime_fingerprint("ncnn"), backend, device)
    fingerprint = hashlib.sha256(repr(payload).encode()).hexdigest()
    _sky_disk_fingerprints[backend] = fingerprint
    return fingerprint


def _sky_gpu_requested() -> bool:
    """Vulkan is opt-in through the isolated accelerator launcher only."""
    return (sys.platform == "win32" and
            os.environ.get("METEOR_SKYSEG_VULKAN_FP32") == "1")


def skyseg_runtime_status() -> dict[str, str | bool | None]:
    """Process-wide diagnostics for the most recently completed SkySeg call."""
    onnx_identity = sky_onnx_identity()
    preferred_onnx = onnx_identity is not None
    onnx_backend = sky_onnx_requested_backend()
    return {"requested": onnx_backend if preferred_onnx else "VulkanFP32" if _sky_gpu_requested() else "CPU",
            "actual": _sky_last_backend,
            "strategy": (("ONNXDirectML+ONNXCPU+SkySeg" if onnx_backend == "ONNXDirectML"
                          else "ONNXCPU+SkySeg") if preferred_onnx else
                         "VulkanFP32+CPU_edge_verify" if _sky_gpu_requested() else "CPU"),
            "edge_verified_cpu": _sky_edge_verified_cpu,
            "adaptive_cpu": _sky_adaptive_cpu,
            "result_source": _sky_result_source,
            "gpu_executed": _sky_gpu_executed,
            "device_failure": _sky_device_failure,
            "gpu_unavailable": (onnx_backend == "ONNXDirectML"
                                and _sky_onnx_failed_device == onnx_identity
                                if preferred_onnx else _sky_gpu_unavailable)}


def skyseg_last_call_status() -> dict[str, str | bool | None] | None:
    """Current thread's completed SkySeg result, safe for per-image caching."""
    value = getattr(_sky_thread_status, "last", None)
    return None if value is None else dict(value)


def skyseg_last_cpu_identity() -> tuple | None:
    """Verified CPU input identity from this thread's most recent mask call."""
    return getattr(_sky_thread_identity, "value", None)


def _record_sky_cpu_identity(key: str, version: tuple, backend: str) -> None:
    fingerprint = _sky_disk_fingerprints.get("CPU")
    if (backend == "CPU" and not _sky_gpu_requested() and not _sky_device_failure
            and sky_onnx_identity() is None
            and fingerprint is not None):
        _sky_thread_identity.value = (key, version, fingerprint)


def _sync_sky_asset_version(version: tuple) -> None:
    """Keep process-local masks and model state tied to the current assets."""
    global _sky_net_version, _sky_cache_bytes, _sky_cache_entries, _sky_last_backend
    if version == _sky_net_version:
        return
    _close_sky_net()
    _sky_cache.clear()
    _sky_cache_bytes = 0
    _sky_cache_entries = 0
    _sky_net_version = version
    _sky_last_backend = None
    _sky_adaptive_cpu_shapes.clear()
    _sky_edge_streaks.clear()
    _sky_disk_fingerprints.clear()


def _record_sky_call_status() -> None:
    _sky_thread_status.last = skyseg_runtime_status()


def _close_sky_net(backend: str | None = None) -> None:
    global _sky_net, _sky_net_backend
    with _sky_lock:
        selected = list(_sky_nets) if backend is None else [backend]
        for name in selected:
            net = _sky_nets.pop(name, None)
            if net is not None:
                net.clear()
        if backend is None or _sky_net_backend == backend:
            _sky_net = None
            _sky_net_backend = None


def _close_sky_gpu() -> None:
    global _sky_gpu_initialized
    _close_sky_net()
    if _sky_gpu_initialized:
        import ncnn
        ncnn.destroy_gpu_instance()
        _sky_gpu_initialized = False


atexit.register(_close_sky_gpu)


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


def _asset_version(*names: str) -> tuple:
    """Invalidate process-local inference when model files change."""
    values = []
    for name in names:
        try:
            stat = (_ASSETS / name).stat()
            values.append((name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
        except OSError:
            values.append((name, None, None, None))
    return tuple(values)


def _put_sky_mask(key: str, mask: np.ndarray, *, known_binary: bool = False,
                  nonzero_count: int | None = None) -> None:
    # SkySeg produces 0/255. Pack it losslessly so a normal photo series can
    # be revisited without a full model run. Preserve nonbinary masks exactly.
    global _sky_cache_bytes, _sky_cache_entries
    budget = _sky_cache_budget
    if mask.ndim != 2 or mask.dtype != np.uint8:
        raise ValueError("SkySeg cache mask must be two-dimensional uint8")
    if nonzero_count is None:
        minimum, maximum, _, _ = cv2.minMaxLoc(mask)
    else:
        # Only pass a count already checked against every byte of a binary mask.
        minimum = 255 if nonzero_count == mask.size else 0
        maximum = 0 if nonzero_count == 0 else 255
    if maximum == 0:
        kind, payload = "zero", b""
    elif minimum == 255:
        kind, payload = "full", b""
    elif known_binary or np.all((mask == 0) | (mask == 255)):
        kind, payload = "bits", np.packbits(mask.ravel()).tobytes()
    else:
        kind, payload = "raw", mask.tobytes(order="C")
    if len(payload) > budget:
        return
    # A caller may explicitly clear this private cache during a test or on
    # model invalidation. Normal insertions use constant-time byte accounting.
    if len(_sky_cache) != _sky_cache_entries:
        _sky_cache_bytes = sum(len(value[2]) for value in _sky_cache.values())
    previous = _sky_cache.get(key)
    if previous is not None:
        _sky_cache_bytes -= len(previous[2])
    _sky_cache[key] = (tuple(mask.shape), kind, payload)
    _sky_cache.move_to_end(key)
    _sky_cache_bytes += len(payload)
    while (len(_sky_cache) > 2048 or _sky_cache_bytes > budget) and _sky_cache:
        _key_old, removed = _sky_cache.popitem(last=False)
        _sky_cache_bytes -= len(removed[2])
    _sky_cache_entries = len(_sky_cache)


def _restore_sky_mask(entry: tuple[tuple[int, int], str, bytes]) -> np.ndarray:
    shape, kind, payload = entry
    if kind == "zero":
        return np.zeros(shape, np.uint8)
    if kind == "full":
        return np.full(shape, 255, np.uint8)
    if kind == "bits":
        bits = np.unpackbits(np.frombuffer(payload, np.uint8), count=shape[0] * shape[1])
        return (bits.reshape(shape) * 255).astype(np.uint8)
    return np.frombuffer(payload, np.uint8).reshape(shape).copy()


def skyseg_cpu_memory_ready() -> bool:
    """Cheap gate before the supervisor copies a frame for a cache lookup."""
    if not _enabled() or _sky_gpu_requested() or sky_onnx_identity() is not None or not sky_configured():
        return False
    version = _asset_version("manifest.json", "skysegsmall_sim-opt-fp16.param",
                             "skysegsmall_sim-opt-fp16.bin")
    with _sky_lock:
        return bool(version == _sky_net_version and
                    "CPU" in _sky_disk_fingerprints and _sky_cache)


def skyseg_cpu_memory_lookup(rgb: np.ndarray) -> tuple[str | None, np.ndarray | None]:
    """Supervisor-only CPU lookup; returns a key only for verified cache state."""
    if not skyseg_cpu_memory_ready():
        return None, None
    version = _asset_version("manifest.json", "skysegsmall_sim-opt-fp16.param",
                             "skysegsmall_sim-opt-fp16.bin")
    with _sky_lock:
        if version != _sky_net_version or "CPU" not in _sky_disk_fingerprints or not _sky_cache:
            return None, None
    key = _key(rgb)
    with _sky_lock:
        if (not _enabled() or _sky_gpu_requested() or not sky_configured()
                or version != _asset_version("manifest.json", "skysegsmall_sim-opt-fp16.param",
                                             "skysegsmall_sim-opt-fp16.bin")
                or version != _sky_net_version or "CPU" not in _sky_disk_fingerprints):
            return None, None
        entry = _sky_cache.get(f"CPU:{key}")
        if entry is None or entry[0] != tuple(rgb.shape[:2]):
            return key, None
        _sky_cache.move_to_end(f"CPU:{key}")
        return key, _restore_sky_mask(entry)


def skyseg_adopt_child_cpu_mask(mask: np.ndarray, status: dict, identity: tuple | None) -> bool:
    """Adopt only a validated CPU result into the existing 64 MiB LRU."""
    if (not _enabled() or _sky_gpu_requested() or sky_onnx_identity() is not None or not sky_configured()
            or not isinstance(status, dict) or status.get("requested") != "CPU"
            or status.get("actual") != "CPU" or status.get("strategy") != "CPU"
            or status.get("gpu_executed") or status.get("device_failure")
            or status.get("gpu_unavailable")
            or status.get("edge_verified_cpu") or status.get("adaptive_cpu")
            or status.get("result_source") not in {"inference", "memory_cache", "disk_cache"}
            or not isinstance(identity, tuple) or len(identity) != 3
            or not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2):
        return False
    key, version, fingerprint = identity
    if (not isinstance(key, str) or len(key) != 32
            or any(char not in "0123456789abcdef" for char in key)
            or not isinstance(version, tuple) or not isinstance(fingerprint, str)
            or len(fingerprint) != 64
            or any(char not in "0123456789abcdef" for char in fingerprint)):
        return False
    current = _asset_version("manifest.json", "skysegsmall_sim-opt-fp16.param",
                             "skysegsmall_sim-opt-fp16.bin")
    if version != current:
        return False
    if not mask.size:
        return False
    minimum, maximum, _, _ = cv2.minMaxLoc(mask)
    if minimum == maximum and minimum in {0, 255}:
        nonzero_count = mask.size if maximum else 0
    else:
        # A uint8 value is binary iff sum(values) == 255 * count(nonzero).
        # OpenCV accumulates into float64, exact for our bounded image sizes.
        nonzero_count = cv2.countNonZero(mask)
        if cv2.sumElems(mask)[0] != 255 * nonzero_count:
            return False
    with _sky_lock:
        _sync_sky_asset_version(current)
        try:
            import ncnn
            if _sky_disk_fingerprint("CPU", ncnn) != fingerprint:
                return False
        except Exception:
            return False
        _put_sky_mask(f"CPU:{key}", mask, known_binary=True,
                      nonzero_count=nonzero_count)
    return True


def _meteor_cache_identity(model, version: tuple) -> tuple:
    backend = getattr(model, "backend", None)
    provider = getattr(backend, "device", "CPUExecutionProvider")
    return (
        version, str(provider),
        str(np.dtype(getattr(model, "dtype", np.float32))),
        bool(getattr(model, "nms", True)),
        int(getattr(model, "multiscale_pred", 2)),
        int(getattr(model, "multiscale_partition", 2)),
        float(getattr(model, "pos_thre", .10)),
        float(getattr(model, "nms_thre", .45)),
        float(getattr(model, "hw_tolerance", .2)),
        str(getattr(model, "input_color_order", "rgb")),
    )


def screening_inference_cache_stats() -> dict[str, int]:
    """Process-wide, thread-safe totals for successful reuse and model calls."""
    with _meteor_lock:
        return dict(_meteor_cache_counts)


def _meteor_disk_fingerprint(model, version: tuple) -> str:
    """Bind disk entries to verified weights, code, runtime and actual backend."""
    identity = _meteor_cache_identity(model, version)
    with _meteor_lock:
        existing = _meteor_disk_fingerprints.get(identity)
        if existing is not None:
            return existing
        _verified("yolov5s_v2.onnx")
        manifest = json.loads((_ASSETS / "manifest.json").read_text(encoding="utf-8"))
        backend = model.backend
        session = getattr(backend, "model_session", None)
        providers = session.get_providers() if session is not None else [backend.device]
        # Source revisions also invalidate the postprocessing and preprocessing.
        # Frozen builds use their application version in addition to model data.
        sources = []
        if not getattr(sys, "frozen", False):
            for name in ("pretrained_detection.py", "metdetpy_inference.py"):
                sources.append(hashlib.sha256((_ROOT / name).read_bytes()).hexdigest())
        payload = ("meteor-single-frame-evidence-v1", VERSION, identity,
                   manifest["models"]["yolov5s_v2.onnx"]["sha256"],
                   _runtime_fingerprint("onnxruntime"), tuple(providers),
                   tuple(backend.input_shape), sources)
        result = hashlib.sha256(repr(payload).encode()).hexdigest()
        _meteor_disk_fingerprints[identity] = result
        return result


def _meteor_disk_key(fingerprint: str, rgb_key: str, sky_key: str) -> str:
    return hashlib.sha256(f"{fingerprint}:{rgb_key}:{sky_key}".encode()).hexdigest()


def _encode_meteor_result(values, evidence) -> bytes:
    rows = []
    for start, end, score in values:
        item = evidence[(start, end)]
        rows.append([list(start), list(end), score, item.label,
                     item.confidence, list(item.box)])
    return json.dumps({"version": 1, "rows": rows}, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def _decode_meteor_result(data: bytes, width: int, height: int):
    obj = json.loads(data)
    if not isinstance(obj, dict) or obj.get("version") != 1 or not isinstance(obj.get("rows"), list) or len(obj["rows"]) > 72:
        raise ValueError("invalid meteor cache header")
    values, evidence = [], {}
    for row in obj["rows"]:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError("invalid meteor cache row")
        start, end, score, label, confidence, box = row
        if (not all(isinstance(p, list) and len(p) == 2 and all(type(v) is int for v in p) for p in (start, end))
                or type(score) is not int or not 0 <= score <= 100
                or label not in ("METEOR", "PLANE/SATELLITE")
                or type(confidence) not in (int, float) or not 0 <= confidence <= 1
                or not isinstance(box, list) or len(box) != 4 or not all(type(v) is int for v in box)):
            raise ValueError("invalid meteor cache evidence")
        x1, y1, x2, y2 = box
        if (not 0 <= x1 < x2 <= width or not 0 <= y1 < y2 <= height
                or any(not 0 <= p[0] < width or not 0 <= p[1] < height for p in (start, end))):
            raise ValueError("meteor cache geometry out of bounds")
        a, b = tuple(start), tuple(end)
        if (a, b) in evidence:
            raise ValueError("duplicate meteor cache evidence")
        values.append((a, b, score))
        evidence[(a, b)] = ModelEvidence(label, float(confidence), tuple(box))
    return tuple(values), evidence


def _sky_probability_once(rgb: np.ndarray, ncnn, *, gpu: bool) -> np.ndarray:
    global _sky_net, _sky_net_backend
    backend = "VulkanFP32" if gpu else "CPU"
    net = _sky_nets.get(backend)
    if net is None:
        net = ncnn.Net()
        net.opt.use_vulkan_compute = gpu
        net.opt.num_threads = 2
        if gpu:
            # Default Vulkan FP16 changed threshold-edge pixels in the
            # reference photographs. Keep the model in FP32 throughout.
            net.opt.use_fp16_packed = False
            net.opt.use_fp16_storage = False
            net.opt.use_fp16_arithmetic = False
        if net.load_param(str(_verified("skysegsmall_sim-opt-fp16.param"))) != 0:
            raise ValueError("SkySeg 参数加载失败")
        if net.load_model(str(_verified("skysegsmall_sim-opt-fp16.bin"))) != 0:
            raise ValueError("SkySeg 权重加载失败")
        _sky_nets[backend] = net
        _log_once(f"sky-ready-{backend}", f"天空分割：SkySeg，{backend} 离线推理")
    _sky_net = net
    _sky_net_backend = backend
    image = np.ascontiguousarray(rgb, dtype=np.uint8)
    model_image = image
    while model_image.shape[0] > 768 and model_image.shape[1] > 768:
        model_image = cv2.pyrDown(model_image, dstsize=(
            model_image.shape[1] // 2, model_image.shape[0] // 2))
    model_h, model_w = model_image.shape[:2]
    mat = ncnn.Mat.from_pixels_resize(
        model_image, ncnn.Mat.PixelType.PIXEL_RGB,
        model_w, model_h, 384, 384)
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
    return probability


def _sky_mask_once(rgb: np.ndarray, ncnn, *, gpu: bool) -> tuple[np.ndarray, bool]:
    probability = multiview_probability(rgb, lambda view: _sky_probability_once(view, ncnn, gpu=gpu))
    return refine_sky(rgb, probability, verify_threshold=gpu)


def _sky_onnx_mask(rgb, key, identity, backend):
    global _sky_last_backend, _sky_result_source, _sky_gpu_executed
    from sky_onnx import frozen_runtime_fingerprint, model_fingerprint, model_predictor
    from semantic_mask_cache import load_mask, save_mask

    runtime = (frozen_runtime_fingerprint() if getattr(sys, "frozen", False)
               else _runtime_fingerprint("onnxruntime"))
    fingerprint = hashlib.sha256(repr((SKY_REFINEMENT_VERSION, model_fingerprint(identity),
                                       runtime)).encode()).hexdigest()
    shape = rgb.shape[:2]
    cache_key = f"{backend}:{fingerprint}:{key}"
    # A DirectML disk hit must still prove the provider initialized in this process.
    predict = model_predictor(identity, backend) if backend == "ONNXDirectML" else None
    if cache_key in _sky_cache:
        _sky_cache.move_to_end(cache_key)
        _sky_result_source = "memory_cache"
        _sky_last_backend = backend
        return _restore_sky_mask(_sky_cache[cache_key])
    try:
        stored = load_mask(key, shape, fingerprint, backend) if runtime is not None else None
    except Exception:
        stored = None
    if stored is None:
        probability = multiview_probability(rgb, predict or model_predictor(identity, backend))
        stored, _ = refine_sky(rgb, probability)
        _sky_result_source = "inference"
        _sky_gpu_executed = backend == "ONNXDirectML"
        try:
            if runtime is not None:
                save_mask(key, shape, fingerprint, backend, stored)
        except Exception:
            pass
    else:
        _sky_result_source = "disk_cache"
    _put_sky_mask(cache_key, stored, known_binary=True)
    _sky_last_backend = backend
    return stored


def sky_mask(rgb: np.ndarray, *, _precomputed_key: str | None = None) -> np.ndarray | None:
    """Return semantic 0/255 sky; a reliable empty result stays all zero."""
    global _sky_net_version, _sky_gpu_unavailable, _sky_gpu_initialized, _sky_last_backend
    global _sky_edge_verified_cpu, _sky_device_failure, _sky_adaptive_cpu
    global _sky_result_source, _sky_gpu_executed
    global _sky_cache_bytes, _sky_cache_entries
    global _sky_onnx_failed_device
    _sky_thread_identity.value = None
    if not _enabled():
        _sky_thread_status.last = {"requested": "CPU", "actual": None,
                                   "result_source": None, "device_failure": False,
                                   "edge_verified_cpu": False, "adaptive_cpu": False}
        return None
    key = _precomputed_key if _precomputed_key is not None else _key(rgb)
    with _sky_lock:
        _sky_edge_verified_cpu = False
        _sky_device_failure = False
        _sky_result_source = None
        _sky_gpu_executed = False
        shape = tuple(rgb.shape[:2])
        version = _asset_version("manifest.json", "skysegsmall_sim-opt-fp16.param",
                                 "skysegsmall_sim-opt-fp16.bin")
        _sync_sky_asset_version(version)
        onnx_identity = sky_onnx_identity()
        if onnx_identity is not None:
            requested = sky_onnx_requested_backend()
            backends = ["ONNXCPU"]
            if requested == "ONNXDirectML":
                if _sky_onnx_failed_device == onnx_identity:
                    _sky_device_failure = True
                else:
                    backends.insert(0, requested)
            for backend in backends:
                try:
                    mask = _sky_onnx_mask(rgb, key, onnx_identity, backend)
                    _sky_adaptive_cpu = False
                    _log_once(f"sky-onnx-ready-{backend}", f"天空分割：外置模型，{backend} 离线推理")
                    _record_sky_call_status()
                    return mask
                except Exception as error:
                    _sky_device_failure = True
                    if backend == "ONNXDirectML":
                        _sky_onnx_failed_device = onnx_identity
                        _log_once("sky-onnx-dml-fallback", f"天空模型 DirectML 不可用，改用 CPU：{error}")
                    else:
                        _log_once("sky-onnx-fallback", f"高精度天空模型不可用，改用 SkySeg：{error}")
        _sky_adaptive_cpu = _sky_gpu_requested() and shape in _sky_adaptive_cpu_shapes
        try:
            import ncnn
        except Exception as error:
            _sky_last_backend = None
            _log_once("sky-fallback", f"SkySeg 不可用，检测将不限定天空：{error}")
            _record_sky_call_status()
            return None
        gpu_wanted = _sky_gpu_requested() and not _sky_gpu_unavailable and not _sky_adaptive_cpu
        if gpu_wanted:
            try:
                _sky_gpu_initialized = True
                gpu_wanted = ncnn.get_gpu_count() > 0
                if not gpu_wanted:
                    _sky_gpu_unavailable = True
                    _sky_device_failure = True
            except Exception as error:
                _sky_gpu_unavailable = True
                _sky_device_failure = True
                gpu_wanted = False
                _log_once("sky-gpu-fallback", f"SkySeg Vulkan 不可用，改用 CPU：{error}")
        for gpu in ([True, False] if gpu_wanted else [False]):
            cache_key = f"{'VulkanFP32' if gpu else 'CPU'}:{key}"
            if cache_key in _sky_cache:
                _sky_cache.move_to_end(cache_key)
                _sky_last_backend = "VulkanFP32" if gpu else "CPU"
                _sky_result_source = "memory_cache"
                _record_sky_cpu_identity(key, version, _sky_last_backend)
                _record_sky_call_status()
                return _restore_sky_mask(_sky_cache[cache_key])
            fingerprint = None
            try:
                from semantic_mask_cache import load_mask
                fingerprint = _sky_disk_fingerprint("VulkanFP32" if gpu else "CPU", ncnn)
                stored = load_mask(key, shape, fingerprint,
                                   "VulkanFP32" if gpu else "CPU")
                if stored is not None:
                    _sky_last_backend = "VulkanFP32" if gpu else "CPU"
                    _sky_result_source = "disk_cache"
                    _put_sky_mask(cache_key, stored, known_binary=True)
                    _record_sky_cpu_identity(key, version, _sky_last_backend)
                    _record_sky_call_status()
                    return stored
            except Exception:
                # Disk cache failure never changes the model result.
                pass
            try:
                mask, uncertain = _sky_mask_once(rgb, ncnn, gpu=gpu)
                _sky_gpu_executed |= gpu
                if uncertain:
                    _log_once("sky-edge-fallback", "SkySeg Vulkan 结果接近天空边界阈值，使用 CPU 精确复核")
                    _sky_edge_verified_cpu = True
                    _sky_edge_streaks[shape] = _sky_edge_streaks.get(shape, 0) + 1
                    if _sky_edge_streaks[shape] >= 3:
                        _sky_adaptive_cpu_shapes.add(shape)
                        _log_once("sky-adaptive-cpu", "天空边界连续临界，本画幅后续图像直接使用 CPU SkySeg")
                    continue
                if gpu:
                    _sky_edge_streaks[shape] = 0
                _sky_last_backend = "VulkanFP32" if gpu else "CPU"
                _sky_result_source = "inference"
                _put_sky_mask(cache_key, mask, known_binary=True)
                _record_sky_cpu_identity(key, version, _sky_last_backend)
                if fingerprint is not None:
                    try:
                        from semantic_mask_cache import save_mask
                        save_mask(key, shape, fingerprint,
                                  "VulkanFP32" if gpu else "CPU", mask)
                    except Exception:
                        pass
                _record_sky_call_status()
                return mask
            except Exception as error:
                _close_sky_net("VulkanFP32" if gpu else "CPU")
                _sky_last_backend = None
                if gpu:
                    _sky_gpu_unavailable = True
                    _sky_device_failure = True
                    _log_once("sky-gpu-fallback", f"SkySeg Vulkan 失败，改用 CPU：{error}")
                    continue
                _log_once("sky-fallback", f"SkySeg 不可用，检测将不限定天空：{error}")
                _record_sky_call_status()
                return None
        _record_sky_call_status()
        return None


def detection_sky_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Semantic restriction for detection; None means scan valid image pixels."""
    mask = sky_mask(rgb)
    if mask is None or not np.any(mask):
        _log_once("sky-unrestricted", "SkySeg 未给出天空范围，流星检测和星点对齐不限定天空，使用有效整图")
        return None
    return mask


def alignment_sky_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Restrict stars only for nonempty SkySeg output; invalid pixels stay excluded."""
    mask = detection_sky_mask(rgb)
    if mask is None:
        return None
    from valid_pixels import valid_pixel_mask
    return cv2.bitwise_and(mask, valid_pixel_mask(rgb))


def write_alignment_sky_sidecar(rgb: np.ndarray, proxy: Path, *, sequence=None) -> None:
    """Store one worker-computed sky region beside the temporary Siril proxy."""
    mask = alignment_sky_mask(rgb)
    if sequence is not None:
        from valid_pixels import valid_pixel_mask

        shape = rgb.shape[:2][::-1]
        stacked_sky = cv2.resize(sequence.sky, shape, interpolation=cv2.INTER_NEAREST)
        ground = cv2.resize(sequence.ground, shape, interpolation=cv2.INTER_LINEAR)
        if mask is None:
            mask = stacked_sky
        else:
            # Prefer the stack only where there is a repeated geographic
            # observation. Preserve individual sky elsewhere near the ridge.
            mixed = cv2.bitwise_or(mask, stacked_sky)
            mask = np.where(ground >= .94, 0, mixed).astype(np.uint8)
        mask = cv2.bitwise_and(mask, valid_pixel_mask(rgb))
    sidecar = proxy.with_name(proxy.stem + "_semantic_sky.png")
    if mask is None:
        sidecar.unlink(missing_ok=True)
        return
    ok, encoded = cv2.imencode(".png", mask)
    if not ok:
        raise IOError(f"无法保存天空区域：{sidecar}")
    encoded.tofile(sidecar)


def alignment_sky_sidecar(proxy: Path) -> np.ndarray | None:
    sidecar = proxy.with_name(proxy.stem + "_semantic_sky.png")
    if not sidecar.is_file():
        return None
    mask = cv2.imdecode(np.fromfile(sidecar, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is not None and not np.any(mask):
        return None
    return mask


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
    report = {
        "backend": VERSION,
        "skyseg": {"runtime": "ncnn", "mask_shape": list(segmented.shape),
                   "sky_pixels": int(np.count_nonzero(segmented))},
        "metdetpy": {"runtime": "onnxruntime", "candidate_count": len(proposals)},
        "verified_assets": {name: hashlib.sha256(_verified(name).read_bytes()).hexdigest()
                            for name in ("skysegsmall_sim-opt-fp16.param",
                                         "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx")},
    }
    real_image_path = os.environ.get("METEOR_PRETRAINED_SMOKE_IMAGE")
    if real_image_path:
        path = Path(real_image_path)
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"无法读取模型烟测照片：{path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        from meteor_composer_core import detect_trails
        real_candidates, _ = detect_trails(rgb, rgb, ranked=True)
        if not isinstance(real_candidates, PretrainedTrails):
            raise RuntimeError("真实照片 MetDetPy 推理未完成")
        semantic = detection_sky_mask(rgb)
        from valid_pixels import valid_pixel_mask
        valid = valid_pixel_mask(rgb) > 0
        report["real_image"] = {
            "path": str(path), "shape": list(rgb.shape),
            "sky_restriction": "skyseg" if semantic is not None else "unrestricted_valid_image",
            "semantic_sky_pixels": int(np.count_nonzero(semantic)) if semantic is not None else 0,
            "valid_pixels": int(np.count_nonzero(valid)),
            "candidates": [{"start": list(start), "end": list(end), "score": score}
                           for start, end, score in real_candidates],
        }
    if os.environ.get("METEOR_SCREENING_SMOKE") == "1":
        # Explicit packaged-screening probe. The preceding composition probe
        # uses a shared CPU model; clear its result cache so this verifies an
        # actual private screening session and its selected provider.
        from meteor_screening_core import ScreeningInferencePool
        screening_image = rgb if real_image_path else image.copy()
        with _meteor_lock:
            _meteor_cache.clear()
            _meteor_prediction_cache.clear()
        pool = ScreeningInferencePool(2)
        screening_candidates = pool.detect(
            screening_image, np.ones(screening_image.shape[:2], np.uint8) * 255,
        )
        if screening_candidates is None or pool.available.empty():
            raise RuntimeError("筛选模型实际推理未完成")
        model, provider = pool.available.get_nowait()
        pool.available.put((model, provider))
        report["screening"] = {
            "provider": provider,
            "session_providers": model.backend.model_session.get_providers(),
            "candidate_count": len(screening_candidates),
            "candidates": [{"start": list(start), "end": list(end), "score": score}
                           for start, end, score in screening_candidates],
        }
    return report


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


@dataclass(frozen=True)
class MeteorPrediction:
    image_key: str
    model: object
    version: tuple
    proposals: tuple


def predict_meteor(rgb: np.ndarray, model, *, image_key=None, version=None,
                   record_timing=None, cache=True) -> MeteorPrediction:
    """Run unchanged FP32 inference and cache proposals before any sky filtering."""
    version = version or _asset_version("manifest.json", "yolov5s_v2.onnx")
    image_key = image_key or _key(rgb)
    key = (_meteor_cache_identity(model, version), image_key)
    with _meteor_lock:
        if cache and key in _meteor_prediction_cache:
            _meteor_prediction_cache.move_to_end(key)
            return MeteorPrediction(image_key, model, version, _meteor_prediction_cache[key])
        _meteor_cache_counts["forwards"] += 1
    # The built-in model converts public BGR back to RGB. Keep other model
    # adapters' contiguous BGR input contract.
    if type(model).__name__ == "YOLOModel" and getattr(model, "input_color_order", None) == "rgb":
        model_input = rgb[..., ::-1]
    else:
        model_input = np.ascontiguousarray(rgb[..., ::-1])
    backend = getattr(model, "backend", None)
    run_seconds = getattr(backend, "run_seconds", 0.)
    run_count = getattr(backend, "run_count", 0)
    started = time.monotonic()
    boxes, predictions = model.forward(model_input)
    if record_timing is not None:
        record_timing("meteor_forward", started)
        count = getattr(backend, "run_count", 0) - run_count
        if count:
            record_timing("meteor_onnx_run", elapsed=getattr(backend, "run_seconds", 0.) - run_seconds,
                          count=count)
    if getattr(model, "last_forward_complete", True) is False:
        raise RuntimeError("MetDetPy model forward incomplete")
    # Copy backend buffers before returning its session to the worker pool.
    proposals = tuple(zip(np.asarray(boxes).copy(), np.asarray(predictions).copy()))
    if cache:
        with _meteor_lock:
            _put(_meteor_prediction_cache, key, proposals, 128)
    return MeteorPrediction(image_key, model, version, proposals)


def detect_pretrained(rgb: np.ndarray, valid_region: np.ndarray | None = None, *,
                      screening_model=None, prediction: MeteorPrediction | None = None,
                      record_timing=None, prefer_directml=False) -> PretrainedTrails | None:
    """Return candidates, including ambiguous plane/satellite tracks for review.

    Empty results are successful inference, not a reason to rerun the old detector.
    The model class is evidence only and never a user feedback/training label.
    """
    global _meteor_net, _meteor_gpu_net, _meteor_net_version
    if not _enabled():
        return None
    if valid_region is None:
        valid_region = detection_sky_mask(rgb)
    h, w = rgb.shape[:2]
    if valid_region is not None:
        region = valid_region.astype(np.uint8, copy=False)
        if region.ndim != 2 or region.shape != (h, w):
            region = cv2.resize(region, (w, h), interpolation=cv2.INTER_NEAREST)
        sky = region > 0
    else:
        from valid_pixels import valid_pixel_mask
        sky = valid_pixel_mask(rgb) > 0
    version = _asset_version("manifest.json", "yolov5s_v2.onnx")
    if prefer_directml and screening_model is None and prediction is None:
        from screening_inference_backend import requested_provider, create_screening_model

        try:
            if requested_provider() == "DmlExecutionProvider":
                with _meteor_lock:
                    if _meteor_gpu_net is None or _meteor_gpu_net[0] != version:
                        model, provider = create_screening_model()
                        if provider == "DmlExecutionProvider":
                            _meteor_gpu_net = version, model
                    if _meteor_gpu_net is not None and _meteor_gpu_net[0] == version:
                        values = detect_pretrained(rgb, valid_region, screening_model=_meteor_gpu_net[1],
                                                   record_timing=record_timing)
                        if values is not None and _meteor_gpu_net[1].backend.device == "DmlExecutionProvider":
                            return values
                        _meteor_gpu_net = None
                        from screening_inference_backend import mark_dml_unavailable

                        mark_dml_unavailable()
                        _log_once("meteor-dml-fallback", "DirectML 推理失败，已切换到 CPU。")
        except (ImportError, OSError, RuntimeError) as error:
            _log_once("meteor-dml-fallback", f"DirectML 无法启动，已切换到 CPU：{error}")
    if prediction is not None:
        screening_model = prediction.model
    model = screening_model if screening_model is not None else _meteor_net
    image_key = prediction.image_key if prediction is not None else _key(rgb)
    key = (_meteor_cache_identity(model, version), image_key, _key(sky))
    # Normal composition callers retain the original whole-inference lock.
    # Screening can supply one private model per worker; its backend lock is
    # instance-local while the shared result cache remains protected here.
    with _meteor_lock if screening_model is None else nullcontext():
        with _meteor_lock:
            if version != _meteor_net_version:
                _meteor_net = None
                _meteor_cache.clear()
                _meteor_disk_fingerprints.clear()
                _meteor_net_version = version
            if key in _meteor_cache:
                _meteor_cache.move_to_end(key)
                values, evidence = _meteor_cache[key]
                _meteor_cache_counts["hits"] += 1
                return PretrainedTrails(values, evidence)
        try:
            if screening_model is None and _meteor_net is None:
                from metdetpy_inference import YOLOModel
                _meteor_net = YOLOModel(str(_verified("yolov5s_v2.onnx")), dtype="float32",
                                       nms=True, warmup=True, multiscale_pred=2,
                                       multiscale_partition=2, providers_key="cpu")
                _log_once("meteor-ready", "流星候选：MetDetPy，CPU 离线推理；分类结果需复核")
            model = screening_model if screening_model is not None else _meteor_net
            disk_cache = disk_key = None
            try:
                from persistent_cache import get_cache
                disk_cache = get_cache()
                if disk_cache.reason in {"ready", "low_space_readonly", "over_budget"}:
                    fingerprint = _meteor_disk_fingerprint(model, version)
                    disk_key = _meteor_disk_key(fingerprint, key[1], key[2])
                    stored = disk_cache.get("meteor_single_frame_v1", disk_key)
                    if stored is not None:
                        values, evidence = _decode_meteor_result(stored, w, h)
                        with _meteor_lock:
                            _put(_meteor_cache, key, (values, evidence), 128)
                            _meteor_cache_counts["hits"] += 1
                        return PretrainedTrails(values, evidence)
            except Exception:
                # A disabled, damaged or unavailable cache cannot alter inference.
                disk_cache = disk_key = None
            with _meteor_lock:
                _meteor_cache_counts["misses"] += 1
            if prediction is None:
                prediction = predict_meteor(rgb, model, image_key=image_key, version=version,
                                            record_timing=record_timing, cache=False)
            elif prediction.version != version:
                raise RuntimeError("MetDetPy model changed during inference")
            values, evidence = [], {}
            proposals = sorted(prediction.proposals, key=lambda item: float(np.max(item[1])), reverse=True)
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
                if (float((rgb[sy, sx].max(axis=1) > 1).mean()) < .95
                        or float(sky[sy, sx].mean()) < .6):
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
            with _meteor_lock:
                _put(_meteor_cache, key, (tuple(values), evidence), 128)
            if disk_cache is not None and disk_key is not None:
                try:
                    disk_cache.put("meteor_single_frame_v1", disk_key,
                                   _encode_meteor_result(values, evidence))
                except Exception:
                    pass
            return PretrainedTrails(values, evidence)
        except Exception as error:
            if getattr(getattr(screening_model, "backend", None), "device", None) == "DmlExecutionProvider":
                _log_once("meteor-dml-inference-error", f"DirectML 推理出错：{error}")
            else:
                _log_once("meteor-fallback", f"MetDetPy 不可用，使用原候选算法：{error}")
            return None


def composite_directml_session():
    """The active composite session, if DirectML was used successfully."""
    with _meteor_lock:
        return None if _meteor_gpu_net is None else _meteor_gpu_net[1].backend.model_session
