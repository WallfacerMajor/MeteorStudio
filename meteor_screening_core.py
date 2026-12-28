"""Temporal meteor screening without a pre-existing clean base image."""

from __future__ import annotations

import json
import hashlib
import os
import queue
import shutil
import time
import threading
import weakref
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import psutil
import rawpy
import tifffile
from PIL import Image, ImageOps
from threadpoolctl import threadpool_limits
from meteor_detection import (
    ML_FEATURE_NAMES,
    calibrate_secondary_candidate_scores,
    candidate_feature_vector,
    fixed_position_repeat_ids,
    predict_gradient_boosting,
    prepare_ml_maps,
)
from background_tasks import BackgroundTaskScheduler, CancellationToken
from screening_selection import (
    candidate_feedback_records, confirmed_track_item, decision_label, keeps_photo,
    label_candidates, retained_results,
    score_cutoff, selection_summary,
)


RAW_SUFFIXES = {".arw", ".nef", ".nrw", ".cr2", ".cr3", ".crw"}
IMAGE_SUFFIXES = RAW_SUFFIXES | {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
SCREENING_ALGORITHM_VERSION = "2026-12-29-trackwise-temporal-v16"
SCREENING_SCHEDULING_VERSION = "bounded-refinement-pipeline-v1"
WEAK_REVIEW_MODE = "标准＋弱迹复核"
WEAK_REVIEW_REVISION = 2
STANDARD_ANALYSIS_MODES = {"标准两阶段", WEAK_REVIEW_MODE}


def screening_model_signature(model: dict | None, *, force_cpu=False) -> str:
    """Tie checkpoint scores to the exact loaded model, including legacy scoring."""
    from pretrained_detection import backend_signature, _ASSETS
    weights = {}
    for name in ("manifest.json", "skysegsmall_sim-opt-fp16.param",
                 "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx"):
        path = _ASSETS / name
        try:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(chunk)
            weights[name] = digest.hexdigest()
        except OSError:
            weights[name] = "missing"
    return hashlib.sha256(json.dumps(
        {"ranker": model, "pretrained": (backend_signature(force_cpu=True) if force_cpu
                                         else backend_signature()), "weights": weights},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")).hexdigest()


def screening_requested_provider(*, force_cpu=False) -> str | None:
    """An unavailable ORT runtime must not abort SkySeg plus legacy screening."""
    try:
        from screening_inference_backend import requested_provider
        return requested_provider(force_cpu=force_cpu)
    except Exception:
        return None


def screening_frame_signature(image: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(np.ascontiguousarray(image).data)
    return digest.hexdigest()


def screening_sky_status_cacheable(status: dict | None) -> bool:
    """Accept only a known per-image semantic result, including CPU edge verification."""
    if not isinstance(status, dict) or status.get("device_failure"):
        return False
    requested, actual = status.get("requested"), status.get("actual")
    if (requested == actual and actual in {"ONNXCPU", "ONNXDirectML"}
            and status.get("result_source") in {"inference", "disk_cache", "memory_cache"}):
        return True
    if requested == actual and actual in {"CPU", "VulkanFP32"}:
        return True
    return (requested == "VulkanFP32" and actual == "CPU"
            and bool(status.get("edge_verified_cpu") or status.get("adaptive_cpu")))


def screening_decode_task(loader: Callable, *args):
    # OpenMP's limit is thread-local on LibRaw builds. Set and restore it in
    # the actual decoding thread, rather than only on the scheduling thread.
    with threadpool_limits(limits=1, user_api="openmp"):
        return loader(*args)


_decode_limit_lock = threading.Lock()
_decode_thread_state = threading.local()


def _screening_decode_pipeline_task(loader: Callable, *args):
    """Set LibRaw's thread-local OpenMP limit once per decode pool thread."""
    if not getattr(_decode_thread_state, "limited", False):
        # Windows can load ONNX runtime modules while decode threads start.
        # Serializing threadpoolctl's module enumeration avoids a transient
        # GetModuleFileNameEx failure being misreported as a damaged photo.
        with _decode_limit_lock:
            try:
                _decode_thread_state.limiter = threadpool_limits(limits=1, user_api="openmp")
            except OSError:
                # The enclosing batch scope already holds the process-wide
                # limit. A missing thread-local limit is preferable to a false
                # source read error; retry on the next job in this thread.
                pass
            else:
                _decode_thread_state.limited = True
    return loader(*args)


def screening_memory_budgets(
    *, available_memory: int | None = None, total_memory: int | None = None,
) -> tuple[int, int]:
    """Use the largest safe preview cache supported by the current machine."""
    memory = psutil.virtual_memory()
    available = int(
        available_memory if available_memory is not None else memory.available
    )
    total = int(total_memory if total_memory is not None else memory.total)
    available = max(0, min(available, total))

    # Preserve enough RAM for the OS, Tk rendering and transient LibRaw/OpenCV
    # arrays, then devote most of the remaining headroom to reusable previews.
    # The total-memory cap prevents a temporarily idle machine from letting one
    # workspace monopolize RAM; the available-memory term adapts to other apps.
    system_reserve = max(2 << 30, int(total * 0.18))
    cache_headroom = max(0, available - system_reserve)
    full_ceiling = min(16 << 30, int(total * 0.50))
    full = int(np.clip(cache_headroom * 0.72, 384 << 20, full_ceiling))
    proxy = int(np.clip(available * 0.04, 64 << 20, 512 << 20))
    return proxy, full


def screening_worker_counts(
    frame_count: int,
    *,
    logical_cpus: int | None = None,
    physical_cpus: int | None = None,
    available_memory: int | None = None,
) -> tuple[int, int]:
    """Choose frame/decode concurrency without nested OpenCV oversubscription."""
    logical = max(1, int(logical_cpus or os.cpu_count() or 4))
    physical = max(
        1, int(physical_cpus or psutil.cpu_count(logical=False) or max(1, logical // 2))
    )
    available = int(
        available_memory
        if available_memory is not None
        else psutil.virtual_memory().available
    )
    # A frame analysis temporarily owns several float/gray/registered arrays.
    # Budget roughly 512 MiB per concurrent frame and leave about one quarter
    # of the physical cores to Tk, the OS and other workspaces.  This arithmetic
    # is deliberately platform-neutral: psutil supplies the same measurements
    # on Windows, macOS and Linux, with the logical-core fallback covering
    # platforms that do not expose physical topology.
    memory_cap = max(1, available // (512 << 20))
    cpu_cap = max(1, min(logical - 1, int(physical * 0.75)))
    analysis = min(max(1, int(frame_count)), 16, memory_cap, cpu_cap)
    # Keep R41's decode budget on smaller machines. Extra LibRaw workers are
    # useful only when analysis buffers and the original decode pool already
    # have separate headroom; each additional in-flight RAW gets 512 MiB.
    baseline_decode = min(4, max(1, analysis // 3))
    reserved = max(8 << 30, (1 << 30) + (analysis + baseline_decode) * (512 << 20))
    extra_decode = max(0, (available - reserved) // (512 << 20))
    decode = min(8, analysis, baseline_decode + extra_decode)
    return analysis, decode


def screening_raw_refinement_decode_limit(
    decode_workers: int, raw_frames: int, sky_workers: int,
    *, available_memory: int | None = None,
    available_commit: int | None = None,
    job_memory_limit: int | None = None,
) -> int:
    """Reduce native RAW overlap only when effective memory headroom is tight."""
    if raw_frames < 16 or sky_workers < 2:
        return decode_workers
    budgets = [int(value) for value in
               (available_memory, available_commit, job_memory_limit)
               if value is not None and value >= 0]
    if not budgets:
        return decode_workers
    tightest = min(budgets)
    # Large AHD RAWs can temporarily hold sensor, demosaic and RGB arrays
    # alongside neighborhood snapshots and two SkySeg models. Below 4.5 GiB,
    # four native decoders leave headroom for those shared buffers. Keep the
    # original decode pool when all known memory supplies are ample.
    if tightest < (7 << 29):
        return min(decode_workers, 3)
    if tightest < (9 << 29):
        return min(decode_workers, 4)
    return decode_workers


def windows_job_memory_limit_bytes() -> int | None:
    """Read the current Windows Job's *whole-job* memory cap, if present."""
    if os.name != "nt":
        return None
    try:
        import ctypes as C
        from ctypes import wintypes as W
        class IoCounters(C.Structure):
            _fields_ = [(name, C.c_uint64) for name in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]
        class BasicLimit(C.Structure):
            _fields_ = [("PerProcessUserTimeLimit", C.c_int64),
                        ("PerJobUserTimeLimit", C.c_int64), ("LimitFlags", W.DWORD),
                        ("MinimumWorkingSetSize", C.c_size_t),
                        ("MaximumWorkingSetSize", C.c_size_t),
                        ("ActiveProcessLimit", W.DWORD), ("Affinity", C.c_size_t),
                        ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]
        class ExtendedLimit(C.Structure):
            _fields_ = [("BasicLimitInformation", BasicLimit),
                        ("IoInfo", IoCounters), ("ProcessMemoryLimit", C.c_size_t),
                        ("JobMemoryLimit", C.c_size_t),
                        ("PeakProcessMemoryUsed", C.c_size_t),
                        ("PeakJobMemoryUsed", C.c_size_t)]
        kernel = C.WinDLL("kernel32", use_last_error=True)
        current = kernel.GetCurrentProcess
        current.restype = W.HANDLE
        in_job = kernel.IsProcessInJob
        in_job.argtypes = [W.HANDLE, W.HANDLE, C.POINTER(W.BOOL)]
        in_job.restype = W.BOOL
        member = W.BOOL()
        if not in_job(current(), None, C.byref(member)) or not member.value:
            return None
        query = kernel.QueryInformationJobObject
        query.argtypes = [W.HANDLE, C.c_int, C.c_void_p, W.DWORD,
                          C.POINTER(W.DWORD)]
        query.restype = W.BOOL
        info = ExtendedLimit()
        if not query(None, 9, C.byref(info), C.sizeof(info), None):
            return None
        # PROCESS_MEMORY (0x100) limits one process. JOB_MEMORY (0x200)
        # limits the parent and both SkySeg children together.
        if info.BasicLimitInformation.LimitFlags & 0x200 and info.JobMemoryLimit:
            return int(info.JobMemoryLimit)
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    return None


def screening_sky_process_workers(
    pending_frames: int, available_memory: int, *,
    raw_frames: int = 0, decode_workers: int = 0,
) -> int:
    """Reserve roughly two GiB after each additional ncnn child model."""
    if pending_frames < 24 or available_memory < (3 << 30):
        return 0
    if raw_frames >= 16:
        # A RAW refinement wave can keep several LibRaw decodes resident while
        # SkySeg children hold their own model buffers. Reserve more RAM than
        # the JPEG policy before adding a second or third child. The first
        # child remains the safe fallback for smaller or memory-limited runs.
        extra_decode = max(0, int(decode_workers) - 4) * (512 << 20)
        if pending_frames >= 512 and available_memory >= (10 << 30) + extra_decode:
            return 3
        if pending_frames >= 48 and available_memory >= (17 << 29) + extra_decode:
            return 2
        return 1
    if pending_frames >= 512 and available_memory >= (7 << 30):
        return 3
    if pending_frames >= 96 and available_memory >= (4 << 30):
        return 2
    return 1


def _windows_commit_budget_bytes() -> tuple[int, int] | None:
    """System commit headroom and limit; do not infer them from pagefile usage."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        size_t = ctypes.c_size_t
        class PerformanceInformation(ctypes.Structure):
            _fields_ = [(name, size_t) for name in (
                "cb", "CommitTotal", "CommitLimit", "CommitPeak", "PhysicalTotal",
                "PhysicalAvailable", "SystemCache", "KernelTotal", "KernelPaged",
                "KernelNonpaged", "PageSize")]
            _fields_ += [(name, ctypes.c_ulong) for name in (
                "HandleCount", "ProcessCount", "ThreadCount")]
        info = PerformanceInformation()
        info.cb = ctypes.sizeof(info)
        function = ctypes.WinDLL("psapi", use_last_error=True).GetPerformanceInfo
        function.argtypes = [ctypes.POINTER(PerformanceInformation), ctypes.c_ulong]
        function.restype = ctypes.c_int
        if not function(ctypes.byref(info), ctypes.sizeof(info)):
            return None
        if not info.PageSize or info.CommitLimit < info.CommitTotal:
            return None
        return (int((info.CommitLimit - info.CommitTotal) * info.PageSize),
                int(info.CommitLimit * info.PageSize))
    except (AttributeError, OSError, TypeError, ValueError):
        return None


def windows_available_commit_bytes() -> int | None:
    budget = _windows_commit_budget_bytes()
    return budget[0] if budget is not None else None


def windows_commit_limit_bytes() -> int | None:
    budget = _windows_commit_budget_bytes()
    return budget[1] if budget is not None else None


def windows_system_drive_space_bytes() -> tuple[int, int] | None:
    """Return free and total bytes on Windows' system volume, if available."""
    if os.name != "nt":
        return None
    drive = os.environ.get("SystemDrive")
    if not drive or len(drive) != 2 or drive[1] != ":" or not drive[0].isalpha():
        return None
    try:
        usage = shutil.disk_usage(drive + "\\")
        return int(usage.free), int(usage.total)
    except (OSError, ValueError):
        return None


def screening_sky_commit_worker_cap(
    available_commit: int | None, *, already_running: int = 0,
    total_commit: int | None = None,
    system_drive_space: tuple[int, int] | None = None,
) -> int:
    """Conservatively bound new SkySeg children by Windows commit headroom."""
    if available_commit is None:
        return 3
    # Each child observed up to 1.63 GiB private commit. Budget at least 2
    # GiB per child plus headroom for the parent, decode and other processes.
    budget = max(0, int(available_commit)) + max(0, int(already_running)) * (2 << 30)
    cap = (3 if budget >= (9 << 30) else
           2 if budget >= (7 << 30) else
           1 if budget >= (4 << 30) else 0)
    if total_commit is not None and system_drive_space is not None:
        free, total = system_drive_space
        low_space = (total > 0 and free >= 0 and
                     free < min(32 << 30, max(4 << 30, total // 100)))
        tight_commit = (total_commit > 0 and
                        budget < (9 << 30) + total_commit // 10)
        if low_space and tight_commit and cap > 1:
            cap -= 1
    return max(cap, min(3, max(0, int(already_running))))


def screening_sky_user_worker_cap(*, already_running: int = 0) -> int:
    """Optional launch-time cap; never retire an already started child."""
    configured = os.environ.get("METEOR_SKYSEG_MAX_WORKERS", "").strip()
    cap = int(configured) if configured in {"1", "2", "3"} else 3
    return max(cap, min(3, max(0, int(already_running))))


def trim_array_cache(cache: OrderedDict[str, np.ndarray], budget: int) -> int:
    total = sum(int(image.nbytes) for image in cache.values())
    while total > budget and len(cache) > 1:
        _path, removed = cache.popitem(last=False)
        total -= int(removed.nbytes)
    return total


def preview_window(paths: list[str], current: str, radius: int = 2) -> list[str]:
    """Current-first window with most capacity assigned to later list items."""
    try:
        center = paths.index(current)
    except ValueError:
        return [current] if current else []
    radius = max(0, int(radius))
    target = min(len(paths), 1 + radius * 2)
    if target <= 1:
        return [current]

    # Sequential review overwhelmingly moves to the following photo. Keep
    # roughly one quarter of the nominal backward radius for quick reversal,
    # and spend the rest on a contiguous forward runway. Near either boundary,
    # transfer unused capacity to the side that still has photos.
    backward = min(center, max(1, radius // 4))
    forward = min(len(paths) - center - 1, target - 1 - backward)
    remaining = target - 1 - forward - backward
    if remaining:
        extra_backward = min(center - backward, remaining)
        backward += extra_backward
        remaining -= extra_backward
    if remaining:
        forward += min(len(paths) - center - 1 - forward, remaining)

    return (
        [current]
        + paths[center + 1:center + 1 + forward]
        + list(reversed(paths[center - backward:center]))
    )


@dataclass
class ScreeningCandidate:
    start: tuple[int, int]
    end: tuple[int, int]
    score: int
    legacy_score: float = 0.0
    # Candidate-level feedback is deliberately separate from the image-level
    # keep/export decision. Only these explicit labels may train the AI.
    label: str = ""
    manual: bool = False
    features: list[float] = field(default_factory=list)
    # Optional winning model-evidence geometry; display/export remains the full
    # physical trajectory. Legacy candidates use their ordinary start/end.
    classification_start: tuple[int, int] | None = None
    classification_end: tuple[int, int] | None = None
    # Model evidence is distinct from a user's explicit feedback label.
    model_label: str = ""
    model_confidence: float = 0.0
    # Review evidence never becomes a user training label.
    detection_score: int = 0
    temporal_status: str = ""
    temporal_matches: int = 0
    physical_evidence: dict[str, float] = field(default_factory=dict)


@dataclass
class ScreeningResult:
    path: str
    candidates: list[ScreeningCandidate]
    score: int
    plane_count: int = 0
    temporal_hits: int = 0
    note: str = ""
    analysis_width: int = 0
    analysis_height: int = 0
    sequence_index: int = -1
    # Appended to retain positional compatibility with saved/test callers that
    # construct the original result shape directly.
    fixed_position_repeats: int = 0
    # Bounded first-pass proxy evidence for optional weak review. Kept only
    # inside raw cache/checkpoint; final results serialize without this field.
    weak_regions: list[list[float]] = field(default_factory=list)
    weak_evaluated: bool = False


def _set_temporal_note(result: ScreeningResult, detail: str) -> None:
    """Keep the detection scope visible when temporal review adds a warning."""
    scope = result.note.split("；", 1)[0]
    if scope.startswith(("MetDetPy · ", "星空区域 ", "检测范围：")):
        result.note = f"{scope}；{detail}"
    else:
        result.note = detail


def pretrained_screening_candidates(current, reference, trails) -> list[ScreeningCandidate]:
    """Keep model scores and provenance; legacy features serve explicit feedback only."""
    maps = prepare_ml_maps(current, reference) if trails else None
    candidates = []
    for start, end, score in trails:
        evidence = trails.evidence[(start, end)]
        features = candidate_feature_vector(maps, start, end, score)
        candidates.append(ScreeningCandidate(
            start, end, score, legacy_score=float(score), features=features.tolist(),
            model_label=evidence.label, model_confidence=evidence.confidence,
        ))
    return candidates


_reusable_inference_lock = threading.Lock()
_reusable_inference_sessions: list[tuple[str, str, object, float]] = []
_reusable_inference_timer: threading.Timer | None = None
_INFERENCE_SESSION_TTL = 90.0


def _expire_reusable_inference_sessions() -> None:
    global _reusable_inference_timer
    with _reusable_inference_lock:
        now = time.monotonic()
        _reusable_inference_sessions[:] = [
            entry for entry in _reusable_inference_sessions if entry[3] > now
        ]
        _reusable_inference_timer = None
        if _reusable_inference_sessions:
            _schedule_inference_expiry_locked()


def _schedule_inference_expiry_locked() -> None:
    global _reusable_inference_timer
    if _reusable_inference_timer is not None:
        _reusable_inference_timer.cancel()
    if not _reusable_inference_sessions:
        _reusable_inference_timer = None
        return
    delay = max(0.01, min(entry[3] for entry in _reusable_inference_sessions) - time.monotonic())
    timer = threading.Timer(delay, _expire_reusable_inference_sessions)
    timer.daemon = True
    timer.start()
    _reusable_inference_timer = timer


def _inference_session_signature() -> str:
    from pretrained_detection import backend_signature
    import onnxruntime as ort
    return f"{backend_signature()}:{ort.__version__}"


class ScreeningInferencePool:
    """One optional DML session or two private CPU sessions for screening."""
    def __init__(self, capacity: int, log_warning=None):
        self.log_warning = log_warning or (lambda *_args: None)
        self.capacity = max(0, min(2, capacity))
        self.available = queue.LifoQueue()
        self.lock = threading.Lock()
        self.created = 0
        self.failed = False
        self.backend = "pending"
        self.force_cpu = False
        self.prefer_cpu = False
        self.record_timing = None

    def _create_model(self, *, force_cpu: bool = False):
        from screening_inference_backend import create_screening_model
        model, provider = create_screening_model(force_cpu=force_cpu or self.force_cpu or self.prefer_cpu)
        self.backend = provider
        if provider == "DmlExecutionProvider":
            self.capacity = 1
        self.log_warning("流星筛选推理后端", provider)
        return model, provider

    def prepare(self) -> None:
        """Initialize the first session while the decoder fills the first wave."""
        from pretrained_detection import configured
        from screening_inference_backend import requested_provider
        if not self.capacity or not configured():
            return
        with self.lock:
            if self.created or self.failed:
                return
            signature = _inference_session_signature()
            requested = requested_provider(force_cpu=self.force_cpu or self.prefer_cpu)
            now = time.monotonic()
            with _reusable_inference_lock:
                _reusable_inference_sessions[:] = [
                    entry for entry in _reusable_inference_sessions
                    if entry[3] > now and entry[0] == signature
                ]
                for index in range(len(_reusable_inference_sessions) - 1, -1, -1):
                    entry = _reusable_inference_sessions[index]
                    if entry[1] == requested:
                        _signature, provider, model, _expiry = _reusable_inference_sessions.pop(index)
                        self.available.put((model, provider))
                        self.created += 1
                        self.backend = provider
                        if provider == "DmlExecutionProvider":
                            self.capacity = 1
                        if self.created >= self.capacity:
                            break
            if self.created:
                return
            try:
                model = self._create_model()
                self.created += 1
            except Exception as exc:
                self.failed = True
                self.log_warning("流星筛选模型初始化失败", str(exc))
                return
        self.available.put(model)

    def release(self) -> None:
        """Retain at most two matching sessions briefly for a later scan."""
        if not self.created or self.failed or psutil.virtual_memory().available < (2 << 30):
            return
        signature = _inference_session_signature()
        now = time.monotonic()
        with _reusable_inference_lock:
            _reusable_inference_sessions[:] = [
                entry for entry in _reusable_inference_sessions
                if entry[3] > now and entry[0] == signature
            ]
            while True:
                try:
                    model, provider = self.available.get_nowait()
                except queue.Empty:
                    break
                _reusable_inference_sessions.append(
                    (signature, provider, model, now + _INFERENCE_SESSION_TTL),
                )
            del _reusable_inference_sessions[:-2]
            _schedule_inference_expiry_locked()

    def detect(self, current: np.ndarray, region: np.ndarray):
        from pretrained_detection import detect_pretrained
        record_timing = self.record_timing
        if record_timing is None:
            return self._invoke(lambda model: detect_pretrained(current, region, screening_model=model))
        return self._invoke(lambda model: detect_pretrained(current, region, screening_model=model,
                                                           record_timing=record_timing),
                            record_timing=record_timing)

    def predict(self, current: np.ndarray, record_timing):
        from pretrained_detection import predict_meteor
        return self._invoke(lambda model: predict_meteor(current, model, record_timing=record_timing),
                            record_timing=record_timing)

    def _invoke(self, operation, *, record_timing=None):
        from pretrained_detection import configured
        if not self.capacity or self.failed or not configured():
            return None
        started = time.monotonic()
        try:
            model = self.available.get_nowait()
        except queue.Empty:
            # Serialize first construction so a DML machine never launches two
            # GPU sessions before the first session lowers the capacity to one.
            with self.lock:
                if self.created < self.capacity:
                    try:
                        model = self._create_model()
                        self.created += 1
                    except Exception as exc:
                        self.failed = True
                        self.log_warning("流星筛选模型初始化失败", str(exc))
                        return None
                else:
                    model = None
            if model is None:
                while True:
                    try:
                        model = self.available.get(timeout=0.25)
                        break
                    except queue.Empty:
                        if self.failed:
                            return None
        if record_timing is not None:
            record_timing("meteor_session_wait", started)
        try:
            try:
                result = operation(model[0])
            except Exception as exc:
                self.log_warning("流星筛选模型推理失败", str(exc))
                result = None
            if result is None and model[1] == "DmlExecutionProvider":
                with self.lock:
                    # Lock this run to CPU before replacement; later callers
                    # must never create another failing DML session.
                    self.force_cpu = True
                    from screening_inference_backend import mark_dml_unavailable
                    mark_dml_unavailable()
                    self.capacity = 2
                    self.backend = "CPUExecutionProvider"
                    self.log_warning("流星筛选 DirectML 推理失败", "当前批次改用 CPU 双会话重试")
                    try:
                        model = self._create_model(force_cpu=True)
                    except Exception as exc:
                        self.failed = True
                        self.created -= 1
                        model = None
                        self.log_warning("流星筛选 CPU 回退失败", str(exc))
                if model is None:
                    return None
                try:
                    result = operation(model[0])
                except Exception as exc:
                    self.log_warning("流星筛选 CPU 回退推理失败", str(exc))
                    result = None
            return result
        finally:
            if model is not None:
                self.available.put(model)


@dataclass(frozen=True)
class ScreeningSource:
    """One physical capture with its canonical original and fast analysis proxy."""

    path: Path
    proxy_path: Path


def merge_screening_user_reviews(
    results: list[ScreeningResult], previous: list[ScreeningResult],
    decisions: dict[str, str], decision_sources: dict[str, str], source: Path,
    unreadable_paths: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, str], dict[str, str]]:
    """Carry explicit reviews into fresh results, never old automatic proposals."""
    def key(path) -> str:
        return os.path.normcase(os.path.abspath(path))
    source_key = key(source)
    old_by_path = {key(item.path): item for item in previous
                   if key(Path(item.path).parent) == source_key}
    decision_by_path = {key(path): (value, decision_sources.get(path, "manual"))
                        for path, value in decisions.items()}
    result_paths = {key(result.path) for result in results}
    for path in unreadable_paths:
        old = old_by_path.get(key(path))
        if old is None or key(path) in result_paths:
            continue
        value, provenance = decision_by_path.get(key(path), (None, None))
        reviewed = [item for item in old.candidates if item.manual or item.label in {"meteor", "not_meteor"}]
        if reviewed or provenance == "manual" and value in {"accept", "reject"}:
            results.append(ScreeningResult(
                old.path, [], 0, note="读取失败；保留人工判断，待重新分析",
                analysis_width=old.analysis_width, analysis_height=old.analysis_height,
                sequence_index=old.sequence_index,
            ))
            result_paths.add(key(path))
    retained_decisions, retained_sources = {}, {}
    for result in results:
        path_key = key(result.path)
        old = old_by_path.get(path_key)
        if old is None:
            continue
        scale_x = max(1, result.analysis_width) / max(1, old.analysis_width) if (
            result.analysis_width and old.analysis_width) else 1.0
        scale_y = max(1, result.analysis_height) / max(1, old.analysis_height) if (
            result.analysis_height and old.analysis_height) else 1.0
        tolerance = max(1.5, min(4.0, max(result.analysis_width, result.analysis_height, 700) / 1400 * 3))
        claimed = set()
        for reviewed in old.candidates:
            if not reviewed.manual and reviewed.label not in {"meteor", "not_meteor"}:
                continue
            restored = screening_candidate_from_json(asdict(reviewed))
            def scaled(point):
                return (round(point[0] * scale_x), round(point[1] * scale_y))
            restored.start, restored.end = scaled(restored.start), scaled(restored.end)
            if restored.classification_start is not None and restored.classification_end is not None:
                restored.classification_start = scaled(restored.classification_start)
                restored.classification_end = scaled(restored.classification_end)
            # Tight endpoint agreement, including reversed lines, avoids moving
            # a negative label to a nearby, unrelated real meteor.
            start, end = np.asarray(restored.start), np.asarray(restored.end)
            matches = []
            for index, candidate in enumerate(result.candidates):
                if index in claimed:
                    continue
                a, b = np.asarray(candidate.start), np.asarray(candidate.end)
                distance = min(max(np.linalg.norm(start - a), np.linalg.norm(end - b)),
                               max(np.linalg.norm(start - b), np.linalg.norm(end - a)))
                if distance <= tolerance:
                    matches.append((distance, index))
            if matches:
                _distance, index = min(matches)
                candidate = result.candidates[index]
                candidate.label = restored.label
                if restored.manual:
                    if candidate.start != restored.start or candidate.end != restored.end:
                        # Auto features/core describe its original endpoints.
                        # Explicit learning must remeasure the retained drawing.
                        candidate.features = []
                        candidate.classification_start = candidate.classification_end = None
                    candidate.start, candidate.end = restored.start, restored.end
                    candidate.manual = True
                claimed.add(index)
            else:
                result.candidates.append(restored)
                claimed.add(len(result.candidates) - 1)
        value, provenance = decision_by_path.get(path_key, (None, None))
        if provenance == "manual" and value in {"accept", "reject"}:
            retained_decisions[result.path], retained_sources[result.path] = value, "manual"
        else:
            labels = [candidate.label for candidate in result.candidates]
            if "meteor" in labels:
                retained_decisions[result.path], retained_sources[result.path] = "accept", "candidate"
            elif labels and all(label == "not_meteor" for label in labels):
                retained_decisions[result.path], retained_sources[result.path] = "reject", "candidate"
    return retained_decisions, retained_sources


def screening_sources_from_paths(paths) -> list[ScreeningSource]:
    """Collapse same-directory, same-stem RAW/JPG pairs within the selection."""
    groups: dict[tuple[Path, str], list[Path]] = {}
    for path in paths:
        # macOS AppleDouble sidecars such as ``._DSC0001.ARW`` only contain
        # Finder metadata. Their borrowed extension made LibRaw try (and fail)
        # to decode one bogus RAW for every real photo on copied drives.
        if (
            path.is_file()
            and not path.name.startswith("._")
            and path.suffix.lower() in IMAGE_SUFFIXES
        ):
            groups.setdefault((path.parent, path.stem.casefold()), []).append(path)
    priority = {
        ".arw": 0, ".nef": 1, ".nrw": 2, ".cr3": 3, ".cr2": 4, ".crw": 5,
        ".tif": 10, ".tiff": 11, ".jpg": 20, ".jpeg": 21, ".png": 22,
    }
    sources = []
    for paths in groups.values():
        canonical = min(paths, key=lambda item: (priority.get(item.suffix.lower(), 99), item.name.casefold()))
        jpeg = next(
            (item for item in paths if item.suffix.lower() in {".jpg", ".jpeg"}),
            None,
        )
        sources.append(ScreeningSource(canonical, jpeg or canonical))
    return sources


def discover_screening_sources(folder: Path) -> list[ScreeningSource]:
    """Collapse same-stem RAW/JPG pairs while preserving the original RAW path."""
    return screening_sources_from_paths(folder.iterdir())


def _normalize_image(array: np.ndarray) -> np.ndarray:
    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    if array.ndim == 3 and array.shape[0] in (3, 4) and array.shape[-1] not in (3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.ndim != 3 or array.shape[-1] not in (3, 4):
        raise ValueError(f"不支持的图片形状：{array.shape}")
    return array[..., :3]


def read_screening_image(path: Path, max_dimension: int | None = None) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix in RAW_SUFFIXES:
        # Decode only into memory for analysis/preview. The source RAW is never
        # rewritten; selected files are later copied byte-for-byte.
        with rawpy.imread(str(path)) as raw:
            full_resolution = max_dimension is None
            array = raw.postprocess(
                half_size=not full_resolution,
                demosaic_algorithm=(
                    rawpy.DemosaicAlgorithm.AHD if full_resolution
                    else rawpy.DemosaicAlgorithm.LINEAR
                ),
                use_camera_wb=True,
                use_auto_wb=False,
                no_auto_bright=False,
                output_bps=8,
            )
    elif suffix in {".tif", ".tiff"}:
        from shared_photo_cache import cached_tiff_array
        array = cached_tiff_array(path, copy=False)
    elif suffix == ".png" or (suffix in {".jpg", ".jpeg"} and max_dimension is None):
        # PNG always decodes at full size. An undrafted JPEG display read has
        # the same EXIF/RGB policy as the other workspaces. Shared immutable
        # source pixels avoid a second decode when users move between tools.
        from shared_photo_cache import cached_pillow_rgb
        array = cached_pillow_rgb(path, copy=False)
    else:
        with Image.open(path) as image:
            # JPEG decoders can create a reduced image directly instead of
            # allocating and decoding every full-resolution pixel first.
            if max_dimension and suffix in {".jpg", ".jpeg"}:
                image.draft("RGB", (max_dimension, max_dimension))
            # exif_transpose() makes a full-size copy even for the common
            # orientation=1 RGB frame, and convert("RGB") makes another. Read
            # those already-correct pixels directly; keep the original path
            # for rotated, mirrored and non-RGB inputs.
            if image.mode == "RGB" and image.getexif().get(274, 1) in (None, 1):
                array = np.asarray(image)
            else:
                array = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
    array = _normalize_image(np.asarray(array))
    if array.dtype == np.uint8:
        return array
    if array.dtype == np.uint16:
        # The existing float32 conversion maps every uint16 value to x // 257
        # (all 65,536 inputs checked). Keep the same 8-bit detection pixels
        # without a full-frame float copy, clip and nan_to_num pass.
        return (array // 257).astype(np.uint8)
    values = array.astype(np.float32)
    if np.issubdtype(array.dtype, np.integer):
        maximum = float(np.iinfo(array.dtype).max)
        values *= 255.0 / max(1.0, maximum)
    else:
        finite = values[np.isfinite(values)]
        high = float(np.percentile(finite, 99.9)) if finite.size else 1.0
        if high <= 1.5:
            values *= 255.0
        else:
            values *= 255.0 / max(1.0, high)
    return np.nan_to_num(values).clip(0, 255).astype(np.uint8)


def screening_preview(path: Path, max_dimension: int = 1400) -> np.ndarray:
    rgb = read_screening_image(path, max_dimension)
    height, width = rgb.shape[:2]
    scale = min(1.0, max_dimension / max(1, width, height))
    if scale < 1.0:
        rgb = cv2.resize(
            rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    return rgb


def screening_fast_preview(
    path: Path, max_dimension: int = 1400, fallback_path: Path | None = None,
    *, retain_raw_preview: bool = True,
) -> np.ndarray:
    """Decode a screening proxy without demosaicing the complete RAW frame."""
    if path.suffix.lower() not in RAW_SUFFIXES:
        return screening_preview(path, max_dimension)
    try:
        # An embedded camera preview needs only the RAW header and thumbnail.
        # imread() also unpacks the full sensor mosaic before extract_thumb().
        raw = rawpy.RawPy()
        try:
            raw.open_file(str(path))
            flip = int(raw.sizes.flip)
            thumbnail = raw.extract_thumb()
        finally:
            raw.close()
        def finish_preview(rgb: np.ndarray, jpeg_bgr: bool) -> np.ndarray:
            if flip == 3:
                rgb = cv2.rotate(rgb, cv2.ROTATE_180)
            elif flip == 5:
                rgb = cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif flip == 6:
                rgb = cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
            height, width = rgb.shape[:2]
            scale = min(1.0, max_dimension / max(1, width, height))
            if scale < 1.0:
                rgb = cv2.resize(
                    rgb, (max(1, round(width * scale)), max(1, round(height * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            if jpeg_bgr:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            return np.ascontiguousarray(rgb)

        if thumbnail.format == rawpy.ThumbFormat.JPEG:
            def decode_embedded_jpeg() -> np.ndarray:
                encoded = np.frombuffer(thumbnail.data, dtype=np.uint8)
                rgb_flag = getattr(cv2, "IMREAD_COLOR_RGB", None)
                rgb = None
                if rgb_flag is not None:
                    try:
                        rgb = cv2.imdecode(encoded, rgb_flag)
                    except (cv2.error, TypeError, ValueError):
                        pass
                jpeg_bgr = (rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3
                            or rgb.dtype != np.uint8 or not rgb.size)
                if jpeg_bgr:
                    rgb = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
                if rgb is None:
                    raise ValueError("RAW 内嵌 JPEG 预览无法解码")
                return finish_preview(rgb, jpeg_bgr)

            if not retain_raw_preview:
                return decode_embedded_jpeg()
            from shared_photo_cache import cached_raw_embedded_jpeg
            return cached_raw_embedded_jpeg(
                thumbnail.data, flip, max_dimension, decode_embedded_jpeg,
                retain=retain_raw_preview,
            )
        rgb = _normalize_image(np.asarray(thumbnail.data))
        if rgb.dtype != np.uint8:
            rgb = _normalize_image(rgb).clip(0, 255).astype(np.uint8)
        return finish_preview(rgb, False)
    except Exception:
        # Some cameras omit the embedded preview. A camera-generated same-stem
        # JPEG is the next-cheapest faithful proxy; only then demosaic RAW.
        if fallback_path is not None and fallback_path != path:
            return screening_preview(fallback_path, max_dimension)
        return screening_preview(path, max_dimension)


def match_screening_display_tone(rgb: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Match RAW display tone to the first camera preview, before 8-bit output.

    Centered samples at first-preview resolution fit a monotone channel curve.
    Zero and sensor white stay fixed; bright-tail anchors retain small stars
    and thin trails that a much smaller fitting sample would average away.
    Image contents and analysis arrays remain untouched.
    """
    percentiles = np.asarray([0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70,
                              80, 90, 95, 98, 99, 99.5, 99.8, 99.9,
                              99.95, 99.99, 99.995], dtype=np.float64)

    def channel_percentiles(channel: np.ndarray) -> np.ndarray:
        # Counting the bounded integer range avoids sorting millions of sample
        # pixels. Keep NumPy's linear rank and interpolation operations exactly.
        if channel.dtype not in (np.dtype('uint8'), np.dtype('uint16')) or not channel.size:
            return np.percentile(channel, percentiles)
        counts = np.bincount(channel.ravel(), minlength=np.iinfo(channel.dtype).max + 1)
        cumulative = np.cumsum(counts)
        ranks = (channel.size - 1) * (percentiles / 100)
        lower_rank = np.floor(ranks).astype(np.intp)
        upper_rank = np.ceil(ranks).astype(np.intp)
        lower = np.searchsorted(cumulative, lower_rank, side='right').astype(np.float64)
        upper = np.searchsorted(cumulative, upper_rank, side='right').astype(np.float64)
        weight = ranks - lower_rank
        delta = upper - lower
        result = lower + delta * weight
        high_weight = weight >= 0.5
        result[high_weight] = upper[high_weight] - delta[high_weight] * (1 - weight[high_weight])
        return result

    def sample(image: np.ndarray) -> np.ndarray:
        height, width = image.shape[:2]
        scale = min(1.0, 1400 / max(height, width))
        return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA) if scale < 1 else image

    # RAW/JPEG often differ by a small camera border. Center-crop only the
    # fitting samples to a common aspect; never crop the displayed full frame.
    source_sample, target_sample = sample(rgb), sample(reference)
    aspect = min(source_sample.shape[1] / source_sample.shape[0],
                 target_sample.shape[1] / target_sample.shape[0])
    def center_crop(image: np.ndarray) -> np.ndarray:
        width = max(1, min(image.shape[1], round(image.shape[0] * aspect)))
        left = (image.shape[1] - width) // 2
        return image[:, left:left + width]
    source_sample, target_sample = center_crop(source_sample), center_crop(target_sample)
    maximum = int(np.iinfo(rgb.dtype).max)
    levels = np.arange(maximum + 1, dtype=np.float64)
    output = np.empty(rgb.shape, dtype=np.uint8)
    for channel in range(3):
        source_points = channel_percentiles(source_sample[..., channel])
        target_points = channel_percentiles(target_sample[..., channel])
        # Repeated black levels are common in night images. One anchor per
        # source level avoids ambiguous interpolation and preserves true black.
        valid = (source_points > 0) & (source_points < maximum)
        points, first = np.unique(source_points[valid], return_index=True)
        values = target_points[valid][first]
        lut = np.rint(np.interp(levels, np.r_[0, points, maximum],
                                np.r_[0, values, 255])).clip(0, 255).astype(np.uint8)
        # A full-frame advanced-indexing result costs another byte per pixel.
        # Limit that temporary while retaining the original LUT and rounding.
        for top in range(0, rgb.shape[0], 256):
            bottom = min(top + 256, rgb.shape[0])
            output[top:bottom, :, channel] = lut[rgb[top:bottom, :, channel]]
    return output


def read_screening_display_image(path: Path, reference: np.ndarray | None = None) -> np.ndarray:
    """Full display pixels; detection keeps read_screening_image's policy."""
    if path.suffix.lower() not in RAW_SUFFIXES:
        return read_screening_image(path, None)
    if reference is None:
        reference = screening_fast_preview(path)
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            half_size=False, demosaic_algorithm=rawpy.DemosaicAlgorithm.AHD,
            use_camera_wb=True, use_auto_wb=False, no_auto_bright=True,
            output_bps=16,
        )
    return match_screening_display_tone(_normalize_image(np.asarray(rgb)), reference)


def capture_sort_key(path: Path) -> tuple[str, str]:
    """Prefer EXIF capture time and fall back to the stable filename order."""
    captured = ""
    try:
        with Image.open(path) as image:
            exif = image.getexif()
            captured = str(exif.get(36867) or exif.get(306) or "")
    except Exception:
        pass
    if not captured and path.suffix.lower() in {".tif", ".tiff"}:
        try:
            with tifffile.TiffFile(path) as tif:
                tags = tif.pages[0].tags
                captured = str(tags[306].value) if 306 in tags else ""
                nested = tags.get("ExifTag")
                if nested is not None and isinstance(nested.value, dict):
                    captured = str(nested.value.get("DateTimeOriginal") or captured)
        except Exception:
            pass
    return captured or "9999", path.name.casefold()


def _screening_sort_key_task(path: Path) -> tuple[str, str]:
    return capture_sort_key(path)


def sort_screening_sources(sources: list[ScreeningSource], token=None, progress=None) -> list[ScreeningSource]:
    """Read independent EXIF headers concurrently before the first decode wave."""
    if not sources:
        return []
    decorated = []
    with ThreadPoolExecutor(max_workers=min(4, len(sources)), thread_name_prefix="meteor-exif") as pool:
        futures = [pool.submit(_screening_sort_key_task, item.proxy_path) for item in sources]
        for index, (item, future) in enumerate(zip(sources, futures), start=1):
            if token is not None and token.cancelled:
                for pending in futures[index - 1:]:
                    pending.cancel()
                return []
            decorated.append((future.result(), item))
            if progress is not None and (index == 1 or index == len(sources) or index % 25 == 0):
                progress(index, len(sources), item.path.name)
    decorated.sort(key=lambda entry: entry[0])
    return [item for _key, item in decorated]


def screening_feedback_file_path() -> Path:
    # The screening and compositing workspaces intentionally share one model
    # data directory, so explicit screening labels can improve the same AI.
    from meteor_composer_core import user_model_file_path
    return user_model_file_path().parent / "screening_candidate_feedback.json"


def screening_diagnostics_file_path() -> Path:
    """Developer-readable false-positive/false-negative case history."""
    return screening_feedback_file_path().with_name("screening_diagnostic_cases.json")


def save_screening_diagnostic_event(record: dict, path: Path | None = None) -> Path:
    """Append one reviewed failure case without touching any source image."""
    destination = path or screening_diagnostics_file_path()
    records: list[dict] = []
    try:
        if destination.is_file():
            payload = json.loads(destination.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                records = [item for item in payload if isinstance(item, dict)]
    except (OSError, ValueError, TypeError):
        records = []
    records.append(record)
    records = records[-10000:]
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    os.replace(temporary, destination)
    return destination


def screening_autosave_file_path() -> Path:
    from meteor_composer_core import autosave_file_path
    return autosave_file_path().parent / "screening_autosave.json"


def screening_source_key(value: str | Path) -> str:
    text = str(value).strip()
    return os.path.normcase(os.path.abspath(Path(text).expanduser())) if text else ""


def screening_review_archive_path(source_key: str) -> Path:
    digest = hashlib.sha256(source_key.encode("utf-8")).hexdigest()
    return screening_autosave_file_path().parent / "screening_reviews" / f"{digest}.json"


def screening_analysis_checkpoint_file_path() -> Path:
    """Persistent in-progress batch state, separate from reviewed UI state."""
    return screening_autosave_file_path().with_name("screening_analysis_checkpoint.json")


def screening_sequence_signature(sources: list[ScreeningSource]) -> str:
    """Fingerprint ordered inputs without reading or modifying image contents."""
    digest = hashlib.sha256()
    for source in sources:
        for role, path in (("source", source.path), ("proxy", source.proxy_path)):
            if role == "proxy" and path == source.path:
                continue
            try:
                stat = path.stat()
                metadata = f"{stat.st_size}:{stat.st_mtime_ns}"
            except OSError:
                metadata = "missing"
            normalized = os.path.normcase(os.path.abspath(path))
            digest.update(f"{role}\0{normalized}\0{metadata}\n".encode("utf-8"))
    return digest.hexdigest()


def screening_candidate_from_json(payload: dict) -> ScreeningCandidate:
    physical = payload.get("physical_evidence")
    return ScreeningCandidate(
        tuple(int(value) for value in payload["start"]),
        tuple(int(value) for value in payload["end"]),
        int(payload.get("score", 0)),
        legacy_score=float(payload.get("legacy_score", 0.0)),
        label=str(payload.get("label", "")),
        manual=bool(payload.get("manual", False)),
        features=[float(value) for value in payload.get("features", [])],
        classification_start=(tuple(int(v) for v in payload["classification_start"])
                              if payload.get("classification_start") is not None else None),
        classification_end=(tuple(int(v) for v in payload["classification_end"])
                            if payload.get("classification_end") is not None else None),
        model_label=str(payload.get("model_label", "")),
        model_confidence=float(payload.get("model_confidence", 0.0)),
        detection_score=int(payload.get("detection_score", 0)),
        temporal_status=str(payload.get("temporal_status", "")),
        temporal_matches=int(payload.get("temporal_matches", 0)),
        physical_evidence={str(key): float(value) for key, value in
                           (physical.items() if isinstance(physical, dict) else ())
                           if isinstance(value, (float, int)) and np.isfinite(value)},
    )


def _retain_proxy_only_candidates(first: ScreeningResult, precise: ScreeningResult) -> int:
    """Keep credible first-pass lines that disappear in RAW refinement for review.

    Proxy detections are projected to the precise image, then kept below the
    automatic photo cutoff. They must not replace a geometrically matching RAW
    detection or acquire an explicit feedback label.
    """
    if not first.analysis_width or not first.analysis_height or not precise.analysis_width or not precise.analysis_height:
        return 0
    scale = np.asarray((precise.analysis_width / first.analysis_width,
                        precise.analysis_height / first.analysis_height), float)
    retained = 0
    for old in first.candidates:
        if old.score < 50 or old.manual or old.label:
            continue
        a, b = np.asarray(old.start, float) * scale, np.asarray(old.end, float) * scale
        if any(not np.isfinite(value) for value in (*a, *b)):
            continue
        bounds = np.asarray((precise.analysis_width - 1, precise.analysis_height - 1), float)
        a, b = np.clip(a, 0, bounds), np.clip(b, 0, bounds)
        length = float(np.linalg.norm(b - a))
        if length < 6:
            continue
        center = (a + b) * 0.5
        direction = (b - a) / length
        matched = False
        for new in precise.candidates:
            c, d = np.asarray(new.start, float), np.asarray(new.end, float)
            new_length = float(np.linalg.norm(d - c))
            if new_length < 6:
                continue
            new_direction = (d - c) / new_length
            delta = (c + d) * 0.5 - center
            if (abs(float(direction @ new_direction)) >= np.cos(np.deg2rad(9))
                    and abs(float(delta @ np.asarray((-direction[1], direction[0]))))
                    <= max(8.0, min(length, new_length) * 0.08)
                    and abs(float(delta @ direction)) <= max(12.0, max(length, new_length) * 0.7)):
                matched = True
                break
        if matched:
            continue
        clone = screening_candidate_from_json(asdict(old))
        clone.start = tuple(int(round(value)) for value in a)
        clone.end = tuple(int(round(value)) for value in b)
        clone.classification_start = clone.classification_end = None
        clone.features = []  # Proxy features refer to different pixels.
        clone.detection_score = old.score
        clone.score = min(old.score, 49)
        clone.temporal_status = "proxy_only"
        precise.candidates.append(clone)
        retained += 1
    if retained:
        precise.candidates.sort(key=lambda item: item.score, reverse=True)
        precise.score = max((item.score for item in precise.candidates), default=0)
        _set_temporal_note(precise, f"首轮轨迹有 {retained} 条未在原片精查中重现，保留低优先级复核")
    return retained


def screening_result_from_json(payload: dict, *, raw: bool = False) -> ScreeningResult:
    candidates = [
        screening_candidate_from_json(item) for item in payload.get("candidates", [])
    ]
    result = ScreeningResult(
        str(payload.get("path", "")), candidates, int(payload.get("score", 0)),
        plane_count=int(payload.get("plane_count", 0)),
        temporal_hits=int(payload.get("temporal_hits", 0)),
        fixed_position_repeats=int(payload.get("fixed_position_repeats", 0)),
        note=str(payload.get("note", "")),
        analysis_width=int(payload.get("analysis_width", 0)),
        analysis_height=int(payload.get("analysis_height", 0)),
        sequence_index=int(payload.get("sequence_index", -1)),
        weak_regions=[list(row) for row in payload.get("weak_regions", [])
                      if isinstance(row, (list, tuple)) and len(row) == 10][:96],
        weak_evaluated=payload.get("weak_evaluated") is True,
    )
    if not raw:
        suppressed = suppress_dense_temporal_clutter(result)
        if suppressed:
            _set_temporal_note(result, f"连续多帧云层/结构已抑制 {suppressed} 条候选")
    return result


def _screening_identity(item: ScreeningSource) -> tuple[str, str]:
    from persistent_cache import make_file_key
    source_key = make_file_key(item.path, algorithm="screening-input-v1", full_content=True)
    proxy_key = (source_key if item.proxy_path == item.path else make_file_key(
        item.proxy_path, algorithm="screening-proxy-v1", full_content=True))
    return source_key, proxy_key


def _screening_frame_keys(index, lower, neighborhood, analysis_mode, model_signature):
    stages = {}
    for stage in ("first_pass", "refine"):
        payload = [SCREENING_ALGORITHM_VERSION, analysis_mode, model_signature, stage,
                   index - lower, neighborhood]
        if analysis_mode == WEAK_REVIEW_MODE:
            payload.append(WEAK_REVIEW_REVISION)
        stages[stage] = hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")).hexdigest()
    return stages


class _ScreeningKeyWindow:
    """Retain digests only and resolve the current bounded dependency window."""

    def __init__(self, sources, mode, model_signature, token):
        self.sources = sources
        self.mode = mode
        self.model_signature = model_signature
        self.token = token
        self.identities = {}
        self.seconds = 0.0

    def resolve(self, indices):
        started = time.monotonic()
        keys = {}
        for index in indices:
            if self.token.cancelled:
                break
            start = max(0, index - 3)
            end = min(len(self.sources), index + 4)
            for neighbor in range(start, end):
                if self.token.cancelled:
                    return keys
                if neighbor not in self.identities:
                    try:
                        self.identities[neighbor] = _screening_identity(self.sources[neighbor])
                    except (ImportError, OSError, ValueError, TypeError):
                        self.identities[neighbor] = None
            neighborhood = [self.identities[neighbor] for neighbor in range(start, end)]
            if all(neighborhood):
                keys[index] = _screening_frame_keys(index, start, neighborhood,
                                                     self.mode, self.model_signature)
        self.seconds += time.monotonic() - started
        return keys


def screening_incremental_keys(
    sources: list[ScreeningSource], analysis_mode: str, model_signature: str,
    token: CancellationToken | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, str]]:
    """Identify each frame and its exact temporal dependency window in O(N)."""
    identities = []
    remote = any(str(item.path).startswith(("\\\\", "//"))
                 or str(item.proxy_path).startswith(("\\\\", "//")) for item in sources)
    if len(sources) < 24 or remote:
        workers = 1
    else:
        total_bytes = sum(item.path.stat().st_size
                          + (item.proxy_path.stat().st_size if item.proxy_path != item.path else 0)
                          for item in sources)
        workers = min(os.cpu_count() or 2, 4 if total_bytes >= (512 << 20) else 2)
    if workers == 1:
        for number, item in enumerate(sources, 1):
            if token is not None and token.cancelled:
                return []
            identities.append(_screening_identity(item))
            if progress is not None and (number == 1 or number == len(sources) or number % 25 == 0):
                progress(number, len(sources), item.path.name)
    else:
        # At most two waves of complete file hashes are queued. Results and
        # progress stay in capture order; no neighbor or input is sampled.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meteor-identity") as pool:
            pending = {}
            next_index = 0
            def submit_next() -> None:
                nonlocal next_index
                if next_index < len(sources):
                    pending[next_index] = pool.submit(_screening_identity, sources[next_index])
                    next_index += 1
            for _ in range(min(len(sources), workers * 2)):
                submit_next()
            for index, item in enumerate(sources):
                if token is not None and token.cancelled:
                    for future in pending.values():
                        future.cancel()
                    return []
                identities.append(pending.pop(index).result())
                submit_next()
                number = index + 1
                if progress is not None and (number == 1 or number == len(sources) or number % 25 == 0):
                    progress(number, len(sources), item.path.name)
    keys = []
    for index in range(len(sources)):
        lower = max(0, index - 3)
        neighborhood = identities[lower:min(len(sources), index + 4)]
        keys.append(_screening_frame_keys(index, lower, neighborhood, analysis_mode, model_signature))
    return keys


def load_screening_checkpoint(path: Path | None) -> dict | None:
    if path is None or not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("format") == "meteor-screening-checkpoint-v1":
            return payload
        return None
    except (OSError, ValueError, TypeError):
        return None


def write_screening_checkpoint(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, separators=(",", ":"),
                   default=screening_json_default),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def screening_json_default(value: object) -> dict:
    """Expose dataclass fields to JSON without recursively copying result trees."""
    if is_dataclass(value) and not isinstance(value, type):
        return {item.name: getattr(value, item.name) for item in fields(value)
                if item.name not in {"weak_regions", "weak_evaluated"}
                or bool(getattr(value, item.name))}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def inspect_screening_checkpoint(path: Path, source: Path, analysis_mode: str) -> dict | None:
    """Lightweight UI preflight; the analysis worker still verifies full hashes."""
    checkpoint = load_screening_checkpoint(path)
    if not checkpoint or checkpoint.get("stage") not in {"first_pass", "refine", "completed"}:
        return None
    if (checkpoint.get("raw_result_revision") != 1
            or checkpoint.get("algorithm_version") != SCREENING_ALGORITHM_VERSION
            or checkpoint.get("source_dir") != screening_source_key(source)
            or checkpoint.get("analysis_mode") != analysis_mode):
        return None
    if analysis_mode == WEAK_REVIEW_MODE and checkpoint.get("weak_review_revision") != WEAK_REVIEW_REVISION:
        return None
    sources = sort_screening_sources(discover_screening_sources(source))
    files = [str(item.path) for item in sources]
    if (len(files) < 3 or checkpoint.get("sequence_signature") != screening_sequence_signature(sources)
            or not isinstance(checkpoint.get("frame_keys"), list)
            or len(checkpoint["frame_keys"]) != len(files)
            or any(not isinstance(item, dict) or not item.get("first_pass") or not item.get("refine")
                   for item in checkpoint["frame_keys"])):
        return None
    from meteor_composer_core import load_meteor_ranker
    if checkpoint.get("model_signature") != screening_model_signature(load_meteor_ranker()):
        return None
    results = checkpoint.get("results")
    file_set = set(files)
    if not isinstance(results, list) or any(not isinstance(item, dict) or item.get("path") not in file_set
                                            or not isinstance(item.get("candidates", []), list)
                                            for item in results):
        return None
    result_paths = {item["path"] for item in results}
    if len(result_paths) != len(results):
        return None
    completed = len(result_paths)
    errors = checkpoint.get("decode_errors", [])
    if not isinstance(errors, list):
        return None
    if any(not isinstance(item, list) or len(item) != 2 or item[0] not in file_set for item in errors):
        return None
    completed += len({item[0] for item in errors if item[0] not in result_paths})
    stage = checkpoint["stage"]
    if stage == "completed" and completed != len(files):
        return None
    if stage == "refine" and analysis_mode in STANDARD_ANALYSIS_MODES:
        eligible = {item["path"] for item in results if item.get("candidates") or item.get("plane_count")}
        saved_refined = checkpoint.get("refined_paths", [])
        if not isinstance(saved_refined, list):
            return None
        refined = set(saved_refined) & eligible
        progress = f"精查 {len(refined)}/{len(eligible)}；首轮 {completed}/{len(files)}"
    elif stage == "completed":
        progress = f"已完成 {completed}/{len(files)}；待恢复审核结果"
    else:
        progress = f"首轮 {completed}/{len(files)}"
    return {"progress": progress, "paused_by_user": checkpoint.get("paused_by_user") is True,
            "stage": stage}


def save_screening_feedback(records: list[dict]) -> Path | None:
    if not records:
        return None
    path = screening_feedback_file_path()
    existing: dict[str, dict] = {}
    try:
        if path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            existing = {str(item["id"]): item for item in payload if isinstance(item, dict) and "id" in item}
    except (OSError, ValueError, TypeError):
        existing = {}
    for record in records:
        existing[str(record["id"])] = record
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".writing.json")
    temporary.write_text(
        json.dumps(list(existing.values()), ensure_ascii=False, indent=2), encoding="utf-8",
    )
    os.replace(temporary, path)
    return path


class _RegistrationFeatures:
    """Lazy, read-only registration inputs for one decoded screening frame."""

    def __init__(self, image: np.ndarray):
        self.image = weakref.ref(image)
        self.lock = threading.Lock()
        self.gray = None
        self.quick = None
        self.sift = None

    def quick_inputs(self):
        with self.lock:
            if self.quick is None:
                image = self.image()
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                scale = min(1.0, 480.0 / max(gray.shape))
                size = (max(32, round(gray.shape[1] * scale)),
                        max(32, round(gray.shape[0] * scale)))
                quick = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
                quick -= cv2.GaussianBlur(quick, (0, 0), 3.0)
                self.gray, self.quick = gray, (quick, scale)
            return self.quick

    def sift_inputs(self):
        with self.lock:
            if self.sift is None:
                if self.gray is None:
                    self.gray = cv2.cvtColor(self.image(), cv2.COLOR_RGB2GRAY)
                high_pass = cv2.subtract(self.gray, cv2.GaussianBlur(self.gray, (0, 0), 5.0))
                detector = cv2.SIFT_create(nfeatures=1800, contrastThreshold=0.015, edgeThreshold=8)
                self.sift = detector.detectAndCompute(high_pass, None)
            return self.sift


class _RegistrationFeatureCache:
    """Bounded across overlapping windows; weak identity prevents stale ID reuse."""

    def __init__(self, limit: int = 16):
        self.limit = limit
        self.lock = threading.Lock()
        self.entries = OrderedDict()

    def get(self, image: np.ndarray) -> _RegistrationFeatures:
        # Callers outside the screening pipeline may edit their input in
        # place. Only the pipeline's read-only decoded views are safe to reuse
        # across separate temporal_reference calls.
        if image.flags.writeable:
            return _RegistrationFeatures(image)
        key = id(image)
        with self.lock:
            entry = self.entries.get(key)
            if entry is not None and entry.image() is image:
                self.entries.move_to_end(key)
                return entry
            entry = _RegistrationFeatures(image)
            self.entries[key] = entry
            self.entries.move_to_end(key)
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)
            return entry


_registration_feature_cache = _RegistrationFeatureCache()


def estimate_neighbor_transform(
    neighbor: np.ndarray, current: np.ndarray,
    _features: tuple[_RegistrationFeatures, _RegistrationFeatures] | None = None,
) -> tuple[np.ndarray, float]:
    """Estimate a conservative temporary neighbor-to-current similarity transform."""
    if neighbor.shape != current.shape:
        raise ValueError("相邻照片尺寸不一致")
    if _features is None:
        _features = (_RegistrationFeatures(neighbor), _RegistrationFeatures(current))
    first_features, second_features = _features
    identity = np.asarray([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], np.float32)

    # A small phase-correlation pass is much cheaper than SIFT. Tripod
    # sequences normally have strong correlation and sub-pixel movement, so
    # avoid extracting thousands of features when registration would later be
    # discarded anyway. Low-confidence or moving frames still use full SIFT.
    quick_first, quick_scale = first_features.quick_inputs()
    quick_second, _ = second_features.quick_inputs()
    quick_shift, quick_response = cv2.phaseCorrelate(quick_first, quick_second)
    quick_displacement = float(np.hypot(*quick_shift) / max(quick_scale, 1e-6))
    if quick_response >= 0.55 and quick_displacement < 0.8:
        return identity, quick_displacement

    # High-pass images emphasize stars and suppress broad exposure/cloud changes.
    kp1, des1 = first_features.sift_inputs()
    kp2, des2 = second_features.sift_inputs()
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return identity, 0.0
    matches = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [first_match for first_match, second_match in matches if first_match.distance < 0.72 * second_match.distance]
    if len(good) < 8:
        return identity, 0.0
    source = np.asarray([kp1[item.queryIdx].pt for item in good], np.float32)
    target = np.asarray([kp2[item.trainIdx].pt for item in good], np.float32)
    matrix, inliers = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.5,
        maxIters=5000, confidence=0.995, refineIters=20,
    )
    if matrix is None or inliers is None or int(inliers.sum()) < 7:
        return identity, 0.0
    a, b = float(matrix[0, 0]), float(matrix[0, 1])
    scale = float(np.hypot(a, b))
    angle = float(np.degrees(np.arctan2(b, a)))
    height, width = current.shape[:2]
    shift = float(np.hypot(matrix[0, 2], matrix[1, 2]))
    if not 0.975 <= scale <= 1.025 or abs(angle) > 2.5 or shift > max(width, height) * 0.08:
        return identity, 0.0
    projected = cv2.transform(source[:, None, :], matrix)[:, 0, :]
    displacement = float(np.median(np.linalg.norm(projected - source, axis=1)))
    if displacement < 1.2:
        return identity, displacement
    return matrix.astype(np.float32), displacement


def temporal_reference(current: np.ndarray, neighbors: list[np.ndarray]) -> tuple[np.ndarray, float]:
    """Create a meteor-free reference from registered neighboring photographs."""
    if not neighbors:
        raise ValueError("至少需要一张相邻照片")
    height, width = current.shape[:2]
    registered = []
    displacements = []
    current_features = _registration_feature_cache.get(current)
    for neighbor in neighbors:
        if neighbor.shape != current.shape:
            continue
        matrix, displacement = estimate_neighbor_transform(
            neighbor, current, (_registration_feature_cache.get(neighbor), current_features),
        )
        # Most fixed-tripod pairs resolve to the exact identity. Avoid a full
        # resampling pass in that case; the source pixels are already aligned.
        if (matrix[0, 0] == 1 and matrix[0, 1] == 0 and matrix[0, 2] == 0
                and matrix[1, 0] == 0 and matrix[1, 1] == 1 and matrix[1, 2] == 0):
            aligned = neighbor
        else:
            aligned = cv2.warpAffine(
                neighbor, matrix, (width, height), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT101,
            )
        registered.append(aligned)
        displacements.append(displacement)
    if not registered:
        raise ValueError("没有尺寸一致的相邻照片")
    if not all(image.dtype == np.uint8 for image in registered):
        stack = np.stack(registered, axis=0)
        reference = np.median(stack, axis=0)
        return np.clip(reference, 0, 255).astype(np.uint8), float(np.median(displacements))
    if len(registered) > 6:
        stack = np.stack(registered, axis=0)
        middle = len(registered) // 2
        ordered = np.partition(stack, (middle - 1, middle) if len(registered) % 2 == 0 else middle, axis=0)
        if len(registered) % 2:
            reference = ordered[middle]
        else:
            reference = ((ordered[middle - 1].astype(np.uint16) + ordered[middle].astype(np.uint16)) // 2).astype(np.uint8)
        return reference, float(np.median(displacements))
    # At most six neighbors: a small exact per-pixel sorting network avoids
    # partitioning a large, strided [frame, y, x, channel] stack. OpenCV's
    # min/max operations work on all RGB channels independently.
    ordered = list(registered)
    for end in range(1, len(ordered)):
        for index in range(end, 0, -1):
            low = cv2.min(ordered[index - 1], ordered[index])
            high = cv2.max(ordered[index - 1], ordered[index])
            ordered[index - 1], ordered[index] = low, high
    middle = len(ordered) // 2
    if len(registered) % 2:
        reference = ordered[middle].copy() if len(ordered) == 1 else ordered[middle]
    else:
        reference = ((ordered[middle - 1].astype(np.uint16) + ordered[middle].astype(np.uint16)) // 2).astype(np.uint8)
    return reference, float(np.median(displacements))


def _refine_foreground_sky_mask(
    current: np.ndarray, reference: np.ndarray, mask: np.ndarray,
) -> np.ndarray:
    """Refine a coarse horizon and exclude current foreground-connected lights.

    Shared current/reference silhouette evidence sharpens the coarse cells;
    current-only clouds cannot create a new horizon. A current light-painting
    path connected into excluded terrain is foreground even above that horizon.
    """
    if not np.any(mask):
        return mask
    height, width = mask.shape
    scale = max(1.0, max(mask.shape)/1400.0)
    gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
    reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    has_sky = np.any(mask > 0, axis=0)
    boundary = np.where(has_sky, height-np.argmax((mask > 0)[::-1], axis=0), 0).astype(float)
    smooth = cv2.GaussianBlur(gray, (0, 0), 3*scale)
    reference_smooth = cv2.GaussianBlur(reference_gray, (0, 0), 3*scale)
    span = max(1, round(6*scale))
    drop = np.zeros_like(gray)
    reference_drop = np.zeros_like(gray)
    drop[span:-span] = smooth[:-2*span]-smooth[2*span:]
    reference_drop[span:-span] = reference_smooth[:-2*span]-reference_smooth[2*span:]
    strength = np.minimum(
        drop/np.maximum(4.0, smooth*.12),
        reference_drop/np.maximum(4.0, reference_smooth*.12),
    )
    ys = np.arange(height)[:, None]
    eligible = ((ys >= boundary[None, :]-height/18.0)
                & (ys <= boundary[None, :]+3*scale) & (strength >= 1.0))
    scores = np.where(eligible, strength, 0)
    found = np.max(scores, axis=0) > 0
    measured = np.argmax(scores, axis=0)-span
    refined = np.where(found, np.minimum(boundary, measured), boundary).astype(np.float32)
    refined = cv2.medianBlur(refined[None, :], 5)[0]
    result = mask.copy()
    result[ys >= refined[None, :]] = 0

    highpass = gray-cv2.GaussianBlur(gray, (0, 0), 2.2*scale)
    values = highpass[result > 0]
    if not values.size:
        return result
    median = float(np.median(values))
    mad = float(np.median(np.abs(values-median)))
    threshold = max(8.0, median+4*1.4826*max(.7, mad))
    lights = ((highpass > threshold)
              & (gray > cv2.GaussianBlur(gray, (0, 0), 8*scale)+threshold)).astype(np.uint8)
    close_size = 2*max(1, round(scale))+1
    lights = cv2.morphologyEx(lights, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(lights)
    touching = np.unique(labels[(result == 0) & (lights > 0)])
    sky_labels = np.unique(labels[(result > 0) & (lights > 0)])
    anchored = np.intersect1d(touching, sky_labels)
    anchored = anchored[(anchored > 0) & (stats[anchored, cv2.CC_STAT_AREA] >= 16*scale*scale)]
    # Merely touching an uncertain coarse boundary is insufficient. Require
    # multiple luminous pixels at least half a coarse cell inside foreground.
    ground = ys >= refined[None, :]
    foreground_distance = cv2.distanceTransform(ground.astype(np.uint8), cv2.DIST_L2, 5)
    deep = (lights > 0) & ground & (foreground_distance >= max(6*scale, height/36.0))
    deep_counts = np.bincount(labels[deep], minlength=count)
    # At high star density the small closing kernel can link thousands of sky
    # points into one network that barely brushes the excluded ground. That is
    # not a foreground light path; cutting every occupied column would erase
    # nearly the whole sky. Require meaningful support deep in foreground.
    anchored = anchored[
        (deep_counts[anchored] >= 8*scale*scale)
        & (deep_counts[anchored] >= .06 * stats[anchored, cv2.CC_STAT_AREA])
    ]
    selected = np.zeros(count, np.uint8)
    selected[anchored] = 255
    rejected = selected[labels]
    pad_size = 2*max(1, round(2*scale))+1
    rejected = cv2.dilate(rejected, np.ones((pad_size, pad_size), np.uint8))
    occupied_columns = np.any(rejected > 0, axis=0)
    object_top = np.argmax(rejected > 0, axis=0)
    result[(ys >= object_top[None, :]) & occupied_columns[None, :]] = 0
    return result


def estimate_star_sky_mask(current: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Estimate the star-bearing sky above a possibly uneven foreground."""
    if current.shape[:2] != reference.shape[:2]:
        raise ValueError("当前照片与相邻参考图尺寸不一致")
    from pretrained_detection import sky_mask
    pretrained = sky_mask(current)
    if pretrained is not None:
        return pretrained
    gray_reference = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
    # The temporal reference excludes the current frame and is therefore
    # already meteor-free. Deriving the horizon from it also averages moving
    # cloud detail. Taking min(current, reference) made detailed RAW clouds in
    # DSC06006 look like bottom-connected terrain (22% sky), while the same
    # neighbor median alone gives a stable geometric sky around 87%.
    gray = gray_reference
    height, width = gray.shape

    # In projected frames the upper image rows may be entirely black padding.
    # Look for compact stars in the upper portion of actual image content,
    # per column, so that padding cannot make a star field look starless.
    def upper_content_band(image: np.ndarray) -> np.ndarray:
        valid = np.max(image, axis=2) > 1
        present = np.any(valid, axis=0)
        first = np.argmax(valid, axis=0)
        ys = np.arange(height)[:, None]
        return (valid & present[None, :]
                & (ys >= first[None, :] + 5)
                & (ys < first[None, :] + np.maximum(30, ((height - first) * .35).astype(np.int32))[None, :]))

    def has_compact_stars(image: np.ndarray, image_gray: np.ndarray) -> bool:
        band = upper_content_band(image)
        blurred = cv2.GaussianBlur(image_gray, (0, 0), 2.2)
        peaks = image_gray - blurred
        maxima = image_gray >= cv2.dilate(image_gray, np.ones((5, 5), np.uint8))
        count = int(np.count_nonzero(band & maxima & (peaks > 15)))
        return count >= max(8, int(np.count_nonzero(band) * .00008))

    # Daylight/twilight frames have no usable star-density evidence. A strongly
    # blue upper sky provides independent geometry; textured green/brown terrain
    # must not become sky merely because its highlights resemble star seeds.
    rgb = reference.astype(np.float32)
    blue_excess = (rgb[..., 2] - np.maximum(rgb[..., 0], rgb[..., 1])) / np.maximum(20.0, np.mean(rgb, axis=2))
    upper = blue_excess[:max(1, height // 4)]
    top_gray = gray[:max(1, height // 4)]
    has_stars = has_compact_stars(reference, gray_reference)
    current_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
    current_top = current_gray[:max(1, height//4)]
    current_has_stars = has_compact_stars(current, current_gray)
    current_rgb = current[:max(1, height//4)].astype(np.float32)
    current_blue = ((current_rgb[..., 2]-np.maximum(current_rgb[..., 0], current_rgb[..., 1]))
                    / np.maximum(20.0, np.mean(current_rgb, axis=2)))
    if not has_stars and not current_has_stars:
        # A differently exposed/unregistered neighbor must not override clear
        # daylight in the actual photograph. Gray/white dawn is not always blue.
        blue_day = float(np.median(current_blue)) > .10 and float(np.median(current_top)) > 80
        bright_neutral_day = (float(np.median(current_top)) > 160
                              and float(np.percentile(current_top, 10)) > 100
                              and float(np.median(top_gray)) > 100)
        if blue_day or bright_neutral_day:
            return np.zeros((height, width), np.uint8)
    if not has_stars and float(np.median(upper)) > 0.10 and float(np.median(top_gray)) > 45:
        # Bright smooth daytime sky has no star-bearing region to analyze.
        if float(np.median(top_gray)) > 80:
            return np.zeros((height, width), np.uint8)
        smooth_blue = cv2.GaussianBlur(blue_excess, (0, 0), max(2.0, width / 350.0))
        possible_sky = (smooth_blue > max(0.035, float(np.median(upper)) * 0.15)).astype(np.uint8)
        count, labels = cv2.connectedComponents(possible_sky)
        top_labels = np.unique(labels[:max(1, height // 30)])
        top_labels = top_labels[top_labels > 0]
        if top_labels.size:
            mask = np.isin(labels, top_labels).astype(np.uint8) * 255
            return _refine_foreground_sky_mask(current, reference, cv2.erode(mask, np.ones((7, 7), np.uint8)))

    background = cv2.GaussianBlur(gray, (0, 0), 2.2)
    peaks = gray - background
    median = float(np.median(peaks))
    mad = float(np.median(np.abs(peaks - median)))
    threshold = max(median + 3.2 * max(0.7, mad), float(np.percentile(peaks, 96.5)))
    local_maximum = gray >= cv2.dilate(gray, np.ones((5, 5), np.uint8))
    star_seeds = local_maximum & (peaks >= threshold)

    rows, columns = 18, 28
    y_edges = np.linspace(0, height, rows + 1, dtype=np.int32)
    x_edges = np.linspace(0, width, columns + 1, dtype=np.int32)
    ys, xs = np.nonzero(star_seeds)
    cell_y = np.clip(np.searchsorted(y_edges, ys, side="right") - 1, 0, rows - 1)
    cell_x = np.clip(np.searchsorted(x_edges, xs, side="right") - 1, 0, columns - 1)
    star_density = np.zeros((rows, columns), np.float32)
    np.add.at(star_density, (cell_y, cell_x), 1.0)
    star_density = cv2.GaussianBlur(star_density, (3, 3), 0.65)

    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    gradient_x = cv2.Sobel(gray_u8, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(gray_u8, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gradient_x, gradient_y)
    edges = cv2.Canny(gray_u8, 28, 75).astype(np.float32) / 255.0

    def cell_means(values: np.ndarray) -> np.ndarray:
        result = np.zeros((rows, columns), np.float32)
        for row in range(rows):
            for column in range(columns):
                block = values[y_edges[row]:y_edges[row + 1], x_edges[column]:x_edges[column + 1]]
                result[row, column] = float(np.mean(block)) if block.size else 0.0
        return result

    edge_density = cell_means(edges)
    texture = cell_means(gradient)
    luminance = cell_means(gray)

    # PTGui projections can have a curved black area above the actual sky.
    # Treating that padding as the first sky cells makes its hard lower edge
    # look like a horizon and excludes the star field beneath it. Locate the
    # first real image content in each coarse column before scoring a horizon.
    content = np.max(reference, axis=2) > 1
    content = cv2.morphologyEx(content.astype(np.uint8), cv2.MORPH_CLOSE,
                               np.ones((5, 5), np.uint8)) > 0
    content_columns = np.any(content, axis=0)
    first_content = np.argmax(content, axis=0)
    sky_start_rows = np.zeros(columns, dtype=np.int32)
    for column in range(columns):
        lo, hi = x_edges[column], x_edges[column + 1]
        present = first_content[lo:hi][content_columns[lo:hi]]
        if present.size:
            first_y = float(np.median(present))
            # Skip the mixed cell along the projection edge itself.
            sky_start_rows[column] = max(0, int(np.searchsorted(y_edges, first_y, side="right")))

    def robust_unit(values: np.ndarray) -> np.ndarray:
        low, high = (float(value) for value in np.percentile(values, (15.0, 90.0)))
        return np.clip((values - low) / max(1e-5, high - low), 0.0, 1.0)

    # Illuminated grass and foliage also contain compact local maxima. Without
    # independent star evidence above the landscape, normalizing those bottom
    # peaks would make the brightest vegetation the strongest "sky" cells.
    # Keep the geometric sky search active, but do not invent stellar evidence.
    star_score = robust_unit(star_density) if has_stars else np.zeros_like(star_density)
    edge_score = robust_unit(edge_density)
    texture_score = robust_unit(texture)
    luminance_score = robust_unit(luminance)
    vertical_prior = np.linspace(0.20, -0.08, rows, dtype=np.float32)[:, None]
    sky_score = 1.45 * star_score - 0.90 * edge_score - 0.35 * texture_score + vertical_prior

    # Choose one smooth but non-flat horizon across the frame. This follows
    # mountains and roofs instead of assuming that the bottom N% is ground.
    data_cost = np.zeros((columns, rows + 1), np.float32)
    for column in range(columns):
        values = sky_score[:, column]
        sky_start = int(sky_start_rows[column])
        for boundary in range(max(2, sky_start + 2), rows + 1):
            sky_cost = -float(np.mean(values[sky_start:boundary]))
            ground_cost = float(np.mean(values[boundary:])) if boundary < rows else 0.10
            boundary_row = min(boundary, rows - 1)
            boundary_edge = float(max(
                edge_score[max(0, boundary_row - 1), column],
                edge_score[boundary_row, column],
            ))
            # A real foreground silhouette normally creates an abrupt cell-to-
            # cell luminance transition even when the ground is brighter than
            # the sky. Cloud texture alone has many edges but much smaller
            # coherent vertical jumps. This prevents a cloud top from becoming
            # the horizon in detailed RAW demosaics such as DSC06006.
            luminance_jump = abs(float(
                luminance_score[boundary_row, column]
                - luminance_score[max(0, boundary_row - 1), column]
            ))
            if not has_stars:
                # A cloudy sky falls to a dark mountain silhouette. The later
                # rise from dark ground into torch-lit plants is not a skyline.
                luminance_jump = max(0.0, float(
                    luminance_score[max(0, boundary_row - 1), column]
                    - luminance_score[boundary_row, column]
                ))
            data_cost[column, boundary] = (
                sky_cost + ground_cost
                - 0.42 * boundary_edge
                - 1.10 * luminance_jump
            )
        data_cost[column, :max(2, sky_start + 2)] = 50.0

    path_cost = np.full_like(data_cost, np.inf)
    previous = np.zeros_like(data_cost, dtype=np.int16)
    path_cost[0] = data_cost[0]
    heights = np.arange(rows + 1, dtype=np.float32)
    horizon_continuity = 0.055 if has_stars else 0.20
    for column in range(1, columns):
        for boundary in range(2, rows + 1):
            transitions = path_cost[column - 1] + horizon_continuity * np.abs(heights - boundary)
            best = int(np.argmin(transitions))
            path_cost[column, boundary] = data_cost[column, boundary] + transitions[best]
            previous[column, boundary] = best
    horizon = np.zeros(columns, dtype=np.int16)
    horizon[-1] = int(np.argmin(path_cost[-1]))
    for column in range(columns - 1, 0, -1):
        horizon[column - 1] = previous[column, horizon[column]]

    coarse_x = (x_edges[:-1] + x_edges[1:] - 1) * 0.5
    pixel_horizon = np.interp(np.arange(width), coarse_x, y_edges[np.clip(horizon, 0, rows)])
    # Keep the uncertain boundary cell out of the detection region. A meteor
    # crossing the horizon is ambiguous; admitting lamps, grass and buildings
    # creates far more false positives than this conservative half-cell inset.
    pixel_horizon -= max(3.0, height / rows * 0.65)
    mask = np.zeros((height, width), np.uint8)
    for x, bottom in enumerate(pixel_horizon):
        mask[:int(np.clip(round(bottom), 1, height)), x] = 255
    return _refine_foreground_sky_mask(current, reference, mask)


def _normal_samples(
    gray: np.ndarray, points: np.ndarray, normal: np.ndarray, offsets: np.ndarray,
) -> np.ndarray:
    xy = points[:, None, :] + offsets[None, :, None] * normal[None, None, :]
    return cv2.remap(gray, xy[..., 0].astype(np.float32), xy[..., 1].astype(np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT101)


def screening_ridge_shape(
    gray: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> dict[str, float | bool]:
    """Check the source's narrow luminous core, independently of AI confidence.

    A broad cloud ridge can be brighter than both sides, and a landscape step
    can have a large positive temporal residual. Neither proves a narrow trail.
    Subsegments with a real core protect the whole candidate including weak tails.
    """
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b - a)))
    normal = np.array([-(b-a)[1], (b-a)[0]]) / length
    scale = max(1.0, max(gray.shape) / 1400.0)
    offsets = np.arange(-16, 17, dtype=np.float32) * scale
    points = a + np.linspace(.1, .9, int(np.clip(length, 32, 256)))[:, None] * (b-a)
    cross = _normal_samples(gray, points, normal, offsets)

    def measure(values: np.ndarray) -> tuple[float, float, float, int]:
        inner = np.max(values[:, 13:20], axis=1)
        left = np.mean(values[:, :9], axis=1)
        right = np.mean(values[:, 24:], axis=1)
        near_left = np.mean(values[:, 10:13], axis=1)
        near_right = np.mean(values[:, 20:23], axis=1)
        broad = float(np.median(inner - np.maximum(left, right)))
        fine = float(np.median(inner - np.maximum(near_left, near_right)))
        step = float(np.median(np.abs(left-right)))
        local = values[:, 4:29]
        baseline = left[:, None] + np.linspace(0, 1, 25)[None, :] * (right-left)[:, None]
        profile = np.median(local-baseline, axis=0)
        peak = int(9 + np.argmax(profile[9:16]))
        half = max(0.0, float(profile[peak]) * .5)
        lo = hi = peak
        while lo > 0 and profile[lo-1] > half: lo -= 1
        while hi < 24 and profile[hi+1] > half: hi += 1
        return broad, fine, step, hi-lo+1

    broad, fine, step, width = measure(cross)
    blocks = np.array_split(cross, 5)
    narrow_blocks = 0
    for block in blocks:
        block_broad, block_fine, _step, block_width = measure(block)
        if block_width <= 6 and block_broad > 0 and block_fine > 0 and block_fine >= block_broad * .55:
            narrow_blocks += 1
    has_core = narrow_blocks >= 2
    diffuse = width >= 8 and fine < max(0.0, broad) * .55
    # A source boundary is monotone across the track, unlike a luminous ridge.
    # This also rejects dark rock edges with positive registration residuals.
    one_sided = step > max(4.0, max(0.0, fine) * 6.0) and broad <= max(0.0, step) * .08
    unsupported = fine <= 0 and broad <= 0
    return {"reject": one_sided or unsupported or (not has_core and diffuse), "has_core": has_core,
            "broad": broad, "fine": fine, "step": step, "width": float(width),
            "background": float(np.median(np.mean(cross[:, :9], axis=1)*.5
                                           + np.mean(cross[:, 24:], axis=1)*.5))}


def _extend_source_ridge(
    gray: np.ndarray, sky: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> tuple[tuple[int, int], tuple[int, int]]:
    """Follow only a bounded, coherent source ridge; isolated stars cannot extend it."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b-a)))
    direction = (b-a) / length
    normal = np.array([-direction[1], direction[0]])
    extension = min(240, max(48, round(length * 4)))
    ts = np.arange(-extension, length+extension+1, dtype=np.float32)
    offsets = np.arange(-20, 21, dtype=np.float32)
    cross = _normal_samples(gray, a + ts[:, None] * direction, normal, offsets)
    fine = np.zeros_like(cross)
    for k in range(6, 35):
        fine[:, k] = cross[:, k] - .25 * (cross[:, k-6] + cross[:, k-4] + cross[:, k+4] + cross[:, k+6])
    smooth = np.stack([np.median(fine[max(0, i-5):i+6], axis=0) for i in range(len(ts))])
    core_columns = np.arange(14, 27)
    best = core_columns[np.argmax(smooth[:, core_columns], axis=1)]
    peak = smooth[np.arange(len(ts)), best]
    controls = smooth[:, [7, 10, 30, 33]]
    median = float(np.median(controls))
    noise = max(.05, float(1.4826 * np.median(np.abs(controls-median))))
    core = (ts >= 0) & (ts <= length)
    core_signal = float(np.percentile(peak[core], 25))
    fit_window = min(120.0, length * 2.5)
    strong = ((peak > max(median+3*noise, core_signal*.30))
              & (ts > -fit_window) & (ts < length+fit_window))
    if np.count_nonzero(strong) < 12:
        return start, end
    support = a + ts[strong, None] * direction + offsets[best[strong], None] * normal
    fit = cv2.fitLine(support.astype(np.float32), cv2.DIST_HUBER, 0, .01, .01).ravel()
    fitted_direction = fit[:2].astype(float)
    fitted_direction *= np.sign(float(fitted_direction @ direction))
    if float(fitted_direction @ direction) < np.cos(np.deg2rad(4)):
        return start, end
    center = fit[2:].astype(float)
    fitted_normal = np.array([-fitted_direction[1], fitted_direction[0]])
    projected = np.array([(a-center) @ fitted_direction, (b-center) @ fitted_direction])
    along = np.arange(np.floor(projected.min())-extension,
                      np.ceil(projected.max())+extension+1, dtype=np.float32)
    points = center + along[:, None] * fitted_direction
    cross = _normal_samples(gray, points, fitted_normal, offsets)
    signal = cross[:, 20] - .25 * (cross[:, 14]+cross[:, 16]+cross[:, 24]+cross[:, 26])
    signal = np.asarray([np.median(signal[max(0, i-5):i+6]) for i in range(len(along))])
    threshold = max(noise*.65, core_signal*.10)
    x, y = np.rint(points).astype(int).T
    inside = (x >= 0) & (x < gray.shape[1]) & (y >= 0) & (y < gray.shape[0])
    in_sky = np.zeros(len(along), bool)
    in_sky[inside] = sky[y[inside], x[inside]] > 0
    active = (signal > threshold) & in_sky
    seed_indices = np.flatnonzero((along >= projected.min()) & (along <= projected.max()))
    if not seed_indices.size:
        return start, end
    lo, hi = int(seed_indices[0]), int(seed_indices[-1])
    for sign, initial in ((-1, lo), (1, hi)):
        last_supported, gap = initial, 0
        for index in range(initial+sign, -1 if sign < 0 else len(along), sign):
            if not in_sky[index]: break
            if active[index]:
                last_supported, gap = index, 0
            else:
                gap += 1
                if gap >= 8: break
        if sign < 0: lo = last_supported
        else: hi = last_supported
    return tuple(int(v) for v in np.rint(points[lo])), tuple(int(v) for v in np.rint(points[hi]))


def source_ridge_is_persistent(
    gray: np.ndarray, start: tuple[int, int], end: tuple[int, int],
    raw_neighbors: list[np.ndarray],
) -> bool:
    """Require two unregistered neighbors supporting the same local narrow ridge.

    Star registration can move stationary landscape lights out of the reference.
    Sample only this bounded track's normal profiles in the existing RGB cache;
    a two-pixel tolerance allows slight drift/flicker without searching a sky path.
    One neighboring exposure alone cannot establish persistent structure.
    """
    if len(raw_neighbors) < 2:
        return False
    a, b = np.asarray(start, float), np.asarray(end, float)
    length = max(1.0, float(np.linalg.norm(b-a)))
    direction = (b-a)/length
    normal = np.array([-direction[1], direction[0]])
    scale = max(1.0, max(gray.shape)/1400.0)
    points = a + np.linspace(.1, .9, int(np.clip(length, 32, 256)))[:, None]*(b-a)
    offsets = np.arange(-26, 27, dtype=np.float32)*scale
    current = _normal_samples(gray, points, normal, offsets)
    rows = np.arange(len(points))
    peaks = 23 + np.argmax(current[:, 23:30], axis=1)
    blocks = np.array_split(rows, 5)

    def contrast(cross: np.ndarray, peak: np.ndarray) -> np.ndarray:
        # Move the side bands with the selected peak. A shifted nucleus must
        # not fall into, and subtract itself through, a fixed background band.
        left = np.mean(cross[rows[:, None], peak[:, None]+np.array([-6, -5, -4])], axis=1)
        right = np.mean(cross[rows[:, None], peak[:, None]+np.array([4, 5, 6])], axis=1)
        return cross[rows, peak]-np.maximum(left, right)

    def significant_ridge(cross: np.ndarray) -> bool:
        search = peaks[:, None]+np.arange(-2, 3)[None, :]
        peak = search[rows, np.argmax(cross[rows[:, None], search], axis=1)]
        fine = contrast(cross, peak)
        controls = []
        for shift in (-16, -10, 10, 16):
            columns = 26+shift+np.arange(-2, 3)
            control_peak = columns[np.argmax(cross[:, columns], axis=1)]
            controls.append(contrast(cross, control_peak))
        controls = np.stack(controls)
        # Whole-profile variation includes terrain texture and changes in lamp
        # brightness. Estimate high-frequency noise independently in this frame
        # via second differences; sqrt(6) is their independent-noise scale.
        # Short proposals use oversampled geometry profiles. Noise observations
        # must be at least 1.5 analysis pixels apart, rather than treating nearby
        # interpolated samples as independent measurements.
        sample_step = .8*length/(len(points)-1)
        noise_stride = max(1, int(np.ceil(1.5*scale/sample_step)))
        high_frequency = np.diff(controls[:, ::noise_stride], n=2, axis=1)
        center = float(np.median(high_frequency))
        noise = float(1.4826*np.median(np.abs(high_frequency-center))/np.sqrt(6))
        # Retain the controls' positive peak-search bias. The half-level floor
        # accounts for quantization/interpolation of these 8-bit analysis frames.
        threshold = max(0.0, float(np.median(controls)))+3*max(.5, noise)
        present = fine > threshold
        return (float(np.mean(present)) >= .5
                and sum(float(np.mean(present[block])) >= .5 for block in blocks) >= 3)

    if not significant_ridge(current):
        return False
    matches = 0
    for neighbor in raw_neighbors[:6]:
        if neighbor.shape[:2] != gray.shape:
            continue
        supported = False
        for along in (-2.0, 0.0, 2.0):
            # Convert this tiny sampled RGB profile, never the full neighbor.
            sampled = _normal_samples(neighbor, points+along*scale*direction, normal, offsets)
            cross = cv2.cvtColor(sampled, cv2.COLOR_RGB2GRAY).astype(np.float32)
            if significant_ridge(cross):
                supported = True
                break
        if supported:
            matches += 1
            if matches >= 2:
                return True
    return False


def screening_sky_support_valid(
    sky_distance: np.ndarray, start: tuple[int, int], end: tuple[int, int],
) -> bool:
    """The narrow-core support band must remain in the estimated sky.

    A centreline alone can lie just inside a coarse horizon while its core and
    near-background samples mix foreground. Distance is from excluded sky pixels,
    not the image border, so frame-edge sky trails remain eligible.
    """
    length = float(np.linalg.norm(np.asarray(end, float)-start))
    points = np.rint(np.linspace(start, end, int(np.clip(length, 30, 256)))).astype(int)
    x = points[:, 0].clip(0, sky_distance.shape[1]-1)
    y = points[:, 1].clip(0, sky_distance.shape[0]-1)
    margin = 6*max(1.0, max(sky_distance.shape)/1400.0)
    inside = sky_distance[y, x] >= margin
    middle = inside[len(inside)//4:3*len(inside)//4]
    return float(np.mean(inside)) >= .90 and float(np.mean(middle)) >= .95


def _screening_content_distance_map(gray: np.ndarray) -> np.ndarray:
    """Exact grayscale equivalent of the shared RGB padding distance map."""
    valid_content = (gray > 1.0).astype(np.uint8)
    valid_content = cv2.morphologyEx(
        valid_content, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8),
    )
    return cv2.distanceTransform(valid_content, cv2.DIST_L2, 5)


def source_ridge_proposals(
    gray: np.ndarray, reference_gray: np.ndarray, sky: np.ndarray,
    raw_neighbors: list[np.ndarray] | None = None,
    sky_distance: np.ndarray | None = None,
) -> list[tuple[tuple[int, int], tuple[int, int], int]]:
    """One low-contrast source pass supplements residuals hidden by background mismatch."""
    from meteor_composer_core import (
        merge_collinear_candidates, normalize_lsd_lines, _LSD_DETECT_LIMIT,
        line_inside_valid_content,
    )
    values = gray[sky > 0]
    if values.size < 100:
        return []
    narrow = np.maximum(gray-cv2.GaussianBlur(gray, (0, 0), 2.2), 0)
    low, high = np.percentile(narrow[sky > 0], (80, 98))
    enhanced = np.clip((narrow-low)*255/max(1.0, high-low), 0, 255).astype(np.uint8)
    enhanced[sky == 0] = 0
    with _LSD_DETECT_LIMIT:
        lines = normalize_lsd_lines(cv2.createLineSegmentDetector(cv2.LSD_REFINE_ADV).detect(enhanced)[0])
    fragments = []
    minimum = max(12.0, max(gray.shape)*.010)
    # Bound physical profiling before any expensive per-line work, even on a
    # noisy/star-rich image. The one source pass supplements the primary pass.
    lengths = np.hypot(lines[:, 2]-lines[:, 0], lines[:, 3]-lines[:, 1]) if len(lines) else np.empty(0)
    selected = np.flatnonzero(lengths >= minimum)
    selected = sorted(selected, key=lambda i: float(lengths[i]), reverse=True)[:80]
    # The shared RGB helper reduces its input with max(axis=2). Here all three
    # repeated channels were the same grayscale plane, so construct the exact
    # binary signal directly. Avoid three full-frame float32 copies and a
    # fourth full-frame reduction for every analyzed photo.
    distance = _screening_content_distance_map(gray)
    if sky_distance is None:
        sky_distance = cv2.distanceTransform(sky, cv2.DIST_L2, 5)

    def allowed(a: tuple[int, int], b: tuple[int, int]) -> bool:
        if not line_inside_valid_content(distance, a, b):
            return False
        if not screening_sky_support_valid(sky_distance, a, b):
            return False
        points = np.rint(np.linspace(a, b, max(30, round(np.linalg.norm(np.asarray(b)-a))))).astype(int)
        points[:, 0] = points[:, 0].clip(0, sky.shape[1]-1)
        points[:, 1] = points[:, 1].clip(0, sky.shape[0]-1)
        inside = sky[points[:, 1], points[:, 0]] > 0
        middle = inside[len(inside)//4:3*len(inside)//4]
        return float(np.mean(inside)) >= .90 and float(np.mean(middle)) >= .95

    for i in selected:
        x, y, ex, ey = lines[i]
        length = float(np.hypot(ex-x, ey-y))
        if length < minimum:
            continue
        start, end = (round(float(x)), round(float(y))), (round(float(ex)), round(float(ey)))
        if not allowed(start, end):
            continue
        shape = screening_ridge_shape(gray, start, end)
        if shape['reject'] or not shape['has_core']:
            continue
        ref_shape = screening_ridge_shape(reference_gray, start, end)
        exposure_gain = float(np.clip(float(shape['background'])
                                       / max(1.0, float(ref_shape['background'])), .25, 4.0))
        # Registered persistent ridges/star trails do not become new meteors.
        if float(shape['fine']) <= 0 or float(ref_shape['fine'])*exposure_gain >= float(shape['fine'])*.75:
            continue
        score = float(shape['fine']) * length**2.2
        fragments.append((score, length, float(np.arctan2(ey-y, ex-x)),
                          ((x+ex)*.5, (y+ey)*.5), start, end))
    merged = merge_collinear_candidates(sorted(fragments, reverse=True, key=lambda c: c[0])[:40])
    extended = []
    for _score, _length, _angle, _center, start, end in merged[:12]:
        start, end = _extend_source_ridge(gray, sky, start, end)
        if not allowed(start, end):
            continue
        shape = screening_ridge_shape(gray, start, end)
        if shape['reject'] or not shape['has_core']:
            continue
        ref_shape = screening_ridge_shape(reference_gray, start, end)
        exposure_gain = float(np.clip(float(shape['background'])
                                       / max(1.0, float(ref_shape['background'])), .25, 4.0))
        if float(ref_shape['fine'])*exposure_gain >= float(shape['fine'])*.75:
            continue
        if raw_neighbors and source_ridge_is_persistent(gray, start, end, raw_neighbors):
            continue
        score = float(shape['fine']) * float(np.linalg.norm(np.asarray(end)-start))**2.2
        extended.append((start, end, score))
    strongest = max((item[2] for item in extended), default=0)
    return [(a, b, int(np.clip(round(100*(score/strongest)**.35), 1, 100)))
            for a, b, score in extended] if strongest > 0 else []


def merge_screening_proposals(
    primary: list[tuple], supplement: list[tuple], core_evidence: dict | None = None,
) -> list[tuple]:
    """Keep one physical trail and preserve a verified supplement's weak tail."""
    trails = list(primary)
    for a, b, rank in supplement:
        direction = np.asarray(b, float)-a
        length = max(1.0, float(np.linalg.norm(direction)))
        direction /= length
        normal = np.array([-direction[1], direction[0]])
        center = (np.asarray(a)+b)*.5
        matched = False
        for index, (first, last, existing_rank) in enumerate(trails):
            other = np.asarray(last, float)-first
            other_length = max(1.0, float(np.linalg.norm(other)))
            other_center = (np.asarray(first)+last)*.5
            if (abs(float(direction @ (other/other_length))) >= np.cos(np.deg2rad(7))
                    and abs(float((other_center-center) @ normal)) <= 2.5
                    and abs(float((other_center-center) @ direction)) <= (length+other_length)*.5):
                origin = np.asarray(a, float)
                other_direction = other/other_length
                first_projection = float((np.asarray(first)-origin) @ direction)
                last_projection = float((np.asarray(last)-origin) @ direction)
                overlap_start = max(0.0, min(first_projection, last_projection))
                overlap_end = min(length, max(first_projection, last_projection))
                if overlap_end-overlap_start < min(length, other_length)*.35:
                    continue
                # Centre proximity alone swallows shallow crossing trails.
                # Require both ends of their shared interval to lie on the
                # same narrow ridge, also preserving separate parallel cores.
                normal_errors = []
                for projection in (overlap_start, overlap_end):
                    along_other = (projection-first_projection) / float(other_direction @ direction)
                    point_other = np.asarray(first)+along_other*other_direction
                    normal_errors.append(abs(float((point_other-origin) @ normal)))
                if max(normal_errors) > 2.5:
                    continue
                if length > other_length*1.15:
                    projections = (np.asarray([a, b, first, last])-origin) @ direction
                    start = tuple(int(v) for v in np.rint(origin+direction*projections.min()))
                    end = tuple(int(v) for v in np.rint(origin+direction*projections.max()))
                    if core_evidence is not None:
                        original = core_evidence.pop((first, last), (first, last, existing_rank))
                        core_evidence[(start, end)] = original
                    trails[index] = (start, end, max(rank, existing_rank))
                matched = True
                break
        if not matched:
            trails.append((a, b, rank))
    return trails[:72]


def classify_screening_proposal(
    maps: tuple[np.ndarray, ...], start: tuple[int, int], end: tuple[int, int],
    legacy_score: float, model: dict | None, core: tuple | None = None,
) -> tuple[int, np.ndarray, tuple[int, int] | None, tuple[int, int] | None]:
    """A verified weak tail must not dilute a nucleus's positive model evidence.

    Both geometries use the same features/model. Keep the winning feature vector
    together with its exact geometry for subsequent explicit candidate labels.
    No fixed score floor or photo-level confidence adjustment is applied.
    """
    features = candidate_feature_vector(maps, start, end, legacy_score)
    posterior = predict_gradient_boosting(features, model) if model is not None else legacy_score/100.0
    classification_start = classification_end = None
    if model is not None and core is not None:
        core_start, core_end, core_legacy = core
        if screening_ridge_shape(maps[0], core_start, core_end)['has_core']:
            core_features = candidate_feature_vector(maps, core_start, core_end, core_legacy)
            core_posterior = predict_gradient_boosting(core_features, model)
            if core_posterior > posterior:
                posterior, features = core_posterior, core_features
                classification_start, classification_end = core_start, core_end
    return (int(np.clip(round(100*posterior), 0, 100)), features,
            classification_start, classification_end)


def mark_temporal_repeats(results: list[ScreeningResult], image_shape: tuple[int, int]) -> None:
    """Flag repeating, similarly directed trails typical of planes or satellites."""
    height, width = image_shape
    diagonal = float(np.hypot(width, height))
    motion_evidence = _track_motion_evidence(results, diagonal)
    fixed_tracks = _fixed_position_repeat_candidate_ids(results, image_shape)
    fixed_edge_reviews = _corroborated_stationary_edge_ids(results, image_shape)
    warm_motion = {
        id(candidate) for result in results for candidate in result.candidates
        if not candidate.manual and not candidate.label
        and candidate.physical_evidence.get("moving_warm_light", 0) == 1
    }
    fixed_tracks.difference_update(warm_motion)
    repeat_data: list[tuple[int, list[int]]] = []
    sequence_positions = [result.sequence_index if result.sequence_index >= 0 else i
                          for i, result in enumerate(results)]
    for index, result in enumerate(results):
        hits = 0
        candidate_hits: list[int] = []
        for candidate in result.candidates:
            candidate_repeat_frames = 0
            sx, sy = candidate.start
            ex, ey = candidate.end
            angle = float(np.arctan2(ey - sy, ex - sx))
            direction = np.asarray((np.cos(angle), np.sin(angle)), np.float32)
            normal = np.asarray((-direction[1], direction[0]), np.float32)
            candidate_length = float(np.hypot(ex - sx, ey - sy))
            center = np.asarray(((sx + ex) * 0.5, (sy + ey) * 0.5), np.float32)
            for other_index in range(max(0, index - 3), min(len(results), index + 4)):
                if other_index == index:
                    continue
                if abs(sequence_positions[other_index] - sequence_positions[index]) > 3:
                    continue
                broad_matched = False
                strict_matched = False
                for other in results[other_index].candidates:
                    osx, osy = other.start
                    oex, oey = other.end
                    other_angle = float(np.arctan2(oey - osy, oex - osx))
                    delta = abs(np.arctan2(np.sin(2 * (angle - other_angle)), np.cos(2 * (angle - other_angle)))) / 2
                    other_center = np.asarray(((osx + oex) * 0.5, (osy + oey) * 0.5), np.float32)
                    center_delta = other_center - center
                    distance = float(np.linalg.norm(center_delta))
                    perpendicular = abs(float(np.dot(center_delta, normal)))
                    other_length = float(np.hypot(oex - osx, oey - osy))
                    length_ratio = other_length / max(1.0, candidate_length)
                    broad = (
                        delta < np.deg2rad(9)
                        and diagonal * 0.015 < distance < diagonal * 0.38
                    )
                    broad_matched = broad_matched or broad
                    if (
                        broad
                        and diagonal * 0.01 < distance < diagonal * 0.28
                        and perpendicular < max(18.0, diagonal * 0.045)
                        and 0.32 <= length_ratio <= 3.1
                    ):
                        strict_matched = True
                    if broad_matched and strict_matched:
                        break
                hits += int(broad_matched)
                candidate_repeat_frames += int(strict_matched)
            candidate_hits.append(candidate_repeat_frames)
        repeat_data.append((hits, candidate_hits))

    # Measure the complete immutable sequence first. Removing a weak trail from
    # frame N while still measuring frame N+1 otherwise erases its previous-frame
    # evidence, so only the first item in a moving sequence gets suppressed.
    for result, (hits, candidate_hits) in zip(results, repeat_data):
        result.temporal_hits = hits
        had_candidates = bool(result.candidates)
        repeat_counts = {
            id(candidate): repeat_count if id(candidate) not in warm_motion else 0
            for candidate, repeat_count in zip(result.candidates, candidate_hits)
        }
        # Fixed-position residuals are a distinct, stronger finding than the
        # generic low-confidence and dense-clutter fallbacks.  Remove and
        # count them first so the UI never misreports them as aircraft noise.
        fixed_removed = sum(id(candidate) in fixed_tracks for candidate in result.candidates)
        result.candidates[:] = [
            candidate for candidate in result.candidates if id(candidate) not in fixed_tracks
        ]
        suppressed = suppress_dense_temporal_clutter(
            result,
            [repeat_counts.get(id(candidate), 0) for candidate in result.candidates],
        )
        repeated_low = suppress_repeating_low_confidence_tracks(
            result,
            candidate_hits=[repeat_counts.get(id(candidate), 0) for candidate in result.candidates],
        )
        moving_lowered = 0
        edge_reviews = 0
        for candidate in result.candidates:
            status, matches = motion_evidence.get(id(candidate), ("", 0))
            if id(candidate) in warm_motion and candidate.temporal_status != "proxy_only":
                status, matches = "continuous_motion", max(matches, 2)
            if candidate.temporal_status != "proxy_only":
                candidate.temporal_status = status
            candidate.temporal_matches = matches
            if status == "continuous_motion" and not candidate.manual and not candidate.label:
                candidate.detection_score = candidate.detection_score or candidate.score
                candidate.score = min(candidate.score, 49)
                moving_lowered += 1
            elif id(candidate) in fixed_edge_reviews:
                candidate.detection_score = candidate.detection_score or candidate.score
                candidate.score = min(candidate.score, 49)
                candidate.temporal_status = "fixed_edge_review"
                candidate.temporal_matches = max(matches, 1)
                edge_reviews += 1
        # Review a clean line before a higher-scored but temporally suspect
        # line in the same photo. The photo's automatic score stays numeric.
        result.candidates.sort(key=lambda item: (
            item.score >= 58,
            item.temporal_status not in {"possible_motion", "continuous_motion", "fixed_edge_review"},
            item.score,
        ), reverse=True)
        result.fixed_position_repeats = fixed_removed
        retained_top = max((candidate.score for candidate in result.candidates), default=0)
        if had_candidates:
            result.score = retained_top
        notes = []
        if moving_lowered:
            notes.append(f"疑连续运动轨迹已降为逐条复核 {moving_lowered} 条")
        if edge_reviews:
            notes.append(f"两帧同位置的背景边缘已降为复核 {edge_reviews} 条")
        if repeated_low:
            notes.append(f"连续运动的低分轨迹已自动排除 {repeated_low} 条")
        if fixed_removed:
            notes.append(f"固定位置重复轨迹已排除 {fixed_removed} 条")
        # ``plane_count`` comes from the within-frame detector and describes
        # broken aircraft lights.  It is independent of the cross-frame fixed
        # residual rule, so keep both findings visible unless the moving-track
        # branch already supplied a stronger aircraft/satellite explanation.
        if result.plane_count and not (moving_lowered or repeated_low):
            notes.append("检测到断续灯迹，请复查")
        if notes:
            _set_temporal_note(result, "；".join(notes))
        elif any(item.temporal_status == "possible_motion" for item in result.candidates):
            _set_temporal_note(result, "存在跨帧同向轨迹，请逐条复核")
        elif suppressed:
            _set_temporal_note(result, f"连续多帧云层/结构已抑制 {suppressed} 条候选")
        elif hits >= 2:
            _set_temporal_note(result, "疑似连续飞机/卫星，请复查")


def _fixed_position_repeat_candidate_ids(
    results: list[ScreeningResult], image_shape: tuple[int, int],
) -> set[int]:
    """Find automatic proposals repeated at one physical image location."""
    height, width = image_shape
    tracks = []
    for fallback_index, result in enumerate(results):
        sequence = result.sequence_index if result.sequence_index >= 0 else fallback_index
        item_width = max(1, result.analysis_width or width)
        item_height = max(1, result.analysis_height or height)
        diagonal = float(np.hypot(item_width, item_height))
        for candidate in result.candidates:
            # Explicit reviews are preserved and are deliberately not used as
            # automatic-rejection evidence for nearby proposals.
            if candidate.manual or candidate.label:
                continue
            length = float(np.hypot(
                candidate.end[0] - candidate.start[0], candidate.end[1] - candidate.start[1]
            ))
            tracks.append({
                "id": id(candidate),
                "sequence": sequence,
                "start": (candidate.start[0] / item_width, candidate.start[1] / item_height),
                "end": (candidate.end[0] / item_width, candidate.end[1] / item_height),
                # Detector proposals have no mask width.  Use a restrained
                # length/diagonal estimate solely for registration tolerance.
                "width": max(2.5 / max(item_width, item_height), min(0.016, length / max(diagonal, 1.0) * 0.075)),
            })
    return {int(value) for value in fixed_position_repeat_ids(tracks)}


def _corroborated_stationary_edge_ids(
    results: list[ScreeningResult], image_shape: tuple[int, int],
) -> set[int]:
    """Flag repeated faint edges only when both exposures show a fixed ridge."""
    height, width = image_shape
    tracks_by_frame = {}
    for fallback, result in enumerate(results):
        frame = result.sequence_index if result.sequence_index >= 0 else fallback
        scale = np.asarray((width / (result.analysis_width or width),
                            height / (result.analysis_height or height)))
        for candidate in result.candidates:
            evidence = candidate.physical_evidence
            if (candidate.manual or candidate.label or candidate.temporal_status == "proxy_only"
                    or evidence.get("fixed_edge", 0) < .43 or evidence.get("fixed_edge_alignment", 0) < .46
                    or not 0 < evidence.get("peak_delta", 0) < 12.):
                continue
            start, end = np.asarray((candidate.start, candidate.end)) * scale
            length = float(np.linalg.norm(end - start))
            if length >= 4.:
                tracks_by_frame.setdefault(frame, []).append((
                    id(candidate), (start + end) * .5, (end - start) / length, length,
                    evidence.get("opposite_lobe", 0),
                ))
    reviews = set()
    shift = max(2., min(image_shape) * .0032)
    for frame, tracks in tracks_by_frame.items():
        for nearby in range(frame + 1, frame + 4):
            for other in tracks_by_frame.get(nearby, ()):
                for track_id, center, axis, length, lobe in tracks:
                    other_id, other_center, other_axis, other_length, other_lobe = other
                    # A positive/negative pair on a repeated ridge indicates
                    # a shift in the background structure between exposures.
                    if (max(lobe, other_lobe) >= .35
                            and np.linalg.norm(center - other_center) <= shift
                            and abs(float(axis @ other_axis)) >= .990
                            and .65 <= other_length / length <= 1.55):
                        reviews.update((track_id, other_id))
    return reviews


def _continuous_moving_track_ids(results: list[ScreeningResult], diagonal: float) -> set[int]:
    """Compatibility view of strong per-track motion evidence."""
    return {key for key, evidence in _track_motion_evidence(results, diagonal).items()
            if evidence[0] == "continuous_motion"}


def _track_motion_evidence(
    results: list[ScreeningResult], diagonal: float,
) -> dict[int, tuple[str, int]]:
    """Match each line by position, direction and velocity in common image coordinates.

    Two exposures give a review hint. Three consistent exposures lower only the
    matched line's automatic priority; they do not decide its physical identity.
    """
    evidence: dict[int, tuple[str, int]] = {}
    common_width = max((item.analysis_width for item in results), default=0) or max(1, int(diagonal))
    common_height = max((item.analysis_height for item in results), default=0) or max(1, int(diagonal))
    common_diagonal = float(np.hypot(common_width, common_height))
    sequence_positions = [result.sequence_index if result.sequence_index >= 0 else i
                          for i, result in enumerate(results)]
    for index, result in enumerate(results):
        for candidate in result.candidates:
            width, height = result.analysis_width or common_width, result.analysis_height or common_height
            scale = np.asarray((common_width / width, common_height / height), float)
            start, end = np.asarray(candidate.start, float) * scale, np.asarray(candidate.end, float) * scale
            length = float(np.linalg.norm(end - start))
            if length < 4:
                continue
            direction = (end - start) / max(1.0, length)
            normal = np.array([-direction[1], direction[0]])
            center = (start + end) * 0.5
            matches = []
            for other_index in range(max(0, index - 3), min(len(results), index + 4)):
                if index == other_index:
                    continue
                time_delta = sequence_positions[other_index] - sequence_positions[index]
                if not 0 < abs(time_delta) <= 3:
                    continue
                other_result = results[other_index]
                other_scale = np.asarray((
                    common_width / (other_result.analysis_width or common_width),
                    common_height / (other_result.analysis_height or common_height),
                ), float)
                options = []
                for other in results[other_index].candidates:
                    a, b = np.asarray(other.start, float) * other_scale, np.asarray(other.end, float) * other_scale
                    other_length = float(np.linalg.norm(b - a))
                    if not 0.4 <= other_length / max(1.0, length) <= 2.5:
                        continue
                    if abs(float(np.dot((b - a) / max(1.0, other_length), direction))) < np.cos(np.deg2rad(5)):
                        continue
                    delta = (a + b) * 0.5 - center
                    along, across = float(delta @ direction), float(delta @ normal)
                    # Merged weak fragments can shift a fitted centre by several
                    # pixels. Keep direction and velocity strict, while allowing
                    # that small cross-track fitting uncertainty.
                    if abs(across) > max(5.0, common_diagonal * 0.012) or not max(5.0, length * 0.18) < abs(along) < min(common_diagonal * 0.30, length * 4.0):
                        continue
                    quality = abs(across) + abs(other_length - length) * 0.05
                    options.append((quality, time_delta, along, id(other),
                                    abs(across) <= max(3.0, common_diagonal * 0.004)))
                # A crowded frame may contain an unrelated closer line.
                # Compare a few spatially plausible alternatives by velocity.
                for option in sorted(options)[:3]:
                    matches.append((option[1], option[2], option[3], option[4]))
            status = "possible_motion" if matches else ""
            for first in matches:
                for second in matches:
                    if first[0] == second[0] or not (first[3] and second[3]):
                        continue
                    v1, v2 = first[1] / first[0], second[1] / second[0]
                    if v1 * v2 > 0 and abs(v1 - v2) < max(3.0, max(abs(v1), abs(v2)) * 0.30):
                        status = "continuous_motion"
                        for match in (first, second):
                            prior = evidence.get(match[2], ("", 0))
                            evidence[match[2]] = (status, max(prior[1], 2))
                        break
                if status == "continuous_motion":
                    break
            if status and evidence.get(id(candidate), ("", 0))[0] != "continuous_motion":
                evidence[id(candidate)] = (status, len({item[0] for item in matches}))
    return evidence


def _candidate_looks_like_luminous_transient(candidate: ScreeningCandidate) -> bool:
    """Protect one-frame positive light trails from dense cloud-edge cleanup."""
    features = candidate.features
    if candidate.manual or candidate.label == "meteor" or candidate.physical_evidence.get("moving_warm_light") == 1:
        return True
    if len(features) < 32:
        return candidate.score >= 55
    positive_fraction = float(features[29])
    negative_fraction = float(features[30])
    signed_mean = float(features[31])
    return (
        candidate.score >= 55
        or (
            positive_fraction >= 0.82
            and negative_fraction <= 0.18
            and signed_mean >= 1.5
        )
    )


def suppress_dense_temporal_clutter(
    result: ScreeningResult, candidate_hits: list[int] | None = None,
) -> int:
    """Remove dense moving cloud/structure edges while retaining transient light."""
    total = len(result.candidates)
    if total < 6 or result.temporal_hits < int(np.ceil(total * 1.5)):
        return 0
    kept = []
    for index, candidate in enumerate(result.candidates):
        repeats = candidate_hits[index] if candidate_hits is not None else 2
        luminous = _candidate_looks_like_luminous_transient(candidate)
        removable = candidate.label != "not_meteor" and (
            not luminous
            or repeats >= 3 and luminous and candidate.score < 50
        )
        if not removable:
            kept.append(candidate)
    removed = total - len(kept)
    if not removed:
        return 0
    result.candidates[:] = kept
    retained_top = max((candidate.score for candidate in kept), default=0)
    result.score = min(int(result.score), int(retained_top))
    return removed


def suppress_repeating_low_confidence_tracks(
    result: ScreeningResult, candidate_hits: list[int] | None = None,
    *, score_cutoff: int = 50,
) -> int:
    """Drop weak multi-frame aircraft/satellite tracks from the candidate list.

    A meteor is normally a one-frame transient. A weak track that moves with
    the same direction through several adjacent exposures is useful evidence
    for rejection, but keeping it as a visible meteor candidate is misleading.
    Explicit user labels and manual marks are always preserved. When loading an
    older checkpoint without per-candidate repeat counts, apply the conservative
    rule only to a single-candidate result.
    """
    total = len(result.candidates)
    if not total:
        return 0
    if candidate_hits is None:
        if result.temporal_hits < 2 or total != 1:
            return 0
        candidate_hits = [result.temporal_hits]
    kept = []
    for index, candidate in enumerate(result.candidates):
        repeats = candidate_hits[index] if index < len(candidate_hits) else 0
        removable = (
            repeats >= 2
            and candidate.score < score_cutoff
            and not candidate.manual
            and not candidate.label
        )
        if not removable:
            kept.append(candidate)
    removed = total - len(kept)
    if removed:
        result.candidates[:] = kept
        retained_top = max((candidate.score for candidate in kept), default=0)
        result.score = min(int(result.score), int(retained_top))
    return removed



def run_screening_analysis(
    source: Path, generation: int, source_signature: str,
    token: CancellationToken, analysis_mode: str, checkpoint_path: Path | None,
    emit: Callable[[tuple], None], cache_budget: int,
    log_warning: Callable[[str, object], None] | None = None,
    *, selected_sources: tuple[ScreeningSource, ...] | None = None,
    stream: bool = False, review_focus: Callable[[], str] | None = None,
    proxy_reader=None, parallel_models: bool | None = None, frame_probe=None, force_cpu=False,
) -> None:
    """Run the same resumable two-stage worker for Tk or headless clients."""
    analysis_started = time.monotonic()
    timing_lock = threading.Lock()
    timings = {
        "source_scan_wall_seconds": 0.0,
        "source_identity_wall_seconds": 0.0,
        "first_pass_wall_seconds": 0.0,
        "refine_wall_seconds": 0.0,
        "checkpoint_write_wall_seconds": 0.0,
        "checkpoint_write_count": 0,
        "decode_worker_total_seconds": 0.0,
        "decode_worker_count": 0,
        "skyseg_wait_worker_total_seconds": 0.0,
        "skyseg_wait_worker_count": 0,
        "skyseg_dispatch_queue_worker_total_seconds": 0.0,
        "skyseg_parent_preprocess_worker_total_seconds": 0.0,
        "skyseg_ipc_roundtrip_worker_total_seconds": 0.0,
        "skyseg_parent_ipc_residual_worker_total_seconds": 0.0,
        "skyseg_child_sky_mask_call_total_seconds": 0.0,
        "skyseg_child_sky_mask_call_count": 0,
        "skyseg_child_sky_mask_once_total_seconds": 0.0,
        "skyseg_child_sky_mask_once_count": 0,
        "skyseg_parent_memory_cache_hit_count": 0,
        "skyseg_child_memory_cache_hit_count": 0,
        "skyseg_child_disk_cache_hit_count": 0,
        "skyseg_wait_dml_model_call_overlap_wall_seconds": 0.0,
        "meteor_model_call_worker_total_seconds": 0.0,
        "meteor_model_call_worker_count": 0,
    }
    def record_call(seconds_field: str, count_field: str, started: float) -> None:
        with timing_lock:
            timings[seconds_field] = timings.get(seconds_field, 0.0) + time.monotonic() - started
            timings[count_field] = timings.get(count_field, 0) + 1

    def record_sky_future(future) -> None:
        sample = getattr(future, "skyseg_timings", None)
        if not isinstance(sample, dict):
            return
        fields = {
            "dispatch_queue_seconds": "skyseg_dispatch_queue_worker_total_seconds",
            "parent_preprocess_seconds": "skyseg_parent_preprocess_worker_total_seconds",
            "ipc_roundtrip_seconds": "skyseg_ipc_roundtrip_worker_total_seconds",
            "parent_ipc_residual_seconds": "skyseg_parent_ipc_residual_worker_total_seconds",
            "child_sky_mask_call_seconds": "skyseg_child_sky_mask_call_total_seconds",
            "child_call_count": "skyseg_child_sky_mask_call_count",
            "child_sky_mask_once_seconds": "skyseg_child_sky_mask_once_total_seconds",
            "child_sky_mask_once_count": "skyseg_child_sky_mask_once_count",
            "memory_cache_hit_count": "skyseg_parent_memory_cache_hit_count",
            "child_memory_cache_hit_count": "skyseg_child_memory_cache_hit_count",
            "child_disk_cache_hit_count": "skyseg_child_disk_cache_hit_count",
        }
        with timing_lock:
            for source, target in fields.items():
                timings[target] += sample.get(source, 0)

    overlap_sky = overlap_meteor = 0
    overlap_changed_at = time.monotonic()
    def overlap_transition(*, sky: int = 0, meteor: int = 0) -> None:
        nonlocal overlap_sky, overlap_meteor, overlap_changed_at
        now = time.monotonic()
        with timing_lock:
            if overlap_sky and overlap_meteor:
                timings["skyseg_wait_dml_model_call_overlap_wall_seconds"] += now - overlap_changed_at
            overlap_sky += sky
            overlap_meteor += meteor
            overlap_changed_at = now

    try:
        from meteor_composer_core import detect_trails, load_meteor_ranker
        emit((
            "analysis_progress", generation, source_signature, 0,
            "正在后台扫描照片文件…",
        ))
        scan_started = time.monotonic()
        discovered = (list(selected_sources) if selected_sources is not None
                      else discover_screening_sources(source))
        if token.cancelled:
            return
        if len(discovered) < 3:
            raise ValueError("至少需要 3 张连续照片；推荐 5 张以上")
        def sorting_progress(index: int, count: int, name: str) -> None:
            emit((
                "analysis_progress", generation, source_signature,
                index / count * 4.0,
                f"整理拍摄序列 {index}/{count}：{name}",
            ))

        sources = sort_screening_sources(discovered, token, sorting_progress)
        if token.cancelled:
            return
        def source_state(path: Path) -> tuple[int, int, int] | None:
            try:
                st = path.stat()
                return st.st_size, st.st_mtime_ns, st.st_ctime_ns
            except OSError:
                return None
        initial_source_states = {
            path: source_state(path)
            for item in sources for path in (item.path, item.proxy_path)
        }
        timings["source_scan_wall_seconds"] = time.monotonic() - scan_started
        files = [item.path for item in sources]
        proxy_files = [item.proxy_path for item in sources]
        raw_frame_count = sum(path.suffix.lower() in RAW_SUFFIXES for path in files)
        sequence_signature = screening_sequence_signature(sources)
        if stream:
            emit(("analysis_sequence", generation, source_signature, tuple(map(str, files))))
        normalized_source = os.path.normcase(os.path.abspath(source))
        model = load_meteor_ranker()
        model_signature = screening_model_signature(model, force_cpu=True) if force_cpu else screening_model_signature(model)
        identity_started = time.monotonic()
        key_window = (_ScreeningKeyWindow(sources, analysis_mode, model_signature, token)
                      if raw_frame_count and stream else None)
        try:
            from persistent_cache import get_cache
            disk_cache = get_cache()
            def identity_progress(index: int, count: int, name: str) -> None:
                emit(("analysis_progress", generation, source_signature,
                      4.0, f"核对素材内容 {index}/{count}：{name}"))
            incremental_keys = ([None] * len(sources) if key_window else screening_incremental_keys(
                sources, analysis_mode, model_signature, token, identity_progress))
        except (ImportError, OSError, ValueError, TypeError):
            disk_cache = None
            incremental_keys = []
            key_window = None
        if token.cancelled:
            return
        timings["source_identity_wall_seconds"] = time.monotonic() - identity_started
        cache_stats = {"first_pass_hits": 0, "refine_hits": 0,
                       "checkpoint_reused": 0,
                       "first_pass_computed": 0, "refine_computed": 0,
                       "first_pass_decoded": 0, "refine_decoded": 0,
                       "memory_hits": 0, "memory_bytes": 0,
                       "identity_seconds": round(time.monotonic() - identity_started, 3),
                       "identity_bytes": sum(
                           state[0] for state in initial_source_states.values()
                           if state is not None)}
        cache: OrderedDict[str, np.ndarray] = OrderedDict()
        analysis_workers, decode_workers = screening_worker_counts(len(files))
        inference_pool = ScreeningInferencePool(
            2 if analysis_workers >= 2 and psutil.virtual_memory().available >= (2 << 30) else 0,
            log_warning=log_warning,
        )
        inference_pool.prefer_cpu = force_cpu
        from pretrained_detection import configured, sky_configured, screening_inference_cache_stats
        from screening_skyseg_process import SkySegProcessPool, SkySegProcessGroup
        model_stats_before = screening_inference_cache_stats()
        meteor_expected = configured()
        sky_model_configured = sky_configured()
        requested_meteor = ((screening_requested_provider(force_cpu=True) if force_cpu else screening_requested_provider()) if meteor_expected
                            else "CPUExecutionProvider")
        # sky_configured() can turn false after a transient failure in this
        # process. Keep requiring per-call evidence whenever semantic inference
        # was requested, so a failed unbounded-sky fallback is never persisted.
        sky_expected = os.environ.get("METEOR_DISABLE_PRETRAINED", "") != "1"
        initial_commit = windows_available_commit_bytes()
        initial_commit_limit = windows_commit_limit_bytes()
        initial_system_space = windows_system_drive_space_bytes()
        sky_pool = (
            SkySegProcessPool() if (
                raw_frame_count >= 16
                and psutil.virtual_memory().available >= (6 << 30)
                and screening_sky_commit_worker_cap(
                    initial_commit, total_commit=initial_commit_limit,
                    system_drive_space=initial_system_space) >= 1
                and screening_sky_user_worker_cap() >= 1
                and getattr(inference_pool, "capacity", 0) > 0
                and configured() and sky_configured()
            ) else None
        )
        # A requested accelerator can disappear between runs. Verify the
        # provider actually initialized before accepting results produced by
        # that provider in another process.
        preflight_preview = None
        backend_verified = not (meteor_expected and requested_meteor is None)
        from pretrained_detection import skyseg_runtime_status, skyseg_last_call_status, detection_sky_mask
        requested_sky = skyseg_runtime_status()["requested"]
        external_sky = sky_expected and requested_sky in {"ONNXCPU", "ONNXDirectML"}
        external_sky_failed = threading.Event()
        if not backend_verified:
            disk_cache = None
        if incremental_keys and (disk_cache is not None or (external_sky and checkpoint_path is not None)):
            verify_sky = external_sky or (sky_expected and requested_sky == "VulkanFP32")
            if requested_meteor == "DmlExecutionProvider" or verify_sky:
                try:
                    if requested_meteor == "DmlExecutionProvider" and disk_cache is not None:
                        inference_pool.prepare()
                        if inference_pool.backend != requested_meteor:
                            disk_cache = None
                            backend_verified = False
                    if backend_verified and verify_sky:
                        preflight_preview = (screening_preview(files[0]) if analysis_mode == "最高精度"
                                             else screening_fast_preview(files[0], fallback_path=proxy_files[0]))
                        preflight_sky_started = time.monotonic()
                        if sky_pool is None:
                            detection_sky_mask(preflight_preview)
                            sky_status = skyseg_last_call_status()
                        else:
                            future = sky_pool.submit(preflight_preview)
                            future.result(timeout=25.0)
                            record_sky_future(future)
                            sky_status = getattr(future, "skyseg_status", None)
                        if sky_model_configured:
                            record_call("skyseg_wait_worker_total_seconds", "skyseg_wait_worker_count",
                                        preflight_sky_started)
                        if not screening_sky_status_cacheable(sky_status):
                            disk_cache = None
                            backend_verified = False
                            if external_sky:
                                external_sky_failed.set()
                except Exception as exc:
                    disk_cache = None
                    backend_verified = False
                    if log_warning is not None:
                        log_warning("缓存后端预检失败，本轮重新分析", exc)
        sky_fallback_logged = threading.Event()
        cache_limit = analysis_workers + 8
        results_by_index: dict[int, ScreeningResult] = {}
        decode_errors: list[tuple[str, str]] = []
        analysis_errors: dict[str, str] = {}
        refine_errors: dict[str, str] = {}
        failed_paths: set[str] = set()
        first_preview: np.ndarray | None = preflight_preview
        first_preview_index = 0 if preflight_preview is not None else len(files)
        shape = preflight_preview.shape[:2] if preflight_preview is not None else (1, 1)
        previous_cv_threads = cv2.getNumThreads()
        refined_paths: set[str] = set()
        checkpoint_stage = ""
        warmup_submitted = False
        first_pass_inputs: dict[str, dict[str, str]] = {}
        original_inputs: set[str] = set()
        frame_signatures: dict[str, str] = {}
        pending_cache_writes: dict[str, bytes] = {}
        last_checkpoint_at = 0.0
        last_checkpoint_stage = ""
        last_checkpoint_paused = False
        active_checkpoint_stage = "first_pass"

        def publish(stage, indices):
            if not stream or token.cancelled:
                return
            indices = tuple(indices)
            for start in range(0, len(indices), 32):
                snapshots = tuple(
                    json.dumps({key: value for key, value in screening_json_default(
                        results_by_index[index]).items() if key not in {"weak_regions", "weak_evaluated"}},
                               ensure_ascii=False,
                               default=screening_json_default, separators=(",", ":")).encode("utf-8")
                    for index in indices[start:start + 32] if index in results_by_index
                )
                if snapshots:
                    emit(("analysis_snapshot", generation, source_signature, stage, snapshots))

        def publish_reused(indices):
            initial, precise = [], []
            for index in indices:
                if index in results_by_index:
                    (precise if str(files[index]) in refined_paths else initial).append(index)
            publish("first_pass", initial)
            publish("refine", precise)

        checkpoint = load_screening_checkpoint(checkpoint_path)
        checkpoint_compatible = checkpoint and (
            backend_verified
            and
            bool(incremental_keys)
            and
            checkpoint.get("raw_result_revision") == 1
            and checkpoint.get("source_dir") == normalized_source
            and checkpoint.get("analysis_mode") == analysis_mode
            and checkpoint.get("sequence_signature") == sequence_signature
            and checkpoint.get("algorithm_version") == SCREENING_ALGORITHM_VERSION
            and checkpoint.get("model_signature") == model_signature
            and (not external_sky or checkpoint.get("external_sky_verified") is True)
            and (analysis_mode != WEAK_REVIEW_MODE
                 or checkpoint.get("weak_review_revision") == WEAK_REVIEW_REVISION)
        )
        if checkpoint_compatible and not key_window and checkpoint.get("frame_keys") == incremental_keys:
            file_indices = {str(path): index for index, path in enumerate(files)}
            for item in checkpoint.get("results", []):
                result = screening_result_from_json(item, raw=True)
                if any(candidate.manual or candidate.label for candidate in result.candidates):
                    continue
                index = file_indices.get(result.path)
                if index is not None:
                    result.sequence_index = index
                    results_by_index[index] = result
            decode_errors = [
                (str(path), str(message))
                for path, message in checkpoint.get("decode_errors", [])
                if str(path) in file_indices
            ]
            failed_paths = {path for path, _message in decode_errors}
            analysis_errors = {
                str(path): str(message)
                for path, message in checkpoint.get("analysis_errors", [])
                if str(path) in file_indices
            }
            refine_errors = {
                str(path): str(message)
                for path, message in checkpoint.get("refine_errors", [])
                if str(path) in file_indices
            }
            refined_paths = {
                str(path) for path in checkpoint.get("refined_paths", [])
                if str(path) in file_indices and str(path) not in refine_errors
            }
            first_pass_inputs = checkpoint.get("first_pass_inputs", {})
            original_inputs = set(checkpoint.get("original_inputs", []))
            saved_shape = checkpoint.get("image_shape", [1, 1])
            if isinstance(saved_shape, list) and len(saved_shape) == 2:
                shape = (max(1, int(saved_shape[0])), max(1, int(saved_shape[1])))
            checkpoint_stage = str(checkpoint.get("stage", "first_pass"))
            if checkpoint_stage == "refine":
                active_checkpoint_stage = "refine"
            processed = min(len(files), len(results_by_index) + len(failed_paths))
            if checkpoint_stage == "completed":
                resume_progress = 99.5
            elif checkpoint_stage == "refine" and analysis_mode in STANDARD_ANALYSIS_MODES:
                eligible = [str(files[index]) for index, result in results_by_index.items()
                            if result.candidates or result.plane_count]
                finished = sum(path in refined_paths for path in eligible)
                resume_progress = 72.0 + 27.5 * (finished / len(eligible) if eligible else 1.0)
            else:
                span = 68.0 if analysis_mode in STANDARD_ANALYSIS_MODES else 95.5
                resume_progress = 4.0 + processed / max(1, len(files)) * span
            emit((
                "analysis_progress", generation, source_signature, resume_progress,
                f"{source.name} · 总进度 {processed}/{len(files)} · 已复用 {len(results_by_index)}"
                + (f" · 读取失败 {len(failed_paths)}" if failed_paths else "")
                + ((f" · 精查已完成 {len(refined_paths)}" if refined_paths else " · 无需精查")
                   if checkpoint_stage == "refine" and analysis_mode in STANDARD_ANALYSIS_MODES else ""),
            ))

        def save_checkpoint(stage: str, *, force: bool = True) -> None:
            nonlocal last_checkpoint_at, last_checkpoint_stage, last_checkpoint_paused
            now = time.monotonic()
            # A large RAW shoot otherwise serializes every growing result
            # list after each small analysis wave: quadratic total work.
            # Cancellation, stage changes and completion still persist now.
            if not force and stage == last_checkpoint_stage and now - last_checkpoint_at < 15.0:
                return
            write_started = time.monotonic()
            flush_raw_cache()
            paused = bool(getattr(token, "pause_requested", False) and token.cancelled)
            write_screening_checkpoint(checkpoint_path, {
                "format": "meteor-screening-checkpoint-v1",
                "raw_result_revision": 1,
                "frame_keys": incremental_keys,
                "algorithm_version": SCREENING_ALGORITHM_VERSION,
                "scheduling_version": SCREENING_SCHEDULING_VERSION,
                "model_signature": model_signature,
                **({"external_sky_verified": not external_sky_failed.is_set()} if external_sky else {}),
                "saved_at": datetime.now().isoformat(timespec="seconds"),
                "source_dir": normalized_source,
                "analysis_mode": analysis_mode,
                **({"weak_review_revision": WEAK_REVIEW_REVISION}
                   if analysis_mode == WEAK_REVIEW_MODE else {}),
                "sequence_signature": sequence_signature,
                "stage": stage,
                "paused_by_user": paused,
                "image_shape": [int(shape[0]), int(shape[1])],
                "results": [results_by_index[index] for index in sorted(results_by_index)],
                "decode_errors": decode_errors,
                "analysis_errors": list(analysis_errors.items()),
                "refine_errors": list(refine_errors.items()),
                "refined_paths": sorted(refined_paths),
                "first_pass_inputs": first_pass_inputs,
                "original_inputs": sorted(original_inputs),
            })
            if checkpoint_path is not None:
                record_call("checkpoint_write_wall_seconds", "checkpoint_write_count", write_started)
            last_checkpoint_at = now
            last_checkpoint_stage = stage
            last_checkpoint_paused = paused
            if paused and checkpoint_path is not None:
                token.pause_checkpoint_saved = True

        def load_cached(batch):
            if disk_cache is None or not incremental_keys or token.cancelled:
                return
            batch = [index for index in batch if index not in results_by_index
                     and str(files[index]) not in failed_paths and incremental_keys[index]
                     and (not key_window or current_neighborhood(index))]
            if not batch:
                return
            # Persistent entries never contain human decisions or sequence-level
            # suppression. A changed neighbor invalidates only its seven-frame window.
            for offset in range(0, len(batch), 128):
                chunk = batch[offset:offset + 128]
                try:
                    preferred = "refine" if analysis_mode in STANDARD_ANALYSIS_MODES else "first_pass"
                    fetched = disk_cache.get_many("screening-raw-v1", [
                        incremental_keys[index][preferred] for index in chunk])
                    if preferred == "refine":
                        missing = [index for index in chunk
                                   if incremental_keys[index][preferred] not in fetched]
                        fetched.update(disk_cache.get_many("screening-raw-v1", [
                            incremental_keys[index]["first_pass"] for index in missing]))
                    # The disk cache remains authoritative. A bounded RAM
                    # fallback is consulted only for exact keys absent while
                    # the owned cache volume is below its free-space reserve.
                    needed = [incremental_keys[index][stage]
                              for index in chunk for stage in (
                                  ("refine", "first_pass") if preferred == "refine"
                                  else ("first_pass",))
                              if incremental_keys[index][stage] not in fetched]
                    memory_found = disk_cache.screening_memory_get_many(needed)
                    fetched.update(memory_found)
                except (OSError, ValueError, TypeError, AttributeError):
                    continue
                for index in chunk:
                    try:
                        keys = incremental_keys[index]
                        stage = "refine" if analysis_mode in STANDARD_ANALYSIS_MODES else "first_pass"
                        packed = fetched.get(keys[stage])
                        if packed is None and stage == "refine":
                            stage = "first_pass"
                            packed = fetched.get(keys[stage])
                        if packed is None:
                            continue
                        item = json.loads(packed)
                        if item.get("stage") != stage or item.get("key") != keys[stage]:
                            continue
                        result = screening_result_from_json(item["result"], raw=True)
                        if any(candidate.manual or candidate.label for candidate in result.candidates):
                            continue
                        if result.path != str(files[index]):
                            continue
                        result.sequence_index = index
                        results_by_index[index] = result
                        cache_stats[f"{stage}_hits"] += 1
                        cache_stats["memory_hits"] += keys[stage] in memory_found
                        if stage == "refine":
                            refined_paths.add(str(files[index]))
                        elif analysis_mode in STANDARD_ANALYSIS_MODES and (result.candidates or result.plane_count) and all(
                            sources[other].path == sources[other].proxy_path
                            and sources[other].path.suffix.lower() not in RAW_SUFFIXES
                            for other in range(max(0, index - 3), min(len(files), index + 4))
                        ):
                            refined_paths.add(str(files[index]))
                    except (OSError, ValueError, TypeError, KeyError, AttributeError):
                        continue

        checkpoint_frames = checkpoint.get("frame_keys") if checkpoint_compatible else None
        checkpoint_results = {}
        restoring_checkpoint = bool(key_window and isinstance(checkpoint_frames, list)
                                    and len(checkpoint_frames) == len(files))
        if restoring_checkpoint:
            checkpoint_results = {item["path"]: item for item in checkpoint.get("results", ())
                                  if isinstance(item, dict) and isinstance(item.get("path"), str)}
            checkpoint_refined = set(checkpoint.get("refined_paths", ()))
            checkpoint_original = set(checkpoint.get("original_inputs", ()))
            checkpoint_inputs = checkpoint.get("first_pass_inputs", {})
            checkpoint_refine_errors = dict(checkpoint.get("refine_errors", ()))
            checkpoint_analysis_errors = dict(checkpoint.get("analysis_errors", ()))
            checkpoint_decode_errors = dict(checkpoint.get("decode_errors", ()))

        def load_verified_checkpoint(indices):
            # Even a completed checkpoint can only contribute frames whose
            # source AND capture-order neighborhood have matching full hashes.
            if not isinstance(checkpoint_frames, list) or len(checkpoint_frames) != len(files):
                return
            for index in indices:
                if (not incremental_keys[index] or incremental_keys[index] != checkpoint_frames[index]
                        or not current_neighborhood(index)):
                    continue
                path = str(files[index])
                raw = checkpoint_results.get(path)
                if raw is None:
                    if path in checkpoint_decode_errors and path not in failed_paths:
                        failed_paths.add(path)
                        decode_errors.append((path, checkpoint_decode_errors[path]))
                    continue
                try:
                    result = screening_result_from_json(raw, raw=True)
                except (ValueError, TypeError, KeyError, AttributeError):
                    continue
                if any(candidate.manual or candidate.label for candidate in result.candidates):
                    continue
                result.sequence_index = index
                results_by_index[index] = result
                cache_stats["checkpoint_reused"] += 1
                inputs = checkpoint_inputs.get(path, {})
                first_pass_inputs[path] = inputs
                original_inputs.update(checkpoint_original.intersection(inputs))
                if path in checkpoint_analysis_errors:
                    analysis_errors[path] = checkpoint_analysis_errors[path]
                if path in checkpoint_refine_errors:
                    refine_errors[path] = checkpoint_refine_errors[path]
                elif path in checkpoint_refined:
                    refined_paths.add(path)

        def current_neighborhood(index):
            return all(source_state(path) == initial_source_states[path]
                       for other in range(max(0, index - 3), min(len(files), index + 4))
                       for path in {files[other], proxy_files[other]})

        if not key_window and checkpoint_stage != "completed":
            load_cached(range(len(files)))
        if not key_window:
            publish_reused(sorted(results_by_index))

        # SkySeg's in-process ncnn lock serializes JPEG/PNG segmentation even
        # while DirectML is idle. For a substantial cold remainder, the same
        # bounded child already used by RAW can overlap CPU SkySeg with DML.
        # Construct it only after cache/checkpoint reuse is known, so a warm
        # scan or a few changed frames pays no process-start or extra RAM cost.
        pending_first = sum(index not in results_by_index and str(path) not in failed_paths
                            for index, path in enumerate(files))
        pending_precise = sum(
            (result.candidates or result.plane_count) and str(files[index]) not in refined_paths
            for index, result in results_by_index.items()
        ) if analysis_mode in STANDARD_ANALYSIS_MODES else 0
        pending_work = pending_first + pending_precise
        if sky_pool is not None and pending_work < 16:
            sky_pool.close()
            sky_pool = None
        sky_workers = screening_sky_process_workers(
            pending_work, psutil.virtual_memory().available,
            raw_frames=raw_frame_count,
            decode_workers=decode_workers,
        )
        running_sky_workers = (int(getattr(sky_pool, "worker_count", 1))
                               if sky_pool is not None and getattr(sky_pool, "started", False)
                               else 0)
        commit_cap = screening_sky_commit_worker_cap(
            windows_available_commit_bytes(), already_running=running_sky_workers,
            total_commit=windows_commit_limit_bytes(),
            system_drive_space=windows_system_drive_space_bytes(),
        )
        sky_workers = min(sky_workers, commit_cap,
                          screening_sky_user_worker_cap(
                              already_running=running_sky_workers))
        if commit_cap == 0 and sky_pool is not None and not running_sky_workers:
            sky_pool.close()
            sky_pool = None
        process_candidate = (pending_work >= 24 and sky_workers > 0
                and meteor_expected and requested_meteor == "DmlExecutionProvider"
                and sky_configured()
                and getattr(inference_pool, "capacity", 0) > 0
                and os.environ.get("METEOR_SKYSEG_VULKAN_FP32") != "1")
        if process_candidate:
            inference_pool.prepare()
            if inference_pool.backend == "DmlExecutionProvider":
                if sky_workers > 1:
                    if sky_pool is not None:
                        sky_pool.close()
                    sky_pool = SkySegProcessGroup(sky_workers, max_pending_per_worker=2)
                elif sky_pool is None:
                    sky_pool = SkySegProcessPool(max_pending=2)

        # A dedicated executor prevents GPU jobs waiting behind their own
        # SkySeg joins. The preflight window bounds the number of submissions.
        if parallel_models is None:
            parallel_models = os.environ.get("METEOR_SCREENING_PARALLEL_MODELS") == "1"
        forward_executor = (ThreadPoolExecutor(1, thread_name_prefix="meteor-forward")
                            if parallel_models and requested_meteor == "DmlExecutionProvider" and sky_model_configured
                            else None)

        def timing(name, started=None, *, elapsed=None, count=1):
            duration = elapsed if elapsed is not None else time.monotonic() - started
            seconds_field = f"{name}_total_seconds"
            count_field = f"{name}_count"
            with timing_lock:
                timings[seconds_field] = timings.get(seconds_field, 0.) + duration
                timings[count_field] = timings.get(count_field, 0) + count

        inference_pool.record_timing = timing

        def speculative_forward(current):
            if token.cancelled:
                return None
            started = time.monotonic()
            dml_call = inference_pool.backend == "DmlExecutionProvider"
            if dml_call:
                overlap_transition(meteor=1)
            try:
                return inference_pool.predict(current, timing)
            finally:
                if dml_call:
                    overlap_transition(meteor=-1)
                timing("meteor_model_call_worker", started)

        def flush_raw_cache() -> None:
            if not pending_cache_writes or disk_cache is None:
                return
            batch = dict(pending_cache_writes)
            pending_cache_writes.clear()
            try:
                written = disk_cache.put_many("screening-raw-v1", batch)
                if written == 0:
                    disk_cache.screening_memory_put_many(batch)
            except (OSError, ValueError, TypeError, AttributeError):
                pass

        if checkpoint_stage and checkpoint and checkpoint.get("paused_by_user") is True:
            # Once a verified run takes ownership, a later crash is an
            # interruption again rather than a second voluntary pause.
            save_checkpoint(checkpoint_stage)

        def store_raw(index: int, stage: str, result: ScreeningResult) -> None:
            if disk_cache is None or not incremental_keys or not incremental_keys[index] or token.cancelled:
                return
            if key_window and not current_neighborhood(index):
                return
            # A transient model/runtime failure must be retried on the next run.
            if meteor_expected and not result.note.startswith("MetDetPy · "):
                return
            if (sky_fallback_logged.is_set() or getattr(inference_pool, "force_cpu", False)
                    or getattr(inference_pool, "failed", False)):
                return
            if sky_expected and not screening_sky_status_cacheable(
                getattr(result, "_sky_status", None)
            ):
                return
            if meteor_expected:
                if getattr(inference_pool, "backend", None) != requested_meteor:
                    return
            try:
                packed = json.dumps({"stage": stage, "key": incremental_keys[index][stage],
                                     "result": result}, ensure_ascii=False,
                                    separators=(",", ":"), default=screening_json_default).encode("utf-8")
                if len(packed) <= 512 * 1024:
                    pending_cache_writes[incremental_keys[index][stage]] = packed
                    if len(pending_cache_writes) >= 128:
                        flush_raw_cache()
            except (OSError, ValueError, TypeError, AttributeError):
                pass

        def load_first_pass(index: int) -> np.ndarray:
            if analysis_mode == "最高精度":
                return screening_preview(files[index])
            if proxy_reader is not None:
                return proxy_reader(files[index], proxy_files[index])
            if files[index].suffix.lower() in RAW_SUFFIXES:
                return screening_fast_preview(
                    files[index], fallback_path=proxy_files[index],
                    retain_raw_preview=index < 5,
                )
            return screening_fast_preview(proxy_files[index])

        def timed_decode(loader, index: int, raw_gate=None) -> np.ndarray:
            started = time.monotonic()
            try:
                if raw_gate is None:
                    return _screening_decode_pipeline_task(loader, index)
                # Limit simultaneous LibRaw sensor buffers, including the
                # transient AHD/postprocess arrays. The decoded RGB still
                # enters the normal neighborhood cache and model pipeline.
                while not raw_gate.acquire(timeout=0.05):
                    if token.cancelled:
                        raise RuntimeError("analysis cancelled")
                try:
                    if token.cancelled:
                        raise RuntimeError("analysis cancelled")
                    return _screening_decode_pipeline_task(loader, index)
                finally:
                    raw_gate.release()
            finally:
                record_call("decode_worker_total_seconds", "decode_worker_count", started)

        def infer_frame(current: np.ndarray):
            if token.cancelled:
                raise RuntimeError("analysis cancelled")
            from pretrained_detection import detect_pretrained, detection_sky_mask, skyseg_last_call_status
            forward = forward_executor.submit(speculative_forward, current) if forward_executor else None
            sky_started = time.monotonic()
            sky_pixels = None
            if sky_model_configured:
                overlap_transition(sky=1)
            try:
                if sky_pool is None:
                    semantic_sky = detection_sky_mask(current)
                    sky_status = skyseg_last_call_status()
                else:
                    try:
                        future = sky_pool.submit(current)
                        raw_sky = future.result(timeout=25.0)
                        record_sky_future(future)
                        if raw_sky.shape != current.shape[:2] or raw_sky.dtype != np.uint8:
                            raise ValueError("SkySeg 子进程输出尺寸或类型无效")
                        # Count once for both the empty-sky fallback and the status note.
                        sky_pixels = cv2.countNonZero(raw_sky)
                        semantic_sky = raw_sky if sky_pixels else None
                        sky_status = getattr(future, "skyseg_status", None)
                    except Exception as exc:
                        if token.cancelled:
                            raise
                        if not sky_fallback_logged.is_set():
                            sky_fallback_logged.set()
                            if log_warning is not None:
                                log_warning("SkySeg 子进程不可用，已在主进程继续分析", exc)
                        semantic_sky = detection_sky_mask(current)
                        sky_status = skyseg_last_call_status()
            finally:
                if sky_model_configured:
                    overlap_transition(sky=-1)
                    record_call("skyseg_wait_worker_total_seconds", "skyseg_wait_worker_count", sky_started)
            if external_sky and not screening_sky_status_cacheable(sky_status):
                external_sky_failed.set()
            from valid_pixels import valid_pixel_mask
            detection_region = (semantic_sky if semantic_sky is not None else
                                valid_pixel_mask(current))
            if semantic_sky is not None:
                if sky_pixels is None:
                    sky_pixels = (cv2.countNonZero(semantic_sky)
                                  if semantic_sky.dtype == np.uint8 and semantic_sky.ndim == 2
                                  else np.count_nonzero(semantic_sky > 0))
                region_note = f"星空区域 {sky_pixels / semantic_sky.size:.0%}"
            else:
                region_note = "检测范围：有效整图（未限定天空）"
            if forward is not None:
                prediction = forward.result()
                if token.cancelled:
                    raise RuntimeError("analysis cancelled")
                filter_started = time.monotonic()
                detected = (detect_pretrained(current, detection_region, prediction=prediction)
                            if prediction is not None else None)
                timing("meteor_sky_filter", filter_started)
                return detection_region, region_note, detected, sky_status
            model_started = time.monotonic()
            dml_call = (meteor_expected and
                        getattr(inference_pool, "backend", None) == "DmlExecutionProvider")
            if dml_call:
                overlap_transition(meteor=1)
            try:
                detected = inference_pool.detect(current, detection_region)
            finally:
                if dml_call:
                    overlap_transition(meteor=-1)
                if meteor_expected:
                    record_call("meteor_model_call_worker_total_seconds", "meteor_model_call_worker_count", model_started)
            return detection_region, region_note, detected, sky_status

        def analyze_frame(
            index: int, frame_cache: OrderedDict[str, np.ndarray],
            preflight=None, precise: bool = False,
        ) -> ScreeningResult | None:
            if token.cancelled:
                return None
            path = files[index]
            current = frame_cache.get(str(path))
            if current is None:
                return None
            neighbor_indices = [
                other for other in range(max(0, index - 3), min(len(files), index + 4))
                if other != index
            ]
            neighbors = []
            for other in neighbor_indices:
                neighbor = frame_cache.get(str(files[other]))
                if neighbor is not None and neighbor.shape == current.shape:
                    neighbors.append(neighbor)
            if not neighbors:
                raise ValueError("至少需要一张相邻照片")
            from pretrained_detection import PretrainedTrails
            detection_region, region_note, pretrained, sky_status = (
                preflight.result() if preflight is not None else infer_frame(current)
            )
            if frame_probe is not None:
                frame_probe(path, precise, current, detection_region, region_note, sky_status, pretrained)

            sequence_ground = None
            tried_sequence = False
            chronological = sorted((*neighbor_indices, index))
            temporal_frames = [frame_cache.get(str(files[other])) for other in chronological]
            temporal_frames = [image if image is not None and image.shape == current.shape else None
                               for image in temporal_frames]
            temporal_center = chronological.index(index)
            capture_times = {}

            def capture_time(position):
                if position not in capture_times:
                    capture_times[position] = capture_sort_key(files[chronological[position]])[0]
                return capture_times[position]

            def measure_photo(line, background, before=None, after=None):
                nonlocal tried_sequence, sequence_ground
                from meteor_track_physics import measure_track, physical_penalty
                from sky_sequence import estimate_ground

                if not tried_sequence:
                    tried_sequence = True
                    if len(neighbors) >= 2 and sky_model_configured:
                        frames = [image for image in temporal_frames if image is not None]
                        semantic = detection_region if region_note.startswith("星空区域 ") else None
                        evidence = estimate_ground(frames, semantic_sky=semantic, maximum=640)
                        if evidence is not None:
                            sequence_ground = evidence.ground
                height, width = current.shape[:2]
                normalized = np.asarray(line, np.float32) / (max(1, width - 1), max(1, height - 1))
                appearances = temporal_frames if before is None and after is None else [before, current, after]
                center = temporal_center if appearances is temporal_frames else 1
                # Missing neighbors use the measured background internally.
                # Neither an absent exposure nor a proxy of a different size
                # represents a real time sample.
                evidence = measure_track(appearances, normalized.ravel(), background,
                                         current_index=center, ground=sequence_ground, rgb=True) or {}
                return evidence, physical_penalty(evidence, mode="photo")

            def with_sky_status(result: ScreeningResult) -> ScreeningResult:
                result._sky_status = sky_status
                if result.candidates and reference is not None:
                    for candidate in result.candidates:
                        evidence, loss = measure_photo((candidate.start, candidate.end), reference)
                        if candidate.score >= 58 and not candidate.manual and not candidate.label:
                            from photo_continuous_light import moving_warm_light

                            if moving_warm_light(temporal_frames, temporal_center, candidate.start,
                                                 candidate.end, capture_time):
                                evidence["moving_warm_light"] = 1
                        candidate.physical_evidence = {key: value for key, value in evidence.items()
                                                       if isinstance(value, (int, float))}
                        mostly_ground = evidence.get("ground_min", 0) >= .68
                        optical_conflict = (loss >= .65 and evidence.get("fixed_edge", 0.) >= .79
                                            and evidence.get("opposite_lobe", 0.) >= .50
                                            and evidence.get("wing_ratio", 0.) >= .23)
                        if loss and (mostly_ground or optical_conflict):
                            candidate.detection_score = candidate.score
                            adjustment = .60 if mostly_ground else .25
                            candidate.score = max(1, round(candidate.score * (1 - adjustment * loss)))
                    result.candidates.sort(key=lambda item: item.score, reverse=True)
                    result.score = result.candidates[0].score
                if (analysis_mode == WEAK_REVIEW_MODE and not precise
                        and not result.candidates and result.score == 0
                        and 0 < index < len(files) - 1):
                    before = frame_cache.get(str(files[index - 1]))
                    after = frame_cache.get(str(files[index + 1]))
                    if (before is not None and after is not None
                            and before.shape == current.shape == after.shape):
                        try:
                            from weak_proxy_review import analyze_three, compact_regions
                            detail = analyze_three(before, current, after, detection_region)
                            if detail["regions"]:
                                baseline = cv2.addWeighted(before, .5, after, .5, 0.)
                                for region in detail["regions"]:
                                    evidence, loss = measure_photo((region["start"], region["end"]),
                                                                   baseline, before, after)
                                    if evidence.get("ground_min", 0) >= .72:
                                        region["score"] *= 1 - .42 * loss
                                detail["regions"].sort(key=lambda region: region["score"], reverse=True)
                            result.weak_regions = compact_regions(detail["regions"])
                            result.weak_evaluated = True
                        except Exception as exc:
                            if log_warning is not None:
                                log_warning("弱迹差分复核已跳过单帧", exc)
                return result
            reference = None
            if pretrained is not None:
                trails, planes = pretrained, 0
                # The model can reject a frame without consulting temporal
                # pixels. Keep the full neighborhood decode/signatures for
                # checkpoint evidence, but avoid registering and stacking it.
                if not trails:
                    return with_sky_status(ScreeningResult(
                        str(path), [], 0, note=f"MetDetPy · {region_note}",
                        analysis_width=int(current.shape[1]),
                        analysis_height=int(current.shape[0]), sequence_index=index,
                    ))
            else:
                reference_started = time.monotonic()
                reference, displacement = temporal_reference(current, neighbors)
                timing("neighbor_reference", reference_started)
                trails, planes = detect_trails(
                    current, reference, ranked=True, valid_region=detection_region,
                )
            if isinstance(trails, PretrainedTrails):
                if reference is None:
                    reference_started = time.monotonic()
                    reference, displacement = temporal_reference(current, neighbors)
                    timing("neighbor_reference", reference_started)
                candidates = pretrained_screening_candidates(current, reference, trails)
                return with_sky_status(ScreeningResult(
                    str(path), candidates, candidates[0].score if candidates else 0,
                    note=f"MetDetPy · {region_note}",
                    analysis_width=int(current.shape[1]),
                    analysis_height=int(current.shape[0]), sequence_index=index,
                ))
            gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY).astype(np.float32)
            reference_gray = cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY).astype(np.float32)
            sky_distance = cv2.distanceTransform(detection_region, cv2.DIST_L2, 5)
            trails = [(a, b, rank) for a, b, rank in trails
                      if screening_sky_support_valid(sky_distance, a, b)
                      and not screening_ridge_shape(gray, a, b)['reject']]
            core_evidence = {}
            trails = merge_screening_proposals(
                trails, source_ridge_proposals(gray, reference_gray, detection_region, neighbors, sky_distance), core_evidence,
            )
            # Always retain the shared model's feature vector. It is used
            # only if the user explicitly labels this exact candidate.
            maps = prepare_ml_maps(current, reference) if trails else None
            measured = []
            # Geometry ranking is only a proposal stage. Classify every
            # bounded detector proposal (at most 72), otherwise a faint
            # meteor behind twelve strong cloud edges never reaches AI.
            for start, end, legacy_score in trails:
                score, features, classification_start, classification_end = classify_screening_proposal(
                    maps, start, end, legacy_score, model, core_evidence.get((start, end)),
                )
                measured.append((
                    int(np.clip(score, 0, 100)), start, end,
                    float(legacy_score), features, classification_start, classification_end,
                ))
            calibrated = calibrate_secondary_candidate_scores([
                (score, start, end, legacy_score)
                for score, start, end, legacy_score, _features, _classification_start, _classification_end in measured
            ])
            candidates = []
            for (score, start, end, legacy_score), measured_item in zip(calibrated, measured):
                features = measured_item[4]
                candidates.append(ScreeningCandidate(
                    start, end, int(np.clip(score, 0, 100)), legacy_score=float(legacy_score),
                    features=features.tolist(),
                    classification_start=measured_item[5], classification_end=measured_item[6],
                ))
            candidates.sort(key=lambda item: item.score, reverse=True)
            top = candidates[0].score if candidates else 0
            note_parts = [region_note]
            if displacement >= 1.2:
                note_parts.append(f"相邻星点配准 {displacement:.1f}px")
            note = "；".join(note_parts)
            return with_sky_status(ScreeningResult(
                str(path), candidates, top, planes, note=note,
                analysis_width=int(current.shape[1]),
                analysis_height=int(current.shape[0]),
                sequence_index=index,
            ))

        try:
            # OpenCV otherwise creates a full CPU-sized worker pool inside
            # every frame. Give each frame one OpenCV thread and parallelize
            # independent frames instead; this provides much higher batch
            # throughput and avoids severe nested-thread oversubscription.
            cv2.setNumThreads(1)
            with (
                # MSVC vcomp shares its default between threads. Hold its
                # baseline until both pools drain, so overlapping per-task
                # scopes cannot restore an unrestricted default mid-decode.
                # Per-task scopes still cover thread-local OpenMP builds.
                threadpool_limits(limits=1, user_api="openmp"),
                ThreadPoolExecutor(max_workers=decode_workers, thread_name_prefix="meteor-decode") as decoder,
                ThreadPoolExecutor(max_workers=min(
                    analysis_workers, max(2, getattr(sky_pool, "worker_count", 1) + 1)),
                    thread_name_prefix="meteor-infer") as preflight_executor,
                ThreadPoolExecutor(max_workers=analysis_workers, thread_name_prefix="meteor-analyze") as analyzer,
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="meteor-identity-window") as identity_pool,
            ):
                def neighborhood(index: int) -> list[int]:
                    return list(range(max(0, index - 3), min(len(files), index + 4)))

                def run_stage(indices: list[int], stage_cache: OrderedDict, loader, precise: bool) -> None:
                    """Bound queued work to one wave plus a small next-wave runway.

                    Each analysis receives an immutable neighborhood snapshot. Its
                    dependencies becoming ready starts work immediately; decoding
                    the next neighborhood overlaps the current analysis wave.
                    """
                    nonlocal first_preview, first_preview_index, shape, warmup_submitted
                    stage = "refine" if precise else "first_pass"
                    decode_pending = {}
                    # Several completed full-size RGB neighbors are resident
                    # during refinement. On a large RAW batch, extra native
                    # decoders add their temporary sensor/postprocess buffers
                    # on top of those snapshots and the SkySeg child models.
                    # Bound only that native overlap; proxy/JPEG work and all
                    # frame/model analysis retain their existing concurrency.
                    sky_children = getattr(sky_pool, "worker_count", 0) if precise else 0
                    raw_frames = raw_frame_count if sky_children >= 2 else 0
                    raw_decode_limit = screening_raw_refinement_decode_limit(
                        decode_workers,
                        raw_frames, sky_children,
                        available_memory=psutil.virtual_memory().available if raw_frames >= 16 else None,
                        available_commit=windows_available_commit_bytes() if raw_frames >= 16 else None,
                        job_memory_limit=windows_job_memory_limit_bytes() if raw_frames >= 16 else None,
                    )
                    if raw_frames >= 16:
                        cache_stats["raw_refine_decode_limit"] = raw_decode_limit
                    raw_decode_gate = (threading.BoundedSemaphore(raw_decode_limit)
                                       if raw_decode_limit < decode_workers else None)
                    # Carry only the next wave's model work across the wave
                    # boundary. Arrays remain owned by the existing stage LRU.
                    preflight_pending = {}
                    streamed_keys = key_window if not precise else None
                    cross_wave = (not streamed_keys and not precise and sky_pool is not None
                                  and getattr(inference_pool, "backend", None)
                                  == "DmlExecutionProvider")
                    unavailable = set(failed_paths)
                    completed = 0
                    total = len(indices)
                    if total and sky_pool is not None:
                        sky_pool.start()
                    reused_first = len(results_by_index)
                    refine_eligible = [str(files[index]) for index, result in results_by_index.items()
                                       if result.candidates or result.plane_count] if precise else []
                    refine_total = len(refine_eligible)
                    refined_before = sum(path in refined_paths for path in refine_eligible)
                    unseen = set(indices)
                    ordered = iter(indices)
                    file_indices = {str(path): index for index, path in enumerate(files)}

                    def take_wave(wave, limit=analysis_workers):
                        # Alternate viewport work with capture-order work so
                        # fast browsing cannot starve the rest of the sequence.
                        focus = file_indices.get(review_focus()) if review_focus and wave % 2 == 0 else None
                        nearby = (sorted(neighborhood(focus), key=lambda i: (abs(i - focus), i))
                                  if focus is not None else ())
                        chosen = [index for index in nearby if index in unseen][:limit]
                        unseen.difference_update(chosen)
                        while len(chosen) < limit and unseen:
                            index = next(ordered)
                            if index in unseen:
                                chosen.append(index)
                                unseen.remove(index)
                        return chosen

                    single_first = bool(streamed_keys and total)
                    group_starts = ([0, *range(1, total, analysis_workers)] if single_first
                                    else range(0, total, analysis_workers))
                    if stream:
                        core = take_wave(0, 1 if single_first else analysis_workers)
                    else:
                        core = indices[:analysis_workers]
                    identity_future = (identity_pool.submit(streamed_keys.resolve, core)
                                       if streamed_keys and core else None)
                    for wave, group_start in enumerate(group_starts):
                        if token.cancelled:
                            if identity_future is not None:
                                identity_future.cancel()
                            save_checkpoint(stage)
                            return
                        next_core = (take_wave(wave + 1) if stream
                                     else indices[group_start + analysis_workers:
                                                  group_start + analysis_workers * 2])
                        lookahead = (next_core if stream else
                                     indices[group_start + analysis_workers:
                                             group_start + analysis_workers + decode_workers])
                        if streamed_keys:
                            verified = identity_future.result()
                            for index, keys in verified.items():
                                incremental_keys[index] = keys
                            load_verified_checkpoint(core)
                            load_cached(core)
                            publish_reused(core)
                            identity_future = (identity_pool.submit(streamed_keys.resolve, next_core)
                                               if next_core else None)
                            core = [index for index in core if index not in results_by_index
                                    and str(files[index]) not in failed_paths]
                            if not core:
                                core = next_core
                                continue
                        # Keep at most two pending frames per SkySeg child;
                        # one child still benefits from filling the wave gap.
                        runway = 2 if getattr(sky_pool, "worker_count", 1) == 1 else 6
                        prefetch = lookahead[:runway] if cross_wave else []
                        preflight_targets = set(core + prefetch)
                        required = sorted({other for index in core + lookahead
                                           for other in neighborhood(index)})
                        pinned = {str(files[other]) for other in required}
                        # No worker reads this mutable LRU: snapshots below own
                        # their arrays until the analysis has actually finished.
                        for path_text in list(stage_cache):
                            if path_text not in pinned:
                                stage_cache.pop(path_text, None)
                        for other in required:
                            path_text = str(files[other])
                            if (path_text not in stage_cache and path_text not in unavailable
                                    and other not in decode_pending):
                                gate = (raw_decode_gate if files[other].suffix.lower() in RAW_SUFFIXES
                                        else None)
                                decode_pending[other] = decoder.submit(timed_decode, loader, other, gate)
                        prepare_model = getattr(inference_pool, "prepare", None)
                        if not warmup_submitted and prepare_model is not None:
                            analyzer.submit(prepare_model)
                            warmup_submitted = True
                        remaining = set(core)
                        core_set = set(core)
                        core_submitted = set()
                        running = {}
                        failures = []
                        def start_preflight(index: int) -> None:
                            # Inference needs only the current frame. Start
                            # it while later RAW neighbors are still decoding.
                            if (token.cancelled or index not in preflight_targets
                                    or (index in prefetch and len(core_submitted) != len(core))):
                                return
                            if index in preflight_pending:
                                if index in core_set:
                                    core_submitted.add(index)
                                return
                            current = stage_cache.get(str(files[index]))
                            if current is not None:
                                preflight_pending[index] = preflight_executor.submit(infer_frame, current)
                                if index in core_set:
                                    core_submitted.add(index)

                        for index in core + prefetch:
                            start_preflight(index)

                        def inputs_for(index: int) -> dict[str, str]:
                            return {str(files[other]): frame_signatures.get(str(files[other]), "")
                                    if str(files[other]) in stage_cache else ""
                                    for other in neighborhood(index)}

                        def commit(index: int, result, evidence: dict[str, str]) -> None:
                            nonlocal first_preview, first_preview_index, shape, completed
                            if result is not None:
                                if key_window and not current_neighborhood(index):
                                    raise ValueError("素材在分析过程中发生变化，请重新运行分析")
                                if precise and index in results_by_index:
                                    _retain_proxy_only_candidates(results_by_index[index], result)
                                results_by_index[index] = result
                                if precise:
                                    refined_paths.add(str(files[index]))
                                    refine_errors.pop(str(files[index]), None)
                                else:
                                    first_pass_inputs[str(files[index])] = evidence
                                    shape = stage_cache[str(files[index])].shape[:2]
                                    result.analysis_height, result.analysis_width = map(int, shape)
                                    if index < first_preview_index:
                                        first_preview = stage_cache[str(files[index])]
                                        first_preview_index = index
                                if not (precise and first_pass_inputs.get(str(files[index])) == evidence):
                                    cache_stats[f"{stage}_computed"] += 1
                                if (str(files[index]) not in analysis_errors
                                        and str(files[index]) not in refine_errors):
                                    store_raw(index, stage, result)
                                publish(stage, (index,))
                            completed += 1
                            if precise:
                                refined_done = min(refine_total, refined_before + completed)
                                progress = 72.0 + 27.5 * (refined_done / refine_total if refine_total else 1.0)
                                label = (f"{source.name} · 精查总进度 {refined_done}/{refine_total}"
                                         f" · 本轮 {completed}/{total}")
                            else:
                                processed = min(len(files), len(results_by_index) + len(failed_paths))
                                span = 68.0 if analysis_mode in STANDARD_ANALYSIS_MODES else 95.5
                                progress = 4.0 + processed / len(files) * span
                                stage_name = "首轮总进度" if analysis_mode in STANDARD_ANALYSIS_MODES else "总进度"
                                label = (f"{source.name} · {stage_name} {processed}/{len(files)}"
                                         + (f" · 续扫 {completed}/{total} · 已复用 {reused_first}"
                                            if reused_first else "")
                                         + (f" · 读取失败 {len(failed_paths)}" if failed_paths else ""))
                            emit((
                                "analysis_progress", generation, source_signature, min(99.5, progress),
                                label,
                            ))

                        while remaining or running or failures:
                            if token.cancelled:
                                if sky_pool is not None:
                                    sky_pool.abort()
                                # Running analyses can finish valid results. Commit
                                # these before saving, while cancelling queued work.
                                for future in decode_pending.values():
                                    future.cancel()
                                for future in running:
                                    future.cancel()
                                for future in preflight_pending.values():
                                    future.cancel()
                                for future in as_completed(running):
                                    index, snapshot, evidence = running[future]
                                    if future.cancelled():
                                        continue
                                    try:
                                        result = future.result()
                                    except Exception:
                                        continue
                                    if result is not None:
                                        commit(index, result, evidence)
                                save_checkpoint(stage)
                                return
                            # Pause new analyses after a native failure until
                            # its parallel wave drains, then retry synchronously.
                            if not failures:
                                for index in (index for index in core if index in remaining):
                                    neighbors = neighborhood(index)
                                    if any(other in decode_pending for other in neighbors):
                                        continue
                                    preflight = preflight_pending.get(index)
                                    if preflight is not None and not preflight.done():
                                        continue
                                    remaining.remove(index)
                                    path_text = str(files[index])
                                    evidence = inputs_for(index)
                                    if path_text not in stage_cache or (precise and not all(evidence.values())):
                                        if precise:
                                            refine_errors[path_text] = "原始素材或相邻帧读取失败；保留首轮结果，待重新复核"
                                        commit(index, None, evidence)
                                        continue
                                    if precise and first_pass_inputs.get(path_text) == evidence:
                                        # Exact pixels for current AND all temporal
                                        # inputs are identical; preserve the result.
                                        commit(index, results_by_index[index], evidence)
                                        continue
                                    snapshot = {str(files[other]): stage_cache[str(files[other])]
                                                for other in neighbors if str(files[other]) in stage_cache}
                                    running[analyzer.submit(
                                        analyze_frame, index, snapshot,
                                        preflight_pending.pop(index, None), precise,
                                    )] = (index, snapshot, evidence)
                            if failures and not running:
                                for index, snapshot, evidence, first_error in failures:
                                    if token.cancelled:
                                        break
                                    try:
                                        result = analyze_frame(index, snapshot, precise=precise)
                                    except Exception as retry_error:
                                        path_text = str(files[index])
                                        message = (f"首次：{type(first_error).__name__}: {first_error}\n"
                                                   f"串行重试：{type(retry_error).__name__}: {retry_error}")
                                        if precise:
                                            refine_errors[path_text] = message
                                            result = None
                                        else:
                                            analysis_errors[path_text] = message
                                            result = ScreeningResult(
                                                path_text, [], 100, 0,
                                                note="OpenCV 分析失败；已默认保留，必须人工复核",
                                                sequence_index=index,
                                            )
                                    commit(index, result, evidence)
                                failures.clear()
                                continue
                            pending = (list(running) + list(decode_pending.values())
                                       + [future for future in preflight_pending.values()
                                          if not future.done()])
                            if not pending:
                                break
                            done, _ = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                            for other, future in list(decode_pending.items()):
                                if future not in done:
                                    continue
                                del decode_pending[other]
                                path_text = str(files[other])
                                try:
                                    image = future.result()
                                except Exception as exc:
                                    unavailable.add(path_text)
                                    if precise:
                                        refine_errors[path_text] = f"{type(exc).__name__}: {exc}"
                                    else:
                                        failed_paths.add(path_text)
                                        decode_errors.append((path_text, f"{type(exc).__name__}: {exc}"))
                                    continue
                                analysis_image = image.view()
                                analysis_image.setflags(write=False)
                                cache_stats[f"{stage}_decoded"] += 1
                                stage_cache[path_text] = analysis_image
                                frame_signatures[path_text] = screening_frame_signature(analysis_image)
                                if other in preflight_targets:
                                    start_preflight(other)
                                if precise:
                                    refine_errors.pop(path_text, None)
                                if not precise and (
                                    analysis_mode == "最高精度" or
                                    (files[other].suffix.lower() not in RAW_SUFFIXES
                                     and proxy_files[other] == files[other])
                                ):
                                    original_inputs.add(path_text)
                            if len(core_submitted) == len(core):
                                for index in prefetch:
                                    start_preflight(index)
                            for future in list(running):
                                if future not in done:
                                    continue
                                index, snapshot, evidence = running.pop(future)
                                try:
                                    result = future.result()
                                except Exception as exc:
                                    failures.append((index, snapshot, evidence, exc))
                                    continue
                                commit(index, result, evidence)
                        save_checkpoint(stage, force=(group_start == 0 or group_start + analysis_workers >= total))
                        # A precise shortcut or a failed neighborhood may
                        # never consume its current-frame future. Do not keep
                        # such masks/trails past this wave; only the next
                        # first-pass runway may survive.
                        for index, future in list(preflight_pending.items()):
                            if index not in prefetch:
                                future.cancel()
                                del preflight_pending[index]
                        if token.cancelled:
                            for future in decode_pending.values():
                                future.cancel()
                            for future in preflight_pending.values():
                                future.cancel()
                            if sky_pool is not None:
                                sky_pool.abort()
                            return
                        core = next_core
                    # Only the limited runway can still be pending here.
                    for future in decode_pending.values():
                        future.cancel()
                    for future in preflight_pending.values():
                        future.cancel()

                if restoring_checkpoint:
                    # Recover complete frame evidence before scheduling decode. A
                    # narrow lookahead can otherwise decode already settled RAWs
                    # while their saved keys are still waiting for verification.
                    saved_indices = [index for index, path in enumerate(files)
                                     if checkpoint_frames[index] and (str(path) in checkpoint_results
                                                                      or str(path) in checkpoint_decode_errors)]
                    for offset in range(0, len(saved_indices), 16):
                        batch = saved_indices[offset:offset + 16]
                        for index, keys in key_window.resolve(batch).items():
                            incremental_keys[index] = keys
                        load_verified_checkpoint(batch)
                        publish_reused(batch)
                        if token.cancelled:
                            return
                    if token.cancelled:
                        return
                    restoring_checkpoint = False
                    processed = len(results_by_index) + len(failed_paths)
                    if processed:
                        saved_shape = checkpoint.get("image_shape", ())
                        if len(saved_shape) == 2:
                            shape = tuple(max(1, int(value)) for value in saved_shape)
                        if processed == len(files):
                            checkpoint_stage = str(checkpoint.get("stage", "first_pass"))
                        resume_progress = (99.5 if checkpoint_stage == "completed" else
                                           72.0 if checkpoint_stage == "refine" else
                                           4.0 + processed / len(files) * (
                                               68.0 if analysis_mode in STANDARD_ANALYSIS_MODES else 95.5))
                        emit(("analysis_progress", generation, source_signature, resume_progress,
                              f"{source.name} · 总进度 {processed}/{len(files)}"
                              f" · 已从断点恢复 {len(results_by_index)} 张"))

                if checkpoint_stage not in {"refine", "completed"}:
                    active_checkpoint_stage = "first_pass"
                    stage_started = time.monotonic()
                    run_stage([
                        index for index in range(len(files))
                        if index not in results_by_index and str(files[index]) not in failed_paths
                    ], cache, load_first_pass, False)
                    timings["first_pass_wall_seconds"] = time.monotonic() - stage_started
                if token.cancelled:
                    return
                if analysis_mode in STANDARD_ANALYSIS_MODES and checkpoint_stage != "completed":
                    active_checkpoint_stage = "refine"
                    candidate_indices = [
                        index for index, result in sorted(results_by_index.items())
                        if (result.candidates or result.plane_count)
                        and str(files[index]) not in refined_paths
                    ]
                    # The original decoder and proxy decoder coincide for these
                    # inputs. All relevant frames must have that source evidence;
                    # a neighboring RAW/proxy prevents this shortcut.
                    duplicate_indices = [
                        index for index in candidate_indices
                        if first_pass_inputs.get(str(files[index]))
                        and all(digest and path in original_inputs
                                for path, digest in first_pass_inputs[str(files[index])].items())
                    ]
                    for index in duplicate_indices:
                        refined_paths.add(str(files[index]))
                        refine_errors.pop(str(files[index]), None)
                        store_raw(index, "refine", results_by_index[index])
                    publish("refine", duplicate_indices)
                    candidate_indices = [index for index in candidate_indices if index not in duplicate_indices]
                    refine_eligible = [str(files[index]) for index, result in results_by_index.items()
                                       if result.candidates or result.plane_count]
                    refined_count = sum(path in refined_paths for path in refine_eligible)
                    refine_total = len(refine_eligible)
                    save_checkpoint("refine")
                    emit((
                        "analysis_progress", generation, source_signature,
                        72.0 + 27.5 * (refined_count / refine_total if refine_total else 1.0),
                        (f"{source.name} · 精查总进度 {refined_count}/{refine_total}"
                         f" · 待处理 {len(candidate_indices)}"
                         + (f" · 相同输入复用 {len(duplicate_indices)}" if duplicate_indices else ""))
                        if refine_total else f"{source.name} · 首轮完成 · 无需精查",
                    ))
                    # Reuse original first-pass pixels that are still resident.
                    precise_cache = OrderedDict((path, image) for path, image in cache.items()
                                                if path in original_inputs)
                    def load_precise(index: int) -> np.ndarray:
                        return screening_preview(files[index])
                    stage_started = time.monotonic()
                    run_stage(candidate_indices, precise_cache, load_precise, True)
                    timings["refine_wall_seconds"] = time.monotonic() - stage_started
                    if token.cancelled:
                        return
        finally:
            if (token.cancelled and getattr(token, "pause_requested", False) and not restoring_checkpoint
                    and not last_checkpoint_paused):
                # This worker has passed full input identity verification. Its
                # own final snapshot records an explicit user pause; an older
                # checkpoint is never relabeled during discovery or hashing.
                try:
                    save_checkpoint(active_checkpoint_stage)
                except Exception as exc:
                    if log_warning is not None:
                        log_warning("暂停筛选分析时保存断点失败", exc)
            if forward_executor is not None:
                forward_executor.shutdown(wait=True, cancel_futures=token.cancelled)
            if sky_pool is not None:
                sky_pool.close(cancel=token.cancelled)
            release_model = getattr(inference_pool, "release", None)
            if release_model is not None:
                release_model()
            cv2.setNumThreads(previous_cv_threads)
        if key_window is not None:
            timings["source_identity_wall_seconds"] = key_window.seconds
            cache_stats["identity_seconds"] = round(key_window.seconds, 3)
            cache_stats["identity_overlaps_analysis"] = True
        results = [
            results_by_index[index] for index in sorted(results_by_index)
        ]
        while len(cache) > 12:
            cache.popitem(last=False)
        trim_array_cache(cache, cache_budget)
        if len(results) < 3:
            raise ValueError(
                f"可读取的连续照片不足 3 张；发现 {len(files)} 个素材，"
                f"其中 {len(decode_errors)} 个无法读取"
            )
        first_index = min(results_by_index)
        first_path = results_by_index[first_index].path
        if first_path not in cache and not token.cancelled and not stream:
            if first_preview is None or first_preview_index != first_index:
                # A resumed checkpoint may not have decoded this frame in
                # the current run. In a fresh run commit() already retains
                # its pixels even if the bounded stage LRU evicts them.
                try:
                    first_preview = load_first_pass(first_index)
                    shape = first_preview.shape[:2]
                except Exception:
                    first_preview = None
            if first_preview is not None:
                cache[first_path] = first_preview
        # Whole-sequence geometry must not change when a warm run decodes only
        # its first display frame. Select the final readable capture in order.
        final_result = results[-1] if results else None
        if final_result is not None and final_result.analysis_height > 0 and final_result.analysis_width > 0:
            shape = (final_result.analysis_height, final_result.analysis_width)
        pending_refinement = bool(refine_errors) and analysis_mode in STANDARD_ANALYSIS_MODES
        if pending_refinement:
            # Temporal cleanup removes tracks. Preserve the unfiltered
            # neighbor evidence for a later retry of failed precise frames.
            save_checkpoint("refine")
        if not pending_refinement:
            save_checkpoint("completed")
        if any(source_state(path) != state for path, state in initial_source_states.items()):
            raise ValueError("素材在分析过程中发生变化，请重新运行分析")
        mark_temporal_repeats(results, shape)
        publish("temporal", sorted(results_by_index))
        if analysis_mode == WEAK_REVIEW_MODE:
            from weak_proxy_review import rank_short_summaries
            summaries = [[] for _ in files]
            image_shapes = [
                (results_by_index[index].analysis_height, results_by_index[index].analysis_width)
                if index in results_by_index else (0, 0)
                for index in range(len(files))
            ]
            eligible = set()
            for index in range(1, len(files) - 1):
                item = results_by_index.get(index)
                if item is None or item.candidates or item.score or item.plane_count:
                    continue
                path_text = str(files[index])
                if (path_text in refined_paths or path_text in failed_paths
                        or path_text in analysis_errors or path_text in refine_errors):
                    continue
                # This marker was set only while the original first-pass
                # proxy and both immediate proxy neighbors had equal shapes.
                # A later RAW refinement can change a neighbor's result size.
                if not item.weak_evaluated or min(image_shapes[index]) <= 0:
                    continue
                eligible.add(index)
                summaries[index] = item.weak_regions
            ranked_weak = rank_short_summaries(summaries, eligible, image_shapes)
            cache_stats["weak_review_eligible"] = len(eligible)
            cache_stats["weak_review_count"] = 0
            for selected in ranked_weak["selected"]:
                index = selected["index"]
                item = results_by_index[index]
                proposal = selected["proposal"]
                frame_shape = image_shapes[index]
                bounds = (frame_shape[1] - 1, frame_shape[0] - 1)
                a = tuple(int(np.clip(round(value), 0, bound))
                          for value, bound in zip(proposal["start"], bounds))
                b = tuple(int(np.clip(round(value), 0, bound))
                          for value, bound in zip(proposal["end"], bounds))
                if np.hypot(b[0] - a[0], b[1] - a[1]) < 8:
                    continue
                item.candidates.append(ScreeningCandidate(
                    a, b, 0, temporal_status="weak_review"))
                item.note += "；代理差分短线待核，未经原片精查"
                cache_stats["weak_review_count"] += 1
            timings["weak_review_rank_seconds"] = ranked_weak["scan_seconds"]
            for item in results:
                item.weak_regions.clear()
                item.weak_evaluated = False
            publish("weak_review", sorted(results_by_index))
        if any(source_state(path) != state for path, state in initial_source_states.items()):
            raise ValueError("素材在分析过程中发生变化，请重新运行分析")
        # The UI selects the first result after completion. Keep that proxy
        # ready so completion cannot synchronously decode a large RAW/TIFF
        # on the Tk thread after a long analysis.
        if first_path not in cache and first_preview is not None and not token.cancelled:
            cache[first_path] = first_preview
            cache.move_to_end(first_path)
            trim_array_cache(cache, cache_budget)
        if not token.cancelled:
            if disk_cache is not None:
                cache_stats["memory_bytes"] = disk_cache.screening_memory_stats()["bytes"]
            cache_stats["sky_process_jobs"] = sky_pool.tasks_completed if sky_pool is not None else 0
            cache_stats["sky_process_workers"] = getattr(sky_pool, "worker_count", 1) if sky_pool is not None else 0
            model_stats_after = screening_inference_cache_stats()
            for name in ("hits", "misses", "forwards"):
                cache_stats[f"model_{name}"] = max(
                    0, model_stats_after.get(name, 0) - model_stats_before.get(name, 0))
            emit((
                "analysis_finished", generation, source_signature,
                results, cache, decode_errors, {
                    "analysis_mode": analysis_mode,
                    "meteor_backend": getattr(inference_pool, "backend", "pending"),
                    "parallel_models": forward_executor is not None,
                    "paired_count": sum(
                        source_item.proxy_path != source_item.path for source_item in sources
                    ),
                    "refined_count": len(refined_paths),
                    "analysis_errors": list(analysis_errors.items()),
                    "refine_errors": list(refine_errors.items()),
                    "incremental_cache": cache_stats,
                    "timings": {
                        **{name: round(value, 6) if isinstance(value, float) else value
                           for name, value in timings.items()},
                        "elapsed_seconds": round(time.monotonic() - analysis_started, 6),
                        "parallel_worker_totals_overlap": True,
                        "stage_wall_includes_checkpoint": True,
                    },
                },
            ))
    except Exception as exc:
        import traceback
        if not token.cancelled:
            emit((
                "analysis_error", generation, source_signature, str(exc), traceback.format_exc()
            ))




# Keep the historical backend names visible from meteor_screening.
__all__ = [name for name in globals() if not name.startswith('__')]
