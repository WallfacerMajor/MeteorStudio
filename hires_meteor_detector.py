"""Run a full-resolution optical detector on overlapping original-size photo regions."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from hashlib import file_digest
import json
import math
from pathlib import Path

import cv2
import numpy as np


SIZE = 1024
STRIDE = 4
GRID = SIZE // STRIDE
SCORE_OUTPUT = "heatmap_geometry"
INPUT_NAME = "image"
DEFAULT_THRESHOLD = .30
BACKEND_CAPTIONS = {"CPUExecutionProvider": "CPU", "DmlExecutionProvider": "GPU（DirectML）",
                    "CUDAExecutionProvider": "GPU（CUDA）"}


@dataclass(frozen=True)
class View:
    left: int
    top: int
    right: int
    bottom: int
    tier: str

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top


@dataclass(frozen=True)
class Box:
    xyxy: tuple[float, float, float, float]
    score: float
    view: str
    edge_clearance: float


@dataclass(frozen=True)
class PhotoReviewResult:
    width: int
    height: int
    boxes: tuple[Box, ...]
    backend: str
    views: dict[str, int]
    provider_view_counts: dict[str, int]

    def normalized_boxes(self) -> np.ndarray:
        return np.asarray([
            [x0 / self.width, y0 / self.height, x1 / self.width, y1 / self.height, box.score]
            for box in self.boxes for x0, y0, x1, y1 in (box.xyxy,)
        ], dtype=np.float64).reshape(-1, 5)


def model_threshold(model_path: Path, override: float | None = None) -> float:
    """Respect an optional training-selected score cut stored beside the model."""
    if override is None:
        sidecar = model_path.with_suffix(".review.json")
        if sidecar.is_file():
            data = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("高分模型复核设置需为 JSON 对象")
            override = data.get("score_threshold")
        else:
            metrics = model_path.with_name("metrics.json")
            if metrics.is_file():
                data = json.loads(metrics.read_text(encoding="utf-8-sig"))
                validation = data.get("validation", {}) if isinstance(data, dict) else {}
                if isinstance(validation, dict) and "cutoff" in validation:
                    expected = data.get("model_sha256")
                    if isinstance(expected, str):
                        with model_path.open("rb") as handle:
                            if file_digest(handle, "sha256").hexdigest() == expected:
                                override = validation["cutoff"]
                    else:
                        override = validation["cutoff"]
    threshold = DEFAULT_THRESHOLD if override is None else override
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not .001 <= threshold < 1.):
        raise ValueError("高分模型阈值须在 0.001 至 1 之间")
    return float(threshold)


def _starts(length: int, patch: int, overlap: float) -> tuple[int, ...]:
    if length <= patch:
        return (0,)
    step = max(1, round(patch * (1. - overlap)))
    divisions = math.ceil((length - patch) / step)
    return tuple(round(index * (length - patch) / divisions) for index in range(divisions + 1))


def photo_views(width: int, height: int, *, survey: bool,
                tracks=(), overlap: float = .24) -> tuple[View, ...]:
    """Include a whole view, wide tiles, native tiles, and optional track ROIs."""
    if min(width, height) < 2:
        raise ValueError("照片尺寸过小")
    whole = View(0, 0, width, height, "full")
    views = [whole]
    seen = {(0, 0, width, height)}

    def add(left, top, right, bottom, tier):
        bounds = (left, top, right, bottom)
        if bounds not in seen:
            seen.add(bounds)
            views.append(View(*bounds, tier))

    if survey:
        for patch, tier in ((2 * SIZE, "wide"), (SIZE, "native")):
            for top, left in product(_starts(height, patch, overlap), _starts(width, patch, overlap)):
                add(left, top, min(width, left + patch), min(height, top + patch), tier)

    for start, end in tracks:
        points = np.asarray((start, end), dtype=np.float64) * (width, height)
        if points.shape != (2, 2) or not np.isfinite(points).all():
            continue
        extent = float(np.max(np.abs(points[1] - points[0])))
        if extent <= 0 or extent > SIZE:
            continue
        # Small source track ROIs obtain more model pixels than a full frame,
        # while the native survey path retains the original source sampling.
        span = max(256, min(SIZE, round(extent * 4.)))
        center = points.mean(axis=0)
        left = max(0, min(width - span, round(center[0] - span / 2)))
        top = max(0, min(height - span, round(center[1] - span / 2)))
        add(left, top, min(width, left + span), min(height, top + span), "track")
    return tuple(views)


def _input_for_view(gray: np.ndarray, view: View, image: np.ndarray) -> tuple[int, int, int, int]:
    scale = SIZE / max(view.width, view.height)
    rw, rh = max(1, round(view.width * scale)), max(1, round(view.height * scale))
    x0, y0 = (SIZE - rw) // 2, (SIZE - rh) // 2
    pixels = gray[view.top:view.bottom, view.left:view.right]
    if (view.width, view.height) != (rw, rh):
        pixels = cv2.resize(pixels, (rw, rh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    if (rw, rh) != (SIZE, SIZE):
        image.fill(0.)
    content = image[0, :, y0:y0 + rh, x0:x0 + rw]
    np.multiply(pixels, np.float32(1. / 255.), out=content[0])
    content[1:] = content[0]
    return rw, rh, x0, y0


def _decode(raw: np.ndarray, view: View, layout: tuple[int, int, int, int],
            threshold: float, photo_width: int, photo_height: int) -> list[Box]:
    if raw.shape != (5, GRID, GRID) or not np.isfinite(raw).all():
        raise ValueError("高分模型输出尺寸或数值无效")
    rw, rh, x0, y0 = layout
    logits = raw[0]
    cutoff = math.log(threshold / (1. - threshold))
    local_max = cv2.dilate(logits, np.ones((3, 3), dtype=np.uint8))
    ys, xs = np.nonzero((logits >= cutoff) & (logits == local_max))
    strength = logits[ys, xs]
    if strength.size > 20:
        chosen = np.argpartition(strength, -20)[-20:]
        ys, xs, strength = ys[chosen], xs[chosen], strength[chosen]
    offsets = 1. / (1. + np.exp(-np.clip(raw[1:3, ys, xs].T, -30., 30.)))
    centers = (np.column_stack((xs, ys)) + offsets) * STRIDE
    sizes = STRIDE * np.exp(np.clip(raw[3:5, ys, xs].T, -1.4, math.log(SIZE / STRIDE)))
    scores = 1. / (1. + np.exp(-np.clip(strength, -30., 30.)))
    candidates = []
    for (cx, cy), (sx, sy), score in zip(centers, sizes, scores):
        if not x0 <= cx < x0 + rw or not y0 <= cy < y0 + rh:
            continue
        # Reject detections dominated by synthetic letterbox area.
        xlo, xhi = max(x0, cx - sx / 2.), min(x0 + rw, cx + sx / 2.)
        ylo, yhi = max(y0, cy - sy / 2.), min(y0 + rh, cy + sy / 2.)
        if (xhi - xlo) * (yhi - ylo) < .5 * sx * sy:
            continue
        xlo, xhi = (xlo - x0) * view.width / rw + view.left, (xhi - x0) * view.width / rw + view.left
        ylo, yhi = (ylo - y0) * view.height / rh + view.top, (yhi - y0) * view.height / rh + view.top
        if min(xhi - xlo, yhi - ylo) < 1.:
            continue
        gaps = (cx - sx / 2. - x0 if view.left else SIZE,
                cy - sy / 2. - y0 if view.top else SIZE,
                x0 + rw - cx - sx / 2. if view.right < photo_width else SIZE,
                y0 + rh - cy - sy / 2. if view.bottom < photo_height else SIZE)
        candidates.append(Box((float(xlo), float(ylo), float(xhi), float(yhi)), float(score),
                              view.tier, float(min(gaps))))
    return candidates


def _deduplicate(boxes: list[Box]) -> tuple[Box, ...]:
    """Suppress duplicate views only in source coordinates, without score inflation."""
    if not boxes:
        return ()
    # Prefer an unclipped region when two readings of the same object are close.
    ordered = sorted(boxes, key=lambda box: box.score - (.035 if box.edge_clearance < 6. else 0.),
                     reverse=True)
    coords = np.asarray([box.xyxy for box in ordered], dtype=np.float64)
    areas = np.prod(coords[:, 2:] - coords[:, :2], axis=1)
    centers = (coords[:, 2:] + coords[:, :2]) * .5
    extent = coords[:, 2:] - coords[:, :2]
    suppressed = np.zeros(len(ordered), dtype=bool)
    selected = []
    for i, candidate in enumerate(ordered):
        if suppressed[i]:
            continue
        selected.append(candidate)
        region = coords[i + 1:]
        overlap = np.maximum(0., np.minimum(coords[i, 2:], region[:, 2:])
                             - np.maximum(coords[i, :2], region[:, :2]))
        common = np.prod(overlap, axis=1)
        union = areas[i] + areas[i + 1:] - common
        contained = common / np.minimum(areas[i], areas[i + 1:])
        centered = np.all(np.abs(centers[i] - centers[i + 1:])
                          <= .28 * np.maximum(extent[i], extent[i + 1:]), axis=1)
        area_ratio = np.minimum(areas[i], areas[i + 1:]) / np.maximum(areas[i], areas[i + 1:])
        suppressed[i + 1:] |= (common / union >= .40) | (
            (contained >= .76) & centered & (area_ratio >= .26))
    return tuple(sorted(selected, key=lambda box: box.score, reverse=True))


class HighResolutionDetector:
    def __init__(self, model_path: Path, *, gpu: bool, threshold: float | None = None):
        from inference_runtime import enable_local_directml
        if gpu:
            enable_local_directml()
        import onnxruntime as ort

        self._ort = ort
        self._model_path = model_path
        self.threshold = model_threshold(model_path, threshold)
        self._cpu = "CPUExecutionProvider"
        providers = ort.get_available_providers()
        # The local Windows distribution generally ships DirectML. CUDA is
        # preferred when the installed runtime already provides it.
        accelerated = next((provider for provider in ("CUDAExecutionProvider", "DmlExecutionProvider")
                            if gpu and provider in providers), None)
        self.backend = self._cpu
        if accelerated is not None:
            try:
                self._session = self._open_session(accelerated)
                self.backend = self._session.get_providers()[0]
            except (RuntimeError, OSError, *self._provider_errors()):
                self._session = self._open_session(self._cpu)
        else:
            self._session = self._open_session(self._cpu)
        self._validate_model()

    def _provider_errors(self):
        errors = self._ort.capi.onnxruntime_pybind11_state
        return errors.Fail, errors.RuntimeException, errors.EPFail, errors.NotImplemented

    def _open_session(self, provider: str):
        options = self._ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        if provider == "DmlExecutionProvider":
            options.enable_mem_pattern = False
            options.execution_mode = self._ort.ExecutionMode.ORT_SEQUENTIAL
        providers = [provider, self._cpu] if provider != self._cpu else [self._cpu]
        session = self._ort.InferenceSession(str(self._model_path), sess_options=options, providers=providers)
        session.disable_fallback()
        return session

    def _validate_model(self):
        inputs, outputs = self._session.get_inputs(), self._session.get_outputs()
        if (len(inputs) != 1 or inputs[0].name != INPUT_NAME or inputs[0].type != "tensor(float)"
                or list(inputs[0].shape) != [1, 3, SIZE, SIZE] or len(outputs) != 1
                or outputs[0].name != SCORE_OUTPUT or outputs[0].type != "tensor(float)"
                or list(outputs[0].shape) != [1, 5, GRID, GRID]):
            raise ValueError("请选用高分辨率流星复核 ONNX（1024 像素）。")

    def _infer(self, image: np.ndarray) -> np.ndarray:
        try:
            return self._session.run([SCORE_OUTPUT], {INPUT_NAME: image})[0][0]
        except (RuntimeError, OSError, *self._provider_errors()):
            if self.backend == self._cpu:
                raise
            self._session = self._open_session(self._cpu)
            self.backend = self._cpu
            return self._session.run([SCORE_OUTPUT], {INPUT_NAME: image})[0][0]

    def predict(self, gray: np.ndarray, *, survey: bool = True, tracks=(),
                progress=None, stopped=None) -> PhotoReviewResult:
        height, width = gray.shape
        if gray.dtype != np.uint8:
            raise ValueError("高分模型需要原尺寸 8 位灰度像素")
        views = photo_views(width, height, survey=survey, tracks=tracks)
        boxes = []
        tensor = np.empty((1, 3, SIZE, SIZE), dtype=np.float32)
        view_counts: dict[str, int] = {}
        provider_views: dict[str, int] = {}
        for index, view in enumerate(views, 1):
            if stopped is not None and stopped():
                raise InterruptedError("已取消高分补查")
            layout = _input_for_view(gray, view, tensor)
            raw = self._infer(tensor)
            boxes.extend(_decode(raw, view, layout, self.threshold, width, height))
            view_counts[view.tier] = view_counts.get(view.tier, 0) + 1
            provider_views[self.backend] = provider_views.get(self.backend, 0) + 1
            if progress is not None:
                progress(index, len(views), BACKEND_CAPTIONS.get(self.backend, self.backend))
        return PhotoReviewResult(width, height, _deduplicate(boxes), self.backend, view_counts, provider_views)


def tracks_for_result(result) -> tuple:
    if result is None or not result.candidates:
        return ()
    if min(result.analysis_width, result.analysis_height) <= 1:
        raise ValueError("筛选结果缺少分析画幅")
    divisor = (result.analysis_width - 1, result.analysis_height - 1)
    return tuple(tuple(tuple(float(value / denominator) for value, denominator in zip(point, divisor))
                       for point in (candidate.start, candidate.end)) for candidate in result.candidates)


def read_full_photo(path: Path) -> np.ndarray:
    from meteor_screening_core import read_screening_image

    return read_screening_image(path, max_dimension=None)


def review_full_photo(detector: HighResolutionDetector, path: Path, result=None, *, survey=True,
                      progress=None, stopped=None) -> tuple[dict, np.ndarray]:
    """Return advisory matches in source coordinates and the actual decoded RGB."""
    from external_meteor_detector import candidate_support

    if stopped is not None and stopped():
        raise InterruptedError("已取消高分补查")
    rgb = read_full_photo(path)
    height, width = rgb.shape[:2]
    tracks = tracks_for_result(result)
    if tracks and abs(width * result.analysis_height / (height * result.analysis_width) - 1) > .02:
        raise ValueError("照片原尺寸与筛选分析画幅比例不符，无法匹配轨迹")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    detection = detector.predict(gray, survey=survey, tracks=tracks, progress=progress, stopped=stopped)
    boxes = detection.normalized_boxes()
    matched = []
    for index, (start, end) in enumerate(tracks):
        candidate = result.candidates[index]
        review = candidate_support(boxes, start, end)
        if review:
            review["view"] = "high_resolution"
        matched.append({"candidate_index": index, "screening_score": float(candidate.score),
                        "start": [float(v) for v in candidate.start], "end": [float(v) for v in candidate.end],
                        "vision_match": review})
    findings = []
    for index, box in enumerate(boxes):
        if any(candidate_support(box[None, :], start, end) for start, end in tracks):
            continue
        findings.append({"box_xyxy": box[:4].tolist(), "source_box_xyxy": list(detection.boxes[index].xyxy),
                         "detector_score": float(box[4]), "view": detection.boxes[index].view})
    return {"path": str(path), "source_width": width, "source_height": height, "backend": detection.backend,
            "views": detection.views, "provider_view_counts": detection.provider_view_counts,
            "candidates": matched, "unmatched_boxes": findings}, rgb
