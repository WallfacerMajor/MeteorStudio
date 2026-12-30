from __future__ import annotations

import json
import math
import os
import copy
import queue
import subprocess
import tempfile
import threading
import time
import traceback
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from background_tasks import (
    BackgroundTaskScheduler, CancellationToken, TaskCancelledError,
)
from video_intervals import (
    VideoInterval, source_positions,
    validate_intervals,
)
from video_retime_prefetch import RetimePrefetchCapture, worth_prefetching
from video_playback_plan import (
    build_playback_plan, same_clip_bounds, same_screen_duration, same_screen_schedule,
)


VIDEO_PROJECT_VERSION = 3
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv"}
INPUT_MODES = {
    "仅视频（前后帧估算背景）": "single",
    "流星视频＋干净参考视频": "clean_video",
}
EFFECT_MODES = ("延长并淡出", "仅流星慢放", "慢放并淡出")
CURVE_MODES = ("匀速", "渐慢", "渐快", "S曲线", "自定义")
ENCODING_QUALITIES = ("匹配源视频（推荐）", "极高质量 CRF 12", "平衡文件 CRF 18")
PLAYBACK_MODES = ("原视频动态", "流星同屏播放")


@dataclass
class VideoStroke:
    points: list[list[float]]
    width: int
    feather: int
    erase: bool = False
    locked: bool = False
    auto_score: int | None = None
    frame_offset: int = 0


@dataclass
class VideoEvent:
    frame: int
    score: int
    lines: list[list[float]] = field(default_factory=list)
    strokes: list[VideoStroke] = field(default_factory=list)
    accepted: bool = False
    locked: bool = False
    decision: str = "auto"
    use_custom: bool = False
    effect_mode: str | None = None
    local_speed: float | None = None
    hold_seconds: float | None = None
    fade_seconds: float | None = None
    brightness: float | None = None
    mask_width: int | None = None
    mask_feather: int | None = None
    curve: str | None = None
    curve_start: float | None = None
    curve_mid: float | None = None
    curve_end: float | None = None
    track_evidence: list[dict] = field(default_factory=list)


@dataclass
class EventSettings:
    effect_mode: str
    local_speed: float
    hold_seconds: float
    fade_seconds: float
    brightness: float
    mask_width: int
    mask_feather: int
    curve: str
    curve_start: float
    curve_mid: float
    curve_end: float


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frames: int
    duration: float
    bitrate: int = 0


@dataclass
class ResidualLayer:
    frame: int
    x0: int
    y0: int
    x1: int
    y1: int
    residual: np.ndarray
    settings: EventSettings
    source_offset: int = 0
    live_background: tuple[float, float, float] | None = None


@dataclass
class EventClip:
    start_frame: int
    layers: list[ResidualLayer]
    settings: EventSettings
    native_removal_layers: list[ResidualLayer] | None = None
    margin_layers: list[ResidualLayer] | None = None
    track_index: int | None = None
    allow_boundary_clip: bool = False
    preview_native_tracks: tuple[EventClip, ...] = ()


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for index in range(2, 10000):
        candidate = path.with_name(f"{path.stem}_v{index}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"无法创建不重名的输出文件：{path}")


def probe_video(path: Path) -> VideoInfo:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"无法打开视频：{path}")
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    bitrate = max(0, round(float(capture.get(cv2.CAP_PROP_BITRATE)) * 1000.0))
    capture.release()
    if width <= 0 or height <= 0 or fps <= 0 or frames <= 0:
        raise ValueError("无法读取视频尺寸、帧率或帧数")
    return VideoInfo(width, height, fps, frames, frames / fps, bitrate)


def read_video_frame(path: Path, frame_index: int) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise ValueError(f"无法读取第 {frame_index} 帧")
    return frame


class _CachedFrameReader:
    """Read nearby source frames through one decoder with a small pixel cache."""

    def __init__(self, path: Path, capacity: int = 6):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            self.capture.release()
            raise ValueError(f"无法打开视频：{path}")
        self.next_index = 0
        self.capacity = capacity
        self.cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def read(self, frame_index: int) -> np.ndarray:
        frame_index = max(0, int(frame_index))
        cached = self.cache.get(frame_index)
        if cached is not None:
            self.cache.move_to_end(frame_index)
            return cached
        if frame_index != self.next_index:
            gap = frame_index - self.next_index
            if 0 < gap <= 4:
                for _ in range(gap):
                    if not self.capture.grab():
                        raise ValueError(f"无法读取第 {frame_index} 帧")
            else:
                self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        ok, frame = self.capture.read()
        if not ok:
            raise ValueError(f"无法读取第 {frame_index} 帧")
        self.next_index = frame_index + 1
        self.cache[frame_index] = frame
        if len(self.cache) > self.capacity:
            self.cache.popitem(last=False)
        return frame

    def close(self) -> None:
        self.capture.release()


def line_metrics(
    temporal: np.ndarray,
    spatial: np.ndarray,
    allowed: np.ndarray,
    raw: np.ndarray,
) -> tuple[float, float]:
    x1, y1, x2, y2 = (float(value) for value in raw)
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 8.0:
        return -1.0, length
    p1, p2 = (round(x1), round(y1)), (round(x2), round(y2))
    height, width = temporal.shape
    # Keep both round end caps and the antialiased fringe inside the ROI.
    pad = 8
    x0, y0 = max(0, min(p1[0], p2[0]) - pad), max(0, min(p1[1], p2[1]) - pad)
    xn, yn = min(width, max(p1[0], p2[0]) + pad + 1), min(height, max(p1[1], p2[1]) + pad + 1)
    if x0 >= xn or y0 >= yn:
        return -1.0, length
    roi = np.s_[y0:yn, x0:xn]
    temporal, spatial, allowed = temporal[roi], spatial[roi], allowed[roi]
    core = np.zeros(temporal.shape, dtype=np.uint8)
    wide = np.zeros_like(core)
    p1, p2 = (p1[0] - x0, p1[1] - y0), (p2[0] - x0, p2[1] - y0)
    cv2.line(core, p1, p2, 255, 3, cv2.LINE_AA)
    cv2.line(wide, p1, p2, 255, 11, cv2.LINE_AA)
    core_pixels = core > 32
    if not np.any(core_pixels) or float(np.mean(allowed[core_pixels])) < 0.92:
        return -1.0, length
    side_pixels = (wide > 32) & ~core_pixels & (allowed > 0)
    temporal_core = float(np.mean(temporal[core_pixels]))
    temporal_side = float(np.mean(temporal[side_pixels])) if np.any(side_pixels) else 0.0
    spatial_core = float(np.mean(spatial[core_pixels]))
    spatial_side = float(np.mean(spatial[side_pixels])) if np.any(side_pixels) else 0.0
    temporal_contrast = max(0.0, temporal_core - 0.40 * temporal_side)
    spatial_contrast = max(0.0, spatial_core - 0.55 * spatial_side)
    # A fixed bright edge can have a strong spatial response even when frame
    # differencing shows only codec noise. Require actual transient light.
    if (temporal_core < 4.0 or temporal_contrast < spatial_contrast * 0.25 or
            (temporal_side > temporal_core * .75 and spatial_side > spatial_core * .8)):
        return -1.0, length
    score = (temporal_contrast + spatial_contrast * 0.30) * math.sqrt(length)
    return score, length


def normalize_lsd_lines(lines: np.ndarray | None) -> np.ndarray:
    """Return OpenCV LSD output as N x 4 on every supported OpenCV build."""
    if lines is None:
        return np.empty((0, 4), dtype=np.float32)
    array = np.asarray(lines, dtype=np.float32)
    if array.size == 0 or array.size % 4:
        return np.empty((0, 4), dtype=np.float32)
    # OpenCV wheels have returned both (N, 1, 4) and (N, 4), depending on
    # platform/version.  A single segment may also arrive as a flat (4,) row.
    return array.reshape(-1, 4)


def frame_candidates(
    target: np.ndarray,
    background: np.ndarray,
    preview_scale: float,
    ignore_bottom_percent: float,
) -> list[tuple[float, list[float]]]:
    size = _proxy_size(target, preview_scale)
    return _score_candidate_proxies(_resize_proxy(target, size), _resize_proxy(background, size),
                                    ignore_bottom_percent)


def _proxy_size(frame: np.ndarray, scale: float) -> tuple[int, int]:
    height, width = frame.shape[:2]
    return max(320, round(width * scale)), max(240, round(height * scale))


def _resize_proxy(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if frame.shape[1::-1] == size:
        return frame
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _mean_video_frames(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    # Decoded frames are uint8. The exact sum of the half-weights is an
    # integer or half-integer. Moving it by a quarter makes OpenCV's
    # round-to-nearest yield floor((before + after) / 2) for every pixel.
    return cv2.addWeighted(before, .5, after, .5, -.25)


def _transient_candidate_regions(temporal: np.ndarray, floor: float = 4.) -> list[tuple[int, int, int, int]]:
    height, width = temporal.shape
    tile = 24
    active = (temporal >= floor).astype(np.uint8)
    neighbors = cv2.boxFilter(active, cv2.CV_16U, (5, 5), normalize=False)
    padded = np.pad((active > 0) & (neighbors >= 5), ((0, -height % tile), (0, -width % tile)))
    rows, columns = padded.shape[0] // tile, padded.shape[1] // tile
    occupied = padded.reshape(rows, tile, columns, tile).any(axis=(1, 3)).astype(np.uint8)
    occupied = cv2.dilate(occupied, np.ones((3, 3), dtype=np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(occupied, connectivity=8)
    regions = [(x * tile, y * tile, min(width, (x + w) * tile), min(height, (y + h) * tile))
               for x, y, w, h, _ in stats[1:].tolist()]
    if sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in regions) >= width * height * .70:
        return [(0, 0, width, height)]
    return regions


def _weak_line_evidence(temporal, spatial, raw, signed):
    a, b = raw.reshape(2, 2)
    vector = b - a
    length = float(np.linalg.norm(vector))
    if length < 9.:
        return 0., length
    normal = np.asarray((-vector[1], vector[0]), dtype=np.float32) / length
    centers = np.linspace(a, b, max(12, round(length)), dtype=np.float32)
    offsets = np.array((-7., -4., -1.2, 0., 1.2, 4., 7.), dtype=np.float32)
    points = centers[None, :, :] + offsets[:, None, None] * normal
    x, y = points[..., 0].copy(), points[..., 1].copy()
    values = cv2.remap(temporal, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    sides = np.maximum.reduce(values[[0, 1, 5, 6]], axis=0)
    contrast = values[2:5].max(axis=0) - sides
    faint = float(np.median(contrast))
    noise = float(np.median(np.abs(values[[0, 1, 5, 6]] - np.median(values[[0, 1, 5, 6]]))))
    threshold = max(1.15, noise * 3.5)
    if faint < threshold or float(np.mean(contrast >= threshold)) < .65:
        return 0., length
    light = cv2.remap(spatial, x[2:5], y[2:5], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    if float(np.median(light.max(axis=0))) < max(.85, faint * .35):
        return 0., length
    # A displaced edge leaves a parallel dark lobe next to the bright one.
    side_indices = [0, 1, 5, 6]
    side_delta = cv2.remap(signed, x[side_indices], y[side_indices], cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
    if float(np.max(np.mean(side_delta < -faint * .85, axis=1))) > .75:
        return 0., length
    return (faint * .75 + .25 * float(np.percentile(contrast, 80))) * math.sqrt(length), length


def _score_candidate_proxies(
    target_small: np.ndarray,
    background_small: np.ndarray,
    ignore_bottom_percent: float,
    detector=None,
    scene_sky=None,
) -> list[tuple[float, list[float]]]:
    preview_height, preview_width = target_small.shape[:2]
    delta = cv2.subtract(target_small, background_small, dtype=cv2.CV_32F)
    signed = cv2.transform(delta, np.array([[.114, .587, .299]], dtype=np.float32))
    temporal = np.maximum(0., signed)
    temporal = cv2.GaussianBlur(temporal, (0, 0), 0.7)
    ignored_rows = round(preview_height * np.clip(ignore_bottom_percent, 0.0, 80.0) / 100.0)
    allowed_rows = preview_height - ignored_rows
    if float(temporal[:allowed_rows].max()) < 1.15:
        return []
    gray = cv2.cvtColor(target_small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    spatial = np.maximum(0.0, gray - cv2.GaussianBlur(gray, (0, 0), 3.0))
    allowed = np.ones_like(gray, dtype=np.uint8)
    if ignored_rows:
        allowed[allowed_rows:] = 0
        temporal[allowed_rows:] = 0.0
        spatial[allowed_rows:] = 0.0
    if scene_sky is not None:
        ground = scene_sky == 0
        allowed[ground] = 0
        temporal[ground] = 0.0
        spatial[ground] = 0.0

    if detector is None:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    ranked: list[tuple[float, np.ndarray, float]] = []
    for x0, y0, x1, y1 in _transient_candidate_regions(temporal):
        local = np.uint8(np.clip(spatial[y0:y1, x0:x1] * 5.0, 0, 255))
        detected_lines = normalize_lsd_lines(detector.detect(local)[0])
        offset = np.array((x0, y0, x0, y0), dtype=np.float32)
        for raw in detected_lines + offset:
            score, length = line_metrics(temporal, spatial, allowed, raw)
            if score >= 25.0:
                ranked.append((score, raw, length))
    # An independent narrow ridge pass lets a weak transient compete even
    # when fixed stars and foreground dominate the luminance-only LSD image.
    ridge = temporal - cv2.GaussianBlur(temporal, (0, 0), 1.9)
    local_noise = cv2.blur(np.abs(ridge), (13, 13))
    for x0, y0, x1, y1 in _transient_candidate_regions(temporal, 1.20):
        roi = np.s_[y0:y1, x0:x1]
        enhanced = np.uint8(np.clip(ridge[roi] * 23. / np.maximum(.75, local_noise[roi] * 2.5), 0., 255.))
        ridge_lines = normalize_lsd_lines(detector.detect(enhanced)[0])
        offset = np.array((x0, y0, x0, y0), dtype=np.float32)
        for raw in ridge_lines + offset:
            score, length = _weak_line_evidence(temporal, spatial, raw, signed)
            if score > 0.:
                ranked.append((score, raw, length))
    ranked.sort(key=lambda item: item[0], reverse=True)

    selected: list[tuple[float, np.ndarray, float]] = []
    for score, line, length in ranked:
        if any(_same_refined_track(line, existing, (1., 1.)) for _, existing, _ in selected):
            continue
        selected.append((score, line, length))
        if len(selected) == 12:
            break

    result: list[tuple[float, list[float]]] = []
    for score, line, length in selected:
        x1, y1, x2, y2 = line
        dx, dy = x2 - x1, y2 - y1
        norm = max(1.0, math.hypot(dx, dy))
        extension = max(5.0, length * 0.25)
        ux, uy = dx / norm, dy / norm
        x1 -= ux * extension
        y1 -= uy * extension
        x2 += ux * extension
        y2 += uy * extension
        normalized = [
            float(np.clip(x1 / max(1, preview_width - 1), 0.0, 1.0)),
            float(np.clip(y1 / max(1, preview_height - 1), 0.0, 1.0)),
            float(np.clip(x2 / max(1, preview_width - 1), 0.0, 1.0)),
            float(np.clip(y2 / max(1, preview_height - 1), 0.0, 1.0)),
        ]
        result.append((score, normalized))
    return result


_REFINEMENT_FRAMES = 16
_GPU_REFINEMENT_FRAMES = 32


def refine_event_frames_with_pretrained(
    video_path: Path, clean_video_path: Path | None,
    raw_candidates: list[tuple[int, float, list[float]]],
    ignore_bottom_percent: float,
    proxies: dict[int, tuple[np.ndarray, np.ndarray]] | None = None,
    *, use_gpu: bool = True, progress=None, diagnostics: dict | None = None, sky=None,
    track_evidence: dict | None = None, track_neighbors: dict | None = None,
) -> list[tuple[int, float, list[float]]]:
    """Use the photo model on a bounded set of temporal event frames only."""
    if not raw_candidates:
        return raw_candidates
    from video_timelapse_detection import (TimelapseMeteorModel, TimelapseSkyMasks,
                                            conservative_sky_mask, line_near_sky)

    if progress:
        progress(92., "准备复核延时流星候选")
    model = TimelapseMeteorModel(use_gpu)
    diagnostics = {} if diagnostics is None else diagnostics
    strongest: dict[int, float] = {}
    per_frame: dict[int, list[tuple[float, list[float]]]] = {}
    for frame, score, _ in raw_candidates:
        strongest[frame] = max(score, strongest.get(frame, 0.0))
    for frame, score, line in raw_candidates:
        per_frame.setdefault(frame, []).append((score, line))
    budget = _GPU_REFINEMENT_FRAMES if model.model is not None else _REFINEMENT_FRAMES
    selected = sorted(strongest, key=strongest.get, reverse=True)[:budget]
    needs_decode = proxies is None or any(frame not in proxies for frame in selected)
    source = cv2.VideoCapture(str(video_path)) if needs_decode else None
    clean = cv2.VideoCapture(str(clean_video_path)) if needs_decode and clean_video_path else None
    sky = sky if sky is not None else TimelapseSkyMasks()
    reviewed = []

    def read_at(capture, frame):
        capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, image = capture.read()
        return image if ok else None

    try:
        for position, frame in enumerate(selected):
            if progress:
                progress(92. + 7. * position / len(selected), f"复核延时流星候选 {position + 1}/{len(selected)}")
            neighbors = None if track_neighbors is None else track_neighbors.get(frame)
            if proxies is not None and frame in proxies:
                current, reference = proxies[frame]
            else:
                target = read_at(source, frame)
                if target is None:
                    continue
                size = _proxy_size(target, min(1., 960. / max(target.shape[:2])))
                if clean is not None:
                    background = read_at(clean, frame)
                    if background is None:
                        continue
                    reference = _resize_proxy(background, size)
                else:
                    before, after = read_at(source, max(0, frame - 1)), read_at(source, frame + 1)
                    if before is None or after is None:
                        continue
                    neighbors = _resize_proxy(before, size), _resize_proxy(after, size)
                    reference = _mean_video_frames(*neighbors)
                current = _resize_proxy(target, size)
            size = current.shape[1::-1]
            rgb = cv2.cvtColor(current, cv2.COLOR_BGR2RGB)
            allowed = ((rgb.max(axis=2) > 1) * 255).astype(np.uint8)
            ignored = round(allowed.shape[0] * np.clip(ignore_bottom_percent, 0., 80.) / 100.)
            if ignored:
                allowed[-ignored:] = 0
            semantic = sky.mask(frame, current)
            if semantic is not None:
                allowed = cv2.bitwise_and(allowed, semantic)
                if frame not in sky.agreed and cv2.countNonZero(semantic) >= semantic.size * .1:
                    # Moving scenes get independent segmentation at review time.
                    conservative = conservative_sky_mask(semantic)
                    per_frame[frame] = [(score, line) for score, line in per_frame[frame]
                                        if line_near_sky(line, conservative)]
            trails = model.detect(rgb, allowed)
            if trails is not None:
                reviewed.append(frame)
            if trails is None or not trails:
                continue
            delta = current.astype(np.float32) - reference.astype(np.float32)
            temporal = np.maximum(0., delta[..., 0] * .114 + delta[..., 1] * .587 + delta[..., 2] * .299)
            temporal = cv2.GaussianBlur(temporal, (0, 0), .7)
            gray = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY).astype(np.float32)
            spatial = np.maximum(0., gray - cv2.GaussianBlur(gray, (0, 0), 3.))
            for start, end, model_score in trails:
                line = np.asarray((*start, *end), dtype=np.float32)
                evidence, _ = line_metrics(temporal, spatial, allowed, line)
                if evidence < 25.0:
                    continue
                normalized = [float(line[0] / max(1, size[0] - 1)), float(line[1] / max(1, size[1] - 1)),
                              float(line[2] / max(1, size[0] - 1)), float(line[3] / max(1, size[1] - 1))]
                rows = per_frame[frame]
                same = next((index for index, (_score, existing) in enumerate(rows)
                             if _same_refined_track(normalized, existing, size)), None)
                if same is None:
                    rows.append((evidence * (1 + .25 * model_score / 100.), normalized))
                    if track_evidence is not None:
                        _measure_timelapse_rows(track_evidence, frame, [(evidence, normalized)],
                                                current, reference, sky, neighbors)
                else:
                    old_score, old_line = rows[same]
                    rows[same] = (max(old_score, evidence) * (1 + .25 * model_score / 100.), old_line)
    finally:
        if source is not None:
            source.release()
        if clean is not None:
            clean.release()
    diagnostics.update(ai_reviewed_frames=sorted(reviewed), ai_target_frames=sorted(selected),
                       ai_backend=model.backend, ai_backends_used=sorted(model.used),
                       sky_consensus_frames=sorted(sky.reused), sky_inferred_frames=sorted(sky.inferred))
    if model.backend:
        from runtime_log import append_runtime_log

        used = "、".join("GPU（DirectML）" if backend == "DmlExecutionProvider" else "CPU"
                         for backend in sorted(model.used))
        append_runtime_log(f"延时流星复核 {len(reviewed)} 帧 · {used}")
    if progress and model.backend:
        backend = "GPU（DirectML）" if model.backend == "DmlExecutionProvider" else "CPU"
        progress(99., f"已用 {backend} 复核 {len(reviewed)} 帧")
    return [(frame, score, line) for frame, rows in per_frame.items() for score, line in rows]


def _measure_timelapse_rows(output, frame, rows, current, reference, sky, neighbors=None):
    from meteor_track_physics import measure_track

    ground_for = getattr(sky, "ground_for", None)
    ground = ground_for(frame) if ground_for is not None else None
    before, after = (reference, reference) if neighbors is None else neighbors
    temporal = [before if before is not None else reference, current,
                after if after is not None else reference]
    for _, line in rows:
        evidence = measure_track(temporal, line, reference, ground=ground)
        if evidence:
            output[frame, tuple(line)] = evidence


def _same_refined_track(first, second, size):
    a, b = np.asarray(first).reshape(2, 2) * size
    c, d = np.asarray(second).reshape(2, 2) * size
    direction, other = b - a, d - c
    length, other_length = np.linalg.norm(direction), np.linalg.norm(other)
    if min(length, other_length) < 1:
        return False
    axis = direction / length
    normal = np.array((-axis[1], axis[0]))
    if abs(float(np.dot(axis, other / other_length))) < .94:
        return False
    if abs(float(np.dot((c + d - a - b) * .5, normal))) > 6.:
        return False
    low, high = sorted((float(np.dot(c - a, axis)), float(np.dot(d - a, axis))))
    return low <= length + 8. and high >= -8.


def _nonstationary_candidates(candidates, size):
    """Reject near-identical line footprints that recur after a time gap."""
    width, height = size
    bins = {}
    locations = []
    for index, (frame, _score, line) in enumerate(candidates):
        pixels = np.asarray(line, np.float32).reshape(2, 2) * (width, height)
        center = pixels.mean(axis=0)
        cell = tuple(np.floor(center / 24.).astype(int))
        bins.setdefault((*cell, frame // 36), []).append((index, frame, pixels))
        locations.append((cell, pixels))
    repeated = set()
    for index, (cell, pixels) in enumerate(locations):
        frame = candidates[index][0]
        a, b = pixels
        length = np.linalg.norm(b - a)
        if length < 1.:
            continue
        axis = (b - a) / length
        normal = np.array((-axis[1], axis[0]))
        for dx, dy, dt in product((-1, 0, 1), repeat=3):
            key = (cell[0] + dx, cell[1] + dy, frame // 36 + dt)
            for other, other_frame, other_pixels in bins.get(key, ()):
                if other <= index or not 4 <= abs(frame - other_frame) <= 36:
                    continue
                c, d = other_pixels
                other_length = np.linalg.norm(d - c)
                if other_length < 1. or abs(float(np.dot(d - c, axis))) < other_length * .985:
                    continue
                if np.max(np.abs((other_pixels - a) @ normal)) > 4.:
                    continue
                low, high = sorted((float(np.dot(c - a, axis)), float(np.dot(d - a, axis))))
                if min(length, high) - max(0., low) >= min(length, other_length) * .68:
                    repeated.update((index, other))
    return [candidate for index, candidate in enumerate(candidates) if index not in repeated]


def _video_track_signature(line):
    x1, y1, x2, y2 = line
    angle = math.atan2(y2 - y1, x2 - x1) % math.pi
    return (round((x1 + x2) * 12), round((y1 + y2) * 9), round(angle / math.radians(15)))


def _video_frame_scores(candidates):
    counts = {}
    signatures = [_video_track_signature(line) for _frame, _score, line in candidates]
    for signature in signatures:
        counts[signature] = counts.get(signature, 0) + 1
    result: dict[int, list[tuple[float, list[float]]]] = {}
    for (frame, score, line), signature in zip(candidates, signatures):
        adjusted = score / (1.0 + 0.55 * math.sqrt(counts[signature] - 1))
        result.setdefault(frame, []).append((adjusted, line))
    return result


def _video_score_range(scores, before_recurrence_filter):
    low, high = (float(value) for value in np.percentile(scores, (35., 99.)))
    if len(before_recurrence_filter) > len(scores):
        # A smaller review list shouldn't let one unusually bright trail
        # raise the display scale for other equally supported meteors.
        high = min(high, float(np.percentile(before_recurrence_filter, 99.)))
    return low, max(1e-6, high - low)


def _timelapse_sky_ridge_weight(evidence):
    """Add modest support for a measured narrow positive trail in open sky."""
    ground = evidence.get("ground_probability")
    if (ground is not None and ground <= .08 and evidence.get("peak_delta", 0.) >= 8.
            and 0. < evidence.get("psf_fwhm_px", 0.) <= 3.
            and evidence.get("psf_axis_match", 0.) >= .95
            and evidence.get("fixed_edge", 1.) <= .20 and evidence.get("opposite_lobe", 1.) <= .15
            and evidence.get("near_wing_ratio", 1.) <= .12 and not evidence.get("red_green_switches")):
        return 1. + .06 * evidence.get("ridge_support", 0.)
    return 1.


class _TimelapseCandidateBuffer:
    def __init__(self, capacity, diagnostics, ignore_bottom):
        from video_timelapse_detection import TimelapseSkyMasks

        self.capacity = capacity
        self.diagnostics = diagnostics
        self.ignore_bottom = ignore_bottom
        self.sky = TimelapseSkyMasks()
        self.pending = {}
        self.pending_neighbors = {}
        self.candidates = []
        self.strongest = {}
        self.proxies = {}
        self.proxy_neighbors = {}
        self.track_evidence = {}
        self.physical_seconds = 0.
        self._detectors = threading.local()
        self.proxy_compatible = True
        available_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        self._pool = (ThreadPoolExecutor(max_workers=2, thread_name_prefix="timelapse-lsd")
                      if available_cpus >= 4 else None)

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)

    def _score_in_worker(self, job):
        frame, current, background, scene_sky, neighbors = job
        detector = getattr(self._detectors, "lsd", None)
        if detector is None:
            detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
            self._detectors.lsd = detector
        return self._score_frame(frame, current, background, scene_sky, neighbors, detector)

    def _score_frame(self, frame, current, background, scene_sky, neighbors, detector):
        rows = _score_candidate_proxies(current, background, self.ignore_bottom, detector, scene_sky=scene_sky)
        began = time.perf_counter()
        evidence = {}
        _measure_timelapse_rows(evidence, frame, rows, current, background, self.sky, neighbors)
        return rows, evidence, time.perf_counter() - began

    def flush(self, detector, on_frame):
        if not self.pending:
            return
        scene_sky, stable = self.sky.prepare({frame: pair[0] for frame, pair in self.pending.items()})
        stable = set(stable)
        if self.diagnostics is not None:
            self.diagnostics.setdefault("skyline_restricted_frames", []).extend(sorted(stable))
        jobs = ((frame, current, background, scene_sky if self.proxy_compatible and frame in stable else None,
                 self.pending_neighbors.get(frame))
                for frame, (current, background, _reference) in self.pending.items())
        if self._pool is None:
            results = (self._score_frame(*job, detector) for job in jobs)
        else:
            results = self._pool.map(self._score_in_worker, jobs)
        for (frame, (current, _background, reference)), (rows, evidence, elapsed) in zip(self.pending.items(), results):
            on_frame(frame + 1)
            self.candidates.extend((frame, score, line) for score, line in rows)
            self.track_evidence.update(evidence)
            self.physical_seconds += elapsed
            if rows and self.proxy_compatible:
                score = max(score for score, _line in rows)
                weakest = min(self.strongest, key=lambda key: (self.strongest[key], -key), default=None)
                if len(self.strongest) < self.capacity or score > self.strongest[weakest]:
                    if len(self.strongest) == self.capacity:
                        del self.strongest[weakest], self.proxies[weakest]
                        self.proxy_neighbors.pop(weakest, None)
                    self.strongest[frame] = score
                    self.proxies[frame] = current, reference
                    if frame in self.pending_neighbors:
                        self.proxy_neighbors[frame] = self.pending_neighbors[frame]
        self.sky.keep_only(self.proxies)
        self.pending.clear()
        self.pending_neighbors.clear()


def analyze_video(
    video_path: Path,
    clean_video_path: Path | None,
    ignore_bottom_percent: float,
    progress: Callable[[float, str], None],
    *, use_gpu: bool = True, diagnostics: dict | None = None, use_personal_model: bool = True,
    public_track_model=None,
) -> tuple[VideoInfo, list[VideoEvent]]:
    info = probe_video(video_path)
    clean_info = probe_video(clean_video_path) if clean_video_path else None
    if clean_info and (
        clean_info.width != info.width
        or clean_info.height != info.height
        or clean_info.frames != info.frames
        or abs(clean_info.fps - info.fps) > 0.01
    ):
        raise ValueError("干净参考视频必须与流星视频具有相同尺寸、帧率和帧数")

    from video_keyframes import supports_sequential_refinement

    ffprobe = ffprobe_executable()
    share_frames = supports_sequential_refinement(ffprobe, video_path, info) and (
        clean_info is None or supports_sequential_refinement(ffprobe, clean_video_path, clean_info))
    scale = min(1.0, 960.0 / max(info.width, info.height))
    size = max(320, round(info.width * scale)), max(240, round(info.height * scale))
    capture = cv2.VideoCapture(str(video_path))
    clean_capture = cv2.VideoCapture(str(clean_video_path)) if clean_video_path else None
    previous: np.ndarray | None = None
    current: np.ndarray | None = None
    clean_current: np.ndarray | None = None
    # Bounded by the highest allowed number of current/reference proxy pairs.
    capacity = _GPU_REFINEMENT_FRAMES if use_gpu else _REFINEMENT_FRAMES
    buffer = _TimelapseCandidateBuffer(capacity, diagnostics, ignore_bottom_percent)
    buffer.proxy_compatible = share_frames
    index = 0

    def report_frame(count):
        if count % 20 == 0:
            progress(count / info.frames * 92.0, f"分析视频 {count}/{info.frames}")

    try:
        detector = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        while True:
            ok, following = capture.read()
            if not ok:
                break
            following_small = _resize_proxy(following, size)
            clean_following = None
            if clean_capture is not None:
                clean_ok, clean_following = clean_capture.read()
                if not clean_ok:
                    raise ValueError("干净参考视频提前结束")
                clean_following = _resize_proxy(clean_following, size)
            if current is not None:
                if clean_current is not None:
                    background = clean_current
                elif previous is not None:
                    background = _mean_video_frames(previous, following_small)
                else:
                    background = following_small
                # Match refinement's clamped previous frame if its proxy is
                # safe to reuse. With a variable timeline seek for AI review.
                reference = (_mean_video_frames(current, following_small)
                             if previous is None and clean_current is None else background)
                buffer.pending[index - 1] = current, background, reference
                buffer.pending_neighbors[index - 1] = previous, following_small
                if index % 48 == 0:
                    buffer.flush(detector, report_frame)
            previous, current = current, following_small
            clean_current = clean_following
            index += 1
        buffer.flush(detector, report_frame)
    finally:
        capture.release()
        if clean_capture is not None:
            clean_capture.release()
        buffer.close()
    if diagnostics is not None:
        diagnostics.update(sky_consensus_frames=sorted(buffer.sky.reused),
                           sky_inferred_frames=sorted(buffer.sky.inferred),
                           sequential_proxies=share_frames,
                           optical_corridor_seconds=round(buffer.physical_seconds, 4))
    if not buffer.candidates:
        return info, []
    raw_candidates = refine_event_frames_with_pretrained(
        video_path, clean_video_path, buffer.candidates, ignore_bottom_percent, buffer.proxies,
        use_gpu=use_gpu, progress=progress, diagnostics=diagnostics, sky=buffer.sky,
        track_evidence=buffer.track_evidence, track_neighbors=buffer.proxy_neighbors)

    filtered = _nonstationary_candidates(raw_candidates, size)
    if diagnostics is not None:
        diagnostics["recurring_lines_rejected"] = len(raw_candidates) - len(filtered)
    if not filtered:
        return info, []

    # Use the same recurrence penalty for the score reference and the
    # retained list, so removing a recurrent line cannot promote that line.
    before_filter = _video_frame_scores(raw_candidates)
    by_frame = before_filter if len(filtered) == len(raw_candidates) else _video_frame_scores(filtered)

    from meteor_track_physics import physical_penalty
    from video_track_learning import load_model, personal_probability

    model = load_model("timelapse") if use_personal_model else None
    physically_rejected = 0
    raw_events: list[tuple[int, float, list[list[float]]]] = []
    for frame, candidates in by_frame.items():
        candidates.sort(key=lambda item: item[0], reverse=True)
        best = candidates[0][0]
        measured = []
        for index, (score, line) in enumerate(candidates[:4]):
            if score < (.10 * best if index < 2 else max(45., .68 * best)):
                continue
            evidence = buffer.track_evidence.get((frame, tuple(line)), {})
            penalty = physical_penalty(evidence, mode="timelapse")
            probability = personal_probability(model, evidence)
            evidence.update(physical_penalty=penalty)
            if probability is not None:
                evidence["personal_probability"] = round(probability, 3)
            if penalty >= .9:
                physically_rejected += 1
                continue
            weight = 1. if probability is None else .8 + .4 * probability
            if not penalty:
                weight *= _timelapse_sky_ridge_weight(evidence)
            measured.append((score * (1. - penalty) * weight, line))
        if measured:
            measured.sort(key=lambda row: row[0], reverse=True)
            raw_events.append((frame, measured[0][0], [line for _, line in measured]))

    if diagnostics is not None:
        diagnostics["physical_lines_rejected"] = physically_rejected
        diagnostics["personal_track_model"] = model is not None
        if diagnostics.get("physical_audit"):
            diagnostics["physical_evidence"] = [
                [frame, list(line), {key: value for key, value in evidence.items() if key != "vector"}]
                for (frame, line), evidence in buffer.track_evidence.items()
            ]
    if not raw_events:
        progress(100., "分析完成：没有剩余候选")
        return info, []
    raw_scores = np.array([max(score for score, _ in candidates) for candidates in by_frame.values()],
                          dtype=np.float32)
    reference = [max(score for score, _line in rows) for rows in before_filter.values()]
    low, span = _video_score_range(raw_scores, reference)
    normalized = [
        VideoEvent(
            frame=frame,
            score=int(np.clip(round(1 + 99 * (score - low) / span), 1, 100)),
            lines=lines,
            track_evidence=[buffer.track_evidence.get((frame, tuple(line)), {}) for line in lines],
        )
        for frame, score, lines in raw_events
    ]
    # Keep the review list bounded while preserving high-recall candidates.
    normalized.sort(key=lambda event: event.score, reverse=True)
    normalized = normalized[: min(400, len(normalized))]
    if public_track_model is not None:
        from video_external_model import public_track_review

        for event in normalized:
            for evidence in event.track_evidence:
                review = public_track_review(public_track_model, evidence)
                if review is not None:
                    evidence["public_track_review"] = review
        if diagnostics is not None:
            diagnostics["public_review_count"] = sum(
                any("public_track_review" in facts for facts in event.track_evidence)
                for event in normalized
            )
    normalized.sort(key=lambda event: event.frame)
    progress(100.0, f"分析完成：{len(normalized)} 个候选")
    return info, normalized


def resolve_settings(event: VideoEvent, defaults: EventSettings) -> EventSettings:
    if not event.use_custom:
        return defaults
    return EventSettings(
        effect_mode=event.effect_mode or defaults.effect_mode,
        local_speed=float(event.local_speed if event.local_speed is not None else defaults.local_speed),
        hold_seconds=float(event.hold_seconds if event.hold_seconds is not None else defaults.hold_seconds),
        fade_seconds=float(event.fade_seconds if event.fade_seconds is not None else defaults.fade_seconds),
        brightness=float(event.brightness if event.brightness is not None else defaults.brightness),
        mask_width=int(event.mask_width if event.mask_width is not None else defaults.mask_width),
        mask_feather=int(event.mask_feather if event.mask_feather is not None else defaults.mask_feather),
        curve=event.curve or defaults.curve,
        curve_start=float(event.curve_start if event.curve_start is not None else defaults.curve_start),
        curve_mid=float(event.curve_mid if event.curve_mid is not None else defaults.curve_mid),
        curve_end=float(event.curve_end if event.curve_end is not None else defaults.curve_end),
    )


def decode_stroke(item: VideoStroke | dict) -> VideoStroke:
    if isinstance(item, VideoStroke):
        return item
    return VideoStroke(
        points=[[float(x), float(y)] for x, y in item.get("points", [])],
        width=int(item.get("width", 24)),
        feather=int(item.get("feather", 14)),
        erase=bool(item.get("erase", False)),
        locked=bool(item.get("locked", False)),
        auto_score=item.get("auto_score"),
        frame_offset=int(item.get("frame_offset", 0)),
    )


def event_strokes_for_view(event: VideoEvent, defaults: EventSettings) -> list[VideoStroke]:
    strokes = [decode_stroke(stroke) for stroke in event.strokes]
    if not strokes and event.lines:
        strokes = [
            VideoStroke(
                points=[[line[0], line[1]], [line[2], line[3]]],
                width=defaults.mask_width,
                feather=defaults.mask_feather,
                auto_score=event.score,
            )
            for line in event.lines
        ]
    return strokes


def ensure_event_strokes(event: VideoEvent, defaults: EventSettings) -> list[VideoStroke]:
    event.strokes = event_strokes_for_view(event, defaults)
    return event.strokes


def event_offsets(event: VideoEvent, defaults: EventSettings) -> list[int]:
    strokes = event_strokes_for_view(event, defaults)
    values = sorted({stroke.frame_offset for stroke in strokes if not stroke.erase})
    return values or [0]


def build_stroke_mask(
    strokes: list[VideoStroke],
    width: int,
    height: int,
    settings: EventSettings,
) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.float32)
    for stroke in strokes:
        if not stroke.points:
            continue
        hard_width = settings.mask_width if stroke.auto_score is not None else stroke.width
        feather = settings.mask_feather if stroke.auto_score is not None else stroke.feather
        layer = np.zeros_like(mask)
        points = np.array(
            [[round(x * (width - 1)), round(y * (height - 1))] for x, y in stroke.points],
            dtype=np.int32,
        )
        if len(points) == 1:
            cv2.circle(layer, tuple(points[0]), max(1, hard_width // 2), 1.0, -1, cv2.LINE_AA)
        else:
            cv2.polylines(layer, [points], False, 1.0, max(1, hard_width), cv2.LINE_AA)
        if feather > 0:
            layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=max(0.5, feather / 2.5))
        layer = np.clip(layer, 0.0, 1.0)
        if stroke.erase:
            mask *= 1.0 - layer
        else:
            mask = np.maximum(mask, layer)
    return np.clip(mask, 0.0, 1.0)


def build_residual_layer(
    event: VideoEvent,
    target: np.ndarray,
    background: np.ndarray,
    settings: EventSettings,
    source_offset: int = 0,
) -> ResidualLayer | None:
    height, width = target.shape[:2]
    strokes = [
        stroke for stroke in ensure_event_strokes(event, settings)
        if stroke.frame_offset == source_offset
    ]
    mask = build_stroke_mask(strokes, width, height, settings)
    delta = target.astype(np.float32) - background.astype(np.float32)
    positive_luma = np.maximum(
        0.0,
        delta[..., 0] * 0.114 + delta[..., 1] * 0.587 + delta[..., 2] * 0.299,
    )
    gate = np.clip(positive_luma / 2.5, 0.0, 1.0)
    effective = mask * gate
    ys, xs = np.where(effective > 0.002)
    if len(xs) == 0:
        return None
    pad = settings.mask_feather + 8
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(width, int(xs.max()) + pad + 1)
    y1 = min(height, int(ys.max()) + pad + 1)
    residual = delta[y0:y1, x0:x1] * effective[y0:y1, x0:x1, None] * settings.brightness
    return ResidualLayer(event.frame, x0, y0, x1, y1, residual, settings, source_offset)


def speed_curve_progress(position: float, settings: EventSettings) -> float:
    position = float(np.clip(position, 0.0, 1.0))
    speeds = {
        "匀速": (1.0, 1.0, 1.0),
        "渐慢": (1.8, 0.8, 0.25),
        "渐快": (0.25, 0.8, 1.8),
        "S曲线": (0.35, 1.8, 0.35),
        "自定义": (settings.curve_start, settings.curve_mid, settings.curve_end),
    }.get(settings.curve, (1.0, 1.0, 1.0))
    start, middle, end = (max(0.05, float(value)) for value in speeds)
    # Integral of a quadratic Bezier speed curve, normalized to 0..1.
    a = start - 2.0 * middle + end
    b = -2.0 * start + 2.0 * middle
    c = start
    integral = a * position**3 / 3.0 + b * position**2 / 2.0 + c * position
    total = a / 3.0 + b / 2.0 + c
    return float(np.clip(integral / max(1e-6, total), 0.0, 1.0))


def effect_strength(age_frames: int, fps: float, settings: EventSettings) -> float:
    source_frame_seconds = 1.0 / fps
    slowed_frame_seconds = source_frame_seconds / max(0.05, settings.local_speed / 100.0)
    hold = settings.hold_seconds
    fade = settings.fade_seconds
    if settings.effect_mode == "仅流星慢放":
        hold = max(hold, slowed_frame_seconds)
        fade = 0.0
    elif settings.effect_mode == "慢放并淡出":
        hold = max(hold, slowed_frame_seconds)
    elapsed = age_frames / fps
    if elapsed <= hold:
        return 1.0
    if fade <= 0 or elapsed > hold + fade:
        return 0.0
    progress = speed_curve_progress((elapsed - hold) / fade, settings)
    return 1.0 - progress


def prepare_layers(
    video_path: Path,
    clean_video_path: Path | None,
    events: list[VideoEvent],
    defaults: EventSettings,
    progress: Callable[[float, str], None],
) -> tuple[VideoInfo, list[EventClip]]:
    info = probe_video(video_path)
    accepted = [
        event for event in events
        if event.accepted and any(not stroke.erase for stroke in ensure_event_strokes(event, defaults))
    ]
    if not accepted:
        raise ValueError("没有已确认并带有流星蒙版的候选")

    meteor_frames = {
        event.frame + offset
        for event in accepted
        for offset in event_offsets(event, defaults)
        if 0 <= event.frame + offset < info.frames
    }
    jobs = [
        (event, offset, event.frame + offset)
        for event in accepted
        for offset in event_offsets(event, defaults)
        if 0 <= event.frame + offset < info.frames
    ]
    layers_by_event: dict[int, list[ResidualLayer]] = {id(event): [] for event in accepted}
    source_reader = _CachedFrameReader(video_path)
    clean_reader = None
    try:
        if clean_video_path is not None:
            clean_reader = _CachedFrameReader(clean_video_path)
        for position, (event, offset, frame_index) in enumerate(jobs, start=1):
            if clean_reader is not None:
                target = source_reader.read(frame_index)
                background = clean_reader.read(frame_index)
            else:
                before_index = next(
                    (value for value in range(frame_index - 1, max(-1, frame_index - 5), -1) if value not in meteor_frames),
                    max(0, frame_index - 1),
                )
                after_index = next(
                    (value for value in range(frame_index + 1, min(info.frames, frame_index + 5)) if value not in meteor_frames),
                    min(info.frames - 1, frame_index + 1),
                )
                before = source_reader.read(before_index)
                target = source_reader.read(frame_index)
                after = source_reader.read(after_index)
                background = ((before.astype(np.uint16) + after.astype(np.uint16)) // 2).astype(np.uint8)
            settings = resolve_settings(event, defaults)
            layer = build_residual_layer(event, target, background, settings, offset)
            if layer is not None:
                layer.frame = frame_index
                layers_by_event[id(event)].append(layer)
            progress(position / max(1, len(jobs)) * 25.0, f"准备流星层 {position}/{len(jobs)}")
    finally:
        source_reader.close()
        if clean_reader is not None:
            clean_reader.close()

    clips = [
        EventClip(event.frame, sorted(layers_by_event[id(event)], key=lambda layer: layer.source_offset), resolve_settings(event, defaults))
        for event in accepted
        if layers_by_event[id(event)]
    ]
    return info, clips


def clip_duration_frames(clip: EventClip, fps: float) -> int:
    source_span = max(1, max(layer.source_offset for layer in clip.layers) + 1)
    if clip.settings.effect_mode == "延长并淡出":
        playback = source_span
    else:
        playback = max(source_span, math.ceil(source_span / max(0.05, clip.settings.local_speed / 100.0)))
    hold = round(max(0.0, clip.settings.hold_seconds) * fps)
    fade = round(max(0.0, clip.settings.fade_seconds) * fps)
    if clip.settings.effect_mode == "仅流星慢放":
        hold = fade = 0
    return max(1, playback + hold + fade)


def sample_clip(clip: EventClip, age: int, fps: float) -> list[tuple[ResidualLayer, float]]:
    """Return residual layers and blend weights for one retimed event frame."""
    if age < 0:
        return []
    source_span = max(1, max(layer.source_offset for layer in clip.layers) + 1)
    if clip.settings.effect_mode == "延长并淡出":
        playback = source_span
    else:
        playback = max(source_span, math.ceil(source_span / max(0.05, clip.settings.local_speed / 100.0)))
    if age < playback:
        position = 1.0 if playback <= 1 else age / (playback - 1)
        source_position = speed_curve_progress(position, clip.settings) * max(0, source_span - 1)
        ordered = sorted(clip.layers, key=lambda layer: layer.source_offset)
        lower = max((layer for layer in ordered if layer.source_offset <= source_position), key=lambda layer: layer.source_offset, default=ordered[0])
        upper = min((layer for layer in ordered if layer.source_offset >= source_position), key=lambda layer: layer.source_offset, default=ordered[-1])
        if lower is upper or upper.source_offset == lower.source_offset:
            return [(lower, 1.0)]
        weight = (source_position - lower.source_offset) / (upper.source_offset - lower.source_offset)
        return [(lower, 1.0 - weight), (upper, weight)]
    if clip.settings.effect_mode == "仅流星慢放":
        return []
    hold = round(max(0.0, clip.settings.hold_seconds) * fps)
    fade = round(max(0.0, clip.settings.fade_seconds) * fps)
    tail_age = age - playback
    if tail_age < hold:
        return [(max(clip.layers, key=lambda layer: layer.source_offset), 1.0)]
    if fade <= 0 or tail_age >= hold + fade:
        return []
    strength = 1.0 - (tail_age - hold) / fade
    return [(max(clip.layers, key=lambda layer: layer.source_offset), strength)]


def persistent_clip_layer(clip: EventClip) -> ResidualLayer:
    """Keep each pixel's brightest source-frame color across the whole trail."""
    x0 = min(layer.x0 for layer in clip.layers)
    y0 = min(layer.y0 for layer in clip.layers)
    x1 = max(layer.x1 for layer in clip.layers)
    y1 = max(layer.y1 for layer in clip.layers)
    residual = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    brightness = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    for layer in clip.layers:
        region = residual[layer.y0 - y0:layer.y1 - y0, layer.x0 - x0:layer.x1 - x0]
        strengths = brightness[layer.y0 - y0:layer.y1 - y0, layer.x0 - x0:layer.x1 - x0]
        signal = np.maximum(layer.residual, 0.0)
        luma = signal[..., 0] * .114 + signal[..., 1] * .587 + signal[..., 2] * .299
        brighter = luma > strengths
        region[brighter] = signal[brighter]
        strengths[brighter] = luma[brighter]
    return ResidualLayer(clip.start_frame, x0, y0, x1, y1, residual, clip.settings)


def add_residual(frame: np.ndarray, layer: ResidualLayer, strength: float = 1.0) -> None:
    frame[layer.y0:layer.y1, layer.x0:layer.x1] += layer.residual * strength


def _residual_component_groups(
    samples: list[tuple[ResidualLayer, float]],
) -> list[list[tuple[ResidualLayer, float]]]:
    """Group layers whose pixel rectangles overlap, retaining source order."""
    parents = list(range(len(samples)))

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, (layer, _) in enumerate(samples):
        for earlier in range(index):
            other = samples[earlier][0]
            if (layer.x0 < other.x1 and other.x0 < layer.x1 and
                    layer.y0 < other.y1 and other.y0 < layer.y1):
                parents[root(index)] = root(earlier)
    groups: dict[int, list[tuple[ResidualLayer, float]]] = {}
    for index, sample in enumerate(samples):
        groups.setdefault(root(index), []).append(sample)
    return list(groups.values())


def overlay_residual_layers(
    frame: np.ndarray, samples: list[tuple[ResidualLayer, float]],
) -> np.ndarray:
    """Add ordered layers in float32 over independent overlapping regions."""
    if not samples:
        if frame.dtype == np.uint8:
            return frame.copy()
        return np.clip(frame.astype(np.float32), 0, 255).astype(np.uint8)
    groups = _residual_component_groups(samples) if len(samples) <= 64 else [samples]
    x0 = min(layer.x0 for layer, _ in samples)
    y0 = min(layer.y0 for layer, _ in samples)
    x1 = max(layer.x1 for layer, _ in samples)
    y1 = max(layer.y1 for layer, _ in samples)
    # A nearly full-frame meteor needs no second uint8 copy before conversion.
    if frame.dtype != np.uint8 or (len(groups) == 1 and
            (x1 - x0) * (y1 - y0) * 4 >= frame.shape[0] * frame.shape[1] * 3):
        work = frame.astype(np.float32)
        for layer, strength in samples:
            add_residual(work, layer, strength)
        return np.clip(work, 0, 255).astype(np.uint8)
    result = frame.copy()
    for group in groups:
        left = min(layer.x0 for layer, _ in group)
        top = min(layer.y0 for layer, _ in group)
        right = max(layer.x1 for layer, _ in group)
        bottom = max(layer.y1 for layer, _ in group)
        work = result[top:bottom, left:right].astype(np.float32)
        for layer, strength in group:
            work[layer.y0-top:layer.y1-top, layer.x0-left:layer.x1-left] += layer.residual * strength
        result[top:bottom, left:right] = np.clip(work, 0, 255).astype(np.uint8)
    return result


def retained_clip_samples(clip: EventClip, age: int, fps: float,
                          persistent: ResidualLayer) -> list[tuple[ResidualLayer, float]]:
    """Use the configured fade to reveal the complete trail continuously."""
    duration = clip_duration_frames(clip, fps)
    if age >= duration:
        return [(persistent, 1.0)]
    samples = sample_clip(clip, age, fps)
    if not samples:
        return []
    if clip.settings.effect_mode == "仅流星慢放":
        return samples
    fade = round(max(0.0, clip.settings.fade_seconds) * fps)
    if fade <= 0:
        return samples
    fade_start = duration - fade
    if age < fade_start:
        return samples
    progress = (age - fade_start + 1) / fade
    # sample_clip already fades its last source frame. Replace that attenuation
    # with a crossfade to the full source trail, avoiding a blank/flash boundary.
    source_strength = max(0.0, 1.0 - progress)
    last_source = max(clip.layers, key=lambda layer: layer.source_offset)
    return [(last_source, source_strength), (persistent, progress)]


def same_clip_frame(source: np.ndarray, source_index: int, output_index: int,
                    onset: int, base_clip: EventClip, clips: list[EventClip],
                    overlay_schedule: dict[int, list[ResidualLayer]],
                    natural_layers: dict[int, list[ResidualLayer]],
                    retain_finished: bool = False,
                    persistent_layers: list[ResidualLayer] | None = None,
                    *, observe_overlay=None, observe_background=None) -> np.ndarray:
    """Keep the moving source clip and its meteor; relocate other accepted meteors."""
    frame = source.copy()
    for layer in natural_layers.get(source_index, ()):
        roi = frame[layer.y0:layer.y1, layer.x0:layer.x1]
        roi[:] = np.clip(roi.astype(np.float32) -
                         layer.residual / max(.05, layer.settings.brightness), 0, 255).astype(np.uint8)
    if observe_background is not None:
        observe_background(frame)
    age = output_index - onset
    for layer in overlay_schedule.get(age, ()):
        roi = frame[layer.y0:layer.y1, layer.x0:layer.x1]
        before = roi.copy() if observe_overlay is not None else None
        if layer.live_background is not None:
            from video_live_overlay import add_live_overlay
            add_live_overlay(frame, source, layer)
        else:
            roi[:] = np.clip(roi.astype(np.float32) + layer.residual, 0, 255).astype(np.uint8)
        if observe_overlay is not None:
            observe_overlay(layer, before, roi)
    if retain_finished:
        base_last = max(layer.frame for layer in base_clip.layers) - min(layer.frame for layer in base_clip.layers)
        if age > base_last:
            layer = (persistent_layers[0] if persistent_layers is not None
                     else persistent_clip_layer(base_clip))
            roi = frame[layer.y0:layer.y1, layer.x0:layer.x1]
            roi[:] = np.clip(roi.astype(np.float32) + layer.residual, 0, 255).astype(np.uint8)
        other_clips = [clip for clip in clips if clip is not base_clip]
        for index, clip in enumerate(other_clips):
            last = max(layer.frame for layer in clip.layers) - min(layer.frame for layer in clip.layers)
            if age > last:
                layer = (persistent_layers[index + 1] if persistent_layers is not None
                         else persistent_clip_layer(clip))
                roi = frame[layer.y0:layer.y1, layer.x0:layer.x1]
                roi[:] = np.clip(roi.astype(np.float32) + layer.residual, 0, 255).astype(np.uint8)
    return frame


def suppressed_source_clips(video: Path, clean: Path | None,
                            events: list[VideoEvent], defaults: EventSettings,
                            info: VideoInfo, base_clip: EventClip,
                            accepted_clips: list[EventClip],
                            progress: Callable[[float, str], None]) -> list[EventClip]:
    """Extract visible rejected candidates so the selected base clip can omit them."""
    start, end, _ = same_clip_bounds(info, base_clip, accepted_clips)
    candidates = []
    for event in events:
        if event.accepted or not start <= event.frame < end:
            continue
        candidate = copy.deepcopy(event)
        candidate.accepted = True
        candidates.append(candidate)
    if not candidates:
        return []
    return prepare_layers(video, clean, candidates, defaults, progress)[1]


def same_screen_frame(background: np.ndarray, clips: list[EventClip],
                      output_index: int, fps: float, retain_finished: bool = False,
                      persistent_layers: list[ResidualLayer] | None = None,
                      schedule: dict[int, list[ResidualLayer]] | None = None) -> np.ndarray:
    """Composite genuine meteor residuals on the fixed reference background."""
    if not retain_finished:
        layers = (schedule if schedule is not None else same_screen_schedule(clips)).get(output_index, ())
        if not layers:
            return background
        result = background.copy()
        for layer in layers:
            roi = result[layer.y0:layer.y1, layer.x0:layer.x1]
            roi[:] = np.clip(roi.astype(np.float32) + layer.residual, 0, 255).astype(np.uint8)
        return result
    samples: list[tuple[ResidualLayer, float]] = []
    ordered = sorted(clips, key=lambda item: item.start_frame)
    for index, clip in enumerate(ordered):
        if retain_finished:
            first = min(layer.frame for layer in clip.layers)
            last = max(layer.frame for layer in clip.layers)
            source_frame = first + output_index
            if source_frame > last:
                persistent = (persistent_layers[index] if persistent_layers is not None
                              else persistent_clip_layer(clip))
                samples.append((persistent, 1.0))
            else:
                for layer in clip.layers:
                    if layer.frame == source_frame:
                        samples.append((layer, 1.0))
    return overlay_residual_layers(background, samples)


def fixed_background_frame_indices(info: VideoInfo, clips: list[EventClip], has_clean: bool):
    excluded = set() if has_clean else {layer.frame for clip in clips for layer in clip.layers}
    available = [index for index in range(info.frames) if index not in excluded]
    if not available:
        raise ValueError("没有可用于同屏播放的无流星背景帧；请提供干净参考视频")
    return tuple(available[round((len(available) - 1) * fraction)] for fraction in (0.15, 0.5, 0.85))


def fixed_video_background(video_path: Path, clean_video_path: Path | None,
                           info: VideoInfo, clips: list[EventClip]) -> np.ndarray:
    """Use the reference clip, or a temporal median of non-meteor source frames."""
    probe_path = clean_video_path or video_path
    choices = fixed_background_frame_indices(info, clips, clean_video_path is not None)
    frames = [read_video_frame(probe_path, index) for index in choices]
    if any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("背景帧尺寸不一致")
    # A fixed canvas cannot represent camera pans.  Check reliable global
    # translations at preview resolution before stacking source coordinates.
    sample_width = min(512, info.width)
    sample_height = max(1, round(info.height * sample_width / info.width))
    first_gray = cv2.cvtColor(cv2.resize(frames[0], (sample_width, sample_height)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    for frame in frames[1:]:
        other_gray = cv2.cvtColor(cv2.resize(frame, (sample_width, sample_height)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(first_gray, other_gray)
        shift = math.hypot(dx * info.width / sample_width, dy * info.width / sample_width)
        if response > .35 and shift > 2.0:
            raise ValueError("同屏播放需要固定机位素材；检测到背景位置变化，请改用原视频动态模式")
    return np.maximum(np.minimum(frames[0], frames[1]),
                      np.minimum(np.maximum(frames[0], frames[1]), frames[2]))


def ffmpeg_executable() -> str | None:
    from software_registry import SoftwareRegistry

    resolved = SoftwareRegistry().resolve("ffmpeg")
    return str(resolved) if resolved is not None else None


def ffprobe_executable() -> str | None:
    from software_registry import SoftwareRegistry

    resolved = SoftwareRegistry().resolve("ffprobe")
    return str(resolved) if resolved is not None else None


def ffmpeg_subprocess_flags() -> int:
    """Keep FFmpeg/FFprobe child processes from opening a Windows console."""
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def ffmpeg_subprocess_options(executable: str) -> dict:
    from platform_utils import external_program_environment

    return {"creationflags": ffmpeg_subprocess_flags(),
            "env": external_program_environment(executable)}


def atempo_filter(speed: float) -> str:
    values: list[float] = []
    remaining = max(0.05, float(speed))
    while remaining < 0.5:
        values.append(0.5)
        remaining /= 0.5
    while remaining > 2.0:
        values.append(2.0)
        remaining /= 2.0
    values.append(remaining)
    return ",".join(f"atempo={value:.6f}" for value in values)


def render_video(
    video_path: Path,
    output_path: Path,
    info: VideoInfo,
    clips: list[EventClip],
    background_speed: float,
    keep_audio: bool,
    progress: Callable[[float, str], None],
    encoding_quality: str = "匹配源视频（推荐）",
    intervals: list[VideoInterval] | None = None,
    transition_seconds: float = 1.0,
    same_screen: bool = False,
    fixed_background: np.ndarray | None = None,
    retain_finished: bool = False,
    base_clip_frame: int | None = None,
    suppressed_clips: list[EventClip] | None = None,
    log_error: Callable[[str, str], None] | None = None,
    cancel_event=None,
    overlay_offsets: dict[int, int] | None = None,
    base_source_bounds: tuple[int, int] | None = None,
    use_nvenc: bool = False,
    transition_curve: str = "smooth",
    resolution: int | None = None,
) -> Path:
    from video_encoding import h264_arguments, output_size_filters, supports_nvenc

    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("没有找到 FFmpeg。请安装 FFmpeg 并加入 PATH，或在打包时附带 FFmpeg。")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path = unique_path(output_path)
    nvenc = use_nvenc and supports_nvenc(ffmpeg, info.width, info.height)
    if use_nvenc and not nvenc:
        progress(0., "硬件编码不可用，使用 CPU 编码")
    background_speed = float(np.clip(background_speed, 0.05, 4.0))
    if same_screen:
        if base_clip_frame is None and (fixed_background is None or fixed_background.shape != (info.height, info.width, 3)):
            raise ValueError("同屏播放需要与源视频同尺寸的干净背景")
        if not clips:
            raise ValueError("没有可播放的流星亮度层")
        if keep_audio:
            raise ValueError("同屏播放不保留原视频音频")
    plan = (build_playback_plan(info, clips, base_clip_frame, suppressed_clips,
                                retain_finished, overlay_offsets, base_source_bounds) if same_screen else None)
    if intervals is not None and keep_audio:
        raise ValueError("区间曲线变速当前输出无声视频，请取消保留音频")
    positions = (source_positions(intervals, info.frames, info.fps, transition_seconds, transition_curve)
                 if intervals is not None else None)
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{info.width}x{info.height}",
        "-r", f"{info.fps:g}", "-i", "-",
    ]
    if keep_audio:
        command += ["-i", str(video_path), "-map", "0:v:0", "-map", "1:a?"]
    else:
        command += ["-map", "0:v:0", "-an"]
    filters = output_size_filters(info.width, info.height, resolution)
    if filters and filters[0].startswith("scale="):
        filters[0] += ":out_color_matrix=bt601:out_range=tv"
    else:
        filters.append("scale=out_color_matrix=bt601:out_range=tv")
    command += ["-vf", ",".join(filters), "-colorspace", "smpte170m", "-color_range", "tv"]
    command += h264_arguments(encoding_quality, info.bitrate, nvenc, cpu_preset="medium", fps=info.fps)
    if keep_audio:
        if abs(background_speed - 1.0) < 1e-6:
            command += ["-c:a", "copy"]
        else:
            command += ["-filter:a", atempo_filter(background_speed), "-c:a", "aac", "-b:a", "320k"]
        command += ["-shortest"]
    command += ["-movflags", "+faststart", str(output_path)]
    stderr_file = tempfile.TemporaryFile(mode="w+b")
    encoder = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                               stderr=stderr_file,
                                   **ffmpeg_subprocess_options(command[0]))
    if encoder.stdin is None:
        raise RuntimeError("无法启动视频编码器")
    starts: dict[int, list[EventClip]] = {}
    natural_layers: dict[int, list[ResidualLayer]] = {}
    for clip in clips:
        trigger = (min(len(positions) - 1, int(np.searchsorted(positions, clip.start_frame)))
                   if positions is not None else round(clip.start_frame / background_speed))
        starts.setdefault(trigger, []).append(clip)
        for layer in clip.layers:
            natural_layers.setdefault(layer.frame, []).append(layer)
    active: list[tuple[int, EventClip]] = []
    finished: list[ResidualLayer] = []
    persistent_by_clip = ({id(clip): persistent_clip_layer(clip) for clip in clips}
                          if retain_finished else {})
    base_clip = plan.base_clip if plan is not None else None
    same_screen_layers = ([persistent_by_clip[id(clip)] for clip in plan.persistent_order]
                          if plan is not None and retain_finished and base_clip is None else None)
    base_persistent = ([persistent_by_clip[id(clip)] for clip in plan.persistent_order]
                       if plan is not None and retain_finished and base_clip is not None else None)
    cache: dict[int, np.ndarray] = {}
    clean_cache: dict[int, np.ndarray] = {}
    last_read = -1
    output_total = (plan.output_frames if plan is not None else
                    len(positions) if positions is not None else math.floor((info.frames - 1) / background_speed) + 1)
    pure_retime = not clips
    progress_start = 0.0 if pure_retime else 25.0
    progress_span = 99.0 if pure_retime else 74.0
    last_skip_status = time.monotonic()
    skipped_since_check = 0
    prefetch_enabled = (pure_retime and positions is not None and
                        info.width >= 1920 and info.frames >= 300 and
                        worth_prefetching(positions, info.frames))
    if same_screen and base_clip is None:
        capture = None
    elif prefetch_enabled:
        capture = RetimePrefetchCapture(
            video_path, positions, info.frames,
            on_wait=lambda output_index: progress(
                progress_start + output_index / max(1, output_total) * progress_span,
                f"读取源视频 {last_read + 1}/{info.frames}"))
    else:
        capture = cv2.VideoCapture(str(video_path))

    def get_clean_frame(source_index: int, output_index: int) -> np.ndarray:
        source_index = int(np.clip(source_index, 0, info.frames - 1))
        cleaned = clean_cache.get(source_index)
        if cleaned is not None:
            return cleaned
        # Fast intervals only use their sampled display-order frames.  Grab
        # skipped frames without materializing or cleaning pixels that cannot
        # reach the encoder, then remove natural meteors in the affected ROI.
        source_frame = get_raw_frame(source_index, output_index)
        source_layers = natural_layers.get(source_index)
        if not source_layers:
            return source_frame
        x0 = min(layer.x0 for layer in source_layers)
        y0 = min(layer.y0 for layer in source_layers)
        x1 = max(layer.x1 for layer in source_layers)
        y1 = max(layer.y1 for layer in source_layers)
        region = source_frame[y0:y1, x0:x1].astype(np.float32)
        for layer in source_layers:
            region[layer.y0-y0:layer.y1-y0, layer.x0-x0:layer.x1-x0] -= (
                layer.residual / max(0.05, layer.settings.brightness))
        cleaned = source_frame.copy()
        cleaned[y0:y1, x0:x1] = np.clip(region, 0, 255).astype(np.uint8)
        clean_cache[source_index] = cleaned
        cache.pop(source_index, None)
        for old in [value for value in clean_cache if value < source_index - 2]:
            del clean_cache[old]
        return cleaned

    def get_raw_frame(source_index: int, output_index: int) -> np.ndarray:
        """Only retrieve source frames that actually contribute output pixels."""
        nonlocal last_read, last_skip_status, skipped_since_check
        if prefetch_enabled:
            capture.output_index = output_index
        source_index = int(np.clip(source_index, 0, info.frames - 1))
        if source_index in cache:
            return cache[source_index]
        while last_read + 1 < source_index:
            if not capture.grab():
                raise RuntimeError(f"无法读取源视频第 {last_read + 1} 帧")
            last_read += 1
            skipped_since_check += 1
            # A high-speed interval can skip many decoded frames between two
            # outputs.  Poll the existing progress callback for cancellation
            # without posting a UI message on every source frame.
            if skipped_since_check >= 16:
                skipped_since_check = 0
                now = time.monotonic()
                if now - last_skip_status >= .2:
                    progress(progress_start + output_index / max(1, output_total) * progress_span,
                             f"读取源视频 {last_read + 1}/{info.frames}")
                    last_skip_status = now
        ok, frame = capture.read()
        if not ok:
            raise RuntimeError(f"无法读取源视频第 {last_read + 1} 帧")
        last_read += 1
        cache[last_read] = frame
        for old in [value for value in cache if value < last_read - 2]:
            del cache[old]
        return frame

    render_error: Exception | None = None
    try:
        if same_screen and base_clip is not None:
            # The moving background starts at the chosen source excerpt. Seek
            # once, then keep reading its frames sequentially at native speed.
            if capture.set(cv2.CAP_PROP_POS_FRAMES, plan.base_start) is not True:
                raise RuntimeError(f"底片段无法定位到第 {plan.base_start} 帧")
            if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != plan.base_start:
                raise RuntimeError(f"底片段定位结果与第 {plan.base_start} 帧不符")
            last_read = plan.base_start - 1
        if pure_retime:
            progress(0.0, "准备导出变速视频")
        for output_index in range(output_total):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("任务已取消")
            if same_screen:
                if base_clip is not None:
                    source_index = plan.base_start + output_index
                    source = get_raw_frame(source_index, output_index)
                    frame = same_clip_frame(source, source_index, output_index,
                                            plan.onset, base_clip, clips, plan.overlay_schedule,
                                            plan.natural_removal, retain_finished, base_persistent)
                else:
                    frame = same_screen_frame(fixed_background, clips, output_index, info.fps,
                                              retain_finished, same_screen_layers, plan.static_schedule)
                encoder.stdin.write(memoryview(frame).cast("B"))
                if output_index % 20 == 0:
                    progress(progress_start + (output_index + 1) / output_total * progress_span,
                             f"渲染同屏流星 {output_index + 1}/{output_total}")
                continue
            source_position = (float(positions[output_index]) if positions is not None
                               else min(info.frames - 1, output_index * background_speed))
            first_index = math.floor(source_position)
            second_index = min(info.frames - 1, first_index + 1)
            blend = source_position - first_index
            if pure_retime:
                first = get_raw_frame(first_index, output_index)
                if blend <= 1e-6:
                    frame = first
                else:
                    second = get_raw_frame(second_index, output_index)
                    frame = cv2.addWeighted(first, 1.0 - blend, second, blend, 0.0)
            else:
                first = get_clean_frame(first_index, output_index)
                if blend <= 1e-6:
                    frame = first.copy()
                else:
                    second = get_clean_frame(second_index, output_index)
                    frame = cv2.addWeighted(first, 1.0 - blend, second, blend, 0.0)
                active.extend((output_index, clip) for clip in starts.get(output_index, []))
                # Most source frames have no visible meteor. Keep those exact
                # uint8 source pixels and avoid a full 4K float copy and clip.
                if active or finished:
                    overlay_samples: list[tuple[ResidualLayer, float]] = [
                        (layer, 1.0) for layer in finished
                    ]
                    remaining: list[tuple[int, EventClip]] = []
                    for trigger, clip in active:
                        age = output_index - trigger
                        samples = (retained_clip_samples(clip, age, info.fps,
                                   persistent_by_clip[id(clip)]) if retain_finished
                                   else sample_clip(clip, age, info.fps))
                        for layer, strength in samples:
                            overlay_samples.append((layer, strength))
                        if age + 1 < clip_duration_frames(clip, info.fps):
                            remaining.append((trigger, clip))
                        elif retain_finished:
                            finished.append(persistent_by_clip[id(clip)])
                    active = remaining
                    frame = overlay_residual_layers(frame, overlay_samples)
            # Popen's pipe accepts a contiguous buffer directly.  A 4K BGR
            # frame is ~24 MiB; tobytes() made a second full-frame allocation
            # for every output frame without changing any pixels.
            encoder.stdin.write(memoryview(frame).cast("B"))
            if output_index % 20 == 0:
                progress(progress_start + (output_index + 1) / output_total * progress_span,
                         f"渲染视频 {output_index + 1}/{output_total}")
    except Exception as exc:
        render_error = exc
    finally:
        if capture is not None:
            capture.release()
        try:
            encoder.stdin.close()
        except (BrokenPipeError, OSError):
            pass
    return_code = encoder.wait()
    stderr_file.seek(0)
    ffmpeg_details = stderr_file.read().decode("utf-8", errors="replace").strip()
    stderr_file.close()
    if (isinstance(render_error, TaskCancelledError) or str(render_error) == "任务已取消" or
            (cancel_event is not None and cancel_event.is_set())):
        try:
            output_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise render_error or TaskCancelledError("任务已取消")
    if render_error is not None or return_code != 0:
        details = ffmpeg_details or str(render_error or "未知 FFmpeg 错误")
        output_path.unlink(missing_ok=True)
        if nvenc and (return_code != 0 or isinstance(render_error, BrokenPipeError)):
            if log_error is not None:
                log_error("硬件编码失败，使用 CPU 编码", details)
            progress(0., "硬件编码中断，按相同设置重新用 CPU 导出")
            return render_video(
                video_path, output_path, info, clips, background_speed, keep_audio, progress,
                encoding_quality, intervals, transition_seconds, same_screen, fixed_background,
                retain_finished, base_clip_frame, suppressed_clips, log_error, cancel_event,
                overlay_offsets, base_source_bounds, use_nvenc=False, transition_curve=transition_curve)
        if log_error is not None:
            log_error("视频编码失败", details)
        raise RuntimeError(f"FFmpeg 编码失败：\n{details}") from render_error

    progress(100.0, f"导出完成：{output_path.name}")
    return output_path


def export_meteor_clips(video_path: Path, output_dir: Path, info: VideoInfo,
                        intervals: list[VideoInterval], progress: Callable[[float, str], None],
                        encoding_quality: str = ENCODING_QUALITIES[0]) -> list[Path]:
    """Extract the marked source intervals without changing timing or source files."""
    validate_intervals(intervals, info.frames)
    ffmpeg = ffmpeg_executable()
    if ffmpeg is None:
        raise RuntimeError("没有找到 FFmpeg")
    meteor = [item for item in intervals if item.kind == "meteor"]
    if not meteor:
        raise ValueError("尚无流星区间")
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[Path] = []
    try:
        for index, item in enumerate(meteor, 1):
            target = output_dir / f"{video_path.stem}_meteor_{index:03d}_{item.start / info.fps:.3f}s.mp4"
            command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{item.start / info.fps:.6f}",
                       "-i", str(video_path), "-t", f"{(item.end - item.start) / info.fps:.6f}",
                       "-map", "0:v:0", "-map", "0:a?", "-c:v", "libx264", "-preset", "medium"]
            if info.width % 2 or info.height % 2:
                command += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
            if encoding_quality == "平衡文件 CRF 18":
                command += ["-crf", "18"]
            elif encoding_quality == "极高质量 CRF 12" or info.bitrate <= 0:
                command += ["-crf", "12"]
            else:
                target_bitrate = max(2_000_000, info.bitrate)
                command += ["-b:v", str(target_bitrate), "-maxrate", str(round(target_bitrate * 1.18)),
                            "-bufsize", str(round(target_bitrate * 2.0))]
            command += ["-pix_fmt", "yuv420p", "-c:a", "copy", str(target)]
            process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                               **ffmpeg_subprocess_options(command[0]))
            try:
                while True:
                    try:
                        _out, error = process.communicate(timeout=0.5)
                        break
                    except subprocess.TimeoutExpired:
                        progress((index - 1) / len(meteor) * 100.0,
                                 f"正在提取流星片段 {index}/{len(meteor)}")
            except Exception:
                process.terminate()
                process.communicate()
                target.unlink(missing_ok=True)
                raise
            if process.returncode:
                target.unlink(missing_ok=True)
                raise RuntimeError(error.decode("utf-8", errors="replace"))
            results.append(target)
            progress(index / len(meteor) * 100.0, f"已提取流星片段 {index}/{len(meteor)}")
    except Exception:
        for target in results:
            target.unlink(missing_ok=True)
        raise
    return results



# Re-export the original backend surface through the desktop compatibility module.
__all__ = [name for name in globals() if not name.startswith('__')]
