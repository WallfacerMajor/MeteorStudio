"""Streaming candidate scan for the video interval editor.

The scanner keeps one second of scaled frames.
It does not retain decoded source frames or discard low-scoring review events.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from video_meteor_core import VideoEvent, VideoInfo, probe_video
from video_interference import classify_moving_interference
from video_decode import iter_segment_frames


def _frames(path: Path, info: VideoInfo, width: int, height: int,
            cancel_event=None, decode_mode: str = 'auto', decode_status=None):
    yield from iter_segment_frames(path, info, width, height,
                                   mode=decode_mode, cancel_event=cancel_event,
                                   decode_status=decode_status)


def scan_video(path: Path, ignore_bottom_percent: float,
               progress: Callable[[float, str], None], cancel_event=None,
               decode_mode: str = 'auto') -> tuple[VideoInfo, list[VideoEvent]]:
    """Scan every frame in one-second temporal stacks with bounded memory."""
    path = Path(path)
    info = probe_video(path)
    width = min(960, info.width)
    height = max(2, round(info.height * width / info.width / 2) * 2)
    ignored = round(height * np.clip(ignore_bottom_percent, 0, 80) / 100)
    window_size = max(2, round(info.fps))
    mode = str(decode_mode).lower()
    if mode not in ('auto', 'cpu', 'nvidia', 'hybrid'):
        raise ValueError(f'不支持的视频解码模式：{decode_mode}')
    decode_label = 'CPU 解码'

    def decoder_status(kind: str) -> None:
        nonlocal decode_label
        decode_label = {'cpu': 'CPU 解码', 'nvidia': '显卡解码',
                        'cpu_fallback': '显卡不可用，已切 CPU 解码'}.get(kind, kind)

    def report(count: int, candidate_count: int) -> None:
        progress(min(99., count / max(1, info.frames) * 100.),
                 f'分析视频 {count}/{info.frames} 帧，候选 {candidate_count}（{decode_label}）')

    events = None
    use_hybrid = (mode == 'hybrid' or
                  (mode == 'auto' and info.duration >= 120 and info.width >= 1920))
    if use_hybrid:
        progress(0., '检查 CPU + 显卡并行解码')
        events = _scan_hybrid(path, info, width, height, ignored, window_size,
                              progress, cancel_event)
        if events is None:
            mode = 'cpu'
    if events is None:
        frames = _frames(path, info, width, height, cancel_event=cancel_event,
                         decode_mode=mode, decode_status=decoder_status)
        events, processed = _scan_windows(frames, 0, window_size, info, ignored,
                                          cancel_event, report)
    else:
        processed = getattr(info, 'frames', 0)
    if not events and processed == 0:
        raise RuntimeError('视频没有可解码的画面')
    events.sort(key=lambda item: item.frame)
    _classify_repeated(events, width, height)
    _classify_diffuse_repeated(events, info.fps, width, height)
    _classify_slow_tracks(events, info.fps, width, height)
    events = classify_moving_interference(events, info.fps, width, height)
    _classify_local_sweeps(events, info.fps, width, height)
    _classify_dense_fixed_lights(events, info.fps, width, height)
    events = _merge_adjacent(events, info.fps, width, height)
    events.sort(key=lambda item: item.frame)
    from video_metrics import infer_event_metrics, lower_duplicate_review_priority
    for event in events:
        infer_event_metrics(event, info, scanned=True)
    lower_duplicate_review_priority(events, info)
    progress(100., f'扫描完成：{len(events)} 个待审核候选')
    return info, events


def _scan_windows(frames, first_frame: int, window_size: int, info: VideoInfo,
                  ignored: int, cancel_event, report, seam_state=None) -> tuple[list[VideoEvent], int]:
    events: list[VideoEvent] = []
    window: list[np.ndarray] = []
    previous_tail: list[np.ndarray] = []
    first_head: list[np.ndarray] = []
    processed = 0
    try:
        for image in frames:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('扫描已取消')
            window.append(image)
            if len(window) >= window_size:
                events.extend(_stack_events(window, first_frame + processed, info, ignored))
                if previous_tail:
                    events.extend(_seam_events(previous_tail, window[:4],
                                               first_frame + processed, info, ignored, events[-96:]))
                if not first_head:
                    first_head = window[:4]
                previous_tail = window[-5:]
                processed += len(window)
                window.clear()
                report(processed, len(events))
        if window:
            events.extend(_stack_events(window, first_frame + processed, info, ignored))
            if previous_tail:
                events.extend(_seam_events(previous_tail, window[:4],
                                           first_frame + processed, info, ignored, events[-96:]))
            if not first_head:
                first_head = window[:4]
            previous_tail = window[-5:]
            processed += len(window)
            report(processed, len(events))
        if seam_state is not None:
            seam_state['head'] = first_head
            seam_state['tail'] = previous_tail
    finally:
        close = getattr(frames, 'close', None)
        if close is not None:
            close()
    return events, processed


def _seam_events(tail: list[np.ndarray], head: list[np.ndarray],
                 seam_frame: int, info: VideoInfo, ignored: int,
                 existing: list[VideoEvent]) -> list[VideoEvent]:
    """Use eight boundary frames to join faint traces shorter than either full-window piece."""
    from itertools import chain
    count = min(4, len(tail), len(head))
    if count < 2:
        return []
    candidates = _stack_events(tail[-count:] + head[:count], seam_frame - count,
                               info, ignored, weak_threshold=9, bright_threshold=12)
    width, height = tail[-1].shape[1], tail[-1].shape[0]
    recovered = []
    for event in candidates:
        if (not event.lines or event.category == 'ground' or
                not getattr(event, 'axis_crosses_center', False) or
                getattr(event, 'axis_support', 0.) < .6 or
                getattr(event, 'axis_direction', 0.) < .8 or
                getattr(event, 'axis_strength', 0.) < 5.):
            continue
        line = event.lines[0]
        cx, cy = (line[0]+line[2])*width/2, (line[1]+line[3])*height/2
        duplicate = False
        for other in chain(existing, recovered):
            if not other.lines or abs(other.frame-event.frame) > 10:
                continue
            old = other.lines[0]
            ox, oy = (old[0]+old[2])*width/2, (old[1]+old[3])*height/2
            if math.hypot(cx-ox, cy-oy) <= 18*width/960:
                duplicate = True
                break
        if duplicate:
            continue
        event.category = 'suspected'
        event.reason = '跨秒连续的细弱线迹，请复核'
        event.score = max(50, event.score)
        event.accepted = False
        recovered.append(event)
    return recovered


def _scan_hybrid(path: Path, info: VideoInfo, width: int, height: int,
                 ignored: int, window_size: int, progress, cancel_event):
    """Decode two disjoint whole-window segments; discard both on any failure."""
    import concurrent.futures
    import queue
    import threading

    try:
        from video_decode import can_hybrid_decode, iter_segment_frames
        if not can_hybrid_decode(path, info):
            progress(0., '显卡并行解码不可用，改用 CPU 解码')
            return None
    except Exception as error:
        progress(0., f'显卡并行解码不可用，改用 CPU 解码：{error}')
        return None
    # A software pass is faster per frame than the NVIDIA download path on
    # tested machines, so give it the larger share while keeping whole windows.
    split = max(window_size, (round(info.frames * .64) // window_size) * window_size)
    if split >= info.frames - window_size:
        progress(0., '视频太短，改用 CPU 解码')
        return None

    local_cancel = threading.Event()

    class CombinedCancel:
        def is_set(self):
            return local_cancel.is_set() or (cancel_event is not None and cancel_event.is_set())

    combined_cancel = CombinedCancel()
    updates = queue.SimpleQueue()

    def worker(part: int, start: int, end: int | None, mode: str):
        overlap = 5 if part == 1 else 0
        frames = iter_segment_frames(path, info, width, height, start-overlap, end, mode,
                                     combined_cancel, lambda kind: updates.put(('decode', part, kind)))
        state = {}
        try:
            state['overlap'] = [next(frames) for _ in range(overlap)]
            events, count = _scan_windows(frames, start, window_size, info, ignored, combined_cancel,
                                           lambda count, size: updates.put(('progress', part, count, size)),
                                           state)
        finally:
            close = getattr(frames, 'close', None)
            if close is not None:
                close()
        return events, count, state

    totals = [[0, 0], [0, 0]]
    decoder = ['CPU 解码', '显卡解码']
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix='meteor-scan')
    callback_failed = False
    try:
        futures = [pool.submit(worker, 0, 0, split, 'cpu'),
                   pool.submit(worker, 1, split, None, 'nvidia')]
        pending = set(futures)
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                local_cancel.set()
            done, pending = concurrent.futures.wait(
                pending, timeout=.2, return_when=concurrent.futures.FIRST_COMPLETED)
            while not updates.empty():
                kind, part, value, *rest = updates.get()
                if kind == 'decode':
                    decoder[part] = {'cpu': 'CPU 解码', 'nvidia': '显卡解码',
                                     'cpu_fallback': '显卡不可用，已切 CPU 解码'}.get(value, value)
                else:
                    totals[part] = [value, rest[0]]
            count = totals[0][0] + totals[1][0]
            candidates = totals[0][1] + totals[1][1]
            if any(future.exception() for future in done):
                local_cancel.set()
            try:
                progress(min(99., count / max(1, info.frames) * 100.),
                         f'分析视频 {count}/{info.frames} 帧，候选 {candidates}（{decoder[0]} + {decoder[1]}）')
            except Exception:
                callback_failed = True
                local_cancel.set()
                raise
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError('扫描已取消')
        first_events, first_count, first_state = futures[0].result()
        second_events, second_count, second_state = futures[1].result()
        if first_count != split:
            raise RuntimeError('并行解码未返回完整视频段')
        if (len(first_state.get('tail', ())) < 5 or
                len(second_state.get('overlap', ())) != 5 or
                any(not np.array_equal(a, b) for a, b in
                    zip(first_state['tail'][-5:], second_state['overlap']))):
            raise RuntimeError('并行解码接缝画面不一致')
        # CFR MOV metadata can include a few discarded leading packets or
        # omit a few decoded tail frames. Large shortages still fail safely.
        tolerance = max(3, round(info.fps * .25))
        if abs(first_count + second_count - info.frames) > tolerance:
            raise RuntimeError('并行解码末段帧数与视频时长不符')
        events = first_events + second_events
        events.extend(_seam_events(first_state['tail'], second_state['head'],
                                   split, info, ignored,
                                   first_events[-96:] + second_events[:96]))
        return events
    except Exception as error:
        local_cancel.set()
        if callback_failed:
            raise
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError('扫描已取消') from error
        progress(0., f'并行扫描失败，改用 CPU 重扫：{error}')
        return None
    finally:
        local_cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)


def _persistent_patch(window: list[np.ndarray], minimum: np.ndarray,
                      line: tuple[int, int, int, int], length: float) -> bool:
    height, width = minimum.shape
    padding = round(max(12., min(30., length * .3)))
    x1, y1, x2, y2 = line
    left, top = max(0, min(x1, x2) - padding), max(0, min(y1, y2) - padding)
    right, bottom = min(width, max(x1, x2) + padding + 1), min(height, max(y1, y2) + padding + 1)
    reference = minimum[top:bottom, left:right]
    limit = max(20, round(reference.size * .02))
    persistent = 0
    for image in window:
        active = cv2.countNonZero(cv2.threshold(cv2.subtract(image[top:bottom, left:right], reference),
                                               18, 255, cv2.THRESH_BINARY)[1])
        if active >= limit:
            persistent += 1
            if persistent >= math.ceil(len(window) * .7):
                return True
    return False


def _axis_evidence(window: list[np.ndarray], minimum: np.ndarray,
                   line: tuple[int, int, int, int]) -> tuple[float, float, int, float, float, bool]:
    """Measure thin line contrast and one-way travel using only sampled pixels."""
    height, width = minimum.shape
    x1, y1, x2, y2 = line
    dx, dy = x2-x1, y2-y1
    length = max(1., math.hypot(dx, dy))
    samples = max(4, min(12, round(length / 4)))
    fraction = (np.arange(samples, dtype=np.float32) + .5) / samples
    cx, cy = x1 + fraction * dx, y1 + fraction * dy
    nx, ny = -dy / length, dx / length

    def coords(offsets):
        offsets = np.asarray(offsets, dtype=np.float32)
        xs = np.clip(np.rint(cx[:, None] + nx * offsets).astype(np.intp), 0, width-1)
        ys = np.clip(np.rint(cy[:, None] + ny * offsets).astype(np.intp), 0, height-1)
        return ys, xs

    core_y, core_x = coords((-1., 0., 1.))
    side_y, side_x = coords((-6., -5., -4., 4., 5., 6.))
    core_base = minimum[core_y, core_x].astype(np.float32)
    side_base = minimum[side_y, side_x].astype(np.float32)
    trace = []
    for image in window:
        core = np.maximum(0., image[core_y, core_x].astype(np.float32)-core_base).mean(axis=1)
        side = np.maximum(0., image[side_y, side_x].astype(np.float32)-side_base).mean(axis=1)
        trace.append(core-side)
    signal = np.asarray(trace, dtype=np.float32)
    peaks = np.argmax(signal, axis=0)
    strength = signal[peaks, np.arange(samples)]
    synchronous_cover = float(np.max(np.mean(signal >= 4., axis=1)))
    supported = strength >= 4.
    support = float(np.mean(supported))
    if np.count_nonzero(supported) < 2:
        return support, 0., 0, float(np.mean(np.maximum(0., strength))), synchronous_cover, False
    crosses_center = bool(np.any(peaks[supported] < len(window)//2) and
                          np.any(peaks[supported] >= len(window)//2))
    peak_frames = peaks[supported].astype(np.float32)
    span = int(peak_frames.max()-peak_frames.min())
    direction = 0.
    if span > 0:
        position = np.flatnonzero(supported).astype(np.float32)
        covariance = np.corrcoef(position, peak_frames)[0, 1]
        if np.isfinite(covariance):
            direction = abs(float(covariance))
    return (support, direction, span, float(np.mean(strength[supported])),
            synchronous_cover, crosses_center)


def _stack_events(window: list[np.ndarray], first_frame: int, info: VideoInfo,
                  ignored_rows: int, weak_threshold: int = 11,
                  bright_threshold: int = 14) -> list[VideoEvent]:
    if len(window) < 2:
        return []
    height, width = window[0].shape
    maximum = window[0].copy()
    minimum = window[0].copy()
    for image in window[1:]:
        cv2.max(maximum, image, dst=maximum)
        cv2.min(minimum, image, dst=minimum)
    residual = cv2.subtract(maximum, minimum)
    # Gaussian blur and a binary threshold cannot create a pixel above the
    # weak threshold if the unblurred temporal range never reaches it. Most
    # seconds in a long fixed-camera video contain no changing streak; avoid
    # Hough and connected components for those exact empty windows.
    if cv2.minMaxLoc(residual)[1] <= min(weak_threshold, bright_threshold):
        return []
    residual = cv2.GaussianBlur(residual, (3, 3), 0)
    if ignored_rows:
        residual[-ignored_rows:] = 0
    bright = cv2.threshold(residual, bright_threshold, 255, cv2.THRESH_BINARY)[1]
    if np.count_nonzero(bright) > bright.size * .09:
        event = VideoEvent(frame=first_frame, score=50, accepted=False)
        event.category, event.reason = 'flash', '大范围瞬间增亮，可能是闪电或曝光变化'
        event.thumbnail_frame, event.last_frame = first_frame, first_frame + len(window) - 1
        return [event]
    lines = cv2.HoughLinesP(bright, 1, np.pi / 180, 12, minLineLength=12, maxLineGap=7)
    candidates: list[tuple[float, tuple[int, int, int, int]]] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0, :]:
            length = math.hypot(int(x2) - int(x1), int(y2) - int(y1))
            if length < 12:
                continue
            candidates.append((length, (int(x1), int(y1), int(x2), int(y2))))
    # Connected temporal ridges recover short, dim streaks that Hough misses.
    weak = cv2.threshold(residual, weak_threshold, 255, cv2.THRESH_BINARY)[1]
    count, labels, stats, _ = cv2.connectedComponentsWithStats(weak, 8)
    for component in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[component])
        if area < 10 or max(w, h) < 9 or w * h > 500:
            continue
        yy, xx = np.nonzero(labels[y:y+h, x:x+w] == component)
        points = np.column_stack((xx + x, yy + y)).astype(np.float32)
        if len(points) < 4:
            continue
        center = points.mean(axis=0)
        eigenvalues, eigenvectors = np.linalg.eigh((points-center).T @ (points-center) / len(points))
        if eigenvalues[1] / max(.5, eigenvalues[0]) < 3.0:
            continue
        axis = eigenvectors[:, 1]
        projection = (points-center) @ axis
        endpoints = (center + projection.min() * axis, center + projection.max() * axis)
        line = tuple(int(np.clip(round(value), 0, (width-1 if index%2==0 else height-1)))
                     for index, value in enumerate((*endpoints[0], *endpoints[1])))
        length = math.hypot(line[2]-line[0], line[3]-line[1])
        if length >= 9:
            candidates.append((length, line))
    if not candidates:
        return []
    candidates.sort(reverse=True)
    selected: list[tuple[float, tuple[int, int, int, int]]] = []
    for length, line in candidates:
        center = ((line[0] + line[2]) / 2, (line[1] + line[3]) / 2)
        if any(math.dist(center, ((old[0] + old[2]) / 2, (old[1] + old[3]) / 2)) < 25
               for _, old in selected):
            continue
        selected.append((length, line))
        if len(selected) >= 32:
            break
    events = []
    supported_mask = cv2.dilate(weak, np.ones((3, 3), dtype=np.uint8))
    for length, (x1, y1, x2, y2) in selected:
        count = max(2, round(length))
        samples_x = np.clip(np.rint(np.linspace(x1, x2, count)).astype(np.int32), 0, width - 1)
        samples_y = np.clip(np.rint(np.linspace(y1, y2, count)).astype(np.int32), 0, height - 1)
        supported = supported_mask[samples_y, samples_x] > 0
        coverage = float(np.mean(supported))
        if coverage < .55:
            continue
        left, top = max(0, min(x1, x2) - 7), max(0, min(y1, y2) - 7)
        right, bottom = min(width, max(x1, x2) + 8), min(height, max(y1, y2) + 8)
        line_mask = np.zeros((bottom - top, right - left), dtype=np.uint8)
        cv2.line(line_mask, (x1 - left, y1 - top), (x2 - left, y2 - top), 255, 3)
        pixels = line_mask > 0
        baseline_roi = minimum[top:bottom, left:right]
        residual_roi = residual[top:bottom, left:right]
        flank_pixels = (cv2.dilate(line_mask, np.ones((13, 13), dtype=np.uint8)) > 0) & ~pixels
        core_contrast = float(np.mean(residual_roi[pixels]))
        side_contrast = float(np.mean(residual_roi[flank_pixels])) if np.any(flank_pixels) else 0.
        ridge_ratio = core_contrast / (side_contrast + 1.)
        changes = np.asarray([float(np.mean(cv2.subtract(image[top:bottom, left:right], baseline_roi)[pixels]))
                              for image in window])
        peak = int(np.argmax(changes))
        threshold = max(3., float(np.median(changes)) + 1.5 * float(np.std(changes)))
        active = np.flatnonzero(changes >= threshold)
        start = int(active.min()) if len(active) else max(0, peak - 1)
        end = int(active.max()) if len(active) else min(len(window) - 1, peak + 1)
        normalized = [x1 / max(1, width - 1), y1 / max(1, height - 1),
                      x2 / max(1, width - 1), y2 / max(1, height - 1)]
        (axis_support, axis_direction, axis_span, axis_strength,
         axis_synchronous_cover, axis_crosses_center) = (
            _axis_evidence(window, minimum, (x1, y1, x2, y2)))
        coherent_motion = (axis_support >= .6 and axis_direction >= .9
                           and 2 <= axis_span <= 22 and axis_strength >= 7
                           and length / axis_span >= 1.)
        score = int(np.clip(35 + length * .75 + float(changes[peak]) * .5
                            + (4 if ridge_ratio >= 1.7 else 0), 1, 100))
        if (length >= 20 and ridge_ratio < 2.2 and axis_strength < 16
                and axis_synchronous_cover >= .8):
            category, reason = 'ground', '亮团沿线同时扩散、峰值不集中，可能是车灯扫光'
        elif (length >= 20 and ridge_ratio < 2.1 and not coherent_motion
                and (axis_span >= 8 or axis_strength < 9)):
            category, reason = 'ground', '线轴亮峰缺乏单向快速推进，可能是灯光扩散'
        elif (length >= 20 and ridge_ratio < 2.3 and not coherent_motion and
              _persistent_patch(window, minimum, (x1, y1, x2, y2), length)):
            category, reason = 'ground', '局部亮团贯穿多数帧，可能是移动灯光'
        elif ridge_ratio < 1.5:
            category, reason = 'suspected', '线迹两侧同时增亮，需复核扩散灯光'
        elif length >= 20 and coverage >= .78 and end - start <= max(3, round(info.fps * .8)):
            category, reason = 'meteor', '短时连续轨迹'
        else:
            category, reason = 'suspected', '较弱的时域线迹，请复核'
        event = VideoEvent(frame=first_frame + start, score=score,
                           lines=[normalized], accepted=category == 'meteor')
        event.category, event.reason = category, reason
        event.thumbnail_frame = first_frame + peak
        event.last_frame = first_frame + end
        event.ridge_ratio = ridge_ratio
        event.temporal_concentration = float((changes[peak] - np.median(changes)) /
                                             (np.mean(np.abs(changes - np.median(changes))) + 1.))
        event.axis_support = axis_support
        event.axis_direction = axis_direction
        event.axis_span = axis_span
        event.axis_strength = axis_strength
        event.axis_synchronous_cover = axis_synchronous_cover
        event.axis_crosses_center = axis_crosses_center
        peak_roi = cv2.subtract(window[peak][top:bottom, left:right], baseline_roi)
        event.detected_brightness = round(float(np.percentile(peak_roi[pixels], 90)), 2)
        events.append(event)
    return events


def _classify_repeated(events: list[VideoEvent], width: int, height: int) -> None:
    # A blinking lamp in the same part of the frame should stay reviewable but
    # should not be added automatically to the exported meteor intervals.
    cells: dict[tuple[int, int], list[tuple[VideoEvent, float, float, float]]] = {}
    for event in events:
        if not event.lines:
            continue
        x1, y1, x2, y2 = event.lines[0]
        cx, cy = (x1 + x2) * width / 2, (y1 + y2) * height / 2
        length = math.hypot((x2 - x1) * width, (y2 - y1) * height)
        cells.setdefault((round(cx / 12), round(cy / 12)), []).append((event, cx, cy, length))
    for group in cells.values():
        for event, cx, cy, length in group:
            if length >= 20:
                continue
            nearby = []
            cell_x, cell_y = round(cx / 12), round(cy / 12)
            for x in range(cell_x - 1, cell_x + 2):
                for y in range(cell_y - 1, cell_y + 2):
                    nearby.extend((other, ox, oy) for other, ox, oy, other_length in cells.get((x, y), ())
                                  if other_length < 20 and math.hypot(cx - ox, cy - oy) < 12)
            if len(nearby) < 5:
                continue
            frames = [other.frame for other, _, _ in nearby]
            if max(frames) - min(frames) < 50:
                continue
            event.category = 'ground'
            event.reason = '同一位置重复出现，可能是固定灯光或飞机航灯'
            event.accepted = False


def _classify_diffuse_repeated(events: list[VideoEvent], fps: float,
                               width: int, height: int) -> None:
    """Require both broad source signal and recurring position before exclusion."""
    cells: dict[tuple[int, int], list[tuple[VideoEvent, float, float]]] = {}
    for event in events:
        if not event.lines or getattr(event, 'ridge_ratio', 10.) >= 1.6:
            continue
        x1, y1, x2, y2 = event.lines[0]
        length = math.hypot((x2-x1)*width, (y2-y1)*height)
        if length >= 50:
            continue
        cx, cy = (x1+x2)*width/2, (y1+y2)*height/2
        cells.setdefault((round(cx/30), round(cy/30)), []).append((event, cx, cy))
    for group in cells.values():
        for event, cx, cy in group:
            x1, y1, x2, y2 = event.lines[0]
            length = math.hypot((x2-x1)*width, (y2-y1)*height)
            span = getattr(event, 'axis_span', 0)
            if (getattr(event, 'axis_support', 0.) >= .6
                    and getattr(event, 'axis_direction', 0.) >= .8
                    and 2 <= span <= 12
                    and getattr(event, 'axis_strength', 0.) >= 9.
                    and length / span >= 1.2):
                continue
            neighborhood = []
            key_x, key_y = round(cx/30), round(cy/30)
            for x in range(key_x-2, key_x+3):
                for y in range(key_y-2, key_y+3):
                    neighborhood.extend(other for other, ox, oy in cells.get((x, y), ())
                                        if math.hypot(cx-ox, cy-oy) <= 40)
            if len(neighborhood) < 4:
                continue
            frames = [other.frame for other in neighborhood]
            if max(frames)-min(frames) < fps * 5:
                continue
            event.category = 'ground'
            event.reason = '低横向对比亮团在同一区域多次出现'
            event.accepted = False


def _classify_local_sweeps(events: list[VideoEvent], fps: float,
                           width: int, height: int) -> None:
    """Reject weak fragments along a locally witnessed multi-light sweep."""
    scale = width / 960.
    cell = max(16., 64. * scale)
    ground: dict[tuple[int, int, int], list[tuple[VideoEvent, float, float, float]]] = {}
    for event in events:
        if event.category != 'ground' or not event.lines:
            continue
        x1, y1, x2, y2 = event.lines[0]
        dx, dy = (x2-x1)*width, (y2-y1)*height
        cx, cy = (x1+x2)*width/2, (y1+y2)*height/2
        angle = math.atan2(dy, dx) % math.pi
        key = (int(event.frame / (fps*2)), round(cx/cell), round(cy/cell))
        ground.setdefault(key, []).append((event, cx, cy, angle))
    for event in events:
        if event.category not in ('meteor', 'suspected') or not event.lines:
            continue
        if (getattr(event, 'ridge_ratio', 10.) >= 2.2 or
                getattr(event, 'axis_strength', 100.) >= 16.):
            continue
        x1, y1, x2, y2 = event.lines[0]
        dx, dy = (x2-x1)*width, (y2-y1)*height
        length = math.hypot(dx, dy)
        if length < 20.*scale:
            continue
        ux, uy = dx/length, dy/length
        cx, cy = (x1+x2)*width/2, (y1+y2)*height/2
        angle = math.atan2(dy, dx) % math.pi
        time_cell, gx, gy = int(event.frame / (fps*2)), round(cx/cell), round(cy/cell)
        offsets = []
        for tb in range(time_cell-1, time_cell+2):
            for xx in range(gx-2, gx+3):
                for yy in range(gy-2, gy+3):
                    for other, ox, oy, other_angle in ground.get((tb, xx, yy), ()):
                        if abs(other.frame-event.frame) > fps*1.2:
                            continue
                        angle_delta = abs(math.atan2(math.sin(angle-other_angle),
                                                      math.cos(angle-other_angle)))
                        angle_delta = min(angle_delta, math.pi-angle_delta)
                        if angle_delta > math.radians(20):
                            continue
                        px, py = ox-cx, oy-cy
                        parallel, perpendicular = px*ux+py*uy, abs(px*uy-py*ux)
                        if (abs(parallel) <= max(90.*scale, min(120.*scale, length*1.3))
                                and perpendicular <= 16.*scale):
                            offsets.append(parallel)
        if len(offsets) >= 2 and max(offsets)-min(offsets) >= 18.*scale:
            event.category = 'ground'
            event.reason = '同一时段邻近多条同向散射灯迹，可能是车灯扫光'
            event.accepted = False


def _classify_dense_fixed_lights(events: list[VideoEvent], fps: float,
                                 width: int, height: int) -> None:
    """Exclude rare escapes from a fixed lamp repeated across many distinct seconds.

    Cell summaries cap their second sets, keeping long-video work linear in the
    number of candidates. A clear, fast one-off track through a lamp remains.
    """
    cell = max(5., 15. * width / 960.)
    cells: dict[tuple[int, int], dict] = {}
    geometry = []
    for event in events:
        if not event.lines:
            geometry.append(None)
            continue
        x1, y1, x2, y2 = event.lines[0]
        cx, cy = (x1+x2)*width/2, (y1+y2)*height/2
        length = math.hypot((x2-x1)*width, (y2-y1)*height)
        geometry.append((cx, cy, length))
        key = (int(cx//cell), int(cy//cell))
        group = cells.setdefault(key, {'count': 0, 'ground': 0, 'seconds': set(),
                                       'first': event.frame, 'last': event.frame,
                                       'sum_x': 0., 'sum_y': 0.})
        group['count'] += 1
        group['ground'] += event.category == 'ground'
        if len(group['seconds']) < 20:
            group['seconds'].add(int(event.frame/fps))
        group['first'] = min(group['first'], event.frame)
        group['last'] = max(group['last'], event.frame)
        group['sum_x'] += cx
        group['sum_y'] += cy
    hot = {}
    for key, group in cells.items():
        count = group['count']
        if (count >= 25 and len(group['seconds']) >= 20 and
                group['last']-group['first'] >= fps*60 and
                group['ground']/count >= .9):
            hot[key] = (group['sum_x']/count, group['sum_y']/count)
    for event, point in zip(events, geometry):
        if (point is None or event.category not in ('meteor', 'suspected') or
                (getattr(event, 'axis_direction', 0.) >= .95 and
                 getattr(event, 'axis_strength', 0.) >= 18.)):
            continue
        cx, cy, _length = point
        gx, gy = int(cx//cell), int(cy//cell)
        near_hot_cell = False
        for xx in range(gx-1, gx+2):
            for yy in range(gy-1, gy+2):
                center = hot.get((xx, yy))
                if center and math.hypot(cx-center[0], cy-center[1]) <= cell:
                    near_hot_cell = True
                    break
            if near_hot_cell:
                break
        if near_hot_cell:
            event.category = 'ground'
            event.reason = '同一小区域跨多分钟反复出现的固定灯团，请复核'
            event.accepted = False


def _merge_adjacent(events: list[VideoEvent], fps: float, width: int, height: int) -> list[VideoEvent]:
    """Join trajectory pieces crossing one-second windows without joining nearby unrelated flashes."""
    ordered = sorted(events, key=lambda event: event.frame)
    removed: set[int] = set()
    for index, first in enumerate(ordered):
        if index in removed or not first.lines or first.category != 'meteor':
            continue
        first_line = first.lines[0]
        changed = True
        while changed:
            changed = False
            for next_index in range(index + 1, len(ordered)):
                second = ordered[next_index]
                if second.frame - first.last_frame > fps * 1.5:
                    break
                if next_index in removed or not second.lines or second.category != 'meteor':
                    continue
                second_line = second.lines[0]
                points_a = [(first_line[0] * width, first_line[1] * height),
                            (first_line[2] * width, first_line[3] * height)]
                points_b = [(second_line[0] * width, second_line[1] * height),
                            (second_line[2] * width, second_line[3] * height)]
                delta = min(math.dist(a, b) for a in points_a for b in points_b)
                direction_a = math.atan2(points_a[1][1] - points_a[0][1],
                                         points_a[1][0] - points_a[0][0])
                direction_b = math.atan2(points_b[1][1] - points_b[0][1],
                                         points_b[1][0] - points_b[0][0])
                angle = abs(math.atan2(math.sin(direction_a - direction_b),
                                       math.cos(direction_a - direction_b)))
                angle = min(angle, math.pi - angle)
                if delta > 26 or (angle > math.radians(25) and
                                  not (delta < 18 and second.frame <= first.last_frame + fps * .25)):
                    continue
                first.last_frame = max(first.last_frame, second.last_frame)
                first._metric_lines = (getattr(first, '_metric_lines', list(first.lines)) +
                                       getattr(second, '_metric_lines', list(second.lines)))
                values = (getattr(first, 'detected_brightness', None),
                          getattr(second, 'detected_brightness', None))
                present = [value for value in values if value is not None]
                first.detected_brightness = max(present) if present else None
                if second.score > first.score:
                    first.score = second.score
                    first.thumbnail_frame = second.thumbnail_frame
                    first.lines = second.lines
                    for name in ('ridge_ratio', 'axis_support', 'axis_direction',
                                 'axis_span', 'axis_strength', 'axis_synchronous_cover',
                                 'temporal_concentration'):
                        if hasattr(second, name):
                            setattr(first, name, getattr(second, name))
                first_line = second_line
                first.reason = '跨时段连续流星轨迹'
                removed.add(next_index)
                changed = True
    return [event for index, event in enumerate(ordered) if index not in removed]


def _classify_slow_tracks(events: list[VideoEvent], fps: float, width: int, height: int) -> None:
    """Flag long-lived moving points, leaving brief fireballs untouched."""
    ordered = sorted((event for event in events if event.lines and event.category in ('meteor', 'suspected')),
                     key=lambda event: event.frame)
    for index, start in enumerate(ordered):
        if start.category not in ('meteor', 'suspected'):
            continue
        chain = [start]
        heading = None
        for later in ordered[index + 1:]:
            if later.frame - chain[-1].frame > fps * 2.5:
                break
            if later.frame - chain[-1].frame < fps * .55:
                continue
            old = chain[-1].lines[0]
            new = later.lines[0]
            old_center = ((old[0] + old[2]) * width / 2, (old[1] + old[3]) * height / 2)
            new_center = ((new[0] + new[2]) * width / 2, (new[1] + new[3]) * height / 2)
            motion = (new_center[0] - old_center[0], new_center[1] - old_center[1])
            travel = math.hypot(*motion)
            if travel < 2 or travel > 45:
                continue
            if heading is not None and motion[0] * heading[0] + motion[1] * heading[1] < .7 * travel * math.hypot(*heading):
                continue
            heading = motion
            chain.append(later)
        if len(chain) < 4 or chain[-1].frame - chain[0].frame < fps * 3:
            continue
        category = 'aircraft' if any(item.score >= 75 for item in chain) else 'satellite'
        reason = '多秒持续沿同一方向移动，可能是飞机' if category == 'aircraft' else '多秒持续慢速移动，可能是卫星'
        for item in chain:
            item.category, item.reason, item.accepted = category, reason, False
