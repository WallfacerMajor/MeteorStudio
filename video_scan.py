"""Streaming candidate scan for the video interval editor.

Scaled frames feed a single source-motion tracker, including across temporal
and decoder boundaries. Stationary glow extends an observed flight only.
"""
from __future__ import annotations

from collections import deque
from itertools import islice
import math
from pathlib import Path
from typing import Callable

import numpy as np

from video_meteor_core import VideoEvent, VideoInfo, probe_video
from video_interference import classify_moving_interference
from video_decode import iter_segment_frames
from video_continuous_track import ContinuousTrackScanner, deduplicate_tracks


_DECODE_LABELS = {'cpu': 'CPU 解码', 'nvidia': '显卡解码',
                  'cpu_fallback': '显卡不可用，已切 CPU 解码'}


def _frames(path: Path, info: VideoInfo, width: int, height: int,
            cancel_event=None, decode_mode: str = 'auto', decode_status=None):
    yield from iter_segment_frames(path, info, width, height,
                                   mode=decode_mode, cancel_event=cancel_event,
                                   decode_status=decode_status)


def scan_video(path: Path, ignore_bottom_percent: float,
               progress: Callable[[float, str], None], cancel_event=None,
               decode_mode: str = 'auto', ground_exclusion: dict | None = None) -> tuple[VideoInfo, list[VideoEvent]]:
    """Scan scaled frames once with bounded history and continuous motion."""
    path = Path(path)
    info = probe_video(path)
    from video_ground_mask import VideoGroundSamples

    scene = VideoGroundSamples()
    width = min(960, info.width)
    height = max(2, round(info.height * width / info.width / 2) * 2)
    ignored = round(height * np.clip(ignore_bottom_percent, 0, 80) / 100)
    excluded = None
    if ground_exclusion:
        from video_ground_mask import decode_mask
        excluded = decode_mask(ground_exclusion, width, height)
        if not np.any(excluded):
            excluded = None
    window_size = max(2, round(info.fps))
    mode = str(decode_mode).lower()
    if mode not in ('auto', 'cpu', 'nvidia', 'hybrid'):
        raise ValueError(f'不支持的视频解码模式：{decode_mode}')
    decode_label = 'CPU 解码'

    def decoder_status(kind: str) -> None:
        nonlocal decode_label
        decode_label = _DECODE_LABELS.get(kind, kind)

    def report(count: int, candidate_count: int) -> None:
        progress(min(99., count / max(1, info.frames) * 100.),
                 f'分析视频 {count}/{info.frames} 帧，已验证运动轨迹 {candidate_count}（{decode_label}）')

    events = None
    use_hybrid = (mode == 'hybrid' or
                  (mode == 'auto' and info.duration >= 120 and info.width >= 1920))
    if use_hybrid:
        progress(0., '检查 CPU + 显卡并行解码')
        events = _scan_hybrid(path, info, width, height, ignored, window_size,
                              progress, cancel_event, excluded, scene.observe)
        if events is None:
            mode = 'cpu'
            scene = VideoGroundSamples()
    if events is None:
        frames = _frames(path, info, width, height, cancel_event=cancel_event,
                         decode_mode=mode, decode_status=decoder_status)
        events, processed = _scan_track_stream(frames, 0, window_size, info, ignored,
                                          cancel_event, report, excluded_mask=excluded,
                                          scene_observer=scene.observe)
    else:
        processed = getattr(info, 'frames', 0)
    if not events and processed == 0:
        raise RuntimeError('视频没有可解码的画面')
    events.sort(key=lambda item: item.frame)
    _classify_slow_tracks(events, info.fps, width, height)
    events = classify_moving_interference(events, info.fps, width, height)
    from video_metrics import infer_event_metrics
    for event in events:
        infer_event_metrics(event, info, scanned=True)
    if events:
        progress(99., "正在估计天空范围和全片灯光变化")
    info._ground_evidence = scene.finish(path, info, cancel_event) if events else None
    progress(100., f'扫描完成：{len(events)} 个待审核候选')
    return info, events


def _scan_track_stream(frames, first_frame: int, report_step: int, info: VideoInfo,
                       ignored: int, cancel_event, report, tail=None,
                       excluded_mask=None, tracker=None, finish=True,
                       scene_observer=None) -> tuple[list[VideoEvent], int]:
    if tracker is None:
        tracker = ContinuousTrackScanner(info, ignored, excluded_mask)
    processed = owned_closed = counted = 0
    last_report = None

    def report_owned():
        nonlocal counted, owned_closed, last_report
        owned_closed += sum(event.frame >= first_frame for event in tracker.events[counted:])
        counted = len(tracker.events)
        open_glow = sum(glow.turn_deadline < 0 and glow.event.frame >= first_frame for glow in tracker.glows)
        state = processed, owned_closed + open_glow
        if state != last_report:
            report(*state)
            last_report = state

    try:
        for image in frames:
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError('扫描已取消')
            if scene_observer is not None:
                scene_observer(image)
            tracker.feed(first_frame + processed, image)
            if tail is not None:
                tail.append(image)
            processed += 1
            if processed % report_step == 0:
                report_owned()
        events = tracker.finish() if finish else tracker.events
        if processed:
            report_owned()
        return events, processed
    finally:
        close = getattr(frames, 'close', None)
        if close is not None:
            close()


def _scan_hybrid(path: Path, info: VideoInfo, width: int, height: int,
                 ignored: int, window_size: int, progress, cancel_event, excluded_mask=None,
                 scene_observer=None):
    """Decode two analysis segments with a checked, bounded pre-roll."""
    import concurrent.futures
    import queue
    import threading

    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError('扫描已取消')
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
    prefix = ContinuousTrackScanner(info, ignored, excluded_mask)
    prefix_tail = deque(maxlen=5)
    prefix_frames = iter_segment_frames(path, info, width, height, 0, None, 'cpu',
                                        combined_cancel, lambda kind: updates.put(('decode', 0, kind)))

    def prefix_worker():
        # Leave the CPU pipe open at the split, with bounded read-ahead.
        _, count = _scan_track_stream(
            islice(prefix_frames, split), 0, window_size, info, ignored, combined_cancel,
            lambda count, size: updates.put(('progress', 0, count, size)),
            prefix_tail, tracker=prefix, finish=False, scene_observer=scene_observer)
        if count != split:
            raise RuntimeError('CPU 解码未返回完整首段')
        return count

    def suffix_worker():
        tracker = ContinuousTrackScanner(info, ignored, excluded_mask)
        horizon = tracker.max_flight + tracker.max_afterglow + tracker.lag + 4
        start = max(0, split - horizon)
        frames = iter_segment_frames(path, info, width, height, start, None, 'nvidia',
                                     combined_cancel, lambda kind: updates.put(('decode', 1, kind)),
                                     allow_fallback=False)
        try:
            check_frames = deque(maxlen=5)
            for position in range(start, split):
                image = next(frames, None)
                if image is None:
                    raise RuntimeError('显卡预读未返回完整接缝')
                check_frames.append(image)
                tracker.feed(position, image)
            events, count = _scan_track_stream(
                frames, split, window_size, info, ignored, combined_cancel,
                lambda count, size: updates.put(('progress', 1, count, size)), tracker=tracker,
                scene_observer=scene_observer)
        finally:
            close = getattr(frames, 'close', None)
            if close is not None:
                close()
        return events, count, check_frames

    totals = [[0, 0], [0, 0]]
    decoder = ['CPU 解码', '等待显卡解码']
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix='meteor-scan')
    callback_failed = False
    try:
        first = pool.submit(prefix_worker)
        second = pool.submit(suffix_worker)
        pending = {first, second}
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                local_cancel.set()
            done, pending = concurrent.futures.wait(
                pending, timeout=.2, return_when=concurrent.futures.FIRST_COMPLETED)
            while not updates.empty():
                kind, part, value, *rest = updates.get()
                if kind == 'decode':
                    decoder[part] = _DECODE_LABELS.get(value, value)
                else:
                    totals[part] = [value, rest[0]]
            count = totals[0][0] + totals[1][0]
            candidates = totals[0][1] + totals[1][1]
            if first in done and first.exception() is not None:
                local_cancel.set()
            try:
                progress(min(99., count / max(1, info.frames) * 100.),
                         f'分析视频 {count}/{info.frames} 帧，已验证运动轨迹 {candidates}（{decoder[0]} + {decoder[1]}）')
            except Exception:
                callback_failed = True
                local_cancel.set()
                raise
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError('扫描已取消')
        first_count = first.result()
        try:
            second_events, second_count, overlap = second.result()
            if (len(prefix_tail) != 5 or len(overlap) != 5 or
                    any(not np.array_equal(a, b) for a, b in zip(prefix_tail, overlap))):
                raise RuntimeError('并行解码接缝画面不一致')
            # CFR MOV metadata can count leading discard packets or omit
            # some decoded tail frames. Preserve the existing tolerance.
            tolerance = max(3, round(info.fps * .25))
            if abs(first_count + second_count - info.frames) > tolerance:
                raise RuntimeError('并行解码末段帧数与视频时长不符')
        except Exception as error:
            # Retain the prefix tracker itself, including in-flight movement,
            # glow, and its reference history. Only analyze the CPU suffix.
            try:
                progress(min(99., split / info.frames * 100.),
                         f'显卡末段未通过校验，保留首段并从第 {split} 帧继续 CPU 分析：{error}')
            except Exception:
                callback_failed = True
                raise
            def report_recovery(count, size):
                nonlocal callback_failed
                try:
                    progress(min(99., (split + count) / info.frames * 100.),
                             f'分析视频 {split + count}/{info.frames} 帧，已验证运动轨迹 {size}（CPU 解码）')
                except Exception:
                    callback_failed = True
                    raise

            events, count = _scan_track_stream(prefix_frames, split, window_size, info, ignored,
                                               combined_cancel, report_recovery, tracker=prefix)
            if not count:
                raise RuntimeError('CPU 解码未返回剩余视频画面')
            return events
        return deduplicate_tracks(prefix.finish() + second_events)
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
        close = getattr(prefix_frames, 'close', None)
        if close is not None:
            close()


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
    from video_metrics import merge_event_measurements

    ordered = sorted(events, key=lambda event: event.frame)
    removed: set[int] = set()
    for index, first in enumerate(ordered):
        if (index in removed or not first.lines or first.category != 'meteor' or
                getattr(first, 'track_lifecycle', None)):
            continue
        first_line = first.lines[0]
        changed = True
        while changed:
            changed = False
            for next_index in range(index + 1, len(ordered)):
                second = ordered[next_index]
                if second.frame - first.last_frame - 1 > max(1, round(fps * .25)):
                    break
                if (next_index in removed or not second.lines or second.category != 'meteor' or
                        getattr(second, 'track_lifecycle', None)):
                    continue
                second_line = second.lines[0]
                points_a = [(first_line[0] * width, first_line[1] * height),
                            (first_line[2] * width, first_line[3] * height)]
                points_b = [(second_line[0] * width, second_line[1] * height),
                            (second_line[2] * width, second_line[3] * height)]
                ax, ay = points_a[1][0]-points_a[0][0], points_a[1][1]-points_a[0][1]
                bx, by = points_b[1][0]-points_b[0][0], points_b[1][1]-points_b[0][1]
                alen, blen = math.hypot(ax, ay), math.hypot(bx, by)
                scale = width / 960
                if min(alen, blen) < 6*scale:
                    continue
                if abs(ax*bx+ay*by)/(alen*blen) < math.cos(math.radians(18)):
                    continue
                dx = points_b[0][0]-points_a[0][0] + (bx-ax)/2
                dy = points_b[0][1]-points_a[0][1] + (by-ay)/2
                if abs(dx*ay-dy*ax)/alen > 7*scale:
                    continue
                if min(math.dist(a, b) for a in points_a for b in points_b) > 26*scale:
                    continue
                merge_event_measurements(first, second, width, height)
                first_line = second_line
                first.reason = '跨时段连续流星轨迹'
                removed.add(next_index)
                changed = True
    return [event for index, event in enumerate(ordered) if index not in removed]


def _merge_source_validated_bridges(events: list[VideoEvent], video_path: Path,
                                    info: VideoInfo, cancel_event=None,
                                    excluded_mask=None) -> list[VideoEvent]:
    """Join only ambiguous meteor pairs whose local raw pixels continue moving."""
    from video_metrics import _same_trajectory, merge_event_measurements
    from video_track_bridge import short_gap_geometry, verify_short_gap

    ordered = sorted(events, key=lambda event: event.frame)
    removed: set[int] = set()
    verified: list[VideoEvent] = []
    for index, first in enumerate(ordered):
        if (index in removed or first.category != "meteor" or first.score < 70 or
                getattr(first, "track_lifecycle", None)):
            continue
        for next_index in range(index + 1, len(ordered)):
            second = ordered[next_index]
            if second.frame - first.last_frame > round(1.2 * info.fps) + 1:
                break
            if (next_index in removed or second.category != "meteor" or second.score < 70 or
                    getattr(second, "track_lifecycle", None) or
                    not short_gap_geometry(first, second, info.fps, info.width, info.height)):
                continue
            bridge = {}
            if not verify_short_gap(video_path, first, second, info.fps,
                                    info.width, info.height, cancel_event,
                                    debug=bridge, excluded_mask=excluded_mask):
                continue
            merge_event_measurements(first, second, info.width, info.height)
            evidence = getattr(first, "source_motion_evidence", {})
            positions = [position for position in bridge.get("positions", ()) if math.isfinite(position)]
            if positions:
                direction = float(bridge["correlation"])
                if direction >= .85 and len(positions) > evidence.get("flight_frames", 0):
                    evidence = {**evidence, "verified": True, "direction": direction,
                                "flight_frames": len(positions), "analysis_width": info.width,
                                "travel_px": positions[-1]-positions[0],
                                "displacement_px": positions[-1]-positions[0]}
            if evidence:
                first.source_motion_evidence = evidence
            first.reason = "局部原片逐帧确认的连续流星轨迹"
            removed.add(next_index)
            verified.append(first)
    if verified:
        for event in ordered:
            if event.category != "suspected" or event in verified or not event.lines:
                continue
            parent = next((meteor for meteor in verified
                           if meteor.frame <= event.frame <= meteor.last_frame and
                           event.last_frame <= meteor.last_frame + 1 and
                           _same_trajectory(meteor, event, info.width, info.height)), None)
            if parent is not None:
                event.source_bridge_duplicate_of = parent.frame
                event.accepted = False
                event.reason = "已并入逐帧确认的同一颗流星；可单独复核"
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
