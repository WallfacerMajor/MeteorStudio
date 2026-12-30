"""Local source-pixel timing review for already detected video meteors.

This pass never scans the complete movie.  It reads short, merged windows
around accepted automatic candidates, tracks positive line-core residuals,
and returns a separate project object.  Manual decisions and source files are
not changed.
"""
from __future__ import annotations

import copy
import math
import os
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from threading import Event
from typing import Callable

import cv2
import numpy as np

import video_decode
from video_candidate_scoring import candidate_meteor_ranges, rebuild_intervals
from video_intervals import VideoInterval, partition_intervals
from video_keyframes import source_streams
from video_metrics import distinct_trajectory
from video_meteor_core import VideoInfo, ffmpeg_executable, ffprobe_executable
from video_review_windows import ReviewWindowCursor


TIMING_VERSION = "r39-local-v1"
_MAX_CROP_BYTES = 128 * 1024 * 1024
_PARALLEL_GRAY_BYTES = 64 * 1024 * 1024
_MIN_PARALLEL_FRAMES = 80


@dataclass
class _Job:
    index: int
    first: int
    stop: int
    box: tuple[int, int, int, int]
    line: np.ndarray
    images: list[np.ndarray] = field(default_factory=list)
    allowed: np.ndarray | None = None


def _cancelled(cancel_event) -> bool:
    if cancel_event is None:
        return False
    if hasattr(cancel_event, "is_set"):
        return bool(cancel_event.is_set())
    if hasattr(cancel_event, "cancelled"):
        value = cancel_event.cancelled
        return bool(value() if callable(value) else value)
    return False


def _check_cancel(cancel_event) -> None:
    if _cancelled(cancel_event):
        raise RuntimeError("任务已取消")


class _DecodeCancellation:
    def __init__(self, event, stop=None):
        self.event = event
        self.stop = stop

    def is_set(self):
        return _cancelled(self.event) or (self.stop is not None and self.stop.is_set())


def _crop_decoder(window: ReviewWindowCursor) -> tuple[str, int] | None:
    """Match OpenCV's FFmpeg BGR conversion on standard progressive AVC."""
    if not window.can_reuse():
        return None
    return _standard_crop_info(window.path, window.info)


def _standard_crop_info(path: Path, info: VideoInfo) -> tuple[str, int] | None:
    ffmpeg = ffmpeg_executable()
    if not ffmpeg:
        return None
    try:
        video = [stream for stream in source_streams(ffprobe_executable(), path)
                 if stream.get("codec_type") == "video"]
        if len(video) != 1:
            return None
        stream = video[0]
        if (stream.get("codec_name") != "h264" or stream.get("codec_tag_string") != "avc1" or
                stream.get("pix_fmt") != "yuv420p" or stream.get("color_range") not in (None, "tv", "unknown") or
                stream.get("field_order") not in (None, "progressive", "unknown") or
                stream.get("start_pts") != 0 or
                stream.get("tags", {}).get("rotate") not in (None, "0") or
                any(row.get("side_data_type") == "Display Matrix" or row.get("rotation")
                    for row in stream.get("side_data_list", ())) or
                (stream.get("width"), stream.get("height")) != (info.width, info.height) or
                int(stream.get("nb_frames") or 0) != info.frames or
                Fraction(stream["avg_frame_rate"]) != Fraction(stream["r_frame_rate"]) or
                abs(float(Fraction(stream["r_frame_rate"])) - info.fps) > .001):
            return None
        step = 1 / (Fraction(stream["time_base"]) * Fraction(stream["r_frame_rate"]))
        if step <= 0 or step.denominator != 1:
            return None
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, ZeroDivisionError,
            subprocess.SubprocessError):
        return None
    return ffmpeg, step.numerator


def _decode_crop_group(decoder, path, group, group_end, info, cancel_event, *, threads=None):
    """Read exact BGR crops, publishing the group only after all reads pass."""
    width, height = info.width, info.height
    ffmpeg, ticks_per_frame = decoder
    span = group_end - group[0].first
    if len(group) > 4 or sum(job.stop - job.first for job in group) > span * 1.2:
        return None
    if width % 2 or height % 2:
        return None
    if sum((x1 - x0) * (y1 - y0) * (job.stop - job.first)
           for job in group for x0, y0, x1, y1 in (job.box,)) > _MAX_CROP_BYTES:
        return None

    crops = {}
    decoder_threads = min(16, max(1, os.cpu_count() or 8)) if threads is None else threads
    filter_threads = 2 if threads is None else 1
    cancellation = _DecodeCancellation(cancel_event) if cancel_event is not None else None
    for job in group:
        _check_cancel(cancel_event)
        left, top, right, bottom = job.box
        # Keep the crop on the source chroma grid. The final ROI can have
        # odd bounds after conversion to BGR, exactly as in the OpenCV path.
        x0, y0 = left & ~1, top & ~1
        w, h = ((right + 1) & ~1) - x0, ((bottom + 1) & ~1) - y0
        if w * h > width * height // 4:
            return None
        length = job.stop - job.first
        first_pts, last_pts = job.first * ticks_per_frame, (job.stop - 1) * ticks_per_frame
        command = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                   "-threads", str(decoder_threads),
                   "-copyts", "-ss", f"{max(0, job.first - 2) / info.fps:.9f}", "-noautorotate",
                   "-i", str(path), "-map", "0:v:0", "-an", "-sn",
                   "-vf", f"select='between(pts,{first_pts},{last_pts})',crop={w}:{h}:{x0}:{y0},"
                          "scale=in_color_matrix=bt601:in_range=tv:flags=bicubic,format=bgr24",
                   "-filter_threads", str(filter_threads), "-threads:v", "1", "-fps_mode", "passthrough",
                   "-frames:v", str(length), "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        images = []
        try:
            with closing(video_decode._ffmpeg_frames(command, w * 3, h, cancellation)) as frames:
                for bgr in frames:
                    _check_cancel(cancel_event)
                    roi = bgr.reshape(h, w, 3)[top - y0:bottom - y0, left - x0:right - x0]
                    images.append(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY))
        except (OSError, RuntimeError, cv2.error):
            _check_cancel(cancel_event)
            return None
        if len(images) != length:
            return None
        crops[job.index] = images
    return crops


def _geometry(candidate: dict, width: int, height: int) -> tuple[tuple[int, int, int, int], np.ndarray] | None:
    lines = candidate.get("lines") or []
    if not lines:
        return None
    # The longest existing fitted line best describes the actual track axis.
    line = max(lines, key=lambda value: math.hypot((value[2] - value[0]) * width,
                                                    (value[3] - value[1]) * height))
    points = np.asarray(line, np.float32) * [width, height, width, height]
    if not np.all(np.isfinite(points)):
        return None
    x0, y0, x1, y1 = map(float, points)
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 8:
        return None
    margin = int(min(100, max(45, length * .3)))
    left = max(0, math.floor(min(x0, x1)) - margin)
    top = max(0, math.floor(min(y0, y1)) - margin)
    right = min(width, math.ceil(max(x0, x1)) + margin + 1)
    bottom = min(height, math.ceil(max(y0, y1)) + margin + 1)
    if right - left < 16 or bottom - top < 16:
        return None
    return (left, top, right, bottom), points


def _profile(job: _Job, candidate: dict) -> dict:
    left, top, _, _ = job.box
    x0, y0, x1, y1 = job.line
    p0 = np.array((x0 - left, y0 - top), np.float32)
    p1 = np.array((x1 - left, y1 - top), np.float32)
    vector = p1 - p0
    length = float(np.linalg.norm(vector))
    axis = vector / length
    yy, xx = np.indices(job.images[0].shape, dtype=np.float32)
    along = (xx - p0[0]) * axis[0] + (yy - p0[1]) * axis[1]
    across = np.abs((xx - p0[0]) * axis[1] - (yy - p0[1]) * axis[0])
    corridor = (across < 14) & (along >= -45) & (along <= length + 45)
    if corridor.sum() < 20:
        return {"accepted": False, "reason": "empty corridor"}
    shape_mask = (across <= 24) & (along >= -35) & (along <= length + 35)
    measurement = corridor | shape_mask
    samples = np.stack([image[measurement] for image in job.images], axis=-1)
    background = np.median(samples, axis=-1, overwrite_input=True).astype(np.float32)
    corridor_background = background[corridor[measurement]]
    peaks: list[float] = []
    supports: list[int] = []
    centers: list[float] = []
    weights = np.zeros(along.shape, dtype=np.float32)
    for image in job.images:
        values = np.maximum(image[corridor] - corridor_background, 0)
        peaks.append(float(values.max()))
        strong = values >= 7
        supports.append(int(strong.sum()))
        # Retain the original summation order for exact motion and score output.
        weights[corridor] = values * strong
        mass = float(weights.sum())
        centers.append(float((weights * along).sum() / mass) if mass > 0 else float("nan"))
    old_start = int(candidate["frame"])
    old_stop = int(candidate.get("last_frame", old_start)) + 1
    core_lo, core_hi = old_start - job.first, old_stop - job.first
    old_peak = max(peaks[core_lo:core_hi], default=0)
    old_support = max(supports[core_lo:core_hi], default=0)
    noise = float(np.percentile(peaks, 25))
    threshold = max(14.0, noise + 10.0, .18 * old_peak)
    support_limit = max(5, int(.07 * old_support))
    active = [peak >= threshold and support >= support_limit
              for peak, support in zip(peaks, supports)]
    seeds = [i for i in range(core_lo, core_hi) if active[i]]
    if not seeds:
        return {"accepted": False, "reason": "no original core signal",
                "noise": noise, "threshold": threshold}
    first, last = min(seeds), max(seeds)
    # One missed frame is common between the codec's paired duplicate frames;
    # two consecutive empty frames end the local physical trajectory.
    while first > 0:
        if active[first - 1]:
            first -= 1
        elif first > 1 and active[first - 2]:
            first -= 2
        else:
            break
    while last + 1 < len(active):
        if active[last + 1]:
            last += 1
        elif last + 2 < len(active) and active[last + 2]:
            last += 2
        else:
            break
    valid = [i for i in range(first, last + 1) if active[i] and math.isfinite(centers[i])]
    if len(valid) < 3:
        return {"accepted": False, "reason": "too few time samples"}
    xs = np.asarray(valid, np.float32)
    ys = np.asarray([centers[i] for i in valid], np.float32)
    correlation = float(np.corrcoef(xs, ys)[0, 1]) if ys.std() > 1e-5 else 0.0
    edge = min(3, max(1, len(ys) // 4))
    displacement = float(np.median(ys[-edge:]) - np.median(ys[:edge]))
    motion_limit = max(5.0, .12 * length)
    if abs(displacement) < motion_limit or abs(correlation) < .55:
        return {"accepted": False, "reason": "no coherent line-axis motion",
                "motion_px": round(displacement, 2), "correlation": round(correlation, 3),
                "noise": noise, "threshold": threshold}
    new_start = min(old_start, job.first + first)
    new_stop = max(old_stop, job.first + last + 1)
    # A moving car lamp can trace a convincing axis over many frames while
    # each individual frame is a round, spreading glow.  Long automatic
    # extensions need evidence of a thin instantaneous core, independent of
    # picture position and total brightness.  Short weak tracks remain eligible.
    added_frames = (new_stop - new_start) - (old_stop - old_start)
    if added_frames >= 15:
        shape_background = background[shape_mask[measurement]]
        shape_along, shape_across = along[shape_mask], across[shape_mask]
        core_elongations = []
        broad_extension_frames = 0
        for index in range(first, last + 1):
            if not active[index]:
                continue
            frame = np.maximum(job.images[index][shape_mask] - shape_background, 0)
            peak = float(frame.max())
            selected = frame > max(8.0, .25 * peak)
            if int(selected.sum()) < 8:
                continue
            weights = frame[selected]
            mass = float(weights.sum())
            axis_values, side_values = shape_along[selected], shape_across[selected]
            axis_mean = float((axis_values * weights).sum() / mass)
            side_mean = float((side_values * weights).sum() / mass)
            axis_spread = math.sqrt(float((((axis_values - axis_mean) ** 2) * weights).sum() / mass))
            side_spread = math.sqrt(float((((side_values - side_mean) ** 2) * weights).sum() / mass))
            elongation = axis_spread / max(.5, side_spread)
            if core_lo <= index < core_hi:
                core_elongations.append(elongation)
            elif (peak >= .35 * old_peak and side_spread > 2.35 and
                  elongation < 2.0):
                broad_extension_frames += 1
        median_elongation = float(np.median(core_elongations)) if core_elongations else 0.0
        # An isolated two-frame round flash is insufficient to justify a long
        # extrapolation.  A growing, bright, broad head also stops expansion;
        # a separate coherent thin event must remain eligible for grouping.
        if ((old_stop - old_start <= 2 and median_elongation < 2.7) or
                broad_extension_frames >= 2):
            return {"accepted": False, "reason": "diffuse moving light in long extension",
                    "instant_elongation": round(median_elongation, 2),
                    "broad_extension_frames": broad_extension_frames,
                    "motion_px": round(displacement, 2),
                    "correlation": round(correlation, 3)}
    return {"accepted": True, "start": new_start, "stop": new_stop,
            "measured_start": job.first + first, "measured_stop": job.first + last + 1,
            "motion_px": round(displacement, 2), "correlation": round(correlation, 3),
            "motion_xy": [round(float(axis[0] * displacement), 2),
                          round(float(axis[1] * displacement), 2)],
            "noise": round(noise, 2), "threshold": round(threshold, 2),
            "old_peak": round(old_peak, 2), "active_frames": len(valid)}


def _same_trajectory(left: dict, right: dict, width: int, height: int, fps: float) -> bool:
    if right["frame"] - left.get("last_frame", left["frame"]) > max(3, round(.7 * fps)):
        return False
    if left.get("decision", "auto") != "auto" or right.get("decision", "auto") != "auto":
        return False
    if not left.get("accepted") or not right.get("accepted"):
        return False
    if distinct_trajectory(left, right, width, height):
        return False
    left_motion = left.get("timing_refinement", {})
    right_motion = right.get("timing_refinement", {})
    if (left_motion.get("version") != TIMING_VERSION or
            right_motion.get("version") != TIMING_VERSION):
        return False
    movement_a = np.asarray(left_motion.get("motion_xy", (0, 0)), np.float32)
    movement_b = np.asarray(right_motion.get("motion_xy", (0, 0)), np.float32)
    if float(np.dot(movement_a, movement_b)) <= 0:
        return False
    g0, g1 = _geometry(left, width, height), _geometry(right, width, height)
    if g0 is None or g1 is None:
        return False
    _, a = g0
    _, b = g1
    a0, a1 = a[:2], a[2:]
    b0, b1 = b[:2], b[2:]
    av, bv = a1 - a0, b1 - b0
    an, bn = float(np.linalg.norm(av)), float(np.linalg.norm(bv))
    direction = abs(float(np.dot(av, bv) / (an * bn)))
    if direction < .96:
        return False
    axis = av / an if an >= bn else bv / bn
    origin = a0 if an >= bn else b0
    points = np.stack((a0, a1, b0, b1))
    projection = (points - origin) @ axis
    perpendicular = np.abs((points[:, 0] - origin[0]) * axis[1] -
                           (points[:, 1] - origin[1]) * axis[0])
    if max(float(perpendicular[0]), float(perpendicular[1]),
           float(perpendicular[2]), float(perpendicular[3])) > max(18.0, .06 * max(an, bn)):
        return False
    a_lo, a_hi = min(projection[:2]), max(projection[:2])
    b_lo, b_hi = min(projection[2:]), max(projection[2:])
    if right["frame"] > left.get("last_frame", left["frame"]) and (
            ((b_lo + b_hi) - (a_lo + a_hi)) * float(np.dot(movement_a, axis)) <= 0.):
        return False
    axis_gap = max(0.0, float(max(a_lo - b_hi, b_lo - a_hi)))
    if axis_gap > max(30.0, .22 * max(an, bn)):
        return False
    return True


def trajectory_groups(project: dict) -> dict[str, tuple[int, ...]]:
    groups: dict[str, list[int]] = {}
    for index, candidate in enumerate(project.get("candidates", [])):
        group_id = candidate.get("trajectory_group_id")
        if group_id is not None:
            groups.setdefault(str(group_id), []).append(index)
    return {key: tuple(value) for key, value in groups.items() if len(value) >= 2}


class _RetrySerial(RuntimeError):
    pass


def _window_groups(jobs):
    groups = []
    for job in jobs:
        if groups and job.first <= groups[-1][1]:
            group, end = groups[-1]
            group.append(job)
            groups[-1] = group, max(end, job.stop)
        else:
            groups.append(([job], job.stop))
    return groups


def _review_group(group, end, candidates, path, info, cancel_event, *,
                  window=None, crop_decoder=None, frame_buffer=None, threads=None):
    first = group[0].first
    crops = (_decode_crop_group(crop_decoder, path, group, end, info, cancel_event, threads=threads)
             if crop_decoder else None)
    if crops is None:
        if window is None:
            raise _RetrySerial("精确裁剪解码未覆盖本组")
        reused_position = window.advance_to(first, lambda: _check_cancel(cancel_event))
        if not reused_position and not window.seek(first):
            raise RuntimeError(f"无法定位源视频第 {first} 帧")
    active = []
    next_job = 0
    analyses = []
    for frame_number in range(first, end):
        _check_cancel(cancel_event)
        if crops is None:
            ok, frame = window.read(frame_buffer)
            if not ok and reused_position and frame_number == first:
                if not window.seek(first):
                    raise RuntimeError(f"无法定位源视频第 {first} 帧")
                ok, frame = window.read(frame_buffer)
            if not ok:
                raise RuntimeError(f"无法读取源视频第 {frame_number} 帧")
            frame_buffer = frame
        while next_job < len(group) and group[next_job].first <= frame_number:
            active.append(group[next_job])
            next_job += 1
        remaining = []
        for job in active:
            if crops is None:
                x0, y0, x1, y1 = job.box
                crop = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
            else:
                crop = crops[job.index][frame_number - job.first]
            job.images.append(cv2.bitwise_and(crop, job.allowed) if job.allowed is not None else crop)
            if frame_number + 1 == job.stop:
                analyses.append((job.index, job.stop, _profile(job, candidates[job.index])))
                _check_cancel(cancel_event)
                job.images.clear()
            else:
                remaining.append(job)
        active = remaining
    return analyses, frame_buffer


def _parallel_plan(groups, window, crop_decoder, max_workers):
    threads = min(16, max(1, os.cpu_count() or 8))
    workers = min(3, threads // 4, len(groups), 3 if max_workers is None else max_workers)
    if workers <= 1 or sum(end - group[0].first for group, end in groups) < _MIN_PARALLEL_FRAMES:
        return 1, threads, "serial"
    capacities = sorted((sum((x1 - x0) * (y1 - y0) * (job.stop - job.first)
                             for job in group for x0, y0, x1, y1 in (job.box,))
                         for group, _ in groups), reverse=True)
    while workers > 1 and sum(capacities[:workers]) > _PARALLEL_GRAY_BYTES:
        workers -= 1
    if workers > 1 and crop_decoder is not None:
        return workers, max(1, threads // workers - 2), "crop"
    # This branch is safe only when the existing serial path seeks to every group,
    # rather than advancing a verified continuous VideoCapture cursor.
    if (workers > 1 and not window.may_reuse and hasattr(cv2, "CAP_PROP_N_THREADS") and
            window.capture.getBackendName() == "FFMPEG" and _standard_crop_info(window.path, window.info)):
        workers = min(2, workers)
        return workers, max(1, (threads - workers) // workers), "seek"
    return 1, threads, "serial"


def _review_parallel(groups, candidates, path, info, crop_decoder, cancel_event, workers, threads, mode, notify):
    abort = Event()
    cancellation = _DecodeCancellation(cancel_event, abort)

    def work(group, end):
        capture = window = None
        if mode == "seek":
            capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, threads])
            if not capture.isOpened():
                capture.release()
                raise _RetrySerial("限线程解码器无法开启")
            window = ReviewWindowCursor(capture, path, info)
        try:
            values, _ = _review_group(group, end, candidates, path, info, cancellation,
                                      window=window, crop_decoder=crop_decoder, threads=threads)
            return values
        finally:
            if capture is not None:
                capture.release()

    results = []
    ready = {}
    pending = {}
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="meteor-refine")
    try:
        submitted = received = 0
        while received < len(groups):
            _check_cancel(cancel_event)
            while submitted < len(groups) and submitted - received < workers:
                pending[pool.submit(work, *groups[submitted])] = submitted
                submitted += 1
            done, _ = wait(pending, timeout=.05, return_when=FIRST_COMPLETED)
            for future in done:
                ready[pending.pop(future)] = future.result()
            while received in ready:
                values = ready.pop(received)
                results.extend(values)
                notify(values)
                received += 1
        return results
    finally:
        abort.set()
        pool.shutdown(wait=True, cancel_futures=True)


def refine_project_video_timing(project_dict: dict, video_path: str | Path,
                                progress: Callable[[float, str], None] | None = None,
                                cancel_event=None,
                                candidate_indices: set[int] | None = None, *,
                                max_workers: int | None = None) -> tuple[dict, dict]:
    """Refine auto-selected events in a project copy using short raw windows."""
    result = copy.deepcopy(project_dict)
    candidates = result.get("candidates") or []
    info = result.get("info") or {}
    width, height = int(info.get("width", 0)), int(info.get("height", 0))
    total, fps = int(info.get("frames", 0)), float(info.get("fps", 0))
    if not width or not height or not total or fps <= 0:
        raise ValueError("项目视频元数据无效")
    path = Path(video_path)
    if path.resolve() != Path(result.get("video_path", "")).resolve():
        raise ValueError("项目与视频路径不一致")
    if not path.is_file():
        raise FileNotFoundError(path)
    manual = [(int(a), int(b)) for a, b in result.get("manual_ranges", [])]
    original_ranges = candidate_meteor_ranges(candidates, manual, info)
    expected = partition_intervals(original_ranges, total, fps)
    actual = [VideoInterval(**value) for value in result.get("intervals", [])]

    def bounds(intervals):
        return [(item.start, item.end, item.kind) for item in intervals]

    if bounds(actual) != bounds(expected):
        old_ranges = candidate_meteor_ranges(candidates, manual, info, saved_group_ids=True)
        if bounds(actual) != bounds(partition_intervals(old_ranges, total, fps)):
            raise ValueError("项目含未归属的手工区间边界；保留原项目，需先人工核对")

    protected = manual + [
        (int(item["frame"]), int(item.get("last_frame", item["frame"])) + 1)
        for item in candidates if item.get("decision", "auto") != "auto"]
    jobs: list[_Job] = []
    skipped = []
    ground_mask = full_ground_mask = None
    if result.get("ground_exclusion"):
        from video_ground_mask import ground_exclusion_bitmap, track_inside_ground

        ground_mask = ground_exclusion_bitmap(result["ground_exclusion"], width, height)
        if ground_mask is not None:
            full_ground_mask = cv2.resize(ground_mask, (width, height), interpolation=cv2.INTER_NEAREST)
    radius = max(8, min(20, round(.8 * fps)))
    for index, item in enumerate(candidates):
        if candidate_indices is not None and index not in candidate_indices:
            continue
        if not item.get("accepted") or item.get("decision", "auto") != "auto":
            continue
        if ground_mask is not None and track_inside_ground(item, ground_mask):
            skipped.append({"index": index, "reason": "saved ground exclusion"})
            continue
        if item.get("timing_refinement", {}).get("version") == TIMING_VERSION:
            skipped.append({"index": index, "reason": "already refined"})
            continue
        start, stop = int(item["frame"]), int(item.get("last_frame", item["frame"])) + 1
        if any(a < stop and b > start for a, b in protected):
            skipped.append({"index": index, "reason": "manual overlap"})
            continue
        geometry = _geometry(item, width, height)
        if geometry is None:
            skipped.append({"index": index, "reason": "no usable track line"})
            continue
        box, line = geometry
        allowed = None
        if full_ground_mask is not None:
            x0, y0, x1, y1 = box
            excluded = full_ground_mask[y0:y1, x0:x1]
            if excluded.any():
                allowed = cv2.bitwise_not(excluded)
        jobs.append(_Job(index, max(0, start - radius), min(total, stop + radius), box, line, allowed=allowed))
    jobs.sort(key=lambda value: (value.first, value.stop, value.index))
    groups = _window_groups(jobs)
    video_info = VideoInfo(width, height, fps, total, total / fps)
    completed = 0
    reported = 0

    def notify(values):
        nonlocal completed, reported
        for _, frame, _ in values:
            completed += 1
            if progress is not None and completed > reported:
                reported = completed
                progress(100.0 * completed / max(1, len(jobs)),
                         f"已核对轨迹 {completed}/{len(jobs)}，源帧 {frame}/{total}")

    _check_cancel(cancel_event)
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"无法读取源视频：{path}")
    try:
        window = ReviewWindowCursor(capture, path, video_info)
        crop_decoder = _crop_decoder(window) if groups else None
        workers, threads, decode_mode = _parallel_plan(groups, window, crop_decoder, max_workers)
        analyses = []
        if workers > 1:
            try:
                analyses = _review_parallel(groups, candidates, path, video_info, crop_decoder, cancel_event,
                                            workers, threads, decode_mode, notify)
            except _RetrySerial:
                _check_cancel(cancel_event)
                for job in jobs:
                    job.images.clear()
                completed = 0
                workers, decode_mode = 1, "serial"
        if workers == 1:
            frame_buffer = None
            for group, end in groups:
                _check_cancel(cancel_event)
                values, frame_buffer = _review_group(group, end, candidates, path, video_info, cancel_event,
                                                     window=window, crop_decoder=crop_decoder, frame_buffer=frame_buffer)
                analyses.extend(values)
                notify(values)
    finally:
        capture.release()

    _check_cancel(cancel_event)
    updates = []
    for index, _, analysis in analyses:
        _check_cancel(cancel_event)
        candidate = candidates[index]
        if not analysis.get("accepted"):
            skipped.append({"index": index, "reason": analysis["reason"]})
            continue
        old_start = int(candidate["frame"])
        old_stop = int(candidate.get("last_frame", old_start)) + 1
        candidate["frame"] = analysis["start"]
        candidate["last_frame"] = analysis["stop"] - 1
        candidate["duration_s"] = round((analysis["stop"] - analysis["start"]) / fps, 4)
        candidate["timing_refinement"] = {"version": TIMING_VERSION, "original_frame": old_start,
                                          "original_last_frame": old_stop - 1,
                                          "measured_start": analysis["measured_start"],
                                          "measured_stop": analysis["measured_stop"],
                                          "motion_px": analysis["motion_px"], "motion_xy": analysis["motion_xy"],
                                          "correlation": analysis["correlation"]}
        if analysis["start"] != old_start or analysis["stop"] != old_stop:
            updates.append({"index": index, "old": [old_start, old_stop],
                            "new": [analysis["start"], analysis["stop"]], "motion_px": analysis["motion_px"]})

    # Candidate indexes and user decisions stay intact.  Only strong, short,
    # near-collinear auto tracks receive a common persistent group ID.
    for item in candidates:
        if str(item.get("trajectory_group_id", "")).startswith("r39:"):
            item.pop("trajectory_group_id", None)
    grouped: list[list[int]] = []
    eligible = [i for i, item in enumerate(candidates)
                if item.get("accepted") and item.get("decision", "auto") == "auto"
                and _geometry(item, width, height) is not None]
    eligible.sort(key=lambda i: (candidates[i]["frame"], i))
    def preserved_peak(index: int) -> float | None:
        item = candidates[index]
        start = int(item["frame"])
        stop = int(item.get("last_frame", start)) + 1
        matching = [part.peak for part in actual if part.kind == "meteor" and
                    part.start < stop and part.end > start]
        return matching[0] if matching and all(peak == matching[0] for peak in matching) else None

    def safe_pair(left_index: int, right_index: int) -> bool:
        left, right = candidates[left_index], candidates[right_index]
        gap_start = int(left.get("last_frame", left["frame"])) + 1
        gap_end = int(right["frame"])
        left_peak, right_peak = preserved_peak(left_index), preserved_peak(right_index)
        return (left_peak is not None and left_peak == right_peak and
                not any(a < gap_end and b > gap_start for a, b in protected) and
                _same_trajectory(left, right, width, height, fps))

    for index in eligible:
        _check_cancel(cancel_event)
        matching = [group for group in grouped if safe_pair(group[-1], index) and
                    not any(distinct_trajectory(candidates[peer], candidates[index], width, height)
                            for peer in group[:-1])]
        if matching:
            matching[0].append(index)
        else:
            grouped.append([index])
    pair_groups = [group for group in grouped if len(group) >= 2]
    for group in pair_groups:
        group_id = f"r39:{min(group)}"
        for index in group:
            candidates[index]["trajectory_group_id"] = group_id
    result["intervals"] = rebuild_intervals(result.get("intervals", []), manual,
                                             candidates, info)
    _check_cancel(cancel_event)
    report = {"version": TIMING_VERSION, "source": str(path),
              "subset_indices": sorted(candidate_indices) if candidate_indices is not None else None,
              "candidate_count": len(candidates), "eligible_jobs": len(jobs),
              "decoded_frames": sum(end - group[0].first for group, end in groups),
              "decode_workers": workers if jobs else 0, "decode_mode": decode_mode, "window_groups": len(groups),
              "updated_count": len(updates),
              "updates": updates, "skipped": skipped,
              "trajectory_groups": {f"r39:{min(group)}": group for group in pair_groups},
              "intervals_before": len(actual), "intervals_after": len(result["intervals"])}
    if progress is not None:
        progress(100.0, f"精修完成：{len(updates)} 条首尾，{len(pair_groups)} 组同轨")
    return result, report


__all__ = ["TIMING_VERSION", "refine_project_video_timing", "trajectory_groups"]
