"""Conservative, reversible ground-light review for saved video candidates.

SkySeg is sampled sparsely on denoised night frames. Its output is only one
piece of evidence: a full/empty or inconsistent mask never excludes an event.
The scanner's original score, category and every user decision are retained.
"""

from __future__ import annotations

import copy
import math
import time
from collections import OrderedDict, defaultdict
from pathlib import Path

import cv2
import numpy as np

from video_candidate_scoring import rebuild_intervals
from video_ground_mask import ground_exclusion_bitmap, sample_ground_evidence, track_inside_ground
from video_meteor_core import VideoInfo
from video_review_windows import ReviewWindowCursor
from sky_sequence import GroundEvidence, track_ground_evidence

_VERSION = "ground-review-sequence-v2"
_RISK_VALUES = frozenset({"recurrent_ground_light", "diffuse_ground_light"})
_MAX_WINDOW_CACHE_BYTES = 192 * 1024 * 1024
_UNSAMPLED = object()
_SKY_BRIGHTNESS_LUT = np.clip(
    255 * (np.arange(256, dtype=np.float32) / 255) ** .38, 0, 255).astype(np.uint8)


def is_ground_review_risk(candidate: dict) -> bool:
    """Whether an unconfirmed candidate has strong ground-interference evidence."""
    return (candidate.get("ground_review_risk") in _RISK_VALUES and
            candidate.get("decision", "auto") != "meteor")


def _center(candidate: dict) -> tuple[float, float] | None:
    lines = candidate.get("lines") or []
    if not lines or len(lines[0]) < 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, lines[0][:4])
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _ground_history(candidates: list[dict], fps: float) -> list[tuple[int, float]]:
    """Distinct-second spatial recurrence from already rejected ground tracks."""
    cell = .02
    cells: dict[tuple[int, int], list[tuple[float, float, int]]] = defaultdict(list)
    for item in candidates:
        if item.get("category") != "ground":
            continue
        point = _center(item)
        if point is None:
            continue
        x, y = point
        second = int(int(item.get("frame", 0)) / fps)
        cells[(math.floor(x / cell), math.floor(y / cell))].append((x, y, second))
    result = []
    for item in candidates:
        point = _center(item)
        if point is None:
            result.append((0, 0.0))
            continue
        x, y = point
        cx, cy = math.floor(x / cell), math.floor(y / cell)
        seconds = set()
        for ix in range(cx - 1, cx + 2):
            for iy in range(cy - 1, cy + 2):
                for gx, gy, second in cells.get((ix, iy), ()):
                    if math.hypot((gx - x) * 1.0, (gy - y) * 1.0) <= .02:
                        seconds.add(second)
        result.append((len(seconds), float(max(seconds) - min(seconds)) if seconds else 0.0))
    return result


class _GroundWindows:
    """Reuse a recent raw window prefix while storing only a bounded tail."""

    def __init__(self, cursor: ReviewWindowCursor):
        self.cursor = cursor
        self.recent: OrderedDict[int, np.ndarray] = OrderedDict()
        self.cached_bytes = 0

    def _clear(self) -> None:
        self.recent.clear()
        self.cached_bytes = 0

    def _remember(self, index: int, frame: np.ndarray) -> None:
        if not self.cursor.may_reuse:
            return
        if index in self.recent:
            self.cached_bytes -= self.recent.pop(index).nbytes
        self.recent[index] = frame
        self.cached_bytes += frame.nbytes
        while len(self.recent) > 29 or self.cached_bytes > _MAX_WINDOW_CACHE_BYTES:
            self.cached_bytes -= self.recent.popitem(last=False)[1].nbytes

    def collect(self, start: int, stop: int, project_frame) -> list[np.ndarray]:
        cursor = self.cursor
        cached_end = min(stop, cursor.next_frame) if cursor.next_frame is not None else start
        overlap = (cached_end > start and all(index in self.recent for index in range(start, cached_end))
                   and cursor.can_reuse())
        if overlap or cursor.advance_to(start):
            samples = ([project_frame(self.recent[index]) for index in range(start, cached_end)]
                       if overlap else [])
            for index in range(cached_end if overlap else start, stop):
                ok, frame = cursor.read()
                if not ok:
                    break
                self._remember(index, frame)
                samples.append(project_frame(frame))
            if len(samples) == stop - start:
                return samples
        # An unverified timeline, missing cached prefix, or failed read keeps
        # the original seek-and-read path and per-window failure semantics.
        self._clear()
        seek_ok = cursor.seek(start)
        samples = []
        for index in range(start, stop):
            ok, frame = cursor.read()
            if not ok:
                self._clear()
                return []
            if seek_ok:
                self._remember(index, frame)
            samples.append(project_frame(frame))
        return samples


def _collect_window(cap, start: int, stop: int, project_frame) -> list[np.ndarray]:
    if isinstance(cap, _GroundWindows):
        return cap.collect(start, stop, project_frame)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    samples = []
    for _ in range(start, stop):
        ok, frame = cap.read()
        if not ok:
            return []
        samples.append(project_frame(frame))
    return samples


def _bright_sky_sample(decoded: list[np.ndarray]) -> np.ndarray:
    # The center sample of five uint8 values is the exact median. Keep
    # the sample axis contiguous for the in-place order statistic.
    values = np.stack(decoded, axis=-1)
    values.partition(2, axis=-1)
    return cv2.LUT(np.ascontiguousarray(values[..., 2]), _SKY_BRIGHTNESS_LUT)


def _decode_sky_sample(cap, start: int) -> list[np.ndarray]:
    return _collect_window(cap, start, start + 5,
                           lambda frame: cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))


def _sample_sky_consensus(cap: cv2.VideoCapture | _GroundWindows, frames: int, fps: float,
                          progress=None) -> tuple[GroundEvidence | None, int]:
    evidence = sample_ground_evidence(lambda start, stop, project: _collect_window(cap, start, stop, project),
                                      frames, fps, progress=progress)
    return evidence, evidence.frames if evidence is not None else 0


def _line_transient(cap: cv2.VideoCapture | _GroundWindows, candidate: dict, width: int,
                    height: int, frames: int) -> dict | None:
    """Measure whether the alleged line brightens narrowly against its flanks."""
    lines = candidate.get("lines") or []
    if not lines or len(lines[0]) < 4:
        return None
    first = max(0, int(candidate["frame"]))
    last = min(frames - 1, int(candidate.get("last_frame", first)))
    if last < first or last - first > 100:
        return None
    line = np.asarray(lines[0][:4], dtype=np.float32)
    p1, p2 = line[:2] * [width, height], line[2:] * [width, height]
    direction = p2 - p1
    length = float(np.linalg.norm(direction))
    if not 10 <= length <= 1500:
        return None
    unit = direction / length
    perp = np.asarray([-unit[1], unit[0]], dtype=np.float32)
    sample_count = min(800, max(8, round(length)))
    xs = np.linspace(p1[0], p2[0], sample_count, dtype=np.float32)
    ys = np.linspace(p1[1], p2[1], sample_count, dtype=np.float32)
    offsets = np.arange(-13, 14, dtype=np.float32)[:, None]
    mx = xs[None, :] + perp[0] * offsets
    my = ys[None, :] + perp[1] * offsets
    x0, y0 = max(0, math.floor(float(mx.min())) - 2), max(0, math.floor(float(my.min())) - 2)
    x1, y1 = min(width, math.ceil(float(mx.max())) + 3), min(height, math.ceil(float(my.max())) + 3)
    start = max(0, first - 5)
    end = min(frames, last + 6)
    roi_x, roi_y = mx - x0, my - y0
    map_xy, map_fraction = cv2.convertMaps(roi_x, roi_y, cv2.CV_16SC2)

    def sample_line(frame):
        return cv2.remap(frame[y0:y1, x0:x1], map_xy, map_fraction, cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)

    samples = _collect_window(cap, start, end, sample_line)
    if len(samples) < 5:
        return None
    cube = np.stack([cv2.cvtColor(strip[3:-3], cv2.COLOR_BGR2GRAY) for strip in samples]).astype(np.float32)
    # The track can continue beyond the scanner's short candidate bounds.
    # Use a low temporal percentile instead of the first/last frames as the
    # background, then inspect *all* local frames for a moving point.
    background = np.percentile(cube, 20, axis=0)
    dynamic = np.maximum(cube - background, 0)
    profiles = np.max(dynamic[:, 6:15], axis=1)
    peaks_at = np.argmax(profiles, axis=1)
    peak_values = profiles[np.arange(len(profiles)), peaks_at]
    active = peak_values >= 14
    moving = False
    motion_span = 0.0
    if np.count_nonzero(active) >= 4:
        positions = peaks_at[active].astype(np.float32)
        motion_span = float(np.ptp(positions))
        steps = np.diff(positions)
        directed = max(np.count_nonzero(steps >= -2), np.count_nonzero(steps <= 2))
        moving = (motion_span >= max(10, .12 * length) and
                  directed >= .8 * len(steps))
    first_sample = first - start
    flight = cube[first_sample:last - start + 1]
    if not len(flight):
        return None
    residual = np.maximum(flight.max(axis=0) - background, 0)
    core = np.median(residual[8:13], axis=0)
    flank = np.median(np.concatenate((residual[:5], residual[-5:])), axis=0)
    contrast = core - flank
    support = (contrast > max(4, float(np.percentile(flank, 75)) + 2)) & (core > 6)
    result = {"support_fraction": round(float(support.mean()), 3),
            "contrast_p90": round(float(np.percentile(contrast, 90)), 2),
            "motion_span_px": round(motion_span, 2),
            "moving_along_axis": bool(moving)}
    from meteor_track_physics import measure_track

    # The strips align the proposed direction with the x axis while
    # retaining native cross-track pixels and colour in every time bin.
    peak = first_sample + int(np.argmax(peak_values[first_sample:last - start + 1]))
    reference = np.percentile(samples, 20, axis=0).astype(np.uint8)
    physical = measure_track(samples, (0., .5, 1., .5), reference,
                             current_index=peak, estimate_stars=False)
    if physical:
        physical["length_px"] = round(length, 2)
        result.update(physical)
    return result


def measure_live_track(source: Path, line, first: int, last: int, info: VideoInfo) -> dict | None:
    """Read the same native-resolution corridor used during interval review."""
    capture = cv2.VideoCapture(str(source))
    try:
        windows = _GroundWindows(ReviewWindowCursor(capture, source, info))
        return _line_transient(windows, {"frame": first, "last_frame": last, "lines": [line]},
                               info.width, info.height, info.frames)
    finally:
        capture.release()


def _clip_review_evidence(windows, row, info):
    from video_external_model import event_clip_features

    first = max(0, int(row["frame"]) - 3)
    end = min(info.frames, int(row.get("last_frame", row["frame"])) + 4)
    if not 3 <= end - first <= 110:
        return None
    line = np.asarray(row["lines"][0][:4], dtype=np.float32)
    if line.shape != (4,) or not np.isfinite(line).all():
        return None
    points = line.reshape(2, 2) * [info.width, info.height]
    margin = round(np.clip(np.linalg.norm(points[0] - points[1]) * .22, 12, 48))
    minimum = np.maximum(0, np.floor(points.min(axis=0)).astype(int) - margin)
    maximum = np.minimum([info.width, info.height], np.ceil(points.max(axis=0)).astype(int) + margin + 1)
    x0, y0 = minimum
    x1, y1 = maximum
    if x1 <= x0 or y1 <= y0:
        return None
    scale = min(1., 416. / max(x1 - x0, y1 - y0))
    size = (max(1, round(scale * (x1 - x0))), max(1, round(scale * (y1 - y0))))

    def project(frame):
        crop = frame[y0:y1, x0:x1]
        return cv2.resize(crop, size, interpolation=cv2.INTER_AREA) if scale < 1. else crop.copy()

    samples = _collect_window(windows, first, end, project)
    values = event_clip_features(samples, info.fps)
    return None if values is None else {"clip_vector": values}


def review_public_live_candidates(project_dict, video_path, model, progress=None, cancel_event=None):
    # Score saved live candidates without changing edit decisions.
    from video_external_model import public_track_review

    project = copy.deepcopy(project_dict)
    rows = project.get("candidates") or []
    source = Path(video_path)
    info = VideoInfo(**{key: project["info"][key] for key in
                       ("width", "height", "fps", "frames", "duration")})
    candidates = [row for row in rows if row.get("lines") and row.get("decision", "auto") == "auto"
                  and row.get("category") in ("meteor", "suspected")]
    candidates.sort(key=lambda row: (row["frame"], row.get("last_frame", row["frame"])))
    capture = cv2.VideoCapture(str(source))
    measured = low = 0
    try:
        if not capture.isOpened():
            raise RuntimeError("无法只读打开视频以复核流星候选")
        windows = _GroundWindows(ReviewWindowCursor(capture, source, info))
        for row in rows:
            row.pop("public_track_review", None)
        for index, row in enumerate(candidates):
            if cancel_event is not None and cancel_event.is_set():
                return copy.deepcopy(project_dict), {"cancelled": True}
            evidence = (_clip_review_evidence(windows, row, info) if model.mode == "live_clip" else
                        _line_transient(windows, row, info.width, info.height, info.frames))
            review = public_track_review(model, evidence)
            if review is not None:
                row["public_track_review"] = review
                measured += 1
                low += review["below_review_threshold"]
            if progress is not None:
                progress(100. * (index + 1) / len(candidates), f"模型复核 {index + 1}/{len(candidates)} 条轨迹")
    finally:
        capture.release()
    return project, {"public_track_model": model.title, "eligible_candidates": len(candidates),
                     "public_review_count": measured, "public_review_below_threshold": low}


def review_ground_candidates(project_dict: dict, video_path: str | Path,
                             progress=None, *, scene_evidence=_UNSAMPLED) -> tuple[dict, dict]:
    """Review a saved scan without changing source decisions or intervals."""
    began = time.perf_counter()
    project = copy.deepcopy(project_dict)
    candidates = project.get("candidates") or []
    info = project.get("info") or {}
    fps = float(info.get("fps", 0))
    frames = int(info.get("frames", 0))
    width, height = int(info.get("width", 0)), int(info.get("height", 0))
    if fps <= 0 or frames <= 0 or width <= 0 or height <= 0:
        raise ValueError("项目视频信息不完整")
    source = Path(video_path)
    if not source.is_file():
        raise FileNotFoundError(source)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError("无法只读打开视频以复核地景")
    reviewed_count = 0
    risk_count = 0
    selected_risk = 0
    try:
        windows = _GroundWindows(ReviewWindowCursor(cap, source, VideoInfo(width, height, fps, frames, frames / fps)))
        if scene_evidence is _UNSAMPLED:
            consensus, valid_samples = _sample_sky_consensus(windows, frames, fps, progress)
        else:
            consensus = scene_evidence
            valid_samples = consensus.frames if consensus is not None else 0
        ground = consensus.ground if isinstance(consensus, GroundEvidence) else consensus
        lights = consensus.light_variance if isinstance(consensus, GroundEvidence) else None
        neighbors = _ground_history(candidates, fps)
        eligible = [(item, neighbors[index])
                    for index, item in enumerate(candidates)
                    if item.get("decision", "auto") == "auto" and
                    item.get("category") in {"meteor", "suspected"}]
        from video_track_learning import load_model
        from meteor_track_physics import physical_penalty
        from video_candidate_scoring import _independent_track_motion

        uncertain = sorted((item for item, _ in eligible if item.get("lines") and
                            (not _independent_track_motion(item) or item.get("category") == "suspected")),
                           key=lambda item: float(item.get("score") or 0), reverse=True)
        targeted = {id(item) for item in uncertain[:8]}
        if eligible and load_model("live") is not None:
            strongest = sorted((item for item, _ in eligible if item.get("lines") and id(item) not in targeted),
                               key=lambda item: float(item.get("score") or 0), reverse=True)
            targeted.update(id(item) for item in strongest[:max(0, 24 - len(targeted))])
        for number, (item, (ground_seconds, spread)) in enumerate(eligible):
            lines = item.get("lines") or []
            line = lines[0][:4] if lines else ()
            ground_samples = track_ground_evidence(ground, line)
            heat_samples = track_ground_evidence(lights, line)
            ground_fraction = float(ground_samples.mean()) if ground_samples is not None else None
            ground_min = float(np.percentile(ground_samples, 10)) if ground_samples is not None else None
            heat = float(heat_samples.mean()) if heat_samples is not None else None
            item["ground_review_risk"] = None
            item["ground_review_evidence"] = {"version": _VERSION,
                                              "skyseg_valid_samples": valid_samples,
                                              "consensus_ground_fraction": round(ground_fraction, 3) if ground_fraction is not None else None,
                                              "nearby_ground_seconds": ground_seconds,
                                              "nearby_ground_span_s": round(spread, 2)}
            if ground_fraction is not None:
                item["ground_review_evidence"].update(ground_probability=round(ground_fraction, 3),
                                                      ground_min=round(ground_min, 3))
            if heat is not None:
                item["ground_review_evidence"]["ground_light_variance"] = round(heat, 3)
            concurrent = int(item.get("concurrent_ground_count") or 0)
            likely_region = ground_fraction is not None and ground_fraction >= .82 and ground_min >= .69
            recurrent = ground_seconds >= 3 and spread >= 20
            diffuse = concurrent >= 8
            variable = heat is not None and heat >= .30
            risky = likely_region and (recurrent or diffuse or variable)
            if not risky and id(item) not in targeted:
                continue
            measured = _line_transient(windows, item, width, height, frames)
            reviewed_count += 1
            if measured is None:
                continue
            item["ground_review_evidence"].update(measured)
            if not risky:
                continue
            # A coherent narrow transient can be a real meteor even next to a
            # repeated lamp.  Only poor line support permits auto risk.
            weak_line = (measured["support_fraction"] < .16 and
                         measured["contrast_p90"] < 14)
            physics = physical_penalty(item["ground_review_evidence"], mode="live")
            poor_transient = weak_line or (physics >= .75 and measured["support_fraction"] < .36)
            if poor_transient and not measured["moving_along_axis"] and recurrent:
                item["ground_review_risk"] = "recurrent_ground_light"
            elif poor_transient and not measured["moving_along_axis"] and (diffuse or (variable and physics >= .75)):
                item["ground_review_risk"] = "diffuse_ground_light"
            if is_ground_review_risk(item):
                risk_count += 1
                selected_risk += bool(item.get("accepted"))
            if progress is not None and number % 20 == 0:
                progress(20 + round(80 * (number + 1) / max(1, len(eligible))), "正在核对局部线迹和重复灯光")
    finally:
        cap.release()
    report = {"version": _VERSION, "candidate_count": len(candidates),
              "reviewed_count": reviewed_count, "risk_count": risk_count,
              "auto_selected_risk_count": selected_risk,
              "skyseg_valid_samples": valid_samples,
              "elapsed_seconds": round(time.perf_counter() - began, 3)}
    return project, report


def apply_auto_ground_rejection(reviewed_project_dict: dict, *, use_saved_mask=False) -> dict:
    """Explicit, reversible removal of only auto-selected high-risk events."""
    result = copy.deepcopy(reviewed_project_dict)
    old_intervals = copy.deepcopy(result.get("intervals") or [])
    info = result.get("info") or {}
    mask = None
    if use_saved_mask and result.get("ground_exclusion"):
        mask = ground_exclusion_bitmap(result["ground_exclusion"], info["width"], info["height"])
    changed = False
    for item in result.get("candidates") or []:
        if (item.get("decision", "auto") == "auto" and item.get("accepted") and
                (is_ground_review_risk(item) or (mask is not None and track_inside_ground(item, mask)))):
            item["ground_auto_removed_restore"] = {"accepted": True}
            item["accepted"] = False
            changed = True
    if changed:
        result["intervals"] = rebuild_intervals(old_intervals, result.get("manual_ranges") or [],
                                                result["candidates"], result["info"])
    return result


def undo_auto_ground_rejection(project_dict: dict) -> dict:
    """Restore only auto selections removed by the explicit ground action."""
    result = copy.deepcopy(project_dict)
    old_intervals = copy.deepcopy(result.get("intervals") or [])
    changed = False
    for item in result.get("candidates") or []:
        restore = item.pop("ground_auto_removed_restore", None)
        if restore and item.get("decision", "auto") == "auto":
            item["accepted"] = bool(restore.get("accepted"))
            changed = True
    if changed:
        result["intervals"] = rebuild_intervals(old_intervals, result.get("manual_ranges") or [],
                                                result["candidates"], result["info"])
    return result
