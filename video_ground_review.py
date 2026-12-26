"""Conservative, reversible ground-light review for saved video candidates.

SkySeg is sampled sparsely on denoised night frames. Its output is only one
piece of evidence: a full/empty or inconsistent mask never excludes an event.
The scanner's original score, category and every user decision are retained.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from video_candidate_scoring import rebuild_intervals

_VERSION = "r35-ground-review-v1"
_RISK_VALUES = frozenset({"recurrent_ground_light", "diffuse_ground_light"})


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


def _sample_sky_consensus(cap: cv2.VideoCapture, frames: int, fps: float,
                          progress=None) -> tuple[np.ndarray | None, int]:
    """Return only pixels consistently called ground in plausible sparse masks."""
    from pretrained_detection import sky_mask

    if frames < 5:
        return None, 0
    duration = frames / fps
    samples = min(15, max(3, math.ceil(duration / 300)))
    seconds = np.linspace(min(2.0, duration / 4), max(2.0, duration - 2), samples)
    plausible: list[np.ndarray] = []
    for number, second in enumerate(seconds):
        start_frame = max(0, min(frames - 5, round(float(second) * fps) - 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        decoded = []
        for _ in range(5):
            ok, frame = cap.read()
            if not ok:
                decoded = []
                break
            decoded.append(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA))
        if not decoded:
            continue
        median = np.median(np.stack(decoded), axis=0).astype(np.uint8)
        bright = np.clip(255 * (median.astype(np.float32) / 255) ** .38, 0, 255).astype(np.uint8)
        mask = sky_mask(cv2.cvtColor(bright, cv2.COLOR_BGR2RGB))
        if mask is None:
            continue
        fraction = float(np.mean(mask > 0))
        if .15 < fraction < .8:
            plausible.append(mask > 0)
        if progress is not None:
            progress(round(20 * (number + 1) / samples), "正在抽样复核夜景天空")
    if len(plausible) < 3:
        return None, len(plausible)
    # In a static camera, consistently classified pixels may support a ground
    # claim.  A camera move or inconsistent model output disables this cue.
    anchor = plausible[len(plausible) // 2]
    agreement = [float(np.mean(mask == anchor)) for mask in plausible]
    if float(np.median(agreement)) < .72:
        return None, len(plausible)
    consensus_ground = np.mean(np.stack(plausible), axis=0) <= .1
    return consensus_ground, len(plausible)


def _ground_fraction(candidate: dict, consensus: np.ndarray | None) -> float | None:
    if consensus is None or not candidate.get("lines"):
        return None
    line = candidate["lines"][0]
    if len(line) < 4:
        return None
    x1, y1, x2, y2 = map(float, line[:4])
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    h, w = consensus.shape
    xx = np.clip(np.rint(np.linspace(x1, x2, 21) * (w - 1)).astype(int), 0, w - 1)
    yy = np.clip(np.rint(np.linspace(y1, y2, 21) * (h - 1)).astype(int), 0, h - 1)
    return float(np.mean(consensus[yy, xx]))


def _line_transient(cap: cv2.VideoCapture, candidate: dict, width: int,
                    height: int, frames: int) -> dict | None:
    """Measure whether the alleged line brightens narrowly against its flanks."""
    lines = candidate.get("lines") or []
    if not lines or len(lines[0]) < 4:
        return None
    first = max(0, int(candidate["frame"]))
    last = min(frames - 1, int(candidate.get("last_frame", first)))
    if last < first or last - first > 18:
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
    offsets = np.arange(-10, 11, dtype=np.float32)[:, None]
    mx = xs[None, :] + perp[0] * offsets
    my = ys[None, :] + perp[1] * offsets
    x0, y0 = max(0, math.floor(float(mx.min())) - 2), max(0, math.floor(float(my.min())) - 2)
    x1, y1 = min(width, math.ceil(float(mx.max())) + 3), min(height, math.ceil(float(my.max())) + 3)
    start = max(0, first - 5)
    end = min(frames, last + 6)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    samples = []
    for _ in range(start, end):
        ok, frame = cap.read()
        if not ok:
            return None
        roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        sample = cv2.remap(roi, mx - x0, my - y0, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        samples.append(sample.astype(np.float32))
    if len(samples) < 5:
        return None
    cube = np.stack(samples)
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
    residual = np.maximum(cube[first - start:last - start + 1].max(axis=0) - background, 0)
    core = np.median(residual[8:13], axis=0)
    flank = np.median(np.concatenate((residual[:5], residual[-5:])), axis=0)
    contrast = core - flank
    support = (contrast > max(4, float(np.percentile(flank, 75)) + 2)) & (core > 6)
    return {"support_fraction": round(float(support.mean()), 3),
            "contrast_p90": round(float(np.percentile(contrast, 90)), 2),
            "motion_span_px": round(motion_span, 2),
            "moving_along_axis": bool(moving)}


def review_ground_candidates(project_dict: dict, video_path: str | Path,
                             progress=None) -> tuple[dict, dict]:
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
        consensus, valid_samples = _sample_sky_consensus(cap, frames, fps, progress)
        neighbors = _ground_history(candidates, fps)
        eligible = [(index, item, _ground_fraction(item, consensus), neighbors[index])
                    for index, item in enumerate(candidates)
                    if item.get("decision", "auto") == "auto" and
                    item.get("category") in {"meteor", "suspected"}]
        for number, (index, item, ground_fraction, (ground_seconds, spread)) in enumerate(eligible):
            item["ground_review_risk"] = None
            item["ground_review_evidence"] = {"version": _VERSION,
                                              "skyseg_valid_samples": valid_samples,
                                              "consensus_ground_fraction": round(ground_fraction, 3) if ground_fraction is not None else None,
                                              "nearby_ground_seconds": ground_seconds,
                                              "nearby_ground_span_s": round(spread, 2)}
            concurrent = int(item.get("concurrent_ground_count") or 0)
            likely_region = ground_fraction is not None and ground_fraction >= .95
            recurrent = ground_seconds >= 3 and spread >= 20
            diffuse = concurrent >= 8
            if not likely_region or not (recurrent or diffuse):
                continue
            measured = _line_transient(cap, item, width, height, frames)
            reviewed_count += 1
            if measured is None:
                continue
            item["ground_review_evidence"].update(measured)
            # A coherent narrow transient can be a real meteor even next to a
            # repeated lamp.  Only poor line support permits auto risk.
            weak_line = (measured["support_fraction"] < .16 and
                         measured["contrast_p90"] < 14)
            if weak_line and not measured["moving_along_axis"] and recurrent:
                item["ground_review_risk"] = "recurrent_ground_light"
            elif weak_line and not measured["moving_along_axis"] and diffuse:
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


def apply_auto_ground_rejection(reviewed_project_dict: dict) -> dict:
    """Explicit, reversible removal of only auto-selected high-risk events."""
    result = copy.deepcopy(reviewed_project_dict)
    old_intervals = copy.deepcopy(result.get("intervals") or [])
    changed = False
    for item in result.get("candidates") or []:
        if (item.get("decision", "auto") == "auto" and item.get("accepted") and
                is_ground_review_risk(item)):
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
