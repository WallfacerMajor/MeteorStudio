"""Use reviewed interval tracks for native-speed, real-footage same-screen video.

This module never runs a candidate detector. Frame ranges are half-open and
candidate indexes always refer to the saved interval project's original rows.
"""
from __future__ import annotations

import math
import hashlib
from bisect import bisect_left
from dataclasses import replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from video_meteor_core import (EventClip, EventSettings, ResidualLayer, VideoInfo,
                               _CachedFrameReader, probe_video, render_video)


ONSET_DENSITY_PRESETS = {
    "even": (1.0, 1.0, 1.0, 1.0, 1.0),
    "early": (1.0, .74, .36, .13, .04),
    "late": (.04, .13, .36, .74, 1.0),
    "middle": (.08, .30, 1.0, .30, .08),
    "waves": (.45, 1.0, .08, 1.0, .45),
}
OnsetDensity = str | list[float] | tuple[float, ...]


def normalize_onset_density(value: OnsetDensity | None) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        try:
            return ONSET_DENSITY_PRESETS[value]
        except KeyError as exc:
            raise ValueError("未知的出场分布预设") from exc
    if (not isinstance(value, (list, tuple)) or len(value) != 5 or
            any(not isinstance(point, (int, float)) or isinstance(point, bool) or not 0 <= point <= 1
                for point in value) or not any(value)):
        raise ValueError("出场密度曲线需要 5 个 0 到 1 的控制点，且至少一个大于 0")
    return tuple(float(point) for point in value)


def manual_candidate_spans(ranges) -> list[tuple[int, int, int]]:
    """Unique active manual intervals with stable original-list identities."""
    result = []
    seen = set()
    for index, span in enumerate(ranges or ()):
        try:
            start, end = (int(span[0]), int(span[1]))
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= start < end and (start, end) not in seen:
            seen.add((start, end))
            result.append((start, end, index))
    return result


def _edited_manual_span(row: dict, spans: list[tuple[int, int, int]]) -> tuple[int, int, int] | None:
    if row.get("decision") != "edited" or row.get("accepted") or not _spatial(row):
        return None
    try:
        first = int(row["frame"])
        end = int(row.get("last_frame", first)) + 1
    except (KeyError, TypeError, ValueError):
        return None
    if end <= first:
        return None
    midpoint = (first + end) / 2
    matches = [(min(end, right) - max(first, left), left, right, index)
               for left, right, index in spans
               if left <= midpoint < right and min(end, right) - max(first, left) >= (end - first) / 2]
    if not matches:
        return None
    _, left, right, index = max(matches, key=lambda item: (item[0], -item[2] + item[1]))
    return left, right, index


def candidate_is_retained(row: dict, spans: list[tuple[int, int, int]]) -> bool:
    """Whether a candidate is selected or linked to a retained manual span."""
    if row.get("decision") == "exclude":
        return False
    return bool(row.get("accepted")) or _edited_manual_span(row, spans) is not None


def retained_candidate_span(row: dict, spans: list[tuple[int, int, int]]) -> tuple[int, int] | None:
    """Source bounds associated with a retained candidate, including manual edits."""
    if row.get("decision") == "exclude":
        return None
    if row.get("accepted"):
        first = int(row["frame"])
        return first, int(row.get("last_frame", first)) + 1
    edited = _edited_manual_span(row, spans)
    return edited[:2] if edited is not None else None


def _spatial(row: dict) -> bool:
    for line in row.get("lines") or ():
        try:
            values = [float(value) for value in line[:4]]
            if (len(values) == 4 and all(math.isfinite(value) and 0 <= value <= 1 for value in values)
                    and math.hypot(values[2] - values[0], values[3] - values[1]) > .001):
                return True
        except (TypeError, ValueError):
            continue
    return False


def list_selected_tracks(project: dict) -> list[dict]:
    """List reviewed eligible tracks, joining only confirmed trajectory IDs."""
    rows = project.get("candidates") or []
    spans = manual_candidate_spans(project.get("manual_ranges"))
    groups: dict[tuple, list[int]] = {}
    linked_manual = set()
    for index, row in enumerate(rows):
        if not candidate_is_retained(row, spans):
            continue
        edited_span = _edited_manual_span(row, spans)
        if edited_span is not None:
            linked_manual.add(edited_span[2])
        key = ("trajectory", str(row["trajectory_group_id"])) if row.get("trajectory_group_id") else ("row", index)
        groups.setdefault(key, []).append(index)
    result = []
    for members in groups.values():
        effective = [(_edited_manual_span(rows[i], spans) or
                      (int(rows[i]["frame"]), int(rows[i].get("last_frame", rows[i]["frame"])) + 1, -1))
                     for i in members]
        start = min(span[0] for span in effective)
        end = max(span[1] for span in effective)
        eligible = all(_spatial(rows[i]) for i in members)
        edited = any(rows[i].get("decision") == "edited" for i in members)
        status = "已调边界" if edited else "已入选"
        result.append({"index": members[0], "members": tuple(members), "start": start, "end": end,
                       "label": f"{start}–{end - 1} 帧 · 同一颗流星（{len(members)} 段，{status}）" if len(members) > 1 else
                                f"{start}–{end - 1} 帧 · {status}流星",
                       "eligible": eligible, "overlay_eligible": eligible, "base_only": False,
                       "reason": "" if eligible else "缺少轨迹位置；只有时间范围无法安全提取流星"})
    for start, end, index in spans:
        # A full-span explicit rejection vetoes a retained manual surrogate;
        # short unrelated rejected candidates inside a manual range do not.
        vetoed = False
        for row in rows:
            if row.get("decision") != "exclude" or not _spatial(row):
                continue
            first = int(row["frame"])
            last = int(row.get("last_frame", first)) + 1
            overlap = max(0, min(end, last) - max(start, first))
            if overlap >= (end - start) / 2 or (
                    row.get("category") == "meteor" and abs(first - start) <= 1 and
                    overlap >= (last - first) / 2):
                vetoed = True
                break
        if index not in linked_manual and not vetoed:
            result.append({"index": -index - 1, "members": (), "start": start, "end": end,
                           "label": f"{start}–{end - 1} 帧 · 手动保留区间（仅可作原片背景）",
                           "eligible": True, "overlay_eligible": False, "base_only": True,
                           "reason": "没有已关联的空间轨迹；可用原片作背景，不能作为叠加流星；该时间段内其他亮迹无法单独去除"})
    return sorted(result, key=lambda item: (item["start"], item["index"]))


def _check_cancel(cancel_event) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RuntimeError("任务已取消")


def _clean_indices(rows: list[dict], count: int,
                   manual_spans: list[tuple[int, int, int]] = ()) -> np.ndarray:
    blocked = np.zeros(count, dtype=np.bool_)
    for row in rows:
        try:
            start = max(0, int(row["frame"]))
            end = min(count, int(row.get("last_frame", start)) + 1)
        except (KeyError, TypeError, ValueError):
            continue
        blocked[start:end] = True
    for start, end, _ in manual_spans:
        blocked[max(0, start):min(count, end)] = True
    available = np.flatnonzero(~blocked)
    if not len(available):
        raise ValueError("没有候选轨迹之外的干净参考帧，无法安全提取实拍流星")
    return available


def _nearest_clean(available: np.ndarray, start: int, end: int) -> tuple[int, int]:
    before = available[available < start]
    after = available[available >= end]
    if len(before) and len(after):
        return int(before[-1]), int(after[0])
    if len(before):
        return int(before[-1]), int(before[-1])
    if len(after):
        return int(after[0]), int(after[0])
    raise ValueError("所选轨迹附近没有干净参考帧")


def _corridor_width(width: int, height: int) -> int:
    return max(10, min(32, round(min(width, height) * .018)))


def _corridor(row: dict, width: int, height: int, *,
              bounds: tuple[int, int, int, int] | None = None) -> np.ndarray:
    x0, y0, x1, y1 = bounds or (0, 0, width, height)
    mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
    thickness = _corridor_width(width, height)
    for line in row.get("lines") or ():
        try:
            values = [float(value) for value in line[:4]]
            if len(values) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in values):
                continue
        except (TypeError, ValueError):
            continue
        p0 = (round(values[0] * (width - 1)) - x0, round(values[1] * (height - 1)) - y0)
        p1 = (round(values[2] * (width - 1)) - x0, round(values[3] * (height - 1)) - y0)
        if p0 == p1:
            continue
        # A selected track is a corridor, not a complete pre-painted trail.
        # Source-minus-clean pixels determine each actual moving frame.
        cv2.line(mask, p0, p1, 255, thickness, cv2.LINE_AA)
    return mask


def _confirmed_bridges(rows: list[dict], members: tuple[int, ...],
                       effective_rows: list[tuple[int, int, int]],
                       width: int, height: int, fps: float) -> list[tuple[int, int, np.ndarray]]:
    """Fill only short gaps between explicitly linked same-trajectory rows."""
    ordered = sorted(members, key=lambda index: effective_rows[index][0])
    result = []
    for left_index, right_index in zip(ordered, ordered[1:]):
        left, right = effective_rows[left_index], effective_rows[right_index]
        if not 0 < right[0] - left[1] <= round(fps):
            continue
        if not (rows[left_index].get("trajectory_group_id") and
                rows[left_index].get("trajectory_group_id") == rows[right_index].get("trajectory_group_id")):
            continue
        points = []
        for index in (left_index, right_index):
            for line in rows[index].get("lines") or ():
                try:
                    values = [float(value) for value in line[:4]]
                except (TypeError, ValueError):
                    continue
                if len(values) == 4 and all(math.isfinite(value) and 0 <= value <= 1 for value in values):
                    points.extend(((round(values[0] * (width - 1)), round(values[1] * (height - 1))),
                                   (round(values[2] * (width - 1)), round(values[3] * (height - 1)))))
        if len(points) < 4:
            continue
        first, last = max(((a, b) for a in points for b in points),
                          key=lambda pair: math.dist(pair[0], pair[1]))
        mask = np.zeros((height, width), np.uint8)
        cv2.line(mask, first, last, 255, _corridor_width(width, height), cv2.LINE_AA)
        seam = max(2, round(.25 * fps))
        result.append((max(left[0], left[1] - seam),
                       min(right[1], right[0] + seam), mask))
    return result


def _aligned_weak_signal(labels: np.ndarray, count: int, area: np.ndarray,
                         longitudinal: np.ndarray, cross: np.ndarray, thickness: int,
                         recent: np.ndarray | None) -> np.ndarray:
    pixels = labels > 0
    indices = labels[pixels]
    along, across = longitudinal[pixels], cross[pixels]
    sizes = np.maximum(1, area)
    along_mean = np.bincount(indices, along, minlength=count) / sizes
    cross_mean = np.bincount(indices, across, minlength=count) / sizes
    along_variance = np.bincount(indices, along ** 2, minlength=count) / sizes - along_mean ** 2
    cross_variance = np.bincount(indices, across ** 2, minlength=count) / sizes - cross_mean ** 2
    axial = ((along_variance >= max(4.0, (.20 * thickness) ** 2)) &
             (along_variance >= 2.5 * (cross_variance + 1)))
    attached = axial & (np.abs(cross_mean) <= .24 * thickness)
    if recent is not None:
        overlap = np.bincount(labels[recent], minlength=count)
        fading = ((along_variance >= max(3.0, (.10 * thickness) ** 2)) &
                  (along_variance >= 1.75 * (cross_variance + 1)))
        attached |= (fading & (overlap >= np.maximum(4, .35 * area)) &
                     (np.abs(cross_mean) <= 1.15 * thickness))
    attached &= area >= 6
    attached[0] = False
    return attached


def _follow_track_signal(luma: np.ndarray, anchor: np.ndarray, threshold: float,
                         thickness: int, recent: np.ndarray | None) -> np.ndarray:
    # The saved line locates the track; the source pixels define its shape.
    # Limit the search to a local band, including room at each line end.
    distance = cv2.distanceTransform(np.uint8(~anchor), cv2.DIST_L2, cv2.DIST_MASK_5)
    weak = luma > threshold
    if recent is not None:
        # A previous footprint can lower the local evidence threshold. Every
        # kept pixel still has to be brighter in this actual source frame.
        weak |= recent & (luma > max(5.0, .65 * threshold))
    weak &= distance <= 3 * thickness
    if not np.any(weak):
        return weak
    moments = cv2.moments(np.uint8(anchor), binaryImage=True)
    angle = .5 * math.atan2(2 * moments["mu11"], moments["mu20"] - moments["mu02"])
    center_x = moments["m10"] / moments["m00"]
    center_y = moments["m01"] / moments["m00"]
    y, x = np.ogrid[:anchor.shape[0], :anchor.shape[1]]
    longitudinal = (x - center_x) * math.cos(angle) + (y - center_y) * math.sin(angle)
    cross = (y - center_y) * math.cos(angle) - (x - center_x) * math.sin(angle)
    strong = (luma > max(12.0, 2 * threshold)) & weak
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(strong), 8)
    seed = anchor & (np.abs(cross) <= .33 * thickness)
    support = np.bincount(labels[seed], minlength=count)
    area = stats[:, cv2.CC_STAT_AREA]
    attached = support >= np.maximum(3, .06 * area)
    # A late bright knot can drift just beyond the guide but remain joined
    # to a weaker segment that still has substantial support inside it.
    weak_count, weak_labels, weak_stats, _ = cv2.connectedComponentsWithStats(np.uint8(weak), 8)
    weak_support = np.bincount(weak_labels[seed], minlength=weak_count)
    weak_attached = weak_support >= np.maximum(6, .05 * weak_stats[:, cv2.CC_STAT_AREA])
    weak_attached[0] = False
    axial = _aligned_weak_signal(weak_labels, weak_count, weak_stats[:, cv2.CC_STAT_AREA],
                                longitudinal, cross, thickness, recent)
    bridge = np.zeros(count, np.int32)
    bridge[labels[strong]] = weak_labels[strong]
    near = np.bincount(labels[strong & (distance <= thickness / 2)], minlength=count)
    attached |= weak_attached[bridge] & (near >= np.maximum(3, .20 * area))
    attached[0] = False
    core = attached[labels] | (axial[weak_labels] & (np.abs(cross) <= 1.45 * thickness))
    if not np.any(core):
        return core
    near_core = cv2.distanceTransform(np.uint8(~core), cv2.DIST_L2, cv2.DIST_MASK_5) <= thickness
    near_axis = np.abs(cross) <= thickness * .65
    # Keep faint glow only when it connects to an anchored bright component;
    # the narrow axis also accommodates a continuous, fading trail.
    faint = weak & (near_core | near_axis) & (~strong | core)
    count, labels = cv2.connectedComponents(np.uint8(faint), connectivity=8)
    attached = np.bincount(labels[core], minlength=count) > 0
    attached[0] = False
    return attached[labels]


def _recent_track_pixels(previous: ResidualLayer | None, frame: int, x0: int, y0: int,
                         x1: int, y1: int, thickness: int) -> np.ndarray | None:
    if previous is None or not 0 < abs(frame - previous.frame) <= 2:
        return None
    left, right = max(x0, previous.x0), min(x1, previous.x1)
    top, bottom = max(y0, previous.y0), min(y1, previous.y1)
    if left >= right or top >= bottom:
        return None
    recent = np.zeros((y1 - y0, x1 - x0), np.uint8)
    evidence = previous.residual[top - previous.y0:bottom - previous.y0, left - previous.x0:right - previous.x0]
    recent[top - y0:bottom - y0, left - x0:right - x0] = evidence.max(axis=2) >= 5
    diameter = 2 * max(1, thickness // 8) + 1
    return cv2.dilate(recent, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))) > 0


def _remove_static_point_residuals(delta: np.ndarray, luma: np.ndarray, reference: np.ndarray,
                                   anchor: np.ndarray, threshold: float, thickness: int, *,
                                   protect_axis: bool = True) -> None:
    """Remove brightness changes shaped like compact points already in the clean frame."""
    radius = max(3, min(7, round(.20 * thickness)))
    kernel_size = 2 * radius + 3
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    reference_luma = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY).astype(np.float32)
    prominence = cv2.morphologyEx(reference_luma, cv2.MORPH_TOPHAT, kernel)
    compact = prominence > max(10.0, 1.5 * threshold)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(np.uint8(compact), 8)
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if area < 3 or max(width, height) > 2 * radius + 1 or max(width, height) > 1.8 * min(width, height):
            continue
        center_x, center_y = (round(value) for value in centroids[index])
        if protect_axis and anchor[center_y, center_x]:
            continue
        component = labels[y:y+height, x:x+width] == index
        signal = luma[y:y+height, x:x+width]
        profile = prominence[y:y+height, x:x+width]
        peak = float(profile[component].max())
        central = component & (profile >= .45 * peak)
        if not np.any(signal[central] > threshold):
            continue
        padded = (slice(max(0, y - radius), y + height + radius),
                  slice(max(0, x - radius), x + width + radius))
        rim = luma[padded][labels[padded] == 0]
        if not rim.size:
            continue
        surround = max(0.0, float(np.median(rim)))
        gain = float(np.quantile((signal[central] - surround) / profile[central], .65))
        if not 0 < gain <= .7:
            continue
        # Preserve any extended current-frame light underneath the point.
        original = signal[component]
        corrected = np.maximum(original - gain * profile[component], np.minimum(original, surround))
        divisor = np.maximum(original, 1e-6)
        delta[y:y+height, x:x+width][component] *= np.maximum(corrected, 0)[:, None] / divisor[:, None]
        signal[component] = corrected


def _layer(frame_index: int, source: np.ndarray, clean: np.ndarray,
           mask: np.ndarray, settings: EventSettings, first: int, *,
           follow_signal: bool = False, previous: ResidualLayer | None = None,
           boundary: bool = False) -> ResidualLayer | None:
    left, top, width, height = cv2.boundingRect(mask)
    if not width or not height:
        return None
    def read_region(pad: int):
        x0, x1 = max(0, left - pad), min(source.shape[1], left + width + pad)
        y0, y1 = max(0, top - pad), min(source.shape[0], top + height + pad)
        delta = source[y0:y1, x0:x1].astype(np.float32) - clean[y0:y1, x0:x1].astype(np.float32)
        luma = delta[..., 0] * .114 + delta[..., 1] * .587 + delta[..., 2] * .299
        return x0, y0, x1, y1, delta, luma, mask[y0:y1, x0:x1] > 0

    x0, y0, x1, y1, delta, luma, local_mask = read_region(8)
    outside = luma[~local_mask]
    noise = float(np.median(np.abs(outside - np.median(outside)))) if outside.size else 0.0
    threshold = max(6.0, noise * 5.0)
    thickness = _corridor_width(source.shape[1], source.shape[0])
    if follow_signal:
        x0, y0, x1, y1, delta, luma, local_mask = read_region(3 * thickness + 4)
    active = np.uint8((luma > threshold) & local_mask)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(active, 8)
    valid = stats[:, cv2.CC_STAT_AREA] >= 3
    valid[0] = False
    keep = valid[labels]
    tracked_signal = False
    if follow_signal:
        # Glows are positive increments. Noise measured on the negative side
        # does not mistake a wide bright halo for background variation.
        outer = luma[::2, ::2][~local_mask[::2, ::2]]
        negative = -outer[outer < 0]
        shadow_noise = float(np.percentile(negative, 75)) if negative.size >= 8 else 0.0
        weak_threshold = max(5.0, 2.8 * shadow_noise)
        _remove_static_point_residuals(delta, luma, clean[y0:y1, x0:x1], local_mask, weak_threshold, thickness,
                                       protect_axis=not boundary)
        recent = _recent_track_pixels(previous, frame_index, x0, y0, x1, y1, thickness)
        tracked = _follow_track_signal(luma, local_mask, weak_threshold, thickness, recent)
        tracked_signal = bool(np.any(tracked))
        if tracked_signal:
            keep = tracked
        elif boundary:
            return None
    if not np.any(keep):
        return None
    if follow_signal:
        # Store only the touched rectangle in the shared preview/export cache.
        left, top, width, height = cv2.boundingRect(np.uint8(keep))
        right, bottom = left + width + 4, top + height + 4
        left, top = max(0, left - 4), max(0, top - 4)
        area = (slice(top, bottom), slice(left, right))
        keep, delta, luma = keep[area], delta[area], luma[area]
        x0, y0 = x0 + left, y0 + top
        x1, y1 = x0 + keep.shape[1], y0 + keep.shape[0]
    alpha = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), 1.0)
    if tracked_signal:
        # Feather only beyond the measured footprint. An already isolated
        # weak filament keeps its current-frame signal at full strength.
        alpha[~keep & (luma > weak_threshold)] = 0.0
        alpha[keep] = 1.0
    residual = np.maximum(delta, 0) * alpha[..., None]
    return ResidualLayer(frame_index, x0, y0, x1, y1, residual, settings, frame_index - first)


def _margin_frame_count(fps: float) -> int:
    return math.floor(math.nextafter(.24 * fps, math.inf))


def _continue_margin(layer: ResidualLayer, previous: ResidualLayer,
                     conflicts: list[dict], info: VideoInfo) -> ResidualLayer | None:
    """Keep only current-frame components continuing the reviewed track."""
    thickness = _corridor_width(info.width, info.height)
    radius = max(2, thickness // 2)
    x0, y0, x1, y1 = layer.x0, layer.y0, layer.x1, layer.y1
    width, height = x1 - x0, y1 - y0
    support = np.zeros((height + 2 * radius, width + 2 * radius), np.uint8)
    left, right = max(x0 - radius, previous.x0), min(x1 + radius, previous.x1)
    top, bottom = max(y0 - radius, previous.y0), min(y1 + radius, previous.y1)
    if left >= right or top >= bottom:
        return None
    rest = previous.residual[top-previous.y0:bottom-previous.y0, left-previous.x0:right-previous.x0]
    support[top-y0+radius:bottom-y0+radius, left-x0+radius:right-x0+radius] = rest.max(axis=2) >= 5
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    nearby = cv2.dilate(support, kernel)[radius:radius + height, radius:radius + width] > 0
    active = layer.residual.max(axis=2) >= 5
    for row in conflicts:
        conflict = _corridor(row, info.width, info.height, bounds=(x0, y0, x1, y1))
        active &= conflict == 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(active), 8)
    overlap = np.bincount(labels[nearby], minlength=count)
    valid = overlap >= np.maximum(3, .15 * stats[:, cv2.CC_STAT_AREA])
    valid[0] = False
    if not np.any(valid):
        return None
    keep = valid[labels]
    return replace(layer, residual=np.where(keep[..., None], layer.residual, 0))


def onset_range_frames(minimum: float | None, maximum: float | None, fps: float) -> tuple[int, int]:
    """Return the inclusive frame bounds relative to the output start."""
    if (not all(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
                for value in (minimum, maximum)) or not 0 <= minimum <= maximum or
            not math.isfinite(maximum * fps)):
        raise ValueError("随机出场区间须填非负秒数，结束不能早于开始")
    left, right = minimum * fps, maximum * fps
    first = math.ceil(math.nextafter(left, -math.inf))
    last = math.floor(math.nextafter(right, math.inf))
    if minimum == maximum or first > last:
        first = last = round(left + (right - left) / 2)
    return first, last


class SameScreenBackgroundTooShort(ValueError):
    def __init__(self, track: dict, source_start: int, source_end: int, earliest: int, fps: float):
        flight = track["end"] - track["start"]
        self.required_source_end = source_start + earliest + flight
        super().__init__(
            f"背景可用 {(source_end - source_start) / fps:.2f} 秒。原片 {track['start']}–{track['end'] - 1} 帧的"
            f"流星飞行 {flight / fps:.2f} 秒，从 {earliest / fps:.2f} 秒出场至少需要 "
            f"{(earliest + flight) / fps:.2f} 秒背景。请提前出场区间起点、延长背景片段或取消叠加这颗流星。")


def _onset_track_hash(seed: tuple, track: dict) -> bytes:
    identity = (track["index"], track["members"], track["start"], track["end"])
    return hashlib.sha256(repr((seed, identity)).encode("ascii")).digest()


def _density_integral(density: tuple[float, ...]) -> Callable[[float], float]:
    # The four segments have equal widths. Their common width cancels when
    # comparing cumulative weight with a quantile of the feasible weight.
    prefix = [0.0]
    for left, right in zip(density, density[1:]):
        prefix.append(prefix[-1] + .5 * (left + right))

    def weight_at(fraction: float) -> float:
        segment = min(3, int(fraction * 4))
        part = fraction * 4 - segment
        left, right = density[segment:segment + 2]
        return prefix[segment] + left * part + .5 * (right - left) * part * part

    return weight_at


def _density_onset_slot(weight_at: Callable[[float], float], quantile: float,
                       total_slots: int, feasible_slots: int) -> int:
    total_weight = weight_at(feasible_slots / total_slots)
    if total_weight <= 0:
        return int(quantile * feasible_slots)
    target = quantile * total_weight
    left, right = 0, feasible_slots - 1
    while left < right:
        center = (left + right) // 2
        if weight_at((center + 1) / total_slots) < target:
            left = center + 1
        else:
            right = center
    return left


def _random_same_screen_offsets(base: dict, overlays: list[dict], info: VideoInfo,
                                source_start: int, source_end: int,
                                first: int, last: int,
                                density: tuple[float, ...] | None = None) -> dict[int, int]:
    available = source_end - source_start
    if overlays:
        longest = max(overlays, key=lambda track: track["end"] - track["start"])
        if first + longest["end"] - longest["start"] > available:
            raise SameScreenBackgroundTooShort(longest, source_start, source_end, first, info.fps)
    onset = base["start"] - source_start
    seed = (info.frames, info.fps, base["index"], base["start"], base["end"])
    if density is not None:
        ranked = sorted(enumerate(overlays, start=1), key=lambda item: _onset_track_hash(seed, item[1]))
        weight_at = _density_integral(density)
        total_slots = last - first + 1
        return {position: first - onset + _density_onset_slot(
            weight_at, (rank + .5) / len(ranked), total_slots,
            min(last, available - (track["end"] - track["start"])) - first + 1)
            for rank, (position, track) in enumerate(ranked)}
    offsets = {}
    for position, track in enumerate(overlays, start=1):
        flight = track["end"] - track["start"]
        latest = min(last, available - flight)
        digest = _onset_track_hash(seed, track)
        # Map a stable uniform fraction into the feasible slots. Enlarging
        # the range can move a track later without picking a new fraction.
        offset = int.from_bytes(digest, "big") * (latest - first + 1) // (1 << 256)
        offsets[position] = first + offset - onset
    return offsets


def live_same_screen_offsets(project: dict, selected_indices: list[int], base_index: int,
                             stagger_seconds: float = 0.0,
                             info: VideoInfo | None = None,
                             first_onset_seconds: float | None = None,
                             last_onset_seconds: float | None = None,
                             source_start: int | None = None, *,
                             onset_min_seconds: float | None = None,
                             onset_max_seconds: float | None = None,
                             onset_density: OnsetDensity | None = None) -> dict[int, int]:
    """Stable per-track frame offsets relative to the background meteor's onset.

    Keys are positions in the base-first ``clips`` list returned by prepare.
    """
    if not isinstance(stagger_seconds, (int, float)) or isinstance(stagger_seconds, bool) or not (
            math.isfinite(stagger_seconds) and 0 <= stagger_seconds <= 5):
        raise ValueError("错开出场时间必须在 0–5 秒之间")
    info = info or probe_video(Path(project["video_path"]))
    order = [base_index, *[index for index in selected_indices if index != base_index]]
    minimum = first_onset_seconds if onset_min_seconds is None else onset_min_seconds
    maximum = last_onset_seconds if onset_max_seconds is None else onset_max_seconds
    density = normalize_onset_density(onset_density)
    if density is not None and minimum is None and maximum is None:
        minimum, maximum = 0.0, stagger_seconds
    if minimum is not None or maximum is not None:
        first, last = onset_range_frames(minimum, maximum, info.fps)
        tracks = {item["index"]: item for item in list_selected_tracks(project)}
        base = tracks[base_index]
        if source_start is None:
            source_start = max(0, base["start"] - round(.5 * info.fps))
        return _random_same_screen_offsets(base, [tracks[index] for index in order[1:]], info,
                                           source_start, info.frames, first, last, density)
    if stagger_seconds == 0:
        return {}
    slots = max(1, round(stagger_seconds * info.fps))
    seed = f"{base_index}|{','.join(map(str, sorted(selected_indices)))}"
    ranked = sorted(enumerate(order[1:], start=1),
                    key=lambda item: hashlib.sha256(f"{seed}|{item[1]}".encode()).digest())
    if len(ranked) == 1:
        position, identity = ranked[0]
        floor = max(1, slots // 3)
        digest = hashlib.sha256(f"{seed}|single|{identity}".encode()).digest()
        return {position: floor + int.from_bytes(digest[:8], "big") % (slots - floor + 1)}
    return {position: 1 + rank * slots // len(ranked)
            for rank, (position, _) in enumerate(ranked)}


def live_same_screen_timing(project: dict, selected_indices: list[int], base_index: int,
                            info: VideoInfo | None = None,
                            stagger_seconds: float = 0.0,
                            background_seconds: float = 0.0,
                            background_bounds: tuple[int, int] | None = None,
                            first_onset_seconds: float | None = None,
                            last_onset_seconds: float | None = None, *,
                            onset_min_seconds: float | None = None,
                            onset_max_seconds: float | None = None,
                            onset_density: OnsetDensity | None = None) -> dict:
    """Plan source bounds by selected candidate identity, before pixel work."""
    info = info or probe_video(Path(project["video_path"]))
    tracks = {item["index"]: item for item in list_selected_tracks(project)}
    if (not isinstance(selected_indices, list) or len(set(selected_indices)) != len(selected_indices) or
            any(not isinstance(index, int) or isinstance(index, bool) or index not in tracks
                for index in selected_indices)):
        raise ValueError("只能选择不重复的已入选流星轨迹")
    if base_index not in selected_indices or base_index not in tracks:
        raise ValueError("请从已选流星中指定一颗作为原片背景")
    if len(selected_indices) < 2:
        raise ValueError("实拍同屏至少需要两颗已入选流星")
    if any(not tracks[index]["overlay_eligible"] for index in selected_indices if index != base_index):
        raise ValueError("只有时间范围的手动区间不能叠加；请把它设为原片背景或选择有轨迹位置的流星")
    base = tracks[base_index]
    start = max(0, base["start"] - round(.5 * info.fps))
    if background_bounds is not None:
        if (len(background_bounds) != 2 or any(not isinstance(value, int) or isinstance(value, bool)
                                            for value in background_bounds) or
                not 0 <= background_bounds[0] <= base["start"] < base["end"] <= background_bounds[1] <= info.frames):
            raise ValueError("背景片段范围必须包含选作背景的整颗流星，且不能超过原片")
        start = background_bounds[0]
    if not isinstance(background_seconds, (int, float)) or isinstance(background_seconds, bool) or not (
            math.isfinite(background_seconds) and background_seconds >= 0):
        raise ValueError("背景时长请填写非负秒数；0 表示自动")
    fixed_end = None
    if background_bounds is not None:
        if background_seconds:
            raise ValueError("背景时长与背景片段两端不能同时指定")
        fixed_end = background_bounds[1]
    elif background_seconds:
        duration = background_seconds * info.fps
        if not math.isfinite(duration) or max(1, round(duration)) > info.frames - start:
            raise ValueError(f"底片段到视频结尾最多可播放 {(info.frames - start) / info.fps:.2f} 秒")
        fixed_end = start + max(1, round(duration))
    overlays = [tracks[index] for index in selected_indices if index != base_index]
    minimum = first_onset_seconds if onset_min_seconds is None else onset_min_seconds
    maximum = last_onset_seconds if onset_max_seconds is None else onset_max_seconds
    density = normalize_onset_density(onset_density)
    if density is not None and minimum is None and maximum is None:
        minimum, maximum = 0.0, stagger_seconds
    random_range = minimum is not None or maximum is not None
    if random_range:
        first, last = onset_range_frames(minimum, maximum, info.fps)
        offsets = _random_same_screen_offsets(base, overlays, info, start, fixed_end or info.frames, first, last, density)
    else:
        offsets = live_same_screen_offsets(project, selected_indices, base_index, stagger_seconds, info)
    required_span = max(track["end"] - track["start"] + offsets.get(position, 0)
                        for position, track in enumerate([base, *overlays]))
    required_end = base["start"] + required_span
    if required_end > info.frames:
        raise ValueError("所选底片段接近视频结尾，无法播完其他流星的原始飞行；请改选更早的底片段")
    end = min(info.frames, max(base["start"] + round(info.fps), required_end))
    if fixed_end is not None:
        minimum_end = end if background_seconds and not random_range else required_end
        if fixed_end < minimum_end:
            if background_bounds is not None:
                raise ValueError("背景片段结束太早，会切断所选流星的飞行")
            raise ValueError(f"背景时长至少需要 {(minimum_end - start) / info.fps:.2f} 秒，才能播完所选流星")
        end = fixed_end
    else:
        margin = _margin_frame_count(info.fps)
        tail_end = max(base["start"] + offsets.get(position, 0) + track["end"] - track["start"] +
                       min(margin, info.frames - track["end"])
                       for position, track in enumerate([base, *overlays]))
        end = min(info.frames, max(end, tail_end))
    return {"source_start": start, "source_end": end,
            "onset": base["start"] - start, "output_frames": end - start,
            "required_source_end": required_end,
            "base_index": base_index, "overlay_offsets": offsets,
            "stagger_seconds": float(stagger_seconds),
            "background_seconds": float(background_seconds),
            "background_bounds": background_bounds}


def prepare_live_same_screen(project: dict, selected_indices: list[int], base_index: int,
                             progress: Callable[[float, str], None] | None = None,
                             cancel_event=None, stagger_seconds: float = 0.0,
                             background_seconds: float = 0.0,
                             layer_cache: dict | None = None,
                             background_bounds: tuple[int, int] | None = None,
                             first_onset_seconds: float | None = None,
                             last_onset_seconds: float | None = None, *,
                             onset_min_seconds: float | None = None,
                             onset_max_seconds: float | None = None,
                             onset_density: OnsetDensity | None = None,
                             preview_batch: Callable[[VideoInfo, list[EventClip], list[EventClip],
                                                      dict, int, int], None] | None = None
                             ) -> tuple[VideoInfo, list[EventClip], None, list[EventClip]]:
    """Decode only selected frame spans and nearby clean references.

    The chosen base clip plays its original source frames and remains visible
    only once. Other selected clips keep their original flight durations.
    Preview batches use the full plan's timing. Their offsets index the clips
    in that batch, and the counts describe prepared and selected overlays.
    The function returns the complete, export-ready result as usual.
    """
    progress = progress or (lambda *_: None)
    video = Path(project.get("video_path") or "")
    if not video.is_file():
        raise ValueError("区间项目中的原视频不存在")
    info = probe_video(video)
    saved_info = project.get("info") or {}
    if any(saved_info.get(key) is not None and abs(float(saved_info[key]) - float(getattr(info, key))) >
           (.01 if key == "fps" else 0) for key in ("width", "height", "fps", "frames")):
        raise ValueError("原视频与区间项目记录不一致")
    tracks = {item["index"]: item for item in list_selected_tracks(project)}
    if not selected_indices or len(set(selected_indices)) != len(selected_indices):
        raise ValueError("请选择不重复的已入选流星")
    if any(index not in tracks for index in selected_indices):
        raise ValueError("只能选择当前已入选的流星轨迹")
    timing = live_same_screen_timing(project, selected_indices, base_index, info,
                                     stagger_seconds, background_seconds, background_bounds,
                                     first_onset_seconds, last_onset_seconds,
                                     onset_min_seconds=onset_min_seconds,
                                     onset_max_seconds=onset_max_seconds,
                                     onset_density=onset_density)
    # The established same-screen renderer picks the first clip with a given
    # start frame. Ordering by explicit identity disambiguates same-start rows.
    selected = [tracks[index] for index in [base_index, *[x for x in selected_indices if x != base_index]]]
    if any(not item["eligible"] for item in selected):
        raise ValueError("所选流星缺少轨迹位置；请先在原剪辑项目中确认空间轨迹")
    settings = EventSettings("延长并淡出", 100.0, 0.0, 0.0, 1.0, 16, 3,
                             "匀速", 1.0, 1.0, 1.0)
    selected_positions = {item["index"]: position for position, item in enumerate(selected)}
    overlay_total = len(selected) - 1
    preview_clips: dict[int, EventClip] = {}
    suppressed: list[EventClip] = []

    def publish_preview() -> None:
        _check_cancel(cancel_event)
        positions = sorted(preview_clips)
        offsets = {index: timing["overlay_offsets"].get(position, 0)
                   for index, position in enumerate(positions) if position}
        preview_batch(info, [preview_clips[position] for position in positions], list(suppressed),
                      {**timing, "overlay_offsets": offsets}, len(positions) - 1, overlay_total)

    def empty_layer(frame: int, first: int) -> ResidualLayer:
        return ResidualLayer(frame, 0, 0, 1, 1, np.zeros((1, 1, 3), np.float32), settings, frame - first)

    if preview_batch is not None:
        first, end = selected[0]["start"], selected[0]["end"]
        frames = (first,) if end - first == 1 else (first, end - 1)
        preview_clips[0] = EventClip(first, [empty_layer(frame, first) for frame in frames], settings)
        publish_preview()
    rows = project["candidates"]
    manual_spans = manual_candidate_spans(project.get("manual_ranges"))
    effective_rows = [(_edited_manual_span(row, manual_spans) or
                       (int(row["frame"]), int(row.get("last_frame", row["frame"])) + 1, -1))
                      for row in rows]
    bridges_by_item = {item["index"]: _confirmed_bridges(rows, item["members"], effective_rows,
                                                          info.width, info.height, info.fps)
                       for item in selected}
    available = _clean_indices(rows, info.frames, manual_spans)
    if any(bridges_by_item.values()):
        blocked = np.zeros(info.frames, np.bool_)
        for bridges in bridges_by_item.values():
            for first, end, _ in bridges:
                blocked[first:end] = True
        available = available[~blocked[available]]
        if not len(available):
            raise ValueError("确认轨迹之外没有干净参考帧")
    selected_members = {index for item in selected for index in item["members"]}
    base_primary_frames = {int(rows[index]["frame"]) for index in selected[0]["members"]}
    base_manual = (selected[0]["start"], selected[0]["end"]) if selected[0]["base_only"] else None
    bridge_regions = [bridge for bridges in bridges_by_item.values() for bridge in bridges]
    def belongs_to_confirmed_bridge(index: int, row: dict) -> bool:
        first, end, _ = effective_rows[index]
        if not any(first < right and end > left for left, right, _ in bridge_regions):
            return False
        mask = _corridor(row, info.width, info.height)
        area = cv2.countNonZero(mask)
        return bool(area and any(first < right and end > left and
                                 cv2.countNonZero(cv2.bitwise_and(mask, bridge_mask)) >= area * .35
                                 for left, right, bridge_mask in bridge_regions))

    suppressed_rows = [(index, row) for index, row in enumerate(rows)
                       if index not in selected_members and
                       row.get("source_bridge_duplicate_of") not in base_primary_frames and
                       effective_rows[index][0] < timing["source_end"] and
                       effective_rows[index][1] > timing["source_start"] and
                       (base_manual is None or effective_rows[index][1] <= base_manual[0] or
                        effective_rows[index][0] >= base_manual[1]) and
                        not belongs_to_confirmed_bridge(index, row)]
    if any(not _spatial(row) for _, row in suppressed_rows):
        raise ValueError("底片段中还有缺少轨迹位置的候选，无法保证只显示所选流星；请换一颗底片段")
    selected_cache = layer_cache.setdefault("selected", {}) if layer_cache is not None else {}
    suppressed_cache = layer_cache.setdefault("suppressed", {}) if layer_cache is not None else {}
    native_cache = layer_cache.setdefault("native", {}) if layer_cache is not None else {}
    margin_frames = _margin_frame_count(info.fps)
    pending_margin_frames = sorted({frame for item in selected
                                    if not item["base_only"] and item["index"] not in selected_cache
                                    for span in (range(max(0, item["start"] - margin_frames), item["start"]),
                                                 range(item["end"], min(info.frames, item["end"] + margin_frames)))
                                    for frame in span})
    claims: dict[int, list[int]] = {frame: [] for frame in pending_margin_frames}
    if claims:
        for index, (first, end, _) in enumerate(effective_rows):
            lo, hi = bisect_left(pending_margin_frames, first), bisect_left(pending_margin_frames, end)
            for frame in pending_margin_frames[lo:hi]:
                claims[frame].append(index)
    total = sum(item["end"] - item["start"] for item in selected if item["index"] not in selected_cache)
    for index, _ in suppressed_rows:
        left = max(effective_rows[index][0], timing["source_start"])
        right = min(effective_rows[index][1], timing["source_end"])
        cached_record = suppressed_cache.get(index)
        if cached_record is None:
            total += right - left
        else:
            covered_left, covered_right, _ = cached_record
            total += max(0, covered_left - left) + max(0, right - covered_right)
    done = 0
    reader = None

    def track_guide(item: dict) -> list[tuple[int, int, np.ndarray]]:
        guides = [(effective_rows[index][0], effective_rows[index][1],
                   _corridor(rows[index], info.width, info.height)) for index in item["members"]]
        return guides + list(bridges_by_item.get(item["index"], ()))

    def frame_guide(guides: list[tuple[int, int, np.ndarray]], frame: int) -> np.ndarray | None:
        mask = None
        for left, right, guide in guides:
            if left <= frame < right:
                mask = guide if mask is None else cv2.max(mask, guide)
        return mask

    def clean_for(first: int, end: int) -> np.ndarray:
        before, after = _nearest_clean(available, first, end)
        return ((reader.read(before).astype(np.uint16) + reader.read(after).astype(np.uint16)) // 2).astype(np.uint8)

    def read_margins(item: dict, layers: list[ResidualLayer],
                     guides: list[tuple[int, int, np.ndarray]]) -> list[ResidualLayer]:
        if not layers or not margin_frames:
            return []
        first, end = item["start"], item["end"]
        left, right = max(0, first - margin_frames), min(info.frames, end + margin_frames)
        if left <= available[0] and available[-1] < right:
            # A short source can cover the entire margin window without
            # having a clean comparison beyond it. The reviewed clip still plays.
            return []
        members = set(item["members"])
        own_trajectory = {rows[index].get("trajectory_group_id") for index in members} - {None, ""}
        own_starts = {int(rows[index]["frame"]) for index in members}
        clean = None
        margins = []
        for boundary, previous, frames in ((first, layers[0], range(first - 1, left - 1, -1)),
                                            (end - 1, layers[-1], range(end, right))):
            guide = frame_guide(guides, boundary)
            if guide is None:
                continue
            for frame in frames:
                if abs(frame - previous.frame) > 2:
                    break
                _check_cancel(cancel_event)
                if clean is None:
                    try:
                        clean = clean_for(left, right)
                    except ValueError:
                        return margins
                try:
                    picture = reader.read(frame)
                except ValueError:
                    break
                layer = _layer(frame, picture, clean, guide, settings, first,
                               follow_signal=True, previous=previous, boundary=True)
                if layer is None:
                    continue
                conflicts = [rows[index] for index in claims.get(frame, ()) if index not in members and
                             rows[index].get("trajectory_group_id") not in own_trajectory and
                             rows[index].get("source_bridge_duplicate_of") not in own_starts]
                layer = _continue_margin(layer, previous, conflicts, info)
                if layer is not None:
                    margins.append(layer)
                    previous = layer
        return sorted(margins, key=lambda layer: layer.frame)

    def with_native_removal(item: dict, clip: EventClip) -> EventClip:
        nonlocal reader
        first, end = item["start"], item["end"]
        visible = range(max(first, timing["source_start"]), min(end, timing["source_end"]))
        cache = native_cache.setdefault(item["index"], {}) if visible else {}
        missing = [frame for frame in visible if frame not in cache]
        if missing:
            if reader is None:
                reader = _CachedFrameReader(video, capacity=5)
            clean = clean_for(first, end)
            guides = track_guide(item)
            for frame_index in missing:
                _check_cancel(cancel_event)
                mask = frame_guide(guides, frame_index)
                cache[frame_index] = (_layer(frame_index, reader.read(frame_index), clean, mask, settings, first)
                                      if mask is not None else None)
        return replace(clip, native_removal_layers=[cache[frame] for frame in visible if cache[frame] is not None])

    def preview_track(item: dict, clip: EventClip) -> None:
        position = selected_positions[item["index"]]
        preview_clips[position] = with_native_removal(item, clip) if position else clip
        ready = len(preview_clips) - 1
        if position and ready < overlay_total and (ready in (1, 3, 24) or ready % 96 == 0):
            publish_preview()

    to_suppress = [{"start": effective_rows[index][0], "end": effective_rows[index][1],
                    "members": (index,), "index": index, "label": f"候选 {index}"}
                   for index, _ in suppressed_rows]
    work = [*selected, *to_suppress]
    if preview_batch is not None:
        # Prepare a few short, early overlays first without changing their
        # eventual order or start frames. Clear a small number of distractions
        # from the background before the first overlay batch when inexpensive.
        priority = sorted(selected[1:], key=lambda item: (
            timing["overlay_offsets"].get(selected_positions[item["index"]], 0) // max(1, round(info.fps / 2)),
            item["end"] - item["start"], abs(item["start"] - selected[0]["start"])))[:3]
        suppress_frames = sum(min(item["end"], timing["source_end"]) -
                              max(item["start"], timing["source_start"]) for item in to_suppress)
        work = [*priority, *(item for item in selected if item not in priority)]
        work = [*to_suppress, *work] if suppress_frames <= 18 else [*work, *to_suppress]

    try:
        for item in work:
            _check_cancel(cancel_event)
            is_selected = item in selected
            first, end = int(item["start"]), int(item["end"])
            if first < 0 or end > info.frames or first >= end:
                raise ValueError("已入选流星的帧范围无效")
            if is_selected:
                cached = selected_cache.get(item["index"])
                if cached is not None:
                    if preview_batch is not None:
                        preview_track(item, cached)
                    continue
                ranges = [(first, end)]
                layers = []
            else:
                visible_start = max(first, timing["source_start"])
                visible_end = min(end, timing["source_end"])
                cached_record = suppressed_cache.get(item["index"])
                if cached_record is None:
                    ranges = [(visible_start, visible_end)]
                    layers = []
                    covered_start, covered_end = visible_start, visible_end
                else:
                    covered_start, covered_end, cached_clip = cached_record
                    if covered_start <= visible_start and covered_end >= visible_end:
                        if cached_clip.layers:
                            suppressed.append(cached_clip)
                        continue
                    ranges = []
                    if visible_start < covered_start:
                        ranges.append((visible_start, min(visible_end, covered_start)))
                    if visible_end > covered_end:
                        ranges.append((max(visible_start, covered_end), visible_end))
                    layers = list(cached_clip.layers)
                    covered_start = min(visible_start, covered_start)
                    covered_end = max(visible_end, covered_end)
            if reader is None:
                reader = _CachedFrameReader(video, capacity=5)
            clean = clean_for(first, end)
            guides = track_guide(item)
            previous = None
            for range_start, range_end in ranges:
                for frame_index in range(range_start, range_end):
                    _check_cancel(cancel_event)
                    mask = frame_guide(guides, frame_index)
                    if mask is not None:
                        layer = _layer(frame_index, reader.read(frame_index), clean, mask, settings, first,
                                       follow_signal=is_selected, previous=previous)
                        if layer is not None:
                            layers.append(layer)
                            previous = layer
                    done += 1
                    progress(done / max(1, total) * 25.0, f"提取实拍流星 {done}/{total} 帧")
            if not layers and is_selected and not item["base_only"]:
                raise ValueError(f"{item['label']} 在原片中没有可分离的逐帧亮度；请检查轨迹位置和时间范围")
            if layers or is_selected and item["base_only"] or not is_selected:
                margins = read_margins(item, layers, guides) if is_selected else None
                if is_selected:
                    # Preserve the reviewed effective time span even when the
                    # first or last source frame is too faint to isolate.
                    present = {layer.frame for layer in layers}
                    for boundary in (first, end - 1):
                        if boundary not in present:
                            layers.append(empty_layer(boundary, first))
                    layers.sort(key=lambda layer: layer.frame)
                layers.sort(key=lambda layer: layer.frame)
                clip = EventClip(first, layers, settings, margin_layers=margins)
                if is_selected:
                    selected_cache[item["index"]] = clip
                    if preview_batch is not None:
                        preview_track(item, clip)
                else:
                    if layers:
                        suppressed.append(clip)
                    suppressed_cache[item["index"]] = (covered_start, covered_end, clip)
        # Only the narrow original footprint is subtracted from native
        # background footage. The adaptive footprint is for the overlay.
        clips = [selected_cache[base_index], *(with_native_removal(item, selected_cache[item["index"]])
                                              for item in selected[1:])]
    finally:
        if reader is not None:
            reader.close()
    return info, clips, None, suppressed


def render_selected_same_screen(project: dict, selected_indices: list[int], base_index: int,
                                output_path: Path,
                                progress: Callable[[float, str], None] | None = None,
                                encoding_quality: str = "匹配源视频（推荐）",
                                cancel_event=None, stagger_seconds: float = 0.0,
                                background_seconds: float = 0.0,
                                layer_cache: dict | None = None,
                                background_bounds: tuple[int, int] | None = None,
                                first_onset_seconds: float | None = None,
                                last_onset_seconds: float | None = None, *,
                                onset_min_seconds: float | None = None,
                                onset_max_seconds: float | None = None,
                                onset_density: OnsetDensity | None = None,
                                use_nvenc: bool = False) -> Path:
    progress = progress or (lambda *_: None)
    info, clips, background, suppressed = prepare_live_same_screen(project, selected_indices,
                                                                   base_index, progress, cancel_event,
                                                                   stagger_seconds, background_seconds,
                                                                   layer_cache, background_bounds,
                                                                   first_onset_seconds, last_onset_seconds,
                                                                   onset_min_seconds=onset_min_seconds,
                                                                   onset_max_seconds=onset_max_seconds,
                                                                   onset_density=onset_density)
    _check_cancel(cancel_event)
    timing = live_same_screen_timing(project, selected_indices, base_index, info,
                                     stagger_seconds, background_seconds, background_bounds,
                                     first_onset_seconds, last_onset_seconds,
                                     onset_min_seconds=onset_min_seconds,
                                     onset_max_seconds=onset_max_seconds,
                                     onset_density=onset_density)
    return render_video(Path(project["video_path"]), Path(output_path), info, clips, 1.0, False,
                        progress, encoding_quality, same_screen=True,
                        fixed_background=background, retain_finished=False,
                        base_clip_frame=clips[0].start_frame, suppressed_clips=suppressed,
                        cancel_event=cancel_event,
                        overlay_offsets=timing["overlay_offsets"],
                        base_source_bounds=(timing["source_start"], timing["source_end"]),
                        use_nvenc=use_nvenc)
