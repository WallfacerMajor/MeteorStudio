"""Editable meteor/complement intervals and smooth whole-video retiming."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class VideoInterval:
    start: int                 # Inclusive source frame
    end: int                   # Exclusive source frame
    kind: str                  # "meteor" or "nonmeteor"
    peak: float                # Meteor: constant 0.25–1x; nonmeteor: plateau 1–64x

    def to_dict(self) -> dict:
        return asdict(self)


def merge_meteor_ranges(ranges: list[tuple[int, int]], frame_count: int, fps: float) -> list[tuple[int, int]]:
    """Merge overlaps and touching ranges, keeping distinct nearby meteors editable."""
    bounded = sorted((max(0, start), min(frame_count, end)) for start, end in ranges if end > start)
    merged: list[list[int]] = []
    for start, end in bounded:
        if start >= end:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _group_gap(fps: float, gap_seconds: float) -> float:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("视频帧率必须为正数")
    if not math.isfinite(gap_seconds) or gap_seconds < 0:
        raise ValueError("合并间隔必须是非负有限秒数")
    return gap_seconds


def group_visible_candidates(candidates: list[dict], visible_indices: list[int], fps: float,
                             merge_enabled: bool, gap_seconds: float) -> list[dict]:
    """Group only visible cards by source time; never change candidate decisions.

    Each result has members (original candidate indexes), a half-open source
    interval, representative_index (the earliest member), and count. A
    positive gap joins only when its exact duration is *less* than the limit.
    """
    gap_limit = _group_gap(fps, gap_seconds)
    # Dense ground-light detections can bridge across many consecutive seconds.
    # Keep each review card navigable even when every local pair is close.
    max_group_frames = 10 * fps
    max_group_members = 32
    ordered = []
    seen: set[int] = set()
    for index in visible_indices:
        if index in seen:
            continue
        seen.add(index)
        candidate = candidates[index]
        start = int(candidate["frame"])
        end = int(candidate.get("last_frame", start)) + 1
        if start < 0 or end <= start:
            raise ValueError("候选帧区间无效")
        ordered.append((start, end, index))
    ordered.sort(key=lambda row: (row[0], row[1], row[2]))
    # A source-pixel-confirmed trajectory is one review card even with the
    # ordinary nearby-time merge switch off.  Other nearby tracks stay apart.
    by_trajectory: dict[str, list[tuple[int, int, int]]] = {}
    for row in ordered:
        group_id = candidates[row[2]].get("trajectory_group_id")
        if group_id is not None:
            by_trajectory.setdefault(str(group_id), []).append(row)
    atoms = []
    consumed: set[int] = set()
    for start, end, index in ordered:
        if index in consumed:
            continue
        group_id = candidates[index].get("trajectory_group_id")
        members = by_trajectory.get(str(group_id), []) if group_id is not None else []
        if len(members) >= 2:
            members.sort(key=lambda row: (row[0], row[1], row[2]))
            consumed.update(row[2] for row in members)
            atoms.append((members[0][0], max(row[1] for row in members),
                          tuple(row[2] for row in members)))
        else:
            consumed.add(index)
            atoms.append((start, end, (index,)))
    atoms.sort(key=lambda row: (row[0], row[1], row[2][0]))
    groups: list[dict] = []
    for start, end, members in atoms:
        same_start_or_contained = (bool(groups) and
                                   (start == int(candidates[groups[-1]["members"][-1]]["frame"]) or
                                    end <= groups[-1]["end"]))
        if (merge_enabled and groups and
                (same_start_or_contained or
                 (groups[-1]["count"] < max_group_members and
                  max(groups[-1]["end"], end) - groups[-1]["start"] <= max_group_frames)) and
                (start <= groups[-1]["end"] or
                 (start - groups[-1]["end"]) / fps < gap_limit)):
            group = groups[-1]
            group["end"] = max(group["end"], end)
            group["members"] += members
            group["count"] += len(members)
        else:
            groups.append({"members": members, "start": start, "end": end,
                           "representative_index": members[0], "count": len(members)})
    return groups


def group_intervals_for_display(base_intervals: list[VideoInterval], frame_count: int,
                                fps: float, merge_enabled: bool,
                                gap_seconds: float) -> tuple[list[VideoInterval], list[tuple[int, ...]]]:
    """Return effective retiming and its original interval indexes.

    The caller keeps base_intervals as the editable/persisted source. Only a
    short nonmeteor gap directly between two meteors becomes a 1x bridge.
    Adjacent meteors with the same speed coalesce into one effective interval,
    avoiding separate output-frame rounding while preserving the base map.
    """
    gap_limit = _group_gap(fps, gap_seconds)
    validate_intervals(base_intervals, frame_count)
    effective: list[VideoInterval] = []
    base_map: list[tuple[int, ...]] = []
    for index, original in enumerate(base_intervals):
        bridge = (merge_enabled and original.kind == "nonmeteor" and
                  0 < index < len(base_intervals) - 1 and
                  base_intervals[index - 1].kind == "meteor" and
                  base_intervals[index + 1].kind == "meteor" and
                  (original.end - original.start) / fps < gap_limit)
        item = VideoInterval(original.start, original.end,
                             "meteor" if bridge else original.kind,
                             1.0 if bridge else original.peak)
        if (merge_enabled and effective and item.kind == "meteor" and
                effective[-1].kind == "meteor" and effective[-1].peak == item.peak):
            effective[-1].end = item.end
            base_map[-1] += (index,)
        else:
            effective.append(item)
            base_map.append((index,))
    validate_intervals(effective, frame_count)
    return effective, base_map


def merge_nearby_interval_gaps(base_intervals: list[VideoInterval], frame_count: int,
                               fps: float, merge_enabled: bool,
                               gap_seconds: float) -> list[VideoInterval]:
    """Convenience wrapper for consumers that only need effective intervals."""
    return group_intervals_for_display(base_intervals, frame_count, fps,
                                       merge_enabled, gap_seconds)[0]


def partition_intervals(ranges: list[tuple[int, int]], frame_count: int, fps: float,
                        meteor_peak: float = 1.0, nonmeteor_peak: float = 8.0) -> list[VideoInterval]:
    result: list[VideoInterval] = []
    cursor = 0
    for start, end in merge_meteor_ranges(ranges, frame_count, fps):
        if start > cursor:
            result.append(VideoInterval(cursor, start, "nonmeteor", nonmeteor_peak))
        # Legacy callers sometimes pass >1 for meteors; only new slow motion
        # values may override the 1x default.
        meteor_speed = (meteor_peak if math.isfinite(meteor_peak) and
                        .25 <= meteor_peak <= 1.0 else 1.0)
        result.append(VideoInterval(start, end, "meteor", meteor_speed))
        cursor = end
    if cursor < frame_count:
        result.append(VideoInterval(cursor, frame_count, "nonmeteor", nonmeteor_peak))
    return result


def validate_intervals(intervals: list[VideoInterval], frame_count: int) -> None:
    if not intervals or intervals[0].start != 0 or intervals[-1].end != frame_count:
        raise ValueError("变速区间必须覆盖完整源视频")
    for index, item in enumerate(intervals):
        if item.kind not in {"meteor", "nonmeteor"} or item.start >= item.end:
            raise ValueError("变速区间类型或边界无效")
        if not math.isfinite(item.peak):
            raise ValueError("播放倍率必须是有限数")
        if item.kind == "meteor" and not .25 <= item.peak <= 1.0:
            raise ValueError("流星区间只能设置 0.25–1 倍恒速")
        if item.kind == "nonmeteor" and not 1.0 <= item.peak <= 64.0:
            raise ValueError("非流星最高倍速必须在 1–64 倍之间")
        if index and item.start != intervals[index - 1].end:
            raise ValueError("变速区间必须连续且不重叠")


def normalize_meteor_speed(intervals: list[VideoInterval]) -> list[VideoInterval]:
    """Keep valid per-meteor slow motion; normalize legacy >1x to 1x."""
    return [VideoInterval(item.start, item.end, item.kind,
                          (item.peak if math.isfinite(item.peak) and
                           .25 <= item.peak <= 1.0 else 1.0)
                          if item.kind == "meteor" else item.peak)
            for item in intervals]


def move_boundary(intervals: list[VideoInterval], left_index: int, frame: int) -> None:
    """Move the shared boundary while preserving every interval's own settings."""
    if not 0 <= left_index < len(intervals) - 1:
        raise IndexError(left_index)
    left, right = intervals[left_index:left_index + 2]
    boundary = max(left.start + 1, min(right.end - 1, int(frame)))
    left.end = right.start = boundary


def speed_at(position: float, peak: float, transition_fraction: float = .5) -> float:
    """Smooth 1x→peak, constant middle, smooth peak→1x in source time."""
    t = max(0.0, min(1.0, position))
    fraction = max(0.0, min(.5, transition_fraction))
    if fraction == 0:
        return peak
    if t < fraction:
        return 1.0 + (peak - 1.0) * (1.0 - math.cos(math.pi * t / fraction)) * .5
    if t > 1.0 - fraction:
        return 1.0 + (peak - 1.0) * (1.0 - math.cos(math.pi * (1.0 - t) / fraction)) * .5
    return peak


def _transition_frames(span: int, fps: float, transition_seconds: float) -> float:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("视频帧率必须为正数")
    if not math.isfinite(transition_seconds) or not 0 <= transition_seconds <= 60:
        raise ValueError("过渡秒数需为 0–60")
    return min(span / 2.0, transition_seconds * fps)


def _ramp_timing(span: int, peak: float, ramp: float):
    if peak == 1.0 or ramp == 0:
        return None, None, 0.0, span / peak
    steps = max(128, math.ceil(ramp * 8))
    x = np.linspace(0.0, ramp, steps + 1)
    inverse = 1.0 / (1.0 + (peak - 1.0) * .5 * (1.0 - np.cos(np.pi * x / ramp)))
    elapsed = np.r_[0.0, np.cumsum((inverse[1:] + inverse[:-1]) * np.diff(x) * .5)]
    ramp_time = float(elapsed[-1])
    return x, elapsed, ramp_time, 2 * ramp_time + (span - 2 * ramp) / peak


def interval_output_frames(item: VideoInterval, fps: float, transition_seconds: float = 1.0) -> int:
    """The exact output-frame count used by source_positions for one interval."""
    span = item.end - item.start
    ramp = _transition_frames(span, fps, transition_seconds) if item.kind == "nonmeteor" else 0.0
    _, _, _, elapsed = _ramp_timing(span, item.peak, ramp)
    return max(1, round(elapsed))


def source_positions(intervals: list[VideoInterval], frame_count: int, fps: float,
                     transition_seconds: float = 1.0) -> np.ndarray:
    """Integrate reciprocal speed; sample at constant output frame cadence."""
    validate_intervals(intervals, frame_count)
    positions: list[np.ndarray] = []
    for item in intervals:
        span = item.end - item.start
        ramp = _transition_frames(span, fps, transition_seconds) if item.kind == "nonmeteor" else 0.0
        x, ramp_elapsed, ramp_time, elapsed = _ramp_timing(span, item.peak, ramp)
        count = max(1, round(elapsed))
        output_time = np.arange(count, dtype=np.float64)
        if item.kind == "meteor":
            # Integer source indexes repeat frames for slow motion. This
            # preserves every original meteor frame and never blends it away.
            offsets = np.minimum(span - 1, np.floor(output_time * item.peak))
        elif ramp == 0 or item.peak == 1.0:
            offsets = output_time * item.peak
        else:
            plateau_end = ramp_time + (span - 2 * ramp) / item.peak
            offsets = np.empty(count, dtype=np.float64)
            before = output_time < ramp_time
            after = output_time > plateau_end
            middle = ~(before | after)
            offsets[before] = np.interp(output_time[before], ramp_elapsed, x)
            offsets[middle] = ramp + (output_time[middle] - ramp_time) * item.peak
            offsets[after] = span - np.interp(elapsed - output_time[after], ramp_elapsed, x)
        positions.append(item.start + offsets)
    return np.concatenate(positions)


def ranges_from_events(events: list, frame_count: int, fps: float) -> list[VideoInterval]:
    ranges = []
    for event in events:
        if not event.accepted:
            continue
        offsets = [0] + [int(stroke.frame_offset) for stroke in event.strokes if not stroke.erase]
        ranges.append((event.frame + min(offsets), event.frame + max(offsets) + 1))
    return partition_intervals(ranges, frame_count, fps)
