"""Editable meteor/complement intervals and smooth whole-video retiming."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache

import numpy as np


DEFAULT_METEOR_BUFFER_SECONDS = 0.3
DEFAULT_LIVE_BACKGROUND_SPEED = 40


@dataclass
class VideoInterval:
    start: int                 # Inclusive source frame
    end: int                   # Exclusive source frame
    kind: str                  # "meteor", "buffer" or "nonmeteor"
    peak: float                # Protected: constant 0.25–1x; nonmeteor: plateau 1–64x

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RetimingInterval(VideoInterval):
    """An effective clip with an identity in the original source partition."""
    anchor: tuple[int, int] | None = None
    buffer_side: str | None = None
    transition_seconds: float | None = None
    transition_curve: str | None = None
    speed_curve: tuple[tuple[float, float], ...] | None = None
    inherited_peak: float | None = None

    def to_dict(self) -> dict:
        value = {"start": self.start, "end": self.end, "kind": self.kind, "peak": self.peak}
        if self.transition_seconds is not None:
            value["transition_seconds"] = self.transition_seconds
        if self.transition_curve is not None:
            value["transition_curve"] = self.transition_curve
        if self.speed_curve is not None:
            value["speed_curve"] = self.speed_curve
        return value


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
                             merge_enabled: bool, gap_seconds: float, *,
                             width: int = 960, height: int = 540) -> list[dict]:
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
    from video_metrics import resolved_trajectory_ids

    identities = resolved_trajectory_ids(candidates, width, height)
    by_trajectory: dict[tuple[str, int], list[tuple[int, int, int]]] = {}
    for row in ordered:
        group_id = identities.get(row[2])
        if group_id is not None:
            by_trajectory.setdefault(group_id, []).append(row)
    atoms = []
    consumed: set[int] = set()
    for start, end, index in ordered:
        if index in consumed:
            continue
        members = by_trajectory.get(identities.get(index), [])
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


def add_meteor_buffers(intervals: list[VideoInterval], frame_count: int, fps: float,
                       seconds: float = DEFAULT_METEOR_BUFFER_SECONDS, short_gap_seconds: float = 0.,
                       overrides: dict[tuple[str, int], int] | None = None,
                       *, include_anchors: bool = False,
                       selected_overrides: dict[tuple[str, int], int] | None = None) -> list[VideoInterval]:
    """Carve constant-speed protection out of gaps while retaining meteor bounds."""
    validate_intervals(intervals, frame_count)
    _group_gap(fps, seconds)
    _group_gap(fps, short_gap_seconds)
    requested = round(seconds * fps)
    overrides = overrides or {}
    selected_overrides = selected_overrides or {}
    result = []

    def piece(start, end, kind, peak, anchor, side=None):
        if include_anchors:
            return RetimingInterval(start, end, kind, peak, anchor, side)
        return VideoInterval(start, end, kind, peak)

    for index, item in enumerate(intervals):
        anchor = (item.start, item.end)
        if item.kind != "nonmeteor":
            result.append(piece(item.start, item.end, item.kind, item.peak, anchor) if include_anchors else item)
            continue
        left = index > 0 and intervals[index - 1].kind == "meteor"
        right = index + 1 < len(intervals) and intervals[index + 1].kind == "meteor"
        span = item.end - item.start
        before = overrides.get(("after", item.start), requested) if left else 0
        after = overrides.get(("before", item.end), requested) if right else 0
        short_gap = left and right and span / fps < short_gap_seconds
        if before + after > span or short_gap:
            share = before / (before + after) if before + after else .5
            before = min(span - 1, max(1, round(span * share))) if span > 1 and before and after else round(span * share)
            after = span - before
        left_request = selected_overrides.get(("after", item.start)) if left else None
        right_request = selected_overrides.get(("before", item.end)) if right else None
        if left_request is not None and right_request is not None:
            before, after = left_request, right_request
            if before + after > span:
                before = round(span * before / (before + after))
                if span > 1 and left_request and right_request:
                    before = min(span - 1, max(1, before))
                after = span - before
        elif left_request is not None:
            before = min(left_request, span - after)
        elif right_request is not None:
            after = min(right_request, span - before)
        first, last = item.start + before, item.end - after
        if before:
            result.append(piece(item.start, first, "buffer", 1.0, anchor, "after"))
        if first < last:
            result.append(piece(first, last, "nonmeteor", item.peak, anchor))
        if after:
            result.append(piece(last, item.end, "buffer", 1.0, anchor, "before"))
    validate_intervals(result, frame_count)
    return result


def validate_intervals(intervals: list[VideoInterval], frame_count: int) -> None:
    if not intervals or intervals[0].start != 0 or intervals[-1].end != frame_count:
        raise ValueError("变速区间必须覆盖完整源视频")
    for index, item in enumerate(intervals):
        if item.kind not in {"meteor", "buffer", "nonmeteor"} or item.start >= item.end:
            raise ValueError("变速区间类型或边界无效")
        if not math.isfinite(item.peak):
            raise ValueError("播放倍率必须是有限数")
        if item.kind == "meteor" and not .25 <= item.peak <= 1.0:
            raise ValueError("流星区间只能设置 0.25–1 倍恒速")
        if item.kind == "buffer" and not .25 <= item.peak <= 1.0:
            raise ValueError("缓冲区间只能设置 0.25–1 倍恒速")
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


TRANSITION_CURVES = ("smooth", "linear")
SPEED_CURVE_PRESETS = {
    "original": ((0., 1.), (1., 1.)),
    "smooth_fast": ((0., 1.), (.06, 1.5), (.16, 4.), (.28, 8.),
                    (.72, 8.), (.84, 4.), (.94, 1.5), (1., 1.)),
    "quick_fast": ((0., 1.), (.05, 8.), (.95, 8.), (1., 1.)),
    "slow_fast": ((0., 1.), (.18, 1.), (.38, 2.), (.62, 8.), (.88, 8.), (.97, 3.), (1., 1.)),
    "fast_slow": ((0., 1.), (.03, 3.), (.12, 8.), (.38, 8.), (.62, 2.), (.82, 1.), (1., 1.)),
}
SPEED_CURVE_PRESETS.update({
    f"{name}_40": tuple((position, 1. + (speed - 1.) * (DEFAULT_LIVE_BACKGROUND_SPEED - 1.) / 7.)
                        for position, speed in SPEED_CURVE_PRESETS[name])
    for name in ("smooth_fast", "quick_fast", "slow_fast", "fast_slow")
})


def normalize_speed_curve(points):
    """Validate source-time knots and a strictly positive playback speed."""
    if not isinstance(points, (list, tuple)) or not 2 <= len(points) <= 32:
        raise ValueError("非流星段速度曲线需要 2–32 个控制点")
    normalized = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("速度控制点需要位置与倍速")
        x, speed = point
        if type(x) not in (float, int) or type(speed) not in (float, int) or not 0 <= x <= 1 or not 1 <= speed <= 64:
            raise ValueError("速度控制点需要 0–1 的位置和 1–64 倍的速度")
        if normalized and x <= normalized[-1][0]:
            raise ValueError("速度控制点必须按源片时间严格递增")
        normalized.append((float(x), float(speed)))
    if normalized[0][0] != 0. or normalized[-1][0] != 1.:
        raise ValueError("速度曲线必须包含非流星段的起点与终点")
    return tuple(normalized)


def speed_at(position: float, peak: float, transition_fraction: float = .5,
             transition_curve: str = "smooth") -> float:
    """Smooth 1x→peak, constant middle, smooth peak→1x in source time."""
    t = max(0.0, min(1.0, position))
    fraction = max(0.0, min(.5, transition_fraction))
    if transition_curve not in TRANSITION_CURVES:
        raise ValueError("过渡曲线无效")
    if fraction == 0 or fraction <= t <= 1.0 - fraction:
        return peak
    progress = min(t, 1.0 - t) / fraction
    if transition_curve == "smooth":
        progress = (1.0 - math.cos(math.pi * progress)) * .5
    return 1.0 + (peak - 1.0) * progress


def _transition_frames(span: int, fps: float, transition_seconds: float) -> float:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("视频帧率必须为正数")
    if not math.isfinite(transition_seconds) or not 0 <= transition_seconds <= 60:
        raise ValueError("过渡秒数需为 0–60")
    return min(span / 2.0, transition_seconds * fps)


@lru_cache(maxsize=128)
def _unit_ramp(peak: float, curve: str, steps: int) -> tuple[np.ndarray, np.ndarray]:
    positions = np.linspace(0.0, 1.0, steps + 1)
    progress = (1.0 - np.cos(np.pi * positions)) * .5 if curve == "smooth" else positions
    inverse = 1.0 / (1.0 + (peak - 1.0) * progress)
    elapsed = np.r_[0.0, np.cumsum((inverse[1:] + inverse[:-1]) / (2 * steps))]
    return positions, elapsed


def _ramp_timing(span: int, peak: float, ramp: float, curve: str):
    if curve not in TRANSITION_CURVES:
        raise ValueError("过渡曲线无效")
    if peak == 1.0 or ramp == 0:
        return None, None, 0.0, span / peak
    # Use shared normalized lookup tables so many tiny gaps and long high-fps
    # transitions have bounded setup cost independent of the source length.
    steps = max(128, min(4096, 2 ** math.ceil(math.log2(ramp * 8))))
    x, elapsed = _unit_ramp(peak, curve, steps)
    ramp_time = float(elapsed[-1]) * ramp
    return x, elapsed, ramp_time, 2 * ramp_time + (span - 2 * ramp) / peak


def interval_transition(item: VideoInterval, seconds: float, curve: str) -> tuple[float, str]:
    """Read an interval's overrides, falling back to the project's defaults."""
    local_seconds = getattr(item, "transition_seconds", None)
    local_curve = getattr(item, "transition_curve", None)
    return seconds if local_seconds is None else local_seconds, curve if local_curve is None else local_curve


def interval_speed_curve(item, fps, transition_seconds=1., transition_curve="smooth", *, inherited=False):
    """Expose the explicit knots or project the original ramp for editing."""
    points = getattr(item, "speed_curve", None)
    if points is not None and not inherited:
        return normalize_speed_curve(points)
    seconds, curve = interval_transition(item, transition_seconds, transition_curve)
    span = item.end - item.start
    fraction = _transition_frames(span, fps, seconds) / span
    peak = getattr(item, "inherited_peak", None) or item.peak
    if fraction == 0. or peak == 1.:
        return (0., peak), (1., peak)
    fractions = (0., .25, .5, .75, 1.) if curve == "smooth" else (0., 1.)
    knots = {fraction * index for index in fractions}
    knots |= {1. - x for x in knots}
    return tuple((x, speed_at(x, peak, fraction, curve)) for x in sorted(knots))


@lru_cache(maxsize=128)
def _speed_curve_clock(points):
    xs, rates = np.asarray(points, dtype=np.float64).T
    width = np.diff(xs)
    relative_change = np.diff(rates) / rates[:-1]
    log_change = np.log1p(relative_change)
    integral = np.divide(log_change, relative_change, out=np.ones_like(width),
                         where=relative_change != 0.)
    elapsed = np.r_[0., np.cumsum(width * integral / rates[:-1])]
    return xs, width, elapsed, log_change


def _speed_curve_offsets(clock, elapsed_frames, span):
    xs, width, elapsed, log_change = clock
    elapsed_normalized = elapsed_frames / span
    part = np.minimum(len(elapsed) - 2, np.searchsorted(elapsed[1:], elapsed_normalized, side="right"))
    delta = elapsed_normalized - elapsed[part]
    duration = elapsed[part + 1] - elapsed[part]
    progress = np.divide(delta, duration, out=np.zeros_like(delta), where=duration > 0.)
    np.clip(progress, 0., 1., out=progress)
    change = log_change[part]
    normalized = np.divide(np.expm1(progress * change), np.expm1(change), out=progress, where=change != 0.)
    return span * (xs[part] + width[part] * normalized)


def _interval_timing(item, fps, transition_seconds, transition_curve):
    span = item.end - item.start
    seconds, curve = interval_transition(item, transition_seconds, transition_curve)
    ramp = _transition_frames(span, fps, seconds) if item.kind == "nonmeteor" else 0.0
    x, ramp_elapsed, ramp_time, elapsed = _ramp_timing(span, item.peak, ramp, curve)
    return ramp, x, ramp_elapsed, ramp_time, elapsed


def interval_output_frames(item: VideoInterval, fps: float, transition_seconds: float = 1.0,
                           transition_curve: str = "smooth") -> int:
    """The exact output-frame count used by source_positions for one interval."""
    curve = getattr(item, "speed_curve", None)
    if curve is not None:
        if item.kind != "nonmeteor":
            raise ValueError("可调速度曲线只适用于非流星段")
        elapsed = _speed_curve_clock(normalize_speed_curve(curve))[2][-1] * (item.end - item.start)
        return max(1, round(float(elapsed)))
    *_, elapsed = _interval_timing(item, fps, transition_seconds, transition_curve)
    return max(1, round(elapsed))


def source_positions(intervals: list[VideoInterval], frame_count: int, fps: float,
                     transition_seconds: float = 1.0, transition_curve: str = "smooth") -> np.ndarray:
    """Integrate reciprocal speed; sample at constant output frame cadence."""
    validate_intervals(intervals, frame_count)
    counts = [interval_output_frames(item, fps, transition_seconds, transition_curve)
              for item in intervals]
    positions = np.empty(sum(counts), dtype=np.float64)
    cursor = 0
    for item, count in zip(intervals, counts):
        span = item.end - item.start
        curve = getattr(item, "speed_curve", None)
        clock = _speed_curve_clock(normalize_speed_curve(curve)) if curve is not None else None
        if clock is None:
            ramp, x, ramp_elapsed, ramp_time, elapsed = _interval_timing(item, fps, transition_seconds, transition_curve)
            plateau_end = ramp_time + (span - 2 * ramp) / item.peak
        protected = item.kind != "nonmeteor"
        sample_speed = span / count if protected and (count - 1) * item.peak < span - 1 else item.peak
        for first in range(0, count, 262_144):
            stop = min(count, first + 262_144)
            output_time = np.arange(first, stop, dtype=np.float64)
            offsets = _speed_curve_offsets(clock, output_time, span) if clock is not None else output_time * sample_speed
            if protected:
                # Repeat complete protected source frames, including the last
                # frame when a near-1x rate rounds down on a short interval.
                np.floor(offsets, out=offsets)
                np.minimum(span - 1, offsets, out=offsets)
            elif clock is None and x is not None:
                before = output_time < ramp_time
                after = output_time > plateau_end
                middle = ~(before | after)
                offsets[before] = ramp * np.interp(output_time[before] / ramp, ramp_elapsed, x)
                offsets[middle] = ramp + (output_time[middle] - ramp_time) * item.peak
                offsets[after] = span - ramp * np.interp((elapsed - output_time[after]) / ramp,
                                                         ramp_elapsed, x)
            positions[cursor + first:cursor + stop] = item.start + offsets
        cursor += count
    return positions


def ranges_from_events(events: list, frame_count: int, fps: float) -> list[VideoInterval]:
    ranges = []
    for event in events:
        if not event.accepted:
            continue
        offsets = [0] + [int(stroke.frame_offset) for stroke in event.strokes if not stroke.erase]
        ranges.append((event.frame + min(offsets), event.frame + max(offsets) + 1))
    return partition_intervals(ranges, frame_count, fps)
