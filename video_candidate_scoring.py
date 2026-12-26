"""Stable, reviewable meteor-likelihood ranking for already detected video tracks.

The scanner's original score measures line strength. This module derives the
user-facing relative meteor score without decoding any more frames. Both values
remain in saved projects. This is a ranking heuristic, not a probability.
"""

from __future__ import annotations

import bisect
import copy
import math
from collections import Counter, defaultdict
from dataclasses import asdict

from video_intervals import VideoInterval, normalize_meteor_speed, partition_intervals


SCORE_VERSION = "r26-relative-v2"
_CELL = 0.05
_NEAR_SECONDS = 15.0
_DIFFUSE_WORDS = ("扩散灯光", "同时增亮", "同时变化", "灯光扫光", "扫光扩散")


def _info_value(info, key: str, default):
    return info.get(key, default) if isinstance(info, dict) else getattr(info, key, default)


def _number(value, default=0.0):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def _center(candidate: dict) -> tuple[float, float] | None:
    lines = candidate.get("lines") or []
    if not lines or len(lines[0]) < 4:
        return None
    try:
        x1, y1, x2, y2 = map(float, lines[0][:4])
    except (ValueError, TypeError):
        return None
    if not all(map(math.isfinite, (x1, y1, x2, y2))):
        return None
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def _diffuse(reason: str) -> bool:
    return any(word in reason for word in _DIFFUSE_WORDS)


def _track_length(candidate: dict, info) -> float:
    stored = _number(candidate.get("length_px"), -1)
    if stored >= 0:
        return stored
    lines = candidate.get("lines") or []
    if not lines or len(lines[0]) < 4:
        return 0.0
    width = _number(_info_value(info, "width", 0))
    height = _number(_info_value(info, "height", 0))
    x1, y1, x2, y2 = map(float, lines[0][:4])
    return math.hypot((x2 - x1) * width, (y2 - y1) * height)


def _interference_neighborhood(candidates: list[dict], fps: float) -> list[tuple[int, int]]:
    """Count previously detected light interference near each track in space/time.

    Only ground-classified tracks are evidence. No screen-height cut or video
    timestamp is hard-coded. The index keeps large projects quick to rescore.
    """
    cells: dict[tuple[int, int], list[tuple[int, float, float, bool]]] = defaultdict(list)
    centers = [_center(item) for item in candidates]
    for item, point in zip(candidates, centers):
        if point is None:
            continue
        ground = item.get("category") == "ground"
        diffuse = _diffuse(str(item.get("detection_reason", item.get("reason", ""))))
        if not ground and not diffuse:
            continue
        x, y = point
        frame = int(item.get("frame", 0))
        cells[(math.floor(x / _CELL), math.floor(y / _CELL))].append((frame, x, y, ground))
    frames_by_cell = {}
    for key, rows in cells.items():
        rows.sort(key=lambda row: row[0])
        frames_by_cell[key] = [row[0] for row in rows]

    pad = max(1, round(_NEAR_SECONDS * fps))
    counts = []
    for item, point in zip(candidates, centers):
        if point is None or item.get("category") not in {"meteor", "suspected"}:
            counts.append((0, 0))
            continue
        x, y = point
        frame = int(item.get("frame", 0))
        cell_x, cell_y = math.floor(x / _CELL), math.floor(y / _CELL)
        ground_count = diffuse_count = 0
        for ix in range(cell_x - 1, cell_x + 2):
            for iy in range(cell_y - 1, cell_y + 2):
                key = (ix, iy)
                rows = cells.get(key)
                if not rows:
                    continue
                frame_keys = frames_by_cell[key]
                first = bisect.bisect_left(frame_keys, frame - pad)
                last = bisect.bisect_right(frame_keys, frame + pad)
                for _, gx, gy, ground in rows[first:last]:
                    if abs(gx - x) <= _CELL and abs(gy - y) <= _CELL:
                        if ground:
                            ground_count += 1
                        else:
                            diffuse_count += 1
        counts.append((ground_count, diffuse_count))
    return counts


def rescore_candidate(candidate: dict, info, nearby_ground_count: int | None = None,
                      threshold: int = 50, nearby_diffuse_count: int | None = None,
                      concurrent_ground_count: int | None = None) -> dict:
    """Return a rescored copy; repeated calls never deduct the score again."""
    item = dict(candidate)
    original = _number(item.get("original_score", item.get("score", 0)))
    original = int(round(max(0.0, min(100.0, original))))
    item["original_score"] = original
    detection_reason = item.get("detection_reason")
    if detection_reason is None:
        reason = str(item.get("reason") or "")
        if item.get("decision") != "auto" and reason.startswith("已人工"):
            reason = str(item.get("review_reason") or "")
        detection_reason = reason
    item["detection_reason"] = detection_reason
    category = str(item.get("category") or "suspected")
    neighbors = (int(nearby_ground_count) if nearby_ground_count is not None else
                 int(_number(item.get("nearby_ground_count", 0))))
    item["nearby_ground_count"] = max(0, neighbors)
    diffuse_neighbors = (int(nearby_diffuse_count) if nearby_diffuse_count is not None else
                         int(_number(item.get("nearby_diffuse_count", 0))))
    item["nearby_diffuse_count"] = max(0, diffuse_neighbors)
    concurrent = (int(concurrent_ground_count) if concurrent_ground_count is not None else
                  int(_number(item.get("concurrent_ground_count", 0))))
    item["concurrent_ground_count"] = max(0, concurrent)
    broad_in_burst = concurrent >= 12 and _track_length(item, info) >= max(120, .10 * _number(_info_value(info, "width", 0)))

    if category == "ground":
        score, risk, explanation, eligible = min(original, 18), "ground", "地景或车灯轨迹", False
    elif category == "aircraft":
        score, risk, explanation, eligible = min(original, 12), "aircraft", "连续移动光点，疑似飞机", False
    elif category == "satellite":
        score, risk, explanation, eligible = min(original, 15), "satellite", "连续移动光点，疑似卫星", False
    elif category == "flash":
        score, risk, explanation, eligible = min(original, 15), "flash", "整帧或局部闪光", False
    elif (_diffuse(str(detection_reason)) and
          (neighbors >= 3 or diffuse_neighbors >= 2 or concurrent >= 8)):
        score, risk, explanation, eligible = min(original, 34), "diffuse_light", "高亮区域同时扩散，需人工复核", False
    elif broad_in_burst:
        score, risk, explanation, eligible = (min(original, 42), "coincident_lights",
                                              f"同一时段出现 {concurrent} 条地面光迹，宽线需复核", False)
    elif neighbors >= 8 or (neighbors >= 3 and neighbors + diffuse_neighbors >= 10):
        score, risk, explanation, eligible = (min(original, 42), "recurrent_light",
                                              f"同一区域附近重复出现 {neighbors} 条地面光迹、{diffuse_neighbors} 条扩散光迹", False)
    elif _diffuse(str(detection_reason)) and category in {"meteor", "suspected"}:
        score, risk, explanation, eligible = (min(original, 78) if category == "suspected" else original,
                                              "isolated_weak_line",
                                              "孤立线迹；旧扩散提示缺少相邻光源证据，保留复核", True)
    elif category == "suspected":
        score, risk, explanation, eligible = min(original, 78), "uncertain", "弱线迹，保留复核", True
    elif category == "meteor":
        score, risk, explanation, eligible = original, "none", "孤立快速线迹", True
    else:
        score, risk, explanation, eligible = min(original, 30), "other", "未归入流星轨迹", False

    item["score"] = score
    item["interference_risk"] = risk
    item["score_reason"] = explanation
    item["auto_eligible"] = eligible
    item["score_version"] = SCORE_VERSION
    original_priority = item.get("original_review_priority", item.get("review_priority"))
    item["original_review_priority"] = original_priority
    priority = _number(original_priority, -1)
    if priority >= 0:
        if not eligible and item.get("decision", "auto") == "auto":
            item["review_priority"] = min(priority, float(score + 5))
        else:
            item["review_priority"] = priority
    if item.get("decision", "auto") == "auto":
        item["accepted"] = bool(eligible and score >= threshold)
        # Ground review is a separate, source-pixel decision.  Merely adding
        # its reversible evidence must not silently select or deselect an old
        # project when it is reloaded or its score threshold changes.
        if item.get("ground_review_risk") in {"recurrent_ground_light", "diffuse_ground_light"}:
            item["accepted"] = bool(candidate.get("accepted"))
        # A user-explicit ground review removal survives threshold changes and
        # project reload until the matching undo action clears this marker.
        if item.get("ground_auto_removed_restore"):
            item["accepted"] = False
    return item


def rescore_candidates(candidates: list[dict], info, threshold: int = 50) -> list[dict]:
    """Rescore a whole scan with local light context; source list is untouched."""
    fps = max(1.0, _number(_info_value(info, "fps", 25), 25))
    counts = _interference_neighborhood(candidates, fps)
    by_second = Counter(int(item.get("frame", 0) / fps) for item in candidates
                        if item.get("category") == "ground")
    return [rescore_candidate(item, info, ground, threshold, diffuse,
                              max(by_second[second - 1], by_second[second], by_second[second + 1]))
            for item, (ground, diffuse) in zip(candidates, counts)
            for second in [int(item.get("frame", 0) / fps)]]


def candidate_meteor_ranges(candidates: list[dict], manual_ranges: list, info) -> list[tuple[int, int]]:
    """Return accepted source ranges plus confirmed same-trajectory bridges.

    A group bridge survives reload/threshold edits only while every original
    member remains automatically accepted.  Excluding any member removes the
    bridge, so a rejected fragment is never silently exported.
    """
    frame_count = int(_info_value(info, "frames", 0))
    fps = max(1.0, _number(_info_value(info, "fps", 25), 25))
    ranges = [(int(start), int(end)) for start, end in manual_ranges]
    ranges.extend((int(item["frame"]), min(frame_count, int(item.get("last_frame", item["frame"])) + 1))
                  for item in candidates if item.get("accepted"))
    groups: dict[str, list[dict]] = {}
    for item in candidates:
        group_id = item.get("trajectory_group_id")
        if group_id is not None:
            groups.setdefault(str(group_id), []).append(item)
    for members in groups.values():
        if len(members) < 2 or any(not item.get("accepted") or
                                   item.get("decision", "auto") != "auto"
                                   for item in members):
            continue
        members.sort(key=lambda item: (int(item["frame"]), int(item.get("last_frame", item["frame"]))))
        for left, right in zip(members, members[1:]):
            gap_start = int(left.get("last_frame", left["frame"])) + 1
            gap_end = int(right["frame"])
            if 0 < gap_end - gap_start <= round(.7 * fps):
                ranges.append((gap_start, gap_end))
    return ranges


def rebuild_intervals(old_intervals: list[dict], manual_ranges: list,
                      candidates: list[dict], info) -> list[dict]:
    """Use the same source ranges and partition rules as the interval editor."""
    frame_count = int(_info_value(info, "frames", 0))
    fps = max(1.0, _number(_info_value(info, "fps", 25), 25))
    ranges = candidate_meteor_ranges(candidates, manual_ranges, info)
    fresh = partition_intervals(ranges, frame_count, fps)
    old = normalize_meteor_speed([VideoInterval(**value) if isinstance(value, dict) else value
                                  for value in old_intervals])
    old_gaps = [value for value in old if value.kind == "nonmeteor"]
    for item in fresh:
        matching = [previous for previous in old if previous.kind == item.kind and
                    previous.start < item.end and previous.end > item.start]
        if matching:
            # The exact old segment wins after a manual boundary edit; for
            # splits/merges, the largest overlap preserves the local setting
            # instead of copying a neighboring meteor's speed.
            best = max(matching, key=lambda previous: (
                previous.start == item.start and previous.end == item.end,
                min(previous.end, item.end) - max(previous.start, item.start),
                -abs(previous.start - item.start)))
            item.peak = best.peak
        elif item.kind == "nonmeteor" and old_gaps:
            # An extension review can expose a former meteor frame as a gap.
            # Keep the user's nearest gap speed, as the interval editor does.
            nearest = min(old_gaps, key=lambda gap: min(abs(item.start - gap.end),
                                                         abs(item.end - gap.start)))
            item.peak = nearest.peak
    return [asdict(item) for item in fresh]


def rescore_project_data(project: dict) -> dict:
    """Return a new project, preserving manual decisions, ranges and settings."""
    result = copy.deepcopy(project)
    result.setdefault("transition_seconds", "1")
    info = result.get("info") or {}
    candidates = result.get("candidates") or []
    if not candidates or not info:
        return result
    threshold = int(_number(result.get("sensitivity", 50), 50))
    result["candidates"] = rescore_candidates(candidates, info, threshold)
    result["intervals"] = rebuild_intervals(result.get("intervals", []),
                                             result.get("manual_ranges", []),
                                             result["candidates"], info)
    result["candidate_score_version"] = SCORE_VERSION
    return result
