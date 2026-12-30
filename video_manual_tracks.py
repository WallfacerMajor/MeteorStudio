"""Create or locate a hand-marked meteor in a reviewed source interval."""
from __future__ import annotations

import math


def _same_position(first, second):
    if len(first) != 4:
        return False
    reversed_second = (*second[2:], *second[:2])
    return any(all(abs(a - b) <= 1e-6 for a, b in zip(first, points))
               for points in (second, reversed_second))


def set_manual_track(project, start, end, line, *, frame_count, candidate_index=None, replace_range=False):
    """Return the updated project and row index. Source frames are half-open."""
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= frame_count:
        raise ValueError("流星起止时间须在原片范围内")
    try:
        points = tuple(float(value) for value in line)
    except (TypeError, ValueError) as error:
        raise ValueError("请在原片画面中拖出流星的起点和终点") from error
    if (len(points) != 4 or any(not math.isfinite(value) or not 0 <= value <= 1 for value in points) or
            math.hypot(points[2] - points[0], points[3] - points[1]) < .001):
        raise ValueError("请在原片画面中拖出流星的起点和终点")
    rows = project.get("candidates") or []
    if candidate_index is not None and (
            type(candidate_index) is not int or not 0 <= candidate_index < len(rows)):
        raise ValueError("要标记的候选已变化，请重新选择")

    ranges = project.get("manual_ranges") or []
    if replace_range and (candidate_index is not None or not any(tuple(span) == (start, end) for span in ranges)):
        raise ValueError("要补标的手动区间已变化，请重新选择")
    for index, row in enumerate(rows):
        if row.get("frame") != start or row.get("last_frame", start) != end - 1:
            continue
        lines = row.get("lines") or ()
        if len(lines) != 1 or not _same_position(lines[0], points):
            continue
        if index == candidate_index and row.get("manual_track"):
            return project, index
        if index != candidate_index and row.get("decision") != "exclude":
            if candidate_index is None and not replace_range:
                return project, index
            raise ValueError("该时间段已经有相同位置的流星")

    row = dict(rows[candidate_index]) if candidate_index is not None else {}
    excluded = row.get("decision") == "exclude"
    for key in ("trajectory_group_id", "source_bridge_duplicate_of", "duplicate_track_of", "track_lifecycle",
                "source_motion_evidence", "track_evidence", "track_shape_evidence", "timing_refinement",
                "ground_review_risk", "ground_review_evidence", "ground_mask_excluded", "ground_auto_removed_restore"):
        row.pop(key, None)
    thumbnail = row.get("thumbnail_frame")
    row.update(frame=start, last_frame=end - 1, lines=[list(points)], manual_track=True, category="meteor",
               thumbnail_frame=min(end - 1, max(start, int(thumbnail))) if thumbnail is not None else start,
               score=row.get("score", 100), reason="手动标记流星位置")
    if not excluded:
        row.update(accepted=True, decision="meteor")
    else:
        row["accepted"] = False
    candidates = list(rows)
    index = len(candidates) if candidate_index is None else candidate_index
    if candidate_index is None:
        candidates.append(row)
    else:
        candidates[index] = row
    result = {**project, "candidates": candidates}
    if replace_range:
        result["manual_ranges"] = [span for span in ranges if tuple(span) != (start, end)]
    info = project.get("info") or {}
    if info.get("frames") == frame_count and "intervals" in project:
        from video_candidate_scoring import rebuild_intervals

        result["intervals"] = rebuild_intervals(project["intervals"], result.get("manual_ranges", []), candidates, info)
    return result, index
