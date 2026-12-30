"""Meteor confidence, visual impact and review order for detected video tracks."""

from __future__ import annotations

import bisect
import copy
import math
from collections import Counter, defaultdict
from dataclasses import asdict

from video_intervals import VideoInterval, normalize_meteor_speed, partition_intervals


SCORE_VERSION = "track-motion-v1"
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


def _verified_source_motion(candidate: dict) -> bool:
    """Verified motion can outweigh neighboring lights with no linked trajectory."""
    evidence = candidate.get("source_motion_evidence")
    return (isinstance(evidence, dict) and evidence.get("verified") is True and
            _number(evidence.get("direction"), -1) >= .85 and
            _number(evidence.get("flight_frames"), -1) >= 4 and
            _number(evidence.get("displacement_px", evidence.get("travel_px")), -1) >= 8)


def _unit(value) -> float:
    return max(0., min(1., _number(value)))


def _independent_track_motion(item: dict) -> bool:
    if item.get("category") not in {"meteor", "suspected"} or not _verified_source_motion(item):
        return False
    track = item.get("track_lifecycle")
    return (isinstance(track, dict) and _number(track.get("coverage")) >= .60 and
            _number(track.get("support_frames")) >= 4 and
            _number(track.get("direction")) >= .85)


def _motion_confidence(item: dict, info, verified: bool) -> int | None:
    """Rate flying motion independently of signal strength and display area."""
    track = item.get("track_lifecycle")
    shape = item.get("track_shape_evidence")
    if not isinstance(track, dict) and not isinstance(shape, dict):
        return None
    track = track if isinstance(track, dict) else {}
    shape = shape if isinstance(shape, dict) else {}
    ridge = _unit((_number(shape.get("ridge_ratio"), 1.6)-1.25)/1.8)
    synchronous = _unit((_number(shape.get("axis_synchronous_cover"))-.7)/.3)
    if not verified:
        direction = _unit((_number(shape.get("axis_direction"))-.55)/.45)
        support = _unit(shape.get("axis_support"))
        return round(24 + 35*direction*support + 11*ridge - 12*synchronous)

    motion = item["source_motion_evidence"]
    direction = _unit((_number(track.get("direction", motion.get("direction")))-.80)/.20)
    count = _number(track.get("support_frames", motion.get("flight_frames")), 4.)
    first, last = track.get("flight_start_frame"), track.get("flight_end_frame")
    span = max(count, _number(last)-_number(first)+1) if first is not None and last is not None else count
    coverage = _unit(track.get("coverage", count/max(span, 1.)))
    width = _number(_info_value(info, "width", 960), 960)
    analysis_width = max(1., _number(track.get("analysis_width", motion.get("analysis_width")), min(960., width)))
    travel = _number(track.get("displacement_px", motion.get("displacement_px", motion.get("travel_px"))))
    speed = travel/analysis_width * _number(_info_value(info, "fps", 25), 25)/max(span-1, 1.)
    speed_support = _unit((speed-.006)/.048)
    stability = _unit(track.get("speed_stability", .65))
    error = _number(track.get("fit_error_px", motion.get("fit_error_px")), 1.5)
    fit = 1.-_unit(error/max(3., .10*travel))
    form = _unit(track.get("shape_coherence", ridge))
    duration_support = _unit((count-3.)/5.)
    return round(46 + 13*direction + 9*coverage + 6*duration_support +
                 9*speed_support + 5*stability + 7*fit + 5*form)


def _synchronous_light(item: dict, info) -> bool:
    shape = item.get("track_shape_evidence")
    if not isinstance(shape, dict):
        return False
    duration = _number(item.get("last_frame")) - _number(item.get("frame")) + 1
    fps = _number(_info_value(info, "fps", 25), 25)
    return (duration >= max(4, round(fps*.13)) and
            _number(shape.get("axis_synchronous_cover")) >= .80)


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
                      concurrent_ground_count: int | None = None, *, personal_model=None,
                      radiant_bonus: float = 0.) -> dict:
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
    source_motion = _independent_track_motion(item)
    isolated_motion = (category in {"meteor", "suspected"} and
                       not _diffuse(str(detection_reason)) and _verified_source_motion(item))
    confidence = _motion_confidence(item, info, source_motion)
    base = original if confidence is None else confidence

    if item.get("source_bridge_duplicate_of") is not None or item.get("duplicate_track_of") is not None:
        score, risk, explanation, eligible = (min(base, 34), "duplicate_fragment",
                                              "已并入逐帧确认的同一颗流星；可单独复核", False)
    elif category == "ground":
        score, risk, explanation, eligible = min(base, 18), "ground", "地景或车灯轨迹", False
    elif category == "aircraft":
        score, risk, explanation, eligible = min(base, 12), "aircraft", "连续移动光点，疑似飞机", False
    elif category == "satellite":
        score, risk, explanation, eligible = min(base, 15), "satellite", "连续移动光点，疑似卫星", False
    elif category == "flash":
        score, risk, explanation, eligible = min(base, 15), "flash", "整帧或局部闪光", False
    elif (_diffuse(str(detection_reason)) and not source_motion and
          (neighbors >= 3 or diffuse_neighbors >= 2 or concurrent >= 8)):
        score, risk, explanation, eligible = min(base, 34), "diffuse_light", "高亮区域同时扩散，需人工复核", False
    elif not (source_motion or isolated_motion) and _synchronous_light(item, info):
        score, risk, explanation, eligible = (min(base, 44), "diffuse_light",
                                              "线迹多处同时增亮，建议核对固定灯光", False)
    elif broad_in_burst and not (isolated_motion or source_motion):
        score, risk, explanation, eligible = (min(base, 42), "coincident_lights",
                                              f"同一时段出现 {concurrent} 条地面光迹，宽线需复核", False)
    elif not source_motion and (neighbors >= 8 or (neighbors >= 3 and neighbors + diffuse_neighbors >= 10)):
        score, risk, explanation, eligible = (min(base, 42), "recurrent_light",
                                              f"同一区域附近重复出现 {neighbors} 条地面光迹、{diffuse_neighbors} 条扩散光迹", False)
    elif source_motion and confidence is not None:
        score, risk, explanation, eligible = (confidence, "none",
                                              "逐帧跟住了沿轨迹推进的亮头", True)
    elif _diffuse(str(detection_reason)) and category in {"meteor", "suspected"}:
        limit = 55 if confidence is not None else 78 if category == "suspected" else 100
        score, risk, explanation, eligible = (min(base, limit), "isolated_weak_line",
                                              "孤立线迹，建议结合原片复核", True)
    elif category == "suspected":
        score, risk, explanation, eligible = (min(original, 78) if confidence is None else confidence,
                                              "uncertain", "线迹缺少完整运动证据，保留复核", True)
    elif category == "meteor":
        if confidence is None:
            score, risk, explanation, eligible = original, "none", "孤立快速线迹", True
        else:
            score, risk, explanation, eligible = confidence, "uncertain", "线迹缺少完整运动证据，保留复核", True
    else:
        score, risk, explanation, eligible = min(base, 30), "other", "未归入流星轨迹", False

    if eligible:
        from meteor_track_physics import physical_penalty
        from video_track_learning import personal_probability

        physical = (item.get("track_evidence") or [{}])[0]
        earth = item.get("ground_review_evidence") or {}
        physical = {**earth, **physical}
        loss = physical_penalty(physical, mode="live")
        probability = personal_probability(personal_model, physical)
        if probability is not None:
            item["personal_track_probability"] = round(probability, 3)
            score = min(100, max(0, round(score + 16. * (probability - .5))))
        # A narrow, independently advancing head can cross a foreground edge
        # in projection. The physical veto requires conflicting shape/motion.
        if loss >= .45 and not source_motion:
            score = min(score, round(score * (1. - .65 * loss)))
            risk, explanation = "optical_interference", "轨迹形状、侧翼或颜色与邻近灯光相符"
            eligible = loss < .88
        elif radiant_bonus and loss < .25:
            score = min(100, round(score + 35. * radiant_bonus))
            item["radiant_review_bonus"] = round(radiant_bonus, 3)
    item["score"] = score
    item["interference_risk"] = risk
    item["score_reason"] = explanation
    item["auto_eligible"] = eligible
    item["score_version"] = SCORE_VERSION
    item["meteor_confidence"] = score if confidence is not None else None
    original_priority = item.get("original_review_priority", item.get("review_priority"))
    item["original_review_priority"] = original_priority
    priority = _number(original_priority, -1)
    if confidence is not None:
        impact = _number(item.get("visual_impact"))
        item["review_priority"] = round(.80*score + .20*impact, 2) if eligible else min(score + 5., 39.)
        item["review_reason"] = explanation
    elif priority >= 0:
        if not eligible and item.get("decision", "auto") == "auto":
            item["review_priority"] = min(priority, float(score + 5))
        else:
            item["review_priority"] = priority
    if item.get("decision", "auto") == "auto":
        item["accepted"] = bool(eligible and score >= threshold)
        # Ground review is a separate, source-pixel decision.  Merely adding
        # its reversible evidence must not silently select or deselect an old
        # project when it is reloaded or its score threshold changes.
        if (eligible and not source_motion and
                item.get("ground_review_risk") in {"recurrent_ground_light", "diffuse_ground_light"}):
            item["accepted"] = bool(candidate.get("accepted"))
        # A user-explicit ground review removal survives threshold changes and
        # project reload until the matching undo action clears this marker.
        if item.get("ground_auto_removed_restore") or item.get("ground_mask_excluded"):
            item["accepted"] = False
    return item


def rescore_candidates(candidates: list[dict], info, threshold: int = 50) -> list[dict]:
    """Rescore a whole scan with local light context; source list is untouched."""
    fps = max(1.0, _number(_info_value(info, "fps", 25), 25))
    from video_track_learning import load_model

    model = load_model("live")
    bonuses = _radiant_review_bonuses(candidates, info, fps)
    counts = _interference_neighborhood(candidates, fps)
    by_second = Counter(int(item.get("frame", 0) / fps) for item in candidates
                        if item.get("category") == "ground")
    rows = []
    for index, (item, (ground, diffuse)) in enumerate(zip(candidates, counts)):
        row = dict(item)
        row.pop("duplicate_track_of", None)
        row.pop("radiant_review_bonus", None)
        row.pop("personal_track_probability", None)
        second = int(row.get("frame", 0) / fps)
        concurrent = max(by_second[second - 1], by_second[second], by_second[second + 1])
        rows.append(rescore_candidate(row, info, ground, threshold, diffuse, concurrent,
                                      personal_model=model, radiant_bonus=bonuses.get(index, 0.)))
    _mark_overlapping_duplicates(rows, info, threshold)
    return rows


def _radiant_review_bonuses(candidates, info, fps):
    from meteor_track_physics import apparent_track, radiant_bonuses

    width = float(_info_value(info, "width", 0))
    height = float(_info_value(info, "height", 0))
    if min(width, height) <= 0:
        return {}
    tracks = []
    for index, item in enumerate(candidates):
        if item.get("category") not in {"meteor", "suspected"} or not item.get("lines"):
            continue
        duration = int(item.get("last_frame", item["frame"])) - int(item["frame"])
        if duration < 3:
            continue
        verified = _independent_track_motion(item)
        track = item.get("track_lifecycle") or {}
        seed = (verified and _number(track.get("coverage")) >= .85 and
                _number(track.get("direction")) >= .95 and _number(track.get("speed_stability")) >= .70)
        if not verified:
            shape = item.get("track_shape_evidence") or {}
            if _number(shape.get("axis_direction")) < .85 or _number(shape.get("axis_support")) < .5:
                continue
        if optical := apparent_track(item["lines"][0], width, height, duration / fps):
            tracks.append({"id": index, **optical, "seed": seed, "directed": verified})
    return radiant_bonuses(tracks)


def _mark_overlapping_duplicates(rows: list[dict], info, threshold: int) -> None:
    """Keep the best motion record when another view covers the same event."""
    from video_metrics import overlapping_trajectory

    width = _number(_info_value(info, "width", 0))
    height = _number(_info_value(info, "height", 0))
    if min(width, height) <= 1:
        return
    def rank(value):
        return (value.get("decision", "auto") != "auto", _independent_track_motion(value),
                value["score"], int(value.get("last_frame", value["frame"]))-int(value["frame"]))

    def mark(duplicate, winner):
        rows[duplicate] = rescore_candidate({**rows[duplicate],
                                             "duplicate_track_of": rows[winner]["frame"]},
                                            info, threshold=threshold)

    active = []
    order = sorted((index for index, row in enumerate(rows)
                    if row.get("accepted") and row.get("category") in {"meteor", "suspected"}),
                   key=lambda index: int(rows[index]["frame"]))
    for index in order:
        row = rows[index]
        first = int(row["frame"])
        active = [other for other in active if int(rows[other].get("last_frame", rows[other]["frame"])) >= first]
        matching = []
        for other in active:
            peer = rows[other]
            if (not (_independent_track_motion(row) or _independent_track_motion(peer)) or
                    row.get("decision", "auto") != "auto" and peer.get("decision", "auto") != "auto" or
                    not overlapping_trajectory(row, peer, width, height)):
                continue
            matching.append(other)
        winner = max((*matching, index), key=lambda candidate: rank(rows[candidate]))
        if winner != index:
            mark(index, winner)
            continue
        for other in matching:
            mark(other, index)
            active.remove(other)
        active.append(index)


def candidate_meteor_ranges(candidates: list[dict], manual_ranges: list, info, *,
                            saved_group_ids: bool = False) -> list[tuple[int, int]]:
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
    from video_metrics import resolved_trajectory_ids

    width = int(_number(_info_value(info, "width", 960), 960))
    height = int(_number(_info_value(info, "height", 540), 540))
    ids = ({index: (str(item["trajectory_group_id"]), 0) for index, item in enumerate(candidates)
            if item.get("trajectory_group_id")} if saved_group_ids else
           resolved_trajectory_ids(candidates, width, height))
    groups: dict[tuple[str, int], list[dict]] = {}
    for index, group_id in ids.items():
        groups.setdefault(group_id, []).append(candidates[index])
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
