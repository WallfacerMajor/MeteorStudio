"""Review order and edit/export timing for camera footage."""
from __future__ import annotations

from bisect import bisect_left

from video_candidate_scoring import candidate_meteor_ranges
from video_candidate_sort import (SORT_OPTIONS, candidate_group_sort_metric,
                                  restore_sort_preference, sort_metric_key)
from video_ground_review import is_ground_review_risk
from video_intervals import (DEFAULT_METEOR_BUFFER_SECONDS, TRANSITION_CURVES, VideoInterval, add_meteor_buffers,
                             group_visible_candidates, interval_speed_curve,
                             interval_transition, normalize_speed_curve, partition_intervals)
from video_live_same_screen import candidate_is_retained, manual_candidate_spans
from video_workflow import finite_metric


FILTERS = {0: "全部", 1: "待复核", 2: "入选", 3: "干扰/排除", 4: "重点"}
SORTS = dict(SORT_OPTIONS)


def strongest_live_background(project, tracks, selected_indices=()):
    """Choose from measured, usable meteors, with a stable tie-break in source order."""
    if not project:
        return None
    rows = project.get("candidates") or []
    info = project.get("info") or {}
    usable = [item for item in tracks if item.get("overlay_eligible") and item["members"]]
    selected = set(selected_indices)
    target = [item for item in usable if item["index"] in selected] or usable

    def rank(track):
        measured = candidate_group_sort_metric((rows[index] for index in track["members"]), "visual", info)
        return (*sort_metric_key(measured, descending=True), track["start"], track["index"])

    chosen = min(target, key=rank, default=None)
    return chosen["index"] if chosen is not None else None


def source_ranges(state, info):
    project = state["scan"]
    return candidate_meteor_ranges(project.get("candidates", []), project.get("manual_ranges", []), info)


def base_intervals(state, info):
    intervals = partition_intervals(source_ranges(state, info), info.frames, info.fps,
                                   meteor_peak=state["meteor_speed"] / 100,
                                   nonmeteor_peak=state["background_speed"])
    return _apply_speeds(intervals, state["interval_speeds"])


def _apply_speeds(intervals, overrides):
    for kind in ("meteor", "buffer", "nonmeteor"):
        rows = sorted((row for row in overrides if row["kind"] == kind), key=lambda row: row["start"])
        cursor = 0
        for item in (interval for interval in intervals if interval.kind == kind):
            while cursor < len(rows) and rows[cursor]["end"] <= item.start:
                cursor += 1
            best = 0
            for position in range(cursor, len(rows)):
                row = rows[position]
                if row["start"] >= item.end:
                    break
                overlap = min(row["end"], item.end) - max(row["start"], item.start)
                if overlap > best:
                    best = overlap
                    item.peak = row["peak"]
    return intervals


def intervals_for_export(state, info):
    short_gap = state["merge_gap"] if state["merge_nearby"] else 0.
    seconds = state.get("buffer_seconds", DEFAULT_METEOR_BUFFER_SECONDS)
    return buffered_intervals(base_intervals(state, info), info, seconds,
                              short_gap, state.get("buffer_overrides", []), state["interval_speeds"],
                              state.get("retime_profiles", []), nonmeteor_curve=state.get("nonmeteor_curve"))


def buffered_intervals(intervals, info, seconds, short_gap, bounds, speeds, profiles=(), *, nonmeteor_curve=None):
    limits, scoped = _buffer_limits(bounds, info.fps)
    source = add_meteor_buffers(intervals, info.frames, info.fps, seconds, short_gap, limits,
                                include_anchors=True, selected_overrides=scoped)
    _apply_speeds(source, speeds)
    values = {_stored_identity(row): row for row in profiles}
    shared = normalize_speed_curve(nonmeteor_curve) if nonmeteor_curve is not None else None
    for item in source:
        profile = values.get(interval_identity(item))
        if profile:
            item.peak = profile.get("peak", item.peak)
            item.transition_seconds = profile.get("transition_seconds")
            item.transition_curve = profile.get("transition_curve")
        if item.kind != "nonmeteor":
            continue
        local = profile.get("curve") if profile else None
        legacy = profile and any(key in profile for key in ("peak", "transition_seconds", "transition_curve"))
        points = None if legacy else shared
        if local is not None:
            points = normalize_speed_curve(local)
        if points is not None:
            item.inherited_peak = item.peak
            item.speed_curve = points
            item.peak = max(speed for _, speed in points)
    return source


def interval_identity(item):
    """Keep selection/settings anchored to source structure, not display rounding."""
    start, end = getattr(item, "anchor", None) or (item.start, item.end)
    return item.kind, start, end, getattr(item, "buffer_side", None)


def _stored_identity(row):
    return row["kind"], row["start"], row["end"], row.get("side")


def shared_nonmeteor_curve_updates(state, points):
    """Replace the inherited curve and remove only per-gap timing overrides."""
    curve = normalize_speed_curve(points) if points is not None else None
    current = state.get("nonmeteor_curve")
    updates = {}
    if (normalize_speed_curve(current) if current is not None else None) != curve:
        updates["nonmeteor_curve"] = curve
    for key in ("retime_profiles", "interval_speeds"):
        overrides = state.get(key, ())
        kept = [row for row in overrides if row["kind"] != "nonmeteor"]
        if len(kept) != len(overrides):
            updates[key] = kept
    return updates


def shared_nonmeteor_curve_counts(state, info, points):
    """Count affected source gaps without rendering or rebuilding per gap."""
    curve = normalize_speed_curve(points) if points is not None else None
    gaps = [item for item in intervals_for_export(state, info) if item.kind == "nonmeteor"]
    profiles = {_stored_identity(row) for row in state.get("retime_profiles", ()) if row["kind"] == "nonmeteor"}
    legacy = sorted((row["start"], row["end"]) for row in state.get("interval_speeds", ())
                    if row["kind"] == "nonmeteor")
    starts, covered_ends = [], []
    for start, end in legacy:
        starts.append(start)
        covered_ends.append(max(end, covered_ends[-1]) if covered_ends else end)
    changed = overridden = 0
    for item in gaps:
        identity = interval_identity(item)
        _, start, end, _ = identity
        previous = bisect_left(starts, end) - 1
        custom = identity in profiles or (previous >= 0 and covered_ends[previous] > start)
        overridden += int(custom)
        changed += int(custom or item.speed_curve != curve)
    return len(gaps), changed, overridden


def default_shared_nonmeteor_curve(state, info, gaps, *, legacy=None):
    """Project the legacy ramp onto a typical gap as a relative editing template."""
    lengths = sorted(item.end - item.start for item in gaps)
    legacy = legacy or {}
    item = VideoInterval(0, lengths[len(lengths) // 2], "nonmeteor", legacy.get("peak", state["background_speed"]))
    seconds = legacy.get("transition_seconds", state["transition"] / 10)
    curve = legacy.get("transition_curve", state.get("transition_curve", "smooth"))
    return interval_speed_curve(item, info.fps, seconds, curve)


def _explicit_buffer_seconds(row):
    value = row.get("seconds")
    return value if type(value) in (int, float) and 0 <= value <= 60 else None


def _buffer_limits(bounds, fps):
    limits, scoped = {}, {}
    for row in bounds:
        target = scoped if row.get("selected") else limits
        seconds = _explicit_buffer_seconds(row)
        frames = round(seconds * fps) if seconds is not None else int(row["frames"])
        target[(row["side"], row["edge"])] = max(0, frames)
    return limits, scoped


def _buffer_requests(state, fps):
    result = {}
    for row in state.get("buffer_overrides", []):
        seconds = _explicit_buffer_seconds(row)
        result[(row["side"], row["edge"])] = row["frames"] / fps if seconds is None else seconds
    return result


def interval_parameters(state, info, item, *, timeline=None, buffer_requests=None):
    """Return only the portable controls applicable to this interval type."""
    result = {"peak": item.peak}
    if item.kind == "nonmeteor":
        seconds, curve = interval_transition(item, state["transition"] / 10, state.get("transition_curve", "smooth"))
        inherited = state.get("nonmeteor_curve")
        result.update(transition_seconds=seconds, transition_curve=curve,
                      curve=interval_speed_curve(item, info.fps, seconds, curve),
                      default_curve=normalize_speed_curve(inherited) if inherited is not None else
                      interval_speed_curve(item, info.fps, seconds, curve, inherited=True))
    else:
        requests = _buffer_requests(state, info.fps) if buffer_requests is None else buffer_requests
        default = state.get("buffer_seconds", DEFAULT_METEOR_BUFFER_SECONDS)
        if item.kind == "buffer":
            _, start, end, side = interval_identity(item)
            result["buffer_seconds"] = (requests.get((side, start if side == "after" else end), default)
                                        if side else (item.end - item.start) / info.fps)
        else:
            result["buffer_before"] = requests.get(("before", item.start), default)
            result["buffer_after"] = requests.get(("after", item.end), default)
    return result


def selection_parameters(state, info, items, *, timeline=None):
    """Return requested controls and count the ones limited by source space."""
    if not items:
        return [], {}
    requests = _buffer_requests(state, info.fps)
    values = [interval_parameters(state, info, item, buffer_requests=requests) for item in items]
    if items[0].kind == "nonmeteor":
        return values, {}
    timeline = intervals_for_export(state, info) if timeline is None else timeline
    actual = {}
    for item in timeline:
        if item.kind == "buffer":
            _, start, end, side = interval_identity(item)
            actual[(side, start if side == "after" else end)] = item.end - item.start
    limited = {}
    for item, parameters in zip(items, values):
        if item.kind == "buffer":
            _, start, end, side = interval_identity(item)
            fields = (("buffer_seconds", side, start if side == "after" else end),)
        else:
            fields = (("buffer_before", "before", item.start), ("buffer_after", "after", item.end))
        for key, side, edge in fields:
            if actual.get((side, edge), 0) < round(parameters[key] * info.fps):
                limited[key] = limited.get(key, 0) + 1
    return values, limited


_INTERVAL_FIELDS = {
    "meteor": {"peak", "buffer_before", "buffer_after"},
    "buffer": {"peak", "buffer_seconds"},
    "nonmeteor": {"peak", "transition_seconds", "transition_curve", "curve"},
}


def _validate_interval_changes(kind, changes):
    if not _INTERVAL_FIELDS[kind].issuperset(changes):
        raise ValueError("所选区间不支持这个变速参数")
    if "transition_curve" in changes and changes["transition_curve"] not in TRANSITION_CURVES:
        raise ValueError("非流星段的速度曲线无效")
    bounds = (1., 64.) if kind == "nonmeteor" else (.25, 1.)
    for key, value in changes.items():
        if key == "curve":
            if value is not None:
                changes[key] = normalize_speed_curve(value)
        elif key != "transition_curve":
            low, high = bounds if key == "peak" else (0., 60.)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"区间设置需要在 {low:g}–{high:g} 之间")


def _update_buffer_requests(state, requested, fps):
    settings = {(row["side"], row["edge"]): row for row in state.get("buffer_overrides", [])}
    for (side, edge), seconds in requested.items():
        settings[(side, edge)] = {"side": side, "edge": edge, "frames": round(seconds * fps),
                                  "selected": True, "seconds": float(seconds)}
    return list(settings.values())


def set_interval_parameters(state, info, items, **changes):
    """Apply the requested controls to explicit, current source intervals only."""
    chosen = tuple(items)
    if not chosen or not changes:
        return False
    kind = chosen[0].kind
    if any(item.kind != kind for item in chosen[1:]):
        raise ValueError("请选中同一类型的区间")
    _validate_interval_changes(kind, changes)
    timeline = intervals_for_export(state, info)
    current = {interval_identity(item): item for item in timeline}
    identities = tuple(dict.fromkeys(interval_identity(item) for item in chosen))
    if not all(identity in current for identity in identities):
        raise ValueError("所选区间已变化，请重新选中后修改")
    profiles = {_stored_identity(row): dict(row) for row in state.get("retime_profiles", [])}
    requested = {}
    buffer_requests = _buffer_requests(state, info.fps)
    for identity in identities:
        item = current[identity]
        if kind == "nonmeteor" and state.get("nonmeteor_curve") is not None and changes == {"curve": None}:
            profiles.pop(identity, None)
            continue
        before = interval_parameters(state, info, item, buffer_requests=buffer_requests)
        edits = {key: value for key, value in changes.items() if before.get(key) != value}
        if (kind == "nonmeteor" and state.get("nonmeteor_curve") is not None and
                changes.get("curve", False) is None and len(changes) > 1):
            edits.update(changes)
        if edits.get("curve", False) is None and getattr(item, "speed_curve", None) is None:
            edits.pop("curve")
        if not edits:
            continue
        _, start, end, side = identity
        fields = {key: value for key, value in edits.items() if not key.startswith("buffer_")}
        if fields:
            profile = profiles.setdefault(identity, {"kind": kind, "start": start, "end": end})
            if side is not None:
                profile["side"] = side
            profile.update(fields)
            if "curve" in profile and profile["curve"] is None:
                profile.pop("curve")
                if not _INTERVAL_FIELDS[kind].intersection(profile):
                    profiles.pop(identity)
        if "buffer_before" in edits:
            requested[("before", item.start)] = edits["buffer_before"]
        if "buffer_after" in edits:
            requested[("after", item.end)] = edits["buffer_after"]
        if "buffer_seconds" in edits:
            requested[(side, start if side == "after" else end)] = edits["buffer_seconds"]
    next_profiles = list(profiles.values())
    next_bounds = _update_buffer_requests(state, requested, info.fps)
    if next_profiles == state.get("retime_profiles", []) and next_bounds == state.get("buffer_overrides", []):
        return False
    state["retime_profiles"] = next_profiles
    state["buffer_overrides"] = next_bounds
    return True


def set_buffer_boundary(state, intervals, index, start, end):
    """Resize a protection span at its gap-facing edge and keep both sides joined."""
    item = intervals[index]
    previous = {(row["side"], row["edge"]): row for row in state.get("buffer_overrides", [])}
    limits = dict(previous)
    boundaries = [(index - 1, start)] if start != item.start and index else []
    if end != item.end and index + 1 < len(intervals):
        boundaries.append((index, end))
    for left_index, frame in boundaries:
        left, right = intervals[left_index:left_index + 2]
        if "meteor" in (left.kind, right.kind):
            continue
        frame = max(left.start + 1, min(right.end - 1, int(frame)))
        if left.kind == "buffer":
            limits[("after", left.start)] = {"side": "after", "edge": left.start, "frames": frame - left.start,
                                            "selected": True}
        if right.kind == "buffer":
            limits[("before", right.end)] = {"side": "before", "edge": right.end, "frames": right.end - frame,
                                             "selected": True}
    if limits == previous:
        return False
    state["buffer_overrides"] = list(limits.values())
    return True


def timeline_activity(state):
    """Return measured source-frame contrast peaks for the visual activity lane."""
    values = {}
    for row in state["scan"].get("candidates", []):
        track = row.get("track_lifecycle") or {}
        measured = track.get("brightness_observations") or [
            (track.get("peak_brightness_frame", row.get("thumbnail_frame", row.get("frame"))),
             row.get("detected_brightness"))]
        for frame, value in measured:
            strength = finite_metric(value)
            if isinstance(frame, int) and frame >= 0 and strength:
                values[frame] = max(values.get(frame, 0.), strength)
    return tuple(sorted(values.items()))


def review_groups(state, fps, scope):
    scan = state.get("scan") or {}
    rows = scan.get("candidates") or []
    spans = manual_candidate_spans(scan.get("manual_ranges"))
    visible = []
    legacy_excluded = []
    for index, row in enumerate(rows):
        accepted = candidate_is_retained(row, spans)
        excluded = row.get("decision") == "exclude"
        retained_for_review = excluded and row.get("review_excluded_scope") == scope
        is_light = (is_ground_review_risk(row) or row.get("interference_risk") in
                    ("diffuse_light", "recurrent_light", "coincident_lights"))
        review = (not accepted and not excluded and (row.get("decision") == "edited" or
                  not is_light and row.get("category", "suspected") in ("meteor", "suspected")))
        focus = accepted or review or excluded and (not is_light or row.get("focus_after_exclude"))
        if retained_for_review or scope == 0 or (scope == 1 and review) or (scope == 2 and accepted) or (
                scope == 3 and not (accepted or review)) or (scope == 4 and focus):
            visible.append(index)
        elif (scope == 2 and excluded and "review_excluded_scope" not in row and
              ((row.get("excluded_restore") or {}).get("accepted") or
               (row.get("group_excluded_restore") or {}).get("accepted"))):
            legacy_excluded.append(index)
    primary = set(visible)
    if primary and legacy_excluded:
        ends = []
        starts = []
        for start, end in sorted((int(rows[index]["frame"]),
                                  int(rows[index].get("last_frame", rows[index]["frame"])) + 1)
                                 for index in primary):
            starts.append(start)
            ends.append(max(end, ends[-1] if ends else end))
        for index in legacy_excluded:
            row = rows[index]
            before_end = bisect_left(starts, int(row.get("last_frame", row["frame"])) + 1) - 1
            if before_end >= 0 and ends[before_end] > int(row["frame"]):
                visible.append(index)
    info = {**(scan.get("info") or {}), "fps": fps}
    groups = group_visible_candidates(rows, visible, fps, state["merge_nearby"], state["merge_gap"],
                                      width=int(info.get("width") or 960), height=int(info.get("height") or 540))
    if legacy_excluded:
        groups = [group for group in groups if primary.intersection(group["members"])]
    sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                               state.get("candidate_descending"))
    if sort == "public_model" and not any(row.get("public_track_review") for row in rows):
        sort, descending = "score", True
    for group in groups:
        members = group["members"]
        group["accepted"] = sum(candidate_is_retained(rows[index], spans) for index in members)
        group["excluded"] = sum(rows[index].get("decision") == "exclude" for index in members)
        group["metric"] = candidate_group_sort_metric((rows[index] for index in members), sort, info)
        group["sort_key"] = (*sort_metric_key(group["metric"], descending),
                             group["start"], group["representative_index"])
    return sorted(groups, key=lambda group: group["sort_key"])


def set_interval_speed(state, interval, peak):
    state["interval_speeds"] = [row for row in state["interval_speeds"]
                                if row["kind"] != interval.kind or
                                row["end"] <= interval.start or row["start"] >= interval.end]
    state["interval_speeds"].append({"start": interval.start, "end": interval.end,
                                     "kind": interval.kind, "peak": peak})
