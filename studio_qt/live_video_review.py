"""Review order and edit/export timing for camera footage."""
from __future__ import annotations

from dataclasses import asdict

from video_candidate_scoring import candidate_meteor_ranges
from video_candidate_sort import (SORT_OPTIONS, candidate_group_sort_metric,
                                  restore_sort_preference, sort_metric_key)
from video_ground_review import is_ground_review_risk
from video_intervals import (group_visible_candidates, merge_nearby_interval_gaps,
                             partition_intervals)
from video_live_same_screen import candidate_is_retained, manual_candidate_spans


FILTERS = {0: "全部", 1: "待复核", 2: "入选", 3: "干扰/排除", 4: "重点"}
SORTS = dict(SORT_OPTIONS)


def source_ranges(state, info):
    project = state["scan"]
    return candidate_meteor_ranges(project.get("candidates", []), project.get("manual_ranges", []), info)


def base_intervals(state, info):
    intervals = partition_intervals(source_ranges(state, info), info.frames, info.fps,
                                   meteor_peak=state["meteor_speed"] / 100,
                                   nonmeteor_peak=state["background_speed"])
    for interval in intervals:
        overrides = (row for row in state["interval_speeds"] if row["kind"] == interval.kind)
        nearest = max(overrides, key=lambda row: min(row["end"], interval.end) -
                                                   max(row["start"], interval.start), default=None)
        if nearest and nearest["start"] < interval.end and interval.start < nearest["end"]:
            interval.peak = nearest["peak"]
    return intervals


def intervals_for_export(state, info):
    return merge_nearby_interval_gaps(base_intervals(state, info), info.frames, info.fps,
                                      state["merge_nearby"], state["merge_gap"])


def review_groups(state, fps, scope):
    scan = state.get("scan") or {}
    rows = scan.get("candidates") or []
    spans = manual_candidate_spans(scan.get("manual_ranges"))
    visible = []
    for index, row in enumerate(rows):
        accepted = candidate_is_retained(row, spans)
        excluded = row.get("decision") == "exclude"
        is_light = (is_ground_review_risk(row) or row.get("interference_risk") in
                    ("diffuse_light", "recurrent_light", "coincident_lights"))
        review = (not accepted and not excluded and (row.get("decision") == "edited" or
                  not is_light and row.get("category", "suspected") in ("meteor", "suspected")))
        focus = accepted or review or excluded and (not is_light or row.get("focus_after_exclude"))
        if scope == 0 or (scope == 1 and review) or (scope == 2 and accepted) or (
                scope == 3 and not (accepted or review)) or (scope == 4 and focus):
            visible.append(index)
    groups = group_visible_candidates(rows, visible, fps, state["merge_nearby"], state["merge_gap"])
    sort, descending = restore_sort_preference(state.get("candidate_sort"),
                                               state.get("candidate_descending"))
    info = {**(scan.get("info") or {}), "fps": fps}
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
    state["interval_speeds"].append({**asdict(interval), "peak": peak})
