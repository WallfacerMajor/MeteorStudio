"""Reusable, non-Tk steps for the interval video review workflow.

The interval candidate schema is distinct from video_meteor.VideoEvent used by
the dynamic and same-screen renderer. Source files are only decoded/read.
"""
from __future__ import annotations

import math
import copy
from dataclasses import asdict
from pathlib import Path
from typing import Callable


def finite_metric(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (TypeError, ValueError):
        return None


def normalize_candidate_metrics(candidate: dict, info) -> None:
    from video_metrics import infer_event_metrics

    infer_event_metrics(candidate, info)
    for key in ("duration_s", "detected_brightness", "length_px", "bright_area_px",
                "visual_impact", "review_priority"):
        candidate[key] = finite_metric(candidate.get(key))
    candidate.setdefault("review_reason", candidate.get("reason", ""))


def candidate_rows(events: list, info, sensitivity: int,
                   risks: list[tuple[object, object]] | None = None) -> list[dict]:
    """Normalize scanner events exactly as the interval editor does."""
    from video_candidate_scoring import rescore_candidates

    rows = [{"frame": int(x.frame), "last_frame": int(getattr(x, "last_frame", x.frame)),
             "thumbnail_frame": int(getattr(x, "thumbnail_frame", x.frame)),
             "lines": getattr(x, "lines", []), "score": int(x.score),
             "category": getattr(x, "category", "suspected"),
             "reason": getattr(x, "reason", ""),
             "duration_s": finite_metric(getattr(x, "duration_s", None)),
             "detected_brightness": finite_metric(getattr(x, "detected_brightness", None)),
             "length_px": finite_metric(getattr(x, "length_px", None)),
             "bright_area_px": finite_metric(getattr(x, "bright_area_px", None)),
             "visual_impact": finite_metric(getattr(x, "visual_impact", None)),
             "review_priority": finite_metric(getattr(x, "review_priority", None)),
             "review_reason": getattr(x, "review_reason", ""),
             "source_bridge_duplicate_of": getattr(x, "source_bridge_duplicate_of", None),
             **{key: copy.deepcopy(getattr(x, key))
                for key in ("source_motion_evidence", "track_lifecycle")
                if isinstance(getattr(x, key, None), dict)},
             **({"track_evidence": x.track_evidence} if getattr(x, "track_evidence", None) else {}),
             "accepted": False, "decision": "auto"} for x in events]
    for row, event in zip(rows, events):
        shape = {key: value for key in ("ridge_ratio", "axis_support", "axis_direction",
                                       "axis_synchronous_cover")
                 if (value := finite_metric(getattr(event, key, None))) is not None}
        if shape:
            row["track_shape_evidence"] = shape
        normalize_candidate_metrics(row, info)
    has_ground_review = risks and len(risks) == len(rows)
    if has_ground_review:
        for row, (_risk, evidence) in zip(rows, risks):
            row["ground_review_evidence"] = evidence
    rows = rescore_candidates(rows, info, sensitivity)
    if has_ground_review:
        for row, (risk, _evidence) in zip(rows, risks):
            row["ground_review_risk"] = risk
    return rows


def scan_review(path: Path, ignore_bottom_percent: float, decode_mode: str,
                progress: Callable[[float, str], None], cancel_event=None,
                ground_exclusion: dict | None = None, *,
                ground_progress: Callable[[float, str], None] | None = None):
    """Scan and attach advisory ground risks without auto-changing judgments."""
    from video_scan import scan_video
    from video_ground_review import review_ground_candidates
    from video_candidate_scoring import _independent_track_motion

    info, events = scan_video(path, ignore_bottom_percent, progress, cancel_event,
                              decode_mode=decode_mode, ground_exclusion=ground_exclusion)
    project = {"video_path": str(path), "info": asdict(info),
               "candidates": candidate_rows(events, info, 50),
               "intervals": [], "manual_ranges": []}
    scene = {"scene_evidence": info._ground_evidence} if hasattr(info, "_ground_evidence") else {}
    reviewed, report = review_ground_candidates(project, path, ground_progress or progress, **scene)
    risks = []
    protected = protected_selected = 0
    for event, row in zip(events, reviewed["candidates"]):
        if row.get("track_evidence"):
            event.track_evidence = row["track_evidence"]
        risk, evidence = row.get("ground_review_risk"), row.get("ground_review_evidence")
        if risk and _independent_track_motion(row):
            protected += 1
            protected_selected += bool(row.get("accepted"))
            evidence = {**(evidence or {}), "verified_motion_retained": True}
            risk = None
        risks.append((risk, evidence))
    if protected:
        report["risk_count"] -= protected
        report["auto_selected_risk_count"] -= protected_selected
    return info, events, risks, report


def initial_interval_project(path: Path, info, events: list, risks: list,
                             sensitivity: int, ignore_bottom_percent: float,
                             decode_mode: str, ground_exclusion: dict | None = None, *, nonmeteor_peak=8.) -> dict:
    from video_candidate_scoring import SCORE_VERSION, candidate_meteor_ranges
    from video_ground_review import apply_auto_ground_rejection
    from video_intervals import partition_intervals

    rows = candidate_rows(events, info, sensitivity, risks)
    project = {"version": 3, "workflow": "meteor_intervals", "video_path": str(path),
               "info": asdict(info), "candidates": rows, "manual_ranges": [],
               "intervals": [], "sensitivity": sensitivity,
               "ignore_bottom": ignore_bottom_percent, "decode_mode": decode_mode,
               "ground_exclusion": ground_exclusion,
               "candidate_score_version": SCORE_VERSION,
               "transition_seconds": "1", "before_seconds": "2", "after_seconds": "2"}
    project = apply_auto_ground_rejection(project)
    ranges = candidate_meteor_ranges(project["candidates"], [], info)
    project["intervals"] = [asdict(item) for item in partition_intervals(ranges, info.frames, info.fps,
                                                                       nonmeteor_peak=nonmeteor_peak)]
    return project


def set_candidate_decision(candidate: dict, accepted: bool) -> None:
    """Apply the same explicit meteor/exclude markers used by the editor."""
    if accepted:
        candidate.pop("excluded_restore", None)
        candidate.pop("ground_auto_removed_restore", None)
    candidate["accepted"] = accepted
    candidate["decision"] = "meteor" if accepted else "exclude"
    candidate["reason"] = "已人工确认流星" if accepted else "已人工排除"


def apply_group_candidate_decision(candidates: list[dict], members: tuple[int, ...],
                                   accepted: bool, old_speeds: list[dict],
                                   focus_after_exclude: bool,
                                   *, toggle_restore: bool = True) -> tuple[bool, list[dict]]:
    """Apply a group verdict while preserving each member's prior judgment."""
    if not members or len(set(members)) != len(members) or any(
            not 0 <= index < len(candidates) for index in members):
        raise ValueError("候选分组序号无效")
    restoring = (toggle_restore and not accepted and all(
        candidates[index].get("decision") == "exclude" and
        "group_excluded_restore" in candidates[index] for index in members))
    restore_speeds = (copy.deepcopy(candidates[members[0]]["group_excluded_restore"].get("intervals", []))
                      if restoring else [])
    for position, index in enumerate(members):
        candidate = candidates[index]
        if restoring:
            snapshot = candidate.pop("group_excluded_restore")
            for key in ("decision", "accepted", "reason", "excluded_restore", "focus_after_exclude"):
                if key in snapshot:
                    candidate[key] = copy.deepcopy(snapshot[key])
                else:
                    candidate.pop(key, None)
        elif accepted:
            candidate.pop("group_excluded_restore", None)
            candidate.pop("excluded_restore", None)
            candidate.pop("ground_auto_removed_restore", None)
            candidate["decision"] = "meteor"
            candidate["accepted"] = True
            candidate["reason"] = "已人工确认整组流星"
        else:
            candidate["group_excluded_restore"] = {
                key: copy.deepcopy(candidate[key]) for key in
                ("decision", "accepted", "reason", "excluded_restore", "focus_after_exclude")
                if key in candidate}
            if position == 0:
                candidate["group_excluded_restore"]["intervals"] = copy.deepcopy(old_speeds)
            candidate["decision"] = "exclude"
            candidate["accepted"] = False
            candidate["reason"] = "已人工排除整组"
            candidate["focus_after_exclude"] = focus_after_exclude
    return restoring, restore_speeds


def review_candidate_decisions(project: dict, decisions: list[dict]) -> dict:
    """Return a new interval project with explicit per-index judgments."""
    from video_candidate_scoring import rebuild_intervals

    result = copy.deepcopy(project)
    rows = result.get("candidates") or []
    seen = set()
    for item in decisions:
        if not isinstance(item, dict) or set(item) not in (
                {"index", "decision"}, {"indices", "decision"}):
            raise ValueError("每项判断需要 index 或 indices，以及 decision")
        value = item["decision"]
        members = item.get("indices", [item.get("index")])
        if (not isinstance(members, list) or not members or
                any(not isinstance(index, int) or isinstance(index, bool) or
                    not 0 <= index < len(rows) or index in seen for index in members) or
                len(set(members)) != len(members) or value not in ("accept", "reject")):
            raise ValueError("候选序号或判断值无效、重复")
        seen.update(members)
        if "indices" in item:
            apply_group_candidate_decision(rows, tuple(members), value == "accept", [],
                                           False, toggle_restore=False)
        else:
            set_candidate_decision(rows[members[0]], value == "accept")
    result["intervals"] = rebuild_intervals(result.get("intervals") or [],
                                            result.get("manual_ranges") or [],
                                            rows, result["info"])
    return result
