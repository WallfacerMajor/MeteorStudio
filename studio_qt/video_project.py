"""Persist independent video workflows and migrate the former combined page."""
from __future__ import annotations

from copy import deepcopy

from video_intervals import DEFAULT_LIVE_BACKGROUND_SPEED, DEFAULT_METEOR_BUFFER_SECONDS


def initial_live_composite():
    return {"base_index": None, "base_mode": "auto", "overlay_indices": [], "source_bounds": None,
            "onset_min": 0.0, "onset_max": 1.2, "density": None,
            "density_preset": "original", "fingerprints": {}}


def initial_live_video():
    return {"frame": 0, "active": -1, "scan": {}, "ignore": 0, "quality": 0, "result": "",
            "background_speed": DEFAULT_LIVE_BACKGROUND_SPEED, "meteor_speed": 100, "transition": 10,
            "transition_curve": "smooth", "buffer_seconds": DEFAULT_METEOR_BUFFER_SECONDS, "buffer_overrides": [],
            "before": 2.0, "after": 2.0, "live": initial_live_composite(),
            "candidate_sort": "score", "candidate_descending": True, "candidate_filter": 4,
            "same_screen_sort": "visual", "same_screen_descending": True,
            "merge_nearby": True, "merge_gap": 1., "interval_speeds": [], "retime_profiles": [], "nonmeteor_curve": None,
            "sensitivity": 50, "decode_mode": "auto", "refine_after_scan": True,
            "output_dir": "", "locator": True}


def initial_timelapse_video():
    return {"frame": 0, "active": -1, "scan": {}, "ignore": 0, "quality": 0, "result": "",
            "base_frame": None, "retain": False, "background": "clip", "clean": "",
            "input_mode": "source", "threshold": 72, "defaults": {}, "background_speed": 100,
            "brush_width": 24, "eraser_width": 42, "brush_feather": 14, "mask_tool": "browse"}


def _legacy_slot(value, key, index, default):
    entries = value.get(key)
    if isinstance(entries, (list, tuple)) and len(entries) > index:
        return deepcopy(entries[index])
    return deepcopy(default)


def _split_video(old, index, initial):
    paths = list(old.get("paths", []))
    states = {}
    for path, value in old.get("states", {}).items():
        state = initial()
        if index == 0:
            state["buffer_seconds"] = 1.0
        excluded = {"active", "result"}
        if index == 1:
            excluded.add("background_speed")
        for key in state.keys() & value.keys() - excluded:
            state[key] = deepcopy(value[key])
        for previous, key in (("scans", "scan"), ("active", "active"), ("result", "result")):
            state[key] = _legacy_slot(value, previous, index, state[key])
        if index == 0 and "ground_exclusion" in value:
            state["ground_exclusion"] = deepcopy(value["ground_exclusion"])
        states[path] = state
    return {"paths": paths, "current": old.get("current", ""), "states": states}


def migrate_video_project(data):
    """Return a new project mapping. Explicit new workflow data takes precedence."""
    migrated = dict(data)
    old = migrated.pop("video", None)
    active = "timelapse_video" if old and old.get("mode") == 1 else "live_video"
    if old is not None:
        if "live_video" not in migrated:
            live = _split_video(old, 0, initial_live_video)
            live["stage"] = 1 if old.get("live_open") and active == "live_video" else 0
            migrated["live_video"] = live
        if "timelapse_video" not in migrated:
            migrated["timelapse_video"] = _split_video(old, 1, initial_timelapse_video)
    if migrated.get("module") == "video":
        migrated["module"] = active
    meta = migrated.get("project_meta")
    if isinstance(meta, dict) and meta.get("active_module") == "video":
        migrated["project_meta"] = {**meta, "active_module": active}
    return migrated
