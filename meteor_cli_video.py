"""Headless video commands backed by MeteorStudio's existing video services.

Frame intervals use inclusive start and exclusive end. Heavy video modules are
imported only when a command runs; importing COMMANDS never creates a Tk window.
"""
from __future__ import annotations

from dataclasses import asdict, fields
from pathlib import Path
import math


def _path(payload: dict, key: str, *, optional: bool = False) -> Path | None:
    value = payload.get(key)
    if optional and (value is None or value == ""):
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} 需要文件路径")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"找不到输入文件：{path}")
    return path


def _number(payload: dict, key: str, default: float, low: float, high: float | None) -> float:
    value = payload.get(key, default)
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
            or value < low or (high is not None and value > high)):
        raise ValueError(f"{key} 必须不小于 {low:g}" if high is None else
                         f"{key} 必须在 {low:g}–{high:g} 之间")
    return float(value)


def _bool(payload: dict, key: str, default: bool = False) -> bool:
    value = payload.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f"{key} 必须是布尔值")
    return value


def _quality(payload: dict, choices: tuple[str, ...]) -> str:
    value = payload.get("encoding_quality", choices[0])
    if not isinstance(value, str):
        raise ValueError("encoding_quality 必须是画质名称")
    value = {"source": choices[0], "crf12": choices[1], "crf18": choices[2]}.get(value, value)
    if value not in choices:
        raise ValueError("encoding_quality 不在可用画质选项中")
    return value


def _defaults(raw: object):
    from video_meteor_core import EventSettings, CURVE_MODES, EFFECT_MODES

    values = dict(effect_mode="慢放并淡出", local_speed=20.0, hold_seconds=.30,
                  fade_seconds=.70, brightness=1.0, mask_width=24,
                  mask_feather=14, curve="渐慢", curve_start=1.8,
                  curve_mid=.8, curve_end=.25)
    if raw is not None:
        if not isinstance(raw, dict) or set(raw) - set(values):
            raise ValueError("defaults 包含无效字段")
        values.update(raw)
    if values["effect_mode"] not in EFFECT_MODES or values["curve"] not in CURVE_MODES:
        raise ValueError("流星效果或速度曲线无效")
    for name in ("local_speed", "hold_seconds", "fade_seconds", "brightness",
                 "mask_width", "mask_feather", "curve_start", "curve_mid", "curve_end"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"defaults.{name} 必须是有限数")
    if any(not isinstance(values[name], int) for name in ("mask_width", "mask_feather")):
        raise ValueError("蒙版宽度和羽化必须是整数")
    if values["local_speed"] <= 0 or values["brightness"] < 0 or values["mask_width"] < 1 or values["mask_feather"] < 0:
        raise ValueError("流星速度、亮度或蒙版宽度无效")
    return EventSettings(**values)


def _events(raw: object):
    from video_meteor_core import VideoEvent, decode_stroke

    if not isinstance(raw, list):
        raise ValueError("events 必须是候选列表")
    allowed = {item.name for item in fields(VideoEvent)}
    events = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError(f"events[{index}] 含无效字段")
        try:
            values = dict(item)
            if not isinstance(values.get("frame"), int) or isinstance(values.get("frame"), bool):
                raise ValueError("frame 必须是整数")
            if not isinstance(values.get("score"), int) or isinstance(values.get("score"), bool):
                raise ValueError("score 必须是整数")
            if "accepted" in values and not isinstance(values["accepted"], bool):
                raise ValueError("accepted 必须是布尔值")
            values["strokes"] = [decode_stroke(stroke) for stroke in values.get("strokes", [])]
            events.append(VideoEvent(**values))
        except (TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"events[{index}] 无效：{exc}") from exc
    return events


def _video_and_clean(payload: dict):
    video = _path(payload, "video_path")
    clean = _path(payload, "clean_video_path", optional=True)
    return video, clean


def _inputs(video: Path, clean: Path | None) -> list[Path]:
    return [video, *([clean] if clean is not None else [])]


def probe(payload: dict) -> dict:
    from video_meteor_core import probe_video

    video = _path(payload, "video_path")
    return {"video_path": str(video), "info": asdict(probe_video(video))}


def analyze(payload: dict) -> dict:
    from video_meteor_core import analyze_video

    video, clean = _video_and_clean(payload)
    ignore = _number(payload, "ignore_bottom_percent", 15.0, 0.0, 95.0)
    threshold = _number(payload, "threshold", 72.0, 1.0, 100.0)
    details = {}
    model_path = _path(payload, "public_track_model_path", optional=True)
    model = None
    if model_path:
        from video_external_model import read_public_model
        model = read_public_model(model_path, "timelapse")
    info, events = analyze_video(video, clean, ignore, lambda *_: None,
                                 use_gpu=payload.get("use_gpu", True), diagnostics=details,
                                 **({"public_track_model": model} if model else {}))
    for event in events:
        event.accepted = event.score >= threshold
    return {"video_path": str(video), "clean_video_path": str(clean) if clean else None,
            "info": asdict(info), "events": [asdict(item) for item in events],
            "candidate_count": len(events), "accepted_count": sum(item.accepted for item in events),
            "review": {"backend": details.get("ai_backend"), "backends_used": details.get("ai_backends_used", []),
                       "reviewed_frames": len(details.get("ai_reviewed_frames", [])),
                       "physical_lines_rejected": details.get("physical_lines_rejected", 0),
                       "personal_track_model": details.get("personal_track_model", False),
                       **({"public_track_model": model.title,
                           "public_review_count": details.get("public_review_count", 0)} if model else {})}}


def track_feedback(payload: dict) -> dict:
    from video_track_learning import feedback_status, record_label, train_feedback

    mode, action = payload["mode"], payload["action"]
    if action == "status":
        return feedback_status(mode)
    if action == "train":
        return train_feedback(mode)
    if action != "label":
        raise ValueError("轨迹学习操作应为 label、status 或 train")
    if not all(key in payload for key in ("frame", "line", "label")):
        raise ValueError("写入明确标签需要指定 frame、line 和 label")
    video, clean = _video_and_clean(payload)
    return record_label(video, mode, payload["frame"], payload["line"], payload["label"],
                        last_frame=payload.get("last_frame"), clean_path=clean,
                        manual=payload.get("manual", False))


def render(payload: dict) -> dict:
    from meteor_cli_common import new_output_dir
    from video_meteor_core import (ENCODING_QUALITIES, PLAYBACK_MODES, fixed_video_background,
                              prepare_layers, probe_video, render_video,
                              suppressed_source_clips)

    video, clean = _video_and_clean(payload)
    info = probe_video(video)
    if clean is not None:
        clean_info = probe_video(clean)
        if (info.width, info.height, info.frames) != (clean_info.width, clean_info.height, clean_info.frames) or abs(info.fps - clean_info.fps) > .01:
            raise ValueError("干净参考视频必须与源视频有相同尺寸、帧率和帧数")
    events = _events(payload.get("events"))
    if any(not 0 <= event.frame < info.frames for event in events):
        raise ValueError("候选帧超出视频范围")
    defaults = _defaults(payload.get("defaults"))
    mode = payload.get("playback_mode", "dynamic")
    if not isinstance(mode, str):
        raise ValueError("playback_mode 必须是播放模式名称")
    mode = {"dynamic": PLAYBACK_MODES[0], "same_screen": PLAYBACK_MODES[1]}.get(mode, mode)
    if mode not in PLAYBACK_MODES:
        raise ValueError("playback_mode 无效")
    same_screen = mode == PLAYBACK_MODES[1]
    speed = _number(payload, "background_speed", 1.0, .05, 4.0)
    keep_audio = _bool(payload, "keep_audio")
    retain_finished = _bool(payload, "retain_finished")
    if same_screen and keep_audio:
        raise ValueError("同屏播放不支持保留源音频")
    if not same_screen and retain_finished:
        raise ValueError("retain_finished 仅适用于同屏播放")
    use_base = _bool(payload, "use_base_clip", True)
    quality = _quality(payload, ENCODING_QUALITIES)
    prepared_info, clips = prepare_layers(video, clean, events, defaults, lambda *_: None)
    if not clips:
        raise ValueError("没有可播放的流星亮度层")
    base_frame = None
    suppressed = []
    background = None
    if same_screen:
        if use_base:
            base_frame = payload.get("base_event_frame", clips[0].start_frame)
            if not isinstance(base_frame, int) or isinstance(base_frame, bool):
                raise ValueError("base_event_frame 必须是整数")
            base_clip = next((clip for clip in clips if clip.start_frame == base_frame), None)
            if base_clip is None:
                raise ValueError("选定的底片段没有可用亮度层")
            suppressed = suppressed_source_clips(video, clean, events, defaults,
                                                 prepared_info, base_clip, clips, lambda *_: None)
        else:
            background = fixed_video_background(video, clean, prepared_info, clips)
    folder = new_output_dir(payload.get("output_dir"), _inputs(video, clean),
                            "meteor_same_screen" if same_screen else "meteor_dynamic")
    result = render_video(video, folder / f"{video.stem}_{'same_screen' if same_screen else 'dynamic'}.mp4",
                          prepared_info, clips, speed, keep_audio, lambda *_: None, quality,
                          same_screen=same_screen, fixed_background=background,
                          retain_finished=retain_finished, base_clip_frame=base_frame,
                          suppressed_clips=suppressed)
    return {"output_dir": str(folder), "video_path": str(result),
            "info": asdict(probe_video(result)), "meteor_count": len(clips),
            "playback_mode": "same_screen" if same_screen else "dynamic", "base_event_frame": base_frame,
            "retain_finished": retain_finished}


def clip(payload: dict) -> dict:
    from meteor_cli_common import new_output_dir
    from video_clip_export import export_ranges
    from video_meteor_core import ENCODING_QUALITIES, probe_video

    video = _path(payload, "video_path")
    info = probe_video(video)
    ranges = payload.get("ranges")
    if not isinstance(ranges, list) or not ranges:
        raise ValueError("ranges 需要至少一个 [起始帧, 结束帧) 区间")
    source_ranges = []
    for item in ranges:
        if (not isinstance(item, (list, tuple)) or len(item) != 2 or
                any(not isinstance(value, int) or isinstance(value, bool) for value in item)):
            raise ValueError("ranges 中每项必须是两个整数帧号")
        source_ranges.append((item[0], item[1]))
    before = _number(payload, "before_seconds", 2.0, 0.0, 3600.0)
    after = _number(payload, "after_seconds", 2.0, 0.0, 3600.0)
    gap = _number(payload, "merge_gap_seconds", 1.0, 0.0, 3600.0)
    collection = _bool(payload, "collection")
    merge = _bool(payload, "merge_nearby", True)
    quality = _quality(payload, ENCODING_QUALITIES)
    if any(start < 0 or end > info.frames or start >= end for start, end in source_ranges):
        raise ValueError("流星区间超出视频范围")
    folder = new_output_dir(payload.get("output_dir"), [video], "meteor_clips")
    results = export_ranges(video, folder, info, [], lambda *_: None, quality,
                            before, after, collection, source_ranges=source_ranges,
                            merge_nearby=merge, merge_gap_seconds=gap)
    return {"output_dir": str(folder), "video_paths": [str(path) for path in results],
            "clip_count": len(results)}


def intervals(payload: dict) -> dict:
    from meteor_cli_common import new_output_dir
    from video_intervals import RetimingInterval, interval_output_frames, validate_intervals
    from video_meteor_core import ENCODING_QUALITIES, probe_video, render_video

    video = _path(payload, "video_path")
    info = probe_video(video)
    raw = payload.get("intervals")
    if not isinstance(raw, list) or not raw:
        raise ValueError("intervals 需要完整覆盖源视频的区间列表")
    items = []
    for index, row in enumerate(raw):
        required = {"start", "end", "kind", "peak"}
        optional = {"transition_seconds", "transition_curve", "speed_curve"}
        if not isinstance(row, dict) or not required <= row.keys() <= required | optional:
            raise ValueError(f"intervals[{index}] 需要 start、end、kind、peak")
        if any(not isinstance(row[key], int) or isinstance(row[key], bool) for key in ("start", "end")):
            raise ValueError(f"intervals[{index}] 帧号必须是整数")
        if isinstance(row["peak"], bool) or not isinstance(row["peak"], (int, float)):
            raise ValueError(f"intervals[{index}] 倍速必须是数字")
        if "transition_seconds" in row:
            value = row["transition_seconds"]
            if type(value) not in (int, float) or not 0 <= value <= 60:
                raise ValueError(f"intervals[{index}] 的过渡秒数需为 0–60")
        if row["kind"] != "nonmeteor" and required != set(row):
            raise ValueError(f"intervals[{index}] 的曲线仅适用于非流星段")
        items.append(RetimingInterval(**row))
    validate_intervals(items, info.frames)
    transition = _number(payload, "transition_seconds", 1.0, 0.0, 60.0)
    curve = payload.get("transition_curve", "smooth")
    quality = _quality(payload, ENCODING_QUALITIES)
    expected_frames = sum(interval_output_frames(item, info.fps, transition, curve) for item in items)
    folder = new_output_dir(payload.get("output_dir"), [video], "meteor_intervals")
    result = render_video(video, folder / f"{video.stem}_retimed.mp4", info, [], 1.0,
                          False, lambda *_: None, quality, intervals=items,
                          transition_seconds=transition, transition_curve=curve)
    return {"output_dir": str(folder), "video_path": str(result),
            "info": asdict(probe_video(result)), "expected_frames": expected_frames}


def interval_scan(payload: dict) -> dict:
    """Scan, ground-review and score interval candidates using the Tk workflow steps."""
    import json
    from meteor_cli_common import new_output_dir
    from video_intervals import DEFAULT_LIVE_BACKGROUND_SPEED, DEFAULT_METEOR_BUFFER_SECONDS
    from video_workflow import scan_review, initial_interval_project

    video = _path(payload, "video_path")
    ignore = _number(payload, "ignore_bottom_percent", 0.0, 0.0, 80.0)
    sensitivity = int(_number(payload, "sensitivity", 50.0, 1.0, 100.0))
    buffer_seconds = _number(payload, "buffer_seconds", DEFAULT_METEOR_BUFFER_SECONDS, 0., 60.)
    mode = payload.get("decode_mode", "auto")
    if mode not in ("auto", "cpu", "nvidia", "hybrid"):
        raise ValueError("decode_mode 无效")
    info, events, risks, report = scan_review(video, ignore, mode, lambda *_: None)
    project = initial_interval_project(video, info, events, risks, sensitivity, ignore, mode,
                                       nonmeteor_peak=DEFAULT_LIVE_BACKGROUND_SPEED)
    project["buffer_seconds"] = buffer_seconds
    folder = new_output_dir(payload.get("output_dir"), [video], "meteor_interval_scan")
    target = folder / "interval_project.json"
    target.write_text(json.dumps(project, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(folder), "project_path": str(target),
            "video_path": str(video), "candidate_count": len(project["candidates"]),
            "accepted_count": sum(bool(row.get("accepted")) for row in project["candidates"]),
            "intervals": project["intervals"], "ground_report": report}


def _interval_project(payload: dict) -> tuple[Path, Path, dict]:
    import json
    from video_meteor_core import probe_video

    project_file = _path(payload, "project_path")
    try:
        project = json.loads(project_file.read_text(encoding="utf-8"))
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"无法读取区间项目：{exc}") from exc
    if not isinstance(project, dict) or project.get("workflow") != "meteor_intervals":
        raise ValueError("这不是视频流星剪辑区间项目")
    video = _path(project, "video_path")
    info = probe_video(video)
    saved = project.get("info") or {}
    if any(saved.get(key) != getattr(info, key) for key in ("width", "height", "frames")) or abs(float(saved.get("fps", 0)) - info.fps) > .01:
        raise ValueError("项目视频信息与源视频不一致")
    project["info"] = asdict(info)
    return project_file, video, project


def interval_review(payload: dict) -> dict:
    import json
    from meteor_cli_common import new_output_dir
    from video_candidate_scoring import rescore_project_data
    from video_ground_review import (review_ground_candidates, apply_auto_ground_rejection,
                                     undo_auto_ground_rejection)
    from video_timing_refine import refine_project_video_timing
    from video_workflow import review_candidate_decisions

    project_file, video, project = _interval_project(payload)
    action = payload.get("action")
    report = None
    if action == "rescore":
        project["sensitivity"] = int(_number(payload, "sensitivity", project.get("sensitivity", 50), 1, 100))
        updated = rescore_project_data(project)
    elif action == "ground_review":
        updated, report = review_ground_candidates(project, video)
    elif action == "public_model_review":
        from video_external_model import read_public_model
        from video_ground_review import review_public_live_candidates

        model = read_public_model(_path(payload, "public_track_model_path"), ("live", "live_clip"))
        updated, report = review_public_live_candidates(project, video, model)
    elif action == "reject_ground":
        updated = apply_auto_ground_rejection(project)
    elif action == "undo_ground":
        updated = undo_auto_ground_rejection(project)
    elif action == "refine_timing":
        updated, report = refine_project_video_timing(project, video)
    elif action == "decide":
        decisions = payload.get("decisions")
        if not isinstance(decisions, list) or not decisions:
            raise ValueError("decide 需要至少一项候选判断")
        updated = review_candidate_decisions(project, decisions)
    else:
        raise ValueError("action 无效")
    folder = new_output_dir(payload.get("output_dir"), [video, project_file], "meteor_interval_review")
    target = folder / "interval_project.json"
    target.write_text(json.dumps(updated, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"output_dir": str(folder), "project_path": str(target), "video_path": str(video),
            "action": action, "candidate_count": len(updated.get("candidates", [])),
            "accepted_count": sum(bool(row.get("accepted")) for row in updated.get("candidates", [])),
            "intervals": updated.get("intervals", []), "report": report}


def interval_plan(payload: dict) -> dict:
    from video_intervals import DEFAULT_METEOR_BUFFER_SECONDS, VideoInterval, interval_output_frames, validate_intervals
    from video_clip_export import selected_clip_ranges
    from video_candidate_scoring import candidate_meteor_ranges
    from video_meteor_core import VideoInfo

    _, video, project = _interval_project(payload)
    info = project["info"]
    intervals = [VideoInterval(**row) for row in project.get("intervals", [])]
    validate_intervals(intervals, info["frames"])
    transition = float(project.get("transition_seconds", 1))
    curve = project.get("transition_curve", "smooth")
    if not math.isfinite(transition) or not 0 <= transition <= 60:
        raise ValueError("项目过渡时间无效")
    video_info = VideoInfo(**info)
    buffer_seconds = project.get("qt_buffer_seconds", project.get("buffer_seconds"))
    nonmeteor_curve = project.get("qt_nonmeteor_curve")
    if buffer_seconds is not None or nonmeteor_curve is not None:
        from studio_qt.live_video_review import buffered_intervals

        short_gap = float(project.get("merge_gap_seconds", 1)) if project.get("merge_nearby", True) else 0.
        seconds = DEFAULT_METEOR_BUFFER_SECONDS if buffer_seconds is None else float(buffer_seconds)
        intervals = buffered_intervals(intervals, video_info, seconds, short_gap,
                                       project.get("qt_buffer_overrides", project.get("buffer_overrides", [])),
                                       project.get("qt_interval_speeds", []),
                                       project.get("qt_retime_profiles", []), nonmeteor_curve=nonmeteor_curve)
    ranges = candidate_meteor_ranges(project.get("candidates", []), project.get("manual_ranges", []), info)
    clips = selected_clip_ranges(ranges, video_info,
                                 float(project.get("before_seconds", 2)),
                                 float(project.get("after_seconds", 2)),
                                 bool(project.get("merge_nearby", True)),
                                 float(project.get("merge_gap_seconds", 1)),
                                 bool(payload.get("collection", False)))
    frames = sum(interval_output_frames(item, info["fps"], transition, curve) for item in intervals)
    return {"video_path": str(video), "source_frames": info["frames"],
            "fps": info["fps"], "retimed_frames": frames,
            "retimed_seconds": frames / info["fps"],
            "intervals": [item.to_dict() for item in intervals],
            "transition_seconds": transition, "transition_curve": curve,
            "source_ranges": [list(row) for row in ranges],
            "clip_ranges": [list(row) for row in clips]}


def frame(payload: dict) -> dict:
    """Read one original source frame without changing playback or project state."""
    import cv2
    from meteor_cli_common import new_output_dir
    from video_meteor_core import probe_video, read_video_frame

    video = _path(payload, "video_path")
    info = probe_video(video)
    index = payload.get("frame")
    if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < info.frames:
        raise ValueError("frame 必须是源视频内的整数帧号")
    pixels = read_video_frame(video, index)
    folder = new_output_dir(payload.get("output_dir"), [video], "meteor_video_frame")
    target = folder / f"frame_{index:08d}.png"
    encoded_ok, encoded = cv2.imencode(".png", pixels)
    if not encoded_ok:
        raise RuntimeError("无法保存视频帧 PNG")
    target.write_bytes(encoded.tobytes())
    return {"output_dir": str(folder), "image_path": str(target), "frame": index,
            "seconds": index / info.fps, "width": info.width, "height": info.height}


_PATH = {"type": "string", "minLength": 1}
_QUALITY = {"type": "string", "enum": ["source", "crf12", "crf18", "匹配源视频（推荐）", "极高质量 CRF 12", "平衡文件 CRF 18"]}
_PROPERTIES = {"video_path": _PATH, "output_dir": _PATH}
_POINT = {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2}
_STROKE = {"type": "object", "properties": {
    "points": {"type": "array", "items": _POINT}, "width": {"type": "integer"},
    "feather": {"type": "integer"}, "erase": {"type": "boolean"},
    "locked": {"type": "boolean"}, "auto_score": {"type": ["integer", "null"]},
    "frame_offset": {"type": "integer"}}, "required": ["points"],
    "additionalProperties": False}
_EVENT = {"type": "object", "properties": {
    "frame": {"type": "integer"}, "score": {"type": "integer"},
    "lines": {"type": "array", "items": {"type": "array", "items": {"type": "number"},
                                               "minItems": 4, "maxItems": 4}},
    "strokes": {"type": "array", "items": _STROKE},
    "accepted": {"type": "boolean"}, "locked": {"type": "boolean"},
    "decision": {"type": "string"}, "use_custom": {"type": "boolean"},
    "effect_mode": {"type": ["string", "null"]},
    "local_speed": {"type": ["number", "null"]},
    "hold_seconds": {"type": ["number", "null"]},
    "fade_seconds": {"type": ["number", "null"]},
    "brightness": {"type": ["number", "null"]},
    "mask_width": {"type": ["integer", "null"]},
    "mask_feather": {"type": ["integer", "null"]},
    "curve": {"type": ["string", "null"]},
    "curve_start": {"type": ["number", "null"]},
    "curve_mid": {"type": ["number", "null"]},
    "curve_end": {"type": ["number", "null"]}},
    "required": ["frame", "score"], "additionalProperties": False}
_DEFAULTS = {"type": "object", "properties": {
    "effect_mode": {"type": "string"}, "local_speed": {"type": "number"},
    "hold_seconds": {"type": "number"}, "fade_seconds": {"type": "number"},
    "brightness": {"type": "number"}, "mask_width": {"type": "integer"},
    "mask_feather": {"type": "integer"}, "curve": {"type": "string"},
    "curve_start": {"type": "number"}, "curve_mid": {"type": "number"},
    "curve_end": {"type": "number"}}, "additionalProperties": False}


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required,
            "additionalProperties": False}


def interval_same_screen(payload: dict) -> dict:
    """Render selected reviewed tracks without invoking interval_scan/analyze."""
    from meteor_cli_common import new_output_dir
    from video_live_same_screen import (list_selected_tracks, live_same_screen_timing,
                                        render_selected_same_screen)
    from video_meteor_core import ENCODING_QUALITIES, probe_video

    project_file, video, project = _interval_project(payload)
    indices = payload.get("selected_indices")
    if (not isinstance(indices, list) or not indices or any(
            not isinstance(value, int) or isinstance(value, bool) for value in indices)):
        raise ValueError("selected_indices 需要已入选流星的候选序号列表")
    quality = _quality(payload, ENCODING_QUALITIES)
    stagger = _number(payload, "stagger_seconds", 0.0, 0.0, 5.0)
    background_seconds = _number(payload, "background_seconds", 0.0, 0.0, None)
    minimum_key = "onset_min_seconds" if "onset_min_seconds" in payload else "first_onset_seconds"
    maximum_key = "onset_max_seconds" if "onset_max_seconds" in payload else "last_onset_seconds"
    onset_min = _number(payload, minimum_key, 0.0, 0.0, None) if minimum_key in payload else None
    onset_max = _number(payload, maximum_key, 0.0, 0.0, None) if maximum_key in payload else None
    onset_density = payload.get("onset_density")
    bounds = payload.get("background_bounds")
    if bounds is not None and (not isinstance(bounds, list) or len(bounds) != 2 or
                               any(not isinstance(value, int) or isinstance(value, bool) for value in bounds)):
        raise ValueError("background_bounds 须为原片起止帧 [start, end]")
    bounds = tuple(bounds) if bounds is not None else None
    base_index = payload.get("base_index")
    if not isinstance(base_index, int) or isinstance(base_index, bool):
        raise ValueError("base_index 需要所选底片段的候选序号")
    timing = live_same_screen_timing(project, indices, base_index,
                                     stagger_seconds=stagger, background_seconds=background_seconds,
                                     background_bounds=bounds, onset_min_seconds=onset_min,
                                     onset_max_seconds=onset_max, onset_density=onset_density)
    folder = new_output_dir(payload.get("output_dir"), [video, project_file], "meteor_interval_same_screen")
    result = render_selected_same_screen(project, indices, base_index,
                                         folder / f"{video.stem}_same_screen.mp4",
                                         encoding_quality=quality, stagger_seconds=stagger,
                                         background_seconds=background_seconds,
                                         background_bounds=bounds, onset_min_seconds=onset_min,
                                         onset_max_seconds=onset_max, onset_density=onset_density)
    return {"output_dir": str(folder), "video_path": str(result),
            "info": asdict(probe_video(result)), "selected_indices": indices,
            "meteor_count": len(indices), "timing": timing,
            "tracks": [row for row in list_selected_tracks(project) if row["index"] in indices]}


COMMANDS = {
    "video.probe": {"summary": "读取视频尺寸、帧率、时长和码率", "schema": _schema(
        {"video_path": _PATH}, ["video_path"]), "run": probe},
    "video.analyze": {"summary": "分析视频流星候选并按阈值标记", "schema": _schema(
        {"video_path": _PATH, "clean_video_path": _PATH, "public_track_model_path": _PATH,
         "use_gpu": {"type": "boolean"},
         "ignore_bottom_percent": {"type": "number", "minimum": 0, "maximum": 95},
         "threshold": {"type": "number", "minimum": 1, "maximum": 100}},
        ["video_path"]), "run": analyze},
    "video.render": {"summary": "导出动态流星或选底片段的同屏播放视频", "schema": _schema(
        {**_PROPERTIES, "clean_video_path": _PATH,
         "events": {"type": "array", "items": _EVENT},
         "defaults": _DEFAULTS,
         "playback_mode": {"type": "string", "enum": ["dynamic", "same_screen", "原视频动态", "流星同屏播放"]},
         "background_speed": {"type": "number", "minimum": .05, "maximum": 4},
         "keep_audio": {"type": "boolean"}, "encoding_quality": _QUALITY,
         "use_base_clip": {"type": "boolean"}, "base_event_frame": {"type": "integer"},
         "retain_finished": {"type": "boolean"}},
        ["video_path", "output_dir", "events"]), "run": render},
    "video.clip": {"summary": "按源帧区间导出流星短片或合集", "schema": _schema(
        {**_PROPERTIES, "ranges": {"type": "array", "minItems": 1,
                                    "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}},
         "before_seconds": {"type": "number", "minimum": 0},
         "after_seconds": {"type": "number", "minimum": 0},
         "merge_nearby": {"type": "boolean"}, "merge_gap_seconds": {"type": "number", "minimum": 0},
         "collection": {"type": "boolean"}, "encoding_quality": _QUALITY},
        ["video_path", "output_dir", "ranges"]), "run": clip},
    "video.intervals": {"summary": "按完整区间速度曲线导出变速视频", "schema": _schema(
        {**_PROPERTIES, "intervals": {"type": "array", "minItems": 1,
                                      "items": {"type": "object", "properties": {
                                          "start": {"type": "integer"}, "end": {"type": "integer"},
                                          "kind": {"type": "string", "enum": ["meteor", "buffer", "nonmeteor"]},
                                          "peak": {"type": "number"},
                                          "transition_seconds": {"type": "number", "minimum": 0, "maximum": 60},
                                          "transition_curve": {"type": "string", "enum": ["linear", "smooth"]},
                                          "speed_curve": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}},
                                          "required": ["start", "end", "kind", "peak"],
                                          "additionalProperties": False}},
         "transition_seconds": {"type": "number", "minimum": 0, "maximum": 60},
         "transition_curve": {"type": "string", "enum": ["linear", "smooth"]},
         "encoding_quality": _QUALITY},
        ["video_path", "output_dir", "intervals"]), "run": intervals},
    "video.interval_scan": {"summary": "扫描剪辑候选并生成可复核的区间项目", "schema": _schema(
        {**_PROPERTIES, "ignore_bottom_percent": {"type": "number", "minimum": 0, "maximum": 80},
         "sensitivity": {"type": "integer", "minimum": 1, "maximum": 100},
         "buffer_seconds": {"type": "number", "minimum": 0, "maximum": 60},
         "decode_mode": {"type": "string", "enum": ["auto", "cpu", "nvidia", "hybrid"]}},
        ["video_path", "output_dir"]), "run": interval_scan},
    "video.track_feedback": {"summary": "记录明确的单条轨迹标签或训练本地视频模型", "schema": _schema(
        {"mode": {"type": "string", "enum": ["live", "timelapse"]},
         "action": {"type": "string", "enum": ["label", "status", "train"]},
         "video_path": _PATH, "clean_video_path": _PATH,
         "frame": {"type": "integer", "minimum": 0},
         "last_frame": {"type": "integer", "minimum": 0},
         "line": {"type": "array", "minItems": 4, "maxItems": 4,
                  "items": {"type": "number", "minimum": 0, "maximum": 1}},
         "label": {"type": "string", "enum": ["meteor", "not_meteor"]},
         "manual": {"type": "boolean"}},
        ["mode", "action"]), "run": track_feedback},
    "video.interval_review": {"summary": "复核区间项目的评分、地景风险或轨迹时间", "schema": _schema(
        {"project_path": _PATH, "output_dir": _PATH, "public_track_model_path": _PATH,
         "action": {"type": "string", "enum": ["rescore", "ground_review", "reject_ground", "undo_ground",
                                                 "refine_timing", "decide", "public_model_review"]},
         "decisions": {"type": "array", "items": {"type": "object", "properties": {
             "index": {"type": "integer", "minimum": 0},
             "indices": {"type": "array", "minItems": 2,
                         "items": {"type": "integer", "minimum": 0}},
             "decision": {"type": "string", "enum": ["accept", "reject"]}},
             "required": ["decision"], "additionalProperties": False}},
         "sensitivity": {"type": "integer", "minimum": 1, "maximum": 100}},
        ["project_path", "output_dir", "action"]), "run": interval_review},
    "video.interval_plan": {"summary": "预估区间变速时长与候选片段帧范围", "schema": _schema(
        {"project_path": _PATH, "collection": {"type": "boolean"}},
        ["project_path"]), "run": interval_plan},
    "video.interval_same_screen": {"summary": "从区间项目已入选流星逐帧生成实拍同屏视频", "schema": _schema(
        {"project_path": _PATH, "output_dir": _PATH,
         "selected_indices": {"type": "array", "minItems": 2,
                              "items": {"type": "integer"}},
         "base_index": {"type": "integer"},
         "stagger_seconds": {"type": "number", "minimum": 0, "maximum": 5},
         "background_seconds": {"type": "number", "minimum": 0},
         "background_bounds": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
         "onset_min_seconds": {"type": "number", "minimum": 0},
         "onset_max_seconds": {"type": "number", "minimum": 0},
         "onset_density": {"oneOf": [
             {"type": "string", "enum": ["even", "early", "late", "middle", "waves"]},
             {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1},
              "minItems": 5, "maxItems": 5},
             {"type": "array", "minItems": 2, "maxItems": 32,
              "items": {"type": "array", "minItems": 2, "maxItems": 2,
                        "items": {"type": "number", "minimum": 0, "maximum": 1}}}]},
         "first_onset_seconds": {"type": "number", "minimum": 0},
         "last_onset_seconds": {"type": "number", "minimum": 0},
         "encoding_quality": _QUALITY},
        ["project_path", "output_dir", "selected_indices", "base_index"]), "run": interval_same_screen},
    "video.frame": {"summary": "导出源视频指定帧的原尺寸 PNG", "schema": _schema(
        {**_PROPERTIES, "frame": {"type": "integer", "minimum": 0}},
        ["video_path", "output_dir", "frame"]), "run": frame},
}
