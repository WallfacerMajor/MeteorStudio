"""Adapt saved Qt event rows to the shared timelapse processing model."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, fields, replace
from pathlib import Path

import cv2
import numpy as np

from meteor_cli_video import _defaults
from video_meteor_core import (VideoEvent, VideoStroke, build_residual_layer, build_stroke_mask,
                               event_offsets, event_strokes_for_view, probe_video, read_video_frame,
                               resolve_settings)


def defaults(state):
    return _defaults(state.get("defaults"))


def event_from_row(row):
    values = {field.name: row[field.name] for field in fields(VideoEvent) if field.name in row}
    event = VideoEvent(**values)
    # Older Qt candidates stored one set of lines spanning an interval.
    if "strokes" not in row and row.get("last_frame", event.frame) > event.frame:
        event.strokes = [
            VideoStroke([[x1, y1], [x2, y2]], 24, 14, auto_score=event.score, frame_offset=offset)
            for offset in range(row["last_frame"] - event.frame + 1)
            for x1, y1, x2, y2 in event.lines
        ]
    return event


def frame_offsets(row, settings):
    return event_offsets(event_from_row(row), settings)


def row_with_strokes(row, strokes):
    updated = {**row, "lines": [], "strokes": [asdict(stroke) for stroke in strokes]}
    updated.pop("thumbnail_frame", None)
    updated["last_frame"] = updated["frame"] + max((stroke.frame_offset for stroke in strokes
                                                    if not stroke.erase), default=0)
    return updated


def merge_rows(rows, settings):
    ordered = sorted(rows, key=lambda row: row["frame"])
    start = ordered[0]["frame"]
    if any(right["frame"] - left.get("last_frame", left["frame"]) > 2
           for left, right in zip(ordered, ordered[1:])):
        raise ValueError("请选择相邻或只间隔一帧的候选")
    strokes = []
    for row in ordered:
        event = event_from_row(row)
        strokes.extend(replace(stroke, frame_offset=stroke.frame_offset + event.frame - start)
                       for stroke in event_strokes_for_view(event, settings))
    if len({stroke.frame_offset for stroke in strokes if not stroke.erase}) < 2:
        raise ValueError("请先为至少两个帧建立流星蒙版")
    merged = {**ordered[0], "accepted": True, "decision": "meteor",
              "score": max(row["score"] for row in ordered)}
    return row_with_strokes(merged, strokes)


def split_row(row, settings):
    event = event_from_row(row)
    strokes = event_strokes_for_view(event, settings)
    return [
        row_with_strokes({**row, "frame": event.frame + offset},
                         [replace(stroke, frame_offset=0) for stroke in strokes if stroke.frame_offset == offset])
        for offset in event_offsets(event, settings)
    ]


def retain_review(previous, detected):
    """Preserve edited events, including every frame occupied by a merged event."""
    protected = [deepcopy(row) for row in previous
                 if row.get("locked") or row.get("decision", "auto") != "auto" or
                 "strokes" in row or row.get("use_custom")]
    ranges = [(row["frame"], row.get("last_frame", row["frame"])) for row in protected]
    return sorted([*protected, *(row for row in detected if
                  not any(start <= row["frame"] <= end for start, end in ranges))],
                  key=lambda row: row["frame"])


def clean_reference(path, state, info=None):
    if not state["clean"] or state["input_mode"] != "clean":
        return None
    clean = Path(state["clean"])
    info = info or probe_video(path)
    reference = probe_video(clean)
    if (info.width, info.height, info.frames) != (reference.width, reference.height, reference.frames) or (
            abs(info.fps - reference.fps) > .01):
        raise ValueError("干净参考视频须与原片尺寸、帧率和帧数一致")
    return clean


def review_frame(source, info, frame, row, state, preview, occupied):
    """Use the same masks and residual formula for inspection and full export."""
    settings = resolve_settings(event_from_row(row), defaults(state))
    event = event_from_row(row)
    offset = frame - event.frame
    strokes = [stroke for stroke in event_strokes_for_view(event, settings)
               if stroke.frame_offset == offset]
    factor = min(1., 1440 / max(info.width, info.height))
    size = (max(1, round(info.width * factor)), max(1, round(info.height * factor)))
    scaled = replace(settings, mask_width=max(1, round(settings.mask_width * factor)),
                     mask_feather=round(settings.mask_feather * factor))
    mask = build_stroke_mask(
        [replace(stroke, width=max(1, round(stroke.width * factor)), feather=round(stroke.feather * factor))
         for stroke in strokes], *size, scaled)
    rgba = np.empty((*mask.shape, 4), dtype=np.uint8)
    rgba[..., :3] = (255, 58, 74)
    rgba[..., 3] = np.rint(mask * 110).astype(np.uint8)
    if preview == 0:
        return None, rgba

    target = read_video_frame(source, frame)
    clean = clean_reference(source, state, info)
    if clean is not None:
        background = read_video_frame(clean, frame)
    else:
        before = next((i for i in range(frame - 1, max(-1, frame - 5), -1) if i not in occupied),
                      max(0, frame - 1))
        after = next((i for i in range(frame + 1, min(info.frames, frame + 5)) if i not in occupied),
                     min(info.frames - 1, frame + 1))
        previous = read_video_frame(source, before)
        following = read_video_frame(source, after)
        background = ((previous.astype(np.uint16) + following.astype(np.uint16)) // 2).astype(np.uint8)
    layer = build_residual_layer(event, target, background, settings, offset)
    result = np.zeros_like(target) if preview == 1 else background.copy()
    if layer is not None:
        patch = result[layer.y0:layer.y1, layer.x0:layer.x1, :]
        base = 0 if preview == 1 else patch.astype(np.float32)
        patch[:] = np.clip(base + layer.residual * (4 if preview == 1 else 1), 0, 255)
    if factor < 1.:
        result = cv2.resize(result, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(result, cv2.COLOR_BGR2RGB), rgba
