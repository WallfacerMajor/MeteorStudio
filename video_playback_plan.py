"""Pure timing and layer indexing for simultaneous meteor playback.

The returned plan contains references to the caller's immutable clip snapshot;
it never reads a video, creates a Tk widget, or changes a source frame.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from video_meteor_core import EventClip, ResidualLayer, VideoInfo


@dataclass(frozen=True)
class PlaybackPlan:
    """Frame ranges are [start, end); onset is relative to the output clip."""
    output_frames: int
    base_clip: EventClip | None
    base_start: int
    base_end: int
    onset: int
    static_schedule: dict[int, list[ResidualLayer]] | None
    overlay_schedule: dict[int, list[ResidualLayer]] | None
    natural_removal: dict[int, list[ResidualLayer]]
    persistent_order: tuple[EventClip, ...]


def same_screen_duration(clips: list[EventClip], fps: float) -> int:
    """Preserve the longest source-frame span, then add one clean second."""
    if not clips:
        return max(1, round(fps))
    return max(max(layer.frame for layer in clip.layers) -
               min(layer.frame for layer in clip.layers) + 1 for clip in clips) + max(1, round(fps))


def same_screen_schedule(clips: list[EventClip],
                         offsets: dict[int, int] | None = None, *,
                         margin_bounds: tuple[int, int] | None = None,
                         native_bounds: tuple[int, int] | None = None) -> dict[int, list[ResidualLayer]]:
    schedule: dict[int, list[ResidualLayer]] = {}
    for clip_index, clip in sorted(enumerate(clips), key=lambda item: item[1].start_frame):
        first = min(layer.frame for layer in clip.layers)
        offset = (offsets or {}).get(clip_index, 0)
        for layer in clip.layers:
            age = layer.frame - first + offset
            if margin_bounds is None or margin_bounds[0] <= age < margin_bounds[1]:
                schedule.setdefault(age, []).append(layer)
        if margin_bounds is not None:
            for layer in getattr(clip, "margin_layers", None) or ():
                age = layer.frame - first + offset
                already_native = native_bounds is not None and native_bounds[0] <= layer.frame < native_bounds[1]
                if margin_bounds[0] <= age < margin_bounds[1] and not already_native:
                    schedule.setdefault(age, []).append(layer)
    return schedule


def same_clip_bounds(info: VideoInfo, base_clip: EventClip,
                     clips: list[EventClip], required_span: int | None = None) -> tuple[int, int, int]:
    """Use fps for half-second preroll and at least one second after onset."""
    first = min(layer.frame for layer in base_clip.layers)
    start = max(0, first - round(.5 * info.fps))
    longest = max(max(layer.frame for layer in clip.layers) -
                  min(layer.frame for layer in clip.layers) + 1 for clip in clips)
    end = min(info.frames, first + max(round(info.fps), required_span or longest))
    return start, end, first - start


def build_playback_plan(info: VideoInfo, clips: list[EventClip], base_clip_frame: int | None,
                        suppressed_clips: list[EventClip] | None = None,
                        retain_finished: bool = False,
                        overlay_offsets: dict[int, int] | None = None,
                        base_source_bounds: tuple[int, int] | None = None) -> PlaybackPlan:
    if not clips:
        raise ValueError("没有可播放的流星亮度层")
    base = next((clip for clip in clips if clip.start_frame == base_clip_frame), None)
    if base_clip_frame is not None and base is None:
        raise ValueError("选定的底片段没有可用流星源帧")
    if base is None:
        return PlaybackPlan(
            same_screen_duration(clips, info.fps), None, 0, 0, 0,
            same_screen_schedule(clips) if not retain_finished else None,
            None, {}, tuple(sorted(clips, key=lambda clip: clip.start_frame)),
        )
    offsets = overlay_offsets or {}
    required_span = max(max(layer.frame for layer in clip.layers) - min(layer.frame for layer in clip.layers) + 1 +
                        (offsets.get(index, 0) if clip is not base else 0)
                        for index, clip in enumerate(clips)
                        if clip is base or not getattr(clip, "allow_boundary_clip", False))
    start, end, onset = same_clip_bounds(info, base, clips, required_span)
    if base_source_bounds is not None:
        start, end = base_source_bounds
        first = min(layer.frame for layer in base.layers)
        if not 0 <= start <= first < end <= info.frames or end - first < required_span:
            raise ValueError("背景片段范围不足，无法播完所选流星")
        onset = first - start
    others = [(index, clip) for index, clip in enumerate(clips) if clip is not base]
    # A live overlay scheduled at its own source time is already in the
    # base footage. Keep the camera pixels and skip both removal and insertion.
    relocated = [(index, clip) for index, clip in others
                 if getattr(clip, "native_removal_layers", None) is None or clip.start_frame !=
                 base.start_frame + offsets.get(index, 0)]
    removal: dict[int, list[ResidualLayer]] = {}
    for clip in [*(clip for _, clip in relocated), *(suppressed_clips or ())]:
        native = getattr(clip, "native_removal_layers", None)
        layers = clip.layers if native is None else native
        for layer in layers:
            removal.setdefault(layer.frame, []).append(layer)
    return PlaybackPlan(
        end - start, base, start, end, onset, None,
        same_screen_schedule([clip for _, clip in relocated],
                             {position: offsets.get(index, 0) for position, (index, _) in enumerate(relocated)},
                             margin_bounds=(-onset, end - start - onset), native_bounds=(start, end)),
        removal, tuple([base, *(clip for _, clip in others)]),
    )
