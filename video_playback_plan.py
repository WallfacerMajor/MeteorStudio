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


def same_screen_schedule(clips: list[EventClip]) -> dict[int, list[ResidualLayer]]:
    schedule: dict[int, list[ResidualLayer]] = {}
    for clip in sorted(clips, key=lambda item: item.start_frame):
        first = min(layer.frame for layer in clip.layers)
        for layer in clip.layers:
            schedule.setdefault(layer.frame - first, []).append(layer)
    return schedule


def same_clip_bounds(info: VideoInfo, base_clip: EventClip,
                     clips: list[EventClip]) -> tuple[int, int, int]:
    """Use fps for half-second preroll and at least one second after onset."""
    first = min(layer.frame for layer in base_clip.layers)
    start = max(0, first - round(.5 * info.fps))
    longest = max(max(layer.frame for layer in clip.layers) -
                  min(layer.frame for layer in clip.layers) + 1 for clip in clips)
    end = min(info.frames, first + max(round(info.fps), longest))
    return start, end, first - start


def build_playback_plan(info: VideoInfo, clips: list[EventClip], base_clip_frame: int | None,
                        suppressed_clips: list[EventClip] | None = None,
                        retain_finished: bool = False) -> PlaybackPlan:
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
    start, end, onset = same_clip_bounds(info, base, clips)
    others = [clip for clip in clips if clip is not base]
    removal: dict[int, list[ResidualLayer]] = {}
    for clip in [*others, *(suppressed_clips or ())]:
        for layer in clip.layers:
            removal.setdefault(layer.frame, []).append(layer)
    return PlaybackPlan(
        end - start, base, start, end, onset, None,
        same_screen_schedule(others), removal, tuple([base, *others]),
    )
