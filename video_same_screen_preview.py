"""Bounded, cancellable frame producer for the simultaneous meteor preview.

The live workflow matches source pixels before reducing the composed frame to
display size. Other workflows can prepare smaller layers for faster previews.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from math import isfinite, sqrt
from pathlib import Path
from threading import Condition, Thread

import cv2
import numpy as np

from video_meteor_core import (EventClip, ResidualLayer, VideoInfo,
                               persistent_clip_layer, same_clip_frame, same_screen_frame)
from video_playback_plan import build_playback_plan


@dataclass(frozen=True)
class PreviewTrackHit:
    """Candidate identity and painted light bounds in normalized image coordinates."""

    index: int
    kind: str
    bounds: tuple[float, float, float, float]
    distance: float = 0.
    anchor: tuple[float, float] | None = None


@dataclass(frozen=True)
class _Footprint:
    index: int
    kind: str
    x: int
    y: int
    mask: np.ndarray
    peak: tuple[int, int]

    @classmethod
    def from_signal(cls, index, kind, layer, signal):
        strength = np.max(signal, axis=2)
        active = np.uint8(strength >= 2)
        x, y, width, height = cv2.boundingRect(active)
        if not width or not height:
            return None
        _, _, _, (peak_x, peak_y) = cv2.minMaxLoc(strength)
        return cls(index, kind, layer.x0 + x, layer.y0 + y,
                   active[y:y + height, x:x + width].copy(), (layer.x0 + peak_x, layer.y0 + peak_y))

    def describe(self, width, height, distance=0.):
        h, w = self.mask.shape
        peak_x, peak_y = self.peak
        return PreviewTrackHit(self.index, self.kind, (self.x / width, self.y / height,
                               (self.x + w) / width, (self.y + h) / height), distance,
                               ((peak_x + .5) / width, (peak_y + .5) / height))

    def hit_distance(self, x, y, radius):
        h, w = self.mask.shape
        left = max(0, int(x - radius) - self.x)
        top = max(0, int(y - radius) - self.y)
        right = min(w, int(x + radius) - self.x + 1)
        bottom = min(h, int(y + radius) - self.y + 1)
        if left >= right or top >= bottom:
            return None
        ys, xs = self.mask[top:bottom, left:right].nonzero()
        if not len(xs):
            return None
        distance = sqrt(np.min((xs + left + self.x - x) ** 2 + (ys + top + self.y - y) ** 2))
        return distance if distance <= radius else None


class _LiveTrackFootprints:
    """Measure layer footprints where the actual renderer paints each frame."""

    def __init__(self, plan, clips, offsets):
        self.overlay_ids = {}
        self.native = {}
        offsets = offsets or {}
        for position, clip in enumerate(clips):
            if clip is plan.base_clip:
                self._add_native(clip, "base")
            elif (clip.native_removal_layers is not None and
                  clip.start_frame == plan.base_clip.start_frame + offsets.get(position, 0)):
                self._add_native(clip, "native")
            elif clip.track_index is not None:
                self.overlay_ids.update((id(layer), clip.track_index) for layer in
                                        (*clip.layers, *(clip.margin_layers or ())))
        for clip in plan.base_clip.preview_native_tracks:
            self._add_native(clip, "native")

    def _add_native(self, clip, kind):
        if clip.track_index is not None and clip.track_index >= 0:
            for layer in (*clip.layers, *(clip.margin_layers or ())):
                self.native.setdefault(layer.frame, []).append((clip.track_index, kind, layer))

    def render(self, source, source_index, output_index, plan, clips, retain, persistent):
        footprints = []

        def remember(index, kind, layer, signal):
            footprint = _Footprint.from_signal(index, kind, layer, signal)
            if footprint is not None:
                footprints.append(footprint)

        def original(background):
            for index, kind, layer in self.native.get(source_index, ()):
                region = np.s_[layer.y0:layer.y1, layer.x0:layer.x1]
                removed = cv2.subtract(source[region], background[region])
                remember(index, kind, layer, np.minimum(layer.residual - removed, background[region]))

        def inserted(layer, before, pixels):
            index = self.overlay_ids.get(id(layer))
            if index is not None:
                remember(index, "overlay", layer, cv2.subtract(pixels, before))

        pixels = same_clip_frame(source, source_index, output_index, plan.onset, plan.base_clip,
                                 clips, plan.overlay_schedule, plan.natural_removal, retain, persistent,
                                 observe_overlay=inserted, observe_background=original)
        return pixels, tuple(footprints)


def _resize_clips(clips: list[EventClip], width: int, height: int,
                  size: tuple[int, int]) -> list[EventClip]:
    def resize(layers: list[ResidualLayer]) -> list[ResidualLayer]:
        result = []
        for layer in layers:
            x0 = min(size[0] - 1, round(layer.x0 * size[0] / width))
            y0 = min(size[1] - 1, round(layer.y0 * size[1] / height))
            x1 = max(x0 + 1, min(size[0], round(layer.x1 * size[0] / width)))
            y1 = max(y0 + 1, min(size[1], round(layer.y1 * size[1] / height)))
            residual = cv2.resize(layer.residual, (x1 - x0, y1 - y0), interpolation=cv2.INTER_AREA)
            result.append(replace(layer, x0=x0, y0=y0, x1=x1, y1=y1, residual=residual))
        return result

    return [replace(clip, layers=resize(clip.layers),
                    native_removal_layers=(resize(clip.native_removal_layers)
                                           if clip.native_removal_layers is not None else None),
                    margin_layers=resize(clip.margin_layers) if clip.margin_layers is not None else None,
                    preview_native_tracks=tuple(_resize_clips(list(clip.preview_native_tracks), width, height, size)))
            for clip in clips]


class SameScreenPreview:
    """Demand-driven producer. `get` never waits for decoding or composition."""

    def __init__(self, background: np.ndarray | None, clips: list[EventClip],
                 info: VideoInfo, retain_finished: bool, video: Path | None,
                 base_frame: int | None, suppressed_clips: list[EventClip] | None,
                 *, max_cache_bytes: int = 32 * 1024 * 1024,
                 overlay_offsets: dict[int, int] | None = None,
                 base_source_bounds: tuple[int, int] | None = None,
                 composite_at_source_resolution: bool = False, track_hits: bool = False):
        self.fps = info.fps
        self.size = (max(1, round(info.width * min(1.0, 920 / info.width, 600 / info.height))),
                     max(1, round(info.height * min(1.0, 920 / info.width, 600 / info.height))))
        self._args = (background, clips, info, retain_finished, video, base_frame,
                      suppressed_clips, overlay_offsets, base_source_bounds)
        self._composite_at_source_resolution = composite_at_source_resolution
        self._track_hits = track_hits
        self._hit_size = (info.width, info.height) if composite_at_source_resolution else self.size
        self._condition = Condition()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._footprints: dict[int, tuple[_Footprint, ...]] = {}
        self._recent_hits: OrderedDict[int, tuple[_Footprint, ...]] = OrderedDict()
        self._cache_bytes = 0
        self._frame_bytes = self.size[0] * self.size[1] * 3
        self._max_cache_bytes = max(max_cache_bytes, self._frame_bytes)
        self._prefetch_slots = max(1, min(4, self._max_cache_bytes // self._frame_bytes))
        self._wanted = 0
        self._closed = False
        self.error: Exception | None = None
        # The exact length is known from the plan without preparing preview pixels.
        initial_plan = build_playback_plan(info, clips, base_frame, suppressed_clips,
                                           retain_finished, overlay_offsets, base_source_bounds)
        self.total = initial_plan.output_frames
        self.dynamic = initial_plan.base_clip is not None
        self._thread = Thread(target=self._run, name="same-screen-preview", daemon=True)
        self._thread.start()

    def request(self, index: int) -> None:
        with self._condition:
            self._wanted = index % self.total
            self._condition.notify_all()

    def get(self, index: int) -> np.ndarray | None:
        with self._condition:
            frame = self._cache.get(index)
            if frame is not None:
                self._cache.move_to_end(index)
                if index in self._footprints:
                    self._recent_hits[index] = self._footprints[index]
                    self._recent_hits.move_to_end(index)
                    while len(self._recent_hits) > 2:
                        self._recent_hits.popitem(last=False)
            return frame

    def hit_tracks(self, output_frame: int, x: float, y: float,
                   *, tolerance: float = .009) -> tuple[PreviewTrackHit, ...]:
        """Identify visible light at a painted output frame and normalized cursor."""
        if not 0 <= x <= 1 or not 0 <= y <= 1 or not isfinite(tolerance) or tolerance < 0:
            return ()
        width, height = self._hit_size
        scale = min(width, height)
        # Coordinates map image edges to 0/1 and pixel centers to half pixels.
        px = min(width - 1., max(0., x * width - .5))
        py = min(height - 1., max(0., y * height - .5))
        with self._condition:
            footprints = self._recent_hits.get(output_frame, self._footprints.get(output_frame, ()))
        hits = {}
        for footprint in footprints:
            distance = footprint.hit_distance(px, py, max(.5, tolerance * scale))
            if distance is None:
                continue
            hit = footprint.describe(width, height, distance / scale)
            if hit.index not in hits or hit.distance < hits[hit.index].distance:
                hits[hit.index] = hit
        return tuple(sorted(hits.values(), key=lambda hit: (hit.distance, hit.index)))

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._args = None
            self._cache.clear()
            self._footprints.clear()
            self._recent_hits.clear()
            self._cache_bytes = 0
            self._condition.notify_all()
        # OpenCV may be inside a read; never block window destruction on it.
        self._thread.join(timeout=.2)

    def _store(self, index: int, frame: np.ndarray, footprints=()) -> None:
        with self._condition:
            if self._closed:
                return
            old = self._cache.pop(index, None)
            if old is not None:
                self._cache_bytes -= old.nbytes + sum(item.mask.nbytes for item in self._footprints.pop(index, ()))
            self._cache[index] = frame
            if footprints:
                self._footprints[index] = footprints
            self._cache_bytes += frame.nbytes + sum(item.mask.nbytes for item in footprints)
            if self._wanted in self._cache:
                self._cache.move_to_end(self._wanted)
            while self._cache_bytes > self._max_cache_bytes and len(self._cache) > 1:
                discarded, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes + sum(item.mask.nbytes for item in self._footprints.pop(discarded, ()))
            self._condition.notify_all()

    def _run(self) -> None:
        capture = None
        try:
            with self._condition:
                if self._closed:
                    return
                arguments, self._args = self._args, None
            (background, clips, info, retain, video, base_frame, suppressed,
             overlay_offsets, base_source_bounds) = arguments
            arguments = None
            size = self.size
            source_size = (info.width, info.height)
            composite_size = source_size if self._composite_at_source_resolution else size
            if composite_size != source_size:
                background = (cv2.resize(background, composite_size, interpolation=cv2.INTER_AREA)
                              if background is not None else None)
                clips = _resize_clips(clips, *source_size, composite_size)
                suppressed = _resize_clips(suppressed or [], *source_size, composite_size)
            plan = build_playback_plan(info, clips, base_frame, suppressed,
                                       retain, overlay_offsets, base_source_bounds)
            track_reader = (_LiveTrackFootprints(plan, clips, overlay_offsets)
                            if plan.base_clip is not None and self._track_hits else None)
            persistent = ([persistent_clip_layer(clip) for clip in plan.persistent_order]
                          if retain else None)
            if plan.base_clip is not None:
                capture = cv2.VideoCapture(str(video))
                if not capture.isOpened():
                    raise ValueError(f"无法读取底片段：{video}")
            cursor = None
            while True:
                with self._condition:
                    if self._closed:
                        return
                    wanted = self._wanted
                    target = next((index for index in
                                   (wanted, *((wanted + offset) % self.total for offset in range(1, min(self._prefetch_slots, self.total))))
                                   if index not in self._cache), None)
                    if target is None:
                        self._condition.wait(timeout=.25)
                        continue
                footprints = ()
                if capture is not None:
                    source_index = plan.base_start + target
                    if cursor != source_index:
                        if capture.set(cv2.CAP_PROP_POS_FRAMES, source_index) is not True:
                            raise ValueError(f"底片段无法定位到第 {source_index} 帧")
                        if round(capture.get(cv2.CAP_PROP_POS_FRAMES)) != source_index:
                            raise ValueError(f"底片段定位结果与第 {source_index} 帧不符")
                    ok, source = capture.read()
                    if not ok:
                        raise ValueError(f"底片段第 {source_index} 帧解码失败")
                    cursor = source_index + 1
                    if composite_size != source_size:
                        source = cv2.resize(source, composite_size, interpolation=cv2.INTER_AREA)
                    if track_reader is not None:
                        frame, footprints = track_reader.render(source, source_index, target, plan, clips, retain, persistent)
                    else:
                        frame = same_clip_frame(source, source_index, target, plan.onset,
                                                plan.base_clip, clips, plan.overlay_schedule,
                                                plan.natural_removal, retain, persistent)
                else:
                    frame = same_screen_frame(background, clips, target, info.fps,
                                              retain, persistent, plan.static_schedule)
                if composite_size != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                self._store(target, frame, footprints)
        except Exception as exc:
            with self._condition:
                if not self._closed:
                    self.error = ValueError(str(exc))
                self._condition.notify_all()
        finally:
            if capture is not None:
                capture.release()
