"""Bounded, cancellable frame producer for the simultaneous meteor preview.

No Tk objects are used here. The export formulas and playback plan remain the
source of truth; only preview pixels are reduced to the display resolution.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from threading import Condition, Thread

import cv2
import numpy as np

from video_meteor_core import (EventClip, ResidualLayer, VideoInfo,
                               persistent_clip_layer, same_clip_frame, same_screen_frame)
from video_playback_plan import build_playback_plan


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
            result.append(ResidualLayer(layer.frame, x0, y0, x1, y1, residual,
                                        layer.settings, layer.source_offset))
        return result

    return [replace(clip, layers=resize(clip.layers),
                    native_removal_layers=(resize(clip.native_removal_layers)
                                           if clip.native_removal_layers is not None else None),
                    margin_layers=resize(clip.margin_layers) if clip.margin_layers is not None else None)
            for clip in clips]


class SameScreenPreview:
    """Demand-driven producer. `get` never blocks the Tk event loop."""

    def __init__(self, background: np.ndarray | None, clips: list[EventClip],
                 info: VideoInfo, retain_finished: bool, video: Path | None,
                 base_frame: int | None, suppressed_clips: list[EventClip] | None,
                 *, max_cache_bytes: int = 32 * 1024 * 1024,
                 overlay_offsets: dict[int, int] | None = None,
                 base_source_bounds: tuple[int, int] | None = None):
        self.fps = info.fps
        self.size = (max(1, round(info.width * min(1.0, 920 / info.width, 600 / info.height))),
                     max(1, round(info.height * min(1.0, 920 / info.width, 600 / info.height))))
        self._args = (background, clips, info, retain_finished, video, base_frame,
                      suppressed_clips, overlay_offsets, base_source_bounds)
        self._condition = Condition()
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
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
            return frame

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._args = None
            self._cache.clear()
            self._cache_bytes = 0
            self._condition.notify_all()
        # OpenCV may be inside a read; never block window destruction on it.
        self._thread.join(timeout=.2)

    def _store(self, index: int, frame: np.ndarray) -> None:
        with self._condition:
            if self._closed:
                return
            old = self._cache.pop(index, None)
            if old is not None:
                self._cache_bytes -= old.nbytes
            self._cache[index] = frame
            self._cache_bytes += frame.nbytes
            if self._wanted in self._cache:
                self._cache.move_to_end(self._wanted)
            while self._cache_bytes > self._max_cache_bytes and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
            self._condition.notify_all()

    def _run(self) -> None:
        capture = None
        try:
            if self._closed:
                return
            background, clips, info, retain, video, base_frame, suppressed, overlay_offsets, base_source_bounds = self._args
            size = self.size
            small_background = (cv2.resize(background, size, interpolation=cv2.INTER_AREA)
                                if background is not None else None)
            small_clips = _resize_clips(clips, info.width, info.height, size)
            small_suppressed = _resize_clips(suppressed or [], info.width, info.height, size)
            plan = build_playback_plan(info, small_clips, base_frame, small_suppressed,
                                       retain, overlay_offsets, base_source_bounds)
            # Release the full-resolution input layers as soon as the preview copy exists.
            self._args = None
            background = clips = suppressed = None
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
                    source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
                    frame = same_clip_frame(source, source_index, target, plan.onset,
                                            plan.base_clip, small_clips, plan.overlay_schedule,
                                            plan.natural_removal, retain, persistent)
                else:
                    frame = same_screen_frame(small_background, small_clips, target, info.fps,
                                              retain, persistent, plan.static_schedule)
                self._store(target, frame)
        except Exception as exc:
            with self._condition:
                if not self._closed:
                    self.error = ValueError(str(exc))
                self._condition.notify_all()
        finally:
            if capture is not None:
                capture.release()
