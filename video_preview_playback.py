"""Bounded, sequential decoder for source and rendered interval preview.

The output sample positions come from the same ``source_positions`` function
used by ``render_video``.  Tk owns the UI clock and calls ``poll`` on its thread.
No video is written and at most two decoded source frames are retained.
"""

from __future__ import annotations

import bisect
import collections
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from video_intervals import VideoInterval, interval_output_frames, source_positions


class PreviewPlayback:
    """Play an interval project from an arbitrary source frame.

    ``poll()`` returns at most one frame per call so protected meteor frames are
    actually presented on separate Tk ticks.  Each tuple is
    ``(kind, payload, generation)``; consumers must ignore stale generations.
    """

    def __init__(self, source: str | Path, info: Any, max_width: int = 1280,
                 decoder_gate: Any | None = None):
        self.source = str(source)
        self.info = info
        self.max_width = max(1, int(max_width))
        self.decoder_gate = decoder_gate
        self._condition = threading.Condition()
        self._generation = 0
        self._closed = False
        self._playing = False
        self._mode = "source"
        self._current_source_frame = 0
        self._stop_source_frame: int | None = None
        self._positions: np.ndarray | None = None
        self._meteor_starts: list[int] = []
        self._meteor_ends: list[int] = []
        self._frames: collections.deque[tuple[dict, int, bool]] = collections.deque()
        self._statuses: collections.deque[tuple[dict, int]] = collections.deque(maxlen=4)
        self._stats = {"decoded": 0, "grabbed": 0, "emitted": 0, "dropped": 0,
                       "decode_seconds": 0.0}
        self._worker = threading.Thread(target=self._run, name="video-preview-playback",
                                        daemon=True)
        self._worker.start()

    @property
    def generation(self) -> int:
        with self._condition:
            return self._generation

    @property
    def is_playing(self) -> bool:
        with self._condition:
            return self._playing

    @property
    def mode(self) -> str:
        with self._condition:
            return self._mode

    @property
    def current_source_frame(self) -> int:
        with self._condition:
            return self._current_source_frame

    @property
    def stats(self) -> dict:
        with self._condition:
            return dict(self._stats)

    def _mapping(self, mode: str, intervals: list[VideoInterval] | None,
                 transition_seconds: float) -> tuple[np.ndarray | None, list[int], list[int]]:
        if mode not in ("source", "rendered"):
            raise ValueError("mode must be 'source' or 'rendered'")
        if mode == "source":
            meteors = [(int(item.start), int(item.end)) for item in (intervals or [])
                       if item.kind == "meteor"]
            return None, [start for start, _ in meteors], [end for _, end in meteors]
        if intervals is None:
            raise ValueError("rendered preview needs intervals")
        copies = [VideoInterval(int(item.start), int(item.end), item.kind, float(item.peak))
                  for item in intervals]
        positions = source_positions(copies, int(self.info.frames), float(self.info.fps),
                                     float(transition_seconds))
        starts, ends = [], []
        cursor = 0
        for item in copies:
            count = interval_output_frames(item, float(self.info.fps), float(transition_seconds))
            if item.kind == "meteor":
                starts.append(cursor)
                ends.append(cursor + count)
            cursor += count
        if cursor != len(positions):
            raise RuntimeError("preview interval mapping length mismatch")
        return positions, starts, ends

    def play(self, mode: str, source_frame: int, intervals: list[VideoInterval] | None,
             transition_seconds: float, fps_out: float | None = None,
             stop_source_frame: int | None = None) -> int:
        if fps_out is not None and not math.isclose(float(fps_out), float(self.info.fps),
                                                   rel_tol=1e-6):
            raise ValueError("preview output fps must match the source and export fps")
        positions, starts, ends = self._mapping(mode, intervals, transition_seconds)
        start = max(0, min(int(self.info.frames) - 1, int(source_frame)))
        stop = None if stop_source_frame is None else min(int(self.info.frames),
                                                        int(stop_source_frame))
        if stop is not None and stop <= start:
            raise ValueError("preview stop_source_frame must be after source_frame")
        with self._condition:
            if self._closed:
                raise RuntimeError("preview playback is closed")
            self._generation += 1
            self._mode = mode
            self._playing = True
            self._current_source_frame = start
            self._stop_source_frame = stop
            self._positions = positions
            self._meteor_starts, self._meteor_ends = starts, ends
            self._frames.clear()
            self._statuses.clear()
            self._stats = {"decoded": 0, "grabbed": 0, "emitted": 0, "dropped": 0,
                           "decode_seconds": 0.0}
            generation = self._generation
            self._statuses.append(({"state": "playing", "message": "正在播放", "dropped": 0},
                                   generation))
            self._condition.notify_all()
            return generation

    def pause(self) -> int:
        with self._condition:
            self._generation += 1
            self._playing = False
            self._frames.clear()
            self._statuses.clear()
            generation = self._generation
            self._statuses.append(({"state": "paused", "message": "已暂停",
                                    "dropped": self._stats["dropped"]}, generation))
            self._condition.notify_all()
            return generation

    def seek(self, source_frame: int) -> int:
        with self._condition:
            mode, playing = self._mode, self._playing
            positions = self._positions
            starts, ends = self._meteor_starts[:], self._meteor_ends[:]
            self._generation += 1
            self._frames.clear()
            self._statuses.clear()
            self._current_source_frame = max(0, min(int(self.info.frames) - 1,
                                                     int(source_frame)))
            self._positions = positions
            self._meteor_starts, self._meteor_ends = starts, ends
            self._playing = playing
            generation = self._generation
            if playing:
                self._statuses.append(({"state": "playing", "message": "已跳转",
                                        "dropped": self._stats["dropped"]}, generation))
            self._condition.notify_all()
            return generation

    def update_mapping(self, intervals: list[VideoInterval],
                       transition_seconds: float) -> int:
        with self._condition:
            mode = self._mode
        positions, starts, ends = self._mapping(mode, intervals, transition_seconds)
        with self._condition:
            self._generation += 1
            self._frames.clear()
            self._statuses.clear()
            self._positions = positions
            self._meteor_starts, self._meteor_ends = starts, ends
            generation = self._generation
            if self._playing:
                self._statuses.append(({"state": "playing", "message": "参数已更新",
                                        "dropped": self._stats["dropped"]}, generation))
            self._condition.notify_all()
            return generation

    def poll(self) -> list[tuple[str, dict, int]]:
        """Nonblocking. Deliver one video frame per Tk tick, then final state."""
        result: list[tuple[str, dict, int]] = []
        with self._condition:
            while self._statuses and self._statuses[0][1] != self._generation:
                self._statuses.popleft()
            while self._frames and self._frames[0][1] != self._generation:
                self._frames.popleft()
            while self._statuses and self._statuses[0][0]["state"] not in ("ended",):
                payload, generation = self._statuses.popleft()
                result.append(("status", payload, generation))
            if self._frames:
                payload, generation, _protected = self._frames.popleft()
                self._current_source_frame = int(payload["source_frame"])
                result.append(("frame", payload, generation))
                self._condition.notify_all()
            if not self._frames and self._statuses:
                payload, generation = self._statuses.popleft()
                result.append(("status", payload, generation))
        return result

    def close(self) -> None:
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._generation += 1
            self._playing = False
            self._frames.clear()
            self._statuses.clear()
            self._condition.notify_all()
        self._worker.join(timeout=2.0)

    def _alive(self, generation: int) -> bool:
        with self._condition:
            return not self._closed and self._playing and self._generation == generation

    def _is_meteor(self, output_index: int, starts: list[int], ends: list[int]) -> bool:
        pos = bisect.bisect_right(starts, output_index) - 1
        return pos >= 0 and output_index < ends[pos]

    def _next_meteor(self, output_index: int, starts: list[int]) -> int | None:
        pos = bisect.bisect_left(starts, output_index)
        return starts[pos] if pos < len(starts) else None

    def _run(self) -> None:
        active_generation = -1
        while True:
            with self._condition:
                while not self._closed and (not self._playing or
                                            self._generation == active_generation):
                    self._condition.wait()
                if self._closed:
                    return
                generation = self._generation
                active_generation = generation
                mode = self._mode
                source_frame = self._current_source_frame
                stop_source_frame = self._stop_source_frame
                positions = self._positions
                starts, ends = self._meteor_starts[:], self._meteor_ends[:]
            acquired = False
            try:
                if self.decoder_gate is not None:
                    while self._alive(generation):
                        if self.decoder_gate.acquire(timeout=.05):
                            acquired = True
                            break
                    if not acquired:
                        continue
                if self._alive(generation):
                    # The gate covers capture construction, all reads, and
                    # capture.release() in _play_generation's finally block.
                    self._play_generation(generation, mode, source_frame,
                                          positions, starts, ends, stop_source_frame)
            finally:
                if acquired:
                    self.decoder_gate.release()

    def _play_generation(self, generation: int, mode: str, source_frame: int,
                         positions: np.ndarray | None, starts: list[int], ends: list[int],
                         stop_source_frame: int | None) -> None:
        total = int(self.info.frames) if mode == "source" else len(positions)
        if stop_source_frame is not None:
            total = min(total, stop_source_frame if mode == "source" else
                        int(np.searchsorted(positions, stop_source_frame, side="left")))
        first_output = (source_frame if mode == "source" else
                        int(np.searchsorted(positions, source_frame, side="left")))
        if first_output >= total:
            self._end(generation)
            return
        first_position = float(first_output if mode == "source" else positions[first_output])
        first_source = math.floor(first_position)
        try:
            capture = cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                       [cv2.CAP_PROP_N_THREADS,
                                        min(16, os.cpu_count() or 4)])
        except (TypeError, cv2.error):
            capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            capture.release()
            capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            self._error(generation, "无法打开视频预览解码器")
            return
        capture.set(cv2.CAP_PROP_POS_FRAMES, first_source)
        last_grabbed = first_source - 1
        cache: dict[int, np.ndarray] = {}

        def read_source(index: int):
            nonlocal last_grabbed
            if index in cache:
                return cache[index]
            while last_grabbed < index:
                if not self._alive(generation):
                    return None
                if not capture.grab():
                    raise RuntimeError(f"源视频在第 {last_grabbed + 1} 帧提前结束")
                last_grabbed += 1
                with self._condition:
                    self._stats["grabbed"] += 1
                if last_grabbed == index:
                    ok, image = capture.retrieve()
                    if not ok:
                        raise RuntimeError(f"无法解码源视频第 {index} 帧")
                    cache[index] = image
                    with self._condition:
                        self._stats["decoded"] += 1
                    for old in tuple(cache):
                        if old < index - 1:
                            del cache[old]
            return cache.get(index)

        output_index = first_output
        started = time.monotonic()
        fps = float(self.info.fps)
        opening_protected_end = min(total, first_output + max(5, round(fps * .2)))
        meteor_clock: tuple[int, float] | None = None
        last_protected_emit: float | None = None
        try:
            while output_index < total and self._alive(generation):
                protected = (output_index < opening_protected_end or
                             self._is_meteor(output_index, starts, ends))
                if not protected:
                    meteor_clock = None
                    last_protected_emit = None
                elapsed = time.monotonic() - started
                expected = first_output + int(elapsed * fps)
                if expected > output_index + 1 and not protected:
                    ahead = min(total - 1, expected)
                    next_meteor = self._next_meteor(output_index, starts)
                    if next_meteor is not None:
                        ahead = min(ahead, next_meteor)
                    if ahead > output_index:
                        with self._condition:
                            self._stats["dropped"] += ahead - output_index
                        output_index = ahead
                        protected = (output_index < opening_protected_end or
                                     self._is_meteor(output_index, starts, ends))
                deadline = started + (output_index - first_output) / fps
                if protected:
                    # Rebase the meteor clock after an 8x gap falls behind.
                    # Absolute deadlines avoid accumulating Windows timer
                    # rounding at every frame, with a minimum visible spacing.
                    if meteor_clock is None:
                        meteor_clock = (output_index, max(deadline, time.monotonic()))
                    deadline = meteor_clock[1] + (output_index - meteor_clock[0]) / fps
                    if last_protected_emit is not None:
                        deadline = max(deadline, last_protected_emit + .03)
                position = float(output_index if mode == "source" else positions[output_index])
                lower = math.floor(position)
                blend = position - lower
                upper = min(int(self.info.frames) - 1, lower + 1)
                decode_started = time.monotonic()
                first = read_source(lower)
                if first is None:
                    break
                if blend > 1e-6:
                    second = read_source(upper)
                    if second is None:
                        break
                    frame = cv2.addWeighted(first, 1.0 - blend, second, blend, 0.0)
                else:
                    frame = first
                scale = min(1.0, self.max_width / max(frame.shape[1], frame.shape[0]))
                if scale < 1.0:
                    frame = cv2.resize(frame, (round(frame.shape[1] * scale),
                                               round(frame.shape[0] * scale)),
                                       interpolation=cv2.INTER_AREA)
                decode_ms = (time.monotonic() - decode_started) * 1000.0
                payload = {"image": frame, "source_position": position,
                           "source_frame": lower, "output_index": output_index,
                           "presented_at": time.monotonic(), "decode_ms": decode_ms}
                while self._alive(generation):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    # On Windows, Condition.wait can round a 40 ms cadence to
                    # the 15.6 ms system tick. Python sleep uses a precise
                    # waitable timer, while the short cap keeps seek prompt.
                    time.sleep(min(remaining, .02))
                payload["presented_at"] = time.monotonic()
                if not self._enqueue_frame(payload, generation, protected):
                    break
                if output_index == first_output:
                    # Opening/seek/decode latency occurs before playback has
                    # visibly begun.  Do not make the next tick chase time
                    # that elapsed while producing the first source frame.
                    started = time.monotonic()
                if protected:
                    last_protected_emit = time.monotonic()
                with self._condition:
                    self._stats["decode_seconds"] += decode_ms / 1000.0
                output_index += 1
            if output_index >= total and self._alive(generation):
                self._end(generation)
        except Exception as exc:
            self._error(generation, str(exc))
        finally:
            capture.release()

    def _enqueue_frame(self, payload: dict, generation: int, protected: bool) -> bool:
        with self._condition:
            while len(self._frames) >= 2:
                if not self._playing or self._generation != generation or self._closed:
                    return False
                if protected or self._frames[0][2]:
                    self._condition.wait(timeout=.04)
                else:
                    self._frames.popleft()
                    self._stats["dropped"] += 1
            if not self._playing or self._generation != generation or self._closed:
                return False
            self._frames.append((payload, generation, protected))
            self._stats["emitted"] += 1
            return True

    def _end(self, generation: int) -> None:
        with self._condition:
            if not self._closed and self._generation == generation:
                self._playing = False
                self._statuses.append(({"state": "ended", "message": "播放结束",
                                        "dropped": self._stats["dropped"]}, generation))
                self._condition.notify_all()

    def _error(self, generation: int, message: str) -> None:
        with self._condition:
            if not self._closed and self._generation == generation:
                self._playing = False
                self._frames.clear()
                self._statuses.append(({"state": "error", "message": message,
                                        "dropped": self._stats["dropped"]}, generation))
                self._condition.notify_all()
