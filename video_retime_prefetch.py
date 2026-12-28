"""Bounded source-frame prefetch for pure video retiming.

Only source frames that contribute output pixels are retrieved.  Skipped frames
are grabbed in one decoder thread while the caller blends and encodes output.
"""
from __future__ import annotations

import math
import queue
import threading
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


def open_video_capture(path: str, decoder_threads: int | None = None,
                       capture_factory=None):
    """Try thread-limited FFmpeg, allowing OpenCV's native backends as well."""
    factory = capture_factory if capture_factory is not None else cv2.VideoCapture
    if decoder_threads is not None:
        try:
            capture = factory(path, cv2.CAP_FFMPEG,
                              [cv2.CAP_PROP_N_THREADS, decoder_threads])
        except (TypeError, cv2.error):
            pass
        else:
            if capture.isOpened():
                return capture
            capture.release()
    return factory(path)


def required_source_indices(positions: np.ndarray, source_frames: int) -> list[int]:
    required: set[int] = set()
    for value in positions:
        first = math.floor(float(value))
        required.add(first)
        if float(value) - first > 1e-6:
            required.add(min(source_frames - 1, first + 1))
    return sorted(required)


def worth_prefetching(positions: np.ndarray, source_frames: int) -> bool:
    """Use decoder overlap only when measured skip density can pay for it.

    On real 4K A/B, a mixed interval gained no stable encoding throughput,
    while a 40x interval with <1/8 referenced frames consistently improved.
    """
    return len(required_source_indices(positions, source_frames)) * 8 <= source_frames


class RetimePrefetchCapture:
    """A VideoCapture-compatible grab/read adapter with a two-frame queue.

    The caller uses grab/read in the normal source order.  OpenCV owns its
    VideoCapture exclusively on the producer thread, never from the caller.
    """

    def __init__(self, path: Path, positions: np.ndarray, source_frames: int,
                 on_wait: Callable[[int], None] | None = None,
                 decoder_threads: int | None = None,
                 queue_frames: int = 2,
                 capture_factory: Callable[..., object] = cv2.VideoCapture):
        self.source_frames = source_frames
        self.required = required_source_indices(positions, source_frames)
        self.on_wait = on_wait
        self.output_index = 0
        self.virtual_index = -1
        self._queue: queue.Queue[tuple[int, np.ndarray]] = queue.Queue(maxsize=queue_frames)
        self._stop = threading.Event()
        self._done = threading.Event()
        self._error: BaseException | None = None
        self._path = str(path)
        self._capture_factory = capture_factory
        self._decoder_threads = decoder_threads
        self._thread = threading.Thread(target=self._produce, name="RetimeFramePrefetch", daemon=True)
        self._thread.start()

    def _produce(self) -> None:
        capture = None
        try:
            capture = open_video_capture(self._path, self._decoder_threads,
                                         self._capture_factory)
            if not capture.isOpened():
                raise RuntimeError(f"无法打开源视频：{self._path}")
            source_index = -1
            for needed in self.required:
                if self._stop.is_set():
                    break
                while source_index + 1 < needed:
                    if self._stop.is_set():
                        return
                    if not capture.grab():
                        raise RuntimeError(f"无法读取源视频第 {source_index + 1} 帧")
                    source_index += 1
                if self._stop.is_set():
                    break
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"无法读取源视频第 {source_index + 1} 帧")
                source_index += 1
                while not self._stop.is_set():
                    try:
                        self._queue.put((source_index, frame), timeout=.1)
                        break
                    except queue.Full:
                        continue
        except BaseException as exc:
            self._error = exc
        finally:
            if capture is not None:
                capture.release()
            self._done.set()

    def grab(self) -> bool:
        if self.virtual_index + 1 >= self.source_frames:
            return False
        self.virtual_index += 1
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.virtual_index + 1 >= self.source_frames:
            return False, None
        self.virtual_index += 1
        target = self.virtual_index
        while True:
            try:
                index, frame = self._queue.get(timeout=.2)
            except queue.Empty:
                if self._done.is_set():
                    if self._error is not None:
                        raise self._error
                    return False, None
                if self.on_wait is not None:
                    self.on_wait(self.output_index)
                continue
            if index != target:
                raise RuntimeError(f"预取源帧顺序错误：应为 {target}，收到 {index}")
            return True, frame

    def release(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


__all__ = ["RetimePrefetchCapture", "required_source_indices", "worth_prefetching"]
