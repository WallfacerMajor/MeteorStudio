"""Bounded source-frame images for Qt playback. Never used by export."""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Event
from time import monotonic

import psutil

from studio_qt.widgets.photo_canvas import photo_image


def display_frame_budget():
    memory = psutil.virtual_memory()
    return min(384 << 20, max(0, memory.available - (256 << 20)) // 16)


@dataclass(frozen=True)
class VideoSourceVersion:
    path: str
    stamp: tuple | None


def video_source_version(path, *, check_file=True):
    if not path:
        return None
    if not check_file:
        return VideoSourceVersion(path, None)
    try:
        status = Path(path).stat()
    except OSError:
        return None
    stamp = status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns, status.st_ctime_ns
    return VideoSourceVersion(path, stamp)


class DisplayFrameCache:
    """One source at a time. Store the actual QImage stride and allocation."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.byte_limit = self.bytes_used = self.frame_bytes = 0
        self._memory_checked = float("-inf")
        self._frames = OrderedDict()
        self._streaming = OrderedDict()
        self.hits = self.misses = 0

    def clear(self):
        self._frames.clear()
        self._streaming.clear()
        self.bytes_used = self.frame_bytes = 0

    def check_limit(self):
        if self.enabled and monotonic() - self._memory_checked >= 1.:
            self._memory_checked = monotonic()
            self.byte_limit = display_frame_budget()
            self._trim()

    def get(self, index, *, count=True):
        image = self._frames.get(index)
        if image is None:
            self.misses += int(count)
        else:
            self._frames.move_to_end(index)
            if index in self._streaming:
                self._streaming.move_to_end(index)
            self.hits += int(count)
        return image

    def contains(self, index):
        return index in self._frames

    def short_loop(self, bounds, fps):
        if not bounds or not self.frame_bytes:
            return False
        span = bounds[1] - bounds[0]
        return 0 < span <= fps * 8 and span * self.frame_bytes <= self.byte_limit * .85

    def put(self, index, image, *, protect=None, streaming=False):
        if not self.enabled:
            return
        self.check_limit()
        size = image.sizeInBytes()
        self.frame_bytes = max(self.frame_bytes, size)
        if size > self.byte_limit:
            return
        self._discard(index)
        self._frames[index] = image
        self.bytes_used += size
        if streaming:
            self._streaming[index] = None
            while len(self._streaming) > 12:
                self._discard(next(iter(self._streaming)))
        self._trim(protect)

    def _discard(self, index):
        self._streaming.pop(index, None)
        image = self._frames.pop(index, None)
        if image is not None:
            self.bytes_used -= image.sizeInBytes()

    def _trim(self, protect=None):
        while self.bytes_used > self.byte_limit:
            if protect:
                index = next((index for index in self._frames if not protect[0] <= index < protect[1]), None)
                if index is None:
                    protect = None
                    continue
            else:
                index = next(iter(self._frames))
            self._discard(index)


class DisplayFrameDecoder:
    """Own the persistent capture on the video's single decode worker."""

    def __init__(self):
        self.capture = self.version = None
        self.next_frame = -1
        self.closed = Event()
        self.reads = self.opens = 0

    def read(self, version, index):
        import cv2

        try:
            if self.closed.is_set():
                raise ValueError("播放解码已停止")
            if version.stamp is not None and video_source_version(version.path) != version:
                raise ValueError("原视频在读取时已替换")
            if self.capture is None or self.version != version:
                self.release()
                self.capture = cv2.VideoCapture(version.path)
                if not self.capture.isOpened():
                    raise ValueError("无法打开原视频")
                self.opens += 1
                self.version = version
                self.next_frame = 0
            if index != self.next_frame and not self.capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise ValueError(f"无法定位第 {index} 帧")
            self.reads += 1
            ok, frame = self.capture.read()
            if not ok:
                raise ValueError(f"无法读取第 {index} 帧")
            self.next_frame = index + 1
            factor = min(1., 1440 / max(frame.shape[:2]))
            if factor < 1.:
                frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
            return photo_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        except Exception:
            self.release()
            raise
        finally:
            if self.closed.is_set():
                self.release()

    def release(self):
        capture, self.capture = self.capture, None
        self.version = None
        self.next_frame = -1
        if capture is not None:
            capture.release()
