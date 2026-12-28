"""Keep independent review windows on the same OpenCV decoder when safe."""

from __future__ import annotations

from bisect import bisect_right

import cv2

from video_keyframes import verified_sequential_keyframes
from video_meteor_core import VideoInfo, ffprobe_executable


_MAX_TIMELINE_BYTES = 1024 * 1024 * 1024
_MAX_TIMELINE_FRAMES = 18000
_MAX_FRAME_SKIP = 120


class ReviewWindowCursor:
    def __init__(self, capture: cv2.VideoCapture, path, info: VideoInfo):
        self.capture = capture
        self.path = path
        self.info = info
        self.next_frame: int | None = None
        self._keyframes: tuple[int, ...] = ()
        try:
            small_source = (info.frames <= _MAX_TIMELINE_FRAMES and
                            path.stat().st_size <= _MAX_TIMELINE_BYTES and
                            capture.getBackendName() == "FFMPEG")
        except (OSError, AttributeError, cv2.error):
            small_source = False
        self._sequential: bool | None = None if small_source else False
        if small_source and capture.get(cv2.CAP_PROP_POS_FRAMES) == 0:
            self.next_frame = 0

    @property
    def may_reuse(self) -> bool:
        return self._sequential is not False

    def can_reuse(self) -> bool:
        if self.next_frame is None:
            return False
        if self._sequential is None:
            keyframes = verified_sequential_keyframes(ffprobe_executable(), self.path, self.info)
            self._sequential = keyframes is not None
            self._keyframes = keyframes if keyframes is not None else ()
        return (self._sequential and
                self.capture.get(cv2.CAP_PROP_POS_FRAMES) == self.next_frame)

    def advance_to(self, frame: int, check_cancel=None) -> bool:
        """Avoid a seek when it would decode the same GOP again."""
        if self.next_frame is None:
            return False
        gap = frame - self.next_frame
        if not 0 <= gap <= _MAX_FRAME_SKIP or not self.can_reuse():
            return False
        # For a larger gap, seek if there's a later keyframe in the gap.
        # Grabbing depacketizes and decodes, but never converts to BGR.
        key_index = bisect_right(self._keyframes, frame) - 1
        if gap > 4 and (key_index < 0 or self._keyframes[key_index] > self.next_frame):
            return False
        while self.next_frame < frame:
            if check_cancel is not None:
                check_cancel()
            if not self.capture.grab():
                self.next_frame = None
                return False
            self.next_frame += 1
        return self.capture.get(cv2.CAP_PROP_POS_FRAMES) == frame

    def seek(self, frame: int) -> bool:
        ok = self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame)
        self.next_frame = frame if ok else None
        return bool(ok)

    def read(self, output=None):
        ok, frame = self.capture.read() if output is None else self.capture.read(output)
        if not ok:
            self.next_frame = None
        elif self.next_frame is not None:
            self.next_frame += 1
        return ok, frame
