"""Focused source-frame prefetch and order tests."""
from __future__ import annotations

import unittest
import time
from pathlib import Path

import numpy as np

from video_retime_prefetch import (
    RetimePrefetchCapture, required_source_indices, worth_prefetching,
)


class _Capture:
    def __init__(self, frames, fail_at=None):
        self.frames = frames
        self.at = 0
        self.fail_at = fail_at
        self.released = False
        self.reads = []
        self.grabs = []

    def isOpened(self):
        return True

    def grab(self):
        if self.at == self.fail_at or self.at >= len(self.frames):
            return False
        self.grabs.append(self.at)
        self.at += 1
        return True

    def read(self):
        if self.at == self.fail_at or self.at >= len(self.frames):
            return False, None
        self.reads.append(self.at)
        frame = self.frames[self.at]
        self.at += 1
        return True, frame.copy()

    def release(self):
        self.released = True


class PrefetchTests(unittest.TestCase):
    def test_only_sparse_source_sampling_prefetches(self):
        self.assertTrue(worth_prefetching(np.arange(0, 625, 40), 625))
        self.assertFalse(worth_prefetching(np.arange(0, 375, 4), 375))

    def test_required_frames_and_capture_order(self):
        positions = np.array([0.0, 3.25, 3.75, 10.0, 10.0, 18.5])
        needed = required_source_indices(positions, 20)
        self.assertEqual(needed, [0, 3, 4, 10, 18, 19])
        frames = [np.full((2, 3, 3), n, np.uint8) for n in range(20)]
        backend = _Capture(frames)
        adapter = RetimePrefetchCapture(Path("unused"), positions, 20,
                                         queue_frames=2,
                                         capture_factory=lambda *_: backend)
        try:
            observed = []
            for target in needed:
                while adapter.virtual_index + 1 < target:
                    self.assertTrue(adapter.grab())
                ok, frame = adapter.read()
                self.assertTrue(ok)
                observed.append(int(frame[0, 0, 0]))
            self.assertEqual(observed, needed)
            self.assertEqual(backend.reads, needed)
            self.assertEqual(len(backend.grabs), 20 - len(needed))
        finally:
            adapter.release()
        self.assertTrue(backend.released)

    def test_decoder_error_reaches_consumer(self):
        frames = [np.full((1, 1, 3), n, np.uint8) for n in range(8)]
        backend = _Capture(frames, fail_at=4)
        adapter = RetimePrefetchCapture(Path("unused"), np.array([0.0, 5.0]), 8,
                                         capture_factory=lambda *_: backend)
        try:
            self.assertTrue(adapter.read()[0])
            for _ in range(4):
                adapter.grab()
            with self.assertRaisesRegex(RuntimeError, "第 4 帧"):
                adapter.read()
        finally:
            adapter.release()
        self.assertTrue(backend.released)

    def test_retime_uses_native_capture_when_threaded_ffmpeg_cannot_open(self):
        frames = [np.full((1, 1, 3), n, np.uint8) for n in range(4)]
        native = _Capture(frames)
        unavailable = _Capture([])
        unavailable.isOpened = lambda: False
        calls = []

        def capture_factory(*args):
            calls.append(args)
            return unavailable if len(args) > 1 else native

        adapter = RetimePrefetchCapture(Path("unused"), np.array([0.0, 3.0]), 4,
                                         decoder_threads=2, capture_factory=capture_factory)
        try:
            self.assertEqual(int(adapter.read()[1][0, 0, 0]), 0)
            self.assertTrue(adapter.grab())
            self.assertTrue(adapter.grab())
            self.assertEqual(int(adapter.read()[1][0, 0, 0]), 3)
        finally:
            adapter.release()
        self.assertEqual([len(args) for args in calls], [3, 1])
        self.assertTrue(unavailable.released)
        self.assertTrue(native.released)

    def test_wait_callback_can_cancel_and_release_worker(self):
        class SlowCapture(_Capture):
            def grab(self):
                time.sleep(.08)
                return super().grab()

        frames = [np.zeros((1, 1, 3), np.uint8) for _ in range(16)]
        backend = SlowCapture(frames)
        adapter = RetimePrefetchCapture(
            Path("unused"), np.array([10.0]), 16,
            on_wait=lambda _index: (_ for _ in ()).throw(RuntimeError("任务已取消")),
            capture_factory=lambda *_: backend)
        try:
            for _ in range(10):
                adapter.grab()
            with self.assertRaisesRegex(RuntimeError, "任务已取消"):
                adapter.read()
        finally:
            adapter.release()
        self.assertTrue(backend.released)
        self.assertFalse(adapter._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
