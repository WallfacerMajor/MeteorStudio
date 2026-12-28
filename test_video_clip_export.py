"""Focused checks for user-selected meteor clip padding and collection overlap."""

import tempfile
import sys
import threading
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from video_clip_export import _run, clip_ranges, export_ranges, selected_clip_ranges
from video_intervals import partition_intervals
from video_meteor_core import probe_video


class ClipExportTests(unittest.TestCase):
    def test_padding_independent_and_collection(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 90))
            for index in range(150):
                writer.write(np.full((90, 160, 3), index, dtype=np.uint8))
            writer.release()
            info = probe_video(source)
            intervals = partition_intervals([(25, 30), (75, 80)], 150, 25)
            self.assertEqual(clip_ranges(intervals, info, 2, 2), [(0, 80), (25, 130)])
            self.assertEqual(clip_ranges(intervals, info, 2, 2, True), [(0, 130)])
            clips = export_ranges(source, Path(folder) / "clips", info, intervals, lambda *_: None,
                                  before_seconds=2, after_seconds=2)
            self.assertEqual(len(clips), 2)
            self.assertAlmostEqual(probe_video(clips[0]).duration, 80/25, delta=.1)
            self.assertAlmostEqual(probe_video(clips[1]).duration, 105/25, delta=.1)
            reel = export_ranges(source, Path(folder) / "reel", info, intervals, lambda *_: None,
                                 before_seconds=2, after_seconds=2, collection=True)
            self.assertEqual(len(reel), 1)
            self.assertAlmostEqual(probe_video(reel[0]).duration, 130/25, delta=.1)

    def test_padding_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 90))
            writer.write(np.zeros((90, 160, 3), dtype=np.uint8))
            writer.release()
            info = probe_video(source)
            intervals = partition_intervals([(0, 1)], 1, 25)
            with self.assertRaises(ValueError):
                clip_ranges(intervals, info, -1, 2)

    def test_cancel_stops_running_encoder_process(self):
        cancelled = threading.Event()
        threading.Timer(.2, cancelled.set).start()
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "已取消"):
            _run([sys.executable, "-c", "import time; time.sleep(10)"], lambda *_: None, 0, "test", cancelled)
        self.assertLess(time.monotonic() - started, 2.0)

    def test_nearby_merge_is_optional_and_uses_unpadded_gap(self):
        from video_meteor_core import VideoInfo
        info = VideoInfo(160, 90, 25, 200, 8, 0)
        raw = [(25, 30), (49, 54), (79, 84)]
        self.assertEqual(selected_clip_ranges(raw, info, 0, 0, True, 1), [(25, 54), (79, 84)])
        self.assertEqual(selected_clip_ranges(raw, info, 0, 0, False, 1), raw)
        # A 25-frame gap is exactly one second and remains separate.
        self.assertEqual(selected_clip_ranges([(25, 30), (55, 60)], info, 0, 0, True, 1),
                         [(25, 30), (55, 60)])
        # Padding overlaps, while independent clips still remain independent.
        self.assertEqual(selected_clip_ranges(raw[:2], info, 2, 2, False, 1), [(0, 80), (0, 104)])
        self.assertEqual(selected_clip_ranges(raw[:2], info, 2, 2, False, 1, True), [(0, 104)])
        # Simultaneous trajectories share an inseparable time range.
        self.assertEqual(selected_clip_ranges([(25, 40), (30, 45)], info, 0, 0, False, 1), [(25, 45)])


if __name__ == "__main__":
    unittest.main()
