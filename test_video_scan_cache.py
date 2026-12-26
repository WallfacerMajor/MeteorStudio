"""Tk interaction check for repeated scan reuse and manual review persistence."""

import os
import tempfile
import time
import tkinter as tk
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_interval_workspace import VideoIntervalWindow
from video_meteor import VideoEvent, probe_video


class ScanCacheTests(unittest.TestCase):
    def test_repeated_scan_and_threshold_use_cached_events(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (160, 90))
            for _ in range(50):
                writer.write(np.zeros((90, 160, 3), np.uint8))
            writer.release()
            with patch.dict(os.environ, {"APPDATA": folder, "LOCALAPPDATA": folder}):
                root = tk.Tk()
                root.withdraw()
                window = VideoIntervalWindow(root)
            window.autosave_file = Path(folder) / "autosave.json"
            calls = []
            def fake_scan(path, ignore, progress, cancel, decode_mode="auto"):
                calls.append((path, ignore))
                event = VideoEvent(frame=20, score=60, lines=[[.2,.2,.7,.3]])
                event.last_frame, event.thumbnail_frame = 21, 20
                event.category, event.reason = "suspected", "weak trail"
                return probe_video(path), [event]
            def pump(condition):
                limit = time.monotonic() + 3
                while time.monotonic() < limit:
                    window.update()
                    if condition():
                        return
                    time.sleep(.01)
                self.fail("Tk scan did not complete")
            def click():
                window.update()
                button = window.scan_button
                button.event_generate("<ButtonPress-1>", x=5, y=5)
                button.event_generate("<ButtonRelease-1>", x=5, y=5)
                window.update()
            try:
                window.video_path.set(str(source))
                self.assertTrue(window.open_path())
                with patch("video_scan.scan_video", fake_scan):
                    click()
                    pump(lambda: window.scan_cache_key is not None and not window.busy)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(sum(x.kind == "meteor" for x in window.intervals), 1)
                    window.sensitivity.set(80)
                    pump(lambda: "重新筛选" in window.status.get())
                    self.assertEqual(sum(x.kind == "meteor" for x in window.intervals), 0)
                    window.sensitivity.set(50)
                    pump(lambda: sum(x.kind == "meteor" for x in window.intervals) == 1)
                    self.assertEqual(len(calls), 1)
                    window.candidate_filmstrip.set_selection(0, notify=True)
                    window._decide_candidate(False)
                    self.assertEqual(sum(x.kind == "meteor" for x in window.intervals), 0)
                    start = time.monotonic()
                    click()
                    pump(lambda: "复用识别结果" in window.status.get())
                    self.assertLess(time.monotonic() - start, 1)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(sum(x.kind == "meteor" for x in window.intervals), 0)
                    window.sensitivity.set(40)
                    pump(lambda: "重新筛选" in window.status.get())
                    self.assertEqual(sum(x.kind == "meteor" for x in window.intervals), 0)
                    before = source.stat().st_mtime_ns
                    os.utime(source, ns=(before + 1_000_000_000, before + 1_000_000_000))
                    click()
                    pump(lambda: len(calls) == 2 and not window.busy)
            finally:
                window._request_close()
                root.destroy()


if __name__ == "__main__":
    unittest.main()
