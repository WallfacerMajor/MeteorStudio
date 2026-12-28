"""Bounded next-wave inference scheduling with real screening events."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from background_tasks import CancellationToken
from meteor_screening_core import run_screening_analysis
from pretrained_detection import PretrainedTrails


class _SkyGroup:
    created = []

    def __init__(self, workers=1, max_pending_per_worker=2, max_pending=2):
        self.worker_count = workers
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.events = []
        self.tasks_completed = 0
        self.lock = threading.Lock()
        self.__class__.created.append(self)

    def start(self):
        pass

    def submit(self, rgb):
        index = int(rgb[0, 0, 0]) - 10
        self.events.append((index, time.perf_counter()))
        def run():
            time.sleep(.025)
            with self.lock:
                self.tasks_completed += 1
            return np.zeros(rgb.shape[:2], np.uint8)
        future = self.pool.submit(run)
        future.skyseg_status = {"requested": "CPU", "actual": "CPU",
                                "device_failure": False}
        return future

    def abort(self):
        self.pool.shutdown(wait=False, cancel_futures=True)

    def close(self, cancel=False):
        self.pool.shutdown(wait=True, cancel_futures=cancel)


class CrosswavePreflightTests(unittest.TestCase):
    def test_next_wave_is_bounded_unique_and_cancellation_stops_submission(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input"
            source.mkdir()
            for index in range(24):
                Image.fromarray(np.full((40, 64, 3), index + 10, np.uint8)).save(
                    source / f"frame_{index:03}.png")
            environment = {"APPDATA": str(root / "appdata"),
                           "LOCALAPPDATA": str(root / "localappdata"),
                           "METEOR_CACHE_DIR": str(root / "cache"),
                           "METEOR_CACHE_CONFIG": str(root / "settings.json"),
                           "METEOR_CACHE_DISABLE": "1",
                           "METEOR_DISABLE_PRETRAINED": "0"}
            def run(cancel_after=None, workers=3):
                _SkyGroup.created.clear()
                token = CancellationToken("crosswave", 1)
                events = []
                cancelled_at = []
                dml_lock = threading.Lock()
                def detect(*_args):
                    with dml_lock:
                        time.sleep(.01)
                        return PretrainedTrails()
                def emit(event):
                    if event[0] == "analysis_progress" and "首轮总进度" in event[4]:
                        events.append(("commit", time.perf_counter()))
                        if cancel_after and len(events) == cancel_after:
                            token.cancel()
                            cancelled_at.append(time.perf_counter())
                    elif event[0] in {"analysis_finished", "analysis_error"}:
                        events.append(event)
                with patch.dict(os.environ, environment), \
                     patch("meteor_screening_core.screening_worker_counts", return_value=(6, 3)), \
                     patch("meteor_screening_core.screening_sky_process_workers", return_value=workers), \
                     patch("meteor_screening_core.windows_available_commit_bytes", return_value=None), \
                     patch("pretrained_detection.configured", return_value=True), \
                     patch("pretrained_detection.sky_configured", return_value=True), \
                     patch("screening_inference_backend.requested_provider",
                           return_value="DmlExecutionProvider"), \
                     patch("screening_skyseg_process.SkySegProcessGroup", _SkyGroup), \
                     patch("screening_skyseg_process.SkySegProcessPool", _SkyGroup), \
                     patch("meteor_screening_core.ScreeningInferencePool.prepare",
                           autospec=True, side_effect=lambda pool: setattr(
                               pool, "backend", "DmlExecutionProvider")), \
                     patch("meteor_screening_core.ScreeningInferencePool.detect",
                           side_effect=detect), \
                     patch("meteor_screening_core.ScreeningInferencePool.release",
                           return_value=None):
                    run_screening_analysis(source, 1, str(source), token,
                                           "标准两阶段", None, emit, 16 << 20)
                self.assertFalse(any(event[0] == "analysis_error" for event in events))
                return _SkyGroup.created[0], events, cancelled_at

            pool, events, _ = run()
            self.assertEqual(len(pool.events), 24)
            self.assertEqual({index for index, _ in pool.events}, set(range(24)))
            self.assertEqual(pool.tasks_completed, 24)
            self.assertTrue(any(event[0] == "analysis_finished" for event in events))
            self.assertLess(next(t for index, t in pool.events if index == 6), events[5][1])
            pool, events, cancelled_at = run(cancel_after=5, workers=1)
            self.assertEqual(len(cancelled_at), 1)
            self.assertFalse(any(event[0] == "analysis_finished" for event in events))
            self.assertTrue(all(t <= cancelled_at[0] for _index, t in pool.events))
            pool, events, cancelled_at = run(cancel_after=5)
            self.assertEqual(len(cancelled_at), 1)
            self.assertFalse(any(event[0] == "analysis_finished" for event in events))
            self.assertTrue(all(t <= cancelled_at[0] for _index, t in pool.events))
            pool, events, _ = run(workers=1)
            self.assertEqual(len(pool.events), 24)
            self.assertEqual(pool.tasks_completed, 24)
            self.assertTrue(any(event[0] == "analysis_finished" for event in events))
            self.assertLess(next(t for index, t in pool.events if index == 6), events[5][1])


if __name__ == "__main__":
    unittest.main()
