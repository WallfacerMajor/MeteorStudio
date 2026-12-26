"""Bounded JPEG SkySeg child selection and fallback without a model runtime."""
from __future__ import annotations

import os
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from background_tasks import CancellationToken
from meteor_screening_core import run_screening_analysis, screening_sky_process_workers
from pretrained_detection import PretrainedTrails
from screening_skyseg_process import SkySegProcessGroup


class _FakeSkyPool:
    created = []
    fail_one = False

    def __init__(self, max_pending=2):
        self.max_pending = max_pending
        self.started = self.closed = self.aborted = False
        self.tasks_completed = 0
        self.failed = None
        self.__class__.created.append(self)

    def start(self):
        self.started = True

    def submit(self, rgb):
        self.start()
        future = Future()
        if self.fail_one and int(rgb[0, 0, 0]) == 6:
            future.set_exception(RuntimeError("injected child failure"))
        else:
            future.skyseg_status = {"requested": "CPU", "actual": "CPU",
                                    "device_failure": False}
            future.set_result(np.zeros(rgb.shape[:2], np.uint8))
            self.tasks_completed += 1
        return future

    def abort(self):
        self.aborted = True

    def close(self, cancel=False):
        self.closed = True
        if cancel:
            self.abort()


class ScreeningSkyProcessSelectionTests(unittest.TestCase):
    def test_worker_budget_and_independent_future_status(self):
        self.assertEqual(screening_sky_process_workers(23, 9 << 30), 0)
        self.assertEqual(screening_sky_process_workers(24, 3 << 30), 1)
        self.assertEqual(screening_sky_process_workers(96, 4 << 30), 2)
        self.assertEqual(screening_sky_process_workers(512, 6 << 30), 2)
        self.assertEqual(screening_sky_process_workers(512, 7 << 30), 3)
        self.assertEqual(screening_sky_process_workers(
            48, 11 << 30, raw_frames=48, decode_workers=8), 2)
        self.assertEqual(screening_sky_process_workers(
            48, 10 << 30, raw_frames=48, decode_workers=8), 1)
        self.assertEqual(screening_sky_process_workers(
            48, 43 << 28, raw_frames=48, decode_workers=8), 2)
        self.assertEqual(screening_sky_process_workers(
            48, 12 << 30, raw_frames=16, decode_workers=8), 2)
        self.assertEqual(screening_sky_process_workers(
            512, 11 << 30, raw_frames=512, decode_workers=8), 2)
        self.assertEqual(screening_sky_process_workers(
            512, 12 << 30, raw_frames=512, decode_workers=8), 3)
        _FakeSkyPool.created.clear()
        with patch("screening_skyseg_process.SkySegProcessPool", _FakeSkyPool):
            group = SkySegProcessGroup(2, max_pending_per_worker=4)
            futures = [group.submit(np.full((8, 8, 3), index, np.uint8))
                       for index in range(1, 9)]
            self.assertEqual(group.worker_count, 2)
            self.assertEqual(len(_FakeSkyPool.created), 2)
            self.assertEqual([int(future.result()[0, 0]) for future in futures], [0] * 8)
            self.assertTrue(all(future.skyseg_status["actual"] == "CPU" for future in futures))
            self.assertEqual(group.tasks_completed, 8)
            self.assertEqual(sum(pool.tasks_completed for pool in _FakeSkyPool.created), 8)
            group.close()
            self.assertTrue(all(pool.closed for pool in _FakeSkyPool.created))

    def test_large_jpeg_remainder_uses_bounded_child_and_recovers_one_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input"
            source.mkdir()
            for index in range(24):
                Image.fromarray(np.full((48, 72, 3), index + 1, np.uint8)).save(
                    source / f"frame_{index:03}.png")
            environment = {"APPDATA": str(root / "appdata"),
                           "LOCALAPPDATA": str(root / "localappdata"),
                           "METEOR_CACHE_DIR": str(root / "cache"),
                           "METEOR_CACHE_CONFIG": str(root / "settings.json"),
                           "METEOR_CACHE_DISABLE": "1", "METEOR_DISABLE_PRETRAINED": "0"}
            def run(fail, cancel=False, cache_enabled=False):
                _FakeSkyPool.created.clear()
                _FakeSkyPool.fail_one = fail
                events = []
                token = CancellationToken("pool", 1)
                def emit(event):
                    events.append(event)
                    if cancel and event[0] == "analysis_progress" and "总进度" in event[4]:
                        token.cancel()
                settings = {**environment,
                            "METEOR_CACHE_DISABLE": "0" if cache_enabled else "1",
                            "METEOR_CACHE_MIN_FREE_GB": "0"}
                with patch.dict(os.environ, settings), \
                     patch("pretrained_detection.configured", return_value=True), \
                     patch("pretrained_detection.sky_configured", return_value=True), \
                     patch("pretrained_detection.detection_sky_mask", return_value=None), \
                     patch("pretrained_detection.skyseg_last_call_status",
                           return_value={"requested": "CPU", "actual": "CPU", "device_failure": False}), \
                     patch("screening_inference_backend.requested_provider",
                           return_value="DmlExecutionProvider"), \
                     patch("meteor_screening_core.ScreeningInferencePool.prepare",
                           autospec=True, side_effect=lambda pool: setattr(
                               pool, "backend", "DmlExecutionProvider")), \
                     patch("meteor_screening_core.screening_worker_counts", return_value=(4, 1)), \
                     patch("meteor_screening_core.windows_available_commit_bytes", return_value=None), \
                     patch("meteor_screening_core.psutil.virtual_memory") as memory, \
                     patch("screening_skyseg_process.SkySegProcessPool", _FakeSkyPool), \
                     patch("meteor_screening_core.ScreeningInferencePool.detect",
                           side_effect=lambda *_args: PretrainedTrails()), \
                     patch("meteor_composer_core.detect_trails", return_value=([], 0)):
                    memory.return_value.available = 8 << 30
                    memory.return_value.total = 16 << 30
                    run_screening_analysis(source, 1, str(source), token,
                                           "快速预筛", None, emit, 16 << 20)
                errors = [event for event in events if event[0] == "analysis_error"]
                self.assertFalse(errors, errors)
                if cancel:
                    self.assertFalse(any(event[0] == "analysis_finished" for event in events))
                    return None
                return next(event for event in events if event[0] == "analysis_finished")

            normal = run(False)
            self.assertEqual(len(_FakeSkyPool.created), 1)
            self.assertEqual(_FakeSkyPool.created[0].max_pending, 2)
            self.assertTrue(_FakeSkyPool.created[0].started)
            self.assertTrue(_FakeSkyPool.created[0].closed)
            self.assertEqual(normal[6]["incremental_cache"]["sky_process_jobs"], 24)
            failed = run(True)
            self.assertEqual(failed[6]["incremental_cache"]["sky_process_jobs"], 23)
            self.assertEqual([item.path for item in normal[3]], [item.path for item in failed[3]])
            self.assertEqual(len(_FakeSkyPool.created), 1)
            self.assertTrue(_FakeSkyPool.created[0].closed)
            run(False, cancel=True)
            self.assertTrue(_FakeSkyPool.created[0].aborted)
            self.assertTrue(_FakeSkyPool.created[0].closed)
            run(False, cache_enabled=True)
            warm = run(False, cache_enabled=True)
            self.assertEqual(_FakeSkyPool.created, [])
            self.assertEqual(warm[6]["incremental_cache"]["first_pass_hits"], 24)
            self.assertEqual(warm[6]["incremental_cache"]["sky_process_jobs"], 0)


if __name__ == "__main__":
    unittest.main()
