"""Windows commit headroom must only reduce new SkySeg concurrency."""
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
from pretrained_detection import PretrainedTrails

from meteor_screening_core import (
    screening_sky_commit_worker_cap, screening_sky_process_workers,
    screening_sky_user_worker_cap,
    windows_available_commit_bytes, windows_commit_limit_bytes,
    windows_system_drive_space_bytes,
)


class ScreeningCommitBudgetTests(unittest.TestCase):
    def test_initial_raw_child_is_not_started_below_commit_floor(self):
        from meteor_screening_core import run_screening_analysis
        class Pool:
            created = []
            def __init__(self, max_pending=2):
                self.started = False
                self.tasks_completed = 0
                self.__class__.created.append(self)
            def start(self):
                self.started = True
            def submit(self, rgb):
                self.start()
                future = Future()
                future.skyseg_status = {"requested": "CPU", "actual": "CPU"}
                future.set_result(np.zeros(rgb.shape[:2], np.uint8))
                self.tasks_completed += 1
                return future
            def close(self, cancel=False):
                pass
            def abort(self):
                pass
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input"
            source.mkdir()
            for index in range(16):
                Image.fromarray(np.full((32, 48, 3), index + 2, np.uint8)).save(
                    source / f"frame_{index:03}.png")
            environment = {"APPDATA": str(root / "appdata"),
                           "LOCALAPPDATA": str(root / "localappdata"),
                           "METEOR_CACHE_DIR": str(root / "cache"),
                           "METEOR_CACHE_CONFIG": str(root / "config.json"),
                           "METEOR_CACHE_DISABLE": "1"}
            def preview(path, **_kwargs):
                with Image.open(path) as image:
                    return np.asarray(image.convert("RGB"))
            def run(commit):
                Pool.created.clear()
                events = []
                with patch.dict(os.environ, environment), \
                     patch("meteor_screening_core.RAW_SUFFIXES", {".png"}), \
                     patch("meteor_screening_core.screening_fast_preview", side_effect=preview), \
                     patch("meteor_screening_core.windows_available_commit_bytes",
                           return_value=commit), \
                     patch("meteor_screening_core.screening_worker_counts",
                           return_value=(4, 1)), \
                     patch("meteor_screening_core.psutil.virtual_memory") as memory, \
                     patch("pretrained_detection.configured", return_value=True), \
                     patch("pretrained_detection.sky_configured", return_value=True), \
                     patch("pretrained_detection.detection_sky_mask", return_value=None), \
                     patch("pretrained_detection.skyseg_last_call_status",
                           return_value={"requested": "CPU", "actual": "CPU"}), \
                     patch("screening_skyseg_process.SkySegProcessPool", Pool), \
                     patch("meteor_screening_core.ScreeningInferencePool.detect",
                           return_value=PretrainedTrails()):
                    memory.return_value.available = 10 << 30
                    memory.return_value.total = 16 << 30
                    run_screening_analysis(source, 1, str(source),
                                           CancellationToken("commit", 1),
                                           "快速预筛", None, events.append, 16 << 20)
                self.assertFalse(any(item[0] == "analysis_error" for item in events))
                return Pool.created, next(item for item in events
                                          if item[0] == "analysis_finished")[6]
            pools, stats = run(3 << 30)
            self.assertEqual(pools, [])
            self.assertEqual(stats["incremental_cache"]["sky_process_jobs"], 0)
            pools, stats = run(4 << 30)
            self.assertEqual(len(pools), 1)
            self.assertEqual(stats["incremental_cache"]["sky_process_jobs"], 16)

    def test_commit_cap_thresholds_and_existing_child(self):
        gib = 1 << 30
        self.assertEqual(screening_sky_commit_worker_cap(None), 3)
        self.assertEqual(screening_sky_commit_worker_cap(3 * gib), 0)
        self.assertEqual(screening_sky_commit_worker_cap(4 * gib), 1)
        self.assertEqual(screening_sky_commit_worker_cap(7 * gib), 2)
        self.assertEqual(screening_sky_commit_worker_cap(9 * gib), 3)
        self.assertEqual(screening_sky_commit_worker_cap(0, already_running=1), 1)
        self.assertEqual(screening_sky_commit_worker_cap(5 * gib, already_running=1), 2)
        self.assertEqual(screening_sky_commit_worker_cap(7 * gib, already_running=1), 3)
        for physical, commit, raw, decode, pending, expected in (
            (12, 11, 0, 8, 1024, 3),
            (12, 6, 0, 8, 1024, 1),
            (12, 11, 48, 8, 48, 2),
            (12, 6, 48, 8, 48, 1),
            (12, 11, 1024, 8, 1024, 3),
            (12, 3, 1024, 8, 1024, 0),
        ):
            physical_workers = screening_sky_process_workers(
                pending, physical * gib, raw_frames=raw, decode_workers=decode)
            self.assertEqual(min(physical_workers,
                                 screening_sky_commit_worker_cap(commit * gib)), expected)

    def test_low_system_disk_and_tight_commit_reduce_only_the_cap(self):
        gib = 1 << 30
        low = (3 * gib, 2_000 * gib)
        enough = (40 * gib, 2_000 * gib)
        kwargs = {"total_commit": 112 * gib, "system_drive_space": low}
        self.assertEqual(screening_sky_commit_worker_cap(17 * gib, **kwargs), 2)
        self.assertEqual(screening_sky_commit_worker_cap(22 * gib, **kwargs), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, total_commit=112 * gib, system_drive_space=enough), 3)
        self.assertEqual(screening_sky_commit_worker_cap(8 * gib, **kwargs), 1)
        self.assertEqual(screening_sky_commit_worker_cap(5 * gib, **kwargs), 1)
        self.assertEqual(screening_sky_commit_worker_cap(3 * gib, **kwargs), 0)
        self.assertEqual(screening_sky_commit_worker_cap(
            5 * gib, already_running=1, **kwargs), 1)
        self.assertEqual(screening_sky_commit_worker_cap(
            5 * gib, already_running=2, **kwargs), 2)
        # A small batch's planned one or two workers are only capped, never
        # reduced separately from the commit-derived limit.
        self.assertEqual(min(1, screening_sky_commit_worker_cap(17 * gib, **kwargs)), 1)
        self.assertEqual(min(2, screening_sky_commit_worker_cap(17 * gib, **kwargs)), 2)

    def test_space_limit_boundaries_and_missing_measurements_preserve_policy(self):
        gib = 1 << 30
        total_disk = 2_000 * gib  # One percent is 20 GiB.
        kwargs = {"total_commit": 112 * gib}
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(20 * gib, total_disk), **kwargs), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(20 * gib - 1, total_disk), **kwargs), 2)
        commit_cutoff = 9 * gib + 112 * gib // 10
        self.assertEqual(screening_sky_commit_worker_cap(
            commit_cutoff, system_drive_space=(3 * gib, total_disk), **kwargs), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            commit_cutoff - 1, system_drive_space=(3 * gib, total_disk), **kwargs), 2)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(4 * gib, 100 * gib), **kwargs), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(4 * gib - 1, 100 * gib), **kwargs), 2)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(3 * gib, 8_000 * gib), **kwargs), 2)
        # The 32 GiB cap prevents a huge system drive from expanding the floor.
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(32 * gib, 8_000 * gib), **kwargs), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, system_drive_space=(3 * gib, total_disk)), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, total_commit=112 * gib), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, total_commit=112 * gib,
            system_drive_space=(0, 0)), 3)
        self.assertEqual(screening_sky_commit_worker_cap(
            17 * gib, total_commit=112 * gib,
            system_drive_space=(3 * gib, total_disk)), 2)
        with patch.dict(os.environ, {"METEOR_CACHE_MIN_FREE_GB": "0"}):
            self.assertEqual(screening_sky_commit_worker_cap(
                17 * gib, total_commit=112 * gib,
                system_drive_space=(3 * gib, total_disk)), 2)

    def test_system_drive_measurement_unavailable_falls_back(self):
        with patch("meteor_screening_core.os.name", "posix"):
            self.assertIsNone(windows_system_drive_space_bytes())
        with patch("meteor_screening_core.os.name", "nt"), patch.dict(
                os.environ, {"SystemDrive": "Z:"}):
            with patch("meteor_screening_core.shutil.disk_usage",
                       side_effect=OSError("unavailable")):
                self.assertIsNone(windows_system_drive_space_bytes())
            with patch("meteor_screening_core.shutil.disk_usage") as usage:
                usage.return_value.free = 3 << 30
                usage.return_value.total = 100 << 30
                self.assertEqual(windows_system_drive_space_bytes(),
                                 (3 << 30, 100 << 30))

    def test_optional_sky_worker_cap_only_reduces_new_workers(self):
        gib = 1 << 30
        for configured, expected in (
            (None, 3), ("", 3), ("0", 3), ("bad", 3),
            ("4", 3), ("1.0", 3), ("1", 1), ("2", 2), ("3", 3),
        ):
            environment = {} if configured is None else {"METEOR_SKYSEG_MAX_WORKERS": configured}
            with patch.dict(os.environ, environment, clear=True):
                self.assertEqual(screening_sky_user_worker_cap(), expected)
                planned = screening_sky_process_workers(1024, 12 * gib,
                                                        raw_frames=1024, decode_workers=4)
                for available, safe in ((3 * gib, 0), (5 * gib, 1),
                                        (8 * gib, 2), (12 * gib, 3)):
                    self.assertEqual(min(planned,
                                         screening_sky_commit_worker_cap(available),
                                         screening_sky_user_worker_cap()),
                                     min(3, safe, expected))
                self.assertEqual(min(0, screening_sky_user_worker_cap()), 0)
        with patch.dict(os.environ, {"METEOR_SKYSEG_MAX_WORKERS": "1"}):
            self.assertEqual(screening_sky_user_worker_cap(already_running=2), 2)
            self.assertEqual(screening_sky_user_worker_cap(already_running=1), 1)

    @unittest.skipUnless(os.name == "nt", "Windows API only")
    def test_real_process_api_and_failure_fallback(self):
        sample = windows_available_commit_bytes()
        self.assertIsInstance(sample, int)
        self.assertGreaterEqual(sample, 0)
        self.assertGreater(windows_commit_limit_bytes(), sample)
        self.assertIsNotNone(windows_system_drive_space_bytes())
        with patch("ctypes.WinDLL", side_effect=OSError("unavailable")):
            self.assertIsNone(windows_available_commit_bytes())
            self.assertIsNone(windows_commit_limit_bytes())


if __name__ == "__main__":
    unittest.main()
