"""Model-free scheduling and real spawn protocol checks for round 18."""
from __future__ import annotations

import os
import time
import unittest
from concurrent.futures import Future
from threading import Thread
from unittest.mock import patch

import numpy as np

from screening_skyseg_process import SkySegProcessGroup


class DelayedPool:
    instances = []
    fail_first = False
    fail_all = False

    def __init__(self, max_pending=1):
        self.index = len(self.instances)
        self.instances.append(self)
        self.failed = None
        self.tasks_completed = 0
        self.child_pid = None
        self.delay = (0.12 if self.index == 0 else 0.01)
        self.active = self.peak = 0

    def submit(self, rgb):
        future = Future()
        self.active += 1
        self.peak = max(self.peak, self.active)
        def finish():
            time.sleep(self.delay)
            self.active -= 1
            if self.fail_all or (self.fail_first and self.index == 0):
                self.failed = "injected worker death"
                future.set_exception(RuntimeError(self.failed))
            else:
                self.tasks_completed += 1
                future.skyseg_status = {"actual": f"worker-{self.index}"}
                future.skyseg_timings = {"child_call_count": 1}
                future.set_result(np.full(rgb.shape[:2], rgb[0, 0, 0], np.uint8))
        Thread(target=finish, daemon=True).start()
        return future

    def abort(self):
        self.failed = "aborted"

    def close(self, cancel=False):
        if cancel:
            self.abort()


class DynamicDispatchTests(unittest.TestCase):
    def setUp(self):
        DelayedPool.instances = []
        DelayedPool.fail_first = False
        DelayedPool.fail_all = False

    def test_fast_worker_draws_next_fifo_frame_and_capacity_is_bounded(self):
        with patch("screening_skyseg_process.SkySegProcessPool", DelayedPool):
            group = SkySegProcessGroup(2)
            try:
                futures = [group.submit(np.full((4, 5, 3), n, np.uint8)) for n in range(4)]
                overflow = group.submit(np.zeros((4, 5, 3), np.uint8))
                with self.assertRaisesRegex(RuntimeError, "queue full"):
                    overflow.result()
                self.assertEqual([int(f.result(timeout=2)[0, 0]) for f in futures], list(range(4)))
                self.assertGreaterEqual(DelayedPool.instances[1].tasks_completed, 2)
                self.assertTrue(all(pool.peak <= 1 for pool in DelayedPool.instances))
                self.assertTrue(all(f.skyseg_status for f in futures))
            finally:
                group.close()

    def test_failed_worker_retries_on_healthy_worker(self):
        DelayedPool.fail_first = True
        with patch("screening_skyseg_process.SkySegProcessPool", DelayedPool):
            group = SkySegProcessGroup(2)
            try:
                futures = [group.submit(np.full((3, 4, 3), n, np.uint8)) for n in range(3)]
                self.assertEqual([int(f.result(timeout=2)[0, 0]) for f in futures], list(range(3)))
                self.assertEqual(group.tasks_completed, 3)
            finally:
                group.close()

    def test_cancel_pending_and_abort_active(self):
        with patch("screening_skyseg_process.SkySegProcessPool", DelayedPool):
            group = SkySegProcessGroup(1)
            first = group.submit(np.ones((3, 4, 3), np.uint8))
            second = group.submit(np.ones((3, 4, 3), np.uint8))
            self.assertTrue(second.cancel())
            group.abort()
            self.assertTrue(second.cancelled())
            self.assertTrue(first.done())
            with self.assertRaises(RuntimeError):
                group.submit(np.ones((3, 4, 3), np.uint8)).result()

    def test_all_failed_rejects_later_submit_and_releases_slots_once(self):
        DelayedPool.fail_all = True
        with patch("screening_skyseg_process.SkySegProcessPool", DelayedPool):
            group = SkySegProcessGroup(2)
            try:
                futures = [group.submit(np.ones((3, 4, 3), np.uint8)) for _ in range(4)]
                for future in futures:
                    with self.assertRaises(RuntimeError):
                        future.result(timeout=2)
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    group.submit(np.ones((3, 4, 3), np.uint8)).result(timeout=2)
            finally:
                group.close()

    def test_graceful_close_does_not_requeue_to_exiting_worker(self):
        DelayedPool.fail_first = True
        with patch("screening_skyseg_process.SkySegProcessPool", DelayedPool):
            group = SkySegProcessGroup(2)
            futures = [group.submit(np.ones((3, 4, 3), np.uint8)) for _ in range(2)]
            group.close()
            self.assertTrue(all(f.done() for f in futures))
            self.assertTrue(all(f.exception() is None or isinstance(f.exception(), RuntimeError)
                                for f in futures))

    def test_real_spawn_fake_keeps_bytes_and_cache_boundary(self):
        import pretrained_detection as sky
        rgb = np.arange(7 * 9 * 3, dtype=np.uint8).reshape(7, 9, 3)
        before = len(sky._sky_cache)
        with patch.dict(os.environ, {"METEOR_SKYSEG_PROCESS_TEST_FAKE": "1",
                                    "METEOR_CACHE_DISABLE": "1"}):
            group = SkySegProcessGroup(2)
            try:
                futures = [group.submit(rgb) for _ in range(4)]
                expected = ((rgb[:, :, 0] > 127).astype(np.uint8) * 255).tobytes()
                for future in futures:
                    self.assertEqual(future.result(timeout=15).tobytes(), expected)
                    self.assertEqual(future.skyseg_status["actual"], "fake")
                    self.assertEqual(future.skyseg_timings["child_call_count"], 1)
                    self.assertGreaterEqual(future.skyseg_timings["ipc_roundtrip_seconds"],
                                            future.skyseg_timings["child_sky_mask_call_seconds"])
                self.assertEqual(group.tasks_completed, 4)
            finally:
                group.close()
        self.assertEqual(len(sky._sky_cache), before)


if __name__ == "__main__":
    unittest.main()
