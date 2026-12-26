import queue
import threading
import time
import unittest
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from background_tasks import BackgroundTaskScheduler
from meteor_screening import MeteorScreeningWindow


class ProxyQueueGenerationTests(unittest.TestCase):
    def test_generation_reset_restarts_current_and_discards_old_decode(self):
        first_started = threading.Event()
        release_first = threading.Event()
        calls = []
        records = queue.Queue()
        scheduler = BackgroundTaskScheduler(max_workers=2)
        path = "frame.arw"
        window = SimpleNamespace(
            preview_path=path, source_dir=SimpleNamespace(get=lambda: "source"),
            analysis_generation=1, preview_cache=OrderedDict(),
            display_preview_cache=OrderedDict(), _proxy_preview_failed=set(),
            _proxy_preview_versions={}, proxy_preview_loading=set(),
            proxy_preview_active_path=None, _proxy_preview_lock=threading.Lock(),
            _proxy_preview_pending=[], _proxy_preview_inflight=None,
            _proxy_preview_completed=set(), _proxy_preview_worker_running=False,
            _proxy_preview_epoch=0, _visible_preview_paths=lambda: [path],
            background_tasks=scheduler, work_queue=records,
        )

        def decode(_path, _size):
            calls.append(len(calls) + 1)
            if len(calls) == 1:
                first_started.set()
                release_first.wait(3)
            return np.full((8, 12, 3), len(calls), np.uint8)

        try:
            with patch("meteor_screening.screening_fast_preview", side_effect=decode):
                MeteorScreeningWindow._ensure_proxy_previews(window)
                self.assertTrue(first_started.wait(2))
                window.analysis_generation += 1
                MeteorScreeningWindow._stop_proxy_preview_work(window)
                MeteorScreeningWindow._ensure_proxy_previews(window)
                deadline = time.monotonic() + 2
                while records.empty() and time.monotonic() < deadline:
                    time.sleep(.01)
                self.assertFalse(records.empty())
                release_first.set()
                time.sleep(.1)
            received = []
            while not records.empty():
                received.append(records.get_nowait())
            self.assertEqual(len(calls), 2)
            self.assertEqual([(record[1], record[3]) for record in received], [(2, path)])
        finally:
            release_first.set()
            scheduler.shutdown(wait=True)


if __name__ == "__main__":
    unittest.main()
