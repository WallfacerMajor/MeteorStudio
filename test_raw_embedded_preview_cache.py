"""Content-keyed RAW proxy reuse without changing source or output pixels."""
from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from shared_photo_cache import cached_raw_embedded_jpeg, cache_stats, clear_cache


class RawEmbeddedPreviewCacheTests(unittest.TestCase):
    def setUp(self):
        clear_cache()

    def test_content_rotation_size_and_clear(self):
        calls = []

        def decode():
            calls.append(1)
            return np.ones((4, 6, 3), np.uint8)

        first = cached_raw_embedded_jpeg(b'jpeg-a', 0, 1400, decode)
        same = cached_raw_embedded_jpeg(b'jpeg-a', 0, 1400, decode)
        self.assertIs(first, same)
        self.assertFalse(same.flags.writeable)
        for encoded, flip, size in ((b'jpeg-b', 0, 1400),
                                    (b'jpeg-a', 3, 1400),
                                    (b'jpeg-a', 0, 1200)):
            cached_raw_embedded_jpeg(encoded, flip, size, decode)
        self.assertEqual(len(calls), 4)
        clear_cache()
        cached_raw_embedded_jpeg(b'jpeg-a', 0, 1400, decode)
        self.assertEqual(len(calls), 5)

    def test_single_flight_failure_and_nonretained_cold_scan(self):
        calls = []
        entered = threading.Event()
        release = threading.Event()

        def decode():
            calls.append(1)
            entered.set()
            release.wait(2)
            return np.zeros((4, 6, 3), np.uint8)

        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(cached_raw_embedded_jpeg, b'one', 0, 1400, decode)
            self.assertTrue(entered.wait(2))
            second = pool.submit(cached_raw_embedded_jpeg, b'one', 0, 1400, decode)
            deadline = time.monotonic() + 2
            while cache_stats()['waits'] < 1 and time.monotonic() < deadline:
                time.sleep(.005)
            release.set()
            self.assertIs(first.result(), second.result())
        self.assertEqual(len(calls), 1)
        self.assertEqual(cache_stats()['flights'], 0)

        def fail():
            raise ValueError('decode failed')

        with self.assertRaises(ValueError):
            cached_raw_embedded_jpeg(b'bad', 0, 1400, fail)
        self.assertEqual(cache_stats()['flights'], 0)
        cached_raw_embedded_jpeg(b'bad', 0, 1400, decode, retain=False)
        cached_raw_embedded_jpeg(b'bad', 0, 1400, decode, retain=False)
        self.assertEqual(len(calls), 3)
        self.assertLessEqual(cache_stats()['bytes'], 48 << 20)

    def test_clear_during_decode_does_not_repopulate_cache(self):
        entered = threading.Event()
        release = threading.Event()

        def decode():
            entered.set()
            self.assertTrue(release.wait(2))
            return np.zeros((3, 4, 3), np.uint8)

        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(cached_raw_embedded_jpeg, b'flight', 0, 1400, decode)
            self.assertTrue(entered.wait(2))
            clear_cache()
            release.set()
            self.assertEqual(future.result().shape, (3, 4, 3))
        self.assertEqual(cache_stats()['items'], 0)
        self.assertEqual(cache_stats()['flights'], 0)


if __name__ == '__main__':
    unittest.main()
