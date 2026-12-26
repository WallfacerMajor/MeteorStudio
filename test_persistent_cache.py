"""Small isolated disk-cache contract tests; never use the user profile."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile
import concurrent.futures
from contextlib import closing
import sqlite3
import numpy as np
import unittest
from unittest.mock import patch

from persistent_cache import get_cache, make_file_key


class PersistentCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        env = patch.dict(os.environ, {
            "METEOR_CACHE_DIR": str(root / "cache"),
            "METEOR_CACHE_CONFIG": str(root / "settings.json"),
            "METEOR_CACHE_MB": "4", "METEOR_CACHE_MIN_FREE_GB": "0",
            "METEOR_CACHE_DISABLE": "0"})
        env.start()
        self.addCleanup(env.stop)

    def test_incremental_restart_and_clear(self):
        cache = get_cache()
        self.assertEqual(cache.reason, "ready")
        for index in range(1201):
            self.assertTrue(cache.put("analysis", str(index), bytes([index % 256]) * 100))
        disk_before = cache.stats()["disk_bytes"]
        self.assertEqual(cache.stats()["entries"], 1201)
        from persistent_cache import PersistentCache
        reopened = PersistentCache(cache.settings)
        self.assertEqual(reopened.get("analysis", "1200"), bytes([1200 % 256]) * 100)
        self.assertEqual(reopened.get_many("analysis", ["0", "1200", "absent"]).__len__(), 2)
        self.assertTrue(reopened.put_many("batch", {"a": b"one", "b": b"two"}) == 2)
        self.assertEqual(reopened.clear()["entries"], 0)
        self.assertLess(reopened.stats()["disk_bytes"], disk_before)

    def test_bounds_foreign_data_and_source_key(self):
        cache = get_cache()
        self.assertFalse(cache.put("analysis", "oversize", b"x" * (512 * 1024 + 1)))
        self.assertFalse(cache.put("../bad", "x", b"data"))
        path = Path(self.temp.name) / "source.raw"
        path.write_bytes(b"a" * 16384)
        old = make_file_key(path, algorithm="v1")
        with path.open("r+b") as stream:
            stream.seek(8192)
            stream.write(b"b")
        self.assertNotEqual(old, make_file_key(path, algorithm="v1"))
        cache_dir = Path(self.temp.name) / "foreign"
        cache_dir.mkdir()
        (cache_dir / "user.txt").write_text("keep", encoding="utf-8")
        settings = dict(cache.settings, directory=str(cache_dir))
        from persistent_cache import PersistentCache
        foreign = PersistentCache(settings)
        self.assertEqual(foreign.reason, "foreign_directory")
        foreign.clear()
        self.assertEqual((cache_dir / "user.txt").read_text(encoding="utf-8"), "keep")

    def test_low_space_and_disable(self):
        from persistent_cache import PersistentCache
        settings = dict(get_cache().settings, min_free_bytes=10**18)
        low = PersistentCache(settings)
        self.assertFalse(low.put("x", "y", b"z"))
        self.assertEqual(low.stats()["skips"], 1)
        off = PersistentCache(dict(settings, disabled=True))
        self.assertIsNone(off.get("x", "y"))
        self.assertTrue(off.clear()["cleared"])

    def test_existing_library_low_space_is_readonly_then_recovers(self):
        from persistent_cache import PersistentCache
        cache = get_cache()
        self.assertTrue(cache.put("source", "one", b"safe"))
        db = Path(cache.stats()["path"]) / "entries.sqlite3"
        with closing(sqlite3.connect(db)) as conn:
            used_before = conn.execute("SELECT used_ns FROM entries WHERE key='one'").fetchone()[0]
        low = type("Usage", (), {"free": 0})()
        with patch("persistent_cache.shutil.disk_usage", return_value=low):
            self.assertEqual(cache.stats()["reason"], "low_space_readonly")
            self.assertFalse(cache.stats()["writable"])
            reopened = PersistentCache(cache.settings)
            self.assertEqual(reopened.stats()["reason"], "low_space_readonly")
            self.assertEqual(reopened.get("source", "one"), b"safe")
            self.assertFalse(reopened.put("source", "two", b"blocked"))
            with closing(sqlite3.connect(db)) as conn:
                used_after = conn.execute("SELECT used_ns FROM entries WHERE key='one'").fetchone()[0]
            self.assertEqual(used_before, used_after)
        self.assertEqual(reopened.stats()["reason"], "ready")
        self.assertTrue(reopened.put("source", "two", b"restored"))
        with patch("persistent_cache.shutil.disk_usage", return_value=low):
            self.assertTrue(reopened.clear()["cleared"])
            self.assertFalse(db.exists())

    def test_concurrent_read_write_and_config_refresh(self):
        from persistent_cache import configure
        cache = get_cache()
        def worker(number):
            for index in range(60):
                key = f"{number}-{index}"
                if not cache.put("parallel", key, key.encode()):
                    return False
                if cache.get("parallel", key) != key.encode():
                    return False
            return True
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            self.assertTrue(all(pool.map(worker, range(4))))
        self.assertEqual(cache.stats()["entries"], 240)
        configure(disabled=True)
        # Environment override is higher priority than saved settings.
        self.assertFalse(get_cache().settings["disabled"])
        os.environ["METEOR_CACHE_DISABLE"] = "1"
        self.assertEqual(get_cache().reason, "disabled")

    def test_hot_bulk_read_budget_and_low_space_readonly(self):
        cache = get_cache()
        payload = b"x" * 30000
        for offset in range(0, 180, 30):
            self.assertEqual(cache.put_many("load", {str(i): payload for i in range(offset, offset + 30)}), 30)
        self.assertLessEqual(cache.stats()["disk_bytes"], cache.settings["max_bytes"])
        keys = [str(i) for i in range(180)]
        result = cache.get_many("load", keys)
        self.assertTrue(result)
        self.assertLess(len(result), 180)  # bounded eviction
        db = Path(cache.stats()["path"]) / "entries.sqlite3"
        with closing(sqlite3.connect(db)) as conn:
            before = conn.execute("SELECT MAX(used_ns) FROM entries").fetchone()[0]
        usage = type("Usage", (), {"free": 0})()
        with patch("persistent_cache.shutil.disk_usage", return_value=usage):
            self.assertEqual(cache.get_many("load", list(result)), result)
            self.assertEqual(cache.put("load", "blocked", payload), False)
        with closing(sqlite3.connect(db)) as conn:
            after = conn.execute("SELECT MAX(used_ns) FROM entries").fetchone()[0]
        self.assertEqual(before, after)
        from persistent_cache import PersistentCache
        smaller = PersistentCache(dict(cache.settings, max_bytes=1 << 20))
        self.assertEqual(smaller.reason, "ready")
        self.assertLessEqual(smaller.stats()["disk_bytes"], 1 << 20)
        for offset in range(0, 150, 10):
            self.assertEqual(smaller.put_many("pressure", {f"{offset+i}": payload for i in range(10)}), 10)
        self.assertLessEqual(smaller.stats()["disk_bytes"], 1 << 20)
        self.assertEqual(smaller.clear()["entries"], 0)
        self.assertLess(smaller.stats()["disk_bytes"], 100000)

    def test_lossless_semantic_mask(self):
        from semantic_mask_cache import load_mask, save_mask
        mask = np.zeros((934, 1400), np.uint8)
        mask[10:400, 20:1100] = 255
        source, model = "a" * 64, "b" * 64
        self.assertTrue(save_mask(source, mask.shape, model, "CPU", mask))
        np.testing.assert_array_equal(load_mask(source, mask.shape, model, "CPU"), mask)
        self.assertIsNone(load_mask(source, mask.shape, model, "VulkanFP32"))
        self.assertIsNone(load_mask(source, mask.shape, "c" * 64, "CPU"))
        self.assertFalse(save_mask(source, mask.shape, model, "CPU", np.zeros_like(mask)))

    def test_sqlite_full_retry_recovers(self):
        cache = get_cache()
        cache.put_many("pressure", {str(i): b"v" * 200 for i in range(100)})
        connect = cache._connect
        calls = 0

        def once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise sqlite3.OperationalError("database or disk is full")
            return connect(*args, **kwargs)

        with patch.object(cache, "_connect", side_effect=once):
            self.assertTrue(cache.put("pressure", "after-full", b"recovered"))
        self.assertEqual(cache.get("pressure", "after-full"), b"recovered")


if __name__ == "__main__":
    unittest.main()
