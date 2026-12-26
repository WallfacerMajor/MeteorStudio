"""Model-free CPU mask exchange checks for the SkySeg process bridge."""
from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pretrained_detection as sky
from screening_skyseg_process import SkySegProcessPool


class SkySegProcessMemoryBridgeTests(unittest.TestCase):
    def setUp(self):
        sky._sky_cache.clear()
        sky._sky_cache_bytes = 0
        sky._sky_cache_entries = 0
        sky._sky_disk_fingerprints.clear()
        sky._sky_net_version = None

    def tearDown(self):
        sky._sky_cache.clear()
        sky._sky_cache_bytes = 0
        sky._sky_cache_entries = 0
        sky._sky_disk_fingerprints.clear()
        sky._sky_net_version = None

    def test_child_cpu_identity_and_parent_raw_mask_adoption(self):
        rgb = np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)
        mask = np.zeros((6, 7), np.uint8)
        mask[2:4, 3:5] = 255
        version = (("manifest", 1, 2),)
        fingerprint = "a" * 64
        def verified(*_args):
            sky._sky_disk_fingerprints["CPU"] = fingerprint
            return fingerprint
        with patch.dict(sys.modules, {"ncnn": SimpleNamespace()}), \
             patch.object(sky, "_enabled", return_value=True), \
             patch.object(sky, "sky_configured", return_value=True), \
             patch.object(sky, "_sky_gpu_requested", return_value=False), \
             patch.object(sky, "_asset_version", return_value=version), \
             patch.object(sky, "_sky_disk_fingerprint", side_effect=verified), \
             patch.object(sky, "_sky_mask_once", return_value=(mask, False)), \
             patch("semantic_mask_cache.load_mask", return_value=None), \
             patch("semantic_mask_cache.save_mask", return_value=False):
            first = sky.sky_mask(rgb)
            identity = sky.skyseg_last_cpu_identity()
            status = sky.skyseg_runtime_status()
            self.assertEqual(identity, (sky._key(rgb), version, fingerprint))
            self.assertEqual(first.tobytes(), mask.tobytes())
            sky._sky_cache.clear()
            sky._sky_cache_bytes = sky._sky_cache_entries = 0
            self.assertTrue(sky.skyseg_adopt_child_cpu_mask(mask, status, identity))
            self.assertTrue(sky.skyseg_cpu_memory_ready())
            key, restored = sky.skyseg_cpu_memory_lookup(rgb)
            self.assertEqual(key, sky._key(rgb))
            self.assertEqual(restored.tobytes(), mask.tobytes())
            restored[:] = 127
            self.assertEqual(sky.skyseg_cpu_memory_lookup(rgb)[1].tobytes(), mask.tobytes())
            self.assertLessEqual(sky._sky_cache_bytes, 64 << 20)
            self.assertEqual(sky._sky_cache_bytes,
                             sum(len(entry[2]) for entry in sky._sky_cache.values()))

    def test_zero_mask_and_strict_failure_boundaries(self):
        rgb = np.zeros((4, 5, 3), np.uint8)
        zero = np.zeros((4, 5), np.uint8)
        version = (("manifest", 2, 3),)
        identity = (sky._key(rgb), version, "b" * 64)
        def verified(*_args):
            sky._sky_disk_fingerprints["CPU"] = "b" * 64
            return "b" * 64
        status = {"requested": "CPU", "actual": "CPU", "strategy": "CPU",
                  "result_source": "inference", "gpu_executed": False,
                  "device_failure": False, "edge_verified_cpu": False,
                  "adaptive_cpu": False}
        with patch.dict(sys.modules, {"ncnn": SimpleNamespace()}), \
             patch.object(sky, "_enabled", return_value=True), \
             patch.object(sky, "sky_configured", return_value=True), \
             patch.object(sky, "_sky_gpu_requested", return_value=False), \
             patch.object(sky, "_asset_version", return_value=version), \
             patch.object(sky, "_sky_disk_fingerprint", side_effect=verified):
            self.assertTrue(sky.skyseg_adopt_child_cpu_mask(zero, status, identity))
            self.assertEqual(sky._sky_cache[f"CPU:{identity[0]}"][1], "zero")
            self.assertEqual(sky.skyseg_cpu_memory_lookup(rgb)[1].tobytes(), zero.tobytes())
            for bad_status in ({**status, "actual": "fake"},
                               {**status, "requested": "VulkanFP32"},
                               {**status, "gpu_executed": True},
                               {**status, "device_failure": True},
                               {**status, "result_source": None}):
                self.assertFalse(sky.skyseg_adopt_child_cpu_mask(zero, bad_status, identity))
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(zero, status,
                                                            (identity[0], version, "c" * 64)))
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(zero, status,
                                                            (identity[0], (("changed",),), "b" * 64)))
            nonbinary = zero.copy()
            nonbinary[0, 0] = 127
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(nonbinary, status, identity))
            endpoints_with_interior = zero.copy()
            endpoints_with_interior[0, 0] = 255
            endpoints_with_interior[0, 1] = 1
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(
                endpoints_with_interior, status, identity))
            endpoints_with_interior[0, 1] = 254
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(
                endpoints_with_interior, status, identity))
            strided = np.zeros((8, 10), np.uint8)
            strided[::2, ::2] = 255
            self.assertTrue(sky.skyseg_adopt_child_cpu_mask(
                strided[::2, ::2], status, identity))
            self.assertEqual(sky.skyseg_cpu_memory_lookup(rgb)[1].tobytes(),
                             strided[::2, ::2].tobytes())
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(
                np.full_like(zero, 127), status, identity))
            self.assertFalse(sky.skyseg_adopt_child_cpu_mask(
                np.empty((0, 5), np.uint8), status, identity))
            with patch.object(sky, "_sky_gpu_requested", return_value=True):
                self.assertFalse(sky.skyseg_cpu_memory_ready())
                self.assertFalse(sky.skyseg_adopt_child_cpu_mask(zero, status, identity))
            with patch.object(sky, "_enabled", return_value=False):
                self.assertFalse(sky.skyseg_cpu_memory_ready())

    def test_real_spawn_fake_backend_never_populates_cpu_cache(self):
        rgb = np.zeros((8, 9, 3), np.uint8)
        rgb[2:5, 3:6, 0] = 255
        with patch.dict(os.environ, {"METEOR_SKYSEG_PROCESS_TEST_FAKE": "1",
                                    "METEOR_CACHE_DISABLE": "1"}):
            pool = SkySegProcessPool(timeout=10)
            try:
                future = pool.submit(rgb)
                actual = future.result(timeout=15)
                expected = (rgb[:, :, 0] > 127).astype(np.uint8) * 255
                self.assertEqual(actual.tobytes(), expected.tobytes())
                self.assertEqual(future.skyseg_status["actual"], "fake")
                self.assertEqual(pool.tasks_completed, 1)
            finally:
                pool.close()
        self.assertEqual(len(sky._sky_cache), 0)


if __name__ == "__main__":
    unittest.main()
