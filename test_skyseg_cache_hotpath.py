"""Small, model-free checks for the SkySeg mask hot path."""
import unittest
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import pretrained_detection as sky
import semantic_mask_cache as disk_sky
import screening_skyseg_process as sky_process


class _FakeMat:
    PixelType = SimpleNamespace(PIXEL_RGB=1)

    @staticmethod
    def from_pixels_resize(*_args):
        return _FakeMat()

    def substract_mean_normalize(self, *_args):
        pass


class _FakeExtractor:
    def __init__(self, probability):
        self.probability = probability

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        pass

    def set_light_mode(self, _value):
        pass

    def input(self, _name, _mat):
        return 0

    def extract(self, _name):
        return 0, self.probability


class _FakeNet:
    def __init__(self, probability):
        self.probability = probability

    def create_extractor(self):
        return _FakeExtractor(self.probability)


class SkySegHotPathTests(unittest.TestCase):
    def setUp(self):
        sky._sky_cache.clear()
        sky._sky_cache_bytes = 0
        sky._sky_cache_entries = 0

    def tearDown(self):
        sky._sky_cache.clear()
        sky._sky_cache_bytes = 0
        sky._sky_cache_entries = 0

    def assert_accounting(self):
        self.assertEqual(sky._sky_cache_bytes,
                         sum(len(entry[2]) for entry in sky._sky_cache.values()))
        self.assertEqual(sky._sky_cache_entries, len(sky._sky_cache))
        self.assertLessEqual(sky._sky_cache_bytes, 64 << 20)

    def test_threshold_and_packbits_are_pixel_identical(self):
        # Only the ncnn boundary is replaced. The actual model output resize,
        # GPU edge decision and threshold conversion run in _sky_mask_once.
        fake_ncnn = SimpleNamespace(Mat=_FakeMat)
        cases = (
            (np.array([[0, .4998, .4999, .5],
                       [.5001, .5002, 1, .5],
                       [.3, .7, .49, .51],
                       [.5, .499, .501, 0]], np.float32), (4, 4)),
            (np.array([[0, .3, .7, 1],
                       [.1, .49, .51, .9],
                       [.2, .4, .6, .8],
                       [0, .25, .75, 1]], np.float32), (8, 8)),
            (np.zeros((4, 4), np.float32), (4, 4)),
        )
        for index, (probability, shape) in enumerate(cases):
            resized = cv2.resize(probability, (shape[1], shape[0]),
                                 interpolation=cv2.INTER_LINEAR)
            expected = (resized >= .5).astype(np.uint8) * 255
            with patch.dict(sky._sky_nets,
                            {"CPU": _FakeNet(probability),
                             "VulkanFP32": _FakeNet(probability)}, clear=True), \
                 patch.object(sky, "_sky_net", None), \
                 patch.object(sky, "_sky_net_backend", None):
                for gpu in (False, True):
                    actual, uncertain = sky._sky_mask_once(
                        np.zeros((*shape, 3), np.uint8), fake_ncnn, gpu=gpu)
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(uncertain,
                                     gpu and bool(np.any(np.abs(resized - .5) <= .0001)))
            np.testing.assert_array_equal(np.packbits(expected.ravel()),
                                          np.packbits((expected != 0).ravel()))
            sky._put_sky_mask(str(index), expected, known_binary=True)
            np.testing.assert_array_equal(
                sky._restore_sky_mask(sky._sky_cache[str(index)]), expected)
            self.assert_accounting()

    def test_gpu_threshold_edge_uses_actual_cpu_fallback(self):
        probability = np.full((4, 4), .5, np.float32)
        fake_ncnn = SimpleNamespace(Mat=_FakeMat, get_gpu_count=lambda: 1)
        version = (("model", 1),)
        with patch.dict(sys.modules, {"ncnn": fake_ncnn}), \
             patch.dict(sky._sky_nets,
                        {"VulkanFP32": _FakeNet(probability),
                         "CPU": _FakeNet(probability)}, clear=True), \
             patch.object(sky, "_sky_net", None), \
             patch.object(sky, "_sky_net_backend", None), \
             patch.object(sky, "_enabled", return_value=True), \
             patch.object(sky, "_sky_gpu_requested", return_value=True), \
             patch.object(sky, "_sky_gpu_unavailable", False), \
             patch.object(sky, "_sky_gpu_initialized", False), \
             patch.object(sky, "_sky_adaptive_cpu_shapes", set()), \
             patch.object(sky, "_asset_version", return_value=version), \
             patch.object(sky, "_sky_net_version", version), \
             patch.object(sky, "_log_once"), \
             patch.object(sky, "_sky_disk_fingerprint", side_effect=ValueError("offline")):
            result = sky.sky_mask(np.zeros((4, 4, 3), np.uint8))
            np.testing.assert_array_equal(result, np.full((4, 4), 255, np.uint8))
            status = sky.skyseg_runtime_status()
            self.assertEqual(status["actual"], "CPU")
            self.assertTrue(status["edge_verified_cpu"])
            self.assertEqual(len(sky._sky_cache), 1)
            self.assertTrue(next(iter(sky._sky_cache)).startswith("CPU:"))

    def test_caller_mutation_cannot_change_cached_mask(self):
        image = np.zeros((4, 4, 3), np.uint8)
        original = np.zeros((4, 4), np.uint8)
        original[0, 0] = 255
        version = (("model", 2),)
        with patch.dict(sys.modules, {"ncnn": SimpleNamespace()}), \
             patch.object(sky, "_enabled", return_value=True), \
             patch.object(sky, "_sky_gpu_requested", return_value=False), \
             patch.object(sky, "_asset_version", return_value=version), \
             patch.object(sky, "_sky_net_version", version), \
             patch.object(sky, "_sky_mask_once", return_value=(original, False)), \
             patch.object(sky, "_sky_disk_fingerprint", side_effect=ValueError("offline")):
            first = sky.sky_mask(image)
            first[:] = 127
            second = sky.sky_mask(image)
            self.assertEqual(second[0, 0], 255)
            self.assertEqual(second[0, 1], 0)
            second[:] = 9
            third = sky.sky_mask(image)
            self.assertEqual(third[0, 0], 255)
            self.assertEqual(third[0, 1], 0)

    def test_external_nonbinary_is_preserved_and_invalid_input_does_not_mutate(self):
        values = np.array([[0, 1, 127, 254, 255]], np.uint8)
        sky._put_sky_mask("external", values)
        self.assertEqual(sky._sky_cache["external"][1], "raw")
        np.testing.assert_array_equal(sky._restore_sky_mask(sky._sky_cache["external"]), values)
        before = (len(sky._sky_cache), sky._sky_cache_bytes)
        for bad in (np.zeros((2, 2), np.float32), np.zeros((2, 2, 1), np.uint8)):
            with self.assertRaises(ValueError):
                sky._put_sky_mask("bad", bad)
        self.assertEqual((len(sky._sky_cache), sky._sky_cache_bytes), before)
        self.assert_accounting()

    def test_replacement_clear_and_budget_eviction(self):
        mask = np.zeros((1400, 936), np.uint8)
        mask[::2] = 255
        for index in range(440):
            sky._put_sky_mask(str(index), mask, known_binary=True)
        self.assertNotIn("0", sky._sky_cache)
        self.assertIn("439", sky._sky_cache)
        self.assert_accounting()
        sky._put_sky_mask("439", np.zeros((1400, 936), np.uint8), known_binary=True)
        self.assertEqual(sky._sky_cache["439"][1], "zero")
        self.assert_accounting()
        sky._put_sky_mask("439", np.full((1400, 936), 255, np.uint8), known_binary=True)
        self.assertEqual(sky._sky_cache["439"][1], "full")
        self.assert_accounting()
        sky._sky_cache.clear()
        sky._put_sky_mask("fresh", mask, known_binary=True)
        self.assertEqual(len(sky._sky_cache), 1)
        self.assert_accounting()

    def test_1024_960_by_540_masks_fit_and_restore(self):
        mask = np.zeros((540, 960), np.uint8)
        mask[::2] = 255
        for index in range(1024):
            sky._put_sky_mask(str(index), mask, known_binary=True)
        self.assertEqual(len(sky._sky_cache), 1024)
        self.assertEqual(sky._sky_cache_bytes, 1024 * ((540 * 960 + 7) // 8))
        self.assert_accounting()
        for index in range(1024):
            np.testing.assert_array_equal(
                sky._restore_sky_mask(sky._sky_cache[str(index)]), mask)

    def test_version_change_resets_accounting(self):
        mask = np.zeros((8, 8), np.uint8)
        sky._put_sky_mask("stale", np.full((8, 8), 127, np.uint8))
        with patch.object(sky, "_enabled", return_value=True), \
             patch.object(sky, "_asset_version", return_value=(("changed", 1),)), \
             patch.object(sky, "_sky_net_version", None), \
             patch.object(sky, "_close_sky_net"), \
             patch.object(sky, "_sky_mask_once", return_value=(mask, False)), \
             patch.object(sky, "_sky_disk_fingerprint", side_effect=ValueError("offline")):
            sky.sky_mask(np.zeros((8, 8, 3), np.uint8))
        self.assertNotIn("stale", sky._sky_cache)
        self.assert_accounting()

    def test_disk_mask_skips_encoding_when_read_only_and_recovers(self):
        mask = np.zeros((540, 960), np.uint8)
        mask[::2] = 255
        writes = []
        cache = SimpleNamespace(reason="low_space_readonly")
        cache._refresh_space_state = lambda: None
        cache.put = lambda _namespace, _key, blob: writes.append(blob) or True
        args = ("a" * 64, mask.shape, "b" * 64, "CPU", mask)
        with patch.object(disk_sky, "get_cache", return_value=cache), \
             patch.object(disk_sky.np, "packbits", side_effect=AssertionError("encoded while read-only")):
            self.assertFalse(disk_sky.save_mask(*args))
        self.assertEqual(writes, [])
        cache._refresh_space_state = lambda: setattr(cache, "reason", "ready")
        with patch.object(disk_sky, "get_cache", return_value=cache):
            self.assertTrue(disk_sky.save_mask(*args))
            self.assertFalse(disk_sky.save_mask(*args[:-1], np.zeros_like(mask)))
            nonbinary = mask.copy()
            nonbinary[0, 0] = 127
            self.assertFalse(disk_sky.save_mask(*args[:-1], nonbinary))
        self.assertEqual(len(writes), 1)

    def test_one_run_child_uses_small_mask_cache_window(self):
        class Connection:
            def __init__(self):
                self.messages = []
            def send(self, message):
                self.messages.append(message)
            def recv(self):
                return None
            def close(self):
                pass
        connection = Connection()
        with patch.object(sky, "_sky_cache_budget", 64 << 20), \
             patch.dict(sky_process.os.environ,
                        {"METEOR_SKYSEG_PROCESS_TEST_FAKE": "0"}):
            sky_process._skyseg_child(connection)
            self.assertEqual(sky._sky_cache_budget, 8 << 20)
            mask = np.zeros((936, 1400), np.uint8)
            mask[::2] = 255
            for index in range(70):
                sky._put_sky_mask(str(index), mask, known_binary=True)
            self.assertLessEqual(sky._sky_cache_bytes, 8 << 20)
        self.assertEqual(connection.messages[0][0], "ready")

    def test_real_disk_cache_low_space_read_and_recovery(self):
        from persistent_cache import get_cache
        mask = np.zeros((540, 960), np.uint8)
        mask[::2] = 255
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {"APPDATA": directory, "LOCALAPPDATA": directory,
                   "TEMP": directory, "TMP": directory,
                   "METEOR_RUNTIME_LOG": str(root / "runtime.log"),
                   "METEOR_CACHE_DIR": str(root / "cache"),
                   "METEOR_CACHE_CONFIG": str(root / "settings.json"),
                   "METEOR_CACHE_MB": "4", "METEOR_CACHE_MIN_FREE_GB": "0",
                   "METEOR_CACHE_DISABLE": "0"}
            with patch.dict(os.environ, env):
                args = ("a" * 64, mask.shape, "b" * 64, "CPU", mask)
                self.assertTrue(disk_sky.save_mask(*args))
                np.testing.assert_array_equal(disk_sky.load_mask(*args[:-1]), mask)
                self.assertEqual(get_cache().reason, "ready")
                with patch("persistent_cache.shutil.disk_usage",
                           return_value=SimpleNamespace(free=0)):
                    np.testing.assert_array_equal(disk_sky.load_mask(*args[:-1]), mask)
                    self.assertEqual(get_cache().reason, "low_space_readonly")
                    with patch.object(disk_sky.zlib, "compress",
                                      side_effect=AssertionError("compressed while read-only")):
                        self.assertFalse(disk_sky.save_mask("c" * 64, *args[1:]))
                self.assertTrue(disk_sky.save_mask("c" * 64, *args[1:]))
                np.testing.assert_array_equal(
                    disk_sky.load_mask("c" * 64, *args[1:-1]), mask)
                self.assertFalse(disk_sky.save_mask("d" * 64, *args[1:-1],
                                                    np.zeros_like(mask)))
                nonbinary = mask.copy()
                nonbinary[0, 0] = 127
                self.assertFalse(disk_sky.save_mask("e" * 64, *args[1:-1],
                                                    nonbinary))


if __name__ == "__main__":
    unittest.main()
