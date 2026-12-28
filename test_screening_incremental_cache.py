"""Cross-process style screening reuse with real image files and isolated state."""
from __future__ import annotations

import os
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from background_tasks import CancellationToken
from meteor_screening_core import run_screening_analysis, screening_sky_status_cacheable


class ScreeningIncrementalCacheTests(unittest.TestCase):
    def test_low_space_memory_reuse_and_three_changed_windows(self):
        from persistent_cache import get_cache
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input"
            source.mkdir()
            environment = {
                "APPDATA": str(root / "appdata"),
                "LOCALAPPDATA": str(root / "localappdata"),
                "METEOR_CACHE_DIR": str(root / "cache"),
                "METEOR_CACHE_CONFIG": str(root / "settings.json"),
                "METEOR_CACHE_MIN_FREE_GB": "1000",
                "METEOR_DISABLE_PRETRAINED": "1",
            }
            def write(index, value):
                Image.fromarray(np.full((48, 72, 3), value, np.uint8)).save(
                    source / f"frame_{index:03}.png")
            for index in range(24):
                write(index, index + 1)
            def run(disabled=False):
                events = []
                with patch.dict(os.environ, {**environment,
                                              "METEOR_CACHE_DISABLE": "1" if disabled else "0"}), \
                     patch("meteor_composer_core.detect_trails", return_value=([], 0)):
                    run_screening_analysis(source, 1, str(source),
                                           CancellationToken("low-space", 1),
                                           "快速预筛", None, events.append, 16 << 20)
                error = next((item for item in events if item[0] == "analysis_error"), None)
                if error:
                    raise AssertionError(error[3])
                finished = next(item for item in events if item[0] == "analysis_finished")
                return ({item.path: asdict(item) for item in finished[3]},
                        finished[6]["incremental_cache"])
            cold, stats = run()
            self.assertEqual(stats["first_pass_computed"], 24)
            self.assertGreater(stats["memory_bytes"], 0)
            warm, stats = run()
            self.assertEqual(warm, cold)
            self.assertEqual(stats["first_pass_hits"], 24)
            self.assertEqual(stats["memory_hits"], 24)
            for index in (3, 11, 20):
                write(index, index + 100)
            changed, stats = run()
            self.assertEqual(stats["first_pass_computed"], 21)
            self.assertEqual(stats["memory_hits"], 3)
            with patch.dict(os.environ, environment):
                cache = get_cache()
                self.assertTrue(cache.clear()["cleared"])
                self.assertEqual(cache.screening_memory_stats()["bytes"], 0)
            self.assertEqual(changed, run(disabled=True)[0])
            self.assertFalse((root / "cache" / "entries.sqlite3").exists())

    def test_sky_result_identity_accepts_edge_verification_not_device_failure(self):
        self.assertTrue(screening_sky_status_cacheable({"requested": "CPU", "actual": "CPU"}))
        self.assertTrue(screening_sky_status_cacheable({"requested": "VulkanFP32",
                                                        "actual": "VulkanFP32"}))
        self.assertTrue(screening_sky_status_cacheable({"requested": "VulkanFP32", "actual": "CPU",
                                                        "edge_verified_cpu": True,
                                                        "device_failure": False}))
        self.assertFalse(screening_sky_status_cacheable({"requested": "VulkanFP32", "actual": "CPU",
                                                         "device_failure": True}))
        self.assertFalse(screening_sky_status_cacheable({"requested": "CPU", "actual": None}))
        self.assertTrue(screening_sky_status_cacheable({"requested": "ONNXCPU", "actual": "ONNXCPU",
                                                       "result_source": "disk_cache"}))
        self.assertTrue(screening_sky_status_cacheable({"requested": "ONNXDirectML",
                                                       "actual": "ONNXDirectML",
                                                       "result_source": "inference"}))
        self.assertFalse(screening_sky_status_cacheable({"requested": "ONNXDirectML", "actual": "ONNXCPU",
                                                        "result_source": "memory_cache"}))

    def test_standard_mixed_positive_negative_cold_warm_statistics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "input"
            source.mkdir()
            for index in range(12):
                pixels = np.full((48, 72, 3), 12, np.uint8)
                if index in {2, 6, 10}:
                    pixels[0, 0] = 220
                Image.fromarray(pixels).save(source / f"frame_{index:03}.png")
            environment = {"LOCALAPPDATA": str(root / "profile"),
                           "METEOR_CACHE_DIR": str(root / "cache"),
                           "METEOR_CACHE_CONFIG": str(root / "settings.json"),
                           "METEOR_CACHE_MIN_FREE_GB": "0",
                           "METEOR_DISABLE_PRETRAINED": "1"}

            def detect(current, _reference, **_kwargs):
                if int(current[0, 0, 0]) > 100:
                    return [((5, 5), (50, 18), 80)], 1
                return [], 0

            def run():
                events = []
                with patch.dict(os.environ, environment), \
                     patch("meteor_composer_core.detect_trails", side_effect=detect):
                    run_screening_analysis(source, 1, str(source), CancellationToken("mixed", 1),
                                           "标准两阶段", None, events.append, 16 << 20)
                error = next((item for item in events if item[0] == "analysis_error"), None)
                if error:
                    raise AssertionError(error[3])
                finished = next(item for item in events if item[0] == "analysis_finished")
                return ({item.path: asdict(item) for item in finished[3]},
                        finished[6]["refined_count"], finished[6]["incremental_cache"])

            cold = run()
            warm = run()
            self.assertEqual(cold[0], warm[0])
            self.assertEqual((cold[1], warm[1]), (3, 3))
            self.assertEqual(warm[2]["first_pass_hits"] + warm[2]["refine_hits"], 12)

    def test_sparse_changes_and_sequence_edits_match_uncached(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / "input"
            source.mkdir()
            cache_dir = root / "cache"
            environment = {"APPDATA": str(root / "appdata"),
                           "LOCALAPPDATA": str(root / "localappdata"),
                           "METEOR_CACHE_DIR": str(cache_dir),
                           "METEOR_CACHE_CONFIG": str(root / "cache-config.json"),
                           "METEOR_CACHE_MIN_FREE_GB": "0",
                           "METEOR_DISABLE_PRETRAINED": "1"}

            def write(index, name=None):
                rng = np.random.default_rng(index)
                last_capture = (name or f"frame_{index:03}.png") in {
                    f"frame_{number:03}.png" for number in range(20, 24)}
                pixels = rng.integers(4, 65, (64, 96, 3) if last_capture
                                      else (48, 72, 3), dtype=np.uint8)
                pixels[5 + index % 20, 10:30, :] = 200
                Image.fromarray(pixels).save(source / (name or f"frame_{index:03}.png"))

            for index in range(24):
                write(index)

            def run(disabled=False, checkpoint=None, mode="快速预筛", planes=0):
                events = []
                with patch.dict(os.environ, {**environment,
                                              "METEOR_CACHE_DISABLE": "1" if disabled else "0"}), \
                     patch("meteor_composer_core.detect_trails", return_value=([], planes)):
                    run_screening_analysis(source, 1, str(source),
                                           CancellationToken("incremental-test", 1),
                                           mode, checkpoint, events.append, 16 << 20)
                error = next((event for event in events if event[0] == "analysis_error"), None)
                if error:
                    raise AssertionError(error[3])
                finished = next(event for event in events if event[0] == "analysis_finished")
                return ({item.path: asdict(item) for item in finished[3]},
                        finished[6]["incremental_cache"])

            first, cold = run()
            self.assertEqual(cold["first_pass_computed"], 24)
            warm, stats = run()
            self.assertEqual(warm, first)
            self.assertEqual(stats["first_pass_hits"], 24)
            self.assertEqual(stats["first_pass_computed"], 0)

            for index in (3, 11, 20):
                write(index + 1000, f"frame_{index:03}.png")
            changed, stats = run()
            self.assertEqual(stats["first_pass_computed"], 21)
            self.assertEqual(stats["first_pass_hits"], 3)
            self.assertEqual(changed, run(disabled=True)[0])

            write(2000, "frame_010a.png")
            (source / "frame_018.png").unlink()
            edited, stats = run()
            self.assertEqual(len(edited), 24)
            self.assertGreater(stats["first_pass_hits"], 0)
            self.assertEqual(edited, run(disabled=True)[0])

            # Non-RAW first and precise inputs are byte-identical, including
            # all six temporal neighbors. A cached first pass can satisfy both.
            standard, cold = run(mode="标准两阶段", planes=1)
            self.assertEqual(cold["first_pass_computed"], 24)
            self.assertEqual(cold["refine_computed"], 0)
            standard_warm, warm = run(mode="标准两阶段", planes=1)
            self.assertEqual(standard_warm, standard)
            self.assertEqual(warm["refine_hits"], 24)
            self.assertEqual(warm["refine_computed"], 0)

            warm_checkpoint = root / "warm-shape-checkpoint.json"
            run(checkpoint=warm_checkpoint)
            warm_payload = json.loads(warm_checkpoint.read_text(encoding="utf-8"))
            self.assertEqual(warm_payload["image_shape"], [64, 96],
                             msg=str([(item["path"], item["analysis_height"], item["analysis_width"])
                                      for item in warm_payload["results"][-5:]]))

            old_checkpoint = root / "old-checkpoint.json"
            run(disabled=True, checkpoint=old_checkpoint)
            payload = json.loads(old_checkpoint.read_text(encoding="utf-8"))
            self.assertEqual(payload["image_shape"], [64, 96])
            payload.pop("raw_result_revision")
            old_checkpoint.write_text(json.dumps(payload), encoding="utf-8")
            _, rebuilt = run(disabled=True, checkpoint=old_checkpoint)
            self.assertEqual(rebuilt["first_pass_computed"], 24)


if __name__ == "__main__":
    unittest.main()
