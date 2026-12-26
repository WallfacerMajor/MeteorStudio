"""Targeted backend contracts; real-photo/Tk acceptance is run separately."""
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import pretrained_detection as backend
from meteor_composer import detect_trails, MeteorComposer
from meteor_screening import (
    ScreeningResult, _set_temporal_note, pretrained_screening_candidates,
    screening_candidate_from_json,
)
from background_tasks import CancellationToken


class PretrainedDetectionTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, {"METEOR_DISABLE_PRETRAINED": "0"})
        self.environment.start()
        self.addCleanup(self.environment.stop)
        with backend._meteor_lock:
            backend._meteor_cache.clear()

    def test_successful_empty_inference_does_not_run_legacy_detector(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        with patch.object(backend, "detect_pretrained", return_value=backend.PretrainedTrails()), \
             patch("meteor_composer.cv2.createLineSegmentDetector", side_effect=AssertionError("legacy detector ran")):
            trails, planes = detect_trails(image, image, ranked=True, valid_region=np.full((48, 64), 255, np.uint8))
        self.assertIsInstance(trails, backend.PretrainedTrails)
        self.assertEqual((list(trails), planes), ([], 0))

    def test_corrupt_model_falls_back_without_crashing_or_caching_empty_success(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        with patch.object(backend, "_meteor_net", None), \
             patch.object(backend, "_verified", side_effect=ValueError("bad checksum")), \
             patch.object(backend, "_log_once") as log:
            result = backend.detect_pretrained(image, np.full((48, 64), 255, np.uint8))
        self.assertIsNone(result)
        self.assertEqual(len(backend._meteor_cache), 0)
        self.assertIn("bad checksum", log.call_args.args[1])

    def test_model_predictions_are_cached_and_not_user_labels(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        cv2.line(image, (10, 20), (50, 26), (210, 240, 255), 2)
        predictions = np.zeros((1, 9), np.float32)
        predictions[0, 1] = .96  # Deliberately ambiguous plane/satellite evidence.
        calls = []
        def forward(bgr):
            calls.append(bgr.copy())
            return np.array([[8, 17, 54, 30]]), predictions
        with patch.object(backend, "_meteor_net", SimpleNamespace(forward=forward)), \
             patch.object(backend, "_meteor_net_version", backend._asset_version("manifest.json", "yolov5s_v2.onnx")):
            sky = np.full((48, 64), 255, np.uint8)
            with ThreadPoolExecutor(max_workers=3) as executor:
                results = list(executor.map(lambda _: backend.detect_pretrained(image, sky), range(3)))
            self.assertEqual(len(calls), 1)
            self.assertTrue(np.array_equal(calls[0], image[..., ::-1]))
            self.assertEqual(len(results[0]), 1)
            self.assertLess(results[0][0][2], 55)
            candidates = pretrained_screening_candidates(image, image, results[0])
            self.assertEqual(candidates[0].label, "")
            self.assertFalse(candidates[0].manual)
            self.assertEqual(candidates[0].model_label, "PLANE/SATELLITE")
            restored = screening_candidate_from_json(json.loads(json.dumps(asdict(candidates[0]))))
            self.assertEqual(restored, candidates[0])
            results[0].clear()
            results[1].evidence.clear()
            self.assertEqual(len(backend.detect_pretrained(image, sky)), 1)
            self.assertTrue(backend.detect_pretrained(image, sky).evidence)

    def test_model_cache_separates_actual_provider_and_asset_version(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        sky = np.full((48, 64), 255, np.uint8)
        calls = []
        def model(provider):
            def forward(_bgr):
                calls.append(provider)
                return np.empty((0, 4), np.float32), np.empty((0, 9), np.float32)
            return SimpleNamespace(
                backend=SimpleNamespace(device=provider), forward=forward,
                dtype=np.float32, nms=True, multiscale_pred=2,
                multiscale_partition=2,
            )
        cpu = model("CPUExecutionProvider")
        dml = model("DmlExecutionProvider")
        with patch.object(backend, "_asset_version", return_value=(("model", 1),)):
            self.assertEqual(backend.detect_pretrained(image, sky, screening_model=cpu), [])
            self.assertEqual(backend.detect_pretrained(image, sky, screening_model=cpu), [])
            self.assertEqual(backend.detect_pretrained(image, sky, screening_model=dml), [])
            self.assertEqual(calls, ["CPUExecutionProvider", "DmlExecutionProvider"])
        with patch.object(backend, "_asset_version", return_value=(("model", 2),)):
            self.assertEqual(backend.detect_pretrained(image, sky, screening_model=cpu), [])
        self.assertEqual(calls[-1], "CPUExecutionProvider")
        self.assertEqual(len(calls), 3)

    def test_sky_cache_bounds_and_empty_sky_semantics(self):
        with backend._sky_lock:
            backend._sky_cache.clear()
            for index in range(32):
                mask = np.zeros((1400, 934), np.uint8)
                mask[index::3, ::2] = 255
                backend._put_sky_mask(str(index), mask)
                self.assertTrue(np.array_equal(backend._restore_sky_mask(backend._sky_cache[str(index)]), mask))
            self.assertEqual(len(backend._sky_cache), 32)
            for index in range(32):
                mask = np.zeros((1400, 934), np.uint8)
                mask[index::3, ::2] = 255
                self.assertTrue(np.array_equal(backend._restore_sky_mask(backend._sky_cache[str(index)]), mask))
            self.assertLess(sum(len(item[2]) for item in backend._sky_cache.values()), 64 << 20)
            backend._put_sky_mask("zero", np.zeros((8193, 8193), np.uint8))
            self.assertIn("zero", backend._sky_cache)
            nonbinary = np.full((8193, 8193), 127, np.uint8)
            backend._put_sky_mask("oversize", nonbinary)
            self.assertNotIn("oversize", backend._sky_cache)
            values = np.array([[0, 127, 255]], np.uint8)
            backend._put_sky_mask("nonbinary", values)
            self.assertTrue(np.array_equal(backend._restore_sky_mask(backend._sky_cache["nonbinary"]), values))
            backend._sky_cache.clear()
        image = np.full((8, 8, 3), 24, np.uint8)
        with patch.object(backend, "sky_mask", return_value=np.zeros((8, 8), np.uint8)):
            self.assertIsNone(backend.detection_sky_mask(image))

    def test_vulkan_failure_retries_cpu_and_keeps_actual_backend_cache_separate(self):
        image = np.full((8, 8, 3), 24, np.uint8)
        expected = np.full((8, 8), 255, np.uint8)
        calls = []
        def infer(_image, _ncnn, *, gpu):
            calls.append(gpu)
            if gpu:
                raise RuntimeError("device lost")
            return expected, False
        with backend._sky_lock, patch.object(backend, "_sky_gpu_requested", return_value=True), \
             patch.object(backend, "_sky_mask_once", side_effect=infer), \
             patch.object(backend, "_close_sky_net"), \
             patch("ncnn.get_gpu_count", return_value=1), \
             patch("semantic_mask_cache.load_mask", return_value=None), \
             patch("semantic_mask_cache.save_mask", return_value=False), \
             patch.object(backend, "_sky_gpu_unavailable", False), \
             patch.object(backend, "_sky_net_version", None):
            backend._sky_cache.clear()
            self.assertTrue(np.array_equal(backend.sky_mask(image), expected))
            self.assertEqual(calls, [True, False])
            self.assertTrue(backend.skyseg_runtime_status()["gpu_unavailable"])
            self.assertTrue(np.array_equal(backend.sky_mask(image), expected))
            self.assertEqual(calls, [True, False])
            self.assertTrue(all(key.startswith("CPU:") for key in backend._sky_cache))
            backend._sky_cache.clear()

    def test_model_box_alone_cannot_create_a_diagonal_mask(self):
        image = np.full((64, 96, 3), 24, np.uint8)
        self.assertIsNone(backend._line_from_box(image, (10, 10, 80, 50)))

    def test_empty_semantic_sky_does_not_restrict_stars_or_ground(self):
        stars = np.full((48, 64, 3), 24, np.uint8)
        ground = np.full((48, 64, 3), 185, np.uint8)
        with tempfile.TemporaryDirectory() as directory:
            for label, image in (("stars", stars), ("ground", ground)):
                proxy = Path(directory) / f"{label}.png"
                sidecar = proxy.with_name(f"{proxy.stem}_semantic_sky.png")
                cv2.imwrite(str(proxy), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(sidecar), np.zeros(image.shape[:2], np.uint8))
                self.assertIsNone(backend.alignment_sky_sidecar(proxy))
                with patch.object(backend, "sky_mask", return_value=np.zeros(image.shape[:2], np.uint8)):
                    self.assertIsNone(backend.detection_sky_mask(image))
                    self.assertIsNone(backend.alignment_sky_mask(image))
                    backend.write_alignment_sky_sidecar(image, proxy)
                self.assertFalse(sidecar.exists())

    def test_nonempty_sky_still_restricts_valid_pixels(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        image[0, 0] = 0
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[:24] = 255
        with patch.object(backend, "sky_mask", return_value=mask):
            self.assertTrue(np.array_equal(backend.detection_sky_mask(image), mask))
            aligned = backend.alignment_sky_mask(image)
        self.assertEqual(aligned[0, 0], 0)
        self.assertEqual(aligned[0, 1], 255)
        self.assertEqual(aligned[-1, 1], 0)

    def test_composer_unrestricted_path_skips_old_sky_estimator(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        with patch("meteor_composer.estimate_star_sky_mask", side_effect=AssertionError("old sky estimator"),
                   create=True), patch.object(backend, "detection_sky_mask", return_value=None), \
             patch.object(backend, "detect_pretrained", return_value=backend.PretrainedTrails()) as detector:
            trails, _ = detect_trails(image, image, ranked=True)
        self.assertEqual(trails, [])
        self.assertTrue(np.all(detector.call_args.args[1] == 255))

    def test_temporal_warning_preserves_detection_scope(self):
        result = ScreeningResult("photo.png", [], 0, note="MetDetPy · 检测范围：有效整图（未限定天空）")
        _set_temporal_note(result, "连续运动的飞机/卫星轨迹已自动排除 1 条")
        self.assertIn("检测范围：有效整图（未限定天空）", result.note)
        self.assertIn("已自动排除 1 条", result.note)
        _set_temporal_note(result, "疑似连续飞机/卫星，请复查")
        self.assertEqual(result.note.count("检测范围："), 1)

    def test_fit_recovers_weak_tail_and_respects_actual_line_orientation(self):
        rng = np.random.default_rng(4)
        image = np.clip(rng.normal(24, 1, (80, 140, 3)), 0, 255).astype(np.uint8)
        cv2.line(image, (20, 45), (115, 30), (50, 65, 50), 2, cv2.LINE_AA)
        cv2.line(image, (75, 36), (115, 30), (120, 180, 120), 2, cv2.LINE_AA)
        result = backend._line_from_box(image, (18, 26, 120, 49))
        self.assertIsNotNone(result)
        a, b = sorted(result)
        self.assertLess(a[0], 30)
        self.assertGreater(b[0], 105)
        self.assertGreater(a[1], b[1])  # Opposite of a bounding-box diagonal.

    def test_composition_preserves_model_scores_instead_of_legacy_reranking(self):
        image = np.full((48, 64, 3), 24, np.uint8)
        trails = backend.PretrainedTrails([((10, 20), (40, 24), 86), ((20, 32), (50, 36), 52)])
        app = SimpleNamespace(ranker_model={"fake": True}, _cached_full_image=lambda *_: image)
        with patch("meteor_composer.detect_trails", return_value=(trails, 0)), \
             patch("meteor_composer.estimate_trail_mask_geometry", return_value=(8, 3)), \
             patch("meteor_composer.predict_gradient_boosting", side_effect=AssertionError("reranked")):
            result = MeteorComposer._candidate_worker(app, CancellationToken("test", 1), Path("photo.png"), Path("photo.png"), Path("base.png"), "original")
        self.assertEqual([stroke.auto_score for stroke in result[2]], [86, 52])

    def test_packaging_includes_models_notices_and_corresponding_mpl_source(self):
        from build_windows import pyinstaller_arguments, EXCLUDED_MODULES
        args = pyinstaller_arguments(None)
        for resource in ("model_assets;model_assets", "third_party_licenses;third_party_licenses",
                         "metdetpy_inference.py;third_party_source", "docs/PRETRAINED_MODELS.md;docs"):
            self.assertIn(resource, args)
        self.assertNotIn("onnxruntime", EXCLUDED_MODULES)
        for name in ("skysegsmall_sim-opt-fp16.param", "skysegsmall_sim-opt-fp16.bin", "yolov5s_v2.onnx"):
            self.assertTrue(backend._verified(name).is_file())

    def test_native_input_resets_previous_tile_scale(self):
        from metdetpy_inference import YOLOModel
        model = YOLOModel.__new__(YOLOModel)
        model.c, model.h, model.w = 3, 8, 12
        model.resize, model.scale_h, model.scale_w = True, 3., 4.
        model.unwarning = False
        model.pos_thre, model.nms = .1, False
        model.backend = SimpleNamespace(forward=lambda _: [np.zeros((1, 0, 14), np.float32)])
        model._forward(np.zeros((8, 12, 3), np.uint8))
        self.assertFalse(model.resize)
        self.assertEqual((model.scale_h, model.scale_w), (1, 1))


if __name__ == "__main__":
    unittest.main()
