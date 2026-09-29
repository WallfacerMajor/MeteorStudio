"""Targeted backend contracts; real-photo/Tk acceptance is run separately."""
import json
import os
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
    pretrained_screening_candidates, screening_candidate_from_json,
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
        with patch.object(backend, "_meteor_net", SimpleNamespace(forward=forward)):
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

    def test_model_box_alone_cannot_create_a_diagonal_mask(self):
        image = np.full((64, 96, 3), 24, np.uint8)
        self.assertIsNone(backend._line_from_box(image, (10, 10, 80, 50)))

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
