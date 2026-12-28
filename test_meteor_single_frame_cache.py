"""Focused lossless persistence and invalidation for single-frame model evidence."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import pretrained_detection as detector
from persistent_cache import get_cache


class SingleFrameCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        env = patch.dict(os.environ, {
            "METEOR_CACHE_DIR": str(Path(self.temp.name) / "cache"),
            "METEOR_CACHE_CONFIG": str(Path(self.temp.name) / "settings.json"),
            "APPDATA": str(Path(self.temp.name) / "app"),
            "LOCALAPPDATA": str(Path(self.temp.name) / "local"),
            "METEOR_CACHE_MIN_FREE_GB": "0",
            "METEOR_CACHE_DISABLE": "0",
            "METEOR_DISABLE_PRETRAINED": "0",
        })
        env.start()
        self.addCleanup(env.stop)
        with detector._meteor_lock:
            detector._meteor_cache.clear()
            detector._meteor_disk_fingerprints.clear()
        self.image = np.full((48, 64, 3), 24, np.uint8)
        self.region = np.full((48, 64), 255, np.uint8)

    def model(self, provider="CPUExecutionProvider", *, nms=True, fail=False):
        calls = []
        def forward(_bgr):
            calls.append(1)
            if fail:
                raise RuntimeError("model failed")
            return np.array([[8, 17, 54, 30]], np.float32), np.array([[.93] + [0.] * 8], np.float32)
        session = SimpleNamespace(get_providers=lambda: [provider])
        backend = SimpleNamespace(device=provider, model_session=session,
                                  input_shape=[[1, 3, 640, 640]])
        model = SimpleNamespace(backend=backend, forward=forward, dtype=np.float32,
                                nms=nms, multiscale_pred=2, multiscale_partition=2,
                                pos_thre=.1, nms_thre=.45, hw_tolerance=.2,
                                input_color_order="rgb")
        return model, calls

    def test_reuses_identical_evidence_after_memory_clear(self):
        model, calls = self.model()
        with patch.object(detector, "_line_from_box", return_value=((10, 20), (50, 26))):
            first = detector.detect_pretrained(self.image, self.region, screening_model=model)
            self.assertEqual(len(first), 1)
            self.assertEqual(len(calls), 1)
            self.assertGreater(get_cache().stats()["entries"], 0)
            with detector._meteor_lock:
                detector._meteor_cache.clear()
            second = detector.detect_pretrained(self.image, self.region, screening_model=model)
            self.assertEqual(len(calls), 1)
            self.assertEqual(list(first), list(second))
            self.assertEqual(first.evidence, second.evidence)

    def test_zero_candidates_are_cached_and_inputs_isolated(self):
        model, calls = self.model()
        with patch.object(detector, "_line_from_box", return_value=None):
            self.assertEqual(detector.detect_pretrained(self.image, self.region, screening_model=model), [])
            with detector._meteor_lock:
                detector._meteor_cache.clear()
            self.assertEqual(detector.detect_pretrained(self.image, self.region, screening_model=model), [])
            self.assertEqual(len(calls), 1)
            changed = self.image.copy()
            changed[0, 0, 0] += 1
            detector.detect_pretrained(changed, self.region, screening_model=model)
            detector.detect_pretrained(self.image, np.zeros_like(self.region), screening_model=model)
            other, other_calls = self.model("DmlExecutionProvider")
            detector.detect_pretrained(self.image, self.region, screening_model=other)
            self.assertEqual((len(calls), len(other_calls)), (3, 1))

    def test_damaged_payload_and_failed_inference_never_become_hits(self):
        model, calls = self.model()
        with patch.object(detector, "_line_from_box", return_value=None):
            detector.detect_pretrained(self.image, self.region, screening_model=model)
            with detector._meteor_lock:
                detector._meteor_cache.clear()
            identity = detector._meteor_cache_identity(model, detector._asset_version("manifest.json", "yolov5s_v2.onnx"))
            key = detector._meteor_disk_key(detector._meteor_disk_fingerprint(model, identity[0]),
                                            detector._key(self.image), detector._key(self.region != 0))
            self.assertTrue(get_cache().put("meteor_single_frame_v1", key, b'{"version":1,"rows":["bad"]}'))
            detector.detect_pretrained(self.image, self.region, screening_model=model)
            self.assertEqual(len(calls), 2)
        with detector._meteor_lock:
            detector._meteor_cache.clear()
        failed, failed_calls = self.model(nms=False, fail=True)
        with patch.object(detector, "_log_once"):
            self.assertIsNone(detector.detect_pretrained(self.image, self.region, screening_model=failed))
            self.assertIsNone(detector.detect_pretrained(self.image, self.region, screening_model=failed))
        self.assertEqual(len(failed_calls), 2)

    def test_backend_swallowed_failure_is_not_cached_as_zero(self):
        model, calls = self.model(nms=False)
        def incomplete(_bgr):
            calls.append(1)
            model.last_forward_complete = False
            return np.empty((0, 4), np.float32), np.empty((0, 9), np.float32)
        model.forward = incomplete
        with patch.object(detector, "_log_once"):
            self.assertIsNone(detector.detect_pretrained(self.image, self.region, screening_model=model))
            self.assertIsNone(detector.detect_pretrained(self.image, self.region, screening_model=model))
        self.assertEqual(len(calls), 2)
        self.assertEqual(get_cache().stats()["entries"], 0)


if __name__ == "__main__":
    unittest.main()
