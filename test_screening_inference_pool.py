"""Focused screening provider fallback tests; no model weights or GUI needed."""
import unittest
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from meteor_screening import ScreeningInferencePool
import meteor_screening_core as screening_core


class ScreeningBackendFallbackTests(unittest.TestCase):
    def test_idle_pool_expires_and_low_memory_skips_retention(self):
        screening_core._reusable_inference_sessions.clear()
        try:
            with patch("pretrained_detection.configured", return_value=True), \
                 patch("screening_inference_backend.create_screening_model", return_value=(object(), "CPUExecutionProvider")), \
                 patch("meteor_screening_core._inference_session_signature", return_value="model-idle"), \
                 patch("meteor_screening_core._INFERENCE_SESSION_TTL", 0.05):
                with patch("meteor_screening_core.psutil.virtual_memory", return_value=SimpleNamespace(available=1 << 30)):
                    low = ScreeningInferencePool(2)
                    low.prepare()
                    low.release()
                    self.assertFalse(screening_core._reusable_inference_sessions)
                with patch("meteor_screening_core.psutil.virtual_memory", return_value=SimpleNamespace(available=4 << 30)):
                    retained = ScreeningInferencePool(2)
                    retained.prepare()
                    retained.release()
                    self.assertEqual(len(screening_core._reusable_inference_sessions), 1)
                    time.sleep(0.15)
                    self.assertFalse(screening_core._reusable_inference_sessions)
        finally:
            screening_core._reusable_inference_sessions.clear()

    def test_verified_session_is_reused_only_for_same_model_and_provider(self):
        creations = []
        def create(*, force_cpu=False):
            model = object()
            creations.append(model)
            return model, "CPUExecutionProvider"
        screening_core._reusable_inference_sessions.clear()
        try:
            with patch("pretrained_detection.configured", return_value=True), \
                 patch("screening_inference_backend.create_screening_model", side_effect=create), \
                 patch("screening_inference_backend.requested_provider", return_value="CPUExecutionProvider"), \
                 patch("meteor_screening_core._inference_session_signature", return_value="model-a"), \
                 patch("meteor_screening_core.psutil.virtual_memory", return_value=SimpleNamespace(available=4 << 30)):
                first = ScreeningInferencePool(2)
                first.prepare()
                first.release()
                second = ScreeningInferencePool(2)
                second.prepare()
                reused = second.available.get_nowait()
                self.assertIs(reused[0], creations[0])
                second.available.put(reused)
                self.assertEqual(len(creations), 1)
                second.release()
            with patch("pretrained_detection.configured", return_value=True), \
                 patch("screening_inference_backend.create_screening_model", side_effect=create), \
                 patch("screening_inference_backend.requested_provider", return_value="CPUExecutionProvider"), \
                 patch("meteor_screening_core._inference_session_signature", return_value="model-b"):
                third = ScreeningInferencePool(2)
                third.prepare()
                self.assertEqual(len(creations), 2)
        finally:
            screening_core._reusable_inference_sessions.clear()

    def setUp(self):
        self.image = np.zeros((8, 8, 3), np.uint8)
        self.region = np.full((8, 8), 255, np.uint8)

    def test_dml_failure_retries_cpu_and_never_recreates_dml(self):
        creations = []
        dml = object()
        cpu_first = object()
        cpu_second = object()

        def create(*, force_cpu=False):
            creations.append(force_cpu)
            if len(creations) == 1:
                return dml, "DmlExecutionProvider"
            return (cpu_first if len(creations) == 2 else cpu_second), "CPUExecutionProvider"

        def detect(_image, _region, *, screening_model):
            return None if screening_model is dml else []

        pool = ScreeningInferencePool(2)
        with patch("pretrained_detection.configured", return_value=True), patch(
            "screening_inference_backend.create_screening_model", side_effect=create
        ), patch("pretrained_detection.detect_pretrained", side_effect=detect), patch(
            "meteor_screening.append_runtime_log"
        ):
            self.assertEqual(pool.detect(self.image, self.region), [])
            self.assertTrue(pool.force_cpu)
            self.assertEqual(pool.backend, "CPUExecutionProvider")
            self.assertEqual(creations, [False, True])
            # Hold the first CPU session to force creation of the second.
            held = pool.available.get_nowait()
            self.assertEqual(pool.detect(self.image, self.region), [])
            self.assertEqual(creations, [False, True, True])
            pool.available.put(held)

    def test_failed_cpu_replacement_does_not_return_broken_dml(self):
        dml = object()
        def create(*, force_cpu=False):
            if force_cpu:
                raise RuntimeError("CPU setup failed")
            return dml, "DmlExecutionProvider"

        pool = ScreeningInferencePool(2)
        with patch("pretrained_detection.configured", return_value=True), patch(
            "screening_inference_backend.create_screening_model", side_effect=create
        ), patch("pretrained_detection.detect_pretrained", return_value=None), patch(
            "meteor_screening.append_runtime_log"
        ):
            self.assertIsNone(pool.detect(self.image, self.region))
            self.assertTrue(pool.failed)
            self.assertTrue(pool.available.empty())
            self.assertIsNone(pool.detect(self.image, self.region))


if __name__ == "__main__":
    unittest.main()
