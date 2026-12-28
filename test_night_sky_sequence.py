"""Night segmentation, fixed-camera evidence, and optional sky provider."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from night_sky import multiview_probability, refine_sky
from sky_sequence import AlignmentSkySequence, SceneLightVariance, estimate_ground, track_ground_evidence


def night_scene():
    height, width = 150, 230
    image = np.full((height, width, 3), (26, 31, 44), dtype=np.uint8)
    sky = np.full((height, width), 255, dtype=np.uint8)
    silhouette = np.array([[0, 94], [55, 99], [94, 80], [121, 104],
                           [174, 73], [229, 102], [229, 149], [0, 149]])
    cv2.fillPoly(sky, [silhouette], 0)
    image[sky == 0] = (13, 9, 6)
    for x in range(8, 215, 23):
        for y in (15, 39):
            image[y + x % 8, x] = (56, 61, 77)
    return image, sky


class NightSkySequenceTests(unittest.TestCase):
    def setUp(self):
        self.rgb, self.sky = night_scene()

    def test_dark_views_fuse_independent_probabilities_without_clipping_reliable_sky(self):
        original = np.where(self.sky > 0, .78, .08).astype(np.float32)
        lifted = original.copy()
        local = original.copy()
        lifted[25:40, 80:130] = .23
        local[25:40, 80:130] = .4
        lifted[67:78, 105:119] = .86
        local[67:78, 105:119] = .89
        original[67:78, 105:119] = .20
        observations = iter((original, lifted, local))
        originals = self.rgb.copy()
        calls = []

        def predict(rgb):
            calls.append(rgb.copy())
            return next(observations)

        fused = multiview_probability(self.rgb, predict)
        self.assertEqual(len(calls), 3)
        np.testing.assert_array_equal(originals, self.rgb)
        self.assertFalse(np.array_equal(calls[1], calls[2]))
        self.assertGreater(fused[31, 100], .5)
        self.assertGreater(fused[72, 110], .5)
        self.assertLess(fused[125, 110], .5)

    def test_two_uninformative_dark_views_do_not_replace_a_semantic_boundary(self):
        original = np.where(self.sky > 0, .90, .08).astype(np.float32)
        collapsed = np.full_like(original, .05)
        outputs = iter((original, collapsed, collapsed))
        result = multiview_probability(self.rgb, lambda _: next(outputs))
        np.testing.assert_array_equal(result >= .5, self.sky > 0)

    def test_guided_processing_resolves_source_silhouette_and_cleans_isolated_pixels(self):
        source = cv2.resize(self.rgb, (690, 450), interpolation=cv2.INTER_NEAREST)
        prior = cv2.resize(self.sky / 255., (92, 60), interpolation=cv2.INTER_AREA).astype(np.float32)
        prior[8, 12] = .1
        prior[55, 16] = .9
        result, _ = refine_sky(source, prior)
        known = cv2.resize(self.sky, (690, 450), interpolation=cv2.INTER_NEAREST)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(np.mean(result == known), .97)
        self.assertEqual(result[58, 93], 255)
        self.assertEqual(result[408, 125], 0)
        empty, _ = refine_sky(source, np.zeros_like(prior))
        self.assertFalse(np.any(empty))

    def test_soft_ground_uses_trimmed_stack_and_protects_crossing_line(self):
        samples = [self.rgb.copy() for _ in range(7)]
        samples[0][5:18, 10:25] = (245, 225, 215)
        for index, frame in enumerate(samples):
            frame[112:124, 159:168] = (30 + index * 12, 25, 12)

        def segment(stacked):
            np.testing.assert_allclose(stacked[10, 16], self.rgb[10, 16], atol=2)
            return self.sky

        evidence = estimate_ground(samples, segment=segment, semantic_sky=self.sky)
        self.assertIsNotNone(evidence)
        self.assertEqual(evidence.ground.dtype, np.float32)
        self.assertGreater(evidence.ground[127, 77], .8)
        self.assertLess(evidence.ground[50, 77], .01)
        crossing = track_ground_evidence(evidence.ground, [.35, .30, .35, .90])
        self.assertLess(np.percentile(crossing, 10), .05)
        self.assertGreater(np.max(crossing), .80)
        self.assertGreater(evidence.light_variance[118, 163], evidence.light_variance[60, 163])

    def test_camera_shift_and_empty_semantics_never_invent_ground(self):
        shifted = np.roll(self.rgb, 30, axis=1)
        images = [self.rgb, self.rgb, shifted]
        self.assertIsNone(estimate_ground(images, segment=lambda _: self.sky, semantic_sky=self.sky))
        self.assertIsNone(estimate_ground([self.rgb] * 3, segment=lambda _: np.zeros_like(self.sky)))

    def test_alignment_only_reuses_stack_if_source_matches_scene(self):
        with patch("pretrained_detection.sky_mask", return_value=self.sky):
            sequence = AlignmentSkySequence([self.rgb] * 3)
        self.assertIsNotNone(sequence.for_image(self.rgb))
        self.assertIsNone(sequence.for_image(np.roll(self.rgb, 35, axis=0)))

    def test_stationary_denoised_edge_can_extend_a_measured_dark_ridge(self):
        height, width = 150, 250
        step = (105 + np.round(5 * np.sin(np.arange(width) * .013))).astype(int)
        ground = np.arange(height)[:, None] >= step[None]
        frame = np.repeat(np.where(ground, 2, 9).astype(np.uint8)[..., None], 3, axis=2)
        mark = np.full(ground.shape, 255, np.uint8)
        mark[ground & (np.arange(width)[None] < 48)] = 0
        mark[ground & (np.arange(width)[None] > 218)] = 0
        samples = [np.clip(frame.astype(np.int16) + rng.integers(-1, 2, frame.shape), 0, 255).astype(np.uint8)
                   for rng in (np.random.default_rng(seed) for seed in range(7))]
        evidence = estimate_ground(samples, segment=lambda _: mark)
        self.assertIsNotNone(evidence)
        self.assertGreater(float(np.median(evidence.ground[125, 75:210])), .80)
        self.assertLess(float(np.max(evidence.ground[95, 75:210])), .05)

    def test_light_variance_accepts_native_monochrome_decoder(self):
        values = SceneLightVariance(230)
        gray = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2GRAY)
        for index in range(9):
            frame = gray.copy()
            frame[110:123, 125:133] = index * 14
            values.update(frame, bgr=True)
        self.assertEqual(values.count, 9)
        self.assertEqual(values.variance()[70, 125], 0)
        self.assertGreater(values.variance()[115, 129], 900)

    def test_optional_onnx_output_matches_source_geometry(self):
        try:
            from onnx import TensorProto, helper, save
            import onnxruntime
        except ImportError:
            self.skipTest("optional ONNX model construction dependencies unavailable")
        from sky_onnx import model_identity, model_predictor

        shape = [1, 3, 64, 64]
        node = helper.make_node("ReduceMean", ["image"], ["sky"], axes=[1], keepdims=1)
        graph = helper.make_graph([node], "test-sky",
                                  [helper.make_tensor_value_info("image", TensorProto.FLOAT, shape)],
                                  [helper.make_tensor_value_info("sky", TensorProto.FLOAT, [1, 1, 64, 64])])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sky.onnx"
            save(model, path)
            source = np.full((90, 140, 3), 210, dtype=np.uint8)
            source[55:] = 45
            with patch.dict(os.environ, {"METEOR_SKYSEG_ONNX": str(path)}):
                identity = model_identity()
                predictor = model_predictor(identity)
                probability = predictor(source)
                mask, _ = refine_sky(source, probability)
                self.assertEqual(mask.shape, source.shape[:2])
                self.assertTrue(np.all(mask[0]))
                self.assertFalse(np.any(mask[-1]))
            model_predictor.cache_clear()

    def test_frozen_external_cache_fingerprints_native_runtime_even_without_dml(self):
        import sys
        from types import SimpleNamespace

        from pretrained_detection import backend_signature
        from semantic_mask_cache import _identity
        from sky_onnx import frozen_runtime_fingerprint

        with tempfile.TemporaryDirectory() as folder:
            runtime = Path(folder) / "onnxruntime"
            native = runtime / "capi"
            native.mkdir(parents=True)
            library = native / "onnxruntime_pybind11_state.pyd"
            library.write_bytes(b"CPU runtime version 1")
            origin = runtime / "__init__.py"
            model = Path(folder) / "model.onnx"
            model.touch()
            with patch.dict(os.environ, {"METEOR_SKYSEG_ONNX": str(model), "METEOR_SKYSEG_ONNX_DML": "0"}), \
                 patch.object(sys, "frozen", True, create=True), \
                 patch("sky_onnx.importlib.util.find_spec", return_value=SimpleNamespace(origin=str(origin))):
                self.assertFalse(origin.exists())
                cpu_version = frozen_runtime_fingerprint()
                previous_signature = backend_signature()
                self.assertEqual(cpu_version, frozen_runtime_fingerprint())
                self.assertTrue(cpu_version.startswith("onnxruntime-native-sha256:"))
                previous_stat = library.stat()
                library.write_bytes(b"CPU runtime version 2")
                os.utime(library, ns=(previous_stat.st_atime_ns, previous_stat.st_mtime_ns + 1_000_000_000))
                new_cpu_version = frozen_runtime_fingerprint()
                self.assertNotEqual(cpu_version, new_cpu_version)
                self.assertNotEqual(previous_signature, backend_signature())
                image_key, shape = "d" * 32, (32, 64)
                self.assertNotEqual(_identity(image_key, shape, cpu_version, "ONNXCPU"),
                                    _identity(image_key, shape, new_cpu_version, "ONNXCPU"))
                (native / "DirectML.dll").write_bytes(b"DirectML runtime")
                self.assertNotEqual(new_cpu_version, frozen_runtime_fingerprint())

    def test_macos_runtime_fingerprints_include_dylibs_and_ncnn_extension(self):
        import sys
        from types import SimpleNamespace

        from pretrained_detection import _runtime_fingerprint, _sky_gpu_requested
        from sky_onnx import frozen_runtime_fingerprint, requested_backend

        with tempfile.TemporaryDirectory() as folder:
            for module, path in (("onnxruntime", "capi/libonnxruntime.1.dylib"),
                                 ("ncnn", "ncnn.cpython-312-darwin.so")):
                with self.subTest(module=module):
                    package = Path(folder) / module
                    native = package / path
                    native.parent.mkdir(parents=True)
                    native.write_bytes(b"first runtime version")
                    spec = SimpleNamespace(origin=str(package / "__init__.py"))
                    with (patch.object(sys, "platform", "darwin"),
                          patch("sky_onnx.importlib.util.find_spec", return_value=spec),
                          patch.dict(os.environ, {"METEOR_SKYSEG_ONNX_DML": "1",
                                                  "METEOR_SKYSEG_VULKAN_FP32": "1"})):
                        self.assertEqual(requested_backend(), "ONNXCPU")
                        self.assertFalse(_sky_gpu_requested())
                        metadata_before = _runtime_fingerprint(module)
                        frozen_before = frozen_runtime_fingerprint() if module == "onnxruntime" else None
                        native.write_bytes(b"new runtime version with updated bytes")
                        self.assertNotEqual(metadata_before, _runtime_fingerprint(module))
                        if module == "onnxruntime":
                            self.assertIsNotNone(frozen_before)
                            self.assertNotEqual(frozen_before, frozen_runtime_fingerprint())


if __name__ == "__main__":
    unittest.main()
