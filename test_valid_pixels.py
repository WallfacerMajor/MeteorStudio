"""Exact valid-region semantics for RGB screening and alignment."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import cv2

from valid_pixels import valid_pixel_mask
import pretrained_detection


class ValidPixelMaskTests(unittest.TestCase):
    def test_depth_layout_and_boundaries(self):
        rng = np.random.default_rng(13)
        for dtype in (np.uint8, np.uint16):
            image = rng.integers(0, 8, (21, 31, 3), dtype=dtype)
            image[0, :4] = [(0, 0, 0), (1, 1, 1), (2, 0, 0), (0, 1, 2)]
            for sample in (image, image[:, ::-1], image[::2, ::2]):
                old = ((sample.max(axis=2) > 1) * 255).astype(np.uint8)
                np.testing.assert_array_equal(valid_pixel_mask(sample), old)
        empty = np.empty((0, 3, 3), np.uint8)
        np.testing.assert_array_equal(valid_pixel_mask(empty),
                                      ((empty.max(axis=2) > 1) * 255).astype(np.uint8))
        singleton = np.array([[[1], [255], [256]]], np.uint16)
        region = singleton.astype(np.uint8, copy=False)
        old_region = cv2.resize(region, (3, 1), interpolation=cv2.INTER_NEAREST)
        self.assertEqual(old_region.ndim, 2)

    def test_alignment_keeps_empty_sky_semantics(self):
        image = np.array([[[0, 0, 0], [1, 1, 1], [2, 0, 0]]], np.uint8)
        with patch.object(pretrained_detection, "detection_sky_mask",
                          return_value=np.full((1, 3), 255, np.uint8)):
            np.testing.assert_array_equal(pretrained_detection.alignment_sky_mask(image),
                                          [[0, 0, 255]])
        with patch.object(pretrained_detection, "detection_sky_mask", return_value=None):
            self.assertIsNone(pretrained_detection.alignment_sky_mask(image))

    def test_same_size_singleton_region_cache_key(self):
        image = np.full((3, 5, 3), 24, np.uint8)
        model = SimpleNamespace(forward=lambda _:
            (np.empty((0, 4), np.float32), np.empty((0, 9), np.float32)))
        for region in (np.array([[[1], [255], [256], [0], [2]]], np.uint16).repeat(3, axis=0),
                       np.ones((3, 5, 1), np.uint8) * 255):
            old_sky = cv2.resize(region.astype(np.uint8), (5, 3),
                                 interpolation=cv2.INTER_NEAREST) > 0
            with patch.object(pretrained_detection, "_asset_version", return_value=(("test", 1),)):
                pretrained_detection._meteor_cache.clear()
                self.assertEqual(pretrained_detection.detect_pretrained(
                    image, region, screening_model=model), [])
                key = next(iter(pretrained_detection._meteor_cache))
                self.assertEqual(key[2], pretrained_detection._key(old_sky))
        pretrained_detection._meteor_cache.clear()

    def test_candidate_sample_point_boundary(self):
        predictions = np.zeros((1, 9), np.float32)
        predictions[0, 0] = .9
        model = SimpleNamespace(forward=lambda _:
            (np.array([[0, 0, 21, 3]]), predictions))
        region = np.full((3, 21), 255, np.uint8)
        with patch.object(pretrained_detection, "_asset_version", return_value=(("test", 2),)), \
             patch.object(pretrained_detection, "_line_from_box", return_value=((0, 1), (20, 1))):
            for black, expected in ((0, 1), (1, 1), (2, 0)):
                image = np.full((3, 21, 3), 20, np.uint8)
                image[1, :black] = 1
                pretrained_detection._meteor_cache.clear()
                result = pretrained_detection.detect_pretrained(image, region, screening_model=model)
                self.assertEqual(len(result), expected)
        pretrained_detection._meteor_cache.clear()


if __name__ == "__main__":
    unittest.main()
