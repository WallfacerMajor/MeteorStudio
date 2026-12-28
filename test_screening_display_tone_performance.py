"""Byte-exact RAW display tone regression against the pre-optimization algorithm."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import cv2
import numpy as np

from meteor_screening_core import match_screening_display_tone


def baseline_tone(rgb: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Frozen performance-17/baseline-16 implementation, kept independent."""
    def sample(image):
        height, width = image.shape[:2]
        scale = min(1.0, 1400 / max(height, width))
        return cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA) if scale < 1 else image

    source_sample, target_sample = sample(rgb), sample(reference)
    aspect = min(source_sample.shape[1] / source_sample.shape[0],
                 target_sample.shape[1] / target_sample.shape[0])

    def center_crop(image):
        width = max(1, min(image.shape[1], round(image.shape[0] * aspect)))
        left = (image.shape[1] - width) // 2
        return image[:, left:left + width]

    source_sample, target_sample = center_crop(source_sample), center_crop(target_sample)
    maximum = int(np.iinfo(rgb.dtype).max)
    levels = np.arange(maximum + 1, dtype=np.float64)
    percentiles = [0.5, 1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 98,
                   99, 99.5, 99.8, 99.9, 99.95, 99.99, 99.995]
    output = np.empty(rgb.shape, dtype=np.uint8)
    for channel in range(3):
        source_points = np.percentile(source_sample[..., channel], percentiles)
        target_points = np.percentile(target_sample[..., channel], percentiles)
        valid = (source_points > 0) & (source_points < maximum)
        points, first = np.unique(source_points[valid], return_index=True)
        values = target_points[valid][first]
        lut = np.rint(np.interp(levels, np.r_[0, points, maximum],
                                np.r_[0, values, 255])).clip(0, 255).astype(np.uint8)
        output[..., channel] = lut[rgb[..., channel]]
    return output


class DisplayTonePerformanceTests(unittest.TestCase):
    def test_percentile_anchors_are_exact_float64_values(self):
        rng = np.random.default_rng(1711)
        source = rng.integers(0, 65536, (207, 169, 3), dtype=np.uint16)
        source[::3, ::5] = 0
        reference = rng.integers(0, 256, (211, 173, 3), dtype=np.uint8)
        captured = []
        interp = np.interp

        def record(levels, points, values):
            captured.append((points.copy(), values.copy()))
            return interp(levels, points, values)

        with patch('numpy.interp', side_effect=record):
            baseline_tone(source, reference)
            match_screening_display_tone(source, reference)
        self.assertEqual(len(captured), 6)
        for old, new in zip(captured[:3], captured[3:]):
            np.testing.assert_array_equal(old[0], new[0])
            np.testing.assert_array_equal(old[1], new[1])

    def test_exact_for_tiny_extreme_repeated_and_strided_samples(self):
        rng = np.random.default_rng(1709)
        for dtype, maximum in ((np.uint8, 255), (np.uint16, 65535)):
            cases = []
            for height, width in ((1, 1), (1, 3), (2, 2), (7, 5), (37, 29), (301, 251)):
                cases.append(rng.integers(0, maximum + 1, (height, width, 3), dtype=dtype))
            cases.extend((np.zeros((17, 19, 3), dtype),
                          np.full((17, 19, 3), maximum, dtype),
                          rng.choice(np.array([0, 1, maximum // 2, maximum - 1, maximum], dtype=dtype),
                                     size=(101, 91, 3))))
            cases.append(rng.integers(0, maximum + 1, (149, 163, 3), dtype=dtype)[::2, 1::2])
            for index, source in enumerate(cases):
                reference = rng.integers(0, 256, (max(1, source.shape[0] - 1),
                                                  source.shape[1] + 2, 3), dtype=np.uint8)
                with self.subTest(dtype=dtype, index=index):
                    np.testing.assert_array_equal(match_screening_display_tone(source, reference),
                                                  baseline_tone(source, reference))

    def test_exact_with_resampling_and_striped_output(self):
        rng = np.random.default_rng(1710)
        source = rng.integers(0, 65536, (1463, 1501, 3), dtype=np.uint16)
        source[::7, ::5] = 0
        reference = rng.integers(0, 256, (711, 739, 3), dtype=np.uint8)
        np.testing.assert_array_equal(match_screening_display_tone(source, reference),
                                      baseline_tone(source, reference))


if __name__ == '__main__':
    unittest.main()
