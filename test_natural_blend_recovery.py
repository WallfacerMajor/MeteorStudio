"""Targeted regressions for raw alignment results and natural auto blending."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from meteor_blending import remove_mask_stars
from meteor_composer_core import (
    Stroke,
    analyze_meteor_blend_parameters, auto_optimized_stroke, compose_meteor_sources,
    source_local_meteor_signal,
)


class NaturalBlendRecoveryTests(unittest.TestCase):
    def test_auto_cleanup_profile_and_feather_floor_preserve_manual_choice(self):
        base = np.full((90, 180, 3), 36, np.uint8)
        source = base.copy()
        cv2.line(source, (24, 48), (152, 42), (215, 225, 238), 3, cv2.LINE_AA)
        stroke = Stroke([(24 / 179, 48 / 89), (152 / 179, 42 / 89)], 14, 1)
        result = analyze_meteor_blend_parameters(source, base, stroke)
        self.assertGreaterEqual(result["cleanup"], 28)
        self.assertLessEqual(result["cleanup"], 60)
        # The profile no longer grows a 12px hard support into a 5px feather;
        # manual feather remains untouched below.
        self.assertGreaterEqual(result["feather"], 1)
        self.assertLessEqual(result["feather"], 3)
        automatic = auto_optimized_stroke(Stroke(stroke.points, 12, 3, auto_feather=3))
        manual = auto_optimized_stroke(Stroke(stroke.points, 12, 3, auto_feather=3, feather_manual=True))
        self.assertGreaterEqual(automatic.feather, 5)
        self.assertEqual(manual.feather, 3)

    def test_star_removal_accepts_grayscale_patch(self):
        patch = np.full((48, 90), 25, np.uint8)
        cv2.circle(patch, (60, 32), 2, 255, -1)
        result = remove_mask_stars(patch, np.ones(patch.shape, np.float32), [(10, 22), (48, 22)], 16, 100)
        self.assertEqual(result.shape, patch.shape)
        self.assertEqual(result.dtype, patch.dtype)

    def test_source_local_extraction_prevents_single_green_channel_artifact(self):
        # The source has a green sky cast while the selected clean base has a
        # different colour balance.  RGB subtraction against that base would
        # leave only green at the meteor core.  The source-local extractor
        # must keep the near-neutral trail and its faint tail instead.
        source = np.empty((45, 90, 3), np.float32)
        source[:] = (40, 80, 40)
        cv2.line(source, (12, 22), (77, 22), (120, 190, 120), 3, cv2.LINE_AA)
        cv2.line(source, (12, 26), (77, 26), (52, 96, 52), 1, cv2.LINE_AA)
        alpha = np.zeros(source.shape[:2], np.float32)
        cv2.line(alpha, (8, 24), (81, 24), 1.0, 11, cv2.LINE_AA)
        signal = source_local_meteor_signal(source, alpha)
        old_destination_difference = np.maximum(source[22, 45] - np.array((135, 95, 135)), 0.0)
        self.assertEqual(int(np.count_nonzero(old_destination_difference)), 1)
        core = signal[22, 45]
        self.assertGreater(float(core[0]), 1.0)
        self.assertGreater(float(core[2]), 1.0)
        self.assertLess(float(core[1] / min(core[0], core[2])), 1.20)
        tail = signal[26, 45]
        self.assertGreater(float(tail.mean()), 1.0)
        self.assertLess(float(tail[1] / min(tail[0], tail[2])), 1.20)

    def test_source_local_extraction_scales_to_16_bit_without_clipping_hue(self):
        source8 = np.empty((37, 72, 3), np.float32)
        source8[:] = (35, 74, 35)
        cv2.line(source8, (9, 18), (62, 18), (118, 185, 118), 3, cv2.LINE_AA)
        alpha = np.zeros(source8.shape[:2], np.float32)
        cv2.line(alpha, (5, 18), (66, 18), 1.0, 10, cv2.LINE_AA)
        low = source_local_meteor_signal(source8, alpha)
        high = source_local_meteor_signal(source8 * 257.0, alpha)
        np.testing.assert_allclose(high / 257.0, low, rtol=1e-4, atol=1e-3)
        self.assertGreater(float(high[18, 35, 0]), 0.0)
        self.assertLess(float(high[18, 35, 1] / min(high[18, 35, 0], high[18, 35, 2])), 1.20)


if __name__ == "__main__":
    unittest.main()
