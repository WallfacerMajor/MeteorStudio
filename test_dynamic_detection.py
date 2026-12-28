import unittest
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer_core import detect_trails


class DynamicDetectionTests(unittest.TestCase):
    def test_fallback_keeps_faint_core_and_ignores_identical_background(self):
        base = np.random.default_rng(8083).integers(10, 30, (100, 160, 3), dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (30, 42), (110, 42), (100, 100, 100), 1)
        region = np.full(base.shape[:2], 255, np.uint8)
        with patch("pretrained_detection.detect_pretrained", return_value=None):
            self.assertEqual(detect_trails(base, base, ranked=True, valid_region=region), ([], 0))
            trails, _ = detect_trails(source, base, ranked=True, valid_region=region)
        (start, end, _), = trails
        start, end = sorted((start, end))
        self.assertLessEqual(start[0], 34)
        self.assertGreaterEqual(end[0], 106)
        self.assertLessEqual(max(abs(start[1] - 42), abs(end[1] - 42)), 2)

    def test_low_sky_trail_survives_and_ground_follows_skyseg_scope(self):
        base = np.random.default_rng(6021).integers(10, 30, (500, 800, 3), dtype=np.uint8)
        source = base.copy()
        cv2.line(source, (130, 400), (135, 450), (255, 240, 220), 2, cv2.LINE_AA)
        cv2.line(source, (300, 480), (600, 490), (255, 255, 255), 3, cv2.LINE_AA)
        semantic = np.zeros(source.shape[:2], np.uint8)
        semantic[:465] = 255
        with patch("pretrained_detection.detect_pretrained", return_value=None), patch(
                "pretrained_detection.sky_mask", return_value=semantic) as skyseg:
            trails, _ = detect_trails(source, base, ranked=True)
            self.assertIs(skyseg.call_args.args[0], source)
            self.assertTrue(any(110 < (a[0] + b[0]) / 2 < 155 for a, b, _ in trails))
            self.assertFalse(any((a[1] + b[1]) / 2 > 465 for a, b, _ in trails))

            skyseg.return_value = np.zeros_like(semantic)
            unrestricted, _ = detect_trails(source, base, ranked=True)
            self.assertTrue(any((a[1] + b[1]) / 2 > 465 for a, b, _ in unrestricted))

            skyseg.reset_mock()
            explicit, _ = detect_trails(source, base, ranked=True, valid_region=semantic)
            self.assertEqual(explicit, trails)
            skyseg.assert_not_called()
