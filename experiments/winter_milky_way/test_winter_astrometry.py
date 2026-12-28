"""Focused tests for local solve geometry, evidence gating, and Tk target action."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import cv2

from experiments.winter_milky_way.winter_astrometry import (
    parse_ini, sky_to_crop, located_targets, _unique_matches, _read_rgb, _prepare_crop,
)


class AstrometryTests(unittest.TestCase):
    def test_off_center_star_crop_preserves_full_image_origin(self):
        image = np.zeros((300, 500, 3), np.uint8)
        _, info = _prepare_crop(image, .4, .4, center_xy=(.5, .2))
        self.assertEqual(info, (150, 0, 200, 120, 2))
        _, centered = _prepare_crop(image, .4, .4)
        self.assertEqual(centered, (150, 90, 200, 120, 2))
        with self.assertRaises(ValueError):
            _prepare_crop(image, .4, .4, center_xy=(.5, 1.2))

    def test_read_rgb_from_unicode_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "银拱对齐" / "星点.png"
            path.parent.mkdir()
            expected = np.zeros((12, 16, 3), np.uint8)
            expected[3:8, 4:10] = (23, 91, 217)
            encoded = cv2.imencode(".png", cv2.cvtColor(expected, cv2.COLOR_RGB2BGR))[1]
            path.write_bytes(encoded.tobytes())
            np.testing.assert_array_equal(_read_rgb(path), expected)

    def test_unique_matches_reject_offset_and_duplicate_observations(self):
        rng = np.random.default_rng(7)
        predicted = rng.uniform(20, 800, (60, 2))
        observed = predicted+rng.normal(0, 1, predicted.shape)
        count, median = _unique_matches(predicted, observed)
        self.assertEqual(count, 60)
        self.assertLess(median, 3)
        self.assertLess(_unique_matches(predicted+np.array([65, -90]), observed)[0], 5)
        count, _ = _unique_matches(predicted[:5], observed[:1])
        self.assertEqual(count, 1)

    def test_fits_y_flip_and_catalogue_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            ini = Path(directory) / "solved.ini"
            ini.write_text("PLTSOLVD=T\nCRPIX1=51\nCRPIX2=41\nCRVAL1=98\nCRVAL2=5\n"
                           "CD1_1=-0.1\nCD1_2=0\nCD2_1=0\nCD2_2=0.1\n")
            wcs = parse_ini(ini)
            x, y, valid = sky_to_crop([98], [5], wcs, 80)
            self.assertAlmostEqual(x[0], 50)
            self.assertAlmostEqual(y[0], 39)
            self.assertGreater(valid[0], 0)
            names = [item["name"] for item in located_targets(wcs, (0, 0, 100, 80, 1), (100, 80))]
            self.assertIn("玫瑰星云", names)
            ini.write_text("PLTSOLVD=F\n")
            with self.assertRaises(ValueError):
                parse_ini(ini)

if __name__ == "__main__":
    unittest.main()
