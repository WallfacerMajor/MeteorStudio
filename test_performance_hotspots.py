import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from meteor_screening import read_screening_image
from white_balance import _lut_for_gains, apply_lut, decode_srgb, encode_srgb, gains_for, make_lut

ARTIFACTS = Path(__file__).parent / "review-artifacts" / "rework-speed-01"


class PerformanceCorrectnessTests(unittest.TestCase):
    def test_every_uint16_screening_value_matches_old_float_pipeline(self):
        values = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        rgb = np.stack((values, values[::-1], values.T), axis=2)
        old = rgb.astype(np.float32)
        old *= 255.0 / 65535
        old = np.nan_to_num(old).clip(0, 255).astype(np.uint8)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            path = Path(directory) / "all-values.tif"
            tifffile.imwrite(path, rgb, photometric="rgb")
            np.testing.assert_array_equal(read_screening_image(path), old)
        self.assertEqual(np.unique(values).size, 65536)

    def test_cached_lut_matches_original_formula_and_is_bounded(self):
        _lut_for_gains.cache_clear()
        settings = {"warmth": 27, "tint": -13, "neutral": [1.12, .98, .88],
                    "neutral_strength": 70}
        linear = decode_srgb(np.arange(65536, dtype=np.float64) / 65535)
        expected = np.rint(encode_srgb(np.minimum(
            linear[:, None] * gains_for(settings), 1)) * 65535).clip(0, 65535).astype(np.uint16)
        first = make_lut(settings)
        np.testing.assert_array_equal(first, expected)
        self.assertIs(first, make_lut(dict(settings, equipment={"camera": "other"})))
        self.assertFalse(first.flags.writeable)
        sample = np.array([[[0, 257, 65535], [1234, 32000, 60000]]], dtype=np.uint16)
        np.testing.assert_array_equal(apply_lut(sample, first), apply_lut(sample, expected))
        for warmth in range(-50, 51):
            make_lut({"warmth": warmth})
        self.assertLessEqual(_lut_for_gains.cache_info().currsize, 32)


if __name__ == "__main__":
    unittest.main()
