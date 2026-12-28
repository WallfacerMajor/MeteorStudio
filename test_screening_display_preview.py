"""Display-only RAW tone and decode regressions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_screening_core import (
    match_screening_display_tone, read_screening_display_image, read_screening_image,
)


class ScreeningDisplayToneTests(unittest.TestCase):
    def test_display_raw_has_16bit_no_auto_bright_while_analysis_policy_is_unchanged(self):
        calls = []
        class Raw:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def postprocess(self, **kwargs):
                calls.append(kwargs)
                return np.full((24, 36, 3), 12000 if kwargs['output_bps'] == 16 else 120,
                               np.uint16 if kwargs['output_bps'] == 16 else np.uint8)
        reference = np.full((12, 18, 3), 45, np.uint8)
        with patch('meteor_screening_core.rawpy.imread', return_value=Raw()):
            display = read_screening_display_image(Path('frame.arw'), reference)
            analysis = read_screening_image(Path('frame.arw'), None)
        self.assertEqual(display.dtype, np.uint8)
        self.assertTrue(calls[0]['no_auto_bright'])
        self.assertEqual(calls[0]['output_bps'], 16)
        self.assertFalse(calls[1]['no_auto_bright'])
        self.assertEqual(calls[1]['output_bps'], 8)
        self.assertTrue(np.all(analysis == 120))

    def test_tone_curve_is_monotone_preserves_endpoints_and_input_pixels(self):
        source = np.repeat(np.arange(65536, dtype=np.uint16).reshape(256, 256, 1), 3, axis=2)
        reference = np.rint((source.astype(float) / 65535) ** 0.8 * 160).astype(np.uint8)
        before_source, before_reference = source.copy(), reference.copy()
        corrected = match_screening_display_tone(source, reference)
        self.assertTrue(np.all(corrected[0, 0] == 0))
        self.assertTrue(np.all(corrected[-1, -1] == 255))
        self.assertTrue(np.all(np.diff(corrected[..., 0].ravel().astype(int)) >= 0))
        np.testing.assert_array_equal(source, before_source)
        np.testing.assert_array_equal(reference, before_reference)

    def test_tiff_display_pixels_are_identical_to_original_read_policy(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'meteor.tif'
            tifffile.imwrite(path, np.arange(60 * 90 * 3, dtype=np.uint16).reshape(60, 90, 3))
            np.testing.assert_array_equal(read_screening_display_image(path), read_screening_image(path, None))

if __name__ == '__main__':
    unittest.main()
