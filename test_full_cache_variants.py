"""Check precision and display conversion at the shared image reader."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from meteor_composer_core import display_from_uint16, read_image_for_preview, to_uint16


class FullCacheVariantTests(unittest.TestCase):
    def test_pack_every_16bit_value_exactly_without_alias(self):
        precise = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        display = display_from_uint16(precise)
        np.testing.assert_array_equal(display, precise >> 8)
        self.assertFalse(np.shares_memory(display, precise))

    def test_eight_bit_source_display_roundtrips_through_precision(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "source.png"
            pixels = np.array([[[0, 1, 254], [255, 128, 7]]], dtype=np.uint8)
            Image.fromarray(pixels).save(path)
            precise = to_uint16(read_image_for_preview(path))
        np.testing.assert_array_equal(display_from_uint16(precise), pixels)
        np.testing.assert_array_equal(precise, pixels.astype(np.uint16) * 257)
