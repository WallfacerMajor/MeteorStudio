"""Decode fast paths must keep the legacy orientation and RGB pixels."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from meteor_screening_core import read_screening_image


class ScreeningDecodeEquivalenceTests(unittest.TestCase):
    def test_rgb_png_jpeg_and_rotated_jpeg_match_existing_pillow_chain(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary)
            rgb = np.arange(130 * 191 * 3, dtype=np.uint32).reshape(130, 191, 3)
            image = Image.fromarray((rgb % 256).astype(np.uint8), "RGB")
            for name, mode, orientation in (
                ("rgb.png", "PNG", None),
                ("rgb.jpg", "JPEG", None),
                ("rotated.jpg", "JPEG", 6),
            ):
                path = source / name
                if orientation is None:
                    image.save(path, format=mode)
                else:
                    exif = Image.Exif()
                    exif[274] = orientation
                    image.save(path, format=mode, exif=exif)
                with Image.open(path) as opened:
                    expected = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
                np.testing.assert_array_equal(read_screening_image(path), expected)
                with Image.open(path) as opened:
                    if mode == "JPEG":
                        opened.draft("RGB", (100, 100))
                    expected_proxy = np.asarray(ImageOps.exif_transpose(opened).convert("RGB"))
                np.testing.assert_array_equal(read_screening_image(path, 100), expected_proxy)

    def test_non_rgb_image_keeps_conversion_path(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "gray.png"
            Image.fromarray(np.arange(256, dtype=np.uint8).reshape(16, 16), "L").save(path)
            with Image.open(path) as image:
                expected = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))
            np.testing.assert_array_equal(read_screening_image(path), expected)


if __name__ == "__main__":
    unittest.main()
