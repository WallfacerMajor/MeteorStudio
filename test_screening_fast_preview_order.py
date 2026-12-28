"""Channel order and fallback regression for the fast RAW proxy."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import rawpy

from meteor_screening_core import screening_fast_preview


class ThumbnailRaw:
    thumb = None
    flip = 0

    def open_file(self, _path):
        pass

    @property
    def sizes(self):
        return SimpleNamespace(flip=self.flip)

    def extract_thumb(self):
        if self.thumb is None:
            raise ValueError("missing")
        return self.thumb

    def close(self):
        pass


class FastPreviewOrderTests(unittest.TestCase):
    def test_jpeg_four_rotations_match_original_rgb_bytes(self):
        bgr = np.arange(35 * 53 * 3, dtype=np.uint8).reshape(35, 53, 3)
        ok, encoded = cv2.imencode(".jpg", bgr)
        self.assertTrue(ok)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        ThumbnailRaw.thumb = SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=encoded.tobytes())
        for flip, rotation in ((0, None), (3, cv2.ROTATE_180),
                               (5, cv2.ROTATE_90_COUNTERCLOCKWISE),
                               (6, cv2.ROTATE_90_CLOCKWISE)):
            ThumbnailRaw.flip = flip
            expected = cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)
            if rotation is not None:
                expected = cv2.rotate(expected, rotation)
            height, width = expected.shape[:2]
            expected = cv2.resize(expected, (round(width * 20/max(width, height)),
                                             round(height * 20/max(width, height))),
                                  interpolation=cv2.INTER_AREA)
            with patch("meteor_screening_core.rawpy.RawPy", ThumbnailRaw):
                actual = screening_fast_preview(Path("mock.ARW"), max_dimension=20)
            np.testing.assert_array_equal(actual, expected)

    def test_bitmap_keeps_rgb_and_missing_thumb_uses_fallback(self):
        rgb = np.zeros((12, 16, 3), dtype=np.uint8)
        rgb[:, :, 0] = 31
        rgb[:, :, 2] = 147
        ThumbnailRaw.thumb = SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=rgb)
        ThumbnailRaw.flip = 0
        with patch("meteor_screening_core.rawpy.RawPy", ThumbnailRaw):
            np.testing.assert_array_equal(screening_fast_preview(Path("mock.ARW")), rgb)
        ThumbnailRaw.thumb = None
        with patch("meteor_screening_core.rawpy.RawPy", ThumbnailRaw), \
                patch("meteor_screening_core.screening_preview", return_value=rgb) as fallback:
            np.testing.assert_array_equal(screening_fast_preview(
                Path("mock.ARW"), fallback_path=Path("mock.jpg")), rgb)
            fallback.assert_called_once_with(Path("mock.jpg"), 1400)


if __name__ == "__main__":
    unittest.main()
