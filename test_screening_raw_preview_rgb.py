"""Embedded RAW JPEG fast decode preserves the former RGB preview pixels."""
from __future__ import annotations

import io
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import rawpy

import meteor_screening_core as screening
from shared_photo_cache import clear_cache


class RawPreviewRgbTests(unittest.TestCase):
    def setUp(self):
        clear_cache()

    @staticmethod
    def _jpeg(mode: str, orientation: int | None = None) -> bytes:
        pixels = np.arange(73 * 115 * 3, dtype=np.uint32).reshape(73, 115, 3)
        image = Image.fromarray((pixels % 256).astype(np.uint8), "RGB").convert(mode)
        exif = Image.Exif()
        if orientation is not None:
            exif[274] = orientation
        output = io.BytesIO()
        image.save(output, format="JPEG", exif=exif)
        return output.getvalue()

    @staticmethod
    def _preview(encoded: bytes, flip: int, max_dimension: int = 64):
        thumb = SimpleNamespace(format=rawpy.ThumbFormat.JPEG, data=encoded)
        fake = SimpleNamespace(sizes=SimpleNamespace(flip=flip), open_file=lambda _path: None,
                               extract_thumb=lambda: thumb, close=lambda: None)
        with patch.object(screening.rawpy, "RawPy", return_value=fake):
            return screening.screening_fast_preview(Path("camera.ARW"), max_dimension)

    @staticmethod
    def _legacy(encoded: bytes, flip: int, max_dimension: int = 64):
        frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        rotations = {3: cv2.ROTATE_180, 5: cv2.ROTATE_90_COUNTERCLOCKWISE,
                     6: cv2.ROTATE_90_CLOCKWISE}
        if flip in rotations:
            frame = cv2.rotate(frame, rotations[flip])
        height, width = frame.shape[:2]
        scale = min(1, max_dimension / max(1, width, height))
        if scale < 1:
            frame = cv2.resize(frame, (max(1, round(width * scale)),
                                       max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    def test_native_rgb_equals_legacy_for_camera_and_boundary_jpegs(self):
        if not hasattr(cv2, "IMREAD_COLOR_RGB"):
            self.skipTest("This OpenCV does not expose native RGB decode")
        for mode in ("RGB", "L", "CMYK"):
            for exif in (None, 3, 6, 8):
                encoded = self._jpeg(mode, exif)
                for raw_flip in (0, 3, 5, 6):
                    with self.subTest(mode=mode, exif=exif, raw_flip=raw_flip):
                        np.testing.assert_array_equal(
                            self._preview(encoded, raw_flip), self._legacy(encoded, raw_flip))

    def test_missing_or_rejected_rgb_flag_uses_legacy_decoder(self):
        encoded = self._jpeg("RGB", 6)
        expected = self._legacy(encoded, 5)
        with patch.object(screening.cv2, "IMREAD_COLOR_RGB", None):
            np.testing.assert_array_equal(self._preview(encoded, 5), expected)
        native = cv2.IMREAD_COLOR_RGB
        original = cv2.imdecode

        def reject_native(data, flag):
            if flag == native:
                raise cv2.error("native RGB unsupported")
            return original(data, flag)

        with patch.object(screening.cv2, "imdecode", side_effect=reject_native):
            np.testing.assert_array_equal(self._preview(encoded, 5), expected)

        def wrong_dtype(data, flag):
            if flag == native:
                return np.zeros((2, 2, 3), np.uint16)
            return original(data, flag)

        with patch.object(screening.cv2, "imdecode", side_effect=wrong_dtype):
            np.testing.assert_array_equal(self._preview(encoded, 5), expected)

        def reject_type(data, flag):
            if flag == native:
                raise TypeError("native flag unsupported")
            return original(data, flag)

        with patch.object(screening.cv2, "imdecode", side_effect=reject_type):
            np.testing.assert_array_equal(self._preview(encoded, 5), expected)

    def test_same_path_changed_embedded_bytes_never_reuses_old_pixels(self):
        first_bytes = self._jpeg("RGB", 3)
        second_bytes = self._jpeg("RGB", 6)
        first = self._preview(first_bytes, 0)
        second = self._preview(second_bytes, 0)
        self.assertFalse(np.array_equal(first, second))
        np.testing.assert_array_equal(second, self._legacy(second_bytes, 0))


if __name__ == "__main__":
    unittest.main()
