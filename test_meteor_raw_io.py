import unittest
from unittest.mock import patch

from meteor_raw_io import image_info


class RawHeaderTests(unittest.TestCase):
    def test_image_info_uses_header_only_and_rotates_portrait(self):
        class Raw:
            def __init__(self):
                self.sizes = type("Sizes", (), {"width": 6000, "height": 4000, "flip": 6})()
                self.opened = False
                self.closed = False

            def open_file(self, path):
                self.opened = path == "portrait.ARW"

            def close(self):
                self.closed = True

            def unpack(self):
                raise AssertionError("image_info must not unpack RAW pixels")

        raw = Raw()
        with patch("meteor_raw_io.rawpy.RawPy", return_value=raw):
            self.assertEqual(image_info("portrait.ARW"), (4000, 6000, "uint16", 3))
        self.assertTrue(raw.opened)
        self.assertTrue(raw.closed)
