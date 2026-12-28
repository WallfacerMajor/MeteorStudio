"""Large TIFF metadata and the PTGui proxy-writing boundary."""
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps, TiffImagePlugin

from ptgui_pipeline import _read_rgb8, make_ptgui_sky_proxy, read_lens_info


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _large_tiff(path, focal=35, equivalent=52, nested=True):
    exif = TiffImagePlugin.ImageFileDirectory_v2()
    exif[270] = 'Photoshop metadata ' + 'X' * 70000
    lens = {37386: TiffImagePlugin.IFDRational(focal, 1), 41989: equivalent}
    if nested:
        exif[34665] = lens
    else:
        exif.update(lens)
    Image.new('RGB', (96, 64), (35, 47, 60)).save(path, tiffinfo=exif)


class PtguiProxyMetadataTests(unittest.TestCase):
    def test_oversized_nested_exif_is_reproduced_and_proxy_is_readable(self):
        with tempfile.TemporaryDirectory() as folder:
            source, output = Path(folder) / 'large.tif', Path(folder) / 'proxy.jpg'
            _large_tiff(source)
            before = _digest(source)
            with Image.open(source) as image:
                old_payload = image.getexif().tobytes()
            self.assertGreater(len(old_payload), 65533)
            with self.assertRaisesRegex(ValueError, 'EXIF data is too long'):
                Image.new('RGB', (96, 64)).save(Path(folder) / 'old-copy.jpg', exif=old_payload)
            lens = read_lens_info(source, 14, 43.2666)
            self.assertEqual(lens.focal_length, 35)
            self.assertEqual(lens.equivalent_35mm, 52)
            self.assertAlmostEqual(lens.sensor_diagonal, 43.2666 * 35 / 52)
            make_ptgui_sky_proxy(source, output, np.full((16, 24), 255, np.uint8))
            with Image.open(output) as image:
                self.assertEqual(image.size, (96, 64))
                self.assertEqual(image.format, 'JPEG')
                self.assertEqual(len(image.getexif()), 0)
                self.assertLessEqual(max(abs(a - b) for a, b in
                                         zip(image.getpixel((40, 30)), (35, 47, 60))), 2)
            self.assertEqual(_digest(source), before)

    def test_plain_and_rotated_jpeg_pixels_have_no_stale_orientation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            plain = root / 'plain.png'
            Image.new('RGB', (30, 20), (80, 90, 100)).save(plain)
            make_ptgui_sky_proxy(plain, root / 'plain.jpg', np.full((5, 8), 255, np.uint8))
            with Image.open(root / 'plain.jpg') as image:
                self.assertEqual(image.size, (30, 20))
                self.assertEqual(len(image.getexif()), 0)
            oriented = root / 'oriented.jpg'
            rgb = np.zeros((60, 100, 3), np.uint8)
            rgb[:25, :35] = (240, 15, 10)
            exif = Image.Exif()
            exif[274] = 6
            exif[37386] = TiffImagePlugin.IFDRational(24, 1)
            Image.fromarray(rgb).save(oriented, exif=exif)
            before = _digest(oriented)
            expected = _read_rgb8(oriented)
            self.assertEqual(read_lens_info(oriented).focal_length, 24)
            proxy = root / 'oriented_proxy.jpg'
            make_ptgui_sky_proxy(oriented, proxy, np.full((15, 25), 255, np.uint8))
            with Image.open(proxy) as image:
                self.assertEqual(image.size, (60, 100))
                self.assertIsNone(image.getexif().get(274))
                np.testing.assert_array_equal(np.asarray(ImageOps.exif_transpose(image)), np.asarray(image))
                delta = np.abs(np.asarray(image, np.int16) - expected.astype(np.int16))
                self.assertLess(float(delta.mean()), 5)
            self.assertEqual(_digest(oriented), before)

    def test_save_errors_are_not_suppressed(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'plain.png'
            Image.new('RGB', (30, 20)).save(source)
            with patch.object(Image.Image, 'save', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    make_ptgui_sky_proxy(source, Path(folder) / 'out.jpg',
                                         np.full((5, 8), 255, np.uint8))

if __name__ == '__main__':
    unittest.main()
