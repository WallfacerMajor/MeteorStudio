"""Synthetic-image and fake-process tests; never launch or accept real StarNet2."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np
import tifffile
from PIL import Image
from white_balance import read_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for path in (str(ROOT), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)
from starnet_cli import (LocalLicense, _check_rgb16_tiff, has_consent,
                         read_local_license, record_consent, run)


class StarNetCLIAdapterTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="winter-mock-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.bin = self.root / "fake-bin"
        self.bin.mkdir()
        self.exe = self.bin / "fake-starnet.cmd"
        self.license = self.root / "LICENSE.txt"
        self.license.write_text("FAKE LICENSE FOR TESTING ONLY\n", encoding="utf-8")
        self.consent = self.root / "isolated-consent.json"
        self.cache = self.root / "cache"
        self.source = self.root / "原始星图.tif"
        image = np.zeros((36, 54, 3), np.uint16)
        image[..., 0] = 43000
        image[..., 1] = 12000
        image[..., 2] = 3000
        image[10, 12] = (62000, 40000, 5000)
        self.image = image
        tifffile.imwrite(self.source, image, photometric="rgb")
        script = self.bin / "fake.py"
        script.write_text("""import sys, tifffile
from pathlib import Path
args = sys.argv[1:]
source = Path(args[args.index('--input') + 1])
target = Path(args[args.index('--output') + 1])
counter = target.parent.parent / 'calls.txt'
counter.write_text(counter.read_text() + '1' if counter.exists() else '1')
tifffile.imwrite(target, tifffile.imread(source), photometric='rgb', compression='deflate')
""", encoding="utf-8")
        self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")

    def test_license_fingerprint_and_fake_cli_cache(self):
        info = read_local_license(self.exe)
        self.assertFalse(has_consent(info, record_path=self.consent))
        with self.assertRaises(PermissionError):
            run(self.source, executable=self.exe, cache_root=self.cache, record_path=self.consent)
        record_consent(info, record_path=self.consent, confirmation_source="isolated fake test")
        self.assertTrue(has_consent(info, record_path=self.consent))
        result = run(self.source, executable=self.exe, cache_root=self.cache, record_path=self.consent)
        np.testing.assert_array_equal(_check_rgb16_tiff(result, self.image.shape), self.image)
        self.assertEqual(result, run(self.source, executable=self.exe, cache_root=self.cache,
                                     record_path=self.consent))
        self.license.write_text("CHANGED FAKE LICENSE\n", encoding="utf-8")
        self.assertFalse(has_consent(read_local_license(self.exe), record_path=self.consent))
        with self.assertRaises(PermissionError):
            run(self.source, executable=self.exe, cache_root=self.cache, record_path=self.consent)

    def test_cv2_lzw_and_deflate_true_rgb16(self):
        for codec in (5, 32946):
            with self.subTest(codec=codec):
                ok, encoded = cv2.imencode(".tif", self.image[..., ::-1],
                                          [cv2.IMWRITE_TIFF_COMPRESSION, codec])
                self.assertTrue(ok)
                path = self.root / f"中文压缩-{codec}.tif"
                path.write_bytes(encoded.tobytes())
                with tifffile.TiffFile(path) as tif:
                    self.assertEqual(tif.pages[0].dtype, np.dtype("uint16"))
                    self.assertEqual(tif.pages[0].samplesperpixel, 3)
                np.testing.assert_array_equal(_check_rgb16_tiff(path), self.image)

    def test_wrong_output_shape_rejected_without_cache(self):
        info = read_local_license(self.exe)
        record_consent(info, record_path=self.consent, confirmation_source="isolated fake test")
        script = self.bin / "bad.py"
        script.write_text("import sys, numpy as np, tifffile; tifffile.imwrite(sys.argv[-1], np.zeros((3,4,3),np.uint16),photometric='rgb')", encoding="utf-8")
        self.exe.write_text(f'@echo off\r\n"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "尺寸"):
            run(self.source, executable=self.exe, cache_root=self.cache, record_path=self.consent)

    def test_jpeg_png_and_8bit_tiff_normalize_for_fake_cli(self):
        record_consent(read_local_license(self.exe), record_path=self.consent,
                       confirmation_source="isolated fake test")
        eight = (self.image // 257).astype(np.uint8)
        jpg = self.root / "彩色样片.jpg"
        png = self.root / "彩色样片.png"
        tif = self.root / "彩色样片8.tif"
        Image.fromarray(eight).save(jpg, quality=94)
        Image.fromarray(eight).save(png)
        tifffile.imwrite(tif, eight, photometric="rgb")
        for source in (jpg, png, tif):
            with self.subTest(source=source.suffix):
                result = run(source, executable=self.exe, cache_root=self.cache,
                             record_path=self.consent)
                expected = read_source(source)
                np.testing.assert_array_equal(_check_rgb16_tiff(result, expected.shape), expected)


if __name__ == "__main__":
    unittest.main()
