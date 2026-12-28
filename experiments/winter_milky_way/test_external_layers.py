"""Targeted tests for an explicit, source-matched external starless TIFF."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import tifffile

from experiments.winter_milky_way.engine import analyze, apply, layer_view, export_image
from experiments.winter_milky_way.winter_workflow import open_developed
from experiments.winter_milky_way.winter_workflow import read_rgb16_tiff


class ExternalLayerTests(unittest.TestCase):
    def setUp(self):
        y, x = np.mgrid[:240, :360]
        ridge = .025*np.exp(-((x-160-.25*y)/45)**2)
        rose = .013*np.exp(-((x-220)/50)**2-((y-80)/35)**2)
        base = .07+ridge
        smooth = np.stack((base+rose, base*.96, base*.98), axis=2)
        stars = np.zeros_like(smooth)
        for sx, sy, tint in ((90, 55, (1., .75, .5)), (245, 160, (.6, .8, 1.))):
            peak = .55*np.exp(-((x-sx)**2+(y-sy)**2)/14)
            stars += peak[..., None]*tint
        self.starless = np.rint(np.clip(smooth, 0, 1)*65535).astype(np.uint16)
        self.original = np.rint(np.clip(smooth+stars, 0, 1)*65535).astype(np.uint16)
        self.sky = np.ones(self.original.shape[:2], np.uint8)
        self.settings = dict(scope="full", strength=85, galaxy=80, emission=65,
                             emission_reach=55, emission_hue=60,
                             emission_saturation=65, band=0, dust=0, color=0,
                             stars=50, glow_enabled=False)

    def test_imported_layer_recomposes_and_keeps_source_stars(self):
        model = analyze(self.original, sky_mask=self.sky, starless=self.starless)
        self.assertIn("已导入", model.starless_status)
        self.assertTrue(np.array_equal(layer_view(self.original, model), self.starless))
        displayed = layer_view(self.original, model, "stars")
        self.assertGreater(int(displayed[55, 90, 0]), 10000)
        neutral = dict(self.settings, galaxy=0, emission=0)
        self.assertTrue(np.array_equal(apply(self.original, model, neutral), self.original))
        self.assertTrue(np.array_equal(apply(self.original, model, dict(self.settings, strength=0)), self.original))
        altered = apply(self.original, model, self.settings)
        altered_continuum = apply(self.starless, model, self.settings)
        residual = altered.astype(np.int32)-altered_continuum.astype(np.int32)
        expected = self.original.astype(np.int32)-self.starless.astype(np.int32)
        self.assertLessEqual(int(np.max(np.abs(residual-expected))), 1)
        ground = np.zeros(self.sky.shape, np.uint8)
        ground[180:] = 255
        self.assertTrue(np.array_equal(apply(self.original, model, self.settings,
                                             ground_mask=ground)[180:], self.original[180:]))

    def test_explicit_deflate_rgb16_chinese_paths_and_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "冬季银河配对"
            root.mkdir()
            source = root / "原图.tif"
            starless = root / "无星底图.tif"
            tifffile.imwrite(source, self.original, photometric="rgb", compression="deflate")
            tifffile.imwrite(starless, self.starless, photometric="rgb", compression="deflate")
            prepared = open_developed(source, starless_source=starless)
            self.assertTrue(np.array_equal(prepared.model.starless_native, self.starless))
            before_source, before_starless = source.read_bytes(), starless.read_bytes()
            folder = export_image(source, root, prepared.model,
                                  dict(self.settings, strength=0))
            self.assertTrue(np.array_equal(tifffile.imread(folder / "result.tif"), self.original))
            enhanced_folder = export_image(source, root, prepared.model, self.settings)
            expected = apply(self.original, prepared.model, self.settings)
            actual = tifffile.imread(enhanced_folder / "result.tif")
            self.assertLessEqual(int(np.max(np.abs(actual.astype(np.int32)-expected.astype(np.int32)))), 1)
            self.assertEqual(source.read_bytes(), before_source)
            self.assertEqual(starless.read_bytes(), before_starless)
            bad = root / "8位无星.tif"
            tifffile.imwrite(bad, (self.starless/257).astype(np.uint8), photometric="rgb")
            with self.assertRaisesRegex(ValueError, "真正的 RGB 16 位"):
                open_developed(source, starless_source=bad)

    def test_missing_or_mismatched_layer_is_explicit(self):
        model = analyze(self.original, sky_mask=self.sky)
        self.assertIn("未启用去星", model.starless_status)
        with self.assertRaisesRegex(ValueError, "同尺寸"):
            analyze(self.original, sky_mask=self.sky, starless=self.starless[:-1])

    def test_opencv_lzw_rgb16_fallback_is_lossless(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "中文无星_LZW.tif"
            ok, encoded = cv2.imencode(".tif", cv2.cvtColor(self.starless, cv2.COLOR_RGB2BGR),
                                       [cv2.IMWRITE_TIFF_COMPRESSION, 5])
            self.assertTrue(ok)
            path.write_bytes(encoded.tobytes())
            with tifffile.TiffFile(path) as tif:
                self.assertEqual(int(tif.pages[0].compression), 5)
            self.assertTrue(np.array_equal(read_rgb16_tiff(path), self.starless))
            with patch("experiments.winter_milky_way.winter_workflow.read_source",
                       side_effect=ValueError("<COMPRESSION.LZW: 5> requires imagecodecs")):
                self.assertTrue(np.array_equal(read_rgb16_tiff(path), self.starless))
            model = analyze(self.starless, sky_mask=self.sky)
            with patch("experiments.winter_milky_way.engine.read_source",
                       side_effect=ValueError("requires imagecodecs")), patch(
                       "experiments.winter_milky_way.winter_workflow.read_source",
                       side_effect=ValueError("requires imagecodecs")):
                folder = export_image(path, Path(tmp) / "out", model,
                                      {"scope": "full", "strength": 0})
            self.assertTrue(np.array_equal(tifffile.imread(folder / "result.tif"), self.starless))

    def test_lzw_orientation_matches_normal_reader(self):
        try:
            import imagecodecs  # noqa: F401 - needed only to write this fixture
        except ImportError:
            self.skipTest("imagecodecs unavailable to write oriented LZW fixture")
        with tempfile.TemporaryDirectory() as tmp:
            for orientation in range(1, 9):
                path = Path(tmp) / f"方向{orientation}.tif"
                tifffile.imwrite(path, self.starless[:18, :23], photometric="rgb",
                                 compression="lzw", extratags=[(274, "H", 1, orientation, False)])
                normal = read_rgb16_tiff(path)
                with patch("experiments.winter_milky_way.winter_workflow.read_source",
                           side_effect=ValueError("requires imagecodecs")):
                    fallback = read_rgb16_tiff(path)
                self.assertTrue(np.array_equal(normal, fallback), orientation)

    def test_eight_bit_source_tiff_remains_supported_but_layer_must_be_sixteen(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, layer = Path(tmp) / "8位原图.tif", Path(tmp) / "16位无星.tif"
            source8 = ((self.original.astype(np.uint32)+128)//257).astype(np.uint8)
            tifffile.imwrite(source, source8, photometric="rgb")
            tifffile.imwrite(layer, self.starless, photometric="rgb")
            prepared = open_developed(source, starless_source=layer)
            self.assertEqual(prepared.levels[0].dtype, np.uint16)
            self.assertTrue(np.array_equal(prepared.levels[0], source8.astype(np.uint16)*257))


if __name__ == "__main__":
    unittest.main()
