import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import tifffile

from experiments.winter_milky_way.engine import analyze, analyze_sky, sky_weight_view, extract_features, apply, mask_view, emission_view, export_image, validate


class Token:
    cancelled = False

    def raise_if_cancelled(self):
        if self.cancelled:
            raise RuntimeError("cancelled")


class WinterMilkyWayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2026)
        h, w = 420, 640
        yy, xx = np.mgrid[:h, :w]
        arc = xx - (260 + .55*yy)
        band = np.exp(-(arc / 105)**2)*.045
        dust = np.exp(-((arc-15)/18)**2)*.018
        signal = .075 + band-dust
        rgb = np.stack((signal*1.08, signal*.96, signal*1.01), axis=2)
        rgb += rng.normal(0, .0015, rgb.shape)
        self.source = np.rint(np.clip(rgb, 0, 1)*65535).astype(np.uint16)
        self.source[300:, :] = 6000
        self.sky = np.zeros((h, w), np.uint8)
        self.sky[:290] = 255

    def test_zero_and_unavailable_scope_are_exact(self):
        self.assertEqual(validate({"band": 75})["galaxy"], 0)
        self.assertEqual(validate({"band": 75})["emission"], 0)
        model = analyze(self.source, sky_mask=np.zeros(self.source.shape[:2], np.uint8))
        self.assertFalse(model.sky_available)
        self.assertIn("不增强", model.status)
        self.assertTrue(np.array_equal(self.source, apply(self.source, model, {"scope": "auto"})))
        self.assertTrue(np.array_equal(self.source, apply(self.source, model, {"scope": "full", "strength": 0})))
        self.assertGreater(float(np.max(model.galaxy)), 0)
        explicit = apply(self.source, model, {"scope": "full", "strength": 100,
                                              "band": 0, "dust": 0, "color": 0,
                                              "galaxy": 100, "emission": 0, "stars": 50})
        self.assertGreater(float(explicit[80:170, 260:420].mean()),
                           float(self.source[80:170, 260:420].mean()))

    def test_explicit_sky_scope_can_be_reused_independently(self):
        scope = analyze_sky(self.source, sky_mask=self.sky)
        self.assertTrue(scope.available)
        self.assertEqual(scope.shape, self.source.shape[:2])
        first = sky_weight_view(scope, (90, 140), origin=(20, 40))
        second = sky_weight_view(scope, (90, 140), origin=(20, 40))
        self.assertTrue(np.array_equal(first, second))
        self.assertGreater(first[0, 0], 0)
        empty = analyze_sky(self.source, sky_mask=np.zeros_like(self.sky))
        self.assertFalse(empty.available)
        self.assertEqual(int(sky_weight_view(empty, (90, 140)).max()), 0)
        features = extract_features(self.source, scope)
        self.assertEqual(features.band.shape, scope.analysis_shape)
        self.assertTrue(np.isfinite(features.reliability).all())

    def test_structure_ground_and_manual_band(self):
        model = analyze(self.source, sky_mask=self.sky)
        result = apply(self.source, model, {"band": 100, "dust": 100, "strength": 100})
        self.assertTrue(np.array_equal(result[310:], self.source[310:]))
        self.assertGreater(float(result[90:170, 315:390].mean()), float(self.source[90:170, 315:390].mean()))
        limited = {"scope": "full", "points": [[.50, .1], [.55, .55]], "width": .16}
        mask = mask_view(model, limited, self.source.shape[:2])
        self.assertEqual(mask[100, 20], 0)
        self.assertGreater(mask[110, 335], 200)
        galaxy_only = {**limited, "emission": 0, "stars": 50, "glow_enabled": False}
        self.assertTrue(np.array_equal(apply(self.source, model, galaxy_only)[:, :50], self.source[:, :50]))

    def test_external_ground_mask_preserves_white_and_fades_gray(self):
        model = analyze(self.source, sky_mask=np.ones(self.source.shape[:2], np.uint8))
        mask = np.zeros(self.source.shape[:2], np.uint8)
        mask[:, :100] = 255
        mask[:, 100:200] = 128
        settings = {"scope": "full", "strength": 100, "band": 100, "dust": 100}
        result = apply(self.source, model, settings, ground_mask=mask)
        self.assertTrue(np.array_equal(result[:, :100], self.source[:, :100]))
        crop = apply(self.source[50:150, 30:250], model, settings,
                     origin=(30, 50), ground_mask=mask)
        self.assertTrue(np.array_equal(crop[:, :70], self.source[50:150, 30:100]))

    def test_preview_sampling_and_export(self):
        model = analyze(self.source, sky_mask=self.sky)
        settings = {"scope": "full", "strength": 80, "band": 70, "dust": 50, "color": 30, "stars": 55}
        whole = apply(self.source, model, settings)
        strip = apply(self.source[100:200], model, settings, origin=(0, 100))
        self.assertLess(np.max(np.abs(whole[110:190].astype(np.int32)-strip[10:90].astype(np.int32))), 2)
        preview = cv2.resize(self.source, (320, 210), interpolation=cv2.INTER_AREA)
        self.assertEqual(apply(preview, model, settings, step=2).shape, preview.shape)
        with tempfile.TemporaryDirectory() as tmp:
            source_dir = Path(tmp)/"input"
            output_dir = Path(tmp)/"output"
            source_dir.mkdir()
            source = source_dir/"sky.tif"
            tifffile.imwrite(source, self.source, photometric="rgb")
            folder = export_image(source, output_dir, model, settings, Token())
            actual = tifffile.imread(folder/"result.tif")
            self.assertEqual(actual.dtype, np.uint16)
            self.assertEqual(actual.shape, self.source.shape)
            self.assertLess(np.max(np.abs(actual.astype(np.int32)-whole.astype(np.int32))), 2)
            self.assertTrue(np.array_equal(tifffile.imread(source), self.source))

    def test_export_root_may_be_source_parent_or_child_and_never_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            source_dir = Path(tmp)/"photos"
            source_dir.mkdir()
            source = source_dir/"result.tif"  # same basename as exported TIFF
            tifffile.imwrite(source, self.source, photometric="rgb")
            before = source.read_bytes()
            model = analyze(self.source, sky_mask=self.sky)
            settings = {"scope": "full", "strength": 85, "band": 75, "dust": 70}
            same_parent = export_image(source, source_dir, model, settings, Token())
            nested_root = source_dir/"qa-export"
            nested_a = export_image(source, nested_root, model, settings, Token())
            nested_b = export_image(source, nested_root, model, settings, Token())
            self.assertEqual(len({same_parent, nested_a, nested_b}), 3)
            self.assertEqual(same_parent.parent, source_dir)
            self.assertEqual(nested_a.parent, nested_root)
            self.assertEqual(nested_b.parent, nested_root)
            for folder in (same_parent, nested_a, nested_b):
                output = tifffile.imread(folder/"result.tif")
                self.assertEqual(output.dtype, np.uint16)
                self.assertEqual(output.shape, self.source.shape)
                self.assertGreater(np.count_nonzero(output != self.source), 0)
                self.assertEqual((folder/"winter_milky_way.json").is_file(), True)
            self.assertEqual(source.read_bytes(), before)
            ordinary_file = source_dir/"chosen.txt"
            ordinary_file.write_text("not a directory", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "输出根目录是文件"):
                export_image(source, ordinary_file, model, settings, Token())

    def test_uniform_noise_does_not_turn_into_a_band(self):
        rng = np.random.default_rng(8)
        noise = np.rint(np.clip(.08+rng.normal(0, .006, (400, 600, 3)), 0, 1)*65535).astype(np.uint16)
        model = analyze(noise, sky_mask=np.ones(noise.shape[:2], np.uint8))
        result = apply(noise, model, {"scope": "full", "strength": 100, "band": 100,
                                      "dust": 100, "color": 100, "stars": 50,
                                      "galaxy": 0, "emission": 0})
        # Quantization may move a few codes; broad invented contrast must not appear.
        averaged = cv2.GaussianBlur((result.astype(np.float32)-noise)/65535, (0, 0), 15)
        self.assertLess(float(np.max(np.abs(averaged))), .0005)

    def test_manual_line_does_not_create_structure_in_smooth_gradient(self):
        yy, xx = np.mgrid[:420, :640]
        light = .07 + .02*xx/640 + .015*yy/420
        gradient = np.rint(np.repeat(light[..., None], 3, axis=2)*65535).astype(np.uint16)
        model = analyze(gradient, sky_mask=np.ones(gradient.shape[:2], np.uint8))
        result = apply(gradient, model, {"scope": "auto", "points": [[.25, .15], [.75, .7]],
                                         "width": .2, "strength": 100, "band": 100, "dust": 100,
                                         "color": 100, "stars": 50, "galaxy": 0, "emission": 0})
        self.assertLess(float(np.max(np.abs(result[70:350, 80:560].astype(np.int32)-gradient[70:350, 80:560])))/65535, .001)

    def test_r4_positive_structure_and_independent_options(self):
        model = analyze(self.source, sky_mask=self.sky)
        base = dict(scope="auto", strength=100, band=0, dust=0, color=0,
                    stars=50, galaxy=0, emission=0, glow_enabled=False)
        self.assertTrue(np.array_equal(apply(self.source, model, base), self.source))
        result = apply(self.source, model, dict(base, galaxy=100))
        self.assertGreater(float(result[80:160, 260:420].mean()), float(self.source[80:160, 260:420].mean()))
        self.assertTrue(np.array_equal(result[310:], self.source[310:]))
        ground = np.zeros(self.source.shape[:2], np.uint8)
        ground[:,:150] = 255
        protected = apply(self.source, model, dict(base, galaxy=100), ground_mask=ground)
        self.assertTrue(np.array_equal(protected[:,:150], self.source[:,:150]))
        self.assertEqual(int(emission_view(model, base, self.source.shape[:2]).max()), 0)
        self.assertTrue(np.array_equal(apply(self.source, model, dict(base, glow_enabled=True, glow=0)), self.source))

    def test_r4_gradient_and_noise_do_not_create_a_broad_band(self):
        rng = np.random.default_rng(24)
        yy, xx = np.mgrid[:400, :600]
        gradient = .06+.035*xx/600+.02*yy/400
        for light in (gradient, gradient+rng.normal(0, .004, gradient.shape)):
            source = np.rint(np.clip(np.repeat(light[..., None], 3, axis=2), 0, 1)*65535).astype(np.uint16)
            model = analyze(source, sky_mask=np.ones(source.shape[:2], np.uint8))
            result = apply(source, model, dict(scope="auto", strength=100, galaxy=100,
                                               band=0, dust=0, color=0, emission=0, stars=50))
            smoothed = cv2.GaussianBlur((result.astype(np.float32)-source)/65535, (0, 0), 20)
            self.assertLess(float(np.percentile(np.abs(smoothed), 99)), .002)

    def test_optional_glow_is_monotone_with_core_and_ground_protected(self):
        yy, xx = np.mgrid[:220, :320]
        source_signal = .08+.88*np.exp(-((xx-150)**2+(yy-80)**2)/(2*4**2))
        source = np.rint(np.repeat(source_signal[..., None], 3, axis=2)*65535).astype(np.uint16)
        mask = np.zeros(source.shape[:2], np.uint8)
        mask[150:] = 255
        model = analyze(source, sky_mask=np.ones(source.shape[:2], np.uint8))
        base = dict(scope="full", strength=100, band=0, dust=0, color=0,
                    galaxy=0, emission=0, stars=50, glow_enabled=False)
        off = apply(source, model, base, ground_mask=mask)
        zero = apply(source, model, dict(base, glow_enabled=True, glow=0), ground_mask=mask)
        low = apply(source, model, dict(base, glow_enabled=True, glow=20), ground_mask=mask)
        high = apply(source, model, dict(base, glow_enabled=True, glow=100), ground_mask=mask)
        self.assertTrue(np.array_equal(off, source))
        self.assertTrue(np.array_equal(zero, off))
        self.assertTrue(np.array_equal(high[150:], source[150:]))
        self.assertTrue(np.array_equal(high[80,150], source[80,150]))
        self.assertGreater(int(low[80,165,0]), int(off[80,165,0]))
        self.assertGreater(int(high[80,165,0]), int(low[80,165,0]))


if __name__ == "__main__":
    unittest.main()
