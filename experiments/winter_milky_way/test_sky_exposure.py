"""Regression coverage for metering and reversible night-sky exposure."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import tifffile

from white_balance import decode_srgb, encode_srgb
from winter_one_click import load_settings, preset_settings, render_settings
from . import engine
from .winter_ps import _component_layers


BASE = dict(strength=100, galaxy=0, emission=0, stars=50, glow_enabled=False)
ACTIVE = dict(BASE, sky_exposure=100)


def uniform(luma):
    return np.full((188, 208, 3), round(luma*65535), np.uint16)


class SkyExposureTests(unittest.TestCase):
    def test_linear_exposure_pulls_bright_sky_down_and_lifts_dark_sky(self):
        sky = np.ones((188, 208), np.uint8)
        for source_y in (.34, .50, .68, .80):
            with self.subTest(source_y=source_y):
                pixels = uniform(source_y)
                model = engine.analyze(pixels, sky_mask=sky)
                report = engine.sky_exposure_report(model, ACTIVE)
                self.assertAlmostEqual(report["sky_p40"], source_y, places=4)
                expected_ev = np.log2(decode_srgb(.22)/decode_srgb(source_y))
                self.assertAlmostEqual(report["applied_ev"], expected_ev, places=3)
                full = float(engine.apply(pixels, model, ACTIVE)[60, 80, 1])/65535
                preset = float(engine.apply(pixels, model, dict(ACTIVE, sky_exposure=80))[60, 80, 1])/65535
                self.assertAlmostEqual(full, .22, delta=.001)
                self.assertLess(preset-.22, .23*(source_y-.22))
                self.assertGreater(preset, full)
        for source_y, expected in ((.10, .220), (.27, .228), (.035, .037)):
            pixels = uniform(source_y)
            model = engine.analyze(pixels, sky_mask=sky)
            report = engine.sky_exposure_report(model, ACTIVE)
            if source_y == .10:
                self.assertGreater(report["applied_ev"], 2.)
            result = engine.apply(pixels, model, ACTIVE)
            self.assertAlmostEqual(float(result[60, 80, 1])/65535, expected, delta=.014)

    def test_exposure_meters_the_result_of_current_background_correction(self):
        y, x = np.mgrid[0:1:224j, 0:1:316j].astype(np.float32)
        # Most of this sky is brightened by overlapping skyglow, including at
        # the original P40. Small stars and ground cannot change the meter.
        background = (.050 + .11*(1-np.exp(-8*((x-.25)**2+(y-.16)**2))))[..., None]
        continuum = np.rint(encode_srgb(background*[1.20, 1., .85])*65535).astype(np.uint16)
        sky = y < .90
        continuum[~sky] = 2800
        pixels = continuum.copy()
        pixels[25:145:21, 10:300:22] = (65535, 59500, 54000)
        model = engine.analyze(pixels, sky_mask=sky, starless=continuum)
        source_meter = engine.sky_exposure_report(model, ACTIVE)
        for balance in (32, 42, 73, 100):
            with self.subTest(balance=balance):
                data = dict(ACTIVE, sky_balance=balance)
                report = engine.sky_exposure_report(model, data)
                self.assertLess(report["sky_p40_post_balance"], source_meter["sky_p40"]-.010)
                self.assertGreater(report["applied_ev"], source_meter["applied_ev"]+.08)
                pieces = engine.render_components(pixels, model, data)
                self.assertIn("光害柔衡", pieces)
                self.assertIn("自动夜空曝光", pieces)
                result = pieces["result"]["image"]
                np.testing.assert_array_equal(result[~sky], pixels[~sky])
                linear = decode_srgb(result.astype(np.float32)/65535)
                open_result = encode_srgb(linear[18:135] @ np.array([.2126, .7152, .0722]))
                self.assertAlmostEqual(float(np.percentile(open_result, 40)), .22, delta=.025)
                crop = np.s_[46:119, 55:125]
                np.testing.assert_array_equal(engine.apply(pixels[crop], model, data, origin=(55, 46)),
                                              result[crop])

    def test_deadband_legacy_settings_unmetered_scope_and_disabled(self):
        sky = np.ones((188, 208), np.uint8)
        for luma in (.181, .22, .239):
            pixels = uniform(luma)
            model = engine.analyze(pixels, sky_mask=sky)
            self.assertEqual(engine.sky_exposure_report(model, ACTIVE)["applied_ev"], 0)
            np.testing.assert_array_equal(engine.apply(pixels, model, ACTIVE), pixels)
        pixels = uniform(.44)
        model = engine.analyze(pixels, sky_mask=sky)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"old.json"
            path.write_text(json.dumps(BASE), encoding="utf-8")
            old = load_settings(path)
        self.assertEqual(old["sky_exposure"], 0)
        self.assertEqual(render_settings(preset_settings(), {"sky_exposure": 0})["sky_exposure"], 0)
        self.assertTrue(all(preset_settings(name)["sky_exposure"] == 80
                            for name in ("natural", "clear", "depth", "nebula", "dynamic")))
        self.assertEqual(preset_settings("winter"), preset_settings("winter-v4"))
        self.assertEqual(preset_settings("winter")["sky_exposure"], 100)
        np.testing.assert_array_equal(engine.apply(pixels, model, old),
                                      engine.apply(pixels, model, dict(BASE, sky_exposure=0)))
        np.testing.assert_array_equal(engine.apply(pixels, model, dict(ACTIVE, strength=0)), pixels)
        model = engine.analyze(pixels, sky_mask=np.zeros_like(sky))
        self.assertIsNone(engine.sky_exposure_report(model, ACTIVE)["sky_p40"])
        np.testing.assert_array_equal(engine.apply(pixels, model, dict(ACTIVE, scope="full")), pixels)

    def test_meter_uses_open_continuum_and_skyline_keeps_detail(self):
        height, width = 256, 384
        y, x = np.ogrid[:height, :width]
        horizon = 184 + np.rint(8*np.sin(x/31)).astype(np.int32)
        actual_sky = y < horizon
        detected_sky = actual_sky.copy()
        pixels = np.full((height, width, 3), round(.50*65535), np.uint16)
        pixels[(y > horizon-6)&actual_sky] = round(.84*65535)
        pixels[~actual_sky] = (9100, 5200, 4300)
        pixels[144:184, 120:123] = (9000, 6000, 5200)
        detected_sky[144:184, 120:123] = False
        detected_sky[30, 50] = False  # a missing sky pixel
        detected_sky[35, 50] = False  # similarly sized foreground detail
        pixels[35, 50] = 1200
        stars = pixels.copy()
        stars[27:118:8, 20:360:8] = (65535, 53500, 58000)
        stars[43:48, 27:32] = (65535, 28000, 12000)
        pixels[87:96, 180:188] = (64500, 59000, 62000)
        stars[87:96, 180:188] = pixels[87:96, 180:188]
        protection = np.zeros((height, width), np.uint8)
        protection[55:65, 200:215] = 255
        model = engine.analyze(stars, sky_mask=detected_sky, starless=pixels)
        self.assertAlmostEqual(model.sky_exposure_p40, .50, delta=.002)
        result = engine.apply(stars, model, dict(ACTIVE, scope="full"))
        np.testing.assert_array_equal(result[~actual_sky], stars[~actual_sky])
        np.testing.assert_array_equal(result[144:184, 120:123], stars[144:184, 120:123])
        np.testing.assert_array_equal(result[43:48, 27:32], stars[43:48, 27:32])
        np.testing.assert_array_equal(result[87:96, 180:188], stars[87:96, 180:188])
        frozen = engine.apply(stars, model, ACTIVE, ground_mask=protection)
        np.testing.assert_array_equal(frozen[55:65, 200:215], stars[55:65, 200:215])
        np.testing.assert_array_equal(result[35, 50], stars[35, 50])
        np.testing.assert_allclose(result[30, 50], result[30, 49], atol=30)
        # Near the dark twig the horizon can retain a broader gradient,
        # but contiguous sky pixels must not develop an exposure edge.
        branch_slope = np.diff(result[155, 104:120, 0].astype(np.int32))/65535
        self.assertLess(float(np.max(np.abs(branch_slope))), .006)

    def test_padded_foreground_matte_has_gradual_exposure_transition(self):
        height, width = 256, 384
        y, x = np.ogrid[:height, :width]
        boundary = 151 + np.rint(10*np.sin(x/26)).astype(int)
        sky = y < boundary
        protection = np.where(sky, 0, 255).astype(np.uint8)
        pixels = np.full((height, width, 3), round(.50*65535), np.uint16)
        # Airglow continues through the padded semantic boundary, well above
        # the actual silhouette. No abrupt correction step should expose it.
        pixels[y >= np.broadcast_to(boundary+26, sky.shape)] = 2500
        model = engine.analyze(pixels, sky_mask=sky, starless=pixels)
        for ground in (None, protection):
            with self.subTest(matte=ground is not None):
                result = engine.apply(pixels, model, ACTIVE, ground_mask=ground)
                np.testing.assert_array_equal(result[~sky], pixels[~sky])
                correction = (result[..., 0].astype(np.float32)-pixels[..., 0])/65535
                self.assertLess(float(np.max(np.abs(np.diff(correction, axis=0)))), .012)
                self.assertGreater(float(np.mean(np.abs(correction[15:45]))), .15)

    def test_exposure_uses_balanced_highlight_shoulder_above_bright_horizon(self):
        y, x = np.mgrid[0:1:260j, 0:1:390j].astype(np.float32)
        sky = y < .84 + .03*np.sin(25*x)
        linear = ((.20+.58*y**2.4)[..., None]+(.14*y**2*x)[..., None]*[.9, 1., 1.30])
        continuum = np.rint(encode_srgb(linear)*65535).astype(np.uint16)
        continuum[~sky] = 3000
        pixels = continuum.copy()
        pixels[89, 270] = [65535, 48583, 48327]
        model = engine.analyze(pixels, sky_mask=sky, starless=continuum)
        balanced = engine.apply(pixels, model, dict(BASE, sky_balance=80))
        combined = engine.apply(pixels, model, dict(ACTIVE, sky_balance=80))
        # This diffuse region is near the original upper shoulder. DBE has
        # reduced it enough to respond to exposure while retaining its slope.
        self.assertGreater(float(pixels[188, 360, 1])/65535, .74)
        self.assertLess(float(combined[188, 360, 1])/65535, float(balanced[188, 360, 1])/65535-.07)
        profile = combined[160:202, 360, 1].astype(np.float32)/65535
        self.assertGreater(float(np.diff(profile).min()), -.0002)
        self.assertLess(float(np.abs(np.diff(profile, n=2)).max()), .002)
        np.testing.assert_array_equal(combined[89, 270], balanced[89, 270])
        np.testing.assert_array_equal(combined[~sky], pixels[~sky])

    def test_background_correction_fades_before_bright_padded_matte(self):
        y, x = np.mgrid[0:1:256j, 0:1:384j].astype(np.float32)
        boundary = .65+.025*np.sin(12*x)
        sky = y < boundary
        linear = .11+.47*y*y+.18*x*x*y
        pixels = np.rint(encode_srgb(linear[..., None]*[1.14, 1., .94])*65535).astype(np.uint16)
        pixels[y >= boundary+.12] = 2500
        matte = np.where(sky, 0, 255).astype(np.uint8)
        model = engine.analyze(pixels, sky_mask=sky, starless=pixels)
        for data in (dict(BASE, sky_balance=42), dict(ACTIVE, sky_balance=42)):
            for protection in (None, matte):
                with self.subTest(exposure=data.get("sky_exposure", 0), matte=protection is not None):
                    output = engine.apply(pixels, model, data, ground_mask=protection)
                    correction = (pixels.astype(np.float32)-output)/65535
                    self.assertGreater(float(correction[111:125, 280:330, 1].mean()), .07)
                    self.assertLess(float(np.abs(np.diff(correction, axis=0)).max()), .012)
                    np.testing.assert_array_equal(output[~sky], pixels[~sky])

    def test_correction_reaches_the_last_sky_pixel_by_dark_branches(self):
        y, x = np.mgrid[0:1:320j, 0:1:504j].astype(np.float32)
        sky = (y < .84) & ~((x > .67) & (x < .681) & (y > .48))
        linear = .14+.61*y**2+.08*x**2*y
        pixels = np.rint(encode_srgb(linear[..., None]*[1.04, 1., .91])*65535).astype(np.uint16)
        pixels[~sky] = (2400, 1650, 1200)
        matte = np.where(sky, 0, 255).astype(np.uint8)
        model = engine.analyze(pixels, sky_mask=sky, starless=pixels)
        edge = 310+int(np.flatnonzero(sky[191, 310:365] & ~sky[191, 311:366])[0])
        for data in (dict(BASE, sky_balance=36), ACTIVE, dict(ACTIVE, sky_balance=36)):
            for protection in (None, matte):
                with self.subTest(exposure=data.get("sky_exposure", 0), matte=protection is not None):
                    output = engine.apply(pixels, model, data, ground_mask=protection)
                    correction = (pixels.astype(np.float32)-output)/65535
                    self.assertGreater(float(correction[191, edge-9, 1]), .04)
                    self.assertGreater(float(correction[191, edge, 1]),
                                       .95*float(correction[191, edge-9, 1]))
                    np.testing.assert_array_equal(output[~sky], pixels[~sky])
                    crop = np.s_[189:195, edge-1:edge+3]
                    np.testing.assert_array_equal(
                        engine.apply(pixels[crop], model, data, origin=(edge-1, 189), ground_mask=protection),
                        output[crop])

    def test_broad_foreground_padding_does_not_trace_the_tree_crown(self):
        height, width = 300, 480
        y, x = np.ogrid[:height, :width]
        # Sky is equally bright in the gray padding, between the two thin
        # branches, and beside the crown. A smoothed selection cannot tell
        # those locations apart based on distance from the crown.
        linear = .16+.52*(y/height)**2
        color = encode_srgb(linear[..., None]*[1.08, 1., .89])
        image = np.rint(np.broadcast_to(color, (height, width, 3))*65535).astype(np.uint16)
        ground = np.zeros((height, width), np.uint8)
        crown = ((x-240)/96)**2 + ((y-216)/70)**2 < 1
        ground[crown] = 120
        ground[190:247, 223:226] = 255
        ground[186:247, 245:248] = 255
        image[ground == 255] = (3400, 2100, 1400)
        ground[200, 228:233] = 188
        image[200, 228:233] = np.array([.15, .28, .40, .48, .56])[:, None]*65535
        ground[208:223, 275:298] = 255  # A hard matte incorrectly includes bright sky here.
        ground[250:] = 255
        image[250:] = (4000, 3300, 2600)
        model = engine.analyze(image, ground_mask=ground)
        geometry = model.sky_correction
        self.assertIsNotNone(geometry.padded_sky_reference)
        self.assertIsNone(geometry.bright_cutoff_y)
        self.assertLess(float(geometry.bright_protection_fade[214, 282]), .01)
        self.assertGreater(float(geometry.bright_protection_fade[214, 234]), .99)
        self.assertAlmostEqual(geometry.horizon_y, 249., delta=1)
        no_horizon = replace(model, sky_correction=replace(geometry, horizon_y=None, padded_sky_reference=None))
        for data in (dict(BASE, sky_balance=36), ACTIVE, dict(ACTIVE, sky_balance=36)):
            with self.subTest(balance=data.get("sky_balance"), exposure=data.get("sky_exposure")):
                result = engine.apply(image, model, data, ground_mask=ground)
                self.assertLess(int(result[201, 234, 1]), int(image[201, 234, 1]) - 1800)
                self.assertLess(abs(int(result[201, 234, 1])-int(result[201, 140, 1])), 400)
                self.assertTrue(np.all(np.diff(result[200, 228:233, 1].astype(np.int32)) > 0))
                np.testing.assert_array_equal(result[ground == 255], image[ground == 255])
                self.assertLess(abs(int(result[214, 274, 1])-int(result[214, 275, 1])), 1800)
                np.testing.assert_allclose(result[:90], engine.apply(image, no_horizon, data)[:90], atol=1, rtol=0)
                bounds = np.s_[186:236, 205:310]
                tile = engine.apply(image[bounds], model, data, origin=(205, 186), ground_mask=ground[bounds])
                np.testing.assert_array_equal(tile, result[bounds])
        np.testing.assert_array_equal(engine.apply(image, model, dict(ACTIVE, strength=0)), image)

    def test_full_size_tiff_matches_tiles_and_photoshop_layer(self):
        pixels = uniform(.46)
        pixels[40:70, 40:70] = 59000
        sky = np.ones(pixels.shape[:2], np.uint8)
        model = engine.analyze(pixels, sky_mask=sky)
        components = engine.render_components(pixels, model, ACTIVE)
        result = components["result"]["image"]
        self.assertIn("自动夜空曝光", components)
        with TemporaryDirectory() as tmp:
            source = Path(tmp)/"source.tif"
            tifffile.imwrite(source, pixels, photometric="rgb")
            output = engine.export_image(source, tmp, model, ACTIVE)
            record = json.loads((output/"winter_milky_way.json").read_text(encoding="utf-8"))
            self.assertEqual(record["sky_exposure"], engine.sky_exposure_report(model, ACTIVE))
            np.testing.assert_array_equal(tifffile.imread(output/"result.tif"), result)
            layers, discrepancy = _component_layers(pixels, result, model, ACTIVE, None, tmp, None)
            self.assertTrue(any(layer.name == "自动夜空曝光 · 减" for layer in layers))
            self.assertFalse(discrepancy)
            for layer in layers[1:]:
                layer.pixels._mmap.close()
                layer.mask._mmap.close()


if __name__ == "__main__":
    unittest.main()
