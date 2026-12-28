"""Linear-light separation, measured color ranges, and skyline regressions."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from white_balance import decode_srgb, encode_srgb

from . import engine
from .emission import stretch_halpha
from .region_masks import new_mask, set_raster
from .sky_balance import locate_lp_gradient, lp_gradient_weight, validate_lp_gradient


def rgb16(linear):
    return np.rint(encode_srgb(np.clip(linear, 0, 1))*65535).astype(np.uint16)


def linear(image):
    return decode_srgb(image.astype(np.float64)/65535)


class DarkroomToolTests(unittest.TestCase):
    SETTINGS = dict(processing_version=2, strength=100, galaxy=0, emission=0, stars=50)

    @classmethod
    def setUpClass(cls):
        h, w = 212, 332
        y, x = np.mgrid[:h, :w].astype(np.float32)

        def blob(cx, cy, wx, wy):
            return np.exp(-(((x-cx)/wx)**2+((y-cy)/wy)**2))

        diffuse = np.broadcast_to((.052+.003*x/w)[..., None], (h, w, 3)).copy()
        red = blob(81, 74, 19, 12)
        yellow = blob(227, 76, 20, 12)
        diffuse += red[..., None]*np.array([.073, .007, .028], np.float32)
        diffuse += yellow[..., None]*np.array([.065, .042, .006], np.float32)
        # An extended measured band with both luminance and its own color.
        band = np.exp(-((x-115-.42*y)/18)**2) * np.exp(-((y-85)/46)**2)
        diffuse += band[..., None]*np.array([.036, .042, .044], np.float32)
        sky = (y < 160) & ~((x >= 160) & (x <= 161) & (y >= 120))
        diffuse[~sky] = .014
        strong = blob(41, 44, 2.6, 2.6)
        faint = blob(266, 47, 2.25, 2.2)
        rgb = diffuse+strong[..., None]*np.array([.92, .56, .31], np.float32)
        rgb += faint[..., None]*.075
        cls.source = rgb16(rgb)
        # Deliberately provide unusable starless pixels around the branches.
        diffuse[(x >= 158) & (x <= 166) & (y >= 120)] = .14
        cls.starless = rgb16(diffuse)
        cls.model = engine.analyze(cls.source, sky_mask=sky, starless=cls.starless)

    def test_lp_validation_and_projection(self):
        legacy = engine.validate({"stars": 50})
        self.assertEqual(legacy["processing_version"], 1)
        self.assertFalse(legacy["lp_gradient"]["enabled"])
        self.assertEqual(legacy["ground_blend"], 0)
        new = engine.validate({**engine.DEFAULT_SETTINGS, "lp_gradient": {"enabled": True}})
        self.assertEqual(new["processing_version"], 2)
        self.assertEqual(engine.validate({**new, "lp_gradient": {"enabled": False}})["processing_version"], 2)
        data = validate_lp_gradient(dict(start_xy=[.9, .9], end_xy=[.1, .1], auto=False))
        weight = lp_gradient_weight(data, (101, 101), (101, 101))
        self.assertAlmostEqual(float(weight[65, 45]), float(weight[45, 65]), places=6)
        np.testing.assert_array_equal(weight[44:65, 26:57], lp_gradient_weight(data, (101, 101), (21, 31), (26, 44)))
        self.assertTrue(np.all(np.diff(weight, axis=0) >= 0))
        for bad in (dict(exposure=-2.1), dict(temp=51), dict(feather=101), dict(end_xy=[.88, .82])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_lp_gradient(bad)

    def test_auto_gradient_selects_broad_plateau_without_nebula(self):
        y, x = np.mgrid[:100, :160]
        bright = x >= 104
        foreground = y >= 85
        nebula = (x < 55) & (y > 46) & ~foreground
        image = np.full((100, 160, 3), .16, np.float32)
        image[bright] = .31
        image[nebula] = .62
        image[foreground] = .04
        zeros = np.zeros_like(x, np.float32)
        found = locate_lp_gradient(image, (~foreground).astype(np.float32), zeros, nebula.astype(np.float32))
        self.assertIsNotNone(found)
        start, end = found
        self.assertGreater(start[0], .68)
        self.assertLess(end[0], .50)
        self.assertLess(start[1], .85)

    def test_neutral_stellar_residual_and_lift_headroom(self):
        neutral = engine.apply(self.source, self.model, self.SETTINGS)
        np.testing.assert_array_equal(neutral, self.source)
        neutral_hi = engine.apply(self.source, self.model, {**self.SETTINGS, "stars": 100})
        np.testing.assert_array_equal(neutral_hi, neutral)
        for ev in (-1., .5):
            settings = {**self.SETTINGS, "lp_gradient": dict(enabled=True, auto=False, exposure=ev,
                                                               start_xy=[.10, .18], end_xy=[.90, .18])}
            changed = engine.apply(self.source, self.model, settings)
            self.assertTrue(np.all(changed[self.source < 65535] < 65535))
            measured = linear(self.source[44, 41])-linear(self.starless[44, 41])
            recovered = linear(changed[44, 41])-linear(self.starless[44, 41])*2**ev
            if ev < 0:
                np.testing.assert_allclose(recovered, measured, atol=.00007)
        tight = engine.apply(self.source, self.model, {**self.SETTINGS, "stars": 0})
        np.testing.assert_array_equal(tight[41:48, 38:45], self.source[41:48, 38:45])
        ratio = (linear(tight[47, 266, 1])-linear(self.starless[47, 266, 1])) / (
            linear(self.source[47, 266, 1])-linear(self.starless[47, 266, 1]))
        self.assertGreater(ratio, .55)
        self.assertLess(ratio, .99)

    def test_galaxy_boost_preserves_linear_channel_ratios(self):
        changed = engine.apply(self.source, self.model, {**self.SETTINGS, "galaxy": 100})
        band = np.s_[62:118, 128:167]
        base = linear(self.source[band])
        result = linear(changed[band])
        self.assertGreater(float(np.abs(result-base).max()), .008)
        np.testing.assert_allclose(result/result[..., 1:2], base/base[..., 1:2], atol=.0005)

    def test_lab_emission_ignores_warm_broadband_and_supports_local_removal(self):
        settings = {**self.SETTINGS, "emission": 100, "emission_reach": 100, "emission_hue": 50}
        result = engine.apply(self.source, self.model, settings)
        lab_in = cv2.cvtColor(self.source.astype(np.float32)/65535, cv2.COLOR_RGB2Lab)
        lab_out = cv2.cvtColor(result.astype(np.float32)/65535, cv2.COLOR_RGB2Lab)
        self.assertGreater(float(lab_out[74, 81, 1]-lab_in[74, 81, 1]), 1.5)
        self.assertGreater(float(lab_out[74, 81, 0]-lab_in[74, 81, 0]), .2)
        np.testing.assert_array_equal(result[76, 227], self.source[76, 227])
        h, w = self.source.shape[:2]
        raster = np.zeros((h, w), np.uint8)
        raster[65:84, 71:92] = 255
        local = set_raster(new_mask("局部排除", "emission", (w, h), {"strength": 0}), raster)
        excluded = engine.apply(self.source, self.model, {**settings, "masks": [local]})
        np.testing.assert_array_equal(excluded[74, 81], self.source[74, 81])

    def test_halpha_response_preserves_faint_color_and_separates_recorded_magenta(self):
        evidence = np.broadcast_to(np.linspace(0, 7, 141, dtype=np.float32), (2, 141))
        lab = np.empty((2, 141, 3), np.float32)
        lab[..., 0] = 50
        lab[..., 1] = 12
        lab[0, :, 2] = -3
        lab[1, :, 2] = 3
        base = cv2.cvtColor(lab, cv2.COLOR_Lab2LRGB)
        result = stretch_halpha(base, evidence, np.ones_like(evidence), 56, 50)
        np.testing.assert_array_equal(result[:, 0], base[:, 0])
        adjusted = cv2.cvtColor(result, cv2.COLOR_LRGB2Lab)
        delta = adjusted-cv2.cvtColor(base, cv2.COLOR_LRGB2Lab)
        self.assertGreater(float(delta[:, 28, 1].min()), .6)
        self.assertGreater(float(delta[0, 68, 1]-delta[1, 68, 1]), 2.)
        self.assertGreater(float(np.diff(delta[..., 1], axis=1).min()), -.03)
        self.assertLess(float(np.diff(delta[..., 1], axis=1).max()), .75)
        self.assertLess(float(np.max(np.abs(delta[..., 2]))), .06)

    def test_crown_retains_original_detail_and_contact_has_no_gain_step(self):
        lp = dict(enabled=True, auto=False, exposure=-1, start_xy=[.98, .48], end_xy=[.05, .48])
        settings = {**self.SETTINGS, "lp_gradient": lp, "ground_blend": 55}
        isolated = engine.apply(self.source, self.model, settings)
        all_tools = engine.apply(self.source, self.model, {**settings, "galaxy": 100, "emission": 100, "stars": 0})
        np.testing.assert_array_equal(isolated[125:151, 160:162], all_tools[125:151, 160:162])
        ratio = linear(isolated[137, 161:164, 1])/linear(self.source[137, 161:164, 1])
        self.assertLess(float(np.max(np.abs(np.diff(ratio)))), .01)
        gain = linear(isolated[154:180, 265, 1])/linear(self.source[154:180, 265, 1])
        self.assertLess(float(np.max(np.abs(np.diff(gain, n=2)))), .024)
        np.testing.assert_array_equal(all_tools[190:], self.source[190:])
        halo = engine.render_halo(settings)
        top = max(0, 80-halo)
        tile = engine.apply(self.source[top:188+halo], self.model, settings, origin=(0, top))
        np.testing.assert_array_equal(tile[80-top:188-top], isolated[80:188])
        layers = engine.render_components(self.source, self.model, settings)
        self.assertIn("光害渐变", layers)
        recomposed = self.source.astype(np.float64)/65535
        for layer in layers.values():
            if "delta" in layer:
                recomposed += layer["delta"]
        np.testing.assert_array_equal(np.rint(recomposed*65535).astype(np.uint16), isolated)

    def test_contact_reaches_below_enclosed_optical_gaps(self):
        h, w = 230, 550
        ground = np.zeros((h, w), np.uint8)
        ground[190:] = 255
        ground[109:190, 112:438] = 255
        ground[95:109, 112:438] = 116
        ground[158:179, 254:275] = 116
        source = np.full((h, w, 3), 30500, np.uint16)
        source[ground == 255] = 2200
        scope = engine._sky_from_small(source, (h, w), ground_mask=ground)
        geometry = engine._sky_correction_geometry(source, source, scope, ground)
        closed = engine._ground_contact(scope, ground, source, None)
        measured = engine._ground_contact(scope, ground, source, geometry)
        self.assertLess(float(closed[0, 263]), 135)
        self.assertGreaterEqual(float(measured[0, 263]), 175)

    def test_bright_star_protection_cannot_blacken_noisy_padded_sky(self):
        h, w = self.source.shape[:2]
        rng = np.random.default_rng(219)
        light = np.clip(.14+rng.normal(0, .028, size=(h, w)), .07, .25).astype(np.float32)
        source = rgb16(np.repeat(light[..., None], 3, axis=2))
        # A leaking bright source supplies a wide PSF hint and a bright local
        # reference across a much dimmer, noisy foreground-matte collar.
        stellar_hint = np.zeros((h, w), np.float32)
        stellar_hint[70:100, 12:74] = 1
        reference = np.full((h, w, 3), .86, np.float32)
        model = engine.analyze(source, sky_mask=np.ones((h, w), np.uint8), starless=source)
        model = replace(model, bright_star_wings=stellar_hint, bright_star_background=reference,
                        darkroom_band=np.zeros((h, w), np.float32))
        ground = np.zeros((h, w), np.uint8)
        ground[85:110, :95] = 122
        lp = validate_lp_gradient(dict(enabled=True, auto=False, exposure=-1.8,
                                       start_xy=[.05, .3], end_xy=[.95, .3]))
        settings = {**self.SETTINGS, "lp_gradient": lp, "ground_blend": 55}
        result = engine.apply(source, model, settings, ground_mask=ground)
        tested = np.s_[70:100, 12:74]
        attenuation = np.exp2(lp_gradient_weight(lp, (h, w), (h, w))*lp["exposure"])
        expected = rgb16(linear(source)*attenuation[..., None])
        np.testing.assert_allclose(result[tested], expected[tested], atol=1)

    def test_leaking_stellar_core_keeps_its_width_with_both_exposure_tools(self):
        h, w = 192, 330
        y, x = np.mgrid[:h, :w].astype(np.float32)
        cy, cx = 76, 94
        radius2 = (x-cx)**2 + (y-cy)**2
        # Mimic a clipped-looking remnant on a wide PSF. The imported plate
        # retains a strong core, while the rest of the wings remain in stars.
        ambient = .146
        peak = .85*np.exp(-radius2/(2*8.1**2))
        remain = .69*np.exp(-radius2/(2*6.2**2))
        source = rgb16(np.repeat((ambient+peak)[..., None], 3, axis=2))
        continuum = rgb16(np.repeat((ambient+remain)[..., None], 3, axis=2))
        model = engine.analyze(source, sky_mask=np.ones((h, w), np.uint8), starless=continuum)
        lp = dict(enabled=True, auto=False, exposure=-.60, start_xy=[.40, .55], end_xy=[.91, .56])
        result = engine.apply(source, model, {**self.SETTINGS, "sky_exposure": 100, "lp_gradient": lp})
        before, rendered = [image[cy, cx:cx+34, 1].astype(np.float64)/65535 for image in (source, result)]
        self.assertLess(rendered[-3], before[-3]-.14)
        self.assertGreater(rendered[0], .95*before[0])
        self.assertLessEqual(np.max(np.diff(rendered)), 1/65535)
        def fwhm(profile):
            level = .5*(profile[0]+profile[-1])
            return 2*np.interp(level, profile[::-1], np.arange(profile.size)[::-1])
        self.assertLessEqual(fwhm(rendered)-fwhm(before), 2.)

    def test_lp_application_softens_along_measured_broadband(self):
        h, w = 218, 340
        y, x = np.mgrid[:h, :w].astype(np.float32)
        axis = 113 + .35*y
        band = np.exp(-((x-axis)/21)**2)
        continuum = rgb16(np.repeat((.093+.040*band)[..., None], 3, axis=2))
        rng = np.random.default_rng(743)
        points = np.zeros((h, w), np.float32)
        for cy in range(8, h-8, 8):
            cols = rng.integers(int(axis[cy, 0])-27, int(axis[cy, 0])+27, size=16)
            points[cy, cols] = .16
        source = rgb16(linear(continuum)+cv2.GaussianBlur(points, (0, 0), .8)[..., None])
        model = engine.analyze(source, sky_mask=np.ones((h, w), np.uint8), starless=continuum)
        lp = dict(enabled=True, auto=False, exposure=-.60, start_xy=[.5, .33], end_xy=[.5, .03])
        result = engine.apply(source, model, {**self.SETTINGS, "lp_gradient": lp})
        applied = np.log2(linear(result[..., 1])/linear(source[..., 1]))
        for row in (99, 130, 165, 187):
            center = round(float(axis[row, 0]))
            self.assertGreater(applied[row, center], -.47)
            self.assertLess(applied[row, 55], -.57)
            self.assertLess(np.max(np.abs(np.diff(applied[row, 55:center]))), .035)

    def test_contact_weight_is_horizontal_over_an_irregular_horizon(self):
        contact = np.array([[178, 183, 183, 119, 122, 126, 142, 188, 190]], dtype=np.float32)
        model = replace(self.model, contact_y=contact)
        weight = engine._darkroom_contact_weight(model, self.source.shape[:2], (0, 0), 1, 55)
        np.testing.assert_array_equal(weight, np.broadcast_to(weight[:, :1], weight.shape))
        self.assertLess(float(np.max(np.abs(np.diff(weight[:, 0])))), .028)
        self.assertAlmostEqual(float(weight[191, 0]), 0.)
        self.assertGreater(float(weight[148, 0]), .5)
        self.assertLess(float(weight[148, 0]), .9)

    def test_soft_tree_matte_collar_has_no_bright_outline(self):
        h, w = 240, 350
        y, x = np.mgrid[:h, :w]
        clip = ((x-242)/38)**2+((y-163)/36)**2
        crown = clip < 1
        twigs = crown & ((x+2*y) % 7 < 4)
        trunk = (np.abs(x-242) < 4) & (y >= 150)
        soil = y >= 207
        sky = ~(twigs | trunk | soil)
        base = np.where(sky[..., None], np.full((h, w, 3), .21, np.float32), .007)
        source = rgb16(base)
        # A semi-transparent collar on the matte runs through clear sky.
        # The imported starless plate is deliberately unusable in that collar.
        protection = np.where(crown | trunk | soil, 255, np.where(clip < 3.2, 100, 0)).astype(np.uint8)
        altered = base.copy()
        altered[(clip < 2.4) & ~soil] *= np.array([1.4, .4, .6], np.float32)
        model = engine.analyze(source, starless=rgb16(altered), ground_mask=protection)
        settings = {**self.SETTINGS, "sky_exposure": 100, "ground_blend": 55}
        result = engine.apply(source, model, {**settings, "galaxy": 100, "emission": 100, "stars": 0})
        for row in (124, 138, 157, 173, 190):
            clear = sky[row] & (x[row] > 170)
            np.testing.assert_allclose(result[row, clear, :],
                                       np.broadcast_to(result[row, 100, :], (np.count_nonzero(clear), 3)), atol=1)
        np.testing.assert_array_equal(result[215:], source[215:])


if __name__ == "__main__":
    unittest.main()
