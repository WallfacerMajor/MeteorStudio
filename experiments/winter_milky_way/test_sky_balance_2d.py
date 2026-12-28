"""Synthetic linear-light regressions for two-dimensional sky balancing."""
import unittest

import numpy as np

from white_balance import decode_srgb, encode_srgb
from .sky_balance import LUMA, analyze_sky_balance, correct_sky_balance


class SkyBalance2DTests(unittest.TestCase):
    def setUp(self):
        self.y, self.x = np.mgrid[0:1:220j, 0:1:350j].astype(np.float32)
        self.zero = np.zeros_like(self.x)
        self.sky = (self.y < .925 + .012*np.sin(26*self.x)).astype(np.float32)

    def analyze(self, linear, *, sky=None, galaxy=None, density=None, emission=None,
                halo=None, foreground=None, diagnostics=None):
        original = encode_srgb(linear.astype(np.float32))
        field = analyze_sky_balance(
            original, self.sky if sky is None else sky,
            self.zero if galaxy is None else galaxy,
            self.zero if density is None else density,
            self.zero if emission is None else emission,
            halo=halo, foreground=foreground, diagnostics=diagnostics)
        return original, field

    def bright_sky(self):
        vertical = .023 + .55*self.y**3
        cyan = np.exp(-((self.x-.90)/.29)**2 - ((self.y-.90)/.29)**2)
        yellow = np.exp(-((self.x-.05)/.26)**2 - ((self.y-.84)/.22)**2)
        return (vertical[..., None] + cyan[..., None]*[.12, .28, .38] +
                yellow[..., None]*[.19, .13, .035]).astype(np.float32)

    def test_bright_symmetric_and_off_axis_glow_retains_twenty_percent(self):
        linear = self.bright_sky()
        original, field = self.analyze(linear)
        self.assertIsNotNone(field)
        result = correct_sky_balance(original, field, self.sky, .36)
        corrected = decode_srgb(result)
        before = linear @ LUMA
        after = corrected @ LUMA
        clean_reference = .041
        for center in (.13, .50, .89):
            region = (np.abs(self.x-center) < .038) & (self.y > .82) & (self.y < .87)
            self.assertGreater(float(np.median(original[region] @ LUMA)), .60)
            residual = float(np.median((after[region]-clean_reference) /
                                       (before[region]-clean_reference)))
            self.assertGreater(residual, .14)
            self.assertLess(residual, .26)
        for cyan_or_yellow in ((self.x < .17), (self.x > .83)):
            region = cyan_or_yellow & (self.y > .82) & (self.y < .87)
            old_cast = np.ptp(linear[region], axis=1)
            new_cast = np.ptp(corrected[region], axis=1)
            self.assertLess(float(np.median(new_cast/old_cast)), .30)

        # The correction must not introduce an island or hard ridge.
        delta = ((result-original) @ LUMA)[30:185, 20:-20]
        for axis in (0, 1):
            self.assertLess(float(np.max(np.abs(np.diff(delta, n=2, axis=axis)))), .001)
        self.assertGreater(float(np.min(np.diff(after[126:184, 240:326], axis=0))), 0)
        np.testing.assert_array_equal(result[self.sky == 0], original[self.sky == 0])

    def test_corner_gain_coexists_with_vertical_and_asymmetric_glow(self):
        linear = self.bright_sky()
        falloff = 1-.31*(2*self.x-1)**2*(1-self.y)**2
        vignetted = linear*falloff[..., None]
        branch = (self.x < .028) & (self.y < .14) & (self.y > .04)
        vignetted[branch] *= .10
        original, field = self.analyze(vignetted)
        result = correct_sky_balance(original, field, self.sky, .36)
        corrected = decode_srgb(result)
        for outer in ((self.x < .055), (self.x > .945)):
            region = outer & (self.y < .12) & ~branch
            observed = (vignetted @ LUMA)[region]
            unvignetted = (linear @ LUMA)[region]
            recovered = (corrected @ LUMA)[region]
            self.assertGreater(float(np.median((recovered-observed)/(unvignetted-observed))), .40)
            self.assertLess(float(np.max(recovered/observed)), 1.50)
        center = (np.abs(self.x-.5) < .035) & (self.y < .12)
        np.testing.assert_allclose(corrected[center] @ LUMA, vignetted[center] @ LUMA, atol=.0006)
        np.testing.assert_array_equal(result[branch], original[branch])
        bright = (self.x > .86) & (self.y > .83) & (self.y < .89)
        self.assertLess(float(np.median(corrected[bright] @ LUMA)),
                        .33*float(np.median(vignetted[bright] @ LUMA)))

    def test_sampling_masks_preserve_measured_detail_without_inserting_holes(self):
        background = self.bright_sky()
        red = np.exp(-((self.x-.81)/.032)**2 - ((self.y-.58)/.036)**2)
        stars = np.exp(-((self.x-.57)/.018)**2 - ((self.y-.53)/.017)**2)
        galaxy = np.exp(-((self.x-.41)/.10)**2 - ((self.y-.54-.20*self.x)/.041)**2)
        branches = (self.x > .72) & (self.x < .77) & (self.y > .73)
        visible = (background + red[..., None]*[.09, .019, .03] +
                   galaxy[..., None]*[.030, .025, .032] +
                   stars[..., None]*[.47, .33, .23]).astype(np.float32)
        visible[branches] = .005
        measures = dict(galaxy=.065*galaxy, emission=.085*red, halo=stars, foreground=branches)
        clean_original, clean_field = self.analyze(background, **measures)
        original, field = self.analyze(visible, **measures)
        clean = decode_srgb(correct_sky_balance(clean_original, clean_field, self.sky, .36))
        adjusted = decode_srgb(correct_sky_balance(original, field, self.sky, .36))
        protected_signal = (red > .83) | (stars > .83) | (galaxy > .83)
        np.testing.assert_allclose((adjusted-clean)[protected_signal],
                                   (visible-background)[protected_signal], atol=.001)
        np.testing.assert_array_equal(encode_srgb(visible)[branches],
                                      correct_sky_balance(original, field, self.sky, .36)[branches])
        delta = (visible-adjusted) @ LUMA
        for row in (.53, .58, .62):
            section = delta[round(row*219), 115:320]
            self.assertLess(float(np.max(np.abs(np.diff(section, n=2)))), .001)

    def test_fit_uses_only_protected_sky_pixels_and_reports_exact_footprint(self):
        linear = (.045 + .16*self.y**2)[..., None]*np.ones(3, np.float32)
        red = np.exp(-((self.x-.5)/.028)**2 - ((self.y-.62)/.042)**2)
        linear[..., 0] += .038*red
        soft_sky = self.sky.copy()
        mixed = (self.x < .09) & (self.y < .31)
        soft_sky[mixed] = .959
        foreground = (self.x > .91) & (self.y > .45)
        galaxy = (self.x > .27) & (self.x < .35) & (self.y < .65)
        density = (self.x < .14) & (self.y > .31) & (self.y < .63)
        emission = (self.x > .66) & (self.x < .72) & (self.y < .27)
        halo = (self.x > .57) & (self.x < .62) & (self.y > .45) & (self.y < .51)
        diagnostics = {}
        _, field = self.analyze(linear, sky=soft_sky, foreground=foreground,
                                galaxy=.01*galaxy, density=.4*density,
                                emission=.003*emission, halo=halo, diagnostics=diagnostics)
        self.assertIsNotNone(field)
        contributing = diagnostics["sample_mask"]
        weights = diagnostics["sample_weights"]
        samples = diagnostics["samples"]
        self.assertGreater(int(contributing.sum()), 500)
        self.assertEqual(len(samples), len(weights))
        self.assertTrue(np.all(weights > 0))
        for excluded in (mixed, foreground, galaxy, density, emission, halo,
                         red > .75, diagnostics["boundary_exclusion"],
                         diagnostics["signal_exclusion"], ~diagnostics["clean_mask"]):
            self.assertFalse(np.any(contributing & excluded))
        self.assertTrue(np.all(diagnostics["measured_red_mask"][red > .75]))
        yy = np.rint(samples[:, 1]*(soft_sky.shape[0]-1)).astype(int)
        xx = np.rint(samples[:, 0]*(soft_sky.shape[1]-1)).astype(int)
        self.assertTrue(np.all(contributing[yy, xx]))
        self.assertEqual(diagnostics["background_coefficients"].shape, (11, 3))
        self.assertGreaterEqual(float(diagnostics["flat_gain"].min()), 1.)
        self.assertLessEqual(float(diagnostics["flat_gain"].max()), 2.600001)
        self.assertTrue(np.all(diagnostics["subtraction_linear"] >= 0))

    def test_paired_edge_samples_recover_corners_with_center_protected(self):
        attenuated = (.068+.30*self.y**2) * (1-.72*(2*self.x-1)**2*(1-self.y)**2)
        linear = attenuated[..., None]*np.ones(3, np.float32)
        protected = (self.x > .145) & (self.x < .855)
        diagnostic = {}
        original, field = self.analyze(linear, galaxy=.025*protected, diagnostics=diagnostic)
        self.assertIsNotNone(field)
        self.assertFalse(np.any(diagnostic["sample_mask"] & protected))
        self.assertGreater(diagnostic["flat_strength"], .45)
        adjusted = correct_sky_balance(original, field, self.sky, .36)
        for edge in (self.x < .045, self.x > .955):
            region = edge & (self.y > .022) & (self.y < .095)
            self.assertGreater(float(np.median(adjusted[region]/original[region])), 1.1)

    def test_off_sparse_and_cropped_processing(self):
        linear = self.bright_sky()
        original, field = self.analyze(linear)
        np.testing.assert_array_equal(correct_sky_balance(original, field, self.sky, 0), original)
        active = correct_sky_balance(original, field, self.sky, .36)
        for region in (np.s_[:93, 57:102], np.s_[93:174, 102:]):
            tiled = correct_sky_balance(original[region], field[region], self.sky[region], .36)
            np.testing.assert_array_equal(tiled, active[region])
        endpoint = (168, 320)
        levels = [correct_sky_balance(original[endpoint][None, None],
                                      field[endpoint][None, None], self.sky[endpoint][None, None],
                                      level)[0, 0] @ LUMA for level in np.linspace(0, 1, 101)]
        self.assertGreater(float(np.min(-np.diff(levels))), 0)
        self.assertLess(float(np.max(-np.diff(levels))), .05)

        _, unsupported = self.analyze(linear, sky=(self.x < .12).astype(np.float32))
        self.assertIsNone(unsupported)
        with_unmeasured_side = .08*(self.x > .47)
        original, field = self.analyze(linear, galaxy=with_unmeasured_side)
        self.assertIsNotNone(field)
        unmeasured = self.x > .82
        output = correct_sky_balance(original, field, self.sky, .76)
        np.testing.assert_array_equal(output[unmeasured], original[unmeasured])
        self.assertFalse(np.all(output[self.x < .42] == original[self.x < .42]))

    def test_uniform_tinted_reference_is_preserved(self):
        uniform = np.broadcast_to([.018, .020, .023], (*self.sky.shape, 3))
        original, field = self.analyze(uniform)
        np.testing.assert_array_equal(correct_sky_balance(original, field, self.sky, 1), original)


if __name__ == "__main__":
    unittest.main()
