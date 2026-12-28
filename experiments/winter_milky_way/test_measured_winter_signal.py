"""Paired RGB16 controls for real signed continuum, red arcs, and stellar PSFs."""
from dataclasses import dataclass
import unittest

import cv2
import numpy as np

from .emission import analyze_emission_details
from .engine import PRESETS, analyze, apply, galaxy_view, render_components, render_halo
from .galaxy import analyze_galaxy
from .paired_star_reduction import reduce_paired_stars


@dataclass(frozen=True)
class SignalScene:
    source: np.ndarray
    starless: np.ndarray
    control: np.ndarray
    no_arc: np.ndarray
    sky: np.ndarray
    dust: np.ndarray
    flank: np.ndarray
    arc: np.ndarray
    faint_arc: np.ndarray
    halo: np.ndarray
    pollution: np.ndarray


def _rgb16(rgb):
    return np.rint(np.clip(rgb, 0, 1)*65535).astype(np.uint16)


def _gaussian(x, y, cx, cy, sx, sy):
    return np.exp(-.5*(((x-cx)/sx)**2+((y-cy)/sy)**2))


def signal_scene():
    h, w = 420, 592
    y, x = np.mgrid[:h, :w].astype(np.float32)
    rng = np.random.default_rng(171)
    sky = ((y < 365+13*np.sin(x/71)) & ~((x < 76) & (y > 329+x*.4))).astype(np.uint8)
    diagonal = x-88-.35*y
    galaxy = .022*np.exp(-.5*(diagonal/60)**2)
    dim = np.maximum(.185+.000102*x+.000048*y+.00000005*x*y, .1)
    smooth_red = .034*_gaussian(x, y, 465, 345, 116, 103)
    dim += smooth_red*.55
    background = np.repeat(dim[..., None], 3, axis=2)
    background[..., 0] += .007+.000018*x+smooth_red
    background[..., 2] += .004
    background += rng.normal(0, .0009, background.shape).astype(np.float32)
    control = background.copy()
    control[..., :] += galaxy[..., None]
    dust_axis = diagonal-10*np.sin(y/24)
    dusty = .012*np.exp(-.5*(dust_axis/6.2)**2)*np.exp(-.5*((y-171)/73)**2)
    no_arc = control-dusty[..., None]
    red_path = x-(378+66*np.cos((y-165)/67))
    arc_amplitude = (.0045+.004*_gaussian(x, y, 410, 146, 52, 40))*np.exp(-.5*((y-176)/61)**2)
    arc_signal = arc_amplitude*np.exp(-.5*(red_path/3.9)**2)
    starless = no_arc.copy()
    starless[..., 0] += arc_signal
    halo = _gaussian(x, y, 498, 93, 10, 12)
    # Leave a weak real-world chromatic halo in the starless estimate.
    starless[..., 0] += halo*.008
    no_arc[..., 0] += halo*.008
    control[..., 0] += halo*.008
    background[..., 0] += halo*.008
    source = starless.copy()
    stars = np.zeros_like(source)
    for cx, cy, power, sigma, tint in [(75, 109, .043, 1.0, (1., .89, .78)),
                                      (186, 141, .21, 2.3, (.81, .92, 1.)),
                                      (498, 93, .85, 2.7, (1., .77, .60))]:
        stars += _gaussian(x, y, cx, cy, sigma, sigma)[..., None]*power*np.array(tint, np.float32)
    stars += halo[..., None]*np.array([.075, .033, .013], np.float32)
    # A smooth pair mismatch, an elongated residual, and signed negative
    # traces should survive the star slider unchanged.
    stars += .014*_gaussian(x, y, 290, 121, 31, 28)[..., None]
    stars += .021*_gaussian(x, y, 272, 268, 2.6, 35)[..., None]
    stars -= .006*_gaussian(x, y, 172, 151, 5, 2.4)[..., None]
    stars += rng.normal(0, .00045, stars.shape).astype(np.float32)
    source += stars
    for frame in (source, starless, control, no_arc):
        frame[sky == 0] = np.array([.071, .092, .079], np.float32)
    return SignalScene(_rgb16(source), _rgb16(starless), _rgb16(control), _rgb16(no_arc), sky,
                       (np.abs(dust_axis) < 3) & (y > 115) & (y < 224),
                       (np.abs(dust_axis) > 13) & (np.abs(dust_axis) < 19) & (y > 115) & (y < 224),
                       (np.abs(red_path) < 2) & (y > 113) & (y < 205),
                       (np.abs(red_path) < 2) & (y > 221) & (y < 254),
                       halo > .22, (x > 458) & (y > 240) & (y < 345))


class MeasuredSignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = signal_scene()
        cls.source = cls.scene.source.astype(np.float32)/65535
        cls.continuum = cls.scene.starless.astype(np.float32)/65535
        cls.model = analyze(cls.scene.source, sky_mask=cls.scene.sky, starless=cls.scene.starless)
        cls.base = dict(scope="full", strength=100, galaxy=0, emission=0, stars=50,
                        sky_balance=0, sky_exposure=0, glow_enabled=False)

    def test_negative_dust_is_measured_and_active_in_galaxy_presets(self):
        scene = self.scene
        sky = self.scene.sky.astype(np.float32)
        features = analyze_galaxy(self.continuum, sky, starfield_rgb=self.source)
        control = analyze_galaxy(scene.control.astype(np.float32)/65535, sky)
        self.assertGreater(float(np.median(features.dust[scene.dust])), .0012)
        self.assertLess(float(np.percentile(control.dust[scene.dust], 99)), .00025)
        self.assertLess(float(np.percentile(features.dust[scene.pollution], 99)), .00025)
        # A preset's legacy dark-contrast slider is zero, but galaxy details
        # should still carry a measurable negative layer through PS export.
        settings = {**next(iter(PRESETS.values())), "scope": "full", "sky_exposure": 0,
                    "sky_balance": 0, "emission": 0, "galaxy_broad": 0}
        self.assertEqual(settings["dust"], 0)
        parts = render_components(scene.source, self.model, settings)
        detail = parts["银河细节"]["delta"].mean(axis=2)
        self.assertLess(float(np.median(detail[scene.dust])), -.001)
        self.assertGreater(float(np.median(detail[scene.flank])), -.0002)
        self.assertGreater(float(np.median(galaxy_view(self.model, settings, scene.sky.shape, depth=32)[scene.dust])), .013)
        disabled = {**settings, "galaxy_detail": 0}
        np.testing.assert_array_equal(apply(scene.source, self.model, disabled), scene.source)

    def test_recorded_faint_red_arc_and_illumination_controls(self):
        scene = self.scene
        sky = scene.sky.astype(np.float32)
        gas = analyze_emission_details(self.continuum, sky, starfield_rgb=self.source)
        no_gas = analyze_emission_details(scene.no_arc.astype(np.float32)/65535, sky, starfield_rgb=self.source)
        self.assertGreater(float(np.median(gas.core[scene.arc])), .012)
        self.assertGreater(float(np.median(gas.weak[scene.faint_arc])), .0016)
        self.assertLess(float(np.percentile(no_gas.core[scene.arc], 99)), .001)
        self.assertLess(float(np.percentile(gas.weak[scene.halo], 99)), .001)
        self.assertLess(float(np.percentile(gas.core[scene.pollution], 99)), .001)
        deltas = []
        for reach in (0, 100):
            result = apply(scene.source, self.model, {**self.base, "emission": 100, "emission_reach": reach})
            deltas.append(result.astype(np.float32)/65535-self.source)
        self.assertGreater(float(np.median(deltas[1][scene.faint_arc, 0]-deltas[0][scene.faint_arc, 0])), .002)
        self.assertGreater(float(np.median(deltas[1][scene.arc, 0])), .016)
        self.assertLess(float(np.percentile(deltas[1][scene.pollution, 0], 99)), .002)
        # The R-only arc has no corresponding luminance signal in G/B.
        galaxy = analyze_galaxy(self.continuum, sky, starfield_rgb=self.source)
        control = analyze_galaxy(scene.no_arc.astype(np.float32)/65535, sky, starfield_rgb=self.source)
        np.testing.assert_array_equal(galaxy.diffuse, control.diffuse)
        np.testing.assert_array_equal(galaxy.dust, control.dust)

    def test_narrow_lane_inside_a_brighter_band_is_not_brightened(self):
        h, w = 320, 500
        y, x = np.mgrid[:h, :w].astype(np.float32)
        sky = np.ones((h, w), np.float32)
        background = .16+.00008*x+.0005*y
        center = y-78-.25*x-8*np.sin(x/53)
        bright_band = .075*np.exp(-.5*(center/19)**2)
        lane = .027*np.exp(-.5*(center/2.9)**2)*np.exp(-.5*((x-248)/106)**2)
        control = np.repeat((background+bright_band)[..., None], 3, axis=2)
        source = _rgb16(control-lane[..., None])
        core = (np.abs(center) < 1.5) & (np.abs(x-248) < 100)
        self.assertTrue(np.all(source[..., 1][core].astype(np.float32)/65535 > background[core]))
        model = analyze(source, sky_mask=sky, starless=source)
        settings = {**self.base, "galaxy": 75, "galaxy_detail": 65}
        detail = render_components(source, model, settings)["银河细节"]["delta"].mean(axis=2)
        self.assertLess(float(np.median(detail[core])), -.001)
        control_dust = analyze_galaxy(control, sky).dust
        self.assertLess(float(np.percentile(control_dust, 99)), .0005)

    def test_correlated_chroma_grain_has_no_nebula_scale_signal(self):
        h, w = self.scene.sky.shape
        y, x = np.mgrid[:h, :w].astype(np.float32)
        sky = np.ones((h, w), np.float32)
        rgb = np.repeat((.15+.06*(x/w)**2+.03*y/h)[..., None], 3, axis=2)
        grain = np.random.default_rng(192).normal(size=rgb.shape).astype(np.float32)
        grain = cv2.GaussianBlur(grain, (0, 0), 3)
        rgb += grain*(.003/grain.std())
        gas = analyze_emission_details(rgb, sky, starfield_rgb=rgb)
        self.assertLess(float(np.percentile(gas.core, 99.9)), .0005)
        self.assertLess(float(np.mean(gas.weak > .002)), .003)

    def test_reduction_changes_compact_stars_with_no_dark_rings(self):
        scene = self.scene
        residual = self.source-self.continuum
        remaining = reduce_paired_stars(residual, self.source, .8, weight=scene.sky.astype(np.float32))
        np.testing.assert_array_equal(remaining[residual <= 0], residual[residual <= 0])
        self.assertTrue(np.all(remaining[residual > 0] >= 0))
        for x, y in ((75, 109), (186, 141)):
            ratio = remaining[y, x].mean()/residual[y, x].mean()
            self.assertLess(ratio, .76)
            self.assertGreater(ratio, .35)
        for patch in (np.s_[76:110, 481:515], np.s_[106:138, 279:305], np.s_[240:296, 269:276]):
            np.testing.assert_allclose(remaining[patch], residual[patch], atol=.0001)
        bright = apply(scene.source, self.model, {**self.base, "stars": 10})
        np.testing.assert_array_equal(bright[90:96, 495:501], scene.source[90:96, 495:501])
        self.assertLess(int(bright[141, 186, 2]), int(scene.source[141, 186, 2])-3000)
        np.testing.assert_array_equal(apply(scene.source, self.model, self.base), scene.source)

    def test_combined_render_is_tiled_and_reconstructs(self):
        scene = self.scene
        settings = {**self.base, "scope": "auto", "galaxy": 90, "emission": 70, "emission_reach": 85, "stars": 18}
        parts = render_components(scene.source, self.model, settings)
        reconstructed = scene.source.astype(np.float64)/65535
        for part in parts.values():
            if "delta" in part:
                reconstructed += part["delta"]
        full = parts["result"]["image"]
        np.testing.assert_array_equal(_rgb16(reconstructed), full)
        np.testing.assert_array_equal(full[scene.sky == 0], scene.source[scene.sky == 0])
        y0, y1 = 125, 238
        margin = render_halo(settings)
        tile = apply(scene.source[y0-margin:y1+margin], self.model, settings, origin=(0, y0-margin))
        np.testing.assert_array_equal(tile[margin:-margin], full[y0:y1])

    def test_winter_preset_uses_supplied_ground_and_protects_a_leaky_bright_core(self):
        from winter_one_click import preset_settings

        scene = self.scene
        ground = 255*(1-scene.sky)
        source = scene.source.copy()
        continuum = scene.starless.copy()
        # An imported separation retained a large share of the warm stellar
        # peak. Toning the continuum must not make a hole in the clipped core.
        center = np.s_[92:95, 497:500]
        source[center] = (65535, 57000, 45000)
        continuum[center] = (61000, 54500, 44000)
        model = analyze(source, starless=continuum, ground_mask=ground.astype(np.uint8))
        settings = preset_settings("winter")
        result = apply(source, model, settings)
        np.testing.assert_array_equal(result[center], source[center])
        np.testing.assert_array_equal(result[ground == 255], source[ground == 255])
        np.testing.assert_array_equal(apply(source, model, dict(settings, strength=0)), source)
        distance = cv2.distanceTransform(scene.sky, cv2.DIST_L2, 3)
        np.testing.assert_array_equal(model.galaxy_dust[distance <= .09*min(scene.sky.shape)], 0)
        np.testing.assert_array_equal(model.galaxy_depth[distance <= .09*min(scene.sky.shape)], 0)


if __name__ == "__main__":
    unittest.main()
