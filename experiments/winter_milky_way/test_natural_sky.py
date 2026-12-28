"""Focused regressions for the natural winter development controls."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

try:
    from psd_tools import PSDImage
except ImportError:
    PSDImage = None

from white_balance import decode_srgb, encode_srgb
from winter_one_click import WinterSession, load_settings, preset_settings, render_settings
from .engine import analyze, apply, export_image, render_components, separate_stars
from .sky_balance import LUMA, analyze_sky_balance, correct_sky_balance
from .stellar_glow import analyze_stellar_glow
from .winter_ps import export_photoshop
from .winter_workflow import PreparedImage


BASE = dict(strength=100, galaxy=0, emission=0, stars=50, glow_enabled=False)


def rgb16(linear):
    return np.rint(encode_srgb(np.clip(linear, 0, 1))*65535).astype(np.uint16)


class NaturalSkyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h, w = 280, 392
        y, x = np.ogrid[:h, :w]
        cls.ground = np.broadcast_to(y >= 242, (h, w))
        cls.sky = (~cls.ground).astype(np.uint8)
        gray = np.broadcast_to(.008+.012*y/h, (h, w))
        cls.natural = gray[..., None]*np.array([.94, 1., 1.06])
        dome = (x/w)**2*(.1+.9*(y/h)**2)
        pollution = dome[..., None]*np.array([.043, .022, .006])
        polluted = cls.natural+pollution
        polluted[cls.ground] = [.004, .008, .003]
        polluted[100:113, 15:28] *= .12
        galaxy = (.004*np.exp(-((x-215)/18)**2-((y-.35*x-20)/22)**2))[..., None]
        polluted += galaxy*np.array([1., .65, .92])
        cls.continuum = rgb16(polluted)
        stars = np.zeros_like(polluted)
        for sy, sx, intensity in ((50, 101, .63), (126, 211, .10), (130, 297, .55), (202, 210, .44)):
            stars += (intensity*np.exp(-((x-sx)**2+(y-sy)**2)/7))[..., None]*[1.02, .95, .82]
        cls.source = rgb16(polluted+stars)
        cls.model = analyze(cls.source, sky_mask=cls.sky, starless=cls.continuum)

    def test_cast_and_horizon_glow_converge_without_flipping_vertical_gradient(self):
        before = decode_srgb(self.continuum.astype(np.float32)/65535)
        result = apply(self.continuum, self.model, dict(BASE, sky_balance=100))
        after = decode_srgb(result.astype(np.float32)/65535)
        low_right = np.s_[178:213, 320:373]
        before_color = np.mean(before[low_right][..., 0]-before[low_right][..., 2])
        after_color = np.mean(after[low_right][..., 0]-after[low_right][..., 2])
        self.assertLess(abs(after_color), .25*abs(before_color))
        top, bottom = np.s_[35:60, 20:63], np.s_[175:208, 20:63]
        slope = np.mean(after[bottom] @ LUMA)-np.mean(after[top] @ LUMA)
        natural_slope = np.mean(self.natural[bottom] @ LUMA)-np.mean(self.natural[top] @ LUMA)
        self.assertGreater(slope, .35*natural_slope)
        right_top = np.s_[35:60, 320:373]
        right_slope = np.mean(after[low_right] @ LUMA)-np.mean(after[right_top] @ LUMA)
        before_slope = np.mean(before[low_right] @ LUMA)-np.mean(before[right_top] @ LUMA)
        self.assertGreater(right_slope, 0)
        self.assertLess(right_slope, .5*before_slope)
        self.assertLess(np.mean(after[low_right]), np.mean(before[low_right]))

    def test_sky_and_shadow_safety_and_signed_layer(self):
        before = decode_srgb(self.continuum.astype(np.float32)/65535)
        for amount in (32, 36, 42, 100):
            settings = dict(BASE, sky_balance=amount, scope="full")
            pieces = render_components(self.continuum, self.model, settings)
            result = pieces["result"]["image"]
            after = decode_srgb(result.astype(np.float32)/65535)
            self.assertTrue(np.array_equal(result[self.ground], self.continuum[self.ground]))
            np.testing.assert_array_equal(result[102:110, 18:26], self.continuum[102:110, 18:26])
            self.assertGreater(float(after[~self.ground].min()), 0)
            self.assertLess(float(after[193, 350] @ LUMA), .7*float(before[193, 350] @ LUMA))
            self.assertTrue(np.all(pieces["光害柔衡"]["delta"][self.ground] == 0))
            summed = self.continuum.astype(np.float64)/65535
            for item in pieces.values():
                if "delta" in item:
                    summed += item["delta"]
            np.testing.assert_array_equal(np.rint(summed*65535).astype(np.uint16), result)

    def test_balance_slider_is_independent_of_overall_strength(self):
        settings = dict(BASE, sky_balance=32)
        low = apply(self.continuum, self.model, dict(settings, strength=16))
        high = apply(self.continuum, self.model, settings)
        self.assertTrue(np.any(high != self.continuum))
        np.testing.assert_array_equal(low, high)
        np.testing.assert_array_equal(
            apply(self.continuum, self.model, dict(settings, strength=0)), self.continuum)

    def test_upper_airglow_stays_dark_while_vertical_horizon_glow_is_removed(self):
        original = rgb16(self.natural)
        original[self.ground] = (1600, 1200, 1400)
        model = analyze(original, sky_mask=self.sky)
        reduced = apply(original, model, dict(BASE, sky_balance=100))
        np.testing.assert_allclose(reduced[10:35], original[10:35], atol=4)
        self.assertLess(float(reduced[202, 200].mean()), .86*float(original[202, 200].mean()))
        np.testing.assert_array_equal(reduced[self.ground], original[self.ground])

    def test_missing_sky_does_not_apply_balance_or_glow_even_in_full_scope(self):
        model = analyze(self.source, sky_mask=np.zeros_like(self.sky))
        settings = dict(BASE, scope="full", sky_balance=100, glow_enabled=True, glow=100)
        np.testing.assert_array_equal(apply(self.source, model, settings), self.source)

    def test_unpaired_quick_preview_caches_a_usable_star_difference(self):
        with tempfile.TemporaryDirectory() as folder, patch(
                "pretrained_detection.sky_mask", return_value=self.sky), patch(
                "experiments.winter_milky_way.engine.separate_stars",
                wraps=separate_stars) as separate:
            session = WinterSession()
            path = Path(folder)/"source.tif"
            tifffile.imwrite(path, self.source, photometric="rgb")
            default, original, _, _ = session.preview_quick(path, settings=BASE)
            tightened, _, _, _ = session.preview_quick(path, settings=dict(BASE, stars=15))
            np.testing.assert_array_equal(default, original)
            self.assertTrue(np.any(tightened[119:137, 201:221] < default[119:137, 201:221]))
            self.assertEqual(separate.call_count, 1)

    def test_old_json_keeps_zero_balance_and_explicit_glow_off(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"r10.json"
            path.write_text(json.dumps(dict(BASE, glow=20)), encoding="utf-8")
            saved = load_settings(path)
        self.assertEqual(saved["sky_balance"], 0)
        self.assertFalse(render_settings(saved, {"sky_balance": 25})["glow_enabled"])
        self.assertTrue(render_settings(saved, {"glow": 15})["glow_enabled"])
        self.assertFalse(render_settings(preset_settings(), {"glow": 0})["glow_enabled"])
        np.testing.assert_array_equal(apply(self.source, self.model, saved), self.source)
        for style, balance, glow, stars in (("natural", 32, 14, 50), ("clear", 42, 0, 32), ("winter", 36, 0, 0)):
            data = preset_settings(style)
            self.assertEqual((data["sky_balance"], data["glow"], data["stars"]), (balance, glow, stars))
            self.assertEqual(data["glow_enabled"], glow > 0)

    def test_star_tightening_agrees_across_export_tiles(self):
        settings = dict(BASE, stars=21, band=40, dust=28, galaxy=25, sky_balance=42)
        unchanged = apply(self.source, self.model, dict(settings, stars=50))
        reduced = apply(self.source, self.model, settings)
        self.assertTrue(np.any(unchanged[122:135, 203:219] > reduced[122:135, 203:219]))
        np.testing.assert_array_equal(unchanged[45:56, 96:107], reduced[45:56, 96:107])
        self.assertTrue(np.array_equal(reduced[self.ground], self.source[self.ground]))
        emphasized = apply(self.source, self.model, dict(settings, stars=100))
        self.assertTrue(np.any(emphasized[122:135, 203:219] > unchanged[122:135, 203:219]))
        pieces = render_components(self.source, self.model, settings)
        summed = self.source.astype(np.float64)/65535
        for item in pieces.values():
            if "delta" in item:
                summed += item["delta"]
        np.testing.assert_array_equal(np.rint(summed*65535).astype(np.uint16), reduced)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"source.tif"
            tifffile.imwrite(source, self.source, photometric="rgb")
            exported = export_image(source, folder, self.model, settings)
            np.testing.assert_array_equal(tifffile.imread(exported/"result.tif"), reduced)

    @unittest.skipIf(PSDImage is None, "psd-tools 未安装")
    def test_photoshop_exports_independent_reversible_sky_balance_layer(self):
        settings = dict(BASE, stars=32, sky_balance=42)
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)/"source.tif"
            tifffile.imwrite(source, self.source, photometric="rgb")
            exported = export_photoshop(PreparedImage(source, [], self.model), folder, settings)
            manifest = json.loads((exported/"photoshop_layers.json").read_text(encoding="utf-8"))
            document = PSDImage.open(exported/manifest["document"])
            width, height = document.size
            self.assertEqual(document.depth, 16)
            layer = next(layer for layer in document if layer.name == "光害柔衡 · 减")
            self.assertEqual(layer.blend_mode.value, b"fsub")
            self.assertTrue(layer.has_mask())
            composition = self.source.astype(np.int32)
            for layer in document[1:-1]:
                payload = np.stack([np.frombuffer(channel.get_data(width, height, 16), dtype=">u2")
                                    .reshape(height, width) for channel in layer._channels[:3]], axis=-1)
                mask = np.frombuffer(layer._channels[-1].get_data(width, height, 16), dtype=">u2").reshape(height, width)
                amount = np.rint(payload*(mask[..., None].astype(np.float32)/65535)).astype(np.int32)
                direction = -1 if layer.blend_mode.value == b"fsub" else 1
                composition = np.clip(composition+direction*amount, 0, 65535)
            np.testing.assert_array_equal(composition.astype(np.uint16), tifffile.imread(exported/"result.tif"))


class SkyBalanceFieldTests(unittest.TestCase):
    def test_bright_horizon_keeps_a_smooth_gradient_around_protected_structure(self):
        y, x = np.mgrid[0:1:220j, 0:1:336j].astype(np.float32)
        sky = (y < .86 + .02*np.sin(23*x)).astype(np.float32)
        dome = (x**3 * y**2.4)[..., None]*np.array([.50, .74, 1.0], np.float32)
        linear = .020 + .10*y[..., None] + dome
        linear[sky == 0] = .009
        # Local protection evidence sits on an otherwise uninterrupted glow.
        density = .32*np.exp(-((x-.80)/.047)**2 - ((y-.72)/.031)**2)
        zero = np.zeros_like(sky)
        continuum = encode_srgb(linear)
        field = analyze_sky_balance(continuum, sky, zero, density, zero)
        for level in (.36, .40):
            with self.subTest(level=level):
                result = correct_sky_balance(continuum, field, sky, level)
                corrected = result @ LUMA
                delta = (continuum - result) @ LUMA
                # A bright spot followed by a dark ring reverses the gradient.
                self.assertGreater(float(np.diff(corrected[135:176, 260:280], axis=0).min()), 0)
                # Protection must not draw a visible shoulder in either direction.
                self.assertLess(float(np.abs(np.diff(delta[152:172, 245:293], n=2, axis=1)).max()), .001)
                self.assertLess(float(np.abs(np.diff(delta[135:177, 260:278], n=2, axis=0)).max()), .001)
                self.assertGreater(float(delta[128, 280]), .015)
                np.testing.assert_array_equal(result[sky == 0], continuum[sky == 0])

    def test_partial_sky_cells_measure_corner_glow_and_protect_emission(self):
        y, x = np.mgrid[0:1:210j, 0:1:310j].astype(np.float32)
        skyline = .81 + .045*np.sin(23*x) - .18*np.exp(-((x-.54)/.095)**2)
        sky = (y < skyline).astype(np.float32)
        night = .009 + .016*y
        dome = np.exp(-((x-.99)/.27)**2 - ((y-.86)/.22)**2)
        nebula = np.exp(-((x-.81)/.026)**2 - ((y-.62)/.023)**2)
        linear = (night[..., None] + dome[..., None]*[.043, .020, .009] +
                  nebula[..., None]*[.045, .007, .016]).astype(np.float32)
        linear[sky == 0] = .004
        branch = (x > .91) & (x < .916) & (y > .74) & (sky > 0)
        linear[branch] = .001
        continuum = encode_srgb(linear)
        zero = np.zeros_like(sky)
        field = analyze_sky_balance(continuum, sky, zero, zero, .07*nebula)
        result = correct_sky_balance(continuum, field, sky, .32)
        after = decode_srgb(result)
        clean = encode_srgb(linear - nebula[..., None]*[.045, .007, .016])
        clean_after = decode_srgb(correct_sky_balance(clean, field, sky, .32))
        corner = (x > .86) & (y > .72) & (sky > 0) & ~branch
        self.assertGreater(np.count_nonzero(corner), 200)
        self.assertLess(np.median(after[corner] @ LUMA), .84*np.median(linear[corner] @ LUMA))
        protected = nebula > .94
        np.testing.assert_allclose((after-clean_after)[protected],
                                   nebula[protected, None]*[.045, .007, .016], atol=.002)
        np.testing.assert_array_equal(result[(sky == 0) | branch], continuum[(sky == 0) | branch])

    def test_color_only_imbalance_is_corrected(self):
        y, x = np.mgrid[0:1:96j, 0:1:160j].astype(np.float32)
        tint = np.array([1, -LUMA[0]/LUMA[1], 0], np.float32)
        original = encode_srgb((.016+.005*y)[..., None] + (.008*x*x)[..., None]*tint)
        sky = np.ones_like(x)
        zero = np.zeros_like(x)
        field = analyze_sky_balance(original, sky, zero, zero, zero)
        result = correct_sky_balance(original, field, sky, .32)
        outer = x > .84
        self.assertLess(float(np.mean(result[..., 0][outer])), float(np.mean(original[..., 0][outer])))
        before_linear = decode_srgb(original)
        after_linear = decode_srgb(result)
        np.testing.assert_allclose(after_linear[outer] @ LUMA, before_linear[outer] @ LUMA, atol=.001)
        self.assertGreater(float(np.mean(after_linear[..., 1][outer])), float(np.mean(before_linear[..., 1][outer])))


class BrightStarGlowTests(unittest.TestCase):
    def test_white_core_recovers_warm_shoulder_and_leaves_diffuse_glow_quiet(self):
        y, x = np.ogrid[:120, :200]
        sky = np.broadcast_to(y < 100, (120, 200)).astype(np.float32)
        continuum = np.full((*sky.shape, 3), .07, np.float32)
        nebula = np.exp(-((x-145)**2+(y-43)**2)/170)
        continuum += nebula[..., None]*[.79, .47, .67]
        source = continuum.copy()
        radius = (x-38)**2+(y-40)**2
        source += np.exp(-radius/12)[..., None]*[.91, .53, .25]
        source += np.exp(-radius/1.8)[..., None]*1.9
        source[65, 103] = [.37, .37, .37]
        source[109, 133] = [.99, .99, .99]
        source = np.clip(source, 0, 1)
        glow = analyze_stellar_glow(source, sky, continuum=continuum)
        self.assertGreater(glow[40, 43, 0], 1.3*glow[40, 43, 2])
        self.assertGreater(glow[40, 53, 0], 0)
        self.assertGreater(glow[40, 43, 0], glow[40, 53, 0])
        self.assertFalse(np.any(glow[21:65, 125:167]))
        self.assertFalse(np.any(glow[60:71, 97:110]))
        self.assertFalse(np.any(glow[100:]))
