"""R9 source evidence, independent controls, and compositing contract."""
import unittest
from dataclasses import replace

import cv2
import numpy as np

from experiments.winter_milky_way.engine import (
    analyze, apply, effective_mask_view, local_mask_view, render_components, validate)
from experiments.winter_milky_way.region_masks import new_mask, set_raster


class R9SignalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h, w = 216, 320
        yy, xx = np.mgrid[:h, :w]
        rng = np.random.default_rng(97)
        sky = .065+.00009*xx+.00004*yy
        diagonal = xx-.55*yy-88
        diffuse = .038*np.exp(-(diagonal/37)**2)
        red = .018*np.exp(-((diagonal-15)/17)**2)*np.exp(-((yy-100)/55)**2)
        base = np.stack((sky+diffuse+red, sky+diffuse*.95, sky+diffuse+red*.22), axis=-1)
        base += rng.normal(0, .0005, base.shape)
        base = np.clip(base, 0, 1)
        source = base.copy()
        for x, y, power in ((95, 35, .7), (110, 75, .4), (145, 100, .3), (190, 155, .8)):
            source += (power*np.exp(-((xx-x)**2+(yy-y)**2)/(2*(3+power*5)**2)))[..., None]
        cls.starless = np.rint(base*65535).astype(np.uint16)
        cls.source = np.rint(np.clip(source, 0, 1)*65535).astype(np.uint16)
        cls.sky = np.full((h, w), 255, np.uint8)
        cls.sky[180:] = 0
        cls.model = analyze(cls.source, sky_mask=cls.sky, starless=cls.starless)

    def _mask(self, name, layer, region):
        mask = np.zeros(self.sky.shape, np.float32)
        mask[region] = 1
        return set_raster(new_mask(name, layer, self.sky.shape[::-1]), mask)

    def test_independent_broad_detail_and_target_color(self):
        common = dict(scope="full", strength=100, galaxy=100, emission=0, stars=50)
        low = apply(self.source, self.model, {**common, "galaxy_broad": 0, "galaxy_detail": 50})
        high = apply(self.source, self.model, {**common, "galaxy_broad": 100, "galaxy_detail": 50})
        self.assertGreater(int(np.abs(high.astype(np.int32)-low.astype(np.int32)).sum()), 1000)
        emission = {**common, "galaxy": 0, "emission": 100, "emission_target_mix": 100}
        measured = replace(self.model, emission_core=np.full(self.source.shape[:2], .025, np.float32))
        blue = apply(self.source, measured, {**emission, "emission_target": "#264BC9"})
        red = apply(self.source, measured, {**emission, "emission_target": "#D94F30"})
        self.assertGreater(int(np.abs(blue.astype(np.int32)-red.astype(np.int32)).sum()), 100)
        weights = np.array([.2126, .7152, .0722])
        self.assertLess(float(np.mean(np.abs((blue.astype(np.float32)-red.astype(np.float32)) @ weights))), 60)

    def test_effective_mask_signal_overlap_and_ground(self):
        first = self._mask("first", "galaxy", np.s_[25:150, 50:230])
        second = self._mask("second", "galaxy", np.s_[60:115, 100:180])
        settings = {"scope": "full", "galaxy": 0, "emission": 0, "masks": [first, second]}
        first["values"]["strength"] = 100
        second["values"]["strength"] = 0
        raw = local_mask_view(first, self.sky.shape, depth=32)
        actual = effective_mask_view(self.model, settings, first, self.sky.shape, depth=32)
        self.assertGreater(raw[90, 120], .99)
        self.assertEqual(float(actual[90, 120]), 0)
        self.assertEqual(float(actual[205, 120]), 0)
        self.assertGreater(float(actual[45, 110]), 0)
        ground = np.zeros(self.sky.shape, np.uint8)
        ground[:, :80] = 255
        protected = effective_mask_view(self.model, settings, first, self.sky.shape, ground_mask=ground)
        self.assertEqual(int(protected[45, 70]), 0)
        self.assertGreater(int(protected[45, 110]), 0)
        settings["galaxy_hue"] = 90
        settings["galaxy_saturation"] = 0
        np.testing.assert_array_equal(actual, effective_mask_view(self.model, settings, first, self.sky.shape, depth=32))

    def test_component_reconstruction_and_chunk(self):
        local = self._mask("nebula", "emission", np.s_[30:145, 60:200])
        local["target_color"] = "#2F5BDA"
        local["target_mix"] = 70
        settings = {"scope": "full", "strength": 100, "band": 25, "dust": 10,
                    "galaxy": 75, "emission": 100, "emission_target_mix": 15,
                    "masks": [local]}
        measured = replace(self.model, emission_core=np.full(self.source.shape[:2], .025, np.float32))
        parts = render_components(self.source, measured, settings)
        reconstructed = parts["base"]["image"].astype(np.float32)/65535
        for name, item in parts.items():
            if name not in ("base", "result"):
                reconstructed += item["delta"]
        reconstructed = np.rint(np.clip(reconstructed, 0, 1)*65535).astype(np.uint16)
        np.testing.assert_array_equal(reconstructed, parts["result"]["image"])
        np.testing.assert_array_equal(parts["result"]["image"], apply(self.source, measured, settings))
        self.assertTrue(any(name.startswith("发射星云:") and name != "发射星云:全局" for name in parts))
        tile = render_components(self.source[70:130], measured, settings, origin=(0, 70))
        np.testing.assert_allclose(tile["银河宽尺度"]["delta"][8:-8], parts["银河宽尺度"]["delta"][78:122], atol=1e-4)

    def test_validation(self):
        self.assertEqual(validate({})["galaxy_detail"], 50)
        with self.assertRaises(ValueError):
            validate({"emission_target": "red"})
        with self.assertRaises(ValueError):
            validate({"masks": [{"layer": "emission", "target_mix": 101}]})


if __name__ == "__main__":
    unittest.main()
