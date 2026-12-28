"""Independent synthetic pair regressions; no external star removal is used."""
import tempfile
import unittest
import json
from pathlib import Path

import numpy as np
import tifffile

from .engine import analyze, apply, emission_view, galaxy_view, local_mask_view, export_image, _color_shift
from .region_masks import new_mask, set_raster


class LayerControlTests(unittest.TestCase):
    def test_neutral_color_controls_are_identity(self):
        color = np.array([[[1., .72, .81], [.86, 1., .65]]], np.float32)
        midpoint = np.full((1, 2), 50, np.float32)
        self.assertLess(float(np.abs(_color_shift(color, midpoint, midpoint)-color).max()), 1e-6)

    @classmethod
    def setUpClass(cls):
        h, w = 280, 360
        yy, xx = np.mgrid[:h, :w]
        base = .105 + .000025*xx
        band = np.exp(-((xx-130-.32*yy)/33)**2)*.027
        first = np.exp(-(((xx-92)/22)**2+((yy-77)/15)**2))*.035
        second = np.exp(-(((xx-280)/25)**2+((yy-115)/20)**2))*.030
        rgb = np.repeat((base+band)[..., None], 3, axis=2)
        rgb[..., 0] += first+second
        rgb[225:] = .08
        cls.starless = np.rint(rgb*65535).astype(np.uint16)
        source = cls.starless.copy()
        for x, y in ((125, 70), (150, 95), (180, 145), (270, 90)):
            source[y, x] = 50000
        cls.source = source
        sky = np.zeros((h, w), np.uint8)
        sky[:224] = 255
        cls.model = analyze(source, sky_mask=sky, starless=cls.starless)

    def _mask(self, layer, x0, x1, values):
        h, w = self.source.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        mask[35:180, x0:x1] = 255
        return set_raster(new_mask(layer, layer, (w, h), values), mask)

    def test_layer_independence_and_local_override(self):
        base = dict(scope="full", strength=100, galaxy=0, emission=0, stars=50)
        first = self._mask("emission", 55, 130, dict(strength=100, hue=50, saturation=50, transition=50))
        second = self._mask("emission", 245, 315, dict(strength=100, hue=50, saturation=50, transition=50))
        settings = {**base, "masks": [first, second]}
        result = apply(self.source, self.model, settings)
        self.assertGreater(int(result[77, 92, 0]), int(self.source[77, 92, 0]))
        self.assertGreater(int(result[115, 280, 0]), int(self.source[115, 280, 0]))
        self.assertTrue(np.array_equal(result[225:], self.source[225:]))
        self.assertEqual(int(galaxy_view(self.model, settings, self.source.shape[:2]).max()), 0)
        self.assertGreater(int(emission_view(self.model, settings, self.source.shape[:2]).max()), 0)
        # Later overlapping exclusion wins in the overlap without clearing the first cloud.
        exclude = self._mask("emission", 85, 110, dict(strength=0, hue=50, saturation=50, transition=0))
        cut = apply(self.source, self.model, {**settings, "masks": [first, exclude, second]})
        self.assertLess(int(cut[77, 92, 0]), int(result[77, 92, 0]))
        self.assertEqual(int(cut[115, 280, 0]), int(result[115, 280, 0]))
        line = {**settings, "points": [[.1, .1], [.1, .8]], "width": .04}
        lined = apply(self.source, self.model, line)
        self.assertEqual(int(lined[115, 280, 0]), int(result[115, 280, 0]))

    def test_color_transition_and_tiles(self):
        mask = self._mask("emission", 52, 142, dict(strength=100, hue=50, saturation=50, transition=0))
        settings = dict(scope="full", strength=100, galaxy=0, emission=0, stars=50, masks=[mask])
        plain = apply(self.source, self.model, settings)
        mask["values"]["hue"] = 90
        mask["values"]["saturation"] = 100
        colored = apply(self.source, self.model, settings)
        self.assertFalse(np.array_equal(plain[70:85, 85:100], colored[70:85, 85:100]))
        self.assertTrue(np.array_equal(plain[108:125, 270:290], colored[108:125, 270:290]))
        colored_scope = emission_view(self.model, settings, self.source.shape[:2], depth=16)
        mask["values"].update(hue=50, saturation=50)
        self.assertTrue(np.array_equal(colored_scope,
                                       emission_view(self.model, settings, self.source.shape[:2], depth=16)))
        mask["values"]["transition"] = 100
        feather = local_mask_view(mask, self.source.shape[:2])
        self.assertGreater(float(feather[77, 51]), 0)
        full = apply(self.source, self.model, settings)
        tile = apply(self.source[50:150], self.model, settings, origin=(0, 50))
        self.assertLessEqual(int(np.abs(full[62:138].astype(np.int32)-tile[12:88].astype(np.int32)).max()), 1)

    def test_export_uses_same_local_layers(self):
        mask = self._mask("emission", 55, 130, dict(strength=100, hue=50, saturation=50, transition=50))
        settings = dict(scope="full", strength=100, galaxy=0, emission=0, stars=50, masks=[mask])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)/"source.tif"
            tifffile.imwrite(source, self.source, photometric="rgb")
            out = export_image(source, Path(directory)/"out", self.model, settings)
            path = Path(out["image"] if isinstance(out, dict) else out)
            if path.is_dir():
                path = next(path.glob("*.tif"))
            exported = tifffile.imread(path)
            expected = apply(self.source, self.model, settings)
            self.assertLessEqual(int(np.abs(exported.astype(np.int32)-expected.astype(np.int32)).max()), 1)
            record = json.loads((path.parent/"winter_milky_way.json").read_text(encoding="utf-8"))
            stat = source.stat()
            self.assertEqual(record["source_identity"], {"path": str(source.resolve()),
                             "size": stat.st_size, "modified_ns": stat.st_mtime_ns})

    def test_empty_signal_and_rotated_composition(self):
        h, w = 180, 260
        empty = np.full((h, w, 3), 7000, np.uint16)
        empty_model = analyze(empty, sky_mask=np.ones((h, w), np.uint8), starless=empty)
        settings = dict(scope="full", strength=100, galaxy=100, emission=100,
                        emission_reach=100, stars=50)
        empty_result = apply(empty, empty_model, settings)
        self.assertLessEqual(int(np.abs(empty_result.astype(np.int32)-empty.astype(np.int32)).max()), 1)
        rotated_source = np.rot90(self.source).copy()
        rotated_starless = np.rot90(self.starless).copy()
        rotated_sky = np.rot90(np.pad(np.ones((224, 360), np.uint8), ((0, 56), (0, 0)))).copy()
        rotated = analyze(rotated_source, sky_mask=rotated_sky, starless=rotated_starless)
        self.assertGreater(int(emission_view(rotated, settings, rotated_source.shape[:2]).max()), 0)
        self.assertEqual(apply(rotated_source, rotated, settings).shape, rotated_source.shape)


if __name__ == "__main__":
    unittest.main()
