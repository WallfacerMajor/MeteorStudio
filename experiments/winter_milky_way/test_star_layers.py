"""Synthetic structure and tiled reconstruction checks for local star separation."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .star_layers import TILE_HALO, separate_stars, separate_tile
except ImportError:
    from star_layers import TILE_HALO, separate_stars, separate_tile


def scene():
    h, w = 420, 620
    yy, xx = np.mgrid[:h, :w]
    base = .12+.00005*xx+.00004*yy
    rgb = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
    cloud = np.exp(-((xx-330)**2/(2*60**2)+(yy-170)**2/(2*28**2)))
    rgb[..., 0] += cloud*.05
    rgb[..., 2] += cloud*.035
    broad_band = np.exp(-((xx-210)**2/(2*85**2)+(yy-235)**2/(2*45**2)))
    rgb += broad_band[..., None]*.018
    for x, y, size, color in ((330, 170, 2.2, (.7, .7, .7)),
                              (270, 135, 2.8, (.55, .45, .35)),
                              (385, 155, 4.5, (.30, .50, .8)),
                              (95, 105, 3.0, (.8, .55, .25)),
                              (500, 80, 5.5, (.9, .8, .7))):
        point = np.exp(-((xx-x)**2+(yy-y)**2)/(2*size**2))
        rgb += point[..., None]*np.asarray(color, np.float32)
    rgb = np.clip(rgb, 0, 1).astype(np.float32)
    sky = np.ones((h, w), np.float32)
    sky[340:] = 0
    return rgb, sky, cloud


class StarLayerTests(unittest.TestCase):
    def test_exact_reconstruction_and_diffuse_preservation(self):
        rgb, sky, cloud = scene()
        layers = separate_stars(rgb, sky)
        self.assertEqual(layers.starless.dtype, np.float32)
        self.assertLess(float(np.max(np.abs(layers.starless+layers.stars-rgb))), 1e-7)
        self.assertTrue(np.array_equal(layers.starless[340:], rgb[340:]))
        self.assertFalse(np.any(layers.stars[340:]))
        self.assertLess(float(np.mean(layers.mask[:340])), .35)
        self.assertGreater(float(np.mean(rgb[165:176, 325:336]-layers.starless[165:176, 325:336])), .015)
        # The colored M42-like wings and broad Milky Way remain in starless.
        for x, y in ((290, 190), (365, 185), (220, 240)):
            self.assertLess(float(np.max(np.abs(layers.starless[y, x]-rgb[y, x]))), .012)
        self.assertGreater(float(np.mean(layers.starless[160:190, 300:320, 0]-
                                      layers.starless[160:190, 300:320, 1])), .009)

    def test_tile_center_matches_global_with_halo(self):
        rgb, sky, _ = scene()
        full = separate_stars(rgb, sky)
        x0, y0, x1, y1 = 180, 175, 440, 255
        self.assertGreaterEqual(TILE_HALO, 48)
        left, top = x0-TILE_HALO, y0-TILE_HALO
        right, bottom = x1+TILE_HALO, y1+TILE_HALO
        tile = separate_tile(rgb[top:bottom, left:right], sky[top:bottom, left:right])
        ys, xs = slice(y0-top, y1-top), slice(x0-left, x1-left)
        self.assertLess(float(np.max(np.abs(tile.starless[ys, xs]-full.starless[y0:y1, x0:x1]))), .002)
        self.assertLess(float(np.max(np.abs(tile.stars[ys, xs]-full.stars[y0:y1, x0:x1]))), .002)

    def test_no_sky_is_identity(self):
        rgb, sky, _ = scene()
        sky[:] = 0
        layers = separate_stars(rgb, sky)
        self.assertTrue(np.array_equal(layers.starless, rgb))
        self.assertFalse(np.any(layers.stars))


if __name__ == "__main__":
    unittest.main()
