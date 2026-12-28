"""Targeted evidence for measured broadband red emission and star-halo safety."""
from __future__ import annotations

import unittest

import numpy as np

try:
    from .emission import analyze_emission
except ImportError:
    from emission import analyze_emission


class EmissionTests(unittest.TestCase):
    def test_recorded_cloud_without_star_color_halos(self):
        h, w = 480, 640
        yy, xx = np.mgrid[:h, :w]
        base = .16 + .00008*xx + .00003*yy
        rgb = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
        # Smooth red lens/sky cast, which must not become a nebula.
        rgb[..., 0] += .018 + .00002*xx
        cloud = np.exp(-((xx-340)**2+(yy-190)**2)/(2*28**2))
        rgb[..., 0] += cloud*.025
        # One orange and one blue bright star with broad chromatic wings.
        orange = np.exp(-((xx-105)**2+(yy-140)**2)/(2*7**2))
        blue = np.exp(-((xx-520)**2+(yy-155)**2)/(2*8**2))
        rgb += orange[..., None]*np.array([.72, .49, .20], np.float32)
        rgb += blue[..., None]*np.array([.26, .47, .72], np.float32)
        rgb = np.clip(rgb, 0, 1)
        result = analyze_emission(rgb, np.ones((h, w), np.float32))
        self.assertEqual(result.shape, rgb.shape)
        self.assertEqual(result.dtype, np.float32)
        self.assertTrue(np.isfinite(result).all())
        cloud_signal = float(np.median(result[180:201, 330:351, 0]))
        orange_halo = float(np.percentile(result[105:176, 70:141, 0], 95))
        blue_halo = float(np.percentile(result[120:191, 485:556, 0], 95))
        clean_sky = float(np.percentile(result[300:420, 50:200, 0], 95))
        self.assertGreater(cloud_signal, .04)
        self.assertLess(orange_halo, cloud_signal*.25)
        self.assertLess(blue_halo, cloud_signal*.1)
        self.assertLess(clean_sky, .01)

    def test_no_sky_is_empty(self):
        rgb = np.full((64, 96, 3), .2, np.float32)
        result = analyze_emission(rgb, np.zeros((64, 96), np.float32))
        self.assertFalse(np.any(result))

    def test_extended_magenta_wings_survive_bright_core(self):
        h, w = 480, 640
        yy, xx = np.mgrid[:h, :w]
        rgb = np.full((h, w, 3), .18, np.float32)
        wings = np.exp(-((xx-310)**2/(2*58**2)+(yy-190)**2/(2*26**2)))
        rgb[..., 0] += wings*.045
        rgb[..., 2] += wings*.055
        core = np.exp(-((xx-310)**2+(yy-190)**2)/(2*3**2))
        rgb += core[..., None]*.78
        result = analyze_emission(np.clip(rgb, 0, 1), np.ones((h, w), np.float32))
        wing = float(np.median(result[180:201, 350:371, 0]))
        clean = float(np.median(result[50:100, 50:100, 0]))
        self.assertGreater(wing, .012)
        self.assertLess(clean, .005)


if __name__ == "__main__":
    unittest.main()
