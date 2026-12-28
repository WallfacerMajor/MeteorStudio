import unittest

import numpy as np

from relative_star_match import match_star_centers


class RelativeStarMatchTests(unittest.TestCase):
    def test_different_focal_lengths_with_unrelated_stars(self):
        rng = np.random.default_rng(4137)
        src_shape, dst_shape = (1380, 2070), (1326, 1988)
        source = rng.uniform([150, 120], [1920, 1260], (350, 2))
        source_focal_px = 35 / 43.2666 * np.hypot(*src_shape)
        target_focal_px = 20.1 / 43.2666 * np.hypot(*dst_shape)
        rays = np.column_stack(((source[:, 0] - src_shape[1] / 2) / source_focal_px,
                                (source[:, 1] - src_shape[0] / 2) / source_focal_px,
                                np.ones(len(source))))
        angle = np.deg2rad(13)
        rotation = np.array([[np.cos(angle), 0, np.sin(angle)],
                             [0, 1, 0],
                             [-np.sin(angle), 0, np.cos(angle)]])
        shifted = rays @ rotation.T
        target = shifted[:, :2] / shifted[:, 2:] * target_focal_px
        target += [dst_shape[1] / 2, dst_shape[0] / 2]
        source += rng.normal(0, .12, source.shape)
        target += rng.normal(0, .12, target.shape)
        source = np.concatenate((source, rng.uniform([0, 0], [2070, 1380], (100, 2))))
        target = np.concatenate((target, rng.uniform([0, 0], [1988, 1326], (100, 2))))
        source = source[rng.permutation(len(source))].astype(np.float32)
        target = target[rng.permutation(len(target))].astype(np.float32)
        pairs, quality = match_star_centers(source, target, src_shape, dst_shape, 35, 20.1)
        self.assertGreaterEqual(len(pairs), 100)
        self.assertGreaterEqual(quality["holdout_pairs"], 60)
        self.assertLess(quality["median_error"], 1)

    def test_unrelated_fields_are_rejected(self):
        rng = np.random.default_rng(8321)
        source = rng.uniform([0, 0], [2070, 1380], (1000, 2)).astype(np.float32)
        target = rng.uniform([0, 0], [1988, 1326], (1000, 2)).astype(np.float32)
        with self.assertRaises(ValueError):
            match_star_centers(source, target, (1380, 2070), (1326, 1988), 35, 20.1)


if __name__ == "__main__":
    unittest.main()
