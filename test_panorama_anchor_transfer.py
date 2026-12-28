import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from panorama_alignment import project_sky_mercator, target_pixels_to_radec
from panorama_anchor_transfer import _fit_transfer, load_transfer


class AnchorTransferTests(unittest.TestCase):
    def test_original_star_transfer_has_independent_holdout(self):
        rng = np.random.default_rng(71)
        reference_size, target_size = (1800, 900), (2000, 1200)
        reference_params = np.array([.1, -.2, .3, 450.])
        target_params = np.array([.1, -.2, .42, 560.])
        reference = rng.uniform([180, 130], [1600, 780], (160, 2))
        world = target_pixels_to_radec(reference, reference_params, reference_size[0])
        target = project_sky_mercator(world, target_params, target_size[0])
        valid = ((target > 30) & (target < np.array(target_size)-30)).all(axis=1)
        reference, target = reference[valid], target[valid]
        self.assertGreater(len(reference), 100)
        reference_proxy = (reference + rng.normal(0, .25, reference.shape)) / 2
        target_proxy = (target + rng.normal(0, .25, target.shape)) / 2
        false_reference = rng.uniform([0, 0], [900, 450], (50, 2))
        false_target = rng.uniform([0, 0], [1000, 600], (50, 2))
        reference_proxy = np.concatenate([reference_proxy, false_reference]).astype(np.float32)
        target_proxy = np.concatenate([target_proxy, false_target]).astype(np.float32)
        order = rng.permutation(len(reference_proxy))
        result = _fit_transfer(reference_proxy[order], target_proxy[order],
                               reference_params, reference_size, (0., 1.),
                               target_size, (0., 1.),
                               {"reference_proxy_size": [900, 450],
                                "target_proxy_size": [1000, 600]})
        self.assertGreaterEqual(result["training_pairs"], 50)
        self.assertGreaterEqual(result["holdout_pairs"], 12)
        self.assertLess(result["holdout_median_px"], 2)
        self.assertLess(result["holdout_p90_px"], 3)
        self.assertEqual(len(result["anchors"]), result["training_pairs"])

    def test_transfer_rejects_changed_target_pts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base, pts, manifest = root / "底图.tif", root / "原工程.pts", root / "transfer.json"
            base.write_bytes(b"original")
            pts.write_bytes(b"pts")
            stat = base.stat()
            data = {"format": "MeteorStudioPanoramaAnchorTransfer", "version": 1,
                    "target_base": {"path": str(base.resolve()), "size": stat.st_size,
                                    "mtime_ns": stat.st_mtime_ns},
                    "target_pts": str(pts.resolve()),
                    "target_pts_sha256": hashlib.sha256(b"pts").hexdigest(),
                    "anchors": [{}] * 50, "holdout": [{}] * 12,
                    "named_star_checks": [{"accepted": True}] * 4,
                    "holdout_median_px": 1, "holdout_p90_px": 2}
            manifest.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_transfer(manifest, base.resolve(), pts.resolve()), data)
            pts.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "PTS"):
                load_transfer(manifest, base.resolve(), pts.resolve())


if __name__ == "__main__":
    unittest.main()
