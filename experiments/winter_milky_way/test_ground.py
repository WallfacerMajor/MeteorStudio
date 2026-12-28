"""Focused safeguards for original-coordinate ground denoising."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.winter_milky_way.ground import combine


class GroundTests(unittest.TestCase):
    def test_static_noise_reduces_and_changed_ground_uses_reference(self):
        rng = np.random.default_rng(71)
        h, w = 144, 224
        yy, xx = np.mgrid[:h, :w]
        texture = 4500 + (xx % 17)*75 + (yy % 13)*60 + 900*(np.sin(xx*.11)*np.cos(yy*.15))
        base = np.stack((texture, texture*.9, texture*.78), axis=-1).astype(np.float32)
        paths = []
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for index in range(7):
                frame = base + rng.normal(0, 270, (h, w, 3))
                # Reference branch moves against later frames. Its outline
                # must not be replaced by a median ghost.
                branch_x = 92 if index == 3 else 96
                frame[84:136, branch_x:branch_x+4] = 420
                frame[116:125, 170:176] = 62000 if index == 3 else 20000
                if index == 6:
                    frame = np.roll(frame, 5, axis=1)
                image = np.clip(frame, 0, 65535).astype(np.uint16)
                path = root / "input" / f"light_{index:02}.tif"
                path.parent.mkdir(exist_ok=True)
                tifffile.imwrite(path, image, photometric="rgb")
                paths.append(path)
            output = root / "output" / "ground.tif"
            combine(paths, 3, output)
            ref = tifffile.imread(paths[3])
            result = tifffile.imread(output)
            confidence = tifffile.imread(output.with_name("ground-confidence.tif"))
            report = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(result.shape, ref.shape)
            self.assertEqual(result.dtype, np.uint16)
            self.assertEqual(report["reference_index"], 3)
            self.assertGreaterEqual(len(report["accepted_indices"]), 3)
            # Smooth fixed ground benefits from multi-frame temporal noise.
            zone = np.s_[38:70, 25:65]
            target = base[zone]
            self.assertLess(np.mean(np.abs(result[zone].astype(float)-target)),
                            np.mean(np.abs(ref[zone].astype(float)-target))*.85)
            self.assertTrue(np.array_equal(result[100:130, 92:96], ref[100:130, 92:96]))
            self.assertTrue(np.array_equal(result[116:125, 170:176], ref[116:125, 170:176]))
            self.assertTrue(np.all(confidence[116:125, 170:176] == 0))


if __name__ == "__main__":
    unittest.main()
