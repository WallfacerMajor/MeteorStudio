"""Historical ground versions reopen with their own mask and reference."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.winter_milky_way.ground_editor import open_project, apply_polygons


class GroundEditorTests(unittest.TestCase):
    def test_base_current_and_historical_versions(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("siril-crop-full.tif", "recomposed-old.tif", "recomposed-new.tif"):
                tifffile.imwrite(root/name, np.zeros((40, 60, 3), np.uint16), photometric="rgb")
            for name, value in (("ground-mask-crop.tif", 1), ("ground-mask-old.tif", 80), ("ground-mask-new.tif", 220)):
                tifffile.imwrite(root/name, np.full((40, 60), value, np.uint8))
            sidecar = {"schema": 1, "sources": ["a.ARW", "b.ARW", "c.ARW"],
                       "reference_index_1based": 2, "reference_index_current": 3,
                       "base_image": "siril-crop-full.tif", "current_image": "recomposed-new.tif",
                       "default_ground_mask": "ground-mask-crop.tif", "current_ground_mask": "ground-mask-new.tif",
                       "versions": [{"image": "recomposed-old.tif", "mask": "ground-mask-old.tif", "reference_index_1based": 1},
                                    {"image": "recomposed-new.tif", "mask": "ground-mask-new.tif", "reference_index_1based": 3}]}
            (root/"winter-stack.json").write_text(json.dumps(sidecar), encoding="utf-8")
            for image, expected_mask, expected_reference in (("siril-crop-full.tif", 1, 2),
                                                              ("recomposed-old.tif", 80, 1),
                                                              ("recomposed-new.tif", 220, 3)):
                project = open_project(root/image, (40, 60))
                self.assertEqual(int(project.mask[0, 0]), expected_mask)
                self.assertEqual(project.reference_index, expected_reference)
            base = open_project(root/"siril-crop-full.tif", (40, 60)).mask
            edited = apply_polygons(base, [("ground", [(0, 0), (.5, 0), (0, .5)])])
            self.assertEqual(int(edited[2, 2]), 255)
            self.assertEqual(int(edited[-1, -1]), 1)


if __name__ == "__main__":
    unittest.main()
