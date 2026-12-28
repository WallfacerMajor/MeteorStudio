import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from psd_tools import PSDImage
from PIL import ImageCms

from panorama_composite import FORMAT, save_project, _prepare_track
from panorama_ps_layers import export_ps_layers


class PanoramaPhotoshopLayersTest(unittest.TestCase):
    def test_sparse_psb_and_true_editable_mask(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("base", "raw", "out"):
                (root / name).mkdir()
            base = np.full((105, 140, 4), 11000, np.uint16)
            base[:, :, 3] = 65535
            base[55:65, 60:66, 3] = 0
            base_path = root / "base" / "base.tif"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            tifffile.imwrite(base_path, base, photometric="rgb", extrasamples=["unassalpha"],
                             iccprofile=profile)
            source = np.full((52, 70, 3), 8000, np.uint16)
            source[24:28, 8:62] = 31000
            roi_path = root / "roi.tif"
            tifffile.imwrite(roi_path, source, photometric="rgb")
            track = {"id": "m1", "night": "12.13", "source_raw": str(root / "raw" / "m1.NEF"),
                     "enabled": True, "status": "verified", "aligned_rgb16": str(roi_path),
                     "aligned_offset_xy": [30, 30], "target_endpoints_xy": [[39, 56], [91, 56]],
                     "mask_width_px": 8, "feather_px": 3, "exposure_ev": .5,
                     "blend_mode": "screen"}
            project = {"format": FORMAT, "night": "12.13", "base_path": str(base_path),
                       "base_shape": list(base.shape), "output_mode": "combined",
                       "global_exposure_ev": .5, "tracks": [track]}
            path = save_project(project, root / "project.json")
            report = export_ps_layers(path, root / "out")
            self.assertEqual(report["composed_ids"], ["m1"])
            jsx = Path(report["assembly_jsx"]).read_text(encoding="utf-8-sig")
            self.assertIn("hideAllMask()", jsx)
            self.assertIn("m1_RGB16.tif", jsx)
            document = PSDImage.open(report["psb_path"])
            self.assertEqual((document.version, document.size, document.depth), (2, (140, 105), 16))
            self.assertEqual(len(document), 1)
            self.assertTrue(document[0].has_mask())
            self.assertEqual(document[0].blend_mode.value, b"scrn")
            item = report["layers"][0]
            x0, y0, x1, y1 = item["box"]
            self.assertEqual(document[0].bbox, (x0, y0, x1, y1))
            rgb = tifffile.imread(item["rgb_tiff"])
            mask = tifffile.imread(item["mask_tiff"])
            self.assertEqual(rgb.dtype, np.uint16)
            self.assertEqual(mask.dtype, np.uint16)
            for channel in range(3):
                raw = document[0]._channels[channel].get_data(x1-x0, y1-y0, 16)
                np.testing.assert_array_equal(np.frombuffer(raw, dtype=">u2").reshape(mask.shape), rgb[:, :, channel])
            raw_mask = document[0]._channels[-1].get_data(x1-x0, y1-y0, 16)
            np.testing.assert_array_equal(np.frombuffer(raw_mask, dtype=">u2").reshape(mask.shape), mask)
            prepared = _prepare_track(track, list(base.shape), 0.5)
            weighted = prepared[1].copy()
            weighted[base[30:82, 30:100, 3] == 0] = 0
            visible = rgb.astype(np.float32) * (mask[:, :, None].astype(np.float32)/65535)
            self.assertLessEqual(float(np.abs(visible - weighted[y0-30:y1-30, x0-30:x1-30]).max()), 2.0)
            self.assertGreater(int(rgb.max()), int(visible.max()))  # mask has not already been applied.
            self.assertEqual(len(document.composite(force=True).getbands()), 4)


if __name__ == "__main__":
    unittest.main()
