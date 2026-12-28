import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import tifffile

from experiments.winter_milky_way.winter_cli import main, _same_registered_canvas
from experiments.winter_milky_way.region_masks import new_mask, add_brush


class WinterCliTests(unittest.TestCase):
    def test_associated_protection_and_strict_source_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original_dir, output_dir = root / "siril", root / "branch"
            original_dir.mkdir()
            output_dir.mkdir()
            rgb = np.full((32, 48, 3), 9000, np.uint16)
            original = original_dir / "siril-crop-full.tif"
            source = output_dir / "branch.tif"
            for path in (original, source, root / "starless.tif"):
                tifffile.imwrite(path, rgb, photometric="rgb")
            original_sidecar = {"crop_xywh": [0, 0, 48, 32]}
            (original_dir / "winter-stack.json").write_text(json.dumps(original_sidecar), encoding="utf-8")
            stat = original.stat()
            identity = {"path": str(original.resolve()), "size": stat.st_size, "modified_ns": stat.st_mtime_ns}
            mask = np.zeros((32, 48), np.uint8)
            mask[16:] = 255
            protection = np.zeros_like(mask)
            protection[4:8] = 180
            tifffile.imwrite(output_dir / "ground.tif", mask)
            tifffile.imwrite(output_dir / "protect.tif", protection)
            record = {"schema": 1, "source_identity": identity, "source_siril_dir": str(original_dir),
                      "crop_xywh": [0, 0, 48, 32], "base_image": source.name, "current_image": source.name,
                      "default_ground_mask": "ground.tif", "current_ground_mask": "ground.tif",
                      "reference_index_1based": 1, "sources": ["a.ARW"],
                      "versions": [{"image": source.name, "mask": "ground.tif", "reference_index_1based": 1,
                                    "protection_mask": "protect.tif"}]}
            (output_dir / "winter-stack.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertTrue(_same_registered_canvas(source, identity))
            (root / "settings.json").write_text(json.dumps({"settings": {"scope": "full", "points": [[.5, .5]],
                "masks": []}, "source_identity": identity}), encoding="utf-8")
            seen = []
            with patch("experiments.winter_milky_way.winter_cli.export_enhanced",
                       side_effect=lambda *a, **kw: seen.append(kw["ground_mask"]) or output_dir):
                self.assertEqual(main([str(source), "--starless", str(root / "starless.tif"),
                    "--settings", str(root / "settings.json"), "--output", str(root / "out")]), 0)
            self.assertEqual(int(seen[0][5, 5]), 180)
            self.assertEqual(int(seen[0][20, 5]), 0)
            record["crop_xywh"] = [1, 0, 48, 32]
            (output_dir / "winter-stack.json").write_text(json.dumps(record), encoding="utf-8")
            self.assertFalse(_same_registered_canvas(source, identity))

    def test_synthetic_headless_export(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            h, w = 128, 192
            y, x = np.mgrid[:h, :w]
            signal = .08 + .025*np.exp(-((x-70-.3*y)/30)**2)
            source = np.repeat(np.rint(signal[..., None]*65535).astype(np.uint16), 3, axis=2)
            starless = source.copy()
            tifffile.imwrite(root / "source.tif", source, photometric="rgb")
            tifffile.imwrite(root / "starless.tif", starless, photometric="rgb")
            mask = add_brush(new_mask("银河测试", "galaxy", (w,h)), [(.3,.4),(.6,.5)], .08)
            (root / "settings.json").write_text(json.dumps({"scope":"full", "masks":[mask]}), encoding="utf-8")
            result = main([str(root / "source.tif"), "--starless", str(root / "starless.tif"),
                           "--settings", str(root / "settings.json"), "--output", str(root / "out")])
            self.assertEqual(result, 0)
            exported = list((root / "out").glob("*/result.tif"))
            self.assertEqual(len(exported), 1)
            self.assertEqual(tifffile.imread(exported[0]).shape, source.shape)
            record = exported[0].parent / "winter_milky_way.json"
            saved = json.loads(record.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["settings"]["masks"]), 1)
            nested = root / "nested.json"
            nested.write_text(json.dumps(saved), encoding="utf-8")
            self.assertEqual(main([str(root / "source.tif"), "--starless", str(root / "starless.tif"),
                                   "--settings", str(nested), "--output", str(root / "nested-out"),
                                   "--set", "galaxy=64", "--set", "width=28"]), 0)
            nested_result = next((root / "nested-out").glob("*/winter_milky_way.json"))
            nested_settings = json.loads(nested_result.read_text(encoding="utf-8"))["settings"]
            self.assertEqual(len(nested_settings["masks"]), 1)
            self.assertEqual(nested_settings["galaxy"], 64)
            self.assertAlmostEqual(nested_settings["width"], .28)
            self.assertEqual(main([str(root / "source.tif"), "--starless", str(root / "starless.tif"),
                                   "--settings", str(nested), "--output", str(root / "bad-set-out"),
                                   "--set", "width=2"]), 1)
            tifffile.imwrite(root / "other.tif", source, photometric="rgb")
            self.assertEqual(main([str(root / "other.tif"), "--starless", str(root / "starless.tif"),
                                   "--settings", str(nested), "--output", str(root / "wrong-out")]), 1)
            self.assertFalse((root / "wrong-out").exists())
            bad = dict(saved)
            bad["settings"] = dict(saved["settings"], masks=[add_brush(new_mask("尺寸错", "galaxy", (w+1,h)), [(.3,.4)], .08)])
            bad.pop("source_identity")
            (root / "bad.json").write_text(json.dumps(bad), encoding="utf-8")
            self.assertEqual(main([str(root / "source.tif"), "--starless", str(root / "starless.tif"),
                                   "--settings", str(root / "bad.json"), "--output", str(root / "bad-out")]), 1)
            ps_result = main([str(root / "source.tif"), "--starless", str(root / "starless.tif"),
                              "--settings", str(root / "settings.json"), "--output", str(root / "ps-out"),
                              "--photoshop"])
            self.assertEqual(ps_result, 0)
            self.assertEqual(len(list((root / "ps-out").glob("*/*.psd"))), 1)
            selections = list((root / "ps-out").glob("*/*银河测试*.tif"))
            self.assertEqual(len(selections), 2)
            self.assertTrue(any("原始范围" in path.name for path in selections))
            self.assertTrue(any("有效蒙版" in path.name for path in selections))


if __name__ == "__main__":
    unittest.main()
