import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.winter_milky_way.region_masks import (
    new_mask, add_brush, add_polygon, rasterize, full_raster, full_raster_float, set_raster, transform_mask)
from experiments.winter_milky_way import region_masks
from experiments.winter_milky_way.region_handoff import (
    create_region_task, check_region_task, apply_region_result)


class RegionMaskTests(unittest.TestCase):
    def test_four_native_masks_remain_cached_across_tiles(self):
        masks = [add_brush(new_mask(str(i), "galaxy", (320, 240)), [(.2 + i*.1, .5)], .03)
                 for i in range(4)]
        with region_masks._CACHE_LOCK:
            region_masks._CACHE.clear()
            region_masks._CACHE_BYTES = 0
        original = region_masks._render
        calls = []
        def counted(mask):
            calls.append(mask["id"])
            return original(mask)
        with patch.object(region_masks, "_CACHE_LIMIT", 4*320*240*2+16), patch.object(region_masks, "_render", side_effect=counted):
            for _ in range(3):
                for mask in masks:
                    rasterize(mask, (32, 32), origin=(40, 40))
            self.assertEqual(len(calls), 4)
            self.assertEqual(region_masks._CACHE_BYTES, 4*320*240*2)
            self.assertTrue(all(value.dtype == np.uint16 for value in region_masks._CACHE.values()))
        with region_masks._CACHE_LOCK:
            region_masks._CACHE.clear()
            region_masks._CACHE_BYTES = 0

    def test_high_precision_geometry_and_soft_edits(self):
        base = np.zeros((24, 32), np.float32)
        base[6:18, 6:18] = .12345
        first = set_raster(new_mask("A", "galaxy", (32, 24)), base)
        self.assertEqual(first["geometry"]["raster_depth"], 16)
        self.assertAlmostEqual(float(full_raster_float(first, effective=False)[10, 10]), .12345, places=4)
        second_data = np.zeros_like(base)
        second_data[10:22, 10:22] = 1
        second = set_raster(new_mask("B", "galaxy", (32, 24)), second_data)
        intersected = transform_mask(first, "intersect", other=second)
        self.assertGreater(full_raster_float(intersected, effective=False)[12, 12], .12)
        self.assertEqual(full_raster_float(intersected, effective=False)[7, 7], 0)
        subtracted = transform_mask(first, "subtract", other=second)
        self.assertEqual(full_raster_float(subtracted, effective=False)[12, 12], 0)
        self.assertGreater(full_raster_float(subtracted, effective=False)[7, 7], .12)
        self.assertGreater(full_raster_float(transform_mask(first, "expand", amount=2), effective=False)[5, 10], 0)
        self.assertEqual(full_raster_float(transform_mask(first, "contract", amount=2), effective=False)[6, 10], 0)
        self.assertGreater(full_raster_float(transform_mask(first, "feather", amount=2), effective=False)[5, 10], 0)
        self.assertGreater(full_raster_float(transform_mask(first, "invert"), effective=False)[0, 0], .99)
        self.assertGreater(full_raster_float(transform_mask(first, "midtone", amount=25), effective=False)[10, 10], .2)
        np.testing.assert_array_equal(full_raster(first), full_raster(json.loads(json.dumps(first))))

    def test_brush_erase_serialization_and_tiles(self):
        mask = new_mask("目标", "galaxy", (120, 80))
        mask = add_brush(mask, [(0.2, 0.3), (0.7, 0.3)], .09)
        first = full_raster(mask)
        self.assertGreater(first[24, 50], 0)
        mask = add_brush(mask, [(0.5, 0.3)], .03, "erase")
        mask = add_polygon(mask, [(0.1, .6), (.3, .6), (.2, .9)])
        restored = json.loads(json.dumps(mask))
        whole = rasterize(restored, (80, 120))
        tile = rasterize(restored, (20, 30), origin=(40, 15))
        np.testing.assert_allclose(tile, whole[15:35, 40:70], atol=1/255)
        self.assertLess(whole[24, 60], first[24, 60]/255)
        self.assertGreater(whole[60, 24], 0)
        baked = set_raster(mask, full_raster(mask))
        np.testing.assert_array_equal(full_raster(baked), full_raster(mask))

    def test_region_handoff_rejects_wrong_identity_and_stale_edits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.zeros((64, 96, 3), np.uint16)
            mask = add_brush(new_mask("银河 A", "galaxy", (96, 64)), [(0.4, .5)], .1)
            task = create_region_task(root, image, mask, 2, "image-a", "Orion", max_side=None)
            self.assertEqual(check_region_task(task.folder, 2, "image-a", mask).status, "pending")
            request = json.loads(task.request_path.read_text(encoding="utf-8"))
            changed = np.full((64, 96), 100, np.uint8)
            Image.fromarray(changed).save(task.folder / "result-mask.png")
            receipt = {key: request[key] for key in ("version", "task_type", "task_id", "revision", "fingerprint", "result_file", "context")}
            receipt["status"] = "complete"
            task.status_path.write_text(json.dumps(receipt), encoding="utf-8")
            result = check_region_task(task.folder, 2, "image-a", mask)
            self.assertEqual(result.status, "complete")
            self.assertEqual(full_raster(apply_region_result(mask, result)).shape, (64, 96))
            with Image.open(task.folder / "input-mask.png") as source_mask:
                unchanged = np.asarray(source_mask).copy()
            Image.fromarray(unchanged).save(task.folder / "result-mask.png")
            unchanged_result = check_region_task(task.folder, 2, "image-a", mask)
            self.assertTrue(np.array_equal(full_raster(apply_region_result(mask, unchanged_result)),
                                           full_raster(mask)))
            edited = add_brush(mask, [(.8, .8)], .04)
            self.assertEqual(check_region_task(task.folder, 2, "image-a", edited).status, "stale")
            with self.assertRaises(ValueError):
                apply_region_result(edited, result)
            other = new_mask("其他", "emission", (96, 64))
            self.assertEqual(check_region_task(task.folder, 2, "image-a", other).status, "stale")
            self.assertEqual(check_region_task(task.folder, 2, "image-b", mask).status, "stale")
            receipt["context"]["layer"] = "emission"
            task.status_path.write_text(json.dumps(receipt), encoding="utf-8")
            self.assertEqual(check_region_task(task.folder, 2, "image-a", mask).status, "failed")


if __name__ == "__main__":
    unittest.main()
