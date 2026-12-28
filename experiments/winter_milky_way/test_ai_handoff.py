import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.winter_milky_way.ai_handoff import create_task, check_task, restore_mask


class HandoffTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.image = np.full((600, 900, 3), 9000, np.uint16)
        self.mask = np.zeros((600, 900), np.uint8)
        self.mask[400:] = 255

    def task(self):
        return create_task(self.root, "refine_ground_mask", self.image, self.mask, 7, "source-rev-7", max_side=512)

    def receipt(self, task, **updates):
        data = json.loads(task.request_path.read_text(encoding="utf-8"))
        result = {k: data[k] for k in ("version", "task_type", "task_id", "revision", "fingerprint", "result_file")}
        result["status"] = "complete"
        result.update(updates)
        task.status_path.write_text(json.dumps(result), encoding="utf-8")

    def test_complete_reboot_and_stale(self):
        task = self.task()
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "pending")
        self.assertEqual(check_task(task.folder, 8, "source-rev-7").status, "stale")
        self.assertEqual(check_task(task.folder, 7, "other-image").status, "stale")
        work = np.full(task.work_shape, 160, np.uint8)
        Image.fromarray(work).save(task.folder / "result-mask.png")
        self.receipt(task)
        resumed = check_task(Path(str(task.folder)), 7, "source-rev-7")
        self.assertEqual(resumed.status, "complete")
        restored = restore_mask(resumed, self.mask)
        self.assertEqual(restored.shape, self.mask.shape)
        self.assertEqual(int(restored[100, 100]), 160)
        request = task.request_path.read_text(encoding="utf-8")
        self.assertNotIn(str(self.root), request)

    def test_unchanged_result_is_exact_even_with_fine_original_branches(self):
        task = self.task()
        fine = self.mask.copy()
        fine[100:500:7, 230] = 255
        with Image.open(task.folder / "input-mask.png") as image:
            unchanged = np.asarray(image).copy()
        Image.fromarray(unchanged).save(task.folder / "result-mask.png")
        self.receipt(task)
        result = check_task(task.folder, 7, "source-rev-7")
        self.assertTrue(np.array_equal(restore_mask(result, fine), fine))
        changed = unchanged.copy()
        changed[80:90, 70:80] = 255
        Image.fromarray(changed).save(task.folder / "result-mask.png")
        result = check_task(task.folder, 7, "source-rev-7")
        restored = restore_mask(result, fine)
        self.assertTrue(np.array_equal(restored[100:500:7, 230], fine[100:500:7, 230]))
        self.assertGreater(int(np.count_nonzero(restored != fine)), 0)

    def test_bad_receipts_and_bad_images_never_complete(self):
        task = self.task()
        Image.fromarray(np.zeros(task.work_shape, np.uint8)).save(task.folder / "result-mask.png")
        self.receipt(task, task_id="wrong")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")
        self.receipt(task, result_file="../escape.png")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")
        self.receipt(task)
        Image.fromarray(np.zeros((10, 10), np.uint8)).save(task.folder / "result-mask.png")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")
        Image.fromarray(np.zeros((*task.work_shape, 3), np.uint8)).save(task.folder / "result-mask.png")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")
        task.status_path.write_text("{", encoding="utf-8")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")

    def test_failed_receipt_and_changed_input(self):
        task = self.task()
        self.receipt(task, status="failed", message="无法区分树枝")
        result = check_task(task.folder, 7, "source-rev-7")
        self.assertEqual(result.status, "failed")
        self.assertIn("树枝", result.message)
        (task.folder / "input-mask.png").write_bytes(b"broken")
        self.assertEqual(check_task(task.folder, 7, "source-rev-7").status, "failed")

    def test_full_size_local_task(self):
        task = create_task(self.root, "refine_ground_mask", self.image, self.mask,
                           9, "full-size", max_side=None)
        self.assertEqual(task.work_shape, self.mask.shape)
        self.assertEqual(check_task(task.folder, 9, "full-size").status, "pending")


if __name__ == "__main__":
    unittest.main()
