"""Memory pressure and scratch-file checks for the shared compositor."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from meteor_composer_core import copy_exact_work_frame, preview_memory_budgets


class ExactPreviewMemoryTests(unittest.TestCase):
    def test_work_frame_maps_on_low_memory_and_does_not_modify_base(self):
        base = np.arange(20 * 30 * 3, dtype=np.uint16).reshape(20, 30, 3)
        original = base.copy()
        with tempfile.TemporaryDirectory() as folder, \
             patch("meteor_composer_core.available_preview_memory", return_value=1):
            mapped_frames = []
            mapped = copy_exact_work_frame(base, Path(folder), mapped_frames)
            try:
                self.assertIsInstance(mapped, np.memmap)
                self.assertIs(mapped_frames[0], mapped)
                self.assertEqual(Path(mapped.filename).parent, Path(folder))
                np.testing.assert_array_equal(mapped, original)
                mapped[0, :5] = 9000
                np.testing.assert_array_equal(base, original)
            finally:
                mapped._mmap.close()
        self.assertFalse(Path(folder).exists())

    def test_mapped_canvas_disk_error_is_actionable(self):
        base = np.zeros((20, 30, 3), np.uint16)
        with tempfile.TemporaryDirectory() as folder, \
             patch("meteor_composer_core.available_preview_memory", return_value=1), \
             patch("meteor_composer_core.np.memmap", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "临时工作文件"):
                copy_exact_work_frame(base, Path(folder))

    def test_budget_is_bounded_on_small_and_large_commit_limits(self):
        for available, expected in (
                (512 << 20, (96 << 20, 96 << 20, 32 << 20)),
                (128 << 30, (1536 << 20, 1024 << 20, 256 << 20))):
            with self.subTest(available=available), patch(
                    "meteor_composer_core.available_preview_memory", return_value=available):
                self.assertEqual(preview_memory_budgets(), expected)
