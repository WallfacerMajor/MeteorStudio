from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_cli_star import COMMANDS


class StarCliTests(unittest.TestCase):
    def test_local_pair_is_headless_16_bit_and_does_not_modify_sources(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "inputs"
            source_dir.mkdir()
            original = source_dir / "original.tif"
            starless = source_dir / "starless.tif"
            background = np.full((12, 16, 3), 7000, dtype=np.uint16)
            stars = background.copy()
            stars[4:7, 6:9] = [43000, 33000, 27000]
            tifffile.imwrite(original, stars, photometric="rgb")
            tifffile.imwrite(starless, background, photometric="rgb")
            before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in (original, starless)]
            command = COMMANDS["laboratory.star_reduction"]
            self.assertFalse(command["schema"]["additionalProperties"])
            result = command["run"]({"original_path": str(original),
                                      "starless_path": str(starless),
                                      "output_dir": str(root / "outputs"), "amount": .6})
            json.dumps(result, ensure_ascii=False)
            target = Path(result["image_path"])
            reduced = tifffile.imread(target)
            self.assertEqual(target.parent, Path(result["output_dir"]))
            self.assertEqual(reduced.dtype, np.uint16)
            self.assertEqual(reduced.shape, stars.shape)
            self.assertTrue(np.all(reduced[4:7, 6:9] < stars[4:7, 6:9]))
            self.assertTrue(np.all(reduced[4:7, 6:9] > background[4:7, 6:9]))
            strong = command["run"]({"original_path": str(original),
                                      "starless_path": str(starless),
                                      "output_dir": str(root / "outputs"),
                                      "amount": 1, "method": "strong"})
            np.testing.assert_array_equal(tifffile.imread(strong["image_path"]), background)
            self.assertEqual([hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in (original, starless)], before)
            with self.assertRaises(ValueError):
                command["run"]({"original_path": str(original),
                                "starless_path": str(starless),
                                "output_dir": str(source_dir), "amount": .6})

    def test_component_rejects_overwrite_with_nonzero_exit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.tif"
            tifffile.imwrite(source, np.zeros((4, 4, 3), np.uint16), photometric="rgb")
            job = root / "job.json"
            job.write_text(json.dumps({"original_path": str(source),
                                       "starless_path": str(source),
                                       "output_path": str(source), "amount": .5}), encoding="utf-8")
            before = source.read_bytes()
            app = Path(__file__).parent / "experiments" / "star_reduction_compare" / "app.py"
            child = subprocess.run([sys.executable, str(app), "--reduce-local-job", str(job)],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
            self.assertNotEqual(child.returncode, 0)
            self.assertEqual(source.read_bytes(), before)

    @unittest.skipUnless(os.environ.get("STAR_CLI_PACKAGED_EXE"), "packaged component path is optional")
    def test_packaged_component_headless_export(self) -> None:
        executable = Path(os.environ["STAR_CLI_PACKAGED_EXE"])
        self.assertTrue(executable.is_file())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_dir = root / "source"
            source_dir.mkdir()
            original = source_dir / "original.tif"
            starless = source_dir / "starless.tif"
            base = np.full((8, 8, 3), 9000, np.uint16)
            stars = base.copy()
            stars[3, 4] = 50000
            tifffile.imwrite(original, stars, photometric="rgb")
            tifffile.imwrite(starless, base, photometric="rgb")
            with patch("star_reduction_launcher.command", return_value=[str(executable), "--toolbox"]):
                result = COMMANDS["laboratory.star_reduction"]["run"]({
                    "original_path": str(original), "starless_path": str(starless),
                    "output_dir": str(root / "results"), "amount": .5})
            actual = tifffile.imread(result["image_path"])
            self.assertEqual(actual.dtype, np.uint16)
            self.assertLess(int(actual[3, 4, 0]), 50000)
            self.assertGreater(int(actual[3, 4, 0]), 9000)
            with patch("star_reduction_launcher.command", return_value=[str(executable), "--toolbox"]):
                strong = COMMANDS["laboratory.star_reduction"]["run"]({
                    "original_path": str(original), "starless_path": str(starless),
                    "output_dir": str(root / "results"), "amount": 1,
                    "method": "strong"})
            np.testing.assert_array_equal(tifffile.imread(strong["image_path"]), base)


if __name__ == "__main__":
    unittest.main()
