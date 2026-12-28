from __future__ import annotations

from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from background_tasks import CancellationToken, TaskCancelledError
from meteor_cli import main
from meteor_cli_star import COMMANDS, reduce_local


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
            payload = {"original_path": str(original), "starless_path": str(starless),
                       "output_dir": str(root / "outputs"), "amount": .6}
            stdout = StringIO()
            with redirect_stdout(stdout):
                code = main(["run", "laboratory.star_reduction", "--json", json.dumps(payload)])
            response = json.loads(stdout.getvalue())
            self.assertEqual(code, 0, response)
            self.assertTrue(response["ok"])
            result = response["result"]
            self.assertEqual(result["bit_depth"], 16)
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

    def test_exact_export_does_not_overwrite_existing_result(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.tif"
            starless = root / "base.tif"
            tifffile.imwrite(source, np.full((8, 8, 3), 40000, np.uint16), photometric="rgb")
            tifffile.imwrite(starless, np.full((8, 8, 3), 6000, np.uint16), photometric="rgb")
            payload = {"original_path": str(source), "starless_path": str(starless),
                       "output_dir": str(root / "output"), "amount": 0}
            first = reduce_local(payload, exact_directory=True)
            output = Path(first["image_path"])
            before = [path.read_bytes() for path in (source, starless, output)]
            with self.assertRaisesRegex(ValueError, "不能覆盖已有文件"):
                reduce_local({**payload, "amount": 1}, exact_directory=True)
            self.assertEqual([path.read_bytes() for path in (source, starless, output)], before)
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_cancellation_during_strip_export_removes_partial_tiff(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            original, starless = root / "source.tif", root / "base.tif"
            base = np.full((300, 16, 3), 9000, np.uint16)
            stars = base.copy()
            stars[3, 4] = 50000
            tifffile.imwrite(original, stars, photometric="rgb")
            tifffile.imwrite(starless, base, photometric="rgb")
            token = CancellationToken("test-star-export", 1)
            progress = []

            def stop_after_strip(percent, _message):
                progress.append(percent)
                token.cancel()

            with self.assertRaises(TaskCancelledError):
                reduce_local({
                    "original_path": str(original), "starless_path": str(starless),
                    "output_dir": str(root / "results")},
                    token=token, progress=stop_after_strip)
            self.assertEqual(len(progress), 1)
            self.assertGreater(progress[0], 0)
            self.assertLess(progress[0], 100)
            self.assertFalse(list((root / "results").rglob("*.tif*")))
            np.testing.assert_array_equal(tifffile.imread(original), stars)
            np.testing.assert_array_equal(tifffile.imread(starless), base)


if __name__ == "__main__":
    unittest.main()
