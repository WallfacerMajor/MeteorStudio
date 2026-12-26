"""Shared calibration, analysis and preview atoms used by CLI and color UI."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

import meteor_cli
from meteor_cli_color import COMMANDS
from white_balance import (calibration_for_reference, load_calibration_preset,
                           reset_calibration, save_calibration_preset)


ARTIFACTS = Path(__file__).parent / "review-artifacts" / "rework-workflow-01"


class ColorAtomTests(unittest.TestCase):
    def run_command(self, name, payload):
        stream = io.StringIO()
        with patch.object(meteor_cli, "_commands", return_value=COMMANDS), contextlib.redirect_stdout(stream):
            status = meteor_cli.main(["run", name, "--json", json.dumps(payload, ensure_ascii=False)])
        return status, json.loads(stream.getvalue())

    def test_calibration_preset_and_sample_suggest(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            root = Path(directory)
            source = root / "灰卡 空格.tif"
            image = np.full((160, 160, 3), [24000, 18000, 12000], np.uint16)
            tifffile.imwrite(source, image, photometric="rgb")
            settings = {"warmth": 35, "tint": -8, "raw_baseline": "daylight"}
            preset = root / "设置 空格.json"
            save_calibration_preset(preset, settings, source)
            self.assertEqual(load_calibration_preset(preset)["warmth"], 35)
            self.assertEqual(reset_calibration(settings)["warmth"], 0)
            self.assertEqual(calibration_for_reference(settings, [1, 1, 1])["raw_baseline"], "daylight")
            status, response = self.run_command("color.white_balance.preset", {"preset_path": str(preset)})
            self.assertEqual(status, 0, response)
            status, response = self.run_command("color.white_balance.sample", {
                "source": str(source), "x": 80, "y": 80, "raw_baseline": "daylight"})
            self.assertEqual(status, 0, response)
            self.assertEqual(response["result"]["settings"]["raw_baseline"], "daylight")
            self.assertEqual(response["result"]["settings"]["warmth"], 0)
            status, response = self.run_command("color.white_balance.suggest", {"source": str(source)})
            self.assertEqual(status, 0, response)
            self.assertIn("points", response["result"])
            status, response = self.run_command("laboratory.metrics", {"source": str(source)})
            self.assertEqual(status, 0, response)
            self.assertEqual(response["result"]["metrics"]["width"], 160)

    def test_pollution_model_and_preview_use_same_service(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            root = Path(directory)
            source = root / "夜空.tif"
            tifffile.imwrite(source, np.full((128, 192, 3), 20000, np.uint16), photometric="rgb")
            settings = {"direction": "bottom", "start": .2, "falloff": 1.0, "strength": .6}
            model = {"amplitude": [0, 0, 0], "samples": 24}
            with patch("light_pollution.estimate", return_value=model) as estimate:
                status, analyzed = self.run_command("color.light_pollution.analyze", {
                    "source": str(source), "settings": settings})
                self.assertEqual(status, 0, analyzed)
                status, preview = self.run_command("color.light_pollution.preview", {
                    "source": str(source), "settings": settings,
                    "output_dir": str(root / "结果")})
            self.assertEqual(status, 0, preview)
            self.assertEqual(estimate.call_count, 2)
            self.assertEqual(analyzed["result"]["model"], preview["result"]["model"])
            self.assertTrue(Path(preview["result"]["result_path"]).is_file())
            self.assertEqual(preview["result"]["width"], 192)


if __name__ == "__main__":
    unittest.main()
