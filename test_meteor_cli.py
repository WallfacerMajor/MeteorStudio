"""Headless JSON protocol and color/laboratory service integration."""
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
from meteor_cli_color import COMMANDS as COLOR
from meteor_cli_common import new_output_dir, output_parent


ARTIFACTS = Path(__file__).parent / "review-artifacts" / "rework-cli"


class CliTests(unittest.TestCase):
    def call(self, args):
        stream = io.StringIO()
        with patch.object(meteor_cli, "_commands", return_value=COLOR), contextlib.redirect_stdout(stream):
            status = meteor_cli.main(args)
        rows = stream.getvalue().splitlines()
        self.assertEqual(len(rows), 1)
        return status, json.loads(rows[0])

    def test_list_describe_and_strict_schema(self):
        status, listed = self.call(["list"])
        self.assertEqual(status, 0)
        self.assertIn("color.white_balance", [item["name"] for item in listed["result"]["commands"]])
        status, described = self.call(["describe", "laboratory.mean"])
        self.assertEqual(status, 0)
        self.assertEqual(described["result"]["schema"]["required"], ["sources", "output_dir"])
        for payload in ({"source": "a", "output_dir": "b", "oops": 1},
                        {"source": "a", "output_dir": "b", "settings": {"warmth": True}},
                        {"source": "a", "output_dir": "b", "settings": {"equipment": {"unknown": "x"}}}):
            status, response = self.call(["run", "color.white_balance", "--json", json.dumps(payload)])
            self.assertEqual(status, 2)
            self.assertEqual(response["error"]["code"], "validation_error")
        status, response = self.call(["run", "color.white_balance", "--json", '{"x":1,"x":2}'])
        self.assertEqual((status, response["error"]["code"]), (2, "invalid_json"))

    def test_unicode_paths_bom_and_shared_services(self):
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory:
            root = Path(directory)
            source_dir = root / "原片 空格"
            source_dir.mkdir()
            first = source_dir / "星空 一.tif"
            second = source_dir / "星空 二.tif"
            pixels = np.full((24, 32, 3), 12000, np.uint16)
            tifffile.imwrite(first, pixels, photometric="rgb")
            tifffile.imwrite(second, pixels + 300, photometric="rgb")
            output = source_dir / "结果 空格"
            self.assertEqual(output_parent(str(output), [first]), output.resolve())
            with self.assertRaises(ValueError):
                output_parent(str(source_dir), [first])
            unique = new_output_dir(str(output), [first], "测试")
            self.assertTrue(unique.is_dir())
            payload = {"sources": [str(first), str(second)], "output_dir": str(output)}
            input_file = root / "输入 参数.json"
            input_file.write_text("\ufeff" + json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            status, response = self.call(["run", "laboratory.mean", "--input", str(input_file)])
            self.assertEqual(status, 0, response)
            result = Path(response["result"]["result_path"])
            np.testing.assert_array_equal(tifffile.imread(result), pixels + 150)
            self.assertTrue(result.parent.parent == output.resolve())
            status, response = self.call(["run", "color.white_balance", "--json", json.dumps({
                "source": str(first), "output_dir": str(output), "settings": {}}, ensure_ascii=False)])
            self.assertEqual(status, 0, response)
            np.testing.assert_array_equal(tifffile.imread(response["result"]["result_path"]), pixels)
            status, response = self.call(["run", "color.white_balance_batch", "--json", json.dumps({
                "sources": [str(first), str(second)], "output_dir": str(output)}, ensure_ascii=False)])
            self.assertEqual(status, 0, response)
            self.assertEqual(response["result"]["status"], "complete")
            self.assertEqual(len(response["result"]["items"]), 2)
            for command in ("laboratory.trails", "laboratory.quality"):
                status, response = self.call(["run", command, "--json", json.dumps(payload, ensure_ascii=False)])
                self.assertEqual(status, 0, response)
                self.assertTrue(Path(response["result"]["result_path"]).is_file())
            pollution = {"source": str(first), "output_dir": str(output),
                         "settings": {"direction": "bottom", "start": .2,
                                      "falloff": 1.0, "strength": 1.0}}
            with patch("light_pollution.estimate", return_value={"amplitude": [0, 0, 0], "samples": 24}):
                status, response = self.call(["run", "color.light_pollution", "--json",
                                              json.dumps(pollution, ensure_ascii=False)])
            self.assertEqual(status, 0, response)
            np.testing.assert_array_equal(tifffile.imread(response["result"]["result_path"]), pixels)


if __name__ == "__main__":
    unittest.main()
