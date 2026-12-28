"""Incremental panorama projects retain reviewed tracks while aligning only new RAWs."""
import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from panorama_composite import cli_append, cli_create, load_project, save_project
from meteor_cli_alignment import panorama_align_project


class PanoramaIncrementalTests(unittest.TestCase):
    def test_append_preserves_reviewed_track_and_aligns_only_new_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = root / "inputs"
            inputs.mkdir()
            base = inputs / "base.tif"
            tifffile.imwrite(base, np.zeros((24, 32, 4), np.uint16),
                             photometric="rgb", extrasamples=["unassalpha"])
            first, second = inputs / "first.ARW", inputs / "second.ARW"
            first.touch(); second.touch()
            selection = inputs / "selected.csv"
            with selection.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=["id", "夜晚", "组别", "判断",
                    "原片路径", "x1", "y1", "x2", "y2", "RAW宽", "RAW高"])
                writer.writeheader()
                for ident, raw in (("one", first), ("two", second)):
                    writer.writerow({"id": ident, "夜晚": "12.14", "组别": "sample",
                        "判断": "meteor", "原片路径": str(raw), "x1": 1, "y1": 2,
                        "x2": 4, "y2": 5, "RAW宽": 32, "RAW高": 24})
            created = cli_create({"selection_csv": str(selection), "night": "12.14",
                "base": str(base), "output_dir": str(root / "created"), "ids": ["one"]})
            prior = load_project(created["project_path"])
            prior["tracks"][0].update(status="verified", geometry_status="verified",
                enabled=True, mask_width_px=27, external_source_path="adjusted.tif")
            saved = save_project(prior, root / "reviewed.json")
            appended = cli_append({"project_path": str(saved), "selection_csv": str(selection),
                "output_dir": str(root / "appended"), "ids": ["two"]})
            current = load_project(appended["project_path"])
            self.assertEqual(current["tracks"][0], prior["tracks"][0])
            self.assertEqual(current["tracks"][1]["status"], "awaiting_alignment")
            with self.assertRaisesRegex(ValueError, "已包含"):
                cli_append({"project_path": appended["project_path"],
                    "selection_csv": str(selection), "output_dir": str(root / "again"),
                    "ids": ["one"]})
            with patch("panorama_alignment.solve_panorama_alignment_batch",
                       return_value={"manifest_path": "manifest.json", "failed_frames": 0}) as solve:
                panorama_align_project({"project_path": appended["project_path"],
                    "reference_pts": "reference.pts", "output_dir": str(root / "align"),
                    "new_only": True,
                    "reference_source_solutions": {str(second): "first_solution.json"}})
            sources = solve.call_args.args[2]
            self.assertEqual([item["source_raw"] for item in sources], [str(second)])
            self.assertEqual(sources[0]["tracks"][0]["id"], "two")
            self.assertEqual(sources[0]["reference_source_solution"], "first_solution.json")


if __name__ == "__main__":
    unittest.main()
