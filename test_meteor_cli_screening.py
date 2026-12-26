from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from meteor_cli_screening import COMMANDS as SCREENING
from meteor_cli_photos import COMMANDS as PHOTOS


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class ScreeningCliTests(unittest.TestCase):
    def test_partial_analysis_stops_workflow_unless_explicitly_allowed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source"
            source.mkdir()
            for index in range(4):
                cv2.imwrite(str(source / f"night_{index}.png"),
                            np.full((64, 80, 3), 15, np.uint8))
            damaged = source / "night_2.png"
            damaged.write_bytes(b"invalid image")
            before = digest(damaged)
            analyze = SCREENING["photo.analyze"]["run"]
            payload = {"source_dir": str(source), "output_dir": str(root / "output"),
                       "analysis_mode": "快速预筛"}
            with self.assertRaisesRegex(ValueError, "分析有"):
                analyze(payload)
            partial = analyze({**payload, "allow_partial": True})
            self.assertEqual(partial["status"], "partial")
            self.assertTrue(partial["decode_errors"])
            self.assertEqual(digest(damaged), before)

    def test_standard_scan_resume_review_and_copy_readonly(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "sources", root / "outputs"
            source.mkdir()
            images = []
            for index in range(5):
                image = np.full((96, 144, 3), 13, np.uint8)
                for x, y in ((20, 20), (55, 30), (80, 62), (120, 24)):
                    cv2.circle(image, (x, y), 1, (120, 120, 120), -1)
                if index == 2:
                    cv2.line(image, (35, 62), (90, 48), (200, 210, 220), 2)
                path = source / f"night_{index:02d}.png"
                cv2.imwrite(str(path), image)
                images.append(path.resolve())
            before = {str(path): digest(path) for path in images}
            analyze = SCREENING["photo.analyze"]["run"]
            first = analyze({"source_dir": str(source), "output_dir": str(output),
                             "analysis_mode": "标准两阶段"})
            self.assertEqual(first["photos"], 5)
            self.assertEqual(first["status"], "complete")
            data = json.loads(Path(first["result_path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["format"], "meteor-screening-results-v1")
            timings = data["stats"]["timings"]
            self.assertGreaterEqual(timings["elapsed_seconds"], 0)
            self.assertGreaterEqual(timings["first_pass_wall_seconds"], 0)
            self.assertGreaterEqual(timings["checkpoint_write_count"], 1)
            checkpoint_before = digest(first["checkpoint_path"])
            resumed = analyze({"source_dir": str(source), "output_dir": str(output),
                               "analysis_mode": "标准两阶段",
                               "checkpoint_path": first["checkpoint_path"]})
            self.assertEqual(resumed["photos"], 5)
            self.assertEqual(resumed["stats"]["timings"]["first_pass_wall_seconds"], 0)
            self.assertNotEqual(resumed["output_dir"], first["output_dir"])
            self.assertEqual(digest(first["checkpoint_path"]), checkpoint_before)
            wrong = root / "unrelated.json"
            wrong.write_text('{"hello":"world"}', encoding="utf-8")
            wrong_before = digest(wrong)
            with self.assertRaises(ValueError):
                analyze({"source_dir": str(source), "output_dir": str(output),
                         "checkpoint_path": str(wrong)})
            self.assertEqual(digest(wrong), wrong_before)
            chosen = str(images[2])
            decisions = {str(path): ("accept" if str(path) == chosen else "reject")
                         for path in images}
            selected = PHOTOS["photo.select"]["run"]({
                "result_path": first["result_path"], "output_dir": str(output),
                "decisions": {key.replace("\\", "/"): value for key, value in decisions.items()},
                "manual_tracks": {chosen: [{"start": [.24, .64], "end": [.63, .50]}]},
            })
            self.assertEqual(selected["selected"], 1)
            self.assertEqual(selected["confirmed_tracks"], 1)
            self.assertEqual(selected["source_paths"], [chosen])
            self.assertNotIn("copied_paths", selected)
            self.assertEqual(list(Path(selected["output_dir"]).iterdir()).__len__(), 3)
            review = json.loads(Path(selected["review_path"]).read_text(encoding="utf-8"))
            self.assertEqual(review["results"][2]["candidates"][-1]["label"], "meteor")
            feedback = json.loads(Path(selected["feedback_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(feedback), 1)
            self.assertEqual(feedback[0]["label"], 1)
            self.assertEqual(feedback[0]["source_path"], chosen)
            exported = PHOTOS["photo.export_selected"]["run"]({
                "review_path": selected["review_path"], "output_dir": str(output)})
            self.assertEqual(digest(exported["copied_paths"][0]), before[chosen])
            self.assertTrue(Path(exported["report_path"]).is_file())
            self.assertTrue(Path(exported["tracks_path"]).is_file())
            with self.assertRaisesRegex(ValueError, "重合"):
                PHOTOS["photo.select"]["run"]({
                    "result_path": first["result_path"], "output_dir": str(output),
                    "manual_tracks": {chosen: [{"start": [.1, .1], "end": [.101, .101]}]}})
            self.assertEqual({str(path): digest(path) for path in images}, before)


if __name__ == "__main__":
    unittest.main()
