from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from meteor_cli_video import COMMANDS


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    result = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        result.append(frame)
    capture.release()
    return result


class VideoCliTests(unittest.TestCase):
    def test_schemas_and_business_errors(self) -> None:
        for name, command in COMMANDS.items():
            self.assertTrue(name.startswith("video."))
            self.assertIsInstance(command["summary"], str)
            self.assertEqual(command["schema"]["type"], "object")
            self.assertFalse(command["schema"]["additionalProperties"])
        with self.assertRaises(ValueError):
            COMMANDS["video.probe"]["run"]({"video_path": "nonexistent.avi"})

    def test_headless_video_chain_and_isolated_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "source"
            input_dir.mkdir()
            source = input_dir / "meteor.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12.0, (64, 48))
            for index in range(20):
                frame = np.full((48, 64, 3), 16 + index, dtype=np.uint8)
                if index == 3:
                    frame[8:12, 8:12] = 180
                if index == 14:
                    frame[30:34, 42:46] = 200
                if index == 8:
                    frame[19:23, 49:53] = 210
                writer.write(frame)
            writer.release()
            before = _sha(source)
            output_parent = root / "results"
            probe = COMMANDS["video.probe"]["run"]({"video_path": str(source)})
            self.assertEqual(probe["info"]["frames"], 20)
            analysis = COMMANDS["video.analyze"]["run"]({"video_path": str(source)})
            json.dumps(analysis, ensure_ascii=False)
            self.assertEqual(analysis["info"]["frames"], 20)
            events = [
                {"frame": 3, "score": 100, "strokes": [{"points": [[.15, .2]], "width": 8, "feather": 0}], "accepted": True},
                {"frame": 14, "score": 100, "strokes": [{"points": [[.69, .66]], "width": 8, "feather": 0}], "accepted": True},
                {"frame": 8, "score": 70, "strokes": [{"points": [[.79, .43]], "width": 8, "feather": 0}], "accepted": False},
            ]
            rendered = COMMANDS["video.render"]["run"]({
                "video_path": str(source), "output_dir": str(output_parent),
                "events": events, "playback_mode": "流星同屏播放", "base_event_frame": 3,
            })
            moving = _frames(Path(rendered["video_path"]))
            self.assertEqual(rendered["meteor_count"], 2)
            self.assertEqual(rendered["base_event_frame"], 3)
            self.assertFalse(rendered["retain_finished"])
            self.assertGreater(int(moving[3][9, 9, 0]), 75)
            self.assertGreater(int(moving[3][31, 43, 0]), 75)
            self.assertLess(int(moving[-1][31, 43, 0]), 80)
            self.assertLess(int(moving[5][22, 50, 0]), 80)
            self.assertGreater(int(moving[8][22, 25, 0]), int(moving[0][22, 25, 0]) + 3)
            self.assertEqual(Path(rendered["video_path"]).parent, Path(rendered["output_dir"]))

            clips = COMMANDS["video.clip"]["run"]({
                "video_path": str(source), "output_dir": str(output_parent),
                "ranges": [[3, 5], [14, 16]], "before_seconds": 0,
                "after_seconds": 0, "merge_nearby": False,
            })
            self.assertEqual(clips["clip_count"], 2)
            self.assertTrue(all(Path(path).is_file() for path in clips["video_paths"]))
            retimed = COMMANDS["video.intervals"]["run"]({
                "video_path": str(source), "output_dir": str(output_parent),
                "transition_seconds": 0,
                "intervals": [{"start": 0, "end": 4, "kind": "nonmeteor", "peak": 1},
                              {"start": 4, "end": 8, "kind": "meteor", "peak": .25},
                              {"start": 8, "end": 20, "kind": "nonmeteor", "peak": 1}],
            })
            self.assertEqual(retimed["info"]["frames"], retimed["expected_frames"])
            scanned = COMMANDS["video.interval_scan"]["run"]({
                "video_path": str(source), "output_dir": str(output_parent),
                "decode_mode": "cpu"})
            saved_scan = json.loads(Path(scanned["project_path"]).read_text(encoding="utf-8"))
            self.assertEqual(saved_scan["buffer_seconds"], .3)
            plan = COMMANDS["video.interval_plan"]["run"]({
                "project_path": scanned["project_path"]})
            self.assertEqual(plan["source_frames"], 20)
            self.assertGreater(plan["retimed_frames"], 0)
            reviewed = COMMANDS["video.interval_review"]["run"]({
                "project_path": scanned["project_path"], "output_dir": str(output_parent),
                "action": "rescore", "sensitivity": 60})
            self.assertTrue(Path(reviewed["project_path"]).is_file())
            if scanned["candidate_count"]:
                decided = COMMANDS["video.interval_review"]["run"]({
                    "project_path": scanned["project_path"],
                    "output_dir": str(output_parent), "action": "decide",
                    "decisions": [{"index": 0, "decision": "reject"}]})
                selected = json.loads(Path(decided["project_path"]).read_text(encoding="utf-8"))
                self.assertEqual(selected["candidates"][0]["decision"], "exclude")
                self.assertFalse(selected["candidates"][0]["accepted"])
                decided_plan = COMMANDS["video.interval_plan"]["run"]({
                    "project_path": decided["project_path"]})
                self.assertNotIn([selected["candidates"][0]["frame"],
                                  selected["candidates"][0]["last_frame"] + 1],
                                 decided_plan["source_ranges"])
            picture = COMMANDS["video.frame"]["run"]({
                "video_path": str(source), "output_dir": str(output_parent), "frame": 3})
            self.assertEqual(cv2.imread(picture["image_path"]).shape, (48, 64, 3))
            self.assertEqual(len({rendered["output_dir"], clips["output_dir"], retimed["output_dir"]}), 3)
            self.assertEqual(_sha(source), before)
            with self.assertRaises(ValueError):
                COMMANDS["video.clip"]["run"]({"video_path": str(source),
                    "output_dir": str(input_dir), "ranges": [[3, 5]]})


if __name__ == "__main__":
    unittest.main()
