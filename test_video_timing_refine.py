"""Focused R39 local timing, fixed-light protection and group persistence."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_candidate_scoring import candidate_meteor_ranges, rebuild_intervals
from video_intervals import group_visible_candidates, partition_intervals
from video_timing_refine import refine_project_video_timing


class _Capture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.released = False

    def isOpened(self):
        return True

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        self.index = int(value)
        return True

    def read(self):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


def _project(path, fixed=False):
    frames = [np.zeros((180, 320, 3), np.uint8) for _ in range(50)]
    for index in range(10, 20):
        y = 50 if fixed else 30 + 5 * ((index - 10) // 2)
        cv2.line(frames[index], (170, y), (170, y + 8), (120, 120, 120), 3)
    for frame in frames:
        cv2.circle(frame, (165, 115), 2, (90, 90, 90), -1)
    item = {"frame": 13, "last_frame": 14, "accepted": True,
            "decision": "auto", "category": "meteor", "score": 80,
            "lines": [[170 / 320, 20 / 180, 170 / 320, 100 / 180]]}
    info = {"width": 320, "height": 180, "fps": 25.0,
            "frames": 50, "duration": 2.0, "bitrate": 1000}
    intervals = [vars(value) for value in partition_intervals([(13, 15)], 50, 25)]
    return {"video_path": str(path), "info": info, "candidates": [item],
            "intervals": intervals, "manual_ranges": []}, frames


class TimingRefineTests(unittest.TestCase):
    def test_moving_weak_head_tail_extend_real_meteor(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _project(source)
            backend = _Capture(frames)
            with patch("video_timing_refine.cv2.VideoCapture", return_value=backend):
                refined, report = refine_project_video_timing(project, source)
            self.assertEqual((refined["candidates"][0]["frame"],
                              refined["candidates"][0]["last_frame"]), (10, 19))
            self.assertEqual((refined["intervals"][1]["start"],
                              refined["intervals"][1]["end"]), (10, 20))
            self.assertEqual(project["candidates"][0]["frame"], 13)
            self.assertEqual(report["updated_count"], 1)
            self.assertTrue(backend.released)

    def test_stationary_blink_does_not_extend(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _project(source, fixed=True)
            with patch("video_timing_refine.cv2.VideoCapture", return_value=_Capture(frames)):
                refined, report = refine_project_video_timing(project, source)
            self.assertEqual((refined["candidates"][0]["frame"],
                              refined["candidates"][0]["last_frame"]), (13, 14))
            self.assertEqual(report["updated_count"], 0)

    def test_confirmed_group_bridges_only_while_all_members_accepted(self):
        items = [
            {"frame": 10, "last_frame": 12, "accepted": True,
             "decision": "auto", "trajectory_group_id": "r39:0"},
            {"frame": 17, "last_frame": 19, "accepted": True,
             "decision": "auto", "trajectory_group_id": "r39:0"},
            {"frame": 18, "last_frame": 20, "accepted": True,
             "decision": "auto"},
        ]
        info = {"frames": 40, "fps": 25}
        ranges = candidate_meteor_ranges(items, [], info)
        self.assertIn((13, 17), ranges)
        cards = group_visible_candidates(items, [0, 1, 2], 25, False, 0)
        self.assertEqual([row["members"] for row in cards], [(0, 1), (2,)])
        edited = copy.deepcopy(items)
        edited[1]["accepted"] = False
        edited[1]["decision"] = "exclude"
        self.assertNotIn((13, 17), candidate_meteor_ranges(edited, [], info))
        old = [vars(value) for value in partition_intervals(ranges, 40, 25)]
        rebuilt = rebuild_intervals(old, [], edited, info)
        self.assertEqual([(row["start"], row["end"]) for row in rebuilt if row["kind"] == "meteor"],
                         [(10, 13), (18, 21)])


if __name__ == "__main__":
    unittest.main()
