"""Targeted R35 conservative ground review and reversible selection tests."""
from __future__ import annotations

import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from video_candidate_scoring import rescore_candidate
from video_ground_review import (apply_auto_ground_rejection, is_ground_review_risk,
                                 review_ground_candidates, undo_auto_ground_rejection,
                                 _line_transient)
from video_intervals import partition_intervals


def project():
    line = [[.48, .5, .52, .5]]
    ground = [{"frame": frame, "last_frame": frame, "lines": line,
               "category": "ground", "accepted": False, "decision": "auto"}
              for frame in (10, 300, 600)]
    weak = {"frame": 400, "last_frame": 402, "lines": line, "category": "meteor",
            "score": 60, "accepted": True, "decision": "auto"}
    strong = {"frame": 700, "last_frame": 703, "lines": line, "category": "meteor",
              "score": 65, "accepted": True, "decision": "auto"}
    manual = (800, 810)
    ranges = [(400, 403), (700, 704), manual]
    intervals = [asdict(item) for item in partition_intervals(ranges, 1000, 25)]
    intervals[-2]["peak"] = .5  # The manual meteor keeps its own speed.
    return {"info": {"frames": 1000, "fps": 25, "width": 960, "height": 540},
            "candidates": ground + [weak, strong], "intervals": intervals,
            "manual_ranges": [manual], "sensitivity": 50}


class _Capture:
    def __init__(self, *_args):
        self.closed = False

    def isOpened(self):
        return True

    def release(self):
        self.closed = True


class GroundReviewTests(unittest.TestCase):
    def test_review_is_non_destructive_and_requires_pixel_evidence(self):
        original = project()
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "source.mp4"
            source.touch()
            with patch("video_ground_review.cv2.VideoCapture", _Capture), patch(
                "video_ground_review._sample_sky_consensus", return_value=(np.ones((540, 960), bool), 5)
            ), patch("video_ground_review._line_transient", side_effect=lambda _c, item, *_args: (
                {"support_fraction": .05, "contrast_p90": 4.0, "moving_along_axis": False} if item["frame"] == 400 else
                {"support_fraction": .7, "contrast_p90": 30.0, "moving_along_axis": True})):
                reviewed, report = review_ground_candidates(original, source)
        self.assertEqual(report["risk_count"], 1)
        self.assertEqual(report["auto_selected_risk_count"], 1)
        self.assertTrue(is_ground_review_risk(reviewed["candidates"][3]))
        self.assertFalse(is_ground_review_risk(reviewed["candidates"][4]))
        self.assertEqual(reviewed["intervals"], original["intervals"])
        self.assertEqual([item["accepted"] for item in original["candidates"][-2:]], [True, True])
        self.assertNotIn("ground_review_risk", original["candidates"][3])

    def test_explicit_remove_undo_and_rescore_persistence(self):
        data = project()
        data["candidates"][3]["ground_review_risk"] = "recurrent_ground_light"
        data["candidates"][4]["ground_review_risk"] = None
        removed = apply_auto_ground_rejection(data)
        self.assertTrue(data["candidates"][3]["accepted"])
        self.assertFalse(removed["candidates"][3]["accepted"])
        self.assertTrue(removed["candidates"][4]["accepted"])
        self.assertEqual(removed["manual_ranges"], data["manual_ranges"])
        self.assertIn({"start": 800, "end": 810, "kind": "meteor", "peak": .5}, removed["intervals"])
        rescored = rescore_candidate(removed["candidates"][3], removed["info"])
        self.assertFalse(rescored["accepted"])
        still_selected = rescore_candidate(data["candidates"][3], data["info"], threshold=99)
        self.assertTrue(still_selected["accepted"])
        restored = undo_auto_ground_rejection(removed)
        self.assertTrue(restored["candidates"][3]["accepted"])
        self.assertNotIn("ground_auto_removed_restore", restored["candidates"][3])
        self.assertEqual(restored["intervals"], data["intervals"])

    def test_moving_point_beyond_candidate_bounds_is_protected(self):
        class FakeCapture:
            def __init__(self, moving):
                self.index = 0
                self.moving = moving

            def set(self, _property, frame):
                self.index = int(frame)

            def read(self):
                image = np.zeros((100, 200, 3), np.uint8)
                y = 20 + 5 * (self.index // 2) if self.moving else 40
                if self.moving or self.index % 2 == 0:
                    image[y - 1:y + 2, 99:102] = 230
                self.index += 1
                return True, image

        candidate = {"frame": 5, "last_frame": 6,
                     "lines": [[.5, .2, .5, .8]]}
        moving = _line_transient(FakeCapture(True), candidate, 200, 100, 30)
        static = _line_transient(FakeCapture(False), candidate, 200, 100, 30)
        self.assertTrue(moving["moving_along_axis"])
        self.assertGreater(moving["motion_span_px"], 10)
        self.assertFalse(static["moving_along_axis"])


if __name__ == "__main__":
    unittest.main()
