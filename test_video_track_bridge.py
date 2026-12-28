"""Focused source-pixel verification for separated video meteor tracks."""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import cv2
import numpy as np

from video_candidate_scoring import rescore_candidate
from video_meteor_core import VideoEvent, VideoInfo
from video_scan import _merge_source_validated_bridges, scan_video
from video_track_bridge import short_gap_geometry, verify_short_gap
from video_workflow import candidate_rows, set_candidate_decision


class TrackBridgeTest(unittest.TestCase):
    def test_alternating_fixed_lights_do_not_bridge(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "fixed.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 20, (160, 96))
            self.assertTrue(writer.isOpened())
            for frame_index in range(32):
                frame = np.full((96, 160, 3), 10, np.uint8)
                if 5 <= frame_index <= 14:
                    cv2.line(frame, (30, 21), (30, 39), (220, 220, 220), 3)
                if 15 <= frame_index <= 23:
                    cv2.line(frame, (30, 56), (30, 74), (220, 220, 220), 3)
                writer.write(frame)
            writer.release()
            left = VideoEvent(5, 90, [[30/160, 21/96, 30/160, 39/96]])
            right = VideoEvent(20, 90, [[30/160, 56/96, 30/160, 74/96]])
            left.category = right.category = "meteor"
            left.last_frame, right.last_frame = 8, 23
            self.assertTrue(short_gap_geometry(left, right, 20, 160, 96))
            self.assertFalse(verify_short_gap(path, left, right, 20, 160, 96))

    def test_fast_fireball_in_real_excerpt_tracks_to_its_last_advancing_head(self):
        path = Path(__file__).parent / "build/video-recognition-20261227-c0105/C0105_3094s_8s_lossless.mp4"
        if not path.is_file():
            self.skipTest("isolated C0105 excerpt unavailable")
        info, events = scan_video(path, 0, lambda *_: None, decode_mode="cpu")
        rows = candidate_rows(events, info, 50)
        self.assertEqual(len(rows), 1)
        main, = rows
        self.assertTrue(main["accepted"])
        self.assertEqual(main["category"], "meteor")
        track = main["track_lifecycle"]
        self.assertEqual((track["flight_start_frame"], track["flight_end_frame"]), (67, 101))
        self.assertGreaterEqual(track["support_frames"], 18)
        self.assertGreater(main["last_frame"], track["flight_end_frame"])
        self.assertGreater(max(abs(line[3] - line[1]) for line in main["lines"]), .28)

    def test_validated_bridge_duplicate_stays_reviewable_and_can_be_confirmed(self):
        info = VideoInfo(960, 540, 25., 40, 1.6)
        paths = ((4, 10, 80, 110, "meteor"),
                 (17, 25, 122, 155, "meteor"),
                 (21, 24, 128, 149, "suspected"))
        events = []
        for start, end, left, right, category in paths:
            line = [left / info.width, 100 / info.height, right / info.width, 100 / info.height]
            event = VideoEvent(start, 95, [line], accepted=True)
            event.category, event.reason, event.last_frame = category, "", end
            events.append(event)
        with patch("video_track_bridge.verify_short_gap", return_value=True) as verify:
            merged = _merge_source_validated_bridges(events, Path("generated.mov"), info)
        verify.assert_called_once()
        rows = candidate_rows(merged, info, 50)
        self.assertEqual([(row["frame"], row["last_frame"]) for row in rows], [(4, 25), (21, 24)])
        parent, duplicate = rows
        self.assertTrue(parent["accepted"])
        self.assertEqual(duplicate["source_bridge_duplicate_of"], parent["frame"])
        self.assertFalse(duplicate["accepted"])
        self.assertFalse(rescore_candidate(duplicate, info, threshold=1)["accepted"])
        confirmed = dict(duplicate)
        set_candidate_decision(confirmed, True)
        self.assertTrue(rescore_candidate(confirmed, info, threshold=50)["accepted"])


if __name__ == "__main__":
    unittest.main()
