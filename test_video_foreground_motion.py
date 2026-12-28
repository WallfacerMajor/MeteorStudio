"""Motion-only foreground rejection and mask isolation through the shared scanner."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_ground_mask import encode_mask
from video_meteor_core import VideoInfo
import video_scan


def _scan(frames, mask=None):
    height, width = frames[0].shape
    info = VideoInfo(width, height, 25., len(frames), len(frames) / 25.)
    progress = []
    with (patch.object(video_scan, "probe_video", return_value=info),
          patch.object(video_scan, "_frames", return_value=iter(frames))):
        _, events = video_scan.scan_video(Path("synthetic-motion.avi"), 0,
                                         lambda *values: progress.append(values),
                                         decode_mode="cpu", ground_exclusion=mask)
    return events, progress


def _actor_frames(include_flights):
    for frame in range(65):
        picture = np.full((200, 320), 14, np.uint8)
        if 12 <= frame <= 40:
            x = 35 + 2*(frame-12)
            cv2.rectangle(picture, (x-10, 120), (x+20, 158), 30, -1)
            cv2.ellipse(picture, (x+3, 115), (8, 12), 0, 0, 360, 43, -1)
            for index, (dx, y) in enumerate(((-10, 132), (-4, 139), (7, 127),
                                               (9, 151), (4, 115), (16, 146))):
                cv2.circle(picture, (x+dx, y), 2, 38+index*8, -1)
            cv2.circle(picture, (x+18, 133), 1, 240, -1)
        if include_flights and 19 <= frame <= 29:
            offset = frame - 19
            cv2.circle(picture, (108 - 4*offset, 106 + 5*offset), 2, 245, -1)
        if include_flights and 43 <= frame <= 47:
            offset = frame - 43
            cv2.line(picture, (210 + offset*5, 182 - offset*2),
                     (212 + offset*5, 184 - offset*2), 46, 1)
        yield picture


class VideoForegroundMotionTest(unittest.TestCase):
    def test_rejects_transported_bright_clothing_and_preserves_crossing_and_low_faint_flights(self):
        actor = list(_actor_frames(False))
        with patch("video_continuous_track.shares_foreground_motion", return_value=False):
            baseline, _ = _scan(actor)
        self.assertTrue(baseline, "fixture should expose a spurious tracked head without the check")
        events, progress = _scan(actor)
        self.assertEqual(events, [])
        self.assertEqual(progress[-1], (100., "扫描完成：0 个待审核候选"))

        events, _ = _scan(list(_actor_frames(True)))
        self.assertEqual([(event.frame, event.track_lifecycle["flight_end_frame"]) for event in events],
                         [(19, 29), (43, 47)])

    def test_bright_changes_behind_mask_do_not_create_or_extend_a_boundary_flight(self):
        ignored = np.zeros((140, 260), np.uint8)
        ignored[60:] = 255
        mask = encode_mask(ignored)
        shared, variant, hidden_only = [], [], []
        for index in range(75):
            picture = np.full_like(ignored, 12)
            x = 30 + 4*(index-20)
            if 20 <= index <= 40 and index not in (24, 25, 35, 39, 40):
                cv2.circle(picture, (x, 58), 2, 52 if index == 20 else 228, -1)
            control = picture.copy()
            control[60:] = 0
            hidden = picture.copy()
            if index in (19, 24, 25, 35, 39, 40):
                cv2.rectangle(hidden, (x-3, 60), (x+4, 62), 255, -1)
            flash = np.full_like(ignored, 12)
            flash[60:] = hidden[60:]
            shared.append(control)
            variant.append(hidden)
            hidden_only.append(flash)
        first, first_progress = _scan(shared, mask)
        second, second_progress = _scan(variant, mask)
        self.assertEqual(len(first), 1)
        self.assertEqual([vars(event) for event in first], [vars(event) for event in second])
        self.assertEqual(first_progress, second_progress)
        self.assertEqual(first[0].track_lifecycle["flight_start_frame"], 20)
        self.assertEqual(_scan(hidden_only, mask)[0], [])

    def test_grazing_flight_keeps_a_broad_late_flare_and_stationary_wake(self):
        excluded = np.zeros((140, 260), np.uint8)
        excluded[62:] = 255
        frames = []
        for frame in range(80):
            picture = np.full_like(excluded, 12)
            if 18 <= frame <= 43:
                x = 30 + 5*(frame-18)
                if frame >= 34:
                    cv2.circle(picture, (x, 59), 8, 75, -1)
                    cv2.line(picture, (x-4, 59), (x-10, 59), 32, 2)
                cv2.circle(picture, (x, 59), 2, 228, -1)
            if 44 <= frame <= 51:
                cv2.circle(picture, (155, 59), 3, 130-15*(frame-44), -1)
            frames.append(picture)

        events, _ = _scan(frames, encode_mask(excluded))
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual((event.frame, event.track_lifecycle["flight_end_frame"]), (18, 43))
        self.assertGreater(event.last_frame, 43)

    def test_clipped_body_is_tracked_only_without_the_foreground_check(self):
        yy, xx = np.ogrid[:150, :280]
        mask = encode_mask(np.uint8(yy >= 95-.24*(xx-96))*255)
        frames = []
        for frame in range(55):
            picture = np.full((150, 280), 12, np.uint8)
            if 12 <= frame <= 35:
                x = 96 + frame - 12
                cv2.ellipse(picture, (x, 98), (8, 11), 30, 0, 360, 120, -1)
                cv2.ellipse(picture, (x, 94), (4, 9), 30, 0, 360, 180, -1)
            frames.append(cv2.GaussianBlur(picture, (5, 5), 1.1))
        with patch("video_foreground_motion._clipped_transport", return_value=False):
            baseline, _ = _scan(frames, mask)
        self.assertEqual(len(baseline), 1)
        self.assertEqual(_scan(frames, mask)[0], [])

    def test_reflected_point_turns_back_but_separate_reverse_flights_survive(self):
        excluded = np.zeros((110, 260), np.uint8)
        excluded[62:] = 255
        mask = encode_mask(excluded)

        def frames(continuous):
            # Align one scan progress notification after the outgoing track
            # ends and before the reverse turn has enough source observations.
            for frame in range(-16, 66):
                picture = np.full_like(excluded, 12)
                if 12 <= frame <= 29:
                    cv2.circle(picture, (40+frame-12, 60), 1, 128, -1)
                elif frame == 30 and continuous:
                    cv2.circle(picture, (57, 60), 1, 128, -1)
                elif 31 <= frame <= 48:
                    cv2.circle(picture, (57-frame+30, 60), 1, 128, -1)
                yield picture

        with patch("video_continuous_track.reverses_near_exclusion", return_value=False):
            baseline, _ = _scan(list(frames(True)), mask)
        self.assertEqual(len(baseline), 2)
        events, progress = _scan(list(frames(True)), mask)
        self.assertEqual(events, [])
        self.assertTrue(any("50/82 帧" in message for _, message in progress))
        self.assertTrue(all("已验证运动轨迹 0" in message for _, message in progress[:-1]))
        separated, _ = _scan(list(frames(False)), mask)
        self.assertEqual([(event.frame, event.track_lifecycle["flight_end_frame"]) for event in separated],
                         [(28, 45), (48, 64)])


if __name__ == "__main__":
    unittest.main()
