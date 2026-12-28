"""Focused scan tests using generated video frames and a mock segment decoder."""
from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import video_decode
import video_scan
from video_continuous_track import ContinuousTrackScanner, deduplicate_tracks
from video_meteor_core import VideoEvent, VideoInfo


def _tracked(frames, ignored_rows=0, exclusion=None):
    height, width = frames[0].shape
    info = VideoInfo(width, height, 25., len(frames), len(frames) / 25.)
    scanner = ContinuousTrackScanner(info, ignored_rows, exclusion)
    for frame, image in enumerate(frames):
        scanner.feed(frame, image)
    return scanner.finish()


class ContinuousVideoTrackTest(unittest.TestCase):
    def test_crossing_heads_preserve_distinct_paths_and_mask(self):
        frames = []
        for frame in range(70):
            image = np.full((140, 260), 12, dtype=np.uint8)
            if 20 <= frame <= 40:
                cv2.circle(image, (30 + 4*(frame - 20), 48), 2, 230, -1)
            if 22 <= frame <= 44:
                cv2.circle(image, (70, 16 + 4*(frame - 22)), 2, 180, -1)
            frames.append(image)
        events = sorted(_tracked(frames), key=lambda candidate: candidate.frame)
        self.assertEqual([event.frame for event in events], [20, 22])
        self.assertEqual([event.track_lifecycle['flight_end_frame'] for event in events],
                         [40, 44])
        self.assertLess(abs(events[0].lines[0][3] - events[0].lines[0][1]), .01)
        self.assertLess(abs(events[1].lines[0][2] - events[1].lines[0][0]), .01)
        self.assertEqual(_tracked(frames, exclusion=np.full(frames[0].shape, 255, np.uint8)), [])

    def test_pre_roll_dedup_uses_observed_heads_and_preserves_crossings(self):
        def row(start, end, head_path):
            result = VideoEvent(start, 60)
            result.last_frame = end
            result.track_lifecycle = {
                "flight_end_frame": end,
                "head_observations": [[frame, *head_path(frame)] for frame in range(start, end+1)],
            }
            return result

        main = row(12, 24, lambda frame: (100 + 5*(frame-12), 100))
        short = row(12, 20, lambda frame: (100 + 5*(frame-12), 101))
        crossing = row(12, 24, lambda frame: (100 + 5*(frame-12), 100 + 3*(frame-18)))
        parallel = row(12, 24, lambda frame: (100 + 5*(frame-12), 109))
        self.assertEqual(deduplicate_tracks([short, main, crossing, parallel]), [main, crossing, parallel])

    def test_repeated_source_pictures_preserve_flight_but_do_not_count_as_motion(self):
        frames = []
        for frame in range(55):
            image = np.full((140, 260), 12, dtype=np.uint8)
            if 10 <= frame <= 39:
                position = (frame - 10) // 2
                cv2.circle(image, (35 + 8*position, 35 + 3*position), 2, 170, -1)
            frames.append(image)
        result = _tracked(frames)
        self.assertEqual(len(result), 1)
        track = result[0].track_lifecycle
        self.assertEqual((track["flight_start_frame"], track["flight_end_frame"]), (10, 38))
        self.assertEqual(track["support_frames"], 15)
        self.assertEqual(track["held_frames"], list(range(11, 38, 2)))

    def test_hybrid_join_keeps_glow_from_a_flight_well_before_split(self):
        frames = []
        info = VideoInfo(260, 140, 25., 550, 22.)
        for frame in range(info.frames):
            image = np.full((info.height, info.width), 12, dtype=np.uint8)
            if 200 <= frame <= 223:
                offset = frame - 200
                cv2.circle(image, (30 + 4*offset, 32 + offset), 2, 230, -1)
            elif 223 < frame <= 368:
                cv2.circle(image, (122, 55), 2, 160 - (frame - 223)//2, -1)
            frames.append(image)

        decode_calls = []
        def decode(path, source, width, height, start, stop, mode, cancel, status, **_options):
            decode_calls.append((start, stop, mode))
            return iter(frames[start:stop])

        with (patch.object(video_scan, 'probe_video', return_value=info),
              patch.object(video_scan, '_frames', return_value=iter(frames)) as cpu,
              patch.object(video_decode, 'can_hybrid_decode', return_value=True),
              patch.object(video_decode, 'iter_segment_frames', side_effect=decode)):
            _, hybrid = video_scan.scan_video(Path('generated.mp4'), 0, lambda *_: None,
                                               decode_mode='hybrid')
            cpu.assert_not_called()
        self.assertEqual(len(decode_calls), 2)
        gpu_start, _, _ = next(row for row in decode_calls if row[2] == 'nvidia')
        self.assertIn((0, None, 'cpu'), decode_calls)
        tracker = video_scan.ContinuousTrackScanner(info, 0)
        split = gpu_start + tracker.max_flight + tracker.max_afterglow + tracker.lag + 4
        self.assertGreater(gpu_start, 0)
        self.assertGreater(split - 223, 2.5 * info.fps)
        self.assertLess(split, 368)
        direct = _tracked(frames)
        self.assertEqual(len(direct), 1)
        self.assertEqual(len(hybrid), 1)
        self.assertEqual(hybrid[0].track_lifecycle, direct[0].track_lifecycle)
        self.assertEqual(hybrid[0].last_frame, 368)
        self.assertFalse(hybrid[0].track_lifecycle['afterglow_right_censored'])


if __name__ == '__main__':
    unittest.main()
