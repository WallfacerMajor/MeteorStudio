"""Focused interval math, editor gestures, and real FFmpeg output checks."""

from __future__ import annotations

import tempfile
import tkinter as tk
import unittest
from pathlib import Path

import cv2
import numpy as np

from video_intervals import (VideoInterval, interval_output_frames, merge_meteor_ranges,
                             move_boundary, normalize_meteor_speed, partition_intervals, source_positions,
                             speed_at, validate_intervals)
from video_interval_workspace import VideoIntervalWindow
from video_meteor import (VideoInfo, export_meteor_clips,
                          frame_candidates, probe_video, render_video)


class IntervalTests(unittest.TestCase):
    def test_positive_gap_preserves_independent_meteors_and_peaks(self):
        self.assertEqual(merge_meteor_ranges([(10, 15), (20, 25)], 100, 25),
                         [(10, 15), (20, 25)])
        intervals = partition_intervals([(10, 15), (20, 25)], 100, 25)
        self.assertEqual([(x.start, x.end, x.kind) for x in intervals],
                         [(0, 10, 'nonmeteor'), (10, 15, 'meteor'),
                          (15, 20, 'nonmeteor'), (20, 25, 'meteor'), (25, 100, 'nonmeteor')])
        intervals[2].peak = 12.0
        intervals[1].peak = .5
        intervals[3].peak = .75
        move_boundary(intervals, 1, 18)
        validate_intervals(intervals, 100)
        self.assertEqual((intervals[1].end, intervals[2].start), (18, 18))
        self.assertEqual((intervals[1].peak, intervals[2].peak, intervals[3].start,
                          intervals[3].peak), (.5, 12.0, 20, .75))

    def test_curve_maps_source_and_controls_output_length(self):
        self.assertAlmostEqual(speed_at(0, 8), 1)
        self.assertAlmostEqual(speed_at(.5, 8), 8)
        self.assertAlmostEqual(speed_at(1, 8), 1)
        self.assertAlmostEqual(speed_at(.4, 8, .2), 8)
        self.assertAlmostEqual(speed_at(0, 8, 0), 8)
        original = source_positions([VideoInterval(0, 100, 'meteor', 1)], 100, 25)
        np.testing.assert_allclose(original, np.arange(100))
        with self.assertRaisesRegex(ValueError, '流星区间只能设置'):
            source_positions([VideoInterval(0, 100, 'meteor', 8)], 100, 25)
        fast = source_positions([VideoInterval(0, 100, 'nonmeteor', 8)], 100, 25)
        self.assertTrue(12 < len(fast) < 40, len(fast))
        self.assertTrue(np.all(np.diff(fast) > 0))
        self.assertAlmostEqual(fast[0], 0)
        self.assertEqual(len(fast), interval_output_frames(VideoInterval(0, 100, 'nonmeteor', 8), 25, 1))
        # Projects that explicitly saved the former two-second transition keep it.
        old_project = source_positions([VideoInterval(0, 100, 'nonmeteor', 8)], 100, 25, 2)
        self.assertGreater(len(old_project), len(fast))

    def test_meteor_slow_motion_repeats_every_original_frame(self):
        for speed in (.25, .5, .75, 1.0):
            item = VideoInterval(0, 6, 'meteor', speed)
            positions = source_positions([item], 6, 25)
            self.assertEqual(len(positions), interval_output_frames(item, 25))
            np.testing.assert_array_equal(np.unique(positions), np.arange(6))
            self.assertTrue(np.all(np.diff(positions) >= 0))
            self.assertTrue(np.all(np.diff(positions) <= 1))
            np.testing.assert_array_equal(positions, np.floor(positions))
        np.testing.assert_array_equal(source_positions([VideoInterval(0, 3, 'meteor', .25)], 3, 25),
                                      np.repeat(np.arange(3), 4))
        normalized = normalize_meteor_speed([VideoInterval(0, 3, 'meteor', 12.6),
                                             VideoInterval(3, 6, 'meteor', .5)])
        self.assertEqual([item.peak for item in normalized], [1.0, .5])

    def test_transition_plateau_zero_and_short_interval(self):
        interval = VideoInterval(0, 250, 'nonmeteor', 8)
        positions = source_positions([interval], 250, 25, 2)
        self.assertEqual(len(positions), interval_output_frames(interval, 25, 2))
        self.assertAlmostEqual(speed_at(.5, 8, .2), 8)
        self.assertTrue(np.any(np.isclose(np.diff(positions), 8, atol=.01)))
        constant = source_positions([interval], 250, 25, 0)
        np.testing.assert_allclose(np.diff(constant), 8)
        self.assertEqual(len(constant), round(250 / 8))
        short = VideoInterval(0, 20, 'nonmeteor', 8)
        self.assertEqual(len(source_positions([short], 20, 25, 60)),
                         interval_output_frames(short, 25, 60))

    def test_static_bright_edge_needs_temporal_light(self):
        background = np.full((180, 320, 3), 12, np.uint8)
        cv2.line(background, (30, 30), (260, 110), (180, 180, 180), 4, cv2.LINE_AA)
        static = background.copy()
        static[120:125, 20:25] += 2
        self.assertEqual(frame_candidates(static, background, 1.0, 0), [])
        meteor = background.copy()
        cv2.line(meteor, (35, 125), (265, 155), (65, 75, 90), 3, cv2.LINE_AA)
        self.assertTrue(frame_candidates(meteor, background, 1.0, 0))

    def test_tk_boundary_drag_and_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'preview.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (320, 180))
            for _ in range(250):
                writer.write(np.zeros((180, 320, 3), np.uint8))
            writer.release()
            root = tk.Tk()
            root.withdraw()
            window = VideoIntervalWindow(root)
            window.autosave_file = Path(temp) / 'video-autosave.json'
            try:
                window.video_path.set(str(path))
                self.assertTrue(window.open_path())
                window.intervals = partition_intervals([(80, 110)], 250, 25)
                window._select_interval(1)
                root.update()
                window.zoom_selected()
                x0 = round(window._timeline_x(80))
                x1 = round(window._timeline_x(75))
                window.timeline.event_generate('<ButtonPress-1>', x=x0, y=20)
                window.timeline.event_generate('<B1-Motion>', x=x1, y=20, state=0x100)
                window.timeline.event_generate('<ButtonRelease-1>', x=x1, y=20)
                self.assertAlmostEqual(window.intervals[1].start, 75, delta=1)
                window._select_interval(1)
                window.peak.set('4.25')
                window.apply_peak()
                self.assertEqual(window.intervals[1].peak, 1.0)
                saved = window._project_data()
                saved['intervals'][1]['peak'] = 4.25  # Old R21 project, normalized only in memory.
                project = Path(temp) / 'project.json'
                project.write_text(__import__('json').dumps(saved), encoding='utf-8')
                window._load_project(project)
                self.assertAlmostEqual(window.intervals[1].peak, 1.0)
                self.assertAlmostEqual(window.intervals[1].start, 75, delta=1)
            finally:
                window._request_close()
                root.destroy()

    def test_real_export_and_meteor_extraction(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / 'source.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 25, (320, 180))
            for frame in range(50):
                image = np.full((180, 320, 3), frame * 2, np.uint8)
                writer.write(image)
            writer.release()
            info = probe_video(source)
            intervals = partition_intervals([(15, 30)], 50, 25)
            curved = render_video(source, base / 'curved.mp4', info, [], 1, False,
                                  lambda *_: None, intervals=intervals)
            self.assertEqual(probe_video(curved).frames, len(source_positions(intervals, 50, 25)))
            clips = export_meteor_clips(source, base / 'clips', info, intervals, lambda *_: None)
            self.assertEqual(len(clips), 1)
            self.assertAlmostEqual(probe_video(clips[0]).duration, 15 / 25, delta=.08)
            self.assertEqual((probe_video(clips[0]).width, probe_video(clips[0]).height), (320, 180))

    def test_real_slow_meteor_export_repeats_original_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / 'distinct_frames.avi'
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'MJPG'), 25, (320, 180))
            for frame in range(16):
                writer.write(np.full((180, 320, 3), frame * 12, np.uint8))
            writer.release()
            info = probe_video(source)
            intervals = partition_intervals([(4, 8)], 16, 25, nonmeteor_peak=1)
            intervals[1].peak = .25
            expected_source = source_positions(intervals, 16, 25)
            output = render_video(source, base / 'slow.mp4', info, [], 1, False,
                                  lambda *_: None, intervals=intervals)
            self.assertEqual(probe_video(output).frames, len(expected_source))
            capture = cv2.VideoCapture(str(output))
            observed = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    observed.append(float(frame.mean()))
            finally:
                capture.release()
            self.assertEqual(len(observed), len(expected_source))
            for value, source_index in zip(observed, expected_source):
                self.assertAlmostEqual(value, source_index * 12, delta=4.0)
            np.testing.assert_array_equal(expected_source[4:20], np.repeat(np.arange(4, 8), 4))


if __name__ == '__main__':
    unittest.main()
