"""Focused interval math and real FFmpeg output checks."""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from video_intervals import (RetimingInterval, SPEED_CURVE_PRESETS, VideoInterval, add_meteor_buffers,
                             interval_output_frames, merge_meteor_ranges,
                             move_boundary, normalize_meteor_speed, partition_intervals, source_positions,
                             speed_at, validate_intervals)
from video_meteor_core import (VideoInfo, export_meteor_clips,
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

    def test_protection_stays_inside_short_gaps_and_keeps_meteor_frames(self):
        base = partition_intervals([(30, 36), (45, 50)], 100, 25)
        intervals = add_meteor_buffers(base, 100, 25, seconds=1.)
        self.assertEqual([(item.start, item.end, item.kind) for item in intervals],
                         [(0, 5, "nonmeteor"), (5, 30, "buffer"), (30, 36, "meteor"),
                          (36, 40, "buffer"), (40, 45, "buffer"), (45, 50, "meteor"),
                          (50, 75, "buffer"), (75, 100, "nonmeteor")])
        self.assertTrue(all(item.peak == 1. for item in intervals if item.kind != "nonmeteor"))
        intervals[3].peak = .95
        for curve in ("smooth", "linear"):
            positions = source_positions(intervals, 100, 25, 1., curve)
            self.assertTrue(np.all(np.diff(positions) >= 0.))
            self.assertTrue(set(range(5, 75)).issubset(positions))
            self.assertEqual(len(positions), sum(interval_output_frames(item, 25, 1., curve)
                                                 for item in intervals))

    def test_explicit_speed_curve_uses_source_time_and_drives_audio_mapping(self):
        from video_export_audio import retime_audio_positions

        item = RetimingInterval(0, 100, "nonmeteor", 4., speed_curve=((0., 1.), (1., 4.)))
        positions = source_positions([item], 100, 25)
        expected_count = round(100 * math.log(4) / 3)
        expected = 100 * np.expm1(np.arange(expected_count) * .03) / 3
        self.assertEqual(interval_output_frames(item, 25), expected_count)
        np.testing.assert_allclose(positions, expected)
        anchors = retime_audio_positions([item], VideoInfo(96, 64, 25., 100, 4.))
        np.testing.assert_allclose(anchors, np.r_[positions, 100.])
        with self.assertRaises(ValueError):
            source_positions([RetimingInterval(0, 100, "meteor", 1., speed_curve=item.speed_curve)], 100, 25)

    def test_default_protection_and_explicit_seconds_survive_frame_rounding(self):
        from studio_qt.live_video_review import interval_parameters, intervals_for_export, set_interval_parameters
        from studio_qt.video_project import initial_live_video, migrate_video_project

        legacy = migrate_video_project({"video": {"states": {"implicit": {}, "explicit": {"buffer_seconds": .91}}}})
        self.assertEqual(legacy["live_video"]["states"]["implicit"]["buffer_seconds"], 1.)
        self.assertEqual(legacy["live_video"]["states"]["explicit"]["buffer_seconds"], .91)
        for fps, expected in ((24., 7), (25., 8), (30., 9)):
            with self.subTest(fps=fps):
                info = VideoInfo(96, 64, fps, 200, 200 / fps)
                state = initial_live_video()
                state["scan"] = {"candidates": [{"frame": 30, "last_frame": 39, "accepted": True}],
                                 "manual_ranges": [(90, 100)]}
                state.pop("buffer_seconds")  # A new state without a per-source override still uses the shared default.
                timeline = intervals_for_export(state, info)
                self.assertEqual([item.end - item.start for item in timeline if item.kind == "buffer"], [expected] * 4)
                meteors = [item for item in timeline if item.kind == "meteor"]
                for item in meteors:
                    self.assertEqual(interval_parameters(state, info, item)["buffer_before"], .3)
                    self.assertEqual(interval_parameters(state, info, item)["buffer_after"], .3)
                self.assertTrue(set_interval_parameters(state, info, [meteors[0]], buffer_after=.57))
                restored = json.loads(json.dumps(state))
                self.assertEqual(interval_parameters(restored, info, meteors[0])["buffer_after"], .57)
                self.assertFalse(set_interval_parameters(restored, info, [meteors[0]], buffer_after=.57))
                self.assertEqual(interval_parameters(restored, info, meteors[1])["buffer_after"], .3)

    def test_selected_speed_and_buffer_changes_leave_other_profiles_unchanged(self):
        from studio_qt.live_video_review import (interval_identity, interval_parameters, intervals_for_export,
                                                 set_interval_parameters)
        from studio_qt.video_project import initial_live_video

        info = VideoInfo(96, 64, 25., 400, 16.)
        state = initial_live_video()
        state["scan"]["manual_ranges"] = [(100, 110), (135, 145), (270, 285)]
        timeline = intervals_for_export(state, info)
        meteors = [item for item in timeline if item.kind == "meteor"]
        gap = next(item for item in timeline if item.kind == "nonmeteor" and item.start > 145)
        mixed = next(item for item in timeline if item.kind == "nonmeteor" and item.start == 0)
        self.assertFalse(set_interval_parameters(state, info, [], peak=12))
        with self.assertRaises(ValueError):
            set_interval_parameters(state, info, [meteors[0], mixed], peak=.5)

        curve = SPEED_CURVE_PRESETS["fast_slow"]
        self.assertTrue(set_interval_parameters(state, info, [gap], curve=curve))
        self.assertEqual(state["background_speed"], 8)
        self.assertEqual(state["transition"], 10)
        first_before = interval_parameters(state, info, meteors[0])["buffer_before"]
        next_before = interval_parameters(state, info, meteors[1])["buffer_before"]
        self.assertTrue(set_interval_parameters(state, info, [meteors[0]], peak=.55, buffer_after=.04))
        edited = intervals_for_export(state, info)
        first_after, next_after = [item for item in edited if item.kind == "meteor"][:2]
        self.assertEqual(first_after.peak, .55)
        self.assertEqual(next_after.peak, 1.)
        self.assertEqual(interval_parameters(state, info, first_after)["buffer_before"], first_before)
        self.assertEqual(interval_parameters(state, info, next_after)["buffer_before"], next_before)
        self.assertEqual(interval_parameters(state, info, first_after)["buffer_after"], .04)

        # Resizing the buffer on the selected gap's edge keeps that gap's curve.
        self.assertTrue(set_interval_parameters(state, info, [meteors[-1]], buffer_before=.2))
        timeline = intervals_for_export(state, info)
        resized_gap = next(item for item in timeline if interval_identity(item) == interval_identity(gap))
        self.assertNotEqual(resized_gap.end, gap.end)
        self.assertEqual(resized_gap.speed_curve, curve)
        self.assertEqual(sum(interval_output_frames(item, info.fps) for item in timeline),
                         len(source_positions(timeline, info.frames, info.fps)))
        self.assertTrue(set_interval_parameters(state, info, [resized_gap], curve=None))
        self.assertIsNone(next(item for item in intervals_for_export(state, info)
                               if interval_identity(item) == interval_identity(gap)).speed_curve)

    def test_batch_buffer_requests_stay_uniform_and_allocate_short_gaps_in_either_edit_order(self):
        from studio_qt.live_video_review import intervals_for_export, selection_parameters, set_interval_parameters
        from studio_qt.video_project import initial_live_video

        info = VideoInfo(96, 64, 25., 120, 4.8)
        state = initial_live_video()
        spans = [(0, 14), (18, 30), (45, 60), (90, 120)]
        state["scan"]["manual_ranges"] = spans
        state["buffer_overrides"] = [{"side": side, "edge": start if side == "before" else end,
                                       "seconds": .3, "selected": True, "frames": 2}
                                      for start, end in spans for side in ("before", "after")]

        def read(project):
            timeline = intervals_for_export(project, info)
            meteors = [item for item in timeline if item.kind == "meteor"]
            return timeline, meteors, selection_parameters(project, info, meteors, timeline=timeline)

        _, _, (old, limited) = read(state)
        self.assertEqual({(row["buffer_before"], row["buffer_after"]) for row in old}, {(.3, .3)})
        self.assertGreater(limited["buffer_before"], 0)
        layouts = []
        for fields in (("buffer_before", "buffer_after"), ("buffer_after", "buffer_before")):
            project = json.loads(json.dumps(state))
            requests = {"buffer_before": .4, "buffer_after": .64}
            for key in fields:
                _, meteors, _ = read(project)
                self.assertTrue(set_interval_parameters(project, info, meteors, **{key: requests[key]}))
            final = json.loads(json.dumps(project))
            timeline, targets, (values, limited) = read(final)
            self.assertEqual({(row["buffer_before"], row["buffer_after"]) for row in values}, {(.4, .64)})
            self.assertEqual({row["frames"] for row in final["buffer_overrides"] if row["side"] == "before"}, {10})
            self.assertGreaterEqual(min(limited.values()), 2)
            close = [item for item in timeline if item.anchor == (14, 18)]
            self.assertEqual([(item.kind, item.end - item.start) for item in close], [("buffer", 2), ("buffer", 2)])
            self.assertFalse(set_interval_parameters(final, info, targets, **requests))
            layouts.append([item.to_dict() for item in timeline])
        self.assertEqual(*layouts)

    def test_linear_project_plan_and_export_use_the_same_buffered_mapping(self):
        from meteor_cli_video import interval_plan
        from studio_qt.live_video_review import (base_intervals, intervals_for_export, set_buffer_boundary,
                                                 set_interval_parameters)
        from studio_qt.video_project import initial_live_video

        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source = base / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
            self.assertTrue(writer.isOpened())
            for frame in range(120):
                writer.write(np.full((64, 96, 3), 2 * frame, np.uint8))
            writer.release()
            info = probe_video(source)
            state = initial_live_video()
            state["buffer_seconds"] = 1.
            state["scan"]["manual_ranges"] = [(32, 40), (47, 52)]
            intervals = intervals_for_export(state, info)
            split = next(index for index, item in enumerate(intervals) if item.start == 40)
            self.assertTrue(set_buffer_boundary(state, intervals, split, 40, 42))
            state["interval_speeds"].append({"start": 40, "end": 42, "kind": "buffer", "peak": .5})
            intervals = intervals_for_export(state, info)
            self.assertEqual(intervals[split].to_dict(), VideoInterval(40, 42, "buffer", .5).to_dict())
            self.assertTrue(set_interval_parameters(state, info, [intervals[-1]],
                                                    curve=SPEED_CURVE_PRESETS["slow_fast"]))
            intervals = intervals_for_export(state, info)
            expected = source_positions(intervals, info.frames, info.fps, 1., "linear")
            self.assertFalse(np.array_equal(expected, source_positions(intervals, info.frames, info.fps)))
            project = {"workflow": "meteor_intervals", "video_path": str(source), "info": asdict(info),
                       "manual_ranges": state["scan"]["manual_ranges"],
                       "intervals": [asdict(item) for item in base_intervals(state, info)]}
            path = base / "timing.json"
            path.write_text(json.dumps(project), encoding="utf-8")
            legacy = interval_plan({"project_path": str(path)})
            self.assertFalse(any(item["kind"] == "buffer" for item in legacy["intervals"]))
            project.update(qt_buffer_seconds=1., qt_buffer_overrides=state["buffer_overrides"],
                           qt_interval_speeds=state["interval_speeds"], transition_curve="linear",
                           qt_retime_profiles=state["retime_profiles"])
            path.write_text(json.dumps(project), encoding="utf-8")
            restored = interval_plan({"project_path": str(path)})
            self.assertEqual(restored["intervals"], [item.to_dict() for item in intervals])
            self.assertEqual(restored["retimed_frames"], len(expected))
            output = render_video(source, base / "retimed.mp4", info, [], 1., False, lambda *_: None,
                                  intervals=intervals, transition_curve="linear")
            self.assertEqual(probe_video(output).frames, len(expected))

    def test_static_bright_edge_needs_temporal_light(self):
        background = np.full((180, 320, 3), 12, np.uint8)
        cv2.line(background, (30, 30), (260, 110), (180, 180, 180), 4, cv2.LINE_AA)
        static = background.copy()
        static[120:125, 20:25] += 2
        self.assertEqual(frame_candidates(static, background, 1.0, 0), [])
        meteor = background.copy()
        cv2.line(meteor, (35, 125), (265, 155), (65, 75, 90), 3, cv2.LINE_AA)
        self.assertTrue(frame_candidates(meteor, background, 1.0, 0))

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
