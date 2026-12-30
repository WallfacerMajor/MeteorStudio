"""Focused R39 local timing, fixed-light protection and group persistence."""
from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from threading import Barrier, Event
from unittest.mock import PropertyMock, patch

import cv2
import numpy as np

from video_candidate_scoring import candidate_meteor_ranges, rebuild_intervals
from video_intervals import group_visible_candidates, partition_intervals
from video_review_windows import ReviewWindowCursor
from video_timing_refine import refine_project_video_timing


class _Capture:
    def __init__(self, frames):
        self.frames = frames
        self.index = 0
        self.released = False
        self.seeks = []
        self.grabs = 0

    def isOpened(self):
        return True

    def getBackendName(self):
        return "FFMPEG"

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        self.index = int(value)
        self.seeks.append(self.index)
        return True

    def get(self, prop):
        return self.index if prop == cv2.CAP_PROP_POS_FRAMES else 0

    def grab(self):
        self.grabs += 1
        self.index += 1
        return True

    def read(self, output=None):
        if self.index >= len(self.frames):
            return False, None
        frame = self.frames[self.index]
        self.index += 1
        if output is None:
            return True, frame.copy()
        np.copyto(output, frame)
        return True, output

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


def _disjoint_project(path):
    project, frames = _project(path)
    first = dict(project["candidates"][0], frame=23, last_frame=24)
    second = dict(first, frame=73, last_frame=74)
    project["candidates"] = [first, second]
    project["info"].update(frames=110, duration=4.4)
    project["intervals"] = [vars(item) for item in partition_intervals([(23, 25), (73, 75)], 110, 25)]
    return project, [frames[0]] * 10 + frames + frames


class TimingRefineTests(unittest.TestCase):
    def test_disjoint_crops_profile_concurrently_and_keep_the_same_order_and_pixels(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _disjoint_project(source)
            overlap = Barrier(2)
            threads_used = []

            def decode(_decoder, _path, jobs, _end, _info, _cancel, *, threads=None):
                if threads is not None:
                    threads_used.append(threads)
                    overlap.wait(timeout=2)
                crops = {}
                for job in jobs:
                    x0, y0, x1, y1 = job.box
                    crops[job.index] = [frame[y0:y1, x0:x1, 0].copy() for frame in frames[job.first:job.stop]]
                return crops

            with (patch("video_timing_refine.cv2.VideoCapture", side_effect=lambda *_: _Capture(frames)),
                  patch("video_timing_refine._crop_decoder", return_value=("ffmpeg", 1)),
                  patch("video_timing_refine._decode_crop_group", side_effect=decode),
                  patch("video_timing_refine.os.cpu_count", return_value=16)):
                serial, serial_report = refine_project_video_timing(project, source, max_workers=1)
                concurrent, report = refine_project_video_timing(project, source, max_workers=2)

            self.assertEqual(concurrent, serial)
            self.assertEqual(report["updates"], serial_report["updates"])
            self.assertEqual(report["skipped"], serial_report["skipped"])
            self.assertEqual((report["decode_workers"], report["decode_mode"], report["window_groups"]), (2, "crop", 2))
            self.assertEqual(threads_used, [6, 6])
            self.assertEqual([row["frame"] for row in project["candidates"]], [23, 73])

    def test_independent_seek_captures_and_cancel_keep_the_project_unchanged(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _disjoint_project(source)
            original = copy.deepcopy(project)
            captures = []

            def open_capture(*args):
                fresh = _Capture(frames)
                captures.append((fresh, args))
                return fresh

            with (patch("video_timing_refine.cv2.VideoCapture", side_effect=open_capture),
                  patch.object(ReviewWindowCursor, "may_reuse", new_callable=PropertyMock, return_value=False),
                  patch.object(ReviewWindowCursor, "can_reuse", return_value=False),
                  patch("video_timing_refine._standard_crop_info", return_value=("ffmpeg", 1)),
                  patch("video_timing_refine.os.cpu_count", return_value=12)):
                serial, _ = refine_project_video_timing(project, source, max_workers=1)
                concurrent, report = refine_project_video_timing(project, source, max_workers=2)
                self.assertEqual(concurrent, serial)
                self.assertEqual((report["decode_workers"], report["decode_mode"]), (2, "seek"))
                private = [(capture, args) for capture, args in captures if len(args) == 3]
                self.assertEqual(len(private), 2)
                self.assertEqual([args[2] for _, args in private], [[cv2.CAP_PROP_N_THREADS, 5]] * 2)
                self.assertEqual(sorted(capture.seeks for capture, _ in private), [[3], [53]])

                cancel = Event()
                with self.assertRaisesRegex(RuntimeError, "已取消"):
                    refine_project_video_timing(project, source, lambda *_: cancel.set(), cancel, max_workers=2)
                self.assertEqual(project, original)
            self.assertTrue(all(capture.released for capture, _ in captures))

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
            with patch("video_timing_refine.cv2.VideoCapture", return_value=_Capture([])):
                repeated, second_report = refine_project_video_timing(refined, source)
            self.assertEqual(repeated, refined)
            self.assertEqual(second_report["decoded_frames"], 0)
            self.assertEqual(second_report["skipped"], [{"index": 0, "reason": "already refined"}])

    def test_adjacent_review_windows_avoid_seek_and_keep_profile_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _project(source)
            project["candidates"].append(dict(project["candidates"][0], frame=58, last_frame=59))
            project["info"]["frames"] = 100
            project["intervals"] = [vars(value) for value in partition_intervals([(13, 15), (58, 60)], 100, 25)]
            frames += [np.zeros_like(frames[0]) for _ in range(50)]
            results = []
            for verified, fail_grab in ((False, False), (True, False), (True, True)):
                with self.subTest(verified=verified, fail_grab=fail_grab):
                    backend = _Capture(frames)
                    if fail_grab:
                        backend.grab = lambda: False
                    with patch("video_timing_refine.cv2.VideoCapture", return_value=backend), patch(
                            "video_review_windows.verified_sequential_keyframes",
                            return_value=(0,) if verified else None):
                        results.append(refine_project_video_timing(project, source))
                    reused = verified and not fail_grab
                    expected_seeks = [] if reused else ([38] if verified else [0, 38])
                    self.assertEqual(backend.seeks, expected_seeks)
                    self.assertEqual(backend.grabs, 3 if reused else 0)
            self.assertEqual(results, [results[0]] * 3)

    def test_forward_skip_stops_when_seek_has_a_later_keyframe(self):
        from video_meteor_core import VideoInfo
        from video_review_windows import ReviewWindowCursor

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            first = _Capture([])
            with patch("video_review_windows.verified_sequential_keyframes", return_value=(0, 100)):
                cursor = ReviewWindowCursor(first, source, VideoInfo(320, 180, 25, 250, 10))
                self.assertTrue(cursor.advance_to(60))
                self.assertFalse(cursor.advance_to(125))
                self.assertEqual(first.grabs, 60)
                self.assertTrue(cursor.seek(125))
                self.assertTrue(cursor.advance_to(156))
                self.assertEqual(first.grabs, 91)
                self.assertEqual(first.seeks, [125])

    def test_incomplete_ffmpeg_crop_retries_entire_group(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, frames = _project(source)
            baseline = _Capture(frames)
            with patch("video_timing_refine.cv2.VideoCapture", return_value=baseline), patch(
                    "video_timing_refine._crop_decoder", return_value=None):
                expected = refine_project_video_timing(project, source)

            def incomplete(command, width, height, _cancel):
                self.assertIn("select='between(pts,0,17408)'", command[command.index("-vf") + 1])
                yield np.zeros((height, width), np.uint8)

            fallback = _Capture(frames)
            with patch("video_timing_refine.cv2.VideoCapture", return_value=fallback), patch(
                    "video_timing_refine._crop_decoder", return_value=("ffmpeg", 512)), patch(
                    "video_decode._ffmpeg_frames", side_effect=incomplete) as crop:
                actual = refine_project_video_timing(project, source)
            self.assertEqual(crop.call_count, 1)
            self.assertEqual(actual, expected)

    def test_manual_range_overlap_remains_protected(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.mp4"
            source.touch()
            project, _ = _project(source)
            project["manual_ranges"] = [(12, 16)]
            project["intervals"] = [vars(value) for value in partition_intervals([(12, 16)], 50, 25)]
            project["intervals"][1]["peak"] = .5
            with patch("video_timing_refine.cv2.VideoCapture", return_value=_Capture([])):
                refined, report = refine_project_video_timing(project, source)
            self.assertEqual(refined, project)
            self.assertEqual(report["decoded_frames"], 0)
            self.assertEqual(report["skipped"], [{"index": 0, "reason": "manual overlap"}])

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
