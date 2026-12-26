"""Focused synthetic regressions for the streaming interval detector."""
from __future__ import annotations

import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np

from video_scan import (scan_video, _stack_events, _classify_repeated,
                        _classify_diffuse_repeated, _classify_local_sweeps,
                        _classify_dense_fixed_lights, _classify_slow_tracks,
                        _merge_adjacent, _scan_hybrid)
from video_meteor import VideoEvent, VideoInfo
from video_interference import classify_moving_interference


class VideoScanTest(unittest.TestCase):
    def test_empty_temporal_window_skips_detection_only_below_both_thresholds(self):
        info = VideoInfo(96, 64, 12, 24, 2.)
        for weak, bright, change in ((11, 14, 11), (14, 9, 9)):
            with self.subTest(weak=weak, bright=bright):
                frames = [np.full((64, 96), 20, np.uint8) for _ in range(12)]
                frames[4][12, 15] += change
                with mock.patch.object(cv2, "HoughLinesP", side_effect=AssertionError("Hough called")), \
                     mock.patch.object(cv2, "connectedComponentsWithStats",
                                       side_effect=AssertionError("components called")):
                    self.assertEqual(_stack_events(frames, 0, info, 0, weak, bright), [])

    def test_dense_fixed_light_keeps_fast_streak_crossing_same_spot(self):
        width, height, fps = 640, 360, 25
        lamp = []
        for index in range(35):
            x, y = 210 + index % 3, 174 + index % 2
            event = VideoEvent(frame=index * fps * 3, score=80,
                               lines=[[(x-8)/width, y/height,
                                       (x+8)/width, y/height]], accepted=False)
            event.category, event.reason = 'ground', 'repeated lamp'
            lamp.append(event)
        escaped = VideoEvent(frame=13*fps, score=72,
                             lines=[[202/width, 176/height,
                                     224/width, 176/height]], accepted=True)
        escaped.category, escaped.reason = 'meteor', ''
        escaped.axis_direction, escaped.axis_strength = .3, 14.
        crossing = VideoEvent(frame=14*fps, score=77,
                              lines=[[175/width, 150/height,
                                      245/width, 195/height]], accepted=True)
        crossing.category, crossing.reason = 'meteor', ''
        crossing.axis_direction, crossing.axis_strength = .99, 30.
        _classify_dense_fixed_lights(lamp + [escaped, crossing], fps, width, height)
        self.assertEqual(escaped.category, 'ground')
        self.assertFalse(escaped.accepted)
        self.assertEqual(crossing.category, 'meteor')
        self.assertTrue(crossing.accepted)

    def test_faint_trace_crossing_second_and_hybrid_split_without_noise_hits(self):
        width, height = 640, 360
        info = VideoInfo(width, height, 25, 75, 3.)
        base = np.full((height, width), 18, dtype=np.uint8)
        frames = [base.copy() for _ in range(75)]
        for frame, x, y in ((23, 250, 120), (24, 254, 124),
                            (25, 258, 128), (26, 262, 132)):
            cv2.line(frames[frame], (x, y), (x+3, y+3), 46, 1)
        self.assertEqual(_stack_events(frames[:25], 0, info, 0) +
                         _stack_events(frames[25:], 25, info, 0), [])

        def hit(rows):
            return [event for event in rows if event.lines and event.score >= 50 and
                    event.category in ('meteor', 'suspected') and
                    abs((event.lines[0][0]+event.lines[0][2])*width/2-258) < 20 and
                    abs((event.lines[0][1]+event.lines[0][3])*height/2-128) < 20]

        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_scan._frames', return_value=iter(frames))):
            _, serial = scan_video(Path('synthetic.mov'), 0, lambda *_: None)
        self.assertEqual(len(hit(serial)), 1)

        def segment(_path, _info, _width, _height, start, end,
                    _mode, _cancel, _status):
            yield from frames[start:75 if end is None else end]

        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', side_effect=segment)):
            _, hybrid = scan_video(Path('synthetic.mov'), 0, lambda *_: None,
                                   decode_mode='hybrid')
        self.assertEqual([(e.frame, e.score, e.category, e.lines) for e in serial],
                         [(e.frame, e.score, e.category, e.lines) for e in hybrid])

        rng = np.random.default_rng(42)
        noise = [rng.integers(18, 22, (height, width), dtype=np.uint8)
                 for _ in range(75)]
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_scan._frames', return_value=iter(noise))):
            _, noise_events = scan_video(Path('noise.mov'), 0, lambda *_: None)
        self.assertFalse(noise_events)

    def test_sweeping_lights_and_one_frame_faint_diagonal_coexist(self):
        width, height, fps = 960, 540, 25
        frames = []
        for index in range(fps):
            image = np.full((height, width), 18, dtype=np.uint8)
            cv2.ellipse(image, (180 + index * 4, 430), (21, 9),
                        0, 0, 360, 43, -1)
            if index == 10:
                cv2.line(image, (305, 418), (320, 432), 53, 1)
            frames.append(image)
        events = _stack_events(frames, 0,
                               VideoInfo(width, height, fps, fps, 1.), 0)
        _classify_local_sweeps(events, fps, width, height)
        lamp, meteor = [], []
        for event in events:
            line = event.lines[0]
            cx, cy = (line[0]+line[2])*width/2, (line[1]+line[3])*height/2
            if 160 <= cx <= 285 and 410 <= cy <= 445:
                lamp.append(event)
            if 300 <= cx <= 325 and 415 <= cy <= 435:
                meteor.append(event)
        self.assertGreaterEqual(len(lamp), 3)
        self.assertTrue(all(event.category == 'ground' for event in lamp))
        self.assertTrue(any(event.category in ('meteor', 'suspected') and event.score >= 50
                            for event in meteor))

    def test_hybrid_segments_cover_every_frame_and_classify_once(self):
        info = VideoInfo(640, 360, 25, 80, 3.2)
        called = []
        windows = []

        def frames(_path, _info, _width, _height, start_frame, end_frame,
                   mode, _cancel_event, _status):
            called.append((start_frame, end_frame, mode))
            for number in range(start_frame, 80 if end_frame is None else end_frame):
                yield np.full((8, 8), number, dtype=np.uint8)

        def events(images, first, _info, _ignored, **_options):
            windows.append((first, images[0][0, 0], len(images)))
            if _options:
                return []
            result = VideoEvent(frame=first, score=60, accepted=True)
            result.category, result.reason = 'meteor', 'test'
            return [result]

        updates = []
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', side_effect=frames),
              mock.patch('video_scan._stack_events', side_effect=events),
              mock.patch('video_scan.classify_moving_interference', side_effect=lambda rows, *_: rows) as classify):
            _, result = scan_video(Path('unused.mov'), 0,
                                   lambda percent, message: updates.append((percent, message)),
                                   decode_mode='hybrid')
        self.assertEqual(sorted(called), [(0, 50, 'cpu'), (45, None, 'nvidia')])
        self.assertEqual(sorted(row for row in windows if row[2] != 8),
                         [(0, 0, 25), (25, 25, 25), (50, 50, 25), (75, 75, 5)])
        self.assertEqual(sorted(row[0] for row in windows if row[2] == 8),
                         [21, 46, 71])
        self.assertEqual([event.frame for event in result], [0, 25, 50, 75])
        classify.assert_called_once()
        self.assertEqual(updates[-1][0], 100.)

    def test_hybrid_segment_failure_discards_partial_events_and_uses_cpu(self):
        info = VideoInfo(640, 360, 25, 80, 3.2)

        def frames(_path, _info, _width, _height, start_frame, end_frame,
                   mode, _cancel_event, _status):
            if mode == 'nvidia':
                yield np.full((8, 8), start_frame, dtype=np.uint8)
                raise RuntimeError('injected decoder failure')
            for number in range(start_frame, 80 if end_frame is None else end_frame):
                yield np.full((8, 8), number, dtype=np.uint8)

        def events(_images, first, _info, _ignored, **_options):
            if _options:
                return []
            result = VideoEvent(frame=first, score=60, accepted=True)
            result.category, result.reason = 'meteor', 'test'
            return [result]

        updates = []
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', side_effect=frames),
              mock.patch('video_scan._frames', return_value=(np.full((8, 8), n, np.uint8)
                                                              for n in range(80))) as serial,
              mock.patch('video_scan._stack_events', side_effect=events),
              mock.patch('video_scan.classify_moving_interference', side_effect=lambda rows, *_: rows)):
            _, result = scan_video(Path('unused.mov'), 0,
                                   lambda percent, message: updates.append((percent, message)),
                                   decode_mode='hybrid')
        serial.assert_called_once()
        self.assertEqual([event.frame for event in result], [0, 25, 50, 75])
        self.assertTrue(any('改用 CPU 重扫' in message for _, message in updates))

    def test_hybrid_rejects_bad_overlap_or_short_tail(self):
        info = VideoInfo(640, 360, 25, 80, 3.2)
        for defect, message in (('overlap', '接缝画面不一致'),
                                ('tail', '末段帧数与视频时长不符')):
            with self.subTest(defect=defect):
                def frames(_path, _info, _width, _height, start, end,
                           mode, _cancel, _status):
                    stop = 70 if mode == 'nvidia' and defect == 'tail' else 80
                    for number in range(start, stop if end is None else end):
                        value = number + (1 if mode == 'nvidia' and defect == 'overlap'
                                          and number == start else 0)
                        yield np.full((8, 8), value, dtype=np.uint8)

                updates = []
                with (mock.patch('video_decode.can_hybrid_decode', return_value=True),
                      mock.patch('video_decode.iter_segment_frames', side_effect=frames),
                      mock.patch('video_scan._stack_events', return_value=[])):
                    result = _scan_hybrid(Path('unused.mov'), info, 640, 360, 0, 25,
                                          lambda _, text: updates.append(text), None)
                self.assertIsNone(result)
                self.assertTrue(any(message in text for text in updates))

    def test_hybrid_cancellation_does_not_restart(self):
        info = VideoInfo(640, 360, 25, 80, 3.2)
        cancel = threading.Event()
        cancel.set()
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', return_value=iter(())),
              mock.patch('video_scan._frames') as serial):
            with self.assertRaisesRegex(RuntimeError, '扫描已取消'):
                scan_video(Path('unused.mov'), 0, lambda *_: None,
                           cancel_event=cancel, decode_mode='hybrid')
        serial.assert_not_called()

    def test_repeated_diffuse_light_preserves_short_coherent_streak(self):
        width, height, fps = 960, 540, 25
        events = []
        for index in range(7):
            event = VideoEvent(frame=index * 100, score=60,
                               lines=[[400/width, 355/height,
                                       421/width, 366/height]], accepted=False)
            event.category, event.reason = 'suspected', ''
            event.ridge_ratio = 1.3
            events.append(event)
        streak = VideoEvent(frame=295, score=51,
                            lines=[[406/width, 360/height,
                                    395/width, 372/height]], accepted=False)
        streak.category, streak.reason = 'suspected', ''
        streak.ridge_ratio = 1.5
        streak.axis_support = .8
        streak.axis_direction = .84
        streak.axis_span = 5
        streak.axis_strength = 12.5
        events.append(streak)
        _classify_diffuse_repeated(events, fps, width, height)
        self.assertTrue(all(item.category == 'ground' for item in events[:-1]))
        self.assertEqual(streak.category, 'suspected')
        self.assertGreaterEqual(streak.score, 50)

    def test_short_faint_ridge_and_broad_moving_glare(self):
        width, height, fps = 960, 540, 25
        base = np.full((height, width), 18, dtype=np.uint8)
        frames = []
        for index in range(fps):
            image = base.copy()
            cv2.ellipse(image, (100 + index, 430), (18, 8), 0, 0, 360, 42, -1)
            if index == 9:
                cv2.line(image, (465, 247), (461, 259), 55, 1)
            frames.append(image)
        info = VideoInfo(width, height, fps, fps, 1.)
        events = _stack_events(frames, 0, info, 0)
        self.assertTrue(any(450 < (event.lines[0][0] + event.lines[0][2]) * 480 < 480
                            and 240 < (event.lines[0][1] + event.lines[0][3]) * 270 < 270
                            and event.score >= 50 for event in events if event.lines))
        self.assertTrue(all(event.category == 'ground' for event in events if event.lines
                            and 80 < (event.lines[0][0] + event.lines[0][2]) * 480 < 150))

    def test_diagonal_square_box_single_frame_uses_component_pca(self):
        width, height, fps = 960, 540, 25
        frames = [np.full((height, width), 18, dtype=np.uint8) for _ in range(fps)]
        cv2.line(frames[7], (390, 180), (404, 194), 54, 1)
        with mock.patch('video_scan.cv2.HoughLinesP', return_value=None):
            events = _stack_events(frames, 0, VideoInfo(width, height, fps, fps, 1.), 0)
        self.assertTrue(any(abs((event.lines[0][0] + event.lines[0][2]) * 480 - 397) < 4
                            and abs((event.lines[0][1] + event.lines[0][3]) * 270 - 187) < 4
                            and event.score >= 50 for event in events if event.lines))

    def test_recurrent_fixed_light_does_not_hide_one_off_short_streak(self):
        repeated = []
        for index in range(8):
            event = VideoEvent(frame=index * 100, score=70,
                               lines=[[(30 + index % 3) / 960, 457 / 540,
                                       (45 + index % 3) / 960, 459 / 540]], accepted=False)
            event.category, event.reason = 'suspected', ''
            repeated.append(event)
        transient = VideoEvent(frame=200, score=54,
                               lines=[[428/960, 365/540, 447/960, 368/540]], accepted=False)
        transient.category, transient.reason = 'suspected', ''
        _classify_repeated(repeated + [transient], 960, 540)
        self.assertTrue(all(item.category == 'ground' for item in repeated))
        self.assertEqual(transient.category, 'suspected')
        fast = VideoEvent(frame=250, score=90,
                          lines=[[20/960, 450/540, 72/960, 430/540]], accepted=True)
        fast.category, fast.reason = 'meteor', ''
        _classify_repeated(repeated + [fast], 960, 540)
        self.assertEqual(fast.category, 'meteor')

    def test_long_lived_slow_track_and_cross_window_fireball(self):
        aircraft = []
        for step in range(5):
            event = VideoEvent(frame=step * 25, score=80,
                               lines=[[(10 + step * 10) / 960, 100 / 540,
                                       (20 + step * 10) / 960, 102 / 540]], accepted=True)
            event.category, event.reason, event.last_frame = 'meteor', '', event.frame + 2
            aircraft.append(event)
        _classify_slow_tracks(aircraft, 25, 960, 540)
        self.assertTrue(all(item.category == 'aircraft' and not item.accepted for item in aircraft))
        satellite = []
        for step in range(5):
            event = VideoEvent(frame=step * 25, score=55,
                               lines=[[(100 + step * 7)/960, 90/540,
                                       (112 + step * 7)/960, 91/540]], accepted=False)
            event.category, event.reason, event.last_frame = 'suspected', '', event.frame + 2
            satellite.append(event)
        _classify_slow_tracks(satellite, 25, 960, 540)
        self.assertTrue(all(item.category == 'satellite' and not item.accepted for item in satellite))
        fireballs = []
        for frame, line in ((7500, [189, 355, 199, 330]),
                            (7525, [164, 422, 193, 354]),
                            (7550, [151, 393, 167, 419])):
            event = VideoEvent(frame=frame, score=95,
                               lines=[[line[0]/960,line[1]/540,line[2]/960,line[3]/540]], accepted=True)
            event.category, event.reason, event.last_frame = 'meteor', '', frame + 20
            fireballs.append(event)
        _classify_slow_tracks(fireballs, 25, 960, 540)
        self.assertTrue(all(item.category == 'meteor' for item in fireballs))
        merged = _merge_adjacent(fireballs, 25, 960, 540)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].last_frame, 7570)

    def test_short_streak_and_flash_review(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'streak.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (640, 360))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(34)
            base = rng.integers(1, 4, (360, 640, 3), dtype=np.uint8)
            for index in range(80):
                image = base.copy()
                if 25 <= index <= 27:
                    cv2.line(image, (200 + index - 25, 50), (270 + index - 25, 86), (65, 65, 65), 2)
                if index == 50:
                    image += 35
                writer.write(image)
            writer.release()
            updates = []
            with mock.patch('video_scan.classify_moving_interference', wraps=classify_moving_interference) as stage:
                info, events = scan_video(path, 0, lambda percent, message: updates.append(percent))
                stage.assert_called_once()
            self.assertEqual(info.frames, 80)
            self.assertTrue(any(24 <= item.frame <= 28 and item.category == 'meteor' for item in events),
                            [(item.frame, item.category, item.score) for item in events])
            self.assertTrue(any(49 <= item.frame <= 51 and item.category == 'flash' for item in events))
            trail = next(item for item in events if 24 <= item.frame <= 28 and item.category == 'meteor')
            self.assertGreater(trail.duration_s, 0)
            self.assertGreater(trail.detected_brightness, 0)
            self.assertGreater(trail.length_px, 0)
            self.assertIsInstance(trail.review_priority, float)
            self.assertTrue(trail.review_reason)
            self.assertEqual(updates[-1], 100.)


if __name__ == '__main__':
    unittest.main()
