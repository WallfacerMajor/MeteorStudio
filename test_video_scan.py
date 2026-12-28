"""Focused synthetic regressions for the streaming interval detector."""
from __future__ import annotations

import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path

import cv2
import numpy as np

from video_scan import (scan_video, _classify_repeated,
                        _classify_diffuse_repeated, _classify_local_sweeps,
                        _classify_dense_fixed_lights, _classify_slow_tracks,
                        _merge_adjacent, _scan_hybrid)
from video_continuous_track import ContinuousTrackScanner
from video_meteor_core import VideoEvent, VideoInfo
from video_interference import classify_moving_interference
from video_candidate_scoring import rescore_project_data
from video_ground_mask import encode_mask
from video_workflow import initial_interval_project, scan_review, set_candidate_decision


def _scan_gray(frames):
    height, width = frames[0].shape
    info = VideoInfo(width, height, 25., len(frames), len(frames) / 25.)
    with (mock.patch("video_scan.probe_video", return_value=info),
          mock.patch("video_scan._frames", return_value=iter(frames))):
        return scan_video(Path("generated.mov"), 0, lambda *_: None, decode_mode="cpu")[1]


class VideoScanTest(unittest.TestCase):
    def test_real_rescan_applies_ground_mask_and_rescore_reuses_reviewed_events(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ground.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (320, 180))
            self.assertTrue(writer.isOpened())
            try:
                for index in range(55):
                    image = np.full((180, 320, 3), 18, np.uint8)
                    if 10 <= index <= 15 or 35 <= index <= 40:
                        start, y = (10, 40) if index < 25 else (35, 125)
                        phase = index - start
                        cv2.circle(image, (40 + 6*phase, y + 3*phase), 2, (240, 240, 240), -1)
                    writer.write(image)
            finally:
                writer.release()
            original = path.read_bytes()
            _, before, _, _ = scan_review(path, 0, "cpu", lambda *_: None)
            self.assertEqual({event.frame for event in before}, {10, 35})

            ground = np.zeros((180, 320), np.uint8)
            ground[110:] = 255
            exclusion = encode_mask(ground)
            info, after, risks, _ = scan_review(path, 0, "cpu", lambda *_: None,
                                               ground_exclusion=exclusion)
            self.assertEqual({event.frame for event in after}, {10})
            self.assertEqual(after[0].lines, before[0].lines)
            project = initial_interval_project(path, info, after, risks, 100, 0, "cpu", exclusion)
            self.assertEqual(project["ground_exclusion"], exclusion)
            self.assertFalse(project["candidates"][0]["accepted"])
            eased = rescore_project_data({**project, "sensitivity": 1})
            self.assertTrue(eased["candidates"][0]["accepted"])
            self.assertEqual(eased["candidates"][0]["lines"], project["candidates"][0]["lines"])

            set_candidate_decision(eased["candidates"][0], True)
            with mock.patch("video_scan.scan_video", side_effect=AssertionError("rescanned")):
                strict = rescore_project_data({**eased, "sensitivity": 100})
            self.assertTrue(strict["candidates"][0]["accepted"])
            self.assertEqual(strict["candidates"][0]["decision"], "meteor")
            self.assertEqual(strict["ground_exclusion"], exclusion)
            self.assertEqual(path.read_bytes(), original)

    def test_subthreshold_noise_skips_component_search(self):
        for change in (9, 11):
            with self.subTest(change=change):
                frames = [np.full((64, 96), 20, np.uint8) for _ in range(12)]
                frames[4][12, 15] += change
                with mock.patch.object(cv2, "HoughLinesP", side_effect=AssertionError("Hough called")), \
                     mock.patch.object(cv2, "connectedComponentsWithStats",
                                       side_effect=AssertionError("components called")):
                    self.assertEqual(_scan_gray(frames), [])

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
        def hit(rows):
            return [event for event in rows if event.lines and event.score >= 50 and
                    event.category in ('meteor', 'suspected') and
                    abs((event.lines[0][0]+event.lines[0][2])*width/2-258) < 20 and
                    abs((event.lines[0][1]+event.lines[0][3])*height/2-128) < 20]

        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_scan._frames', return_value=iter(frames))):
            _, serial = scan_video(Path('synthetic.mov'), 0, lambda *_: None)
        self.assertEqual(len(hit(serial)), 1)
        evidence = hit(serial)[0].track_lifecycle
        self.assertEqual([row[0] for row in evidence["head_observations"]], [23, 24, 25, 26])

        def segment(_path, _info, _width, _height, start, end,
                    _mode, _cancel, _status, **_options):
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

    def test_sweeping_lights_leave_one_faint_advancing_streak(self):
        frames = []
        for index in range(25):
            image = np.full((540, 960), 18, dtype=np.uint8)
            cv2.ellipse(image, (180 + index * 4, 430), (21, 9),
                        0, 0, 360, 43, -1)
            if 10 <= index <= 14:
                offset = index - 10
                x, y = 305 + 4*offset, 418 + 3*offset
                cv2.line(image, (x, y), (x+3, y+3), 47, 1)
            frames.append(image)
        events = _scan_gray(frames)
        self.assertEqual(len(events), 1)
        track = events[0].track_lifecycle
        self.assertEqual((track["flight_start_frame"], track["flight_end_frame"]), (10, 14))
        self.assertGreater(track["displacement_px"], 19.)

    def test_hybrid_segments_cover_every_frame_and_classify_once(self):
        info = VideoInfo(192, 108, 25, 80, 3.2)
        called, tracked = [], []
        images = []
        for number in range(info.frames):
            image = np.full((108, 192), number, dtype=np.uint8)
            if 38 <= number <= 61:
                phase = number - 38
                cv2.circle(image, (20 + 5*phase, 20 + phase), 2, 225, -1)
            images.append(image)

        def frames(_path, _info, _width, _height, start, end, mode, _cancel, status, **_options):
            called.append((start, end, mode))
            status(mode)
            yield from images[start:end]

        class Tracker(ContinuousTrackScanner):
            def feed(self, frame, image):
                tracked.append((frame, int(image[0, 0])))
                return super().feed(frame, image)

        updates = []
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', side_effect=frames),
              mock.patch('video_scan.ContinuousTrackScanner', Tracker),
              mock.patch('video_scan.classify_moving_interference', wraps=classify_moving_interference) as classify):
            _, result = scan_video(Path('unused.mov'), 0,
                                   lambda percent, message: updates.append((percent, message)),
                                   decode_mode='hybrid')
        self.assertEqual(len(called), 2)
        cpu = next(record for record in called if record[2] == 'cpu')
        nvidia = next(record for record in called if record[2] == 'nvidia')
        self.assertEqual(cpu, (0, None, 'cpu'))
        self.assertEqual(nvidia[1:], (None, 'nvidia'))
        self.assertLessEqual(nvidia[0], 45)
        self.assertCountEqual(tracked, [(i, i) for i in range(50)] +
                              [(i, i) for i in range(nvidia[0], 80)])
        self.assertEqual([(event.frame, event.track_lifecycle["flight_end_frame"])
                          for event in result], [(38, 61)])
        classify.assert_called_once()
        self.assertTrue(any('CPU 解码 + 显卡解码' in message for _, message in updates))
        self.assertEqual(updates[-1], (100., '扫描完成：1 个待审核候选'))

    def test_hybrid_segment_failure_continues_cpu_without_losing_flight_or_glow(self):
        info = VideoInfo(192, 108, 25, 80, 3.2)

        canonical = []
        for index in range(info.frames):
            image = np.full((108, 192), 18, np.uint8)
            if 37 <= index <= 53:
                phase = index - 37
                cv2.circle(image, (25 + 5*phase, 32 + phase), 2, 235, -1)
            if 54 <= index <= 66:
                cv2.circle(image, (105, 48), 1, 95, -1)
            canonical.append(image)

        calls, cpu_read, closed = [], [], []

        def frames(_path, _info, _width, _height, start, end, mode, cancel, status, **options):
            calls.append((start, end, mode))
            status(mode)
            try:
                if mode == 'nvidia':
                    self.assertFalse(options['allow_fallback'])
                    # Produce an actual speculative event, then fail.
                    speculative = np.full((108, 192), 18, np.uint8)
                    for index in range(start, 75):
                        image = speculative.copy()
                        if 56 <= index <= 68:
                            cv2.circle(image, (33 + 4*(index - 56), 80), 2, 240, -1)
                        yield image
                    raise RuntimeError('injected decoder failure')
                for index, image in enumerate(canonical):
                    self.assertFalse(cancel.is_set())
                    cpu_read.append(index)
                    yield image
            finally:
                closed.append(mode)

        updates = []
        with mock.patch('video_scan.probe_video', return_value=info):
            with mock.patch('video_scan._frames', return_value=iter(canonical)):
                _, expected = scan_video(Path('unused.mov'), 0, lambda *_: None, decode_mode='cpu')
            with (mock.patch('video_decode.can_hybrid_decode', return_value=True),
                  mock.patch('video_decode.iter_segment_frames', side_effect=frames),
                  mock.patch('video_scan._frames') as serial):
                _, result = scan_video(Path('unused.mov'), 0,
                                       lambda percent, message: updates.append((percent, message)),
                                       decode_mode='hybrid')
        serial.assert_not_called()
        self.assertCountEqual(calls, [(0, None, 'cpu'), (0, None, 'nvidia')])
        self.assertCountEqual(closed, ['cpu', 'nvidia'])
        self.assertEqual(cpu_read, list(range(info.frames)))
        self.assertEqual(len(expected), 1)
        self.assertEqual(expected[0].track_lifecycle['flight_end_frame'], 53)
        self.assertGreaterEqual(expected[0].last_frame, 66)
        self.assertEqual(vars(result[0]), vars(expected[0]))
        self.assertTrue(any('继续 CPU 分析' in message and 'injected decoder failure' in message
                            for _, message in updates))

    def test_hybrid_rejects_bad_overlap_or_short_tail(self):
        info = VideoInfo(640, 360, 25, 80, 3.2)
        for defect, message in (('first_seam_frame', '接缝画面不一致'),
                                ('last_seam_frame', '接缝画面不一致'),
                                ('offset', '接缝画面不一致'),
                                ('tail', '末段帧数与视频时长不符')):
            with self.subTest(defect=defect):
                cpu_read = []

                def frames(_path, _info, _width, _height, start, end,
                           mode, _cancel, _status, **_options):
                    stop = 70 if mode == 'nvidia' and defect == 'tail' else 80
                    for number in range(start, stop if end is None else end):
                        if mode == 'cpu':
                            cpu_read.append(number)
                        changed = (mode == 'nvidia' and
                                   (defect == 'offset'
                                    or defect == 'first_seam_frame' and number == 45
                                    or defect == 'last_seam_frame' and number == 49))
                        value = number + int(changed)
                        yield np.full((8, 8), value, dtype=np.uint8)

                updates = []
                with (mock.patch('video_decode.can_hybrid_decode', return_value=True),
                      mock.patch('video_decode.iter_segment_frames', side_effect=frames)):
                    result = _scan_hybrid(Path('unused.mov'), info, 640, 360, 0, 25,
                                          lambda _, text: updates.append(text), None)
                self.assertEqual(result, [])
                self.assertEqual(cpu_read, list(range(info.frames)))
                self.assertTrue(any(message in text and '继续 CPU 分析' in text for text in updates))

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

    def test_hybrid_callback_failure_closes_both_decoders_without_retry(self):
        info = VideoInfo(32, 18, 25, 80, 3.2)
        image = np.zeros((info.height, info.width), dtype=np.uint8)
        closed = []

        def frames(_path, _info, _width, _height, start, end, mode, cancel, status, **_options):
            try:
                status(mode)
                for _ in range(start, info.frames):
                    if cancel.is_set():
                        return
                    yield image
            finally:
                closed.append(mode)

        def progress(_percent, message):
            if '分析视频' in message:
                raise LookupError('progress error')

        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=True),
              mock.patch('video_decode.iter_segment_frames', side_effect=frames),
              mock.patch('video_scan._frames') as serial):
            with self.assertRaisesRegex(LookupError, 'progress error'):
                scan_video(Path('unused.mov'), 0, progress, decode_mode='hybrid')
        serial.assert_not_called()
        self.assertCountEqual(closed, ['cpu', 'nvidia'])

    def test_unavailable_hybrid_decodes_once_with_cpu(self):
        info = VideoInfo(32, 18, 25, 80, 3.2)
        images = [np.zeros((info.height, info.width), dtype=np.uint8)] * info.frames
        updates = []
        with (mock.patch('video_scan.probe_video', return_value=info),
              mock.patch('video_decode.can_hybrid_decode', return_value=False),
              mock.patch('video_decode.iter_segment_frames') as segment,
              mock.patch('video_scan._frames', return_value=iter(images)) as serial):
            _, events = scan_video(Path('unused.mov'), 0,
                                   lambda _, message: updates.append(message), decode_mode='hybrid')
        serial.assert_called_once()
        self.assertEqual(serial.call_args.kwargs['decode_mode'], 'cpu')
        segment.assert_not_called()
        self.assertEqual(events, [])
        self.assertTrue(any('显卡并行解码不可用' in message for message in updates))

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

    def test_broad_moving_glare_and_periodic_fixed_light_are_not_candidates(self):
        frames = []
        for index in range(60):
            image = np.full((540, 960), 18, dtype=np.uint8)
            cv2.ellipse(image, (100 + index, 430), (18, 8), 0, 0, 360, 42, -1)
            if index % 17 < 5:
                cv2.circle(image, (465, 247), 3, 112, -1)
            frames.append(image)
        self.assertEqual(_scan_gray(frames), [])
        # A narrow moving head crossing the lit patch still has actual local
        # contrast in the source and a continuous spatial sequence.
        for frame in range(17, 26):
            step = frame - 17
            cv2.circle(frames[frame], (104 + 5*step, 418 + 3*step), 2, 97, -1)
        events = _scan_gray(frames)
        self.assertEqual(len(events), 1)
        track = events[0].track_lifecycle
        self.assertEqual((track["flight_start_frame"], track["flight_end_frame"]), (17, 25))

    def test_isolated_diagonal_streak_without_motion_is_not_a_candidate(self):
        frames = [np.full((540, 960), 18, dtype=np.uint8) for _ in range(25)]
        cv2.line(frames[7], (390, 180), (404, 194), 54, 1)
        self.assertEqual(_scan_gray(frames), [])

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
        self.assertEqual([(item.frame, item.last_frame) for item in merged],
                         [(7500, 7545), (7550, 7570)])
        self.assertIs(merged[0], fireballs[0])
        self.assertIs(merged[1], fireballs[2])

    def test_adjacent_three_piece_straight_fireball_merges(self):
        segments = []
        for frame, line in ((7500, [80, 80, 110, 95]),
                            (7525, [112, 96, 142, 111]),
                            (7550, [144, 112, 174, 127])):
            normalized = [value / scale for value, scale in zip(line, (960, 540, 960, 540))]
            event = VideoEvent(frame=frame, score=95, lines=[normalized], accepted=True)
            event.category, event.reason, event.last_frame = 'meteor', '', frame + 20
            segments.append(event)
        merged = _merge_adjacent(segments, 25, 960, 540)
        self.assertEqual([(item.frame, item.last_frame) for item in merged], [(7500, 7570)])
        self.assertGreaterEqual(len(merged[0].lines), 3)

    def test_short_streak_keeps_motion_and_rejects_flash(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'streak.avi'
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 25, (640, 360))
            self.assertTrue(writer.isOpened())
            rng = np.random.default_rng(34)
            base = rng.integers(1, 4, (360, 640, 3), dtype=np.uint8)
            for index in range(80):
                image = base.copy()
                if 25 <= index <= 29:
                    step = index - 25
                    cv2.circle(image, (200 + 6*step, 50 + 3*step), 2, (65, 65, 65), -1)
                if index == 50:
                    image += 35
                writer.write(image)
            writer.release()
            updates = []
            with mock.patch('video_scan.classify_moving_interference', wraps=classify_moving_interference) as stage:
                info, events = scan_video(path, 0, lambda percent, message: updates.append(percent))
                stage.assert_called_once()
            self.assertEqual(info.frames, 80)
            self.assertEqual(len(events), 1)
            trail, = events
            self.assertEqual(trail.category, 'meteor')
            self.assertEqual((trail.frame, trail.track_lifecycle["flight_end_frame"]), (25, 29))
            self.assertGreater(trail.duration_s, 0)
            self.assertGreater(trail.detected_brightness, 0)
            self.assertGreater(trail.length_px, 0)
            self.assertIsInstance(trail.review_priority, float)
            self.assertTrue(trail.review_reason)
            self.assertEqual(updates[-1], 100.)


if __name__ == '__main__':
    unittest.main()
