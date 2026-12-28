"""Focused pure-retime frame equivalence, skipping and cancellation tests."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import video_meteor_core
from video_intervals import VideoInterval, source_positions
from video_meteor_core import (EventClip, EventSettings, ResidualLayer, VideoInfo,
                          VideoEvent, VideoStroke, prepare_layers, probe_video,
                          render_video, persistent_clip_layer, retained_clip_samples,
                          same_clip_frame, same_screen_frame, same_screen_schedule)


class _Frames:
    def __init__(self, frames):
        self.frames = frames
        self.next_index = 0
        self.read_count = 0
        self.grab_count = 0
        self.released = False

    def read(self):
        if self.next_index >= len(self.frames):
            return False, None
        frame = self.frames[self.next_index]
        self.next_index += 1
        self.read_count += 1
        return True, frame.copy()

    def grab(self):
        if self.next_index >= len(self.frames):
            return False
        self.next_index += 1
        self.grab_count += 1
        return True

    def release(self):
        self.released = True


class _Bytes(io.BytesIO):
    def close(self):
        pass


class _Encoder:
    def __init__(self):
        self.stdin = _Bytes()

    def wait(self):
        return 0


class RenderFastTests(unittest.TestCase):
    def test_moving_same_screen_seeks_once_then_reads_only_background_excerpt(self):
        class CountingCapture:
            def __init__(self):
                self.next_index = 0
                self.seeks = []
                self.grab_count = 0
                self.read_count = 0
                self.released = False

            def set(self, prop, value):
                self.seeks.append((prop, value))
                self.next_index = int(value)
                return True

            def get(self, prop):
                self.asserted_prop = prop
                return self.next_index

            def grab(self):
                self.grab_count += 1
                self.next_index += 1
                return True

            def read(self):
                frame = np.full((4, 6, 3), self.next_index % 256, np.uint8)
                self.next_index += 1
                self.read_count += 1
                return True, frame

            def release(self):
                self.released = True

        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        zero = np.zeros((1, 1, 3), np.float32)
        base = EventClip(52660, [ResidualLayer(52660, 0, 0, 1, 1, zero, settings)], settings)
        overlay = EventClip(52662, [ResidualLayer(52662, 0, 0, 1, 1, zero, settings)], settings)
        capture, encoder = CountingCapture(), _Encoder()
        info = VideoInfo(6, 4, 25.0, 53000, 53000 / 25, 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                         info, [base, overlay], 1, False, lambda *_: None,
                         same_screen=True, base_clip_frame=52660,
                         base_source_bounds=(52657, 52667))
        observed = np.frombuffer(encoder.stdin.getvalue(), np.uint8).reshape(-1, 4, 6, 3)
        self.assertEqual(capture.seeks, [(cv2.CAP_PROP_POS_FRAMES, 52657)])
        self.assertEqual(capture.read_count, 10)
        self.assertEqual(capture.grab_count, 0)
        self.assertTrue(capture.released)
        np.testing.assert_array_equal(observed[:, 2, 3, 0],
                                      np.arange(52657, 52667, dtype=np.uint32) % 256)

    def test_cached_layer_reader_matches_random_seek_at_boundaries_and_reverse(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
            for index in range(12):
                frame = np.full((48, 64, 3), (index * 13, index * 5, index * 9), np.uint8)
                writer.write(frame)
            writer.release()
            reader = video_meteor_core._CachedFrameReader(source, capacity=3)
            try:
                for index in (0, 1, 2, 1, 6, 11, 10, 0):
                    np.testing.assert_array_equal(reader.read(index),
                                                  video_meteor_core.read_video_frame(source, index))
            finally:
                reader.close()
            self.assertFalse(reader.capture.isOpened())

    def test_dynamic_fast_interval_skips_unused_frames_and_preserves_overlap(self):
        frames = [np.full((4, 6, 3), 30 + index * 5, np.uint8) for index in range(16)]
        original = [frame.copy() for frame in frames]
        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        clips = [EventClip(4, [ResidualLayer(4, 1, 1, 3, 3,
                         np.full((2, 2, 3), value, np.float32), settings)], settings)
                 for value in (10, 20)]
        capture = _Frames(frames)
        encoder = _Encoder()
        info = VideoInfo(6, 4, 8, 16, 2, 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                         info, clips, 4, False, lambda *_: None)
        observed = np.frombuffer(encoder.stdin.getvalue(), np.uint8).reshape(-1, 4, 6, 3)
        np.testing.assert_array_equal(observed, np.stack(original[::4]))
        self.assertEqual(capture.read_count, len(original[::4]))
        self.assertGreater(capture.grab_count, 0)
        for before, after in zip(original, frames):
            np.testing.assert_array_equal(before, after)

    def test_dynamic_speed_sampling_and_tail_match_source_interpolation(self):
        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        clip = EventClip(2, [ResidualLayer(2, 0, 0, 1, 1,
                         np.zeros((1, 1, 3), np.float32), settings)], settings)
        frames = [np.full((3, 5, 3), (index * 12, index * 7, index * 4), np.uint8)
                  for index in range(12)]
        info = VideoInfo(5, 3, 8, len(frames), len(frames) / 8, 0)
        for speed in (0.25, 0.5, 1.0, 1.25, 4.0):
            with self.subTest(speed=speed):
                capture, encoder = _Frames(frames), _Encoder()
                updates = []
                with tempfile.TemporaryDirectory() as temporary, patch.object(
                    video_meteor_core.cv2, "VideoCapture", return_value=capture
                ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
                    video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
                ):
                    render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                                 info, [clip], speed, False, lambda value, _message: updates.append(value))
                total = int(np.floor((len(frames) - 1) / speed)) + 1
                expected = []
                for output_index in range(total):
                    position = min(len(frames) - 1, output_index * speed)
                    first = int(np.floor(position))
                    blend = position - first
                    expected.append(frames[first] if blend <= 1e-6 else cv2.addWeighted(
                        frames[first], 1-blend, frames[min(len(frames)-1, first+1)], blend, 0))
                observed = np.frombuffer(encoder.stdin.getvalue(), np.uint8).reshape(-1, 3, 5, 3)
                np.testing.assert_array_equal(observed, np.stack(expected))
                self.assertEqual(updates[-1], 100.0)
                self.assertTrue(capture.released)
                if speed in (1.0, 4.0):
                    self.assertEqual(capture.read_count, total)

    def test_dynamic_read_failure_releases_capture(self):
        class FailingFrames(_Frames):
            def read(self):
                if self.next_index == 4:
                    return False, None
                return super().read()

        frames = [np.full((2, 2, 3), index, np.uint8) for index in range(12)]
        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        clip = EventClip(1, [ResidualLayer(1, 0, 0, 1, 1,
                         np.zeros((1, 1, 3), np.float32), settings)], settings)
        capture, encoder = FailingFrames(frames), _Encoder()
        info = VideoInfo(2, 2, 8, len(frames), len(frames) / 8, 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            with self.assertRaisesRegex(RuntimeError, "无法读取源视频"):
                render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                             info, [clip], 4.0, False, lambda *_: None)
        self.assertTrue(capture.released)

    def test_layer_preparation_closes_decoder_when_cancelled(self):
        readers = []
        base_reader = video_meteor_core._CachedFrameReader

        class TrackingReader(base_reader):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                readers.append(self)

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.avi"
            writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 12, (64, 48))
            for index in range(4):
                frame = np.full((48, 64, 3), 12, np.uint8)
                if index == 1:
                    frame[15:22, 16:32] = 210
                writer.write(frame)
            writer.release()
            settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 4, 0,
                                     "匀速", 1, 1, 1)
            event = VideoEvent(1, 100, accepted=True,
                               strokes=[VideoStroke([[.25, .32], [.50, .46]], 7, 0)])
            with patch.object(video_meteor_core, "_CachedFrameReader", TrackingReader):
                with self.assertRaisesRegex(RuntimeError, "任务已取消"):
                    prepare_layers(source, None, [event], settings,
                                   lambda *_: (_ for _ in ()).throw(RuntimeError("任务已取消")))
            self.assertTrue(readers)
            self.assertTrue(all(not reader.capture.isOpened() for reader in readers))

    def test_dynamic_fast_skip_cancellation_releases_capture(self):
        frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(200)]
        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        clip = EventClip(1, [ResidualLayer(1, 0, 0, 1, 1,
                         np.ones((1, 1, 3), np.float32), settings)], settings)
        capture, encoder = _Frames(frames), _Encoder()
        info = VideoInfo(2, 2, 25, 200, 8, 0)
        clock = iter(index * .25 for index in range(200))

        def callback(_value, message):
            if message.startswith("读取源视频"):
                raise RuntimeError("任务已取消")

        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ), patch.object(video_meteor_core.time, "monotonic", side_effect=lambda: next(clock)):
            with self.assertRaisesRegex(RuntimeError, "任务已取消"):
                render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                             info, [clip], 4, False, callback)
        self.assertTrue(capture.released)

    def test_moving_base_clip_retains_its_own_track_after_natural_playback(self):
        settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        base_layer = ResidualLayer(2, 1, 1, 2, 2,
                                   np.full((1, 1, 3), 80, np.float32), settings)
        other_layer = ResidualLayer(7, 4, 2, 5, 3,
                                    np.full((1, 1, 3), 60, np.float32), settings)
        base = EventClip(2, [base_layer], settings)
        other = EventClip(7, [other_layer], settings)
        clips = [base, other]
        schedule = same_screen_schedule([other])
        persistent = [persistent_clip_layer(clip) for clip in clips]
        natural_source = np.full((4, 6, 3), 12, np.uint8)
        natural_source[1, 1] += 80
        natural = same_clip_frame(natural_source, 2, 0, 0, base, clips,
                                  schedule, {}, True, persistent)
        self.assertEqual(int(natural[1, 1, 0]), 92)  # Base is not added twice.
        self.assertEqual(int(natural[2, 4, 0]), 72)
        later_source = np.full((4, 6, 3), 19, np.uint8)
        retained = same_clip_frame(later_source, 5, 3, 0, base, clips,
                                   schedule, {}, True, persistent)
        self.assertEqual(int(retained[1, 1, 0]), 99)
        self.assertEqual(int(retained[2, 4, 0]), 79)
        off = same_clip_frame(later_source, 5, 3, 0, base, clips,
                              schedule, {}, False)
        self.assertEqual(int(off[1, 1, 0]), 19)

    def test_encoded_retention_keeps_two_real_trails_over_moving_video(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, clean = root / "source.avi", root / "clean.avi"
            writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"),
                                       12, (64, 48)) for path in (source, clean)]
            for index in range(12):
                background = np.full((48, 64, 3), 20 + index * 2, np.uint8)
                target = background.copy()
                if index == 2:
                    cv2.line(target, (8, 10), (20, 10), (210, 210, 210), 2)
                if index == 6:
                    cv2.line(target, (38, 29), (52, 29), (180, 180, 180), 2)
                if index == 8:  # A rejected candidate must never be retained.
                    cv2.line(target, (8, 39), (20, 39), (210, 210, 210), 2)
                writers[0].write(target)
                writers[1].write(background)
            for writer in writers:
                writer.release()
            settings = EventSettings("仅流星慢放", 100, 0, 0, 1, 5, 0,
                                     "匀速", 1, 1, 1)
            events = [VideoEvent(frame, 100, strokes=[VideoStroke(
                [[x0 / 63, y / 47], [x1 / 63, y / 47]], 5, 0)], accepted=accepted)
                for frame, x0, x1, y, accepted in ((2, 8, 20, 10, True),
                                                   (6, 38, 52, 29, True),
                                                   (8, 8, 20, 39, False))]
            info, clips = prepare_layers(source, clean, events, settings, lambda *_: None)
            self.assertEqual(len(clips), 2)
            output = render_video(source, root / "retained.mp4", info, clips, 1,
                                  False, lambda *_: None, retain_finished=True,
                                  encoding_quality="极高质量 CRF 12")
            self.assertEqual(probe_video(output).frames, 12)
            capture = cv2.VideoCapture(str(output))
            frames = []
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(frame)
            capture.release()
            self.assertEqual(len(frames), 12)
            self.assertGreater(int(frames[4][10, 14, 0]), 100)
            self.assertLess(int(frames[4][29, 45, 0]), 50)
            self.assertGreater(int(frames[10][10, 14, 0]), 100)
            self.assertGreater(int(frames[10][29, 45, 0]), 100)
            self.assertLess(int(frames[10][39, 14, 0]), 70)
            self.assertGreater(int(frames[10][0, 0, 0]), int(frames[4][0, 0, 0]) + 8)

    def test_finished_tracks_accumulate_over_moving_background(self):
        settings = EventSettings("慢放并淡出", 100, 0, 0, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        frames = [np.full((4, 6, 3), 10 + index, np.uint8)
                  for index in range(8)]
        first = ResidualLayer(1, 1, 1, 2, 2,
                              np.full((1, 1, 3), 80, np.float32), settings)
        second = ResidualLayer(4, 4, 2, 5, 3,
                               np.full((1, 1, 3), 60, np.float32), settings)
        frames[1][1, 1] += 80
        frames[4][2, 4] += 60
        clips = [EventClip(1, [first], settings), EventClip(4, [second], settings)]
        capture = _Frames(frames)
        encoder = _Encoder()
        info = VideoInfo(6, 4, 10, 8, .8)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                         info, clips, 1, False, lambda *_: None,
                         retain_finished=True)
        output = np.frombuffer(encoder.stdin.getvalue(), np.uint8).reshape(8, 4, 6, 3)
        self.assertEqual([int(frame[0, 0, 0]) for frame in output], list(range(10, 18)))
        self.assertEqual([int(frame[1, 1, 0]) for frame in output],
                         [10, 91, 92, 93, 94, 95, 96, 97])
        self.assertEqual([int(frame[2, 4, 0]) for frame in output],
                         [10, 11, 12, 13, 74, 75, 76, 77])

    def test_complete_trail_preserves_source_color_and_fade_continuity(self):
        settings = EventSettings("慢放并淡出", 100, 0, .3, 1, 2, 0,
                                 "匀速", 1, 1, 1)
        first = ResidualLayer(1, 0, 0, 2, 1,
                              np.array([[[70, 20, 10], [0, 0, 0]]], np.float32), settings, 0)
        second = ResidualLayer(2, 0, 0, 2, 1,
                               np.array([[[10, 50, 60], [12, 40, 30]]], np.float32), settings, 1)
        clip = EventClip(1, [first, second], settings)
        trail = persistent_clip_layer(clip)
        np.testing.assert_array_equal(trail.residual[0, 0], [10, 50, 60])
        np.testing.assert_array_equal(trail.residual[0, 1], [12, 40, 30])
        levels = []
        for age in range(2, 5):
            samples = retained_clip_samples(clip, age, 10, trail)
            levels.append(sum(float(layer.residual[0, 1, 1]) * weight
                              for layer, weight in samples))
        self.assertGreaterEqual(min(levels), 39.0)
        self.assertEqual(levels[-1], 40.0)
        background = np.full((1, 2, 3), 5, np.uint8)
        preview = same_screen_frame(background, [clip], 8, 10, retain_finished=True,
                                    persistent_layers=[trail])
        np.testing.assert_array_equal(preview[0, 1], [17, 45, 35])

    def _render(self, frames, intervals, callback):
        capture = _Frames(frames)
        encoder = _Encoder()
        info = VideoInfo(frames[0].shape[1], frames[0].shape[0], 25.0,
                         len(frames), len(frames) / 25.0, 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            target = Path(temporary) / "output.mp4"
            result = render_video(Path(temporary) / "source.mp4", target, info,
                                  [], 1.0, False, callback, intervals=intervals,
                                  transition_seconds=0)
        return capture, encoder.stdin.getvalue(), info, result

    def test_skips_decode_conversion_but_matches_original_pixels(self):
        frames = [np.full((4, 6, 3), (i * 7, i * 3, i * 5), np.uint8)
                  for i in range(30)]
        intervals = [VideoInterval(0, 30, "nonmeteor", 8)]
        values = []
        capture, output, info, _ = self._render(frames, intervals,
                                                 lambda value, _message: values.append(value))
        positions = source_positions(intervals, info.frames, info.fps, 0)
        expected = bytearray()
        for position in positions:
            first = int(position)
            second = min(info.frames - 1, first + 1)
            blend = float(position - first)
            frame = (frames[first].copy() if blend <= 1e-6 else
                     cv2.addWeighted(frames[first], 1.0 - blend, frames[second], blend, 0.0))
            expected += frame.tobytes()
        self.assertEqual(output, bytes(expected))
        self.assertEqual(capture.read_count, len(set(int(value) for value in positions)))
        self.assertGreater(capture.grab_count, capture.read_count)
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values[-1], 100.0)

    def test_fractional_blend_and_repeated_slow_frames(self):
        frames = [np.full((4, 6, 3), i * 13, np.uint8) for i in range(12)]
        intervals = [VideoInterval(0, 6, "meteor", .5),
                     VideoInterval(6, 12, "nonmeteor", 2)]
        capture = _Frames(frames)
        encoder = _Encoder()
        info = VideoInfo(6, 4, 25.0, 12, .48, 0)
        with tempfile.TemporaryDirectory() as temporary, patch.object(
            video_meteor_core.cv2, "VideoCapture", return_value=capture
        ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
            video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
        ):
            render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                         info, [], 1, False, lambda *_: None,
                         intervals=intervals, transition_seconds=1)
        positions = source_positions(intervals, 12, 25, 1)
        expected = []
        for position in positions:
            first = int(position)
            blend = position - first
            expected.append(frames[first] if blend <= 1e-6 else
                            cv2.addWeighted(frames[first], 1 - blend,
                                            frames[min(11, first + 1)], blend, 0))
        observed = np.frombuffer(encoder.stdin.getvalue(), dtype=np.uint8).reshape(-1, 4, 6, 3)
        np.testing.assert_array_equal(observed, np.stack(expected))
        self.assertGreater(capture.read_count, 0)

    def test_cancel_during_long_skip(self):
        frames = [np.zeros((2, 2, 3), np.uint8) for _ in range(200)]
        intervals = [VideoInterval(0, 200, "nonmeteor", 64)]
        tick = iter(i * .25 for i in range(100))

        def callback(_value, message):
            if message.startswith("读取源视频"):
                raise RuntimeError("任务已取消")

        with patch.object(video_meteor_core, "time", SimpleNamespace(monotonic=lambda: next(tick))):
            with self.assertRaisesRegex(RuntimeError, "任务已取消"):
                self._render(frames, intervals, callback)


if __name__ == "__main__":
    unittest.main()
