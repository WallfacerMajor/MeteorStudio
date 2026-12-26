"""Exact pixel regressions for ordered video residuals."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np

import video_meteor_core
from video_meteor_core import (EventClip, EventSettings, ResidualLayer, VideoInfo,
                               _residual_component_groups, overlay_residual_layers,
                               render_video, same_screen_frame)
from test_video_render_fast import _Encoder, _Frames


def original_full_frame(frame, samples):
    work = frame.astype(np.float32)
    for layer, weight in samples:
        work[layer.y0:layer.y1, layer.x0:layer.x1] += layer.residual * weight
    return np.clip(work, 0, 255).astype(np.uint8)


class VideoRenderRoiTests(unittest.TestCase):
    def setUp(self):
        self.settings = EventSettings("慢放并淡出", 100, 0, .2, 1, 2, 0,
                                      "匀速", 1, 1, 1)

    def layer(self, frame, box, residual):
        x0, y0, x1, y1 = box
        return ResidualLayer(frame, x0, y0, x1, y1,
                             np.asarray(residual, np.float32).reshape(y1-y0, x1-x0, 3),
                             self.settings)

    def test_roi_matches_full_float_for_overlap_edges_rounding_and_negative_signal(self):
        rng = np.random.default_rng(92)
        base = rng.integers(0, 256, (27, 43, 3), dtype=np.uint8)
        before = base.copy()
        layers = [
            self.layer(1, (0, 0, 8, 5), rng.uniform(-22, 29, (5, 8, 3))),
            self.layer(2, (4, 2, 15, 10), rng.uniform(-40, 45, (8, 11, 3))),
            self.layer(3, (38, 21, 43, 27), rng.uniform(-80, 80, (6, 5, 3))),
        ]
        for samples in ([], [(layers[0], .137), (layers[1], .837),
                             (layers[0], -.33), (layers[2], 1.02)],
                        [(self.layer(4, (0, 0, 43, 27),
                                     rng.uniform(-12, 24, (27, 43, 3))), .73)]):
            with self.subTest(count=len(samples)):
                np.testing.assert_array_equal(overlay_residual_layers(base, samples),
                                              original_full_frame(base, samples))
        np.testing.assert_array_equal(base, before)

    def test_empty_non_uint8_background_uses_original_clip_and_cast(self):
        for background in (np.array([[[0, 255, 1024], [65535, 12, 250]]],
                                    dtype=np.uint16),
                           np.array([[[-3.5, 31.9, 255.5], [260., 9.8, 0.]]],
                                    dtype=np.float32)):
            with self.subTest(dtype=str(background.dtype)):
                expected = original_full_frame(background, [])
                actual = same_screen_frame(background, [], 0, 10, True)
                self.assertEqual(actual.dtype, np.uint8)
                np.testing.assert_array_equal(actual, expected)

    def test_far_meteors_split_but_transitive_overlap_keeps_order(self):
        rng = np.random.default_rng(27)
        base = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
        boxes = [(4, 5, 23, 18), (115, 64, 144, 85),
                 (17, 13, 31, 26), (30, 20, 43, 34),
                 (144, 64, 155, 80)]
        layers = [self.layer(index, box,
                             rng.uniform(-100, 120, (box[3]-box[1], box[2]-box[0], 3)))
                  for index, box in enumerate(boxes)]
        samples = [(layers[index], weight) for index, weight in
                   enumerate((.31, 1.1, -.27, .9, .8))]
        groups = _residual_component_groups(samples)
        self.assertEqual([[layer.frame for layer, _ in group] for group in groups],
                         [[0, 2, 3], [1], [4]])
        np.testing.assert_array_equal(overlay_residual_layers(base, samples),
                                      original_full_frame(base, samples))

    def test_random_component_partition_matches_full_frame(self):
        rng = np.random.default_rng(132)
        for case in range(60):
            frame = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
            samples = []
            for index in range(int(rng.integers(1, 10))):
                x0 = int(rng.integers(0, 96))
                y0 = int(rng.integers(0, 64))
                x1 = min(96, x0 + int(rng.integers(1, 34)))
                y1 = min(64, y0 + int(rng.integers(1, 25)))
                layer = self.layer(index, (x0, y0, x1, y1),
                                   rng.uniform(-90, 120, (y1-y0, x1-x0, 3)))
                samples.append((layer, float(rng.uniform(-.5, 1.5))))
            with self.subTest(case=case):
                np.testing.assert_array_equal(
                    overlay_residual_layers(frame, samples),
                    original_full_frame(frame, samples))

    def test_same_screen_retained_overlapping_and_disappearing_frames(self):
        rng = np.random.default_rng(14)
        background = rng.integers(0, 256, (14, 20, 3), dtype=np.uint8)
        a = self.layer(2, (0, 0, 7, 5), rng.uniform(-10, 80, (5, 7, 3)))
        b = self.layer(4, (3, 2, 10, 8), rng.uniform(-12, 70, (6, 7, 3)))
        c = self.layer(5, (18, 12, 20, 14), rng.uniform(-20, 40, (2, 2, 3)))
        clips = [EventClip(2, [a, b], self.settings),
                 EventClip(5, [c], self.settings)]
        for index, expected_layers in ((0, [a, c]), (2, [b, c]), (3, [a, c]),
                                       (6, [a, c])):
            with self.subTest(index=index):
                # The existing same-screen rule uses relative clip age and
                # replaces finished clips with their persistent layer.
                expected = original_full_frame(
                    background, [(layer, 1.0) for layer in expected_layers])
                # Explicit persistent layers make each expected frame exact.
                actual = same_screen_frame(background, clips, index, 10, True,
                                           persistent_layers=[a, c])
                np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            same_screen_frame(background, [], 0, 10, True), background)

    def test_rendered_bgr_pipe_matches_original_full_float_for_dynamic_speeds(self):
        rng = np.random.default_rng(17)
        frames = [rng.integers(15, 225, (12, 20, 3), dtype=np.uint8)
                  for _ in range(12)]
        first = [self.layer(3, (0, 0, 7, 5), rng.uniform(-30, 70, (5, 7, 3))),
                 self.layer(4, (2, 2, 10, 9), rng.uniform(-25, 65, (7, 8, 3)))]
        second = [self.layer(5, (5, 3, 13, 10), rng.uniform(-35, 80, (7, 8, 3))),
                  self.layer(6, (17, 9, 20, 12), rng.uniform(-20, 40, (3, 3, 3)))]
        clips = [EventClip(3, first, self.settings), EventClip(5, second, self.settings)]
        info = VideoInfo(20, 12, 10, len(frames), len(frames) / 10, 2_000_000)

        def pipe(speed, retained, reference):
            capture, encoder = _Frames(frames), _Encoder()
            with tempfile.TemporaryDirectory() as temporary, patch.object(
                video_meteor_core.cv2, "VideoCapture", return_value=capture
            ), patch.object(video_meteor_core.subprocess, "Popen", return_value=encoder), patch.object(
                video_meteor_core, "ffmpeg_executable", return_value="ffmpeg"
            ), patch.object(video_meteor_core, "overlay_residual_layers",
                            original_full_frame if reference else overlay_residual_layers):
                render_video(Path(temporary) / "source.mp4", Path(temporary) / "out.mp4",
                             info, clips, speed, False, lambda *_: None,
                             retain_finished=retained)
            self.assertTrue(capture.released)
            return encoder.stdin.getvalue()

        for speed, retained in ((.5, False), (1.0, True), (2.0, True)):
            with self.subTest(speed=speed, retained=retained):
                self.assertEqual(pipe(speed, retained, False),
                                 pipe(speed, retained, True))


if __name__ == "__main__":
    unittest.main()
