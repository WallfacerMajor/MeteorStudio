"""Small frame-identity regression for the independent simultaneous preview."""
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_meteor_core import EventClip, EventSettings, ResidualLayer, VideoInfo, same_clip_frame
from video_playback_plan import build_playback_plan
from video_same_screen_preview import SameScreenPreview


SETTINGS = EventSettings("仅流星慢放", 100, 0, 0, 1, 3, 0, "渐慢", 1, 1, 1)


class IdentityCapture:
    instances = []

    def __init__(self, _path):
        self.position = 0
        self.seeks = []
        self.released = False
        self.instances.append(self)

    def isOpened(self):
        return True

    def set(self, prop, value):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        self.position = int(value)
        self.seeks.append(self.position)
        return True

    def get(self, prop):
        assert prop == cv2.CAP_PROP_POS_FRAMES
        return self.position

    def read(self):
        frame = np.full((12, 16, 3), self.position, np.uint8)
        self.position += 1
        return True, frame

    def release(self):
        self.released = True


def await_frame(producer, index):
    producer.request(index)
    until = time.monotonic() + 3
    while time.monotonic() < until:
        if producer.error:
            raise producer.error
        frame = producer.get(index)
        if frame is not None:
            return frame
        time.sleep(.005)
    raise AssertionError(f"frame {index} unavailable")


class PreviewTests(unittest.TestCase):
    def test_live_hits_follow_painted_pixels_and_keep_distinct_track_numbers(self):
        width, height = 1000, 600
        info = VideoInfo(width, height, 10, 50, 5)

        def layer(frame, x, y, delta=60):
            patch = np.zeros((15, 36, 3), np.float32)
            patch[2:4, 6:21] = delta
            patch[2, 18] += 10
            return ResidualLayer(frame, x, y, x + 36, y + 15, patch, SETTINGS)

        base_layer = layer(8, 70, 96)
        native_layer = layer(9, 93, 106)
        native = EventClip(9, [native_layer], SETTINGS, track_index=21)
        base = EventClip(8, [base_layer], SETTINGS, track_index=8, preview_native_tracks=(native,))
        a = EventClip(26, [layer(26, 300, 250)], SETTINGS, margin_layers=[layer(27, 310, 250, 9)],
                      track_index=37, allow_boundary_clip=True)
        b = EventClip(33, [layer(33, 300, 255)], SETTINGS, track_index=54)
        saturated = EventClip(37, [layer(37, 610, 412)], SETTINGS, track_index=66)
        clips = [base, a, b, saturated]
        offsets = {1: 2, 2: 2, 3: 2}

        class FullCapture(IdentityCapture):
            def read(self):
                source_frame = self.position
                self.position += 1
                picture = np.full((height, width, 3), 18, np.uint8)
                picture[410:440, 600:660] = 255
                for original in (base_layer, native_layer):
                    if original.frame == source_frame:
                        picture[original.y0:original.y1, original.x0:original.x1] += original.residual.astype(np.uint8)
                return True, picture

        def hit(producer, output, x, y, **kwargs):
            return producer.hit_tracks(output, (x + .5) / width, (y + .5) / height, **kwargs)

        with patch("video_same_screen_preview.cv2.VideoCapture", FullCapture):
            args = (None, clips, info, False, Path("identity.avi"), 8, [])
            options = dict(base_source_bounds=(6, 15), overlay_offsets=offsets, composite_at_source_resolution=True)
            producer = SameScreenPreview(*args, **options, track_hits=True)
            clean = SameScreenPreview(*args, **options)
            try:
                for output in range(producer.total):
                    np.testing.assert_array_equal(await_frame(producer, output), await_frame(clean, output))
                for output in range(2, 6):
                    await_frame(producer, output)
                self.assertEqual([(h.index, h.kind) for h in hit(producer, 2, 82, 98)], [(8, "base")])
                self.assertEqual([(h.index, h.kind) for h in hit(producer, 3, 105, 108)], [(21, "native")])
                hits = hit(producer, 4, 311, 253)
                self.assertEqual([h.index for h in hits], [37, 54])
                self.assertEqual(hits[0].bounds, (306 / width, 252 / height, 321 / width, 254 / height))
                self.assertEqual([h.anchor for h in hits],
                                 [(318.5 / width, 252.5 / height), (318.5 / width, 257.5 / height)])
                self.assertEqual(hit(producer, 4, 333, 262), ())  # Empty corner inside both extraction boxes.
                self.assertEqual(hit(producer, 4, 620, 414), ())  # Saturated background added no visible light.
                self.assertEqual([h.index for h in hit(producer, 5, 323, 253)], [37])  # Measured margin.
                self.assertEqual(hit(producer, 3, 311, 253), ())
                self.assertEqual(hit(producer, 6, 323, 253), ())
                self.assertEqual(producer.hit_tracks(4, -.1, .2), ())
            finally:
                producer.close()
                clean.close()

    def test_live_preview_composites_on_source_before_downsampling(self):
        info = VideoInfo(1000, 600, 10, 40, 4)
        background = np.full((info.height, info.width, 3), (15, 40, 70), np.uint8)

        class FullCapture(IdentityCapture):
            def read(self):
                self.position += 1
                return True, background.copy()

        base = EventClip(8, [ResidualLayer(8, 0, 0, 1, 1,
                         np.zeros((1, 1, 3), np.float32), SETTINGS)], SETTINGS)
        residual = np.array([[[0., 80., 350.], [0., 0., 0.]], [[0., 10., 20.], [3., 1., 5.]]], np.float32)
        overlay = EventClip(20, [ResidualLayer(20, 201, 143, 203, 145, residual, SETTINGS)], SETTINGS)
        clips = [base, overlay]
        bounds = (4, 16)
        plan = build_playback_plan(info, clips, 8, [], base_source_bounds=bounds)
        source_result = same_clip_frame(background, plan.base_start + plan.onset, plan.onset, plan.onset,
                                        base, clips, plan.overlay_schedule, plan.natural_removal)
        with patch("video_same_screen_preview.cv2.VideoCapture", FullCapture):
            live = SameScreenPreview(None, clips, info, False, Path("identity.avi"), 8, [],
                                     base_source_bounds=bounds, composite_at_source_resolution=True)
            other = SameScreenPreview(None, clips, info, False, Path("identity.avi"), 8, [], base_source_bounds=bounds)
            try:
                expected = cv2.resize(source_result, live.size, interpolation=cv2.INTER_AREA)
                np.testing.assert_array_equal(await_frame(live, plan.onset), expected)
                self.assertFalse(np.array_equal(await_frame(other, plan.onset), expected))
                self.assertLessEqual(live._cache_bytes, live._max_cache_bytes)
            finally:
                live.close()
                other.close()

    def test_three_loops_keep_selected_base_frame_identity_and_release(self):
        IdentityCapture.instances.clear()
        info = VideoInfo(16, 12, 10, 40, 4)
        base = EventClip(8, [ResidualLayer(8, 1, 1, 3, 3,
                         np.full((2, 2, 3), 50, np.float32), SETTINGS)], SETTINGS)
        other = EventClip(17, [ResidualLayer(17, 8, 1, 10, 3,
                          np.full((2, 2, 3), 40, np.float32), SETTINGS)], SETTINGS)
        with patch("video_same_screen_preview.cv2.VideoCapture", IdentityCapture):
            producer = SameScreenPreview(None, [base, other], info, False,
                                         Path("identity.avi"), 8, [], max_cache_bytes=16*12*3)
            try:
                self.assertEqual(producer.total, 15)
                for _ in range(3):
                    for index in range(producer.total):
                        frame = await_frame(producer, index)
                        self.assertEqual(int(frame[0, 0, 0]), 3 + index)
                self.assertEqual(int(await_frame(producer, 0)[0, 0, 0]), 3)
                self.assertLessEqual(producer._cache_bytes, producer._max_cache_bytes)
                self.assertIsNone(producer._args)
            finally:
                producer.close()
            until = time.monotonic() + 1
            while not IdentityCapture.instances[0].released and time.monotonic() < until:
                time.sleep(.005)
            self.assertTrue(IdentityCapture.instances[0].released)
            self.assertGreaterEqual(IdentityCapture.instances[0].seeks.count(3), 2)

    def test_failed_seek_reports_error_without_mislabelled_frame(self):
        class NoSeek(IdentityCapture):
            def set(self, prop, value):
                return False

        info = VideoInfo(16, 12, 10, 40, 4)
        clip = EventClip(8, [ResidualLayer(8, 1, 1, 3, 3,
                         np.full((2, 2, 3), 50, np.float32), SETTINGS)], SETTINGS)
        with patch("video_same_screen_preview.cv2.VideoCapture", NoSeek):
            producer = SameScreenPreview(None, [clip], info, False,
                                         Path("identity.avi"), 8, [])
            try:
                until = time.monotonic() + 2
                while producer.error is None and time.monotonic() < until:
                    time.sleep(.005)
                self.assertIn("无法定位", str(producer.error))
                self.assertIsNone(producer.get(0))
            finally:
                producer.close()

    def test_static_preview_clears_finished_meteor(self):
        info = VideoInfo(16, 12, 10, 40, 4)
        clip = EventClip(8, [ResidualLayer(8, 1, 1, 3, 3,
                         np.full((2, 2, 3), 50, np.float32), SETTINGS)], SETTINGS)
        producer = SameScreenPreview(np.full((12, 16, 3), 10, np.uint8),
                                     [clip], info, False, None, None, [])
        try:
            self.assertEqual(int(await_frame(producer, 0)[1, 1, 0]), 60)
            self.assertEqual(int(await_frame(producer, producer.total-1)[1, 1, 0]), 10)
        finally:
            producer.close()


if __name__ == "__main__":
    unittest.main()
