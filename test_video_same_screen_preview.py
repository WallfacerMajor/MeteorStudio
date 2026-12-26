"""Small frame-identity regression for the independent simultaneous preview."""
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from video_meteor_core import EventClip, EventSettings, ResidualLayer, VideoInfo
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
