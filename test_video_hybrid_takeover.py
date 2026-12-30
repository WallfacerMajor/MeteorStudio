"""Exercise real tracking and scene sampling under controlled decoder scheduling."""
from pathlib import Path
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from video_continuous_track import ContinuousTrackScanner
from video_meteor_core import VideoInfo
from video_scan import scan_video
from video_scan_hybrid import _takeover_cut


class HybridTakeoverTests(unittest.TestCase):
    def test_cut_uses_observed_rates_and_avoids_short_or_expensive_restarts(self):
        fast = SimpleNamespace(rate=80.)
        slow = SimpleNamespace(rate=75., end=11000, cursor=5000, horizon=330)
        first = _takeover_cut(fast, slow, 20000, 25, 25)
        self.assertGreater(first, slow.cursor)
        self.assertLess(first, slow.end)
        fast.rate = 120.
        self.assertLess(_takeover_cut(fast, slow, 20000, 25, 25), first)
        slow.cursor = 10400
        self.assertIsNone(_takeover_cut(fast, slow, 20000, 25, 25))

    def scenario(self, donor, defect=None):
        fps, length = 10, 1200
        width, height = 160, 90
        split = (round(length * .64) // fps) * fps
        cut = 470 if donor == "cpu" else 1020
        fast = "nvidia" if donor == "cpu" else "cpu"

        def info():
            return VideoInfo(width, height, fps, length, length / fps)

        tracker = ContinuousTrackScanner(info(), 0)
        horizon = tracker.max_flight + tracker.max_afterglow + tracker.lag + 4
        helper_decode_start = cut - horizon
        events = [(200, 205), (split - 3, split + 4), (cut + 8, cut + 13)]
        if defect == "active":
            events.append((cut - 3, cut + 3))
        base = np.full((height, width), 18, np.uint8)
        images = {}
        for start, end in events:
            for index in range(start, end + 1):
                image = images.setdefault(index, base.copy())
                lead = index - start
                x, y = 28 + 5 * lead, 31 + 3 * lead
                cv2.line(image, (x, y), (x + 4, y + 3), 65, 1)

        def image(frame):
            return images.get(frame, base)

        source = Path("synthetic-adaptive-scan.mov")
        with (patch("video_scan.probe_video", return_value=info()),
              patch("video_scan._frames", return_value=(image(index) for index in range(length)))):
            _, serial = scan_video(source, 0, lambda *_: None, decode_mode="cpu")
        self.assertEqual([event.frame for event in serial], sorted(first for first, _ in events))

        helper_ready, accepted, cancelled = Event(), Event(), Event()
        calls, closed, progress = [], [], []

        def decoder(_path, _info, _w, _h, start, end, mode, cancel, status, **_):
            identity = start, end, mode
            calls.append(identity)
            helper = start == helper_decode_start and mode == fast
            status(mode)
            try:
                for index in range(start, length if end is None else end):
                    if cancel.is_set():
                        return
                    if not helper and mode == donor and index == cut - 20:
                        if not helper_ready.wait(4.):
                            raise RuntimeError("test helper did not start")
                    if helper and defect == "early_failure" and index == cut - 2:
                        helper_ready.set()
                        raise RuntimeError("injected failure before takeover")
                    if helper and index == cut + 1:
                        helper_ready.set()
                    if helper and defect == "late_failure" and index == cut + 14:
                        if not accepted.wait(4.):
                            raise RuntimeError("test takeover was not accepted")
                        raise RuntimeError("injected failure after takeover")
                    if helper and ((defect == "pixels" and index == cut - 8) or
                                   (defect == "mismatch" and cut - 8 <= index <= cut + 30)):
                        wrong = image(index).copy()
                        wrong[0, 0] = 39
                        yield wrong
                    else:
                        yield image(index)
            finally:
                closed.append(identity)

        def report(percent, message):
            progress.append(percent)
            if "后段动态接管" in message:
                accepted.set()
                if defect == "cancel":
                    cancelled.set()

        with (patch("video_scan.probe_video", return_value=info()),
              patch("video_decode.can_hybrid_decode", return_value=True),
              patch("video_decode.iter_segment_frames", side_effect=decoder),
              patch("video_scan_hybrid._takeover_cut", return_value=cut),
              patch("video_scan._frames") as fallback):
            if defect == "cancel":
                with self.assertRaisesRegex(RuntimeError, "扫描已取消"):
                    scan_video(source, 0, report, cancelled, decode_mode="hybrid")
                self.assertTrue(accepted.is_set())
                self.assertCountEqual(calls, closed)
                fallback.assert_not_called()
                return
            details, parallel = scan_video(source, 0, report, decode_mode="hybrid")
        self.assertCountEqual(calls, closed)
        fallback.assert_not_called()
        self.assertEqual(len(calls), 3)
        self.assertEqual(progress, sorted(progress))
        self.assertEqual([vars(event) for event in parallel], [vars(event) for event in serial])
        diagnostics = details._hybrid_scan
        self.assertEqual(diagnostics["ground_samples"], length)
        owned = diagnostics["segments"]
        self.assertEqual(owned[0]["start"], 0)
        self.assertEqual(owned[-1]["end"], length)
        self.assertEqual([part["end"] for part in owned[:-1]], [part["start"] for part in owned[1:]])
        self.assertEqual(diagnostics["handoff"]["accepted"], defect in (None, "active", "pixels"))
        if diagnostics["handoff"]["accepted"]:
            self.assertEqual(len(owned), 3)
            if defect == "pixels":
                self.assertGreater(diagnostics["handoff"]["cut"], cut)
            else:
                self.assertEqual(diagnostics["handoff"]["cut"], cut)
        else:
            self.assertEqual(len(owned), 2)
            self.assertTrue(diagnostics["handoff"]["reason"])

    def test_both_decoder_directions_preserve_full_tracking_and_scene_coverage(self):
        for donor in ("cpu", "nvidia"):
            with self.subTest(donor=donor):
                self.scenario(donor)

    def test_safe_later_or_exact_active_state_takeovers_keep_every_event(self):
        for defect in ("active", "pixels"):
            with self.subTest(defect=defect):
                self.scenario("cpu", defect)

    def test_unsafe_or_failed_takeovers_resume_the_original_decoder(self):
        for defect in ("mismatch", "early_failure", "late_failure"):
            with self.subTest(defect=defect):
                self.scenario("cpu", defect)

    def test_cancel_after_takeover_never_restarts_and_closes_decoders(self):
        self.scenario("cpu", "cancel")


if __name__ == "__main__":
    unittest.main()
