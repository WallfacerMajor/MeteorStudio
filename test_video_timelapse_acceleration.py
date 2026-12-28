import unittest
from threading import Barrier, Event, get_ident
from unittest.mock import Mock, patch

import cv2
import numpy as np

from video_meteor_core import (VideoInfo, _TimelapseCandidateBuffer, _nonstationary_candidates,
                               _score_candidate_proxies, _timelapse_sky_ridge_weight,
                               _video_score_range, analyze_video)
from video_timelapse_detection import TimelapseMeteorModel, TimelapseSkyMasks


class TimelapseAccelerationTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((240, 360, 3), 38, dtype=np.uint8)
        self.image[171:] = 9
        self.mask = np.zeros(self.image.shape[:2], dtype=np.uint8)
        self.mask[:171] = 255

    def test_fixed_camera_sky_reuse_with_changing_ground_lights(self):
        images = {frame: self.image.copy() for frame in range(7)}
        for frame, image in images.items():
            image[211:229, 34 * frame:34 * frame + 40] = 245
        with patch("pretrained_detection.detection_sky_mask", return_value=self.mask) as model:
            sky = TimelapseSkyMasks()
            safe, stable = sky.prepare(images)
            self.assertEqual(stable, list(images))
            self.assertEqual(set(sky.inferred), {0, 3, 6})
            self.assertEqual(sky.reused, {1, 2, 4, 5})
            self.assertTrue(safe[171, 80])
            self.assertFalse(safe[220, 80])
            for frame, image in images.items():
                self.assertIsNotNone(sky.mask(frame, image))
            self.assertEqual(model.call_count, 3)

    def test_cloud_and_empty_sky_fall_back_per_frame(self):
        images = {frame: self.image.copy() for frame in range(7)}
        images[1][30:102, 80:267] = 126
        with patch("pretrained_detection.detection_sky_mask", side_effect=[self.mask] * 3 + [None]) as model:
            sky = TimelapseSkyMasks()
            _, stable = sky.prepare(images)
            self.assertNotIn(1, stable)
            self.assertIsNone(sky.mask(1, images[1]))
            self.assertEqual(model.call_count, 4)
        with patch("pretrained_detection.detection_sky_mask", return_value=None):
            sky = TimelapseSkyMasks()
            self.assertEqual(sky.prepare(images), (None, ()))
            self.assertIsNone(sky.mask(2, images[2]))

    def test_fixed_camera_reuses_a_lit_batch_but_refreshes_after_a_shift(self):
        image = self.image.copy()
        cv2.rectangle(image, (115, 122), (145, 171), (9, 9, 9), -1)
        mask = np.uint8(image[..., 0] >= 38) * 255
        lit = np.minimum(image.astype(np.int16) + 9, 255).astype(np.uint8)
        shifted = np.roll(image, -24, axis=0)
        new_mask = np.roll(mask, -24, axis=0)
        with patch("pretrained_detection.detection_sky_mask", side_effect=[mask] * 3 + [new_mask] * 3) as model:
            sky = TimelapseSkyMasks()
            _safe, stable = sky.prepare(dict.fromkeys(range(7), image))
            self.assertEqual(stable, list(range(7)))
            _safe, stable = sky.prepare(dict.fromkeys(range(7, 14), lit))
            self.assertEqual(stable, list(range(7, 14)))
            self.assertEqual(model.call_count, 3)
            _safe, stable = sky.prepare(dict.fromkeys(range(14, 21), shifted))
            self.assertEqual(stable, list(range(14, 21)))
            self.assertEqual(model.call_count, 6)
            self.assertFalse(sky.mask(15, shifted)[162, 273])

    def test_camera_shift_with_disagreeing_sky_boundaries(self):
        images = {frame: self.image.copy() for frame in range(7)}
        shifted = np.roll(self.mask, -65, axis=0)
        with patch("pretrained_detection.detection_sky_mask", side_effect=[self.mask, shifted, shifted]):
            sky = TimelapseSkyMasks()
            self.assertEqual(sky.prepare(images), (None, ()))
            self.assertEqual(sky.reused, set())

    def test_weak_sky_track_survives_brighter_ground_activity(self):
        target = self.image.copy()
        cv2.line(target, (120, 100), (149, 126), (49, 49, 49), 1, cv2.LINE_AA)
        cv2.line(target, (80, 205), (172, 217), (230, 230, 230), 2, cv2.LINE_AA)
        lines = _score_candidate_proxies(target, self.image, 0., scene_sky=self.mask)
        self.assertTrue(lines)
        self.assertTrue(any(abs((line[1] + line[3]) * .5 - 113 / 239) < .06 for _, line in lines))
        self.assertTrue(all(max(line[1], line[3]) < .72 for _, line in lines))

    def test_gpu_execution_failure_retries_cpu_and_preserves_accelerator_choice(self):
        actual = [((12, 30), (21, 37), 44)]
        selector = TimelapseMeteorModel(False)
        selector.model = object()
        with patch("pretrained_detection.detect_pretrained", side_effect=[None, actual, actual]) as detect, \
                patch("runtime_log.append_runtime_log"):
            self.assertEqual(selector.detect(self.image, self.mask), actual)
            self.assertEqual(selector.detect(self.image, self.mask), actual)
        self.assertEqual(selector.used, {"CPUExecutionProvider"})
        self.assertEqual(selector.backend, "CPUExecutionProvider")
        self.assertIsNotNone(detect.call_args_list[0].kwargs["screening_model"])
        self.assertEqual(detect.call_args_list[1].kwargs, {})
        self.assertEqual(detect.call_args_list[2].kwargs, {})

    def test_score_range_keeps_small_batches_and_excludes_outlier_inflation_after_pruning(self):
        for scores in ([5.], [5., 6.], [5., 5., 5., 5.]):
            low, span = _video_score_range(scores, scores)
            want_low, want_high = np.percentile(scores, (35., 99.))
            self.assertAlmostEqual(low, want_low)
            self.assertAlmostEqual(span, max(1e-6, want_high - want_low))
        scores = [30., 240., 600.]
        low, span = _video_score_range(scores, [20.] * 40 + scores)
        self.assertLess(low + span, np.percentile(scores, 99.))

    def test_sky_ridge_support_requires_measured_geometry_and_clear_background(self):
        evidence = {"ground_probability": 0., "peak_delta": 15., "psf_fwhm_px": 2.,
                    "psf_axis_match": .98, "fixed_edge": .1, "opposite_lobe": 0.,
                    "near_wing_ratio": .04, "ridge_support": .50}
        self.assertAlmostEqual(_timelapse_sky_ridge_weight(evidence), 1.03)
        for key, value in (("ground_probability", .15), ("ground_probability", None),
                           ("fixed_edge", .40), ("psf_fwhm_px", 6.),
                           ("opposite_lobe", .30), ("red_green_switches", 1)):
            self.assertEqual(_timelapse_sky_ridge_weight({**evidence, key: value}), 1.)
        self.assertEqual(_timelapse_sky_ridge_weight({}), 1.)

    def test_recurrence_rejects_a_returning_footprint_but_keeps_consecutive_flight(self):
        line = [.30, .60, .34, .62]
        other_direction = [.30, .62, .34, .60]
        candidates = [(2, 40., line), (3, 40., line), (2, 30., other_direction)]
        self.assertEqual(_nonstationary_candidates(candidates, (960, 640)), candidates)
        candidates.append((10, 47., line))
        self.assertEqual(_nonstationary_candidates(candidates, (960, 640)), [candidates[2]])

    def test_parallel_workers_own_detectors_and_submit_results_in_frame_order(self):
        started, second_finished = Barrier(2), Event()
        detectors = {}
        line = [0.2, 0.3, 0.4, 0.5]

        def score(current, _background, _ignore, detector, *, scene_sky):
            frame = int(current[0, 0, 0])
            detectors.setdefault(get_ident(), set()).add(detector)
            if frame < 2:
                started.wait(timeout=5)
                if frame == 0:
                    self.assertTrue(second_finished.wait(timeout=5))
                else:
                    second_finished.set()
            return [(float(frame + 1), line)]

        with patch("video_meteor_core.os.process_cpu_count", return_value=8, create=True), \
                patch("pretrained_detection.detection_sky_mask", return_value=None), \
                patch("video_meteor_core.cv2.createLineSegmentDetector", side_effect=lambda *_: object()), \
                patch("video_meteor_core._score_candidate_proxies", side_effect=score):
            buffer = _TimelapseCandidateBuffer(2, None, 0.)
            try:
                buffer.pending = {frame: (np.full_like(self.image, frame), self.image, self.image)
                                  for frame in range(4)}
                seen = []
                buffer.flush(None, seen.append)
                self.assertEqual(seen, [1, 2, 3, 4])
                self.assertEqual([item[0] for item in buffer.candidates], [0, 1, 2, 3])
                self.assertEqual(set(buffer.proxies), {2, 3})
                self.assertEqual(len(detectors), 2)
                self.assertEqual(sorted(map(len, detectors.values())), [1, 1])
                self.assertEqual(len(set.union(*detectors.values())), 2)
            finally:
                buffer.close()

    def test_low_core_scan_reuses_the_serial_detector(self):
        detector = object()
        with patch("video_meteor_core.os.process_cpu_count", return_value=2, create=True), \
                patch("video_meteor_core._score_candidate_proxies", return_value=[]) as score:
            buffer = _TimelapseCandidateBuffer(2, None, 0.)
            try:
                buffer.pending = {0: (self.image, self.image, self.image)}
                buffer.flush(detector, lambda _: None)
                self.assertIs(score.call_args.args[3], detector)
            finally:
                buffer.close()

    def test_scan_cancellation_releases_decoder_and_worker_threads(self):
        capture = Mock()
        capture.read.side_effect = [(True, self.image)] * 24 + [(False, None)]
        finished = []

        def buffer_with_tracking(*args):
            buffer = _TimelapseCandidateBuffer(*args)
            finished.append(buffer)
            return buffer

        def cancel(*_):
            raise RuntimeError("cancelled by caller")

        with patch("video_meteor_core.os.process_cpu_count", return_value=8, create=True), \
                patch("video_meteor_core.probe_video", return_value=VideoInfo(360, 240, 25., 24, .96)), \
                patch("video_keyframes.supports_sequential_refinement", return_value=True), \
                patch("video_meteor_core.ffprobe_executable", return_value=None), \
                patch("video_meteor_core.cv2.VideoCapture", return_value=capture), \
                patch("video_meteor_core._TimelapseCandidateBuffer", side_effect=buffer_with_tracking), \
                patch("pretrained_detection.detection_sky_mask", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "cancelled by caller"):
                analyze_video("unused", None, 0., cancel, use_gpu=False)
        capture.release.assert_called_once()
        threads = finished[0]._pool._threads
        self.assertTrue(threads)
        self.assertTrue(all(not thread.is_alive() for thread in threads))


if __name__ == "__main__":
    unittest.main()
