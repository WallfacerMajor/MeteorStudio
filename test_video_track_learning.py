"""Regression tests for shared optical evidence and explicit trajectory learning."""
from pathlib import Path
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from meteor_track_physics import (CORRIDOR_FEATURES, fit_point_psf, measure_track,
                                  physical_penalty, radiant_bonuses)
from video_track_learning import feedback_status, load_model, personal_probability, record_label, train_feedback


class TrackPhysicsTests(unittest.TestCase):
    def test_psf_uses_measured_velocity_and_cross_section(self):
        yy, xx = np.mgrid[-10:11, -10:11]
        signal = 100 * np.exp(-.5 * ((xx / 3.)**2 + (yy / 1.1)**2))
        aligned = fit_point_psf(signal, velocity=(5., 0.))
        cross = fit_point_psf(signal, velocity=(0., 5.))
        self.assertGreater(aligned["psf_axis_match"], .99)
        self.assertLess(cross["psf_axis_match"], .01)
        self.assertLess(aligned["psf_cross_fwhm_px"], cross["psf_cross_fwhm_px"] * .60)

    def test_skyline_crossing_and_fixed_colored_edge(self):
        base = np.full((96, 150, 3), 18, dtype=np.uint8)
        ground = np.zeros(base.shape[:2], dtype=np.float32)
        ground[43:] = .97
        meteor = base.copy()
        cv2.line(meteor, (22, 31), (115, 58), (31, 43, 33), 1, cv2.LINE_AA)
        line = (22 / 149, 31 / 95, 115 / 149, 58 / 95)
        narrow = measure_track([base, meteor, base], line, base, ground=ground)
        self.assertEqual(len(narrow["vector"]), CORRIDOR_FEATURES)
        self.assertEqual(narrow["ground_min"], 0.)
        self.assertGreater(narrow["ground_probability"], .25)
        self.assertEqual(physical_penalty(narrow, mode="timelapse"), 0.)

        lights = base.copy()
        lights[67:] += 18
        changed = lights.copy()
        changed[67:] += np.asarray([2, 21, 66], dtype=np.uint8)
        nuisance = measure_track([lights, changed, lights], (.10, 67 / 95, .84, 67 / 95),
                                 lights, ground=ground)
        self.assertGreater(nuisance["fixed_edge"], .85)
        self.assertGreaterEqual(physical_penalty(nuisance, mode="timelapse"), .9)

    def test_radiant_only_promotes_consistent_weak_motion(self):
        def track(ident, direction, distance, *, seed=True, speed_factor=1.):
            axis = np.array([np.cos(direction), np.sin(direction)])
            point = np.array([-.2, -.15])
            ends = np.r_[point + axis * (distance - .03), point + axis * (distance + .03)]
            speed = .42 * distance / np.sqrt(1. + distance**2) * speed_factor
            return {"id": ident, "line": ends, "speed": speed, "seed": seed, "directed": True}

        tracks = [track(i, direction, .33 + i * .035)
                  for i, direction in enumerate(np.linspace(-.8, 1.9, 7))]
        tracks.extend((track(10, .7, .40, seed=False),
                       track(11, .7, .40, seed=False, speed_factor=.2)))
        unrelated = track(12, .7, .40, seed=False)
        unrelated["line"][2:] += (.05, -.08)
        bonuses = radiant_bonuses([*tracks, unrelated])
        self.assertEqual(set(bonuses), {10})


class TrackLearningTests(unittest.TestCase):
    def test_live_default_weak_review_matches_explicit_learning_pixels(self):
        from dataclasses import asdict

        from video_ground_review import review_ground_candidates
        from video_meteor_core import probe_video
        from video_track_learning import source_track_features

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25., (320, 240))
            if not writer.isOpened():
                self.skipTest("MJPG encoding unavailable")
            for i in range(29):
                image = np.full((240, 320, 3), 18, dtype=np.uint8)
                if 6 <= i <= 22:
                    cv2.circle(image, (60 + 5 * (i - 6), 100), 2, (110, 160, 207), -1)
                writer.write(image)
            writer.release()
            info = probe_video(path)
            line = [60 / 320, 100 / 240, 140 / 320, 100 / 240]
            candidate = {"frame": 6, "last_frame": 22, "lines": [line],
                         "category": "suspected", "score": 46, "decision": "auto"}
            data = {"info": asdict(info), "candidates": [candidate]}
            with patch.dict(os.environ, {"METEOR_TRACK_LEARNING_DIR": str(Path(directory) / "models")}):
                reviewed, report = review_ground_candidates(data, path, scene_evidence=None)
                detected = reviewed["candidates"][0]["ground_review_evidence"]
                feedback = source_track_features(path, line, 6, 22, "live")
                self.assertEqual(report["reviewed_count"], 1)
                self.assertEqual(len(detected["vector"]), CORRIDOR_FEATURES)
                self.assertEqual(detected["vector"], feedback["vector"])

    def test_source_group_copy_explicit_labels_and_install(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            samples = root / "personal"
            with patch.dict(os.environ, {"METEOR_TRACK_LEARNING_DIR": str(samples)}):
                self.assertFalse(feedback_status("timelapse")["trained"])
                self.assertIsNone(load_model("timelapse"))
                self.assertFalse(samples.exists())
                videos = []
                line = (.1, .2, .3, .4)
                for source in range(3):
                    path = root / f"source-{source}.mp4"
                    path.write_bytes(bytes([source]) * 500000)
                    videos.append(path)
                    for row in range(6):
                        label = "meteor" if row < 3 else "not_meteor"
                        vector = np.full(CORRIDOR_FEATURES, .8 if row < 3 else -.8, dtype=float)
                        record_label(path, "timelapse", row, line, label,
                                     evidence={"vector": vector.tolist()})
                alias = root / "same-content.mp4"
                shutil.copyfile(videos[0], alias)
                record_label(alias, "timelapse", 0, (.3, .4, .1, .2), "meteor",
                             evidence={"vector": [.8] * CORRIDOR_FEATURES})
                status = feedback_status("timelapse")
                self.assertEqual((status["sources"], status["positive"], status["negative"]), (3, 9, 9))
                with self.assertRaisesRegex(ValueError, "明确标记"):
                    record_label(alias, "timelapse", 0, line, "keep", evidence={"vector": [.8] * CORRIDOR_FEATURES})
                self.assertTrue(train_feedback("timelapse")["installed"])
                model = load_model("timelapse")
                self.assertGreater(personal_probability(model, {"vector": [.8] * CORRIDOR_FEATURES}), .8)
                self.assertLess(personal_probability(model, {"vector": [-.8] * CORRIDOR_FEATURES}), .2)
                self.assertFalse(feedback_status("live")["trained"])


if __name__ == "__main__":
    unittest.main()
