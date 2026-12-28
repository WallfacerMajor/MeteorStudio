import json
import os
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from background_tasks import CancellationToken
from meteor_composer_core import detect_trails
from meteor_screening_core import (
    IMAGE_SUFFIXES, RAW_SUFFIXES, ScreeningCandidate, ScreeningResult,
    discover_screening_sources, mark_temporal_repeats, temporal_reference,
    screening_memory_budgets, screening_worker_counts, save_screening_diagnostic_event,
    suppress_dense_temporal_clutter, suppress_repeating_low_confidence_tracks,
    run_screening_analysis, trim_array_cache,
)
from meteor_learning import build_screening_feedback_dataset
from screening_selection import confirmed_track_item


class TemporalReferenceTests(unittest.TestCase):
    def test_native_analysis_error_retries_then_keeps_persistent_failure_for_review(self):
        for persistent in (False, True):
            with self.subTest(persistent=persistent), tempfile.TemporaryDirectory() as directory:
                source = Path(directory)
                for index in range(3):
                    image = np.full((60, 90, 3), 12 + index, np.uint8)
                    self.assertTrue(cv2.imwrite(str(source / f"frame_{index}.png"), image))
                attempts = []
                events = []

                def detect(current, reference, **options):
                    if current[0, 0, 0] == 13:
                        attempts.append(13)
                        if persistent or len(attempts) == 1:
                            raise cv2.error("native frame analysis failed")
                    return detect_trails(current, reference, **options)

                with patch.dict(os.environ, {"METEOR_DISABLE_PRETRAINED": "1",
                                             "METEOR_CACHE_DISABLE": "1"}), patch(
                        "meteor_composer_core.detect_trails", side_effect=detect):
                    run_screening_analysis(
                        source, 1, str(source), CancellationToken("analysis", 1),
                        "快速预筛", None, events.append, 32 << 20,
                    )
                self.assertFalse([event for event in events if event[0] == "analysis_error"], events)
                finished, = [event for event in events if event[0] == "analysis_finished"]
                self.assertEqual(len(finished[3]), 3)
                self.assertEqual(attempts, [13, 13])
                failed = next(item for item in finished[3] if Path(item.path).name == "frame_1.png")
                self.assertEqual(failed.score, 100 if persistent else 0)
                self.assertEqual(failed.candidates, [])
                self.assertEqual(len(finished[6]["analysis_errors"]), int(persistent))
                if persistent:
                    self.assertIn("必须人工复核", failed.note)

    def test_confirmed_track_export_keeps_only_user_confirmed_meteors(self):
        item = confirmed_track_item(Path("D:/shoot/frame.arw"), "frame.arw", {
            "analysis_width": 101, "analysis_height": 51,
            "candidates": [
                {"start": [10, 5], "end": [90, 45], "score": 88, "label": "meteor"},
                {"start": [1, 1], "end": [2, 2], "score": 77, "label": "not_meteor"},
                {"start": [3, 3], "end": [4, 4], "score": 66, "label": ""},
            ],
        })
        self.assertIsNotNone(item)
        self.assertEqual(len(item["tracks"]), 1)
        self.assertEqual(item["tracks"][0]["start_normalized"], [0.1, 0.1])
        self.assertTrue(item["tracks"][0]["locked"])

    def test_diagnostic_events_append_without_copying_source_material(self):
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "diagnostic.json"
            source = Path(folder) / "frame.arw"
            source.write_bytes(b"read-only-original")
            before = source.read_bytes()
            save_screening_diagnostic_event({
                "id": "false-positive", "source_path": str(source),
                "error_type": "false_positive_rejected_candidate",
            }, destination)
            save_screening_diagnostic_event({
                "id": "false-negative", "source_path": str(source),
                "error_type": "false_negative_manual_mark",
            }, destination)
            payload = json.loads(destination.read_text(encoding="utf-8"))
            after = source.read_bytes()
        self.assertEqual([item["id"] for item in payload], [
            "false-positive", "false-negative",
        ])
        self.assertEqual(after, before)

    def test_discovery_collapses_same_stem_raw_jpeg_and_keeps_raw_as_original(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            for name in (
                "DSC0001.ARW", "DSC0001.JPG", "DSC0002.NEF",
                "._DSC0001.ARW", "note.txt",
            ):
                (source / name).touch()
            discovered = sorted(discover_screening_sources(source), key=lambda item: item.path.name)
        self.assertEqual(len(discovered), 2)
        self.assertEqual(discovered[0].path.name, "DSC0001.ARW")
        self.assertEqual(discovered[0].proxy_path.name, "DSC0001.JPG")
        self.assertEqual(discovered[1].path.name, "DSC0002.NEF")
        self.assertEqual(discovered[1].proxy_path.name, "DSC0002.NEF")

    def test_screening_cache_budgets_are_bounded_and_adaptive(self):
        low_proxy, low_full = screening_memory_budgets(
            available_memory=3 << 30, total_memory=8 << 30,
        )
        high_proxy, high_full = screening_memory_budgets(
            available_memory=24 << 30, total_memory=32 << 30,
        )
        self.assertGreaterEqual(low_proxy, 64 << 20)
        self.assertLessEqual(high_proxy, 512 << 20)
        self.assertGreaterEqual(low_full, 384 << 20)
        self.assertGreater(high_full, low_full)
        self.assertLessEqual(high_full, 16 << 30)

    def test_screening_workers_scale_with_cpu_but_remain_memory_bounded(self):
        self.assertEqual(
            screening_worker_counts(
                100, logical_cpus=20, physical_cpus=14,
                available_memory=8 << 30,
            ),
            (10, 3),
        )
        self.assertEqual(
            screening_worker_counts(
                100, logical_cpus=20, physical_cpus=14,
                available_memory=1 << 30,
            ),
            (2, 1),
        )
        self.assertEqual(
            screening_worker_counts(
                3, logical_cpus=20, physical_cpus=14,
                available_memory=8 << 30,
            ),
            (3, 1),
        )
        self.assertEqual(
            screening_worker_counts(
                100, logical_cpus=32, physical_cpus=24,
                available_memory=32 << 30,
            ),
            (16, 8),
        )
        self.assertEqual(
            screening_worker_counts(
                100, logical_cpus=4, physical_cpus=2,
                available_memory=8 << 30,
            ),
            (1, 1),
        )

    def test_proxy_cache_is_trimmed_by_bytes(self):
        cache = OrderedDict(
            (str(index), np.zeros((100, 100, 3), dtype=np.uint8))
            for index in range(4)
        )
        total = trim_array_cache(cache, 65_000)
        self.assertLessEqual(total, 65_000)
        self.assertEqual(list(cache), ["2", "3"])

    def test_common_sony_nikon_canon_raw_formats_are_accepted(self):
        expected = {".arw", ".nef", ".nrw", ".cr2", ".cr3", ".crw"}
        self.assertTrue(expected.issubset(RAW_SUFFIXES))
        self.assertTrue(expected.issubset(IMAGE_SUFFIXES))

    def test_neighbor_median_excludes_current_frame_meteor(self):
        base = np.full((180, 280, 3), 12, dtype=np.uint8)
        for x, y in ((30, 25), (80, 42), (140, 65), (210, 38), (245, 92), (55, 115)):
            cv2.circle(base, (x, y), 2, (190, 190, 190), -1, cv2.LINE_AA)
        current = base.copy()
        cv2.line(current, (48, 130), (230, 82), (245, 248, 255), 4, cv2.LINE_AA)
        reference, displacement = temporal_reference(current, [base.copy() for _ in range(4)])
        self.assertLess(displacement, 1.2)
        self.assertLess(int(reference[108, 135].max()), 40)
        self.assertGreater(int(current[108, 135].max()), 180)

    def test_high_scoring_consistent_motion_is_lowered_but_reviewable(self):
        results = [ScreeningResult(str(i), [ScreeningCandidate((20+i*40, 60), (75+i*40, 60), 88)], 88) for i in range(4)]
        mark_temporal_repeats(results, (180, 300))
        self.assertTrue(all(len(result.candidates) == 1 for result in results))
        self.assertTrue(all(result.score == 49 for result in results))
        self.assertTrue(all(result.candidates[0].detection_score == 88 for result in results))
        self.assertTrue(all(result.candidates[0].temporal_status == "continuous_motion" for result in results))

    def test_same_direction_different_tracks_do_not_form_aircraft_motion(self):
        results = [ScreeningResult(str(i), [ScreeningCandidate((20+i*40, 30+i*35), (75+i*40, 30+i*35), 88)], 88) for i in range(4)]
        mark_temporal_repeats(results, (180, 300))
        self.assertTrue(all(len(result.candidates) == 1 for result in results))

    def test_aircraft_in_same_photo_does_not_penalize_independent_meteor(self):
        results = [ScreeningResult(str(i), [ScreeningCandidate((20+i*40, 60), (75+i*40, 60), 88)], 88) for i in range(4)]
        meteor = ScreeningCandidate((60, 125), (140, 100), 65)
        results[1].candidates.append(meteor)
        mark_temporal_repeats(results, (180, 300))
        self.assertIs(results[1].candidates[0], meteor)
        self.assertEqual(len(results[1].candidates), 2)
        moving = results[1].candidates[1]
        self.assertEqual((moving.score, moving.detection_score, moving.temporal_status),
                         (49, 88, "continuous_motion"))
        self.assertEqual(results[1].score, 65)

    def test_temporal_repeat_marks_probable_aircraft_sequence(self):
        results = []
        for index in range(3):
            candidate = ScreeningCandidate(
                (20 + index * 25, 60), (100 + index * 25, 70), 82
            )
            results.append(ScreeningResult(f"frame_{index}.tif", [candidate], 82))
        mark_temporal_repeats(results, (180, 300))
        self.assertGreaterEqual(results[1].temporal_hits, 2)
        # Broad direction similarity is a review hint, not a photo-wide score
        # deduction; a two-frame hint cannot decide a trajectory's identity.
        self.assertEqual(results[1].score, 82)
        self.assertEqual(results[1].candidates[0].temporal_status, "possible_motion")

    def test_7246_style_weak_moving_track_is_not_kept_as_meteor_candidate(self):
        results = []
        tracks = (
            ((402, 113), (429, 101), 36),
            ((435, 99), (462, 89), 38),
            ((469, 87), (488, 79), 18),
        )
        for index, (start, end, score) in enumerate(tracks):
            candidate = ScreeningCandidate(start, end, score)
            results.append(ScreeningResult(f"DSC0724{4 + index}.ARW", [candidate], score))
        mark_temporal_repeats(results, (935, 1400))
        self.assertEqual([result.candidates for result in results], [[], [], []])
        self.assertEqual([result.score for result in results], [0, 0, 0])
        self.assertTrue(all("自动排除" in result.note for result in results))

    def test_old_single_candidate_checkpoint_gets_same_repeat_cleanup(self):
        candidate = ScreeningCandidate((469, 87), (488, 79), 18)
        result = ScreeningResult(
            "DSC07246.ARW", [candidate], 0, temporal_hits=2,
            note="疑似连续飞机/卫星，请复查",
        )
        removed = suppress_repeating_low_confidence_tracks(result)
        self.assertEqual(removed, 1)
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.score, 0)

    def test_repeat_cleanup_preserves_high_confidence_and_explicit_labels(self):
        candidates = [
            ScreeningCandidate((10, 10), (80, 20), 72),
            ScreeningCandidate((20, 30), (90, 40), 18, label="meteor"),
            ScreeningCandidate((30, 50), (100, 60), 12, manual=True),
        ]
        result = ScreeningResult("protected.ARW", candidates.copy(), 72, temporal_hits=6)
        removed = suppress_repeating_low_confidence_tracks(result, [3, 3, 3])
        self.assertEqual(removed, 0)
        self.assertEqual(result.candidates, candidates)

    def test_dense_temporal_cloud_edges_are_suppressed_but_positive_meteor_remains(self):
        cloud_features = [0.0] * 34
        cloud_features[29] = 0.48
        cloud_features[30] = 0.52
        cloud_features[31] = -2.0
        meteor_features = [0.0] * 34
        meteor_features[29] = 0.95
        meteor_features[30] = 0.05
        meteor_features[31] = 8.0
        candidates = [
            ScreeningCandidate(
                (20 + index * 15, 50), (60 + index * 15, 54), 32,
                features=cloud_features.copy(),
            )
            for index in range(7)
        ]
        meteor = ScreeningCandidate(
            (40, 110), (180, 85), 48, features=meteor_features,
        )
        candidates.append(meteor)
        result = ScreeningResult(
            "cloudy.arw", candidates, 48, temporal_hits=24,
        )
        removed = suppress_dense_temporal_clutter(
            result, [3, 4, 3, 4, 2, 3, 4, 2],
        )
        self.assertEqual(removed, 7)
        self.assertEqual(result.candidates, [meteor])
        self.assertEqual(result.score, 48)

    def test_learning_uses_only_explicit_candidate_labels(self):
        feature_names = [f"f{index}" for index in range(4)]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "feedback.json"
            path.write_text(json.dumps([
                {"id": "exact", "source_path": "a.arw", "label": 1,
                 "features": [1, 2, 3, 4], "legacy": 0.8},
                {"id": "image-only", "source_path": "b.arw", "decision": "accept",
                 "features": [4, 3, 2, 1]},
            ]), encoding="utf-8")
            data = build_screening_feedback_dataset({
                "ML_FEATURE_NAMES": feature_names,
                "screening_feedback_path": path,
            })
        self.assertEqual(data["x"].shape, (1, 4))
        self.assertEqual(data["y"].tolist(), [1])

if __name__ == "__main__":
    unittest.main()
