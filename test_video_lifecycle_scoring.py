"""Focused review checks for trajectory confidence and full event measurements."""
import unittest
from pathlib import Path
from unittest.mock import patch

from video_candidate_scoring import rescore_candidates
from video_meteor_core import VideoEvent, VideoInfo
from video_scan import _merge_adjacent, _merge_source_validated_bridges
from video_workflow import candidate_rows, scan_review


INFO = VideoInfo(960, 540, 25., 500, 20.)
LINE = [.25, .4, .32, .4]


def event(frame, last, score, line, category="meteor"):
    result = VideoEvent(frame, score, [line])
    result.last_frame = last
    result.thumbnail_frame = frame + 1
    result.category = category
    result.reason = "短线迹"
    return result


def verified_track(frame, line, brightness, area):
    result = event(frame, frame + 12, 70, line)
    result.detected_brightness, result.bright_area_px = brightness, area
    result.source_motion_evidence = {"verified": True, "direction": .98,
                                     "travel_px": 40., "flight_frames": 8}
    result.track_lifecycle = {
        "flight_start_frame": frame, "flight_end_frame": frame + 8,
        "peak_frame": frame + 1, "afterglow_end_frame": frame + 12,
        "support_frames": 8, "direction": .98, "coverage": .89,
        "fit_error_px": 1., "displacement_px": 40., "analysis_width": 960,
        "speed_stability": .84, "shape_coherence": .9,
    }
    return result


class VideoLifecycleScoringTest(unittest.TestCase):
    def test_confidence_comes_from_motion_while_visual_impact_changes(self):
        weak = verified_track(100, LINE, 20., 15.)
        bright = verified_track(180, LINE, 235., 800.)
        lamp = event(260, 264, 100, LINE)
        lamp.detected_brightness, lamp.bright_area_px = 245., 950.
        lamp.axis_direction, lamp.axis_support, lamp.ridge_ratio = .2, .9, 3.5
        dim, flare, diffuse = candidate_rows([weak, bright, lamp], INFO, 50)
        self.assertEqual(dim["score"], flare["score"])
        self.assertLess(dim["visual_impact"], flare["visual_impact"])
        self.assertLess(flare["review_priority"] - dim["review_priority"], 25.)
        self.assertGreater(dim["score"], diffuse["score"])
        self.assertFalse(diffuse["accepted"])
        self.assertEqual(dim["track_lifecycle"], weak.track_lifecycle)

    def test_both_merge_paths_keep_the_later_evidence_and_peak(self):
        for raw_bridge in (False, True):
            with self.subTest(raw_bridge=raw_bridge):
                first = event(100, 102, 100, LINE)
                second = event(105, 108, 95, [.324, .4, .395, .4])
                first.detected_brightness, first.bright_area_px = 40., 12.
                second.detected_brightness, second.bright_area_px = 240., 900.
                second.source_motion_evidence = {"verified": True, "direction": .97,
                                                 "travel_px": 19., "flight_frames": 4}
                if raw_bridge:
                    with patch("video_track_bridge.verify_short_gap", return_value=True) as verify:
                        result = _merge_source_validated_bridges([first, second], Path("mock"), INFO)
                        verify.assert_called_once()
                else:
                    result = _merge_adjacent([first, second], INFO.fps, INFO.width, INFO.height)
                self.assertEqual(result, [first])
                self.assertEqual(first.source_motion_evidence, second.source_motion_evidence)
                self.assertEqual((first.detected_brightness, first.bright_area_px, first.thumbnail_frame),
                                 (240., 900., 106))
                self.assertEqual(first.lines[0], [.25, .4, .395, .4])
                self.assertEqual(len(first.lines), 3)
                lights = [event(100 + i % 4, 108, 99, [.7, .8, .9, .8], "ground")
                          for i in range(32)]
                reviewed = candidate_rows([*result, *lights], INFO, 50)[0]
                self.assertEqual(reviewed["concurrent_ground_count"], 32)
                self.assertNotEqual(reviewed["interference_risk"], "coincident_lights")
                self.assertTrue(reviewed["accepted"])

    def test_crossing_and_parallel_tracks_survive_overlap_deduplication(self):
        first = verified_track(100, LINE, 60., 32.)
        crossing = verified_track(103, [.32, .38, .32, .51], 60., 32.)
        parallel = verified_track(102, [.25, .43, .32, .43], 60., 32.)
        duplicate = verified_track(102, [.26, .4, .313, .4], 140., 80.)
        rows = candidate_rows([first, crossing, parallel, duplicate], INFO, 50)
        self.assertEqual([row["accepted"] for row in rows], [True, True, True, False])
        self.assertEqual(rows[3]["duplicate_track_of"], 100)
        self.assertEqual(rescore_candidates(rows, INFO), rows)
        rows[3]["decision"], rows[3]["accepted"] = "meteor", True
        self.assertTrue(rescore_candidates(rows, INFO)[3]["accepted"])
        plain = [event(100, 104, 85, LINE), event(105, 108, 90, crossing.lines[0])]
        self.assertEqual(_merge_adjacent(plain, INFO.fps, INFO.width, INFO.height), plain)

    def test_old_short_motion_does_not_override_repeated_ground_lights(self):
        moving = event(100, 108, 98, LINE)
        moving.source_motion_evidence = {"verified": True, "direction": .92,
                                         "travel_px": 10., "flight_frames": 4}
        lights = [event(100 + i*8, 108 + i*8, 95, LINE, "ground") for i in range(12)]
        true_track = verified_track(100, LINE, 30., 12.)
        rows = candidate_rows([moving, true_track, *lights], INFO, 50)
        self.assertEqual(rows[0]["interference_risk"], "recurrent_light")
        self.assertFalse(rows[0]["accepted"])
        self.assertTrue(rows[1]["accepted"])

    def test_two_resolved_near_heads_are_not_demoted_as_a_single_candidate(self):
        first = verified_track(100, LINE, 95., 24.)
        nearby = verified_track(100, [.25, .403, .32, .403], 80., 17.)
        duplicate = verified_track(100, LINE, 35., 10.)
        for item, offset in ((first, 0.), (nearby, 1.7), (duplicate, .15)):
            item.track_lifecycle["head_observations"] = [[frame, 250 + (frame - 100) * 5, 216 + offset]
                                                          for frame in range(100, 109)]
        rows = candidate_rows([first, nearby, duplicate], INFO, 50)
        self.assertEqual([row["accepted"] for row in rows], [True, True, False])
        self.assertEqual(rows[2]["duplicate_track_of"], 100)

    def test_synchronous_multiframe_light_stays_out_without_penalizing_brief_trails(self):
        lamp = event(100, 105, 95, LINE)
        single = event(120, 120, 95, LINE)
        double = event(140, 141, 95, LINE)
        for item in (lamp, single, double):
            item.axis_direction, item.axis_support = 1., .818
            item.axis_synchronous_cover, item.ridge_ratio = .818, 4.
        rows = candidate_rows([lamp, single, double], INFO, 50)
        self.assertEqual([row["accepted"] for row in rows], [False, True, True])
        self.assertEqual(rows[0]["interference_risk"], "diffuse_light")
        self.assertFalse(rescore_candidates(rows, INFO, 1)[0]["accepted"])

    def test_ground_review_receives_scan_context_and_protects_verified_motion(self):
        track = verified_track(100, LINE, 25., 12.)
        lights = [event(100 + i % 4, 108, 99, [.7, .8, .9, .8], "ground")
                  for i in range(16)]
        ground_progress = lambda *_: None

        def review(project, path, progress):
            row = project["candidates"][0]
            self.assertEqual(row["concurrent_ground_count"], 16)
            self.assertEqual(row["track_lifecycle"], track.track_lifecycle)
            self.assertIs(progress, ground_progress)
            row["ground_review_risk"] = "diffuse_ground_light"
            row["ground_review_evidence"] = {"support_fraction": .05}
            return project, {"risk_count": 1, "auto_selected_risk_count": 1}

        with (patch("video_scan.scan_video", return_value=(INFO, [track, *lights])),
              patch("video_ground_review.review_ground_candidates", side_effect=review)):
            _, _, risks, report = scan_review(Path("mock"), 0, "cpu", lambda *_: None,
                                              ground_progress=ground_progress)
        self.assertEqual(risks[0], (None, {"support_fraction": .05, "verified_motion_retained": True}))
        self.assertEqual(report["risk_count"], 0)


if __name__ == "__main__":
    unittest.main()
