"""Sorting rules read the saved measurements without changing video projects."""
from copy import deepcopy
import unittest

from video_candidate_sort import (SORT_OPTIONS, candidate_group_sort_metric, candidate_sort_metric,
                                  normalize_sort_key, restore_sort_preference, sort_metric_key)
from video_metrics import visual_impact


class VideoCandidateSortTest(unittest.TestCase):
    def setUp(self):
        self.info = {"fps": 25., "width": 960, "height": 540}

    def test_only_seven_options_and_old_keys_use_separate_defaults(self):
        self.assertEqual([key for key, _ in SORT_OPTIONS],
                         ["score", "visual", "time", "duration", "brightness", "bright_area", "length"])
        for old in ("priority", "recommend", None):
            self.assertEqual(restore_sort_preference(old, False), ("score", True))
            self.assertEqual(restore_sort_preference(old, False, "visual"), ("visual", True))
        self.assertEqual(normalize_sort_key("length", "visual"), "length")
        self.assertEqual(restore_sort_preference("length", False, "visual"), ("length", False))
        self.assertEqual(restore_sort_preference("time", None), ("time", False))

    def test_flight_uses_both_inclusive_endpoints_and_excludes_afterglow(self):
        row = {"frame": 20, "last_frame": 53, "duration_s": 1.36,
               "track_lifecycle": {"flight_start_frame": 21, "flight_end_frame": 30,
                                   "afterglow_end_frame": 53}}
        before = deepcopy(row)
        self.assertEqual(candidate_sort_metric(row, "duration", self.info), .4)
        self.assertEqual(candidate_sort_metric(row, "time", self.info), .8)
        self.assertEqual(row, before)
        self.assertEqual(candidate_sort_metric({"frame": 4, "last_frame": 4}, "duration", self.info), .04)
        self.assertEqual(candidate_sort_metric({"frame": 5, "duration_s": .12}, "duration", self.info), .12)
        self.assertIsNone(candidate_sort_metric({"frame": 5}, "duration", self.info))
        self.assertIsNone(candidate_sort_metric({"frame": 5, "last_frame": 4}, "duration", self.info))
        self.assertIsNone(candidate_sort_metric({"frame": 20, "last_frame": 53,
                                                "track_lifecycle": {"flight_end_frame": 20}},
                                               "duration", self.info))

    def test_combined_flight_duration_counts_overlaps_once_and_excludes_gaps(self):
        rows = [{"frame": 10, "last_frame": 97,
                 "track_lifecycle": {"flight_start_frame": 10, "flight_end_frame": 21}},
                {"frame": 17, "last_frame": 27},
                {"frame": 40, "last_frame": 44, "decision": "edited"},
                {"frame": 61, "last_frame": 60}]
        self.assertEqual(candidate_group_sort_metric(rows, "duration", self.info), 23/25)
        self.assertEqual(candidate_group_sort_metric(rows, "time", self.info), .4)
        self.assertIsNone(candidate_group_sort_metric([{}, {}], "duration", self.info))
        self.assertIsNone(candidate_group_sort_metric(rows, "duration", {"fps": 0}))

    def test_old_measurements_reuse_visual_formula_and_keep_missing_at_tail(self):
        row = {"detected_brightness": 24., "length_px": 95.}
        self.assertEqual(candidate_sort_metric(row, "visual", self.info), visual_impact(row, self.info))
        self.assertEqual(candidate_sort_metric({**row, "visual_impact": 0.}, "visual", self.info), 0.)
        self.assertNotIn("visual_impact", row)
        self.assertIsNone(candidate_sort_metric({"brightness": 100}, "visual", self.info))
        values = [{"bright_area_px": None}, {"bright_area_px": 0.}, {},
                  {"bright_area_px": 94.}, {"bright_area_px": float("nan")}]
        measures = [candidate_sort_metric(row, "bright_area", self.info) for row in values]
        self.assertEqual(sorted(measures, key=lambda value: sort_metric_key(value, False)),
                         [0., 94., None, None, None])
        self.assertEqual(sorted(measures, key=lambda value: sort_metric_key(value, True)),
                         [94., 0., None, None, None])
        self.assertEqual(candidate_sort_metric({"lines": [[0., 0., .5, 0.]]}, "length", self.info), 479.5)

    def test_default_live_background_ranks_each_retained_track_by_visual_impact(self):
        from studio_qt.live_video_review import strongest_live_background
        from video_live_same_screen import list_selected_tracks

        def candidate(frame, visual, score, **changes):
            return {"frame": frame, "last_frame": frame + 5, "lines": [[.2, .3, .4, .3]],
                    "accepted": True, "visual_impact": visual, "score": score, **changes}

        project = {"info": self.info, "manual_ranges": [[200, 210]],
                   "candidates": [candidate(10, 34., 99, trajectory_group_id="confirmed"),
                                  candidate(16, 77., 45, trajectory_group_id="confirmed"),
                                  candidate(22, 55., 95), candidate(60, 90., 55),
                                  candidate(70, 100., 100, decision="exclude")]}
        tracks = list_selected_tracks(project)
        self.assertEqual(strongest_live_background(project, tracks), 3)
        self.assertEqual(strongest_live_background(project, tracks, [0, 2]), 0)
        self.assertEqual(strongest_live_background(project, tracks, [4, -1]), 3)
        project["candidates"][3]["decision"] = "exclude"
        self.assertEqual(strongest_live_background(project, list_selected_tracks(project)), 0)


if __name__ == "__main__":
    unittest.main()
