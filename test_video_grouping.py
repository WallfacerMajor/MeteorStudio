"""Focused R35 candidate grouping and reversible retiming checks."""

from __future__ import annotations

import unittest

import numpy as np

from video_intervals import (VideoInterval, group_intervals_for_display,
                             group_visible_candidates, source_positions)


class VideoGroupingTests(unittest.TestCase):
    def test_visible_cards_sort_and_merge_strict_gap(self):
        candidates = [
            {"frame": 50, "last_frame": 55, "accepted": False},
            {"frame": 10, "last_frame": 12, "accepted": True},
            {"frame": 37, "last_frame": 39, "accepted": False},
            {"frame": 19, "last_frame": 21, "accepted": False},
            {"frame": 20, "last_frame": 25, "accepted": True},
            {"frame": 100, "last_frame": 110, "accepted": True},
        ]
        original = [dict(item) for item in candidates]
        # At 25 fps: 13→19 is a 6-frame gap (< 1s); 26→50 is 24.
        # 26→37 is 11, but 40→50 is 10. All form one transitive group.
        groups = group_visible_candidates(candidates, [0, 4, 1, 3, 2], 25, True, 1)
        self.assertEqual(groups, [{"members": (1, 3, 4, 2, 0), "start": 10,
                                   "end": 56, "representative_index": 1, "count": 5}])
        self.assertEqual(candidates, original)
        self.assertEqual(len(group_visible_candidates(candidates, [0, 4, 1, 3, 2],
                                                       25, False, 1)), 5)
        self.assertEqual(group_visible_candidates(candidates, [1, 0, 5], 25, True, 1)[0]["members"], (1,))
        # 13→38 is exactly 25 frames and must not join.
        self.assertEqual(len(group_visible_candidates([
            {"frame": 10, "last_frame": 12}, {"frame": 38, "last_frame": 39}],
            [0, 1], 25, True, 1)), 2)

    def test_interval_bridge_preserves_base_and_speed(self):
        base = [VideoInterval(0, 10, "nonmeteor", 8),
                VideoInterval(10, 13, "meteor", 1),
                VideoInterval(13, 20, "nonmeteor", 30),
                VideoInterval(20, 24, "meteor", 1),
                VideoInterval(24, 35, "nonmeteor", 8),
                VideoInterval(35, 39, "meteor", .5),
                VideoInterval(39, 45, "nonmeteor", 12),
                VideoInterval(45, 49, "meteor", .75),
                VideoInterval(49, 60, "nonmeteor", 8)]
        snapshot = [(x.start, x.end, x.kind, x.peak) for x in base]
        effective, mapping = group_intervals_for_display(base, 60, 25, True, 1)
        self.assertEqual((effective[1].start, effective[1].end, effective[1].kind,
                          effective[1].peak), (10, 35, "meteor", 1))
        self.assertEqual(mapping[1], (1, 2, 3, 4))
        self.assertEqual([(x.start, x.end, x.peak) for x in effective if x.kind == "meteor"],
                         [(10, 35, 1), (35, 39, .5), (39, 45, 1), (45, 49, .75)])
        self.assertEqual([(x.start, x.end, x.kind, x.peak) for x in base], snapshot)
        plain, plain_map = group_intervals_for_display(base, 60, 25, False, 1)
        self.assertEqual([(x.start, x.end, x.kind, x.peak) for x in plain], snapshot)
        self.assertEqual(plain_map, [(i,) for i in range(len(base))])
        self.assertIsNot(plain[1], base[1])
        self.assertTrue(np.all(np.diff(source_positions(effective, 60, 25)) >= 0))

    def test_exact_threshold_does_not_bridge(self):
        base = [VideoInterval(0, 10, "meteor", 1),
                VideoInterval(10, 35, "nonmeteor", 8),
                VideoInterval(35, 40, "meteor", 1)]
        effective, mapping = group_intervals_for_display(base, 40, 25, True, 1)
        self.assertEqual([(x.kind, x.peak) for x in effective],
                         [(x.kind, x.peak) for x in base])
        self.assertEqual(mapping, [(0,), (1,), (2,)])

    def test_decimal_threshold_matches_clip_export_rule(self):
        # 7 / 25 is exactly the UI's 0.28-second threshold. Multiplying the
        # threshold by fps first may round upward and merge this incorrectly.
        candidates = [{"frame": 0, "last_frame": 2},
                      {"frame": 10, "last_frame": 11}]
        self.assertEqual(len(group_visible_candidates(candidates, [0, 1],
                                                       25, True, .28)), 2)
        base = [VideoInterval(0, 3, "meteor", 1),
                VideoInterval(3, 10, "nonmeteor", 8),
                VideoInterval(10, 12, "meteor", 1)]
        effective, _ = group_intervals_for_display(base, 12, 25, True, .28)
        self.assertEqual([item.kind for item in effective],
                         ["meteor", "nonmeteor", "meteor"])

    def test_dense_continuous_candidates_remain_navigable(self):
        dense = [{"frame": i * 2, "last_frame": i * 2 + 1} for i in range(120)]
        groups = group_visible_candidates(dense, list(range(len(dense))), 25, True, 1)
        self.assertEqual(sum(item["count"] for item in groups), len(dense))
        self.assertTrue(all(item["count"] <= 32 and (item["end"] - item["start"]) / 25 <= 10
                            for item in groups))
        self.assertGreater(len(groups), 1)

    def test_same_frame_and_contained_tracks_never_split(self):
        candidates = [{"frame": i, "last_frame": i + 1} for i in range(32)]
        candidates.extend([{"frame": 31, "last_frame": 40},
                           {"frame": 32, "last_frame": 33}])
        groups = group_visible_candidates(candidates, list(range(len(candidates))), 25, True, 1)
        self.assertEqual(groups[0]["members"], tuple(range(34)))


if __name__ == "__main__":
    unittest.main()
