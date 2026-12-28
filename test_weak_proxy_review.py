"""Focused tests for the optional proxy-only weak review path."""
import json
import unittest

import cv2
import numpy as np

from meteor_screening_core import (ScreeningResult, screening_json_default,
                                   screening_result_from_json)
from weak_proxy_review import analyze_three, compact_regions, rank_short_summaries


def _row(x, y, score):
    return [[x - 8, y - 4, x + 8, y + 4, x, y, 18.0, score, .01, .9]]


class WeakProxyReviewTests(unittest.TestCase):
    def test_short_transient_from_two_sided_positive_difference(self):
        rng = np.random.default_rng(912)
        background = np.full((128, 128), 30, np.uint8)
        for x, y in rng.integers(5, 120, (50, 2)):
            cv2.circle(background, (int(x), int(y)), 1, 85, -1)
        before = cv2.cvtColor(background, cv2.COLOR_GRAY2RGB)
        center = before.copy()
        cv2.line(center, (30, 50), (49, 63), (100, 100, 100), 1)
        result = analyze_three(before, center, before, np.full((128, 128), 255, np.uint8))
        self.assertTrue(any(np.linalg.norm(np.asarray(p["midpoint"]) - (39.5, 56.5)) < 5
                            for p in result["regions"]))
        blocked = analyze_three(before, center, before, np.zeros((128, 128), np.uint8))
        self.assertEqual(blocked["regions"], [])

    def test_sequence_budget_and_real_indices(self):
        summaries = [[] for _ in range(65)]
        summaries[8] = _row(60, 60, 25)
        summaries[20] = _row(70, 100, 10)
        summaries[52] = _row(80, 70, 15)
        eligible = set(range(1, 64))
        ranked = rank_short_summaries(summaries, eligible, [(128, 128)] * 65)
        self.assertEqual([item["index"] for item in ranked["selected"]], [8, 52])
        self.assertEqual(len(ranked["frames"]), len(eligible))

    def test_bounded_raw_summary_and_final_serialization(self):
        proposal = {"start": [2, 3], "end": [20, 13], "midpoint": [11, 8],
                    "length": 20.6, "score": 12.5, "local_density": .03,
                    "difference_agreement": .82}
        packed = compact_regions([proposal] * 120)
        self.assertEqual(len(packed), 96)
        result = ScreeningResult("frame.arw", [], 0, weak_regions=packed[:1],
                                 weak_evaluated=True)
        raw = json.loads(json.dumps(result, default=screening_json_default))
        self.assertIn("weak_regions", raw)
        self.assertTrue(raw["weak_evaluated"])
        loaded = screening_result_from_json(raw, raw=True)
        self.assertEqual(loaded.weak_regions, packed[:1])
        self.assertTrue(loaded.weak_evaluated)
        loaded.weak_regions.clear()
        loaded.weak_evaluated = False
        final = json.loads(json.dumps(loaded, default=screening_json_default))
        self.assertNotIn("weak_regions", final)
        self.assertNotIn("weak_evaluated", final)


if __name__ == "__main__":
    unittest.main()
