"""Focused R26 checks for review scores and fixed meteor cadence."""

import unittest

from video_candidate_scoring import rescore_candidate, rescore_candidates, rescore_project_data


INFO = {"width": 3840, "height": 2160, "fps": 25.0, "frames": 1000}


def candidate(frame, score, category, reason="", x=.4, y=.4, decision="auto", accepted=False):
    return {"frame": frame, "last_frame": frame + 2, "lines": [[x, y, x + .05, y]],
            "score": score, "category": category, "reason": reason,
            "decision": decision, "accepted": accepted}


class CandidateScoringTests(unittest.TestCase):
    def test_strength_is_preserved_and_cluster_risk_never_reenters_via_threshold(self):
        ground = rescore_candidate(candidate(10, 100, "ground"), INFO, threshold=1)
        diffuse = rescore_candidate(candidate(12, 100, "suspected", "线迹两侧同时增亮，需复核扩散灯光"),
                                    INFO, nearby_ground_count=3, threshold=1)
        self.assertEqual((ground["original_score"], ground["score"], ground["accepted"]), (100, 18, False))
        self.assertEqual((diffuse["original_score"], diffuse["score"], diffuse["accepted"]), (100, 34, False))
        self.assertEqual(rescore_candidate(diffuse, INFO, threshold=1), diffuse)
        manual = candidate(12, 100, "suspected", "线迹两侧同时增亮，需复核扩散灯光",
                           decision="meteor", accepted=True)
        self.assertTrue(rescore_candidate(manual, INFO, threshold=100)["accepted"])

    def test_isolated_diffuse_hint_keeps_weak_line_until_independent_light_evidence(self):
        weak = candidate(12, 54, "suspected", "线迹两侧同时增亮，需复核扩散灯光")
        isolated = rescore_candidate(weak, INFO, nearby_ground_count=0,
                                     nearby_diffuse_count=1, concurrent_ground_count=1)
        self.assertTrue(isolated["accepted"])
        self.assertEqual(isolated["original_score"], 54)
        self.assertEqual(isolated["interference_risk"], "isolated_weak_line")
        clustered = rescore_candidate(weak, INFO, nearby_ground_count=3,
                                      nearby_diffuse_count=1, concurrent_ground_count=9)
        self.assertEqual((clustered["score"], clustered["auto_eligible"], clustered["accepted"]),
                         (34, False, False))
        self.assertEqual(rescore_candidate(isolated, INFO), isolated)

    def test_repeated_light_is_spatial_temporal_not_screen_height(self):
        tracks = [candidate(20 + index * 5, 70, "ground", x=.2, y=.2)
                  for index in range(12)]
        tracks += [candidate(47, 95, "meteor", x=.2, y=.2),
                   candidate(47, 52, "meteor", x=.8, y=.8)]
        result = rescore_candidates(tracks, INFO, 50)
        self.assertEqual(result[-2]["interference_risk"], "recurrent_light")
        self.assertFalse(result[-2]["accepted"])
        self.assertEqual(result[-1]["score"], 52)
        self.assertTrue(result[-1]["accepted"])

    def test_project_rescore_is_pure_idempotent_and_keeps_nonmeteor_speed(self):
        source = {"info": {**INFO, "frames": 100}, "sensitivity": 50,
                  "manual_ranges": [], "candidates": [candidate(25, 55, "meteor")],
                  "intervals": [{"start": 0, "end": 25, "kind": "nonmeteor", "peak": 7.0},
                                {"start": 25, "end": 28, "kind": "meteor", "peak": 2.0},
                                {"start": 28, "end": 100, "kind": "nonmeteor", "peak": 9.0}]}
        first = rescore_project_data(source)
        second = rescore_project_data(first)
        self.assertEqual(first, second)
        self.assertNotIn("original_score", source["candidates"][0])
        self.assertEqual([(item["kind"], item["peak"]) for item in first["intervals"]],
                         [("nonmeteor", 7.0), ("meteor", 1.0), ("nonmeteor", 9.0)])

    def test_manual_boundary_and_each_meteor_slow_speed_survive_rescore(self):
        source = {"info": {**INFO, "frames": 100}, "sensitivity": 50,
                  "manual_ranges": [[25, 34]],
                  "candidates": [candidate(25, 55, "meteor", decision="edited", accepted=False),
                                 candidate(36, 55, "meteor", accepted=True)],
                  "intervals": [{"start": 0, "end": 25, "kind": "nonmeteor", "peak": 7.0},
                                {"start": 25, "end": 34, "kind": "meteor", "peak": .5},
                                {"start": 34, "end": 36, "kind": "nonmeteor", "peak": 8.0},
                                {"start": 36, "end": 39, "kind": "meteor", "peak": .75},
                                {"start": 39, "end": 100, "kind": "nonmeteor", "peak": 9.0}]}
        first = rescore_project_data(source)
        self.assertEqual(first, rescore_project_data(first))
        self.assertEqual(first["manual_ranges"], [[25, 34]])
        self.assertFalse(first["candidates"][0]["accepted"])
        self.assertEqual([(item["start"], item["end"], item["peak"])
                          for item in first["intervals"] if item["kind"] == "meteor"],
                         [(25, 34, .5), (36, 39, .75)])
        self.assertEqual([item["peak"] for item in first["intervals"] if item["kind"] == "nonmeteor"],
                         [7.0, 8.0, 9.0])


if __name__ == "__main__":
    unittest.main()
