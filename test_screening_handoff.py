import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from meteor_screening_core import ScreeningCandidate, ScreeningResult, screening_result_from_json
from screening_handoff import build_screening_handoff
from meteor_composer_core import Stroke, screening_rejected_track_match


class ScreeningHandoffTests(unittest.TestCase):
    def test_exact_selection_retains_all_reviews_but_only_confirmed_positive_tracks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b, c, d = [root / f"{name}.arw" for name in "abcd"]
            results = [
                ScreeningResult(str(a), [
                    ScreeningCandidate((1, 1), (20, 20), 80, label="meteor", manual=True),
                    ScreeningCandidate((2, 1), (15, 2), 60, label="not_meteor"),
                    ScreeningCandidate((3, 1), (18, 2), 55),
                ], 90, analysis_width=100, analysis_height=100),
                ScreeningResult(str(b), [ScreeningCandidate((1, 1), (20, 20), 95)], 95,
                                analysis_width=100, analysis_height=100),
                ScreeningResult(str(c), [], 10, analysis_width=100, analysis_height=100),
                ScreeningResult(str(d), [
                    ScreeningCandidate((5, 5), (50, 50), 88, label="meteor"),
                    ScreeningCandidate((8, 12), (40, 12), 77, label="not_meteor"),
                ], 90, analysis_width=100, analysis_height=100),
            ]
            handoff = build_screening_handoff(
                results, {str(a): "reject", str(c): "accept"},
                {str(a): "manual", str(c): "manual"}, 50,
            )
            self.assertEqual(handoff["source_paths"], [str(b), str(c), str(d)])
            self.assertEqual(handoff["reviews"][str(a)]["decision"], "reject")
            self.assertEqual(handoff["reviews"][str(a)]["candidates"][1]["label"], "not_meteor")
            self.assertEqual(handoff["reviews"][str(c)]["decision_source"], "manual")
            self.assertEqual(len(handoff["confirmed_tracks"]["items"]), 1)
            self.assertEqual(len(handoff["confirmed_tracks"]["items"][0]["tracks"]), 1)

    def test_saved_automatic_scores_are_idempotent_on_reopen(self):
        with tempfile.TemporaryDirectory() as folder:
            result = ScreeningResult(str(Path(folder) / "a.arw"), [
                ScreeningCandidate((1, 1), (8, 8), 71),
            ], 71, analysis_width=100, analysis_height=100)
            restored = screening_result_from_json(asdict(result))
            self.assertEqual(asdict(restored), asdict(result))

    def test_rejected_track_match_does_not_hide_parallel_neighbour(self):
        review = {"analysis_width": 1001, "analysis_height": 1001,
                  "candidates": [{"start": [100, 100], "end": [300, 100],
                                  "label": "not_meteor"},
                                 {"start": [100, 115], "end": [300, 115],
                                  "label": "meteor"}]}
        rejected = Stroke([(0.095, 0.100), (0.305, 0.100)], 12, 5)
        neighbour = Stroke([(0.100, 0.115), (0.300, 0.115)], 12, 5)
        self.assertTrue(screening_rejected_track_match(rejected, review))
        self.assertFalse(screening_rejected_track_match(neighbour, review))
        review["candidates"][0]["aligned_start_normalized"] = [0.4, 0.4]
        review["candidates"][0]["aligned_end_normalized"] = [0.6, 0.4]
        self.assertFalse(screening_rejected_track_match(rejected, review))
        self.assertTrue(screening_rejected_track_match(
            Stroke([(0.395, 0.4), (0.605, 0.4)], 12, 5), review))


if __name__ == "__main__":
    unittest.main()
