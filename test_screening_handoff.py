import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_screening import (
    MeteorScreeningWindow, ScreeningCandidate, ScreeningResult, screening_source_key,
)
from screening_handoff import build_screening_handoff
from meteor_composer import MeteorComposer, Stroke, screening_rejected_track_match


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
            window = SimpleNamespace(_candidate_from_json=MeteorScreeningWindow._candidate_from_json)
            restored = MeteorScreeningWindow._results_from_payload(
                window, [asdict(result)], screening_source_key(folder)
            )
            self.assertEqual(asdict(restored[0]), asdict(result))

    def test_real_tk_composer_handoff_keeps_exact_set_and_snapshots_old_project(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "source"
            source.mkdir()
            for name in ("one", "two", "three"):
                tifffile.imwrite(source / f"{name}.tif", np.full((64, 64, 3), 1000, np.uint16))
            base = root / "base.tif"
            tifffile.imwrite(base, np.full((64, 64, 3), 500, np.uint16))
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(
                MeteorComposer, "_setup_autosave"
            ):
                app = MeteorComposer()
            try:
                app.autosave_path = root / "isolated_autosave.json"
                old = str(source / "three.tif")
                app.files = [Path(old)]
                app.strokes[old] = [Stroke([(0.1, 0.1), (0.8, 0.8)], 12, 5)]
                paths = [str(source / "one.tif"), str(source / "two.tif")]
                handoff = {"format": "meteor-screening-handoff-v1", "source_paths": paths,
                           "reviews": {paths[0]: {"decision": "accept"},
                                       old: {"decision": "reject"}}}
                self.assertTrue(app.accept_screening_handoff(handoff, "composite"))
                self.assertIn("已带入 2 张", app.pending_screening_summary.get())
                self.assertIn("已带入 2 张", app.composite_workflow.message.cget("text"))
                self.assertEqual(app.material_list.summary.get(), "已带入 2 张 · 待配底图")
                app.base_dir.set(str(base))
                app.selected_base_files = [base]
                self.assertTrue(app.scan_inputs())
                self.assertEqual([str(p) for p in app.files], paths)
                self.assertNotIn(old, app.strokes)
                self.assertEqual(app.screening_reviews[old]["decision"], "reject")
                self.assertTrue(list((root / "handoff_snapshots").glob("*.json")))
                app.screening_reviews[paths[0]] = {
                    "analysis_width": 1001, "analysis_height": 1001,
                    "candidates": [{"start": [100, 100], "end": [300, 100],
                                    "label": "not_meteor"}],
                }
                rejected = Stroke([(0.1, 0.1), (0.3, 0.1)], 12, 5, auto_score=90)
                neighbour = Stroke([(0.1, 0.12), (0.3, 0.12)], 12, 5, auto_score=90)
                app.candidates[paths[0]] = [rejected, neighbour]
                app.candidate_thresholds[paths[0]] = 50
                app._apply_candidate_threshold(paths[0])
                self.assertEqual(app.strokes[paths[0]], [neighbour])
                rejected.locked = True
                app._apply_candidate_threshold(paths[0])
                self.assertIn(rejected, app.strokes[paths[0]])
            finally:
                app.destroy()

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
