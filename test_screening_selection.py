"""Tk-free contracts for screening decisions and purpose-specific selection."""
import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

from screening_selection import (
    confirmed_track_item, decision_label, keeps_photo, retained_results,
    score_cutoff, selection_summary,
)
from screening_handoff import build_screening_handoff


@dataclass
class Candidate:
    start: tuple[int, int]
    end: tuple[int, int]
    score: int
    label: str = ""
    manual: bool = False


@dataclass
class Result:
    path: str
    candidates: list[Candidate]
    score: int
    analysis_width: int = 100
    analysis_height: int = 80


class ScreeningSelectionTests(unittest.TestCase):
    def test_importing_atomic_workflow_does_not_import_gui(self):
        import subprocess
        probe = subprocess.run([sys.executable, "-c",
                                "import screening_selection, screening_handoff, sys; "
                                "assert 'meteor_screening' not in sys.modules; "
                                "assert 'tkinter' not in sys.modules"],
                               capture_output=True, text=True)
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_manual_photo_decision_wins_and_filters_do_not_limit_export(self):
        results = [Result("/source/a.arw", [], 90), Result("/source/b.arw", [], 10),
                   Result("/source/c.arw", [], 75)]
        decisions = {results[0].path: "reject", results[1].path: "accept"}
        sources = {results[0].path: "manual", results[1].path: "candidate"}
        cutoff = score_cutoff(55)
        self.assertEqual(cutoff, 45)
        self.assertFalse(keeps_photo(results[0], decisions, cutoff))
        self.assertEqual([item.path for item in retained_results(results, decisions, cutoff)],
                         [results[1].path, results[2].path])
        self.assertEqual(selection_summary(results, decisions, sources, cutoff).kept, 2)
        self.assertEqual(decision_label(results[1], decisions, sources, cutoff), "候选保留")
        # A visible subset is never passed to the export/handoff selector.
        self.assertEqual(len(build_screening_handoff(results, decisions, sources, cutoff)["source_paths"]), 2)

    def test_confirmed_track_schema_and_handoff_reviews(self):
        path = Path.cwd() / "synthetic" / "a.arw"
        result = Result(str(path), [Candidate((1, 2), (25, 30), 91, "meteor", True),
                                    Candidate((2, 3), (20, 32), 88, "not_meteor")], 95)
        item = confirmed_track_item(path, path.name, {
            "analysis_width": 100, "analysis_height": 80,
            "candidates": [vars(candidate) for candidate in result.candidates],
        })
        self.assertEqual(item["analysis_size"], {"width": 100, "height": 80})
        self.assertEqual(len(item["tracks"]), 1)
        self.assertTrue(item["tracks"][0]["locked"])
        handoff = build_screening_handoff([result], {}, {}, 45)
        self.assertEqual(handoff["confirmed_tracks"]["items"], [item])
        self.assertEqual(len(handoff["reviews"][str(path)]["candidates"]), 2)


if __name__ == "__main__":
    unittest.main()
