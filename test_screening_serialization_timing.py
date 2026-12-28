"""Checkpoint serialization and per-run timing contract."""
from __future__ import annotations

from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path

from meteor_screening_core import (
    ScreeningCandidate, ScreeningResult, load_screening_checkpoint,
    screening_json_default, screening_result_from_json, write_screening_checkpoint,
)


class ScreeningSerializationTimingTests(unittest.TestCase):
    def test_dataclass_json_matches_recursive_fields_after_mutation(self):
        result = ScreeningResult("source.png", [ScreeningCandidate((1, 2), (3, 4), 52)], 52)
        result.weak_regions = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]]
        result.weak_evaluated = True
        before = json.loads(json.dumps(result, default=screening_json_default))
        self.assertEqual(before, json.loads(json.dumps(asdict(result))))
        result.candidates[0].score = 71
        result.score = 71
        after = json.loads(json.dumps(result, default=screening_json_default))
        self.assertEqual(after, json.loads(json.dumps(asdict(result))))
        self.assertEqual(after["candidates"][0]["score"], 71)
        self.assertNotEqual(before, after)

    def test_checkpoint_round_trip_omits_empty_weak_review_and_leaves_no_temporary_file(self):
        result = ScreeningResult("source.png", [], 0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            write_screening_checkpoint(path, {"format": "meteor-screening-checkpoint-v1",
                                              "results": [result], "stage": "completed"})
            saved = load_screening_checkpoint(path)
            self.assertEqual(saved["stage"], "completed")
            self.assertNotIn("weak_regions", saved["results"][0])
            self.assertNotIn("weak_evaluated", saved["results"][0])
            self.assertEqual(screening_result_from_json(saved["results"][0], raw=True), result)
            self.assertFalse(path.with_suffix(".writing.json").exists())

    def test_non_object_checkpoints_are_treated_as_unavailable(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            for payload in (None, [], 1, False, "completed"):
                with self.subTest(payload=payload):
                    path.write_text(json.dumps(payload), encoding="utf-8")
                    self.assertIsNone(load_screening_checkpoint(path))


if __name__ == "__main__":
    unittest.main()
