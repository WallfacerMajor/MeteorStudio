"""Checkpoint serialization and per-run timing contract."""
from __future__ import annotations

from dataclasses import asdict
import json
import tempfile
import unittest
from pathlib import Path

from meteor_screening_core import (
    ScreeningCandidate, ScreeningResult, screening_json_default,
    write_screening_checkpoint,
)


class ScreeningSerializationTimingTests(unittest.TestCase):
    def test_dataclass_json_matches_recursive_fields_after_mutation(self):
        result = ScreeningResult("source.png", [ScreeningCandidate((1, 2), (3, 4), 52)], 52)
        before = json.loads(json.dumps(result, default=screening_json_default))
        self.assertEqual(before, json.loads(json.dumps(asdict(result))))
        result.candidates[0].score = 71
        result.score = 71
        after = json.loads(json.dumps(result, default=screening_json_default))
        self.assertEqual(after, json.loads(json.dumps(asdict(result))))
        self.assertEqual(after["candidates"][0]["score"], 71)
        self.assertNotEqual(before, after)

    def test_checkpoint_write_has_same_structure_and_no_temporary_file(self):
        result = ScreeningResult("source.png", [], 0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "checkpoint.json"
            write_screening_checkpoint(path, {"results": [result], "stage": "completed"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                             {"results": [asdict(result)], "stage": "completed"})
            self.assertFalse(path.with_suffix(".writing.json").exists())


if __name__ == "__main__":
    unittest.main()
