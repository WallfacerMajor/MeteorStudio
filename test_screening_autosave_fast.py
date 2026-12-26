"""Autosave JSON must retain the v1 dataclass schema and explicit feedback."""
import json
import unittest
from dataclasses import asdict

from meteor_screening import ScreeningCandidate, ScreeningResult, _autosave_dataclass_fields


class AutosaveFastTests(unittest.TestCase):
    def test_declared_fields_match_previous_recursive_asdict(self):
        candidate = ScreeningCandidate(
            (12, 30), (89, 43), 94, legacy_score=83.5,
            label="meteor", manual=True, features=[0.2, 0.7],
            classification_start=(13, 31), classification_end=(85, 42),
            model_label="METEOR", model_confidence=0.9,
        )
        result = ScreeningResult(
            "night.jpg", [candidate], 94, plane_count=1, temporal_hits=2,
            note="未限定天空／检测有效整图", analysis_width=960,
            analysis_height=540, sequence_index=81, fixed_position_repeats=3,
        )
        result.runtime_cache = "must not persist"
        old = json.dumps([asdict(result)], ensure_ascii=False, separators=(",", ":"))
        new = json.dumps([result], ensure_ascii=False, separators=(",", ":"),
                         default=_autosave_dataclass_fields)
        self.assertEqual(new, old)
        self.assertNotIn("runtime_cache", new)


if __name__ == "__main__":
    unittest.main()
