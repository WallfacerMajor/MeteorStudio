import unittest

from experiments.winter_milky_way.engine import DEFAULT_SETTINGS
from experiments.winter_milky_way.winter_parameter_review_ui import _changes, _digest


class ParameterReviewTests(unittest.TestCase):
    def setUp(self):
        self.request = {"task_id": "task-a", "fingerprint": "image-a", "settings": dict(DEFAULT_SETTINGS),
                        "editable": ["galaxy_broad", "galaxy_detail", "emission_target", "emission_target_mix"]}
        self.request["request_digest"] = _digest(self.request)

    def receipt(self, changes):
        return {"task_id": self.request["task_id"], "fingerprint": self.request["fingerprint"],
                "request_digest": self.request["request_digest"], "changes": changes}

    def test_whitelist_and_validated_values(self):
        self.assertEqual(_changes(self.request, self.receipt({"galaxy_broad": 60})), {"galaxy_broad": 60})
        for changes in ({"source": "other.tif"}, {"masks": []}, {"galaxy_broad": 101},
                        {"emission_target": "red"}, {"galaxy_detail": float("nan")}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _changes(self.request, self.receipt(changes))
        wrong = self.receipt({"galaxy_broad": 60})
        wrong["fingerprint"] = "image-b"
        with self.assertRaises(ValueError):
            _changes(self.request, wrong)


if __name__ == "__main__":
    unittest.main()
