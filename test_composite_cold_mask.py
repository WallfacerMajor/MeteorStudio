"""Focused checks for cold-preview ownership and deliberate mask feathering."""

import unittest
from types import SimpleNamespace
from queue import Queue

import numpy as np

from composite_workflow import meteor_object_count
from meteor_composer import (
    MeteorComposer, Stroke, adjust_composite_base_exposure, auto_optimized_stroke,
    transformed_object_crop,
)


class ColdPreviewAndMaskTests(unittest.TestCase):
    def test_first_local_patch_takes_ownership_of_borrowed_clean_base(self):
        base = np.full((8, 12, 3), 40, np.uint8)
        pending = Queue()
        pending.put(("object_roi", "state", base,
                     (np.full((2, 3, 3), 180, np.uint8), (2, 3, 5, 5)), None))
        committed = []
        state = SimpleNamespace(
            work_queue=pending, preview_base=base, preview_rgb=base,
            global_preview_rgb=None, object_drag_mode=None,
            object_roi_pending_boxes=[(2, 3, 5, 5)], object_roi_delivery_active=False,
            _object_roi_state_signature=lambda: "state",
            _commit_incremental_global_preview=lambda image, **_kwargs: committed.append(image),
            status=SimpleNamespace(set=lambda _value: None),
            composite_workflow=SimpleNamespace(refresh=lambda: None),
            after=lambda *_args: None, _poll_queue=lambda: None,
        )
        MeteorComposer._poll_queue(state)
        self.assertTrue(np.all(base == 40))
        self.assertEqual(len(committed), 1)
        self.assertIsNot(committed[0], base)
        self.assertTrue(np.all(committed[0][3:5, 2:5] == 180))

    def test_explicit_group_feather_three_overrides_legacy_auto_thirty_one(self):
        class Value:
            def __init__(self, value):
                self.value = value

            def get(self):
                return self.value

        key = "A"
        first = Stroke([(0.2, 0.5), (0.5, 0.5)], 47, 3, group_id="one")
        second = Stroke([(0.5, 0.5), (0.8, 0.5)], 14, 3, group_id="one")
        field_vars = {name: Value(0) for name in (
            "selected_brightness", "selected_cleanup", "selected_saturation",
            "selected_preserve", "selected_match", "selected_blend",
            "selected_star_removal", "selected_mask_choke", "selected_black_point",
        )}
        feather = Value(3)
        recorded = []
        state = SimpleNamespace(
            loading_selected_adjustments=False,
            selected_override_enabled=Value(True), selected_feather=feather,
            selected_object=(key, 0), strokes={key: [first, second]},
            adjustment_defaults={"auto_optimize": True},
            edit_history={}, edit_redo={},
            _selected_stroke=lambda: first, _group_member_indices=lambda _ref: [0, 1],
            _clone_strokes=MeteorComposer._clone_strokes,
            _record_edit=lambda _key, action: recorded.append(action),
            _schedule_group_adjustment_roi=lambda *_args, **_kwargs: None,
            _schedule_autosave=lambda: None,
            **field_vars,
        )
        MeteorComposer._selected_adjustment_changed(state, feather)
        self.assertEqual((first.feather, second.feather), (3, 0))
        self.assertTrue(first.feather_manual and second.feather_manual)
        self.assertEqual(recorded[0][0], "group_adjust")
        self.assertEqual(auto_optimized_stroke(recorded[0][2][0][0]).feather, 31)
        self.assertEqual(auto_optimized_stroke(first).feather, 3)

    def test_zero_exposure_shares_the_input_without_changing_it(self):
        composite = np.full((32, 48, 3), 91, np.uint8)
        base = np.full_like(composite, 40)
        shown = adjust_composite_base_exposure(composite, base, 0.0)
        self.assertIs(shown, composite)
        self.assertTrue(np.all(base == 40))
        changed = adjust_composite_base_exposure(composite, base, 0.5)
        self.assertIsNot(changed, composite)
        self.assertTrue(np.all(composite == 91))
        self.assertTrue(np.all(base == 40))

    def test_legacy_feather_is_stable_until_manual_edit_then_choke_narrows_alpha(self):
        old = Stroke([(80 / 255, 128 / 255), (170 / 255, 128 / 255)], 47, 3)
        self.assertEqual(auto_optimized_stroke(old).feather, 31)
        candidate = Stroke(old.points.copy(), 47, 3, auto_score=90)
        self.assertEqual(auto_optimized_stroke(candidate).feather, 31)
        manual = Stroke(old.points.copy(), 47, 3, feather_manual=True)
        self.assertEqual(auto_optimized_stroke(manual).feather, 3)
        source = np.zeros((256, 256, 3), np.uint8)
        original = transformed_object_crop(source, manual)
        manual.mask_choke = 50
        narrowed = transformed_object_crop(source, manual)
        self.assertIsNotNone(original)
        self.assertIsNotNone(narrowed)
        self.assertLess(int(np.count_nonzero(narrowed[1] > 0.05)),
                        int(np.count_nonzero(original[1] > 0.05)) * 0.6)

    def test_workflow_counts_connected_brushes_as_one_meteor(self):
        marks = {
            "A": [Stroke([(0.1, 0.1)], 8, 3, group_id="one"),
                  Stroke([(0.2, 0.2)], 8, 3, group_id="one"),
                  Stroke([(0.8, 0.8)], 8, 3)],
            "B": [Stroke([(0.4, 0.4)], 8, 3, group_id="one")],
        }
        self.assertEqual(meteor_object_count(marks, {"A": None, "B": None}), 3)
        self.assertEqual(meteor_object_count(marks, {"A": None}), 2)


if __name__ == "__main__":
    unittest.main()
