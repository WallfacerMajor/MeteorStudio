"""Numeric geometry checks for connected paint groups and local mask union."""

import unittest
from dataclasses import dataclass

import numpy as np

from meteor_composer_core import Stroke, build_mask_crop
from meteor_stroke_groups import (
    connected_components_for_paints, directly_touching_paints, union_group_mask,
)


def actual_crop(stroke, width, height):
    return build_mask_crop([stroke], width, height)


@dataclass
class Dot:
    points: list[tuple[float, float]]
    width: int = 1
    feather: int = 0
    erase: bool = False
    source_mode: str = "aligned"
    locked: bool = False
    brightness: int = 100


def dot_crop(stroke, width, height):
    x = int(stroke.points[0][0] * (width - 1))
    y = int(stroke.points[0][1] * (height - 1))
    return np.ones((1, 1), np.float32), (x, y, x + 1, y + 1)


class ConnectedPaintTests(unittest.TestCase):
    def test_overlapping_bounding_boxes_do_not_merge_separated_cores(self):
        width = height = 120
        strokes = [
            Stroke([(20 / 119, 20 / 119), (80 / 119, 80 / 119)], 3, 18),
            Stroke([(20 / 119, 35 / 119), (65 / 119, 80 / 119)], 3, 18),
        ]
        groups = connected_components_for_paints(
            strokes, width, height, lambda _i, _s: True, actual_crop,
        )
        self.assertEqual(groups, [[0], [1]])

    def test_diagonal_eight_neighborhood_and_bridge(self):
        width = height = 50
        strokes = [Dot([(10 / 49, 10 / 49)]), Dot([(12 / 49, 12 / 49)]),
                   Dot([(11 / 49, 11 / 49)])]
        groups = connected_components_for_paints(
            strokes, width, height, lambda _i, _s: True, dot_crop,
        )
        self.assertEqual(groups, [[0, 1, 2]])
        self.assertEqual(connected_components_for_paints(
            strokes[:2], width, height, lambda _i, _s: True, dot_crop,
        ), [[0], [1]])

    def test_eligibility_and_compatibility_limit_connections(self):
        width = height = 50
        strokes = [
            Dot([(10 / 49, 10 / 49)]),
            Dot([(11 / 49, 10 / 49)], source_mode="original"),
            Dot([(12 / 49, 10 / 49)], locked=True),
            Dot([(13 / 49, 10 / 49)], erase=True),
        ]
        groups = connected_components_for_paints(
            strokes, width, height,
            lambda _i, stroke: not stroke.locked,
            dot_crop,
            lambda a, b: a.source_mode == b.source_mode,
        )
        self.assertEqual(groups, [[0], [1]])

    def test_direct_contact_does_not_follow_brightness_bridge(self):
        width = height = 50
        strokes = [
            Dot([(11 / 49, 10 / 49)], brightness=120),  # A
            Dot([(12 / 49, 10 / 49)], brightness=150),  # B touches A
            Dot([(10 / 49, 10 / 49)], brightness=120),  # new touches A only
        ]
        self.assertEqual(connected_components_for_paints(
            strokes, width, height, lambda _i, _s: True, dot_crop,
        ), [[0, 1, 2]])
        self.assertEqual(directly_touching_paints(
            strokes, 2, width, height, lambda _i, _s: True, dot_crop,
        ), [0])


class UnionMaskTests(unittest.TestCase):
    def test_per_stroke_width_feather_and_chronological_erase(self):
        width = height = 140
        strokes = [
            Stroke([(45 / 139, 50 / 139)], 5, 0),
            Stroke([(65 / 139, 50 / 139)], 19, 8),
            Stroke([(45 / 139, 50 / 139)], 7, 0, erase=True),
            Stroke([(45 / 139, 50 / 139)], 3, 0),
        ]
        result = union_group_mask(strokes, range(len(strokes)), width, height, actual_crop)
        self.assertIsNotNone(result)
        mask, (x0, y0, x1, y1) = result
        self.assertEqual(mask.shape, (y1 - y0, x1 - x0))
        self.assertGreater(float(mask[50 - y0, 45 - x0]), 0.9)
        self.assertGreater(float(mask[50 - y0, 65 - x0]), 0.9)
        # The second stroke's broad feather survives away from its center.
        self.assertGreater(float(mask[50 - y0, 75 - x0]), 0.0)
        first_two = union_group_mask(strokes, [0, 1], width, height, actual_crop)
        erased = union_group_mask(strokes, [0, 1, 2], width, height, actual_crop)
        self.assertGreater(float(first_two[0][50 - first_two[1][1], 45 - first_two[1][0]]),
                           float(erased[0][50 - erased[1][1], 45 - erased[1][0]]))

    def test_sparse_eight_k_canvas_allocates_small_group_roi(self):
        width, height = 7952, 5304
        strokes = [
            Stroke([(1000 / (width - 1), 1000 / (height - 1))], 9, 3),
            Stroke([(1007 / (width - 1), 1000 / (height - 1))], 7, 4),
        ]
        groups = connected_components_for_paints(
            strokes, width, height, lambda _i, _s: True, actual_crop,
        )
        self.assertEqual(groups, [[0, 1]])
        mask, box = union_group_mask(strokes, groups[0], width, height, actual_crop)
        self.assertLess(mask.size, 10_000)
        self.assertLess(box[2] - box[0], 100)
        self.assertLess(box[3] - box[1], 100)


if __name__ == "__main__":
    unittest.main()
