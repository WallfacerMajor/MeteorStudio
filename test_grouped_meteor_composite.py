"""Small numeric checks for logical-meteor compositing and project migration."""

import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from meteor_composer import (
    MeteorComposer, Stroke, analyze_meteor_blend_parameters,
    compose_meteor_objects, meteor_source_annotations,
    stroke_for_image_crop, strokes_for_composite_crop,
)


def scene():
    yy, xx = np.mgrid[:128, :160]
    base = np.stack((26 + xx // 20, 18 + yy // 12, 22 + xx // 25), axis=-1).astype(np.uint8)
    source = np.clip(base.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    source[55:58, 40:112] = (174, 185, 230)
    return source, base


def paint(a, b, *, group="meteor", width=5, feather=2):
    return Stroke([(a / 159, 56 / 127), (b / 159, 56 / 127)], width, feather,
                  group_id=group)


def render(source, base, strokes):
    return compose_meteor_objects(source, base, strokes, True, False, 0, 0,
                                  "add", True, 100, 45, False)[0]


class GroupedCompositeTests(unittest.TestCase):
    def test_auto_optimization_samples_the_whole_group_mask(self):
        source, base = scene()
        first, second = paint(40, 70), paint(85, 111)
        source[:] = base
        source[55:58, 85:112] = (240, 240, 240)
        first_only = analyze_meteor_blend_parameters(source, base, first)
        grouped = analyze_meteor_blend_parameters(
            source, base, first, group_strokes=[first, second],
        )
        self.assertEqual(first_only["snr"], 0.0)
        self.assertGreater(grouped["snr"], 10.0)

    def test_connected_group_blends_once_and_leaves_outside_untouched(self):
        source, base = scene()
        strokes = [paint(40, 82), paint(75, 111)]
        grouped = render(source, base, strokes)
        separate = render(source, base, [paint(40, 82, group="a"), paint(75, 111, group="b")])
        self.assertLess(int(grouped[56, 78, 0]), int(separate[56, 78, 0]))
        self.assertTrue(np.array_equal(grouped[0:30], base[0:30]))
        self.assertEqual(len(meteor_source_annotations("photo", strokes, 160, 128)), 1)

    def test_group_move_recomputes_against_new_base_and_crop_pivot(self):
        source, base = scene()
        base[80:100, 30:130] = (70, 35, 55)
        strokes = [paint(40, 82), paint(75, 111)]
        for stroke in strokes:
            stroke.group_pivot_x = 75 / 159
            stroke.group_pivot_y = 56 / 127
            stroke.group_axis_angle = 0.0
            stroke.offset_y = 27.0
            stroke.rotation = 7.0
        full = render(source, base, strokes)
        prepared = strokes_for_composite_crop(strokes, 160, 128, False)
        self.assertIsNotNone(prepared)
        local, (x0, y0, x1, y1) = prepared
        cropped = render(source[y0:y1, x0:x1], base[y0:y1, x0:x1], local)
        self.assertLessEqual(int(np.max(np.abs(
            full[y0:y1, x0:x1].astype(np.int16) - cropped.astype(np.int16)
        ))), 2)
        self.assertTrue(np.array_equal(full[:35], base[:35]))
        one = stroke_for_image_crop(strokes[0], 160, 128, x0, y0, x1 - x0, y1 - y0)
        self.assertAlmostEqual(one.group_pivot_x * (x1 - x0 - 1) + x0, 75, places=5)

    def test_old_connected_manual_strokes_migrate_but_separate_and_auto_do_not(self):
        key = str(Path("photo.tif"))
        values = [paint(40, 82, group=None), paint(75, 111, group=None),
                  paint(120, 135, group=None), paint(80, 90, group=None)]
        values[-1].auto_score = 0.8
        state = SimpleNamespace(strokes={key: values}, current_path=Path(key),
                                current_dims=(160, 128), _group_settings=MeteorComposer._group_settings)
        self.assertTrue(MeteorComposer._ensure_connected_groups(state, key))
        self.assertEqual(values[0].group_id, values[1].group_id)
        self.assertNotEqual(values[1].group_id, values[2].group_id)
        self.assertIsNone(values[3].group_id)

    def test_new_contacted_paint_inherits_only_same_source_group_settings(self):
        key = str(Path("photo.tif"))
        original = paint(40, 82, group="edited")
        original.brightness_override = 172.0
        original.star_removal = 31.0
        fresh = paint(75, 111, group="fresh")
        fresh.width, fresh.feather = 9, 6
        state = SimpleNamespace(strokes={key: [original, fresh]}, current_dims=(160, 128),
                                _group_settings=MeteorComposer._group_settings)
        MeteorComposer._inherit_contacted_group_settings(state, key, 1)
        self.assertEqual((fresh.brightness_override, fresh.star_removal), (172.0, 31.0))
        self.assertEqual((fresh.width, fresh.feather), (9, 6))
        fresh.source_mode = "original"
        fresh.brightness_override = None
        MeteorComposer._inherit_contacted_group_settings(state, key, 1)
        self.assertIsNone(fresh.brightness_override)

    def test_16bit_group_blend_and_annotations(self):
        source8, base8 = scene()
        source = source8.astype(np.uint16) * 257
        base = base8.astype(np.uint16) * 257
        strokes = [paint(40, 82), paint(75, 111)]
        result = render(source, base, strokes)
        self.assertEqual(result.dtype, np.uint16)
        self.assertTrue(np.array_equal(result[:30], base[:30]))
        self.assertGreater(int(result[56, 78, 0]), int(base[56, 78, 0]))
        labels = meteor_source_annotations("source", strokes, 160, 128)
        self.assertEqual(len(labels), 1)
        self.assertEqual(labels[0]["meteor_index"], 1)

    def test_partial_group_overlap_with_local_canvas_origin(self):
        source, base = scene()
        strokes = [paint(40, 82), paint(75, 111)]
        local_base = base[40:90, 78:103].copy()
        result, alpha = compose_meteor_objects(
            source, local_base, strokes, True, False, 0, 0,
            "add", True, 100, 45, False,
            background=local_base, canvas_origin=(78, 40),
        )
        self.assertEqual(result.shape, local_base.shape)
        self.assertTrue(np.array_equal(result[alpha == 0], local_base[alpha == 0]))
        self.assertTrue(np.any(result != local_base))


if __name__ == "__main__":
    unittest.main()
