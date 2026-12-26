"""Real Tk pointer regression for editing one selected mask on the blend canvas."""

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from meteor_composer import (
    MeteorComposer, Stroke, build_mask_crop, compose_meteor_objects,
    compose_meteor_sources, strokes_for_composite_crop, transformed_group_crop,
    transformed_stroke_points,
)


class BlendSelectedMaskEditTests(unittest.TestCase):
    def test_selected_fields_edit_independently_and_legacy_override_restores(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = Path(folder) / "isolated-autosave.json"
            app.geometry("1180x760+3000+3000")
            try:
                app.update()
                source_path = Path(folder) / "source.tif"
                base_path = Path(folder) / "base.tif"
                image = np.full((120, 180, 3), 24, np.uint8)
                cv2.imwrite(str(source_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(base_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                key = str(source_path)
                original = Stroke([(40 / 179, 60 / 119), (105 / 179, 60 / 119)], 9, 1,
                                  star_removal=20)
                other = Stroke([(40 / 179, 92 / 119), (105 / 179, 92 / 119)], 9, 1)
                app.current_path = source_path
                app.files = [source_path]
                app.pairs = {key: base_path}
                app.strokes[key] = [original, other]
                app.preview_source = image
                app.preview_aligned_source = image
                app.preview_original_source = image
                app.preview_base = image
                app.current_dims = (180, 120)
                app.output_mode.set("combined")
                app.adjustment_defaults["auto_optimize"] = False
                app.view_mode.set("blend")
                app.global_preview_rgb = image.copy()
                app.global_preview_signature = app._global_preview_state_signature()
                app.exact_preview_full_rgb = image.copy()
                app.exact_preview_rgb = app.exact_preview_full_rgb
                app.exact_preview_signature = app._exact_preview_state_signature()
                app._render_preview()
                app.update()
                app._canvas_fit()
                app.update()
                x0, y0, x1, y1 = app.display_box
                x = round(x0 + 72 / 180 * (x1 - x0))
                y = round(y0 + 60 / 120 * (y1 - y0))
                app.canvas.event_generate("<ButtonPress-1>", x=x, y=y)
                app.canvas.event_generate("<ButtonRelease-1>", x=x, y=y)
                app.update()
                self.assertEqual(app.selected_object, (key, 0))
                self.assertEqual(app.control_notebook.select(), str(app.selected_tools_tab))
                # The normal B/E shortcuts must immediately target the object
                # selected by the real canvas click.
                app.canvas.focus_set()
                app.update_idletasks()
                app.canvas.event_generate("<KeyPress-e>")
                app.update()
                self.assertEqual(app.selected_canvas_tool.get(), "erase")
                app.canvas.event_generate("<KeyPress-b>")
                app.update()
                self.assertEqual(app.selected_canvas_tool.get(), "paint")
                brightness_scale = app.selected_object_controls[0]
                self.assertEqual(str(brightness_scale.cget("state")), "normal")
                with patch("incremental_parameters.schedule", return_value=False), \
                        patch.object(app, "_incremental_parameter_change_image", return_value=image.copy()), \
                        patch.object(app, "_commit_incremental_global_preview"), \
                        patch.object(app, "_invalidate_global_preview"), \
                        patch.object(app, "_render_preview"):
                    brightness_scale.event_generate(
                        "<ButtonPress-1>", x=max(10, brightness_scale.winfo_width() - 12),
                        y=max(2, brightness_scale.winfo_height() // 2),
                    )
                    brightness_scale.event_generate(
                        "<ButtonRelease-1>", x=max(10, brightness_scale.winfo_width() - 12),
                        y=max(2, brightness_scale.winfo_height() // 2),
                    )
                    app.update()
                    self.assertIsNotNone(original.brightness_override)
                    self.assertIsNone(original.background_cleanup_override)
                    self.assertIsNone(original.match_exposure_override)
                    self.assertEqual(original.star_removal, 20)
                    app.default_background_cleanup.set(105)
                    app._background_cleanup_default_changed()
                    self.assertEqual(app.selected_cleanup.get(), 105)
                    self.assertIn("全局", app.selected_source_labels["背景净化"].get())
                    self.assertIn("手动", app.selected_source_labels["亮度%"].get())

                    # Old project values remain explicit and can be restored
                    # without clearing unrelated choices or mask refinements.
                    original.brightness_override = 155
                    original.match_exposure_override = True
                    original.mask_choke = 18
                    original.auto_black_point = 3.0
                    original.auto_blend_enabled = True
                    app.adjustment_defaults["auto_optimize"] = True
                    app._load_selected_object_adjustments()
                    self.assertEqual(app.selected_brightness.get(), 155)
                    self.assertIn("手动", app.selected_source_labels["亮度%"].get())
                    restore = app.selected_restore_buttons[0]
                    restore.event_generate("<ButtonPress-1>", x=8, y=8)
                    restore.event_generate("<ButtonRelease-1>", x=8, y=8)
                    app.update()
                    self.assertIsNone(original.brightness_override)
                    self.assertTrue(original.match_exposure_override)
                    self.assertEqual((original.star_removal, original.mask_choke), (20, 18))
                    original.brightness_override = 130
                    original.auto_black_point = None
                    app._load_selected_object_adjustments()
                    with patch.object(app, "auto_optimize_selected") as analyze:
                        restore.event_generate("<ButtonPress-1>", x=8, y=8)
                        restore.event_generate("<ButtonRelease-1>", x=8, y=8)
                        app.update()
                        analyze.assert_called_once()
                    self.assertIsNone(original.brightness_override)
                    self.assertEqual((original.star_removal, original.mask_choke), (20, 18))

                # A completed marquee owns a real right click inside it.  The
                # region-delete palette must take priority over the object
                # menu, even when the pointer is over a meteor.
                app.region_clear_selection = (0.1, 0.1, 0.9, 0.9)
                app._draw_region_clear_selection()
                with patch.object(type(app.object_menu), "tk_popup") as popup:
                    app.canvas.event_generate("<Button-3>", x=x, y=y)
                    app.update()
                    popup.assert_not_called()
                self.assertEqual(app.selected_object, (key, 0))
                self.assertIn("remove", app.region_clear_menu_items)
                self.assertEqual(
                    app.canvas.itemcget(app.region_clear_menu_items["remove"], "text"),
                    "删除区域内所有流星",
                )
                self.assertIsNone(app.canvas.grab_current())
                app._clear_region_clear_selection()
            finally:
                app.destroy()

    def test_transformed_selected_paint_erase_history_and_delayed_workers(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"APPDATA": folder}):
            with patch.object(MeteorComposer, "_restore_autosave"), patch.object(MeteorComposer, "_setup_autosave"):
                app = MeteorComposer()
            app.autosave_path = Path(folder) / "isolated-autosave.json"
            app.geometry("1180x760+3000+3000")
            try:
                app.update()
                source_path = Path(folder) / "source.tif"
                base_path = Path(folder) / "base.tif"
                base = np.full((180, 260, 3), 20, np.uint8)
                source = base.copy()
                cv2.line(source, (45, 65), (115, 65), (210, 210, 210), 7)
                cv2.line(source, (45, 125), (115, 125), (180, 180, 180), 7)
                cv2.imwrite(str(source_path), cv2.cvtColor(source, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(base_path), cv2.cvtColor(base, cv2.COLOR_RGB2BGR))
                key = str(source_path)
                chosen = Stroke(
                    [(45 / 259, 65 / 179), (115 / 259, 65 / 179)], 12, 0,
                    group_id="chosen", offset_x=25, offset_y=10,
                    rotation=25, length_scale=1.65, width_scale=0.6,
                )
                neighbour = Stroke(
                    [(45 / 259, 125 / 179), (115 / 259, 125 / 179)], 12, 0,
                    group_id="neighbour",
                )
                app.files = [source_path]
                app.current_path = source_path
                app.pairs = {key: base_path}
                app.strokes[key] = [chosen, neighbour]
                app.preview_source = source
                app.preview_aligned_source = source
                app.preview_original_source = source
                app.preview_base = base
                app.current_dims = (260, 180)
                app.output_mode.set("combined")
                app.brush_width.set(8)
                app.eraser_width.set(8)
                app.feather.set(0)
                app.adjustment_defaults["auto_optimize"] = False
                app.view_mode.set("blend")
                image, _ = compose_meteor_sources(
                    source, source, base.copy(), app.strokes[key],
                    *app._object_composite_settings(key),
                )
                app.global_preview_rgb = image.copy()
                app.global_preview_signature = app._global_preview_state_signature()
                app.exact_preview_full_rgb = image.copy()
                app.exact_preview_rgb = app.exact_preview_full_rgb
                app.exact_preview_signature = app._exact_preview_state_signature()
                app._render_preview()
                app.update()
                app._canvas_fit()
                app.update()

                x0, y0, x1, y1 = app.display_box
                def canvas_point(px, py):
                    return (round(x0 + px / 260 * (x1 - x0)),
                            round(y0 + py / 180 * (y1 - y0)))

                def drag(start, end, *, steps=8):
                    sx, sy = canvas_point(*start)
                    ex, ey = canvas_point(*end)
                    app.canvas.event_generate("<ButtonPress-1>", x=sx, y=sy)
                    for step in range(1, steps + 1):
                        app.canvas.event_generate(
                            "<B1-Motion>", x=round(sx + (ex - sx) * step / steps),
                            y=round(sy + (ey - sy) * step / steps),
                        )
                    app.canvas.event_generate("<ButtonRelease-1>", x=ex, y=ey)
                    app.update()

                # Select through the same canvas press/release as a user.
                center = transformed_stroke_points(chosen, 260, 180)
                midpoint = tuple(np.mean(np.asarray(center), axis=0) * (259, 179))
                drag(midpoint, midpoint)
                self.assertEqual(app.selected_object, (key, 0))
                self.assertEqual(app.selected_canvas_tool.get(), "paint")
                size_x, size_y = canvas_point(*midpoint)
                size_history = len(app.edit_history.get(key, []))
                app.canvas.event_generate(
                    "<ButtonPress-3>", x=size_x, y=size_y, state=app.alt_state_mask,
                )
                app.canvas.event_generate(
                    "<B3-Motion>", x=size_x + 16, y=size_y,
                    state=app.alt_state_mask,
                )
                app.canvas.event_generate(
                    "<ButtonRelease-3>", x=size_x + 16, y=size_y,
                    state=app.alt_state_mask,
                )
                app.update()
                self.assertGreater(app.brush_width.get(), 8)
                self.assertEqual(len(app.strokes[key]), 2)
                self.assertEqual(len(app.edit_history.get(key, [])), size_history)
                app.brush_width.set(8)

                calls = {"global": 0, "exact": 0, "invalidate": 0}
                originals = (app._start_global_preview_request,
                             app._start_automatic_exact_preview,
                             app._invalidate_global_preview)
                app._start_global_preview_request = lambda: calls.__setitem__("global", calls["global"] + 1)
                app._start_automatic_exact_preview = lambda: calls.__setitem__("exact", calls["exact"] + 1)
                app._invalidate_global_preview = lambda: calls.__setitem__("invalidate", calls["invalidate"] + 1)
                try:
                    initial = app._clone_strokes(app.strokes[key])
                    history_count = len(app.edit_history.get(key, []))
                    drag((210, 145), (226, 145))
                    self.assertEqual(app.strokes[key], initial)
                    self.assertEqual(len(app.edit_history.get(key, [])), history_count)
                    self.assertIn("须接触", app.status.get())

                    # A connected extension near the transformed trail's end.
                    end = np.asarray(center[-1]) * (259, 179)
                    direction = end - np.asarray(midpoint)
                    direction /= np.linalg.norm(direction)
                    drag(tuple(end - direction * 3), tuple(end + direction * 17))
                    self.assertEqual(len(app.strokes[key]), 3)
                    self.assertEqual(app.strokes[key][2].group_id, "chosen")
                    self.assertIsNotNone(app.strokes[key][2].brush_shape)
                    self.assertEqual(app.strokes[key][1], neighbour)
                    self.assertEqual(app.strokes[key][0].points, chosen.points)
                    np.testing.assert_allclose(
                        transformed_stroke_points(app.strokes[key][0], 260, 180),
                        center, atol=1e-6,
                    )
                    self.assertEqual((app.strokes[key][0].offset_x,
                                      app.strokes[key][0].rotation), (25, 25))
                    self.assertLess((app.last_incremental_box[2] - app.last_incremental_box[0]) *
                                    (app.last_incremental_box[3] - app.last_incremental_box[1]), 260 * 180,
                                    app.last_incremental_box)
                    evidence_path = os.environ.get("METEOR_SELECTED_MASK_EVIDENCE")
                    if evidence_path:
                        frame = app.global_preview_rgb.copy()
                        overlay = app.preview_mask_overlay
                        if overlay is not None:
                            alpha, (mx0, my0, mx1, my1) = overlay
                            region = frame[my0:my1, mx0:mx1]
                            tint = np.asarray((225, 42, 50), np.float32)
                            coverage = (alpha * 0.42)[..., None]
                            region[:] = np.clip(region * (1 - coverage) + tint * coverage,
                                                0, 255).astype(np.uint8)
                        Path(evidence_path).parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(evidence_path), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    after_paint = app._clone_strokes(app.strokes[key])

                    app._set_edit_mode("erase")
                    # The same effective-alpha connection rule applies to an
                    # eraser.  A distant erase dab is ignored and creates no
                    # history; the next connected eraser below is retained.
                    erase_history = len(app.edit_history[key])
                    drag((210, 145), (226, 145))
                    self.assertEqual(app.strokes[key], after_paint)
                    self.assertEqual(len(app.edit_history[key]), erase_history)
                    self.assertIn("须接触", app.status.get())
                    drag(tuple(end - direction * 2), tuple(end + direction * 5))
                    self.assertEqual(len(app.strokes[key]), 4)
                    self.assertTrue(app.strokes[key][-1].erase)
                    self.assertEqual(app.strokes[key][-1].group_id, "chosen")
                    self.assertEqual(app.strokes[key][1], neighbour)
                    np.testing.assert_array_equal(
                        app.global_preview_rgb[119:132, 40:120], image[119:132, 40:120],
                    )
                    after_erase = app._clone_strokes(app.strokes[key])
                    app.undo_stroke()
                    self.assertEqual(app.strokes[key], after_paint)
                    app.undo_stroke()
                    self.assertEqual(app.strokes[key], initial)
                    app.redo_stroke()
                    app.redo_stroke()
                    self.assertEqual(app.strokes[key], after_erase)

                    # Erasing a large hole makes the old painted bbox irrelevant:
                    # a small new dab wholly inside that hole must be refused.
                    app.eraser_width.set(34)
                    drag(midpoint, midpoint)
                    self.assertEqual(len(app.strokes[key]), 5)
                    app._set_edit_mode("paint")
                    app.brush_width.set(4)
                    hole_state = app._clone_strokes(app.strokes[key])
                    hole_history = len(app.edit_history[key])
                    drag(midpoint, midpoint)
                    self.assertEqual(app.strokes[key], hole_state)
                    self.assertEqual(len(app.edit_history[key]), hole_history)
                    app.undo_stroke()
                    self.assertEqual(app.strokes[key], after_erase)

                    saved = app._project_data()
                    self.assertIsNotNone(saved["strokes"][key][2]["brush_shape"])
                    app._apply_project_data(saved)
                    self.assertEqual(app.strokes[key], after_erase)
                    # Production mask construction must keep the same transformed
                    # ellipse in source and destination after project restore.
                    group = [0, 2, 3]
                    restored = transformed_group_crop(
                        base[:, :, 0], app.strokes[key], group, fast=True,
                        auto_optimize=False,
                    )
                    self.assertIsNotNone(restored)
                    self.assertGreater(int(np.count_nonzero(restored[1] > 0.1)), 0)
                    self.assertIsNotNone(build_mask_crop(app.strokes[key], 260, 180))
                    source16, base16 = source.astype(np.uint16) * 257, base.astype(np.uint16) * 257
                    settings = (True, False, 0, 0, "add", False, 100, 0, False)
                    full = compose_meteor_objects(source16, base16, app.strokes[key], *settings)[0]
                    crop = strokes_for_composite_crop(app.strokes[key], 260, 180, False)
                    self.assertIsNotNone(crop)
                    local_strokes, (cx0, cy0, cx1, cy1) = crop
                    local = compose_meteor_objects(
                        source16[cy0:cy1, cx0:cx1], base16[cy0:cy1, cx0:cx1],
                        local_strokes, *settings,
                    )[0]
                    np.testing.assert_allclose(full[cy0:cy1, cx0:cx1], local, atol=2)

                    # Cover both delayed preview windows after actual Tk
                    # pointer paint/erase releases.  Neither may escalate a
                    # selected-object edit to global or exact recomposition.
                    deadline = time.monotonic() + 1.75
                    while time.monotonic() < deadline:
                        app.update()
                        time.sleep(0.02)
                    self.assertEqual(calls, {"global": 0, "exact": 0, "invalidate": 0})
                finally:
                    (app._start_global_preview_request,
                     app._start_automatic_exact_preview,
                     app._invalidate_global_preview) = originals
            finally:
                app.destroy()


if __name__ == "__main__":
    unittest.main()
