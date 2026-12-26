"""Focused real-Tk regression for final-canvas region meteor cleanup."""

from __future__ import annotations

import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


class RegionClearCanvasTest(unittest.TestCase):
    def setUp(self) -> None:
        from meteor_composer import MeteorComposer

        self.temp = tempfile.TemporaryDirectory()
        self.restore = patch.object(MeteorComposer, "_restore_autosave")
        self.restore.start()
        self.app = MeteorComposer()
        self.app.geometry("1100x760+10000+10000")
        self.app.update_idletasks()
        for after_id in self.app.tk.call("after", "info"):
            self.app.after_cancel(after_id)
        self.app.autosave_path = Path(self.temp.name) / "isolated-autosave.json"
        self.app._schedule_autosave = lambda: None
        self.app.autosave_suspended = True

    def tearDown(self) -> None:
        self.app.destroy()
        self.restore.stop()
        self.temp.cleanup()

    def _point(self, x: float, y: float) -> tuple[int, int]:
        x0, y0, x1, y1 = self.app.display_box
        height, width = self.app.preview_base.shape[:2]
        return (
            int(round(x0 + x * (x1 - x0) / max(1, width - 1))),
            int(round(y0 + y * (y1 - y0) / max(1, height - 1))),
        )

    def _drag_region(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        sx, sy = self._point(*start)
        ex, ey = self._point(*end)
        self.app.canvas.event_generate("<ButtonPress-1>", x=sx, y=sy)
        self.app.canvas.event_generate("<B1-Motion>", x=ex, y=ey, state=0x0100)
        self.app.canvas.event_generate("<ButtonRelease-1>", x=ex, y=ey)
        self.app.update()

    def _wait_roi(self, label: str) -> None:
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            if not self.app.work_queue.empty():
                self.app._poll_queue()
            self.app.update()
            if (not self.app.object_roi_pending_boxes and not self.app.region_clear_roi_queue
                    and self.app.background_tasks.active_count("object_roi") == 0):
                return
            time.sleep(0.01)
        self.fail(
            f"{label}: local region ROI did not settle; pending={self.app.object_roi_pending_boxes}, "
            f"queue={self.app.region_clear_roi_queue}, error={getattr(self.app, 'last_incremental_delete_error', None)}"
        )

    def _click_region_menu(self, action: str) -> None:
        """Use an actual Tk canvas click on the visible in-canvas palette."""
        item = self.app.region_clear_menu_items[action]
        self.assertEqual(self.app.canvas.type(item), "text")
        self.assertEqual(self.app.canvas.itemcget(item, "text"),
                         "删除区域内所有流星" if action == "remove" else "取消选择")
        box = self.app.canvas.bbox(item)
        self.assertIsNotNone(box)
        left, top, right, bottom = box
        self.assertGreaterEqual(left, 0)
        self.assertGreaterEqual(top, 0)
        self.assertLessEqual(right, self.app.canvas.winfo_width())
        self.assertLessEqual(bottom, self.app.canvas.winfo_height())
        self.app.canvas.event_generate(
            "<ButtonPress-1>", x=(left + right) // 2, y=(top + bottom) // 2,
        )
        self.app.canvas.event_generate(
            "<ButtonRelease-1>", x=(left + right) // 2, y=(top + bottom) // 2,
        )
        self.app.update()

    def _right_click(self, x: int, y: int) -> None:
        """Exercise the Windows/Tk press/release chain, not a synthetic alias."""
        bindtags = self.app.canvas.bindtags()
        pointer_tags = [tag for tag in bindtags if str(tag).startswith("MeteorCanvasPointer")]
        self.assertEqual(len(pointer_tags), 1)
        self.assertEqual(bindtags[0], pointer_tags[0])
        self.assertTrue(self.app.bind_class(pointer_tags[0], "<ButtonPress-3>"))
        self.app.canvas.event_generate("<ButtonPress-3>", x=x, y=y)
        self.app.update()
        self.app.canvas.event_generate("<ButtonRelease-3>", x=x, y=y)
        self.app.update()
        # The palette below is the observable result that the pointer-tag
        # press handler reached the ordinary context-menu dispatch.
        print(f"REAL_TK_REGION_RIGHT_CLICK bindtags={bindtags!r} menu={sorted(self.app.region_clear_menu_items)!r}")

    def test_region_clear_uses_final_alpha_and_one_cross_object_history(self) -> None:
        from meteor_composer import Stroke, compose_meteor_objects

        app = self.app
        width, height = 640, 420
        base = np.full((height, width, 3), (10, 15, 26), dtype=np.uint8)
        source = base.copy()
        source_two = base.copy()
        cv2.line(source, (90, 90), (190, 110), (255, 245, 220), 8, cv2.LINE_AA)
        cv2.line(source_two, (270, 250), (370, 265), (255, 245, 220), 8, cv2.LINE_AA)
        cv2.line(source, (455, 95), (555, 95), (255, 245, 220), 8, cv2.LINE_AA)
        key = str(Path("region-clear-synthetic.tif"))
        second_key = str(Path("region-clear-second.tif"))
        locked = Stroke([(90 / width, 90 / height), (190 / width, 110 / height)], 26, 8, locked=True, auto_score=96)
        group_id = "region-group"
        grouped = Stroke([(270 / width, 250 / height), (370 / width, 265 / height)], 26, 8, locked=True, group_id=group_id)
        grouped_erase = Stroke([(315 / width, 257 / height), (325 / width, 258 / height)], 30, 2, True, group_id=group_id)
        raw = Stroke([(455 / width, 95 / height), (555 / width, 95 / height)], 26, 8, locked=True, auto_score=88)
        # This older ungrouped chronological eraser must make its fully erased
        # center ineligible for a region hit.
        legacy_erase = Stroke([(495 / width, 95 / height)], 52, 2, True)
        raw_candidate = replace(raw, points=raw.points.copy())
        app.current_path = Path(key)
        app.files = [app.current_path, Path(second_key)]
        app.pairs = {key: Path("region-clear-base.tif"), second_key: Path("region-clear-base.tif")}
        app.preview_source = source
        app.preview_base = base
        app.current_dims = (width, height)
        app.output_mode.set("combined")
        app.strokes = {key: [locked, raw, legacy_erase], second_key: [grouped, grouped_erase]}
        app.candidates = {
            key: [replace(locked, points=locked.points.copy()), raw_candidate],
            second_key: [],
        }
        composed, _mask = compose_meteor_objects(source, base, app.strokes[key], *app._object_composite_settings(key))
        composed, _mask = compose_meteor_objects(source_two, composed, app.strokes[second_key], *app._object_composite_settings(second_key))
        app.global_preview_rgb = composed.copy()
        app.global_labeled_preview_rgb = composed.copy()
        app.global_preview_signature = app._global_preview_state_signature()
        app.view_mode.set("blend")
        app._render_preview()
        app.update()
        app._canvas_fit()
        # The compact ROI worker receives a copied state; retain the two
        # in-memory synthetic source layers there instead of touching fixtures
        # on disk.
        app._cached_layer_preview = lambda path, _width, _height: (
            source_two if str(path) == second_key else source
        )

        # Final-alpha hit testing must use the complete logical object.  A
        # legacy ungrouped eraser can remove it entirely; a grouped eraser can
        # leave only a distant segment.  Neither erased selection may produce
        # a deletion, while a selection over the remaining segment must hit.
        saved_strokes = app.strokes[key]
        saved_candidates = app.candidates[key]
        fully_erased = Stroke(
            [(260 / width, 340 / height), (310 / width, 340 / height)], 20, 2,
        )
        fully_erased_eraser = Stroke(
            [(285 / width, 340 / height)], 80, 2, True,
        )
        app.strokes[key] = [fully_erased, fully_erased_eraser]
        app.candidates[key] = []
        self.assertFalse(app._region_clear_hit_objects((250, 330, 320, 350)))
        partial_group = "partial-final-alpha"
        partial = Stroke(
            [(340 / width, 330 / height), (440 / width, 330 / height)], 20, 2,
            group_id=partial_group,
        )
        partial_eraser = Stroke(
            [(340 / width, 330 / height)], 100, 2, True, group_id=partial_group,
        )
        app.strokes[key] = [partial, partial_eraser]
        self.assertFalse(app._region_clear_hit_objects((330, 326, 350, 334)))
        self.assertTrue(app._region_clear_hit_objects((395, 315, 425, 345)))
        app.strokes[key] = saved_strokes
        app.candidates[key] = saved_candidates

        full_rebuilds = 0
        exact_validations = 0
        full_workers: list[str] = []
        real_invalidate = app._invalidate_global_preview
        real_validation = app._schedule_global_exact_validation
        real_submit = app.background_tasks.submit
        def count_invalidate():
            nonlocal full_rebuilds
            full_rebuilds += 1
            return real_invalidate()
        def count_validation(signature):
            nonlocal exact_validations
            exact_validations += 1
            return real_validation(signature)
        def count_submit(channel, function, **kwargs):
            if channel in {"global_preview_task", "exact_preview_task"}:
                full_workers.append(channel)
            return real_submit(channel, function, **kwargs)
        app._invalidate_global_preview = count_invalidate
        app._schedule_global_exact_validation = count_validation
        app.background_tasks.submit = count_submit
        try:
            app.region_clear_tool_button.event_generate(
                "<ButtonPress-1>", x=max(1, app.region_clear_tool_button.winfo_width() // 2), y=2,
            )
            app.region_clear_tool_button.event_generate(
                "<ButtonRelease-1>", x=max(1, app.region_clear_tool_button.winfo_width() // 2), y=2,
            )
            app.update()
            self.assertEqual(app.selected_canvas_tool.get(), "region_clear")
            self.assertTrue(app.region_clear_tool_button.cget("image"))
            self.assertNotIn("▧", app.region_clear_tool_button.cget("text"))
            history_before = len(app.edit_history.get(key, []))

            # A marquee may start directly on a visible meteor.  Moving more
            # than the single-click tolerance keeps it a pure region gesture:
            # no transform, selection, or history entry is created.
            locked_before = app._clone_strokes(app.strokes[key])
            self._drag_region((92, 84), (175, 126))
            self.assertEqual(app.strokes[key], locked_before)
            self.assertIsNone(app.selected_object)
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            self.assertIsNotNone(app.region_clear_selection)
            app._clear_region_clear_selection()

            # A real no-motion press/release over that same visible meteor is
            # the direct single-object path: it exits the region tool, opens
            # the selected inspector and creates no history.
            meteor_x, meteor_y = self._point(135, 99)
            app.canvas.event_generate("<ButtonPress-1>", x=meteor_x, y=meteor_y)
            app.canvas.event_generate("<ButtonRelease-1>", x=meteor_x, y=meteor_y)
            app.update()
            self.assertEqual(app.selected_object, (key, 0))
            self.assertEqual(app.selected_canvas_tool.get(), "paint")
            self.assertEqual(app.control_notebook.select(), str(app.selected_tools_tab))
            self.assertIsNone(app.region_clear_selection)
            self.assertIsNone(app.canvas.grab_current())
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            app._clear_object_selection()
            app.selected_canvas_tool.set("region_clear")
            app._selected_canvas_tool_changed()

            # An empty single click leaves no zero-size marquee or history.
            empty_x, empty_y = self._point(600, 350)
            app.canvas.event_generate("<ButtonPress-1>", x=empty_x, y=empty_y)
            app.canvas.event_generate("<ButtonRelease-1>", x=empty_x, y=empty_y)
            app.update()
            self.assertIsNone(app.region_clear_selection)
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            # The selection lies wholly within the old ungrouped eraser. A
            # broad source stroke exists there, but its final alpha is zero.
            # Releasing only stores a normalized marquee: it must never change
            # objects, candidates or history before the explicit menu action.
            candidates_before = app._clone_strokes(app.candidates[key])
            self._drag_region((486, 86), (504, 104))
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            self.assertEqual(len(app.strokes[key]), 3)
            self.assertEqual(app.candidates[key], candidates_before)
            self.assertIsNotNone(app.region_clear_selection)
            self.assertIn("已选择区域", app.status.get())
            selection_before_redraw = app.region_clear_selection
            app._render_preview()
            app._canvas_zoom_by(1.25)
            app.update()
            self.assertEqual(app.region_clear_selection, selection_before_redraw)
            self.assertEqual(app.canvas.type(app.region_clear_item), "rectangle")
            # A right click exposes visible Canvas items, not a focus-sensitive
            # native popup. It owns no Tk grab, so controls remain clickable
            # before any destructive command is chosen.
            rx, ry = self._point(495, 95)
            self._right_click(rx, ry)
            self.assertEqual(set(app.region_clear_menu_items), {"remove", "cancel"})
            self.assertEqual(app.canvas.itemcget(app.region_clear_menu_items["remove"], "text"),
                             "删除区域内所有流星")
            self.assertIsNone(app.canvas.grab_current())
            selection_before_escape = app.region_clear_selection
            app.canvas.focus_set()
            app.update_idletasks()
            app.canvas.event_generate("<Escape>")
            app.update()
            self.assertEqual(app.region_clear_menu_items, {})
            self.assertEqual(app.region_clear_selection, selection_before_escape)
            self._right_click(rx, ry)
            self._click_region_menu("remove")
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            self.assertEqual(len(app.strokes[key]), 3)
            self.assertIn("未命中", app.status.get())
            # The press itself must start within the displayed image. Dragging
            # in from the neutral gray canvas cannot create a selection/history.
            x0, y0, _x1, _y1 = app.display_box
            inside_x, inside_y = self._point(120, 95)
            app.canvas.event_generate("<ButtonPress-1>", x=int(x0 - 12), y=int(y0 - 12))
            app.canvas.event_generate("<B1-Motion>", x=inside_x, y=inside_y, state=0x0100)
            app.canvas.event_generate("<ButtonRelease-1>", x=inside_x, y=inside_y)
            app.update()
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)

            # Real Tk coordinates select a locked object plus a grouped object.
            # An outside right click still follows ordinary object-menu logic,
            # while the inside menu action removes both as one history item.
            self._drag_region((70, 65), (390, 285))
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            outside_x, outside_y = self._point(600, 350)
            self._right_click(outside_x, outside_y)
            self.assertEqual(len(app.edit_history.get(key, [])), history_before)
            self.assertEqual(app.region_clear_menu_items, {})
            inside_x, inside_y = self._point(150, 100)
            # Change tool after drawing the rectangle: the completed marquee
            # must still own a right-click made inside it.
            app.selected_canvas_tool.set("paint")
            self._right_click(inside_x, inside_y)
            self.assertIsNone(app.canvas.grab_current())
            self.assertEqual(set(app.region_clear_menu_items), {"remove", "cancel"})
            self._click_region_menu("remove")
            self._wait_roi("region delete")
            self.assertEqual(app.edit_history[key][-1][0], "batch_region_delete")
            self.assertEqual(app._history_action_label(app.edit_history[key][-1]), "区域清理流星")
            self.assertEqual(len(app.strokes[key]), 2)  # raw meteor + global legacy eraser
            self.assertEqual(len(app.strokes[second_key]), 0)
            self.assertEqual(len(app.candidates[key]), 1)
            deleted = app.global_preview_rgb.copy()
            expected, _ = compose_meteor_objects(source, base, app.strokes[key], *app._object_composite_settings(key))
            expected, _ = compose_meteor_objects(source_two, expected, app.strokes[second_key], *app._object_composite_settings(second_key))
            self.assertLessEqual(int(np.abs(deleted.astype(np.int16) - expected.astype(np.int16)).max()), 1)

            app._show_history_panel()
            app.history_tree.selection_set("0")
            app.history_tree.event_generate("<<TreeviewSelect>>")
            self._wait_roi("region undo")
            self.assertEqual(len(app.strokes[key]), 3)
            self.assertEqual(len(app.strokes[second_key]), 2)
            self.assertEqual(len(app.candidates[key]), 2)
            app.history_tree.selection_set("1")
            app.history_tree.event_generate("<<TreeviewSelect>>")
            self._wait_roi("region redo")
            self.assertEqual(len(app.strokes[key]), 2)
            self.assertEqual(len(app.candidates[key]), 1)
            self.assertLessEqual(int(np.abs(app.global_preview_rgb.astype(np.int16) - deleted.astype(np.int16)).max()), 1)
            deadline = time.monotonic() + 1.45
            while time.monotonic() < deadline:
                app.update_idletasks()
                app.update()
                time.sleep(0.01)
            self.assertFalse(full_rebuilds)
            self.assertFalse(exact_validations)
            self.assertFalse(full_workers)
            self.assertFalse(any((
                app.global_preview_request_after_id,
                app.exact_preview_request_after_id,
                app.global_exact_after_id,
            )))
            # A failed compact patch stops the remaining region batch instead
            # of letting a stale queue continue against later project state.
            app.region_clear_roi_queue = [((key, 0), [], [])]
            app.region_clear_roi_scheduling = True
            with patch("meteor_composer.show_copyable_error"), patch("runtime_log.append_runtime_log"):
                app._fail_object_roi_update("synthetic ROI failure")
            self.assertFalse(app.region_clear_roi_queue)
            self.assertFalse(app.region_clear_roi_scheduling)
        finally:
            app._invalidate_global_preview = real_invalidate
            app._schedule_global_exact_validation = real_validation
            app.background_tasks.submit = real_submit


if __name__ == "__main__":
    unittest.main()
